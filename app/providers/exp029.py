"""本地 EXP-029 服务适配器，处理比赛要求的 JSON 响应格式。"""

from collections.abc import Callable
from contextvars import ContextVar
import logging
from ipaddress import ip_address
from pathlib import Path
import json
import re
from time import monotonic, perf_counter
from urllib.parse import urlsplit

import httpx

from app import streaming
from app.context.assembler import ContextAssembler, MAX_TOKENS
from app.contracts import EMOTIONS, GenerationLimit, ModelFailure, ModelRequest, ModelResult
from app.profile import PROFILE_LABELS
from app.providers.exp029_prompt import build_exp029_messages
from app.providers.exp029_prompt import render_messages as render_messages

MODEL_PATH = "/mnt/storage/models/Qwen3-8B-mixed-os"
DEFAULT_URL = "http://127.0.0.1:18791/v1"
MODEL_NAME = "exp029"
EXTRACTION_TOKENS = 512
BATCH_EXTRACTION_TOKENS = 768
CHAT_TEMPLATE_KWARGS = {"enable_thinking": False}
logger = logging.getLogger(__name__)
JSON_FENCE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.DOTALL | re.IGNORECASE)
request_deadline: ContextVar[float | None] = ContextVar("exp029_request_deadline", default=None)
short_reply_requested: ContextVar[bool] = ContextVar("exp029_short_reply_requested", default=False)
RECOVERY_FIELDS = {
    "response_text": {"type": "string", "minLength": 1, "maxLength": 140},
    "emotion_label": {"enum": sorted(EMOTIONS)},
    "user_profile": {
        "type": "object",
        "properties": {
            dimension: {"type": "array", "items": {"enum": sorted(labels)}, "maxItems": 3}
            for dimension, labels in PROFILE_LABELS.items()
        },
        "required": list(PROFILE_LABELS),
        "additionalProperties": False,
    },
    "memory_refs": {"type": "array", "maxItems": 0},
}
RECOVERY_FORMAT = {
    "type": "json_schema",
    "json_schema": {
        "name": "companion_short_reply",
        "schema": {
            "type": "object", "properties": RECOVERY_FIELDS, "required": list(RECOVERY_FIELDS),
            "additionalProperties": False,
        },
    },
}
SAFETY_ASSESSMENT_FORMAT = {
    "type": "json_schema",
    "json_schema": {
        "name": "safety_evidence",
        "schema": {
            "type": "object",
            "properties": {
                "result": {"type": "string", "enum": ["danger", "safe", "unknown"]},
            },
            "required": ["result"],
            "additionalProperties": False,
        },
    },
}


JSON_START = re.compile(r"\{")
RESPONSE_FIELD = re.compile(r'"response_text"\s*:\s*("(?:[^"\\]|\\.)*")', re.DOTALL)


def parse_completion(text):
    value = text.strip()
    fenced = JSON_FENCE.fullmatch(value)
    if fenced:
        value = fenced.group(1)
    try:
        result = json.loads(value)
    except ValueError:
        result = None
    if result is not None:
        return result if isinstance(result, dict) else {}
    # 规则补丁：模型偶发漏写结尾、重复字段或附带尾随字符时，取首个完整 JSON object
    decoder = json.JSONDecoder()
    for match in JSON_START.finditer(value):
        try:
            candidate, _ = decoder.raw_decode(value[match.start():])
        except ValueError:
            continue
        if isinstance(candidate, dict):
            return candidate
    # 规则补丁：仍未解析时，仅提取首个已闭合的 response_text 字符串，不补造未闭合内容
    field = RESPONSE_FIELD.search(value)
    if field:
        try:
            reply = json.loads(field.group(1))
        except ValueError:
            return {}
        if isinstance(reply, str) and reply.strip():
            return {"response_text": reply}
    return {}


def load_memory_tokenizer(path=MODEL_PATH):
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(str(Path(path) / "tokenizer.json"))
    return lambda text: len(tokenizer.encode(text, add_special_tokens=False).ids)


class Exp029Provider:
    integrated_context = True
    attribution_enabled = True
    context_cap = 1024  # Normal replies only. The service supplies the actual context size.
    segment_capable = True
    format_recovery = True
    safety_assessment_capable = True

    def __init__(
        self,
        url=DEFAULT_URL,
        timeout=45,
        *,
        prompt_builder: Callable[[ModelRequest], list[dict[str, str]]] = build_exp029_messages,
        memory_token_count: Callable[[str], int] | None = None,
    ):
        self.prompt_builder = prompt_builder
        self.memory_token_count = memory_token_count
        self.context_assembler = ContextAssembler(self)
        address = urlsplit(url)
        try:
            local = address.hostname == "localhost" or ip_address(address.hostname).is_loopback
        except ValueError:
            local = False
        if not local or address.scheme != "http" or address.username or address.password or address.query or address.fragment:
            raise ValueError("EXP029_BASE_URL must point to a local HTTP server.")
        self.client = httpx.Client(base_url=url.rstrip("/") + "/", timeout=timeout, trust_env=False)
        self.timeout = timeout
        server_path = self.client.base_url.path.rstrip("/").removesuffix("/v1")
        self.tokenize_url = self.client.base_url.copy_with(path=server_path + "/tokenize")

    def close(self):
        self.client.close()

    def post(self, path, payload, *, stage):
        deadline = request_deadline.get()
        timeout = self.timeout if deadline is None else min(self.timeout, deadline - monotonic())
        if timeout <= 0:
            raise ModelFailure(stage, "timeout")
        channel = streaming.CURRENT.get()
        if channel and stage == "completion" and not short_reply_requested.get():
            return streaming.streamed(self.client, path, payload, monotonic()+timeout, channel)
        try:
            response = self.client.post(path, json=payload, timeout=timeout)
            response.raise_for_status()
        except httpx.TimeoutException:
            raise ModelFailure(stage, "timeout") from None
        except httpx.RequestError:
            raise ModelFailure(stage, "transport") from None
        except httpx.HTTPStatusError as error:
            if (stage == "completion" and error.response.status_code == 400
                    and "maximum context length" in error.response.text.lower()):
                raise GenerationLimit("input_limit") from None
            raise ModelFailure(stage, "http_error", http_status=error.response.status_code) from None
        try:
            result = response.json()
        except ValueError:
            raise ModelFailure(stage, "invalid_http_json") from None
        if not isinstance(result, dict):
            raise ModelFailure(stage, "invalid_http_payload")
        return result

    def count_prompt_tokens(self, messages) -> tuple[int, int]:
        result = self.post(self.tokenize_url, {
            "model": MODEL_NAME,
            "messages": messages,
            "chat_template_kwargs": CHAT_TEMPLATE_KWARGS,
        }, stage="tokenize")
        count, limit = result.get("count"), result.get("max_model_len")
        if type(count) is not int or type(limit) is not int or count < 0 or limit < 1:
            raise ModelFailure("tokenize", "invalid_context_size")
        return count, limit

    def count_memory_tokens(self, text):
        result = self.post(self.tokenize_url, {
            "model": MODEL_NAME, "prompt": text, "add_special_tokens": False,
        }, stage="tokenize_memory")
        count = result.get("count")
        if type(count) is not int or count < 0:
            raise ModelFailure("tokenize_memory", "invalid_context_size")
        return count

    def _select_memories(self, request):
        return self.context_assembler.select_memories(request)

    def _fit_prompt(self, request: ModelRequest):
        return self.context_assembler.fit(request)

    def fit_prompt(self, request: ModelRequest) -> tuple[list[dict[str, str]], int]:
        messages, budget, _ = self._fit_prompt(request)
        return messages, budget

    def extract_candidates(self, instruction, turn_id, text, context, *, deadline):
        from app.memory_extraction import EXTRACTION_MEMORIES
        token = request_deadline.set(deadline)
        try:
            context = list(context)
            memories = [
                {key: item[key] for key in ("ref", "kind", "value", "subtype", "scope_key")
                 if item.get(key) is not None}
                for item in EXTRACTION_MEMORIES.get()
                if isinstance(item, dict) and item.get("ref") and item.get("kind") and item.get("value")
            ]
            while True:
                users = [item for item in context if item.get("role") != "assistant"]
                assistant = [item for item in context if item.get("role") == "assistant"]
                body = {"current": {"turn_id": turn_id, "text": text}, "previous_user_turns": users}
                if assistant:
                    body["previous_assistant_turns"] = assistant
                if memories:
                    body["existing_memories"] = memories
                messages = [
                    {"role": "system", "content": instruction},
                    {"role": "user", "content": json.dumps(body, ensure_ascii=False)},
                ]
                count, limit = self.count_prompt_tokens(messages)
                if count <= min(2048, limit - 256):
                    break
                if not context:
                    raise GenerationLimit("input_limit")
                context = context[1:]
                if context and context[0].get("role") == "assistant":
                    context = context[1:]
            raw, finish, _ = self.complete(messages, max_tokens=EXTRACTION_TOKENS)
            if finish != "stop":
                raise ModelFailure("extraction", "incomplete_output", finish_reason=finish)
            return raw, context
        finally:
            request_deadline.reset(token)

    def extract_batch_candidates(self, instruction, turns, *, deadline):
        from app.memory_extraction import EXTRACTION_MEMORIES
        token = request_deadline.set(deadline)
        try:
            turns = [dict(turn) for turn in turns]
            memories = [
                {key: item[key] for key in ("ref", "kind", "value", "subtype", "scope_key")
                 if item.get(key) is not None}
                for item in EXTRACTION_MEMORIES.get()
                if isinstance(item, dict) and item.get("ref") and item.get("kind") and item.get("value")
            ]
            while True:
                body_turns = []
                for turn in turns:
                    entry = {"turn_id": turn["turn_id"], "user_text": turn["user_text"]}
                    if turn.get("assistant_text"):
                        entry["assistant_text"] = turn["assistant_text"]
                    body_turns.append(entry)
                body = {"turns": body_turns}
                if memories:
                    body["existing_memories"] = memories
                messages = [
                    {"role": "system", "content": instruction},
                    {"role": "user", "content": json.dumps(body, ensure_ascii=False)},
                ]
                count, limit = self.count_prompt_tokens(messages)
                if count <= min(2048, limit - 256):
                    break
                if any(turn.get("assistant_text") for turn in turns):
                    turns = [{**turn, "assistant_text": ""} for turn in turns]
                    continue
                if len(turns) <= 1:
                    raise GenerationLimit("input_limit")
                turns = turns[1:]
            raw, finish, _ = self.complete(messages, max_tokens=BATCH_EXTRACTION_TOKENS)
            if finish != "stop":
                raise ModelFailure("extraction", "incomplete_output", finish_reason=finish)
            return raw, turns
        finally:
            request_deadline.reset(token)

    def complete(self, messages, *, max_tokens=MAX_TOKENS, response_format=None, stage="completion"):
        payload = {
            "model": MODEL_NAME,
            "messages": messages,
            "temperature": 0,
            "max_tokens": max_tokens,
            "chat_template_kwargs": CHAT_TEMPLATE_KWARGS,
        }
        if response_format is not None:
            payload["response_format"] = response_format
        elif short_reply_requested.get():
            payload["response_format"] = RECOVERY_FORMAT
        result = self.post("chat/completions", payload, stage=stage)
        try:
            choice = result["choices"][0]
            finish = choice["finish_reason"]
            # Filtered responses may omit message. Never forward or parse their body.
            content = "" if finish in ("content_filter", "sensitive") else choice["message"]["content"]
        except (KeyError, IndexError, TypeError):
            raise ModelFailure(stage, "invalid_http_payload") from None
        if content is not None and not isinstance(content, str):
            raise ModelFailure(stage, "invalid_http_payload")
        return content or "", finish, result.get("usage", {})

    def assess_safety(self, messages, *, deadline):
        token = request_deadline.set(deadline)
        try:
            text, finish, _ = self.complete(
                messages, max_tokens=32, response_format=SAFETY_ASSESSMENT_FORMAT,
                stage="safety_assessment",
            )
        finally:
            request_deadline.reset(token)
        if finish in ("content_filter", "sensitive"):
            raise ModelFailure("safety_assessment", "content_filter")
        if finish != "stop":
            raise ModelFailure("safety_assessment", "incomplete_output")
        return text

    def generate(self, request: ModelRequest) -> ModelResult:
        token = request_deadline.set(request.deadline)
        recovery_token = short_reply_requested.set(request.concise_retry)
        try:
            started = perf_counter()
            messages, max_tokens, used_ids = self._fit_prompt(request)
            fitted = perf_counter()
            if request.concise_retry:
                max_tokens = min(max_tokens, 384)
            text, finish, usage = self.complete(messages, max_tokens=max_tokens)
            logger.info("exp029_timing prompt_fit_ms=%.1f completion_ms=%.1f",
                        (fitted - started) * 1000, (perf_counter() - fitted) * 1000)
        finally:
            request_deadline.reset(token)
            short_reply_requested.reset(recovery_token)
        logger.info(
            "exp029_generation finish_reason=%s output_budget=%d output_tokens=%s",
            finish, max_tokens, usage.get("completion_tokens") if isinstance(usage, dict) else None,
        )
        # Covers ordinary non-streaming, structured safety and both retry paths.
        if finish in ("content_filter", "sensitive"):
            raise streaming.Blocked(streaming.OutputCheck("provider_filter"))
        if finish not in ("stop", "length"):
            raise ModelFailure("result", "incomplete_output")
        if request.concise_retry and streaming.CURRENT.get():
            reply, _ = streaming.validated(text, finish)
            return ModelResult(reply, accessed_memory_ids=used_ids)
        parsed = parse_completion(text)
        reply = parsed.get("response_text")
        if not isinstance(reply, str) or not reply.strip():
            if finish == "length":
                logger.info("exp029_output_limit output_budget=%d finish_reason=%s", max_tokens, finish)
                raise GenerationLimit("output_limit")
            category = "missing_response_text" if parsed else "invalid_model_json"
            reason = finish if finish in ("stop", "length", "content_filter") else None
            raise ModelFailure("result", category, finish_reason=reason)
        return ModelResult(reply, accessed_memory_ids=used_ids)
