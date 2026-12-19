"""Local EXP-029 adapter for the competition JSON response format."""

from collections.abc import Callable
from contextvars import ContextVar
from dataclasses import replace
import logging
from ipaddress import ip_address
from pathlib import Path
import json
import re
from time import monotonic, perf_counter
from unicodedata import normalize
from urllib.parse import urlsplit

import httpx

from app.contracts import EMOTIONS, GenerationLimit, ModelFailure, ModelRequest, ModelResult
from app.profile import PROFILE_LABELS
from app.providers.exp029_prompt import build_exp029_messages, memory_lines
from app.providers.exp029_prompt import render_messages as render_messages

MODEL_PATH = "/mnt/storage/models/Qwen3-8B-mixed-os"
DEFAULT_URL = "http://127.0.0.1:18791/v1"
MODEL_NAME = "exp029"
MAX_TOKENS = 512
MEMORY_TOKENS = 128
MAX_CONVERSATION_TOKENS = 768
EXTRACTION_TOKENS = 512
CHAT_TEMPLATE_KWARGS = {"enable_thinking": False}
logger = logging.getLogger(__name__)
DIMENSIONS = tuple(PROFILE_LABELS)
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


def parse_completion(text):
    value = text.strip()
    fenced = JSON_FENCE.fullmatch(value)
    if fenced:
        value = fenced.group(1)
    try:
        result = json.loads(value)
    except ValueError:
        return {}
    return result if isinstance(result, dict) else {}


def load_memory_tokenizer(path=MODEL_PATH):
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(str(Path(path) / "tokenizer.json"))
    return lambda text: len(tokenizer.encode(text, add_special_tokens=False).ids)


def fact_sentence(text):
    return " ".join(normalize("NFKC", text).casefold().split()).strip("。.!?；;")


def omit_covered_facts(memories, history):
    if not any(row["kind"] == "personal_fact" for row in memories):
        return memories
    user_sentences = {
        fact_sentence(sentence)
        for message in history if message["role"] == "user"
        for sentence in re.split(r"[。！？!?；;\n]", message["text"])
    }
    return [
        row for row in memories
        if row["kind"] != "personal_fact" or fact_sentence(row["fact_value"]) not in user_sentences
    ]


def omit_covered_summary(request):
    sources = {
        turn["seq"]: (turn["turn_id"], message["text"])
        for turn, message in zip(request.history_turns, request.recent_messages[::2])
        if message["role"] == "user"
    }
    kept = []
    for entry in request.conversation_summary:
        source = sources.get(entry.get("source_seq"))
        if source and entry.get("kind") in ("progress", "pending"):
            turn_id, text = source
            summary_text = fact_sentence(entry.get("text", ""))
            topic = fact_sentence(entry.get("topic", ""))
            sentences = {fact_sentence(sentence) for sentence in re.split(r"[。！？!?；;\n]", text)}
            if (summary_text and summary_text in sentences and topic in fact_sentence(text)
                    and entry.get("source_turn_id", turn_id) == turn_id):
                continue
        kept.append(entry)
    return tuple(kept)


class Exp029Provider:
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
        if self.prompt_builder is not build_exp029_messages:
            return request
        counter = self.memory_token_count or self.count_memory_tokens
        mandatory = [row for row in request.memories if row["kind"] == "interaction_boundary"]

        def priority(row):
            if row["kind"] in ("personal_fact", "fact"):
                return 0
            if row.get("reply_length") or row["kind"] in ("companionship_preference", "preferred_strategy"):
                return 1
            return 2

        ordinary = sorted(
            (row for row in request.memories if row["kind"] != "interaction_boundary"
             and (row["kind"] != "preferred_strategy" or row["value"] == request.strategy)),
            key=priority,
        )
        selected = mandatory.copy()
        try:
            if mandatory and counter("\n".join(memory_lines(replace(request, memories=selected)))) > MEMORY_TOKENS:
                raise GenerationLimit("memory_boundary")
            for row in ordinary:
                candidate = [*selected, row]
                text = "\n".join(memory_lines(replace(request, memories=candidate)))
                if counter(text) <= MEMORY_TOKENS:
                    selected = candidate
        except (ValueError, KeyError, TypeError, ModelFailure):
            if mandatory:
                raise GenerationLimit("memory_boundary") from None
            selected = []
        return replace(request, memories=selected)

    def _fit_without_summary_overlap(self, request):
        if self.prompt_builder is not build_exp029_messages or not request.conversation_recall:
            return None, 0
        summary = omit_covered_summary(request)
        if summary == request.conversation_summary:
            return None, 0
        candidate = replace(request, conversation_summary=summary)
        messages = self.prompt_builder(candidate)
        try:
            count, limit = self.count_prompt_tokens(messages)
        except ModelFailure as error:
            logger.info("exp029_summary_overlap_refit_unavailable category=%s", error.category)
            return None, 1
        if limit - count < MAX_TOKENS:
            return None, 1
        logger.info("exp029_summary_overlap_trimmed entries_removed=%d", len(request.conversation_summary) - len(summary))
        return (candidate, messages, count, limit), 1

    def _fit_recalled_window(self, fitted):
        tokenize_calls = 0
        attempts = 2 if len(fitted.history_turns) > 1 else 1
        for removed in range(attempts):
            window = replace(
                fitted, recent_messages=fitted.recent_messages[removed * 2:],
                history_turns=fitted.history_turns[removed:],
            )
            refreshed = fitted.recall_for_history(window)
            if not refreshed.conversation_recall:
                break
            messages = self.prompt_builder(refreshed)
            tokenize_calls += 1
            try:
                count, limit = self.count_prompt_tokens(messages)
            except ModelFailure as error:
                logger.info("exp029_recall_refit_unavailable category=%s", error.category)
                break
            if limit - count >= MAX_TOKENS:
                return (refreshed, messages, count, limit), tokenize_calls
            deduplicated, extra_calls = self._fit_without_summary_overlap(refreshed)
            tokenize_calls += extra_calls
            if deduplicated:
                return deduplicated, tokenize_calls
        return None, tokenize_calls

    def _fit_prompt(self, request: ModelRequest):
        history = list(request.recent_messages)
        uses_default_builder = self.prompt_builder is build_exp029_messages
        memories = list(request.memories)
        summary = tuple(request.conversation_summary)
        recall = tuple(request.conversation_recall)
        candidate_turns = len(request.recent_messages) // 2
        history_meta = request.history_turns if len(request.history_turns) == candidate_turns else ()
        tokenize_calls = 0
        while True:
            selected_turns = len(history) // 2
            removed_turns = candidate_turns - selected_turns
            selected_meta = history_meta[removed_turns:] if history_meta else ()
            visible = omit_covered_facts(memories, history) if uses_default_builder else memories
            selected = self._select_memories(
                replace(request, recent_messages=history, memories=visible,
                        conversation_summary=summary, conversation_recall=recall),
            ).memories
            fitted = replace(
                request, recent_messages=history, history_turns=selected_meta, memories=selected,
                conversation_summary=summary, conversation_recall=recall,
            )
            messages = self.prompt_builder(fitted)
            count, limit = self.count_prompt_tokens(messages)
            tokenize_calls += 1
            available = limit - count
            ordinary = [row for row in selected if row["kind"] != "interaction_boundary"]
            if available < MAX_TOKENS and not ordinary:
                deduplicated, extra_calls = self._fit_without_summary_overlap(fitted)
                tokenize_calls += extra_calls
                if deduplicated:
                    fitted, messages, count, limit = deduplicated
                    summary = fitted.conversation_summary
                    available = limit - count
            if available >= MAX_TOKENS:
                # A second attempt can trade one oldest pair for the requested evidence.
                if uses_default_builder and request.recall_for_history and removed_turns and history_meta:
                    recalled, extra_calls = self._fit_recalled_window(fitted)
                    tokenize_calls += extra_calls
                    if recalled:
                        fitted, messages, count, limit = recalled
                        selected_meta = fitted.history_turns
                        selected_turns = len(selected_meta)
                        removed_turns = candidate_turns - selected_turns
                        selected = fitted.memories
                        summary, recall = fitted.conversation_summary, fitted.conversation_recall
                        available = limit - count
                output_budget = min(available, MAX_CONVERSATION_TOKENS)
                if removed_turns:
                    logger.info("exp029_context_clipped history_messages_removed=%d prompt_tokens=%d context_tokens=%d",
                                removed_turns * 2, count, limit)
                logger.info(
                    "exp029_context_fit candidate_turns=%d selected_turns=%d removed_turns=%d "
                    "selected_seq_start=%s selected_seq_end=%s summary_entries=%d recall_entries=%d "
                    "tokenize_calls=%d prompt_tokens=%d context_tokens=%d output_budget=%d",
                    candidate_turns, selected_turns, removed_turns,
                    selected_meta[0]["seq"] if selected_meta else None,
                    selected_meta[-1]["seq"] if selected_meta else None,
                    len(summary), len(recall), tokenize_calls, count, limit, output_budget,
                )
                used_ids = tuple(
                    row["memory_id"] for row in selected if row.get("memory_id") and (
                        row["kind"] != "preferred_strategy" or row["value"] == request.strategy
                    )
                ) if uses_default_builder else ()
                return messages, output_budget, used_ids
            if ordinary and uses_default_builder:
                drop = ordinary[-1]
                memories = [row for row in memories if row is not drop]
                continue
            if recall:
                logger.info("exp029_recall_dropped recall_entries=%d prompt_tokens=%d context_tokens=%d",
                            len(recall), count, limit)
                recall = ()
                continue
            if summary and len(history) > 8:
                history = history[2:]
                continue
            if summary:
                logger.info("exp029_summary_dropped summary_entries=%d prompt_tokens=%d context_tokens=%d",
                            len(summary), count, limit)
                summary = ()
                continue
            if not history:
                if any(row["kind"] == "interaction_boundary" for row in selected):
                    logger.info(
                        "exp029_memory_boundary candidate_turns=%d selected_turns=0 removed_turns=%d "
                        "tokenize_calls=%d prompt_tokens=%d context_tokens=%d",
                        candidate_turns, candidate_turns, tokenize_calls, count, limit,
                    )
                    raise GenerationLimit("memory_boundary")
                logger.info(
                    "exp029_input_limit candidate_turns=%d selected_turns=0 removed_turns=%d "
                    "tokenize_calls=%d prompt_tokens=%d context_tokens=%d",
                    candidate_turns, candidate_turns, tokenize_calls, count, limit,
                )
                raise GenerationLimit("input_limit")
            # Stored ordinary history contains complete user/assistant pairs oldest first.
            history = history[2:]

    def fit_prompt(self, request: ModelRequest) -> tuple[list[dict[str, str]], int]:
        messages, budget, _ = self._fit_prompt(request)
        return messages, budget

    def extract_candidates(self, instruction, turn_id, text, context, *, deadline):
        from app.memory_extraction import EXTRACTION_MEMORIES
        token = request_deadline.set(deadline)
        try:
            context = list(context)
            memories = [
                {"ref": item["ref"], "kind": item["kind"], "value": item["value"]}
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

    def complete(self, messages, *, max_tokens=MAX_TOKENS):
        payload = {
            "model": MODEL_NAME,
            "messages": messages,
            "temperature": 0,
            "max_tokens": max_tokens,
            "chat_template_kwargs": CHAT_TEMPLATE_KWARGS,
        }
        if short_reply_requested.get():
            payload["response_format"] = RECOVERY_FORMAT
        result = self.post("chat/completions", payload, stage="completion")
        try:
            choice = result["choices"][0]
            content = choice["message"]["content"]
            finish = choice["finish_reason"]
        except (KeyError, IndexError, TypeError):
            raise ModelFailure("completion", "invalid_http_payload") from None
        if content is not None and not isinstance(content, str):
            raise ModelFailure("completion", "invalid_http_payload")
        return content or "", finish, result.get("usage", {})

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
        parsed = parse_completion(text)
        reply = parsed.get("response_text")
        if not isinstance(reply, str) or not reply.strip():
            if finish == "length":
                logger.info("exp029_output_limit output_budget=%d finish_reason=%s", max_tokens, finish)
                raise GenerationLimit("output_limit")
            category = "missing_response_text" if parsed else "invalid_model_json"
            reason = finish if finish in ("stop", "length", "content_filter") else None
            raise ModelFailure("result", category, finish_reason=reason)
        emotion = parsed.get("emotion_label")
        if not isinstance(emotion, str):
            emotion = None
        profile = parsed.get("user_profile")
        candidates = []
        if isinstance(profile, dict):
            for key in DIMENSIONS:
                labels = profile.get(key)
                if isinstance(labels, list):
                    candidates.extend(f"{key}:{value}" for value in labels if isinstance(value, str))
        return ModelResult(reply, emotion, tuple(candidates), used_ids)
