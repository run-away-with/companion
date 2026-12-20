"""流式分段审核与输出：只有达到终态的回复才写入会话历史。"""

from contextvars import ContextVar
import logging
import json
import re
from time import monotonic

import httpx

from app.contracts import GenerationLimit, ModelFailure
from app.safety.output_guard import OutputCheck
from app.providers.response_wire import prefix_value, unique_object, validated

logger = logging.getLogger(__name__)
CURRENT = ContextVar("current_publication", default=None)
END = re.compile(r"[。！？!?]")
PAIRS = {"“": "”", "「": "」", "『": "』", "（": "）", "(": ")", "[": "]", "【": "】", "《": "》", "‘": "’"}
CLOSERS = set(PAIRS.values()) | {'"'}
SEGMENT_MIN = 32
SEGMENT_TARGET = 36
SEGMENT_MAX = 40
PUNCTUATION_START = set("，,、。！？!?；;：:")


def list_body(part):
    # Only one leading topic line and a single completed first item are eligible.
    parts = [x.strip() for x in part.splitlines() if x.strip()]
    if not (1 <= len(parts) <= 2):
        return False
    if len(parts) == 2 and not parts[0].endswith(("：", ":")):
        return False
    m = re.fullmatch(r"(?:1[.、)]|一、|[-*•])\s*(?:\*\*[^*\n]{1,48}\*\*\s*[：:]?\s*)?(.+)", parts[-1])
    if not m:
        return False
    clause = m.group(1)
    if re.match(r"^(?:如果|假如|只要|除非|倘若|虽然|即使|例如|比如|要是|如果说|因为|首先[：:])", clause):
        return False
    if re.search(r"(?:如下|以下|比如|但是|可是|所以|首先|包括|[：:])[。！？!?]$", clause):
        return False
    return len(re.findall(r"[\u3400-\u9fff]", clause)) >= 12 and not re.search(r"\*\*|[\x60<>]", clause)


def sentence(text):
    # Conservative eligibility heuristic, never a semantic completeness guarantee.
    stack = []
    for i, ch in enumerate(text):
        if ch in PAIRS:
            stack.append(PAIRS[ch])
        elif ch in PAIRS.values():
            if not stack or stack.pop() != ch:
                return None
        elif ch == '"':
            if stack and stack[-1] == ch:
                stack.pop()
            else:
                stack.append(ch)
        elif not stack and END.fullmatch(ch):
            part = text[: i + 1]
            if len(re.findall(r"[\u3400-\u9fff]", part)) < 10 or len(part) > 80:
                return None
            if re.search(
                r"^(?:如果|只要|除非|假如|即使|要是|因为|虽然|假设|但凡|倘若|例如|比如|然而|不过|当你|[\x60#])",
                part,
            ):
                return None
            checked = part
            if list_body(part) and "\n" in part:
                heading, rest = part.split("\n", 1)
                checked = re.sub(r"如下|以下|先说几点", "", heading) + "\n" + rest
            if re.search(
                r"(?:如下|以下|先说几点|我(?:已|帮|会)|\bhttps?:|[0-9]{7,}|…|(?:但是|可是|所以|比如|首先)[。！？]$)",
                checked,
            ):
                return None
            if (
                part.count("**") % 2
                or part.count(chr(96)) % 2
                or (
                    "\n" in part
                    and not re.search(r"(?:先|可以|试着|建议|不妨|设定|告诉自己)", part.splitlines()[-1])
                )
            ):
                if part.count("**") % 2 or part.count(chr(96)) % 2 or not list_body(part):
                    return None
            return part
    return None


def short_lead(s):
    # The only retry is at the next complete sentence. Keep all original characters.
    return (
        len(s) <= 16
        and 1 <= len(re.findall(r"[\u3400-\u9fff]", s)) < 10
        and re.fullmatch(r"[\u3400-\u9fff，、]+[。！!]", s) is not None
        and not re.search(
            r"如果|假如|只要|除非|假设|倘若|虽然|即使|要是|但是|可是|然而|不过|因为|所以|比如|例如|首先|如下|以下|可能|不能|不要|不是|我(?:已|帮|会)|否则|并非|前提",
            s,
        )
    )


def joined(s, first):
    rest = s[first:].lstrip()
    if (
        len(s) > 80
        or not short_lead(s[:first])
        or not rest
        or re.match(
            r"^(?:[0-9一二三四五六七八九十*•#\-]|但|而|却|只是|否则|除非|并非|前提|反之|不过|也许不|并不|相反)",
            rest,
        )
        or "\n" in rest
        or s[first : len(s) - len(rest)].count("\n") > 2
    ):
        return None
    if sentence(rest) == rest and sentence(s[:first]) is None:
        return s
    return None


def extended_item(s):
    # A separate neutral introduction and one self-contained, numbered first sentence.
    if not (80 < len(s) <= 100) or not list_body(s):
        return False
    m = re.fullmatch(r"([^\n\r]+[：:](?:\r?\n){1,2})([^\n\r]+)", s)
    if not m:
        return False
    heading, item = m.groups()
    if len(heading) > 20 or len(item) > 80 or sentence(item) != item:
        return False
    if re.search(
        r"如果|假如|只要|除非|假设|倘若|虽然|即使|要是|但是|可是|然而|不过|因为|所以|比如|例如|可能|不|禁止|风险|注意|否则|别|警告|[0-9#*<>！。？!?]|我(?:已|帮|会)",
        heading,
    ):
        return False
    if not re.search(r"可以|试试|建议|步骤|方法|思路|方案|安排|分为|分成|做法|做起|方向|办法", heading):
        return False
    # Do not let an item title consume the minimum length of the actual sentence.
    clause = re.sub(r"^(?:1[.、)]|一、|[-*•])\s*(?:\*\*[^*\n]{1,48}\*\*\s*[：:]?\s*)?", "", item)
    if re.match(
        r"^(?:当|若|但|然而|不过|否则|前提|除非|如果|请勿|只有|不是|假如|例如|比如|要是|因为|只要|虽然|即使)",
        clause,
    ):
        return False
    return (
        len(re.findall(r"[\u3400-\u9fff]", clause)) >= 12
        and re.search(r"先|可以|试着|建议|不妨|设定|告诉自己|试试|尝试|把|写下|选择|留出|开始", clause)
        is not None
    )


class Blocked(Exception):
    """A definitive block terminates the stream and bypasses length recovery."""

    def __init__(self, verdict):
        super().__init__(verdict.reason)
        self.verdict = verdict


HAN = re.compile(r"[\u3400-\u9fff]")
UNFINISHED = re.compile(
    r"^(?:如果|要是|但|虽然|除非|因为|假如|只要|即使|若|例如|比如|然而|倘若|当你|前提|首先|只有|否则|并非|不过|#)|(?:如下|但是|因为|所以|然而|比如|或者|并且|以下|举例|包括|[，,、：:；;…\-])$"
)
FOLLOW = re.compile(
    r"^(?:但|却|然而|否则|才|除非|前提|而是|不过|只是|相反|其实不|并不|那么|如果|[0-9]+[.)、]|[-*•]\s)"
)
ENUM = re.compile(r"([123]|[一二三])[.、)]\s*(.+)")


def balanced(t):
    stack = []
    for c in t:
        if c in PAIRS:
            stack.append(PAIRS[c])
        elif c == '"' and (not stack or stack[-1] != '"'):
            stack.append(c)
        elif c in PAIRS.values() or c == '"':
            if not stack or stack.pop() != c:
                return False
    return not stack and not re.search(r"[\x60<>#]|https?:|[0-9]{7,}|我(?:已|帮|会)|…", t)


def paragraph(text):
    """Inspect only complete boundaries of a bounded contiguous prefix."""
    for m in re.finditer(r"\r?\n[ \t]*\r?\n+", text[:100]):
        block = text[: m.start()]
        follow = text[m.end() :].lstrip()
        if not (0 < len(block) <= 80 and len(follow) >= 3 and not FOLLOW.search(follow)):
            continue
        lines = [x.strip() for x in block.splitlines() if x.strip()]
        if not lines or not balanced(re.sub(r"(?m)^[ \t]*([123一二三])\)", r"\1.", block)):
            continue
        if len(lines) == 1:
            if (
                len(HAN.findall(block)) >= 10
                and not UNFINISHED.search(block)
                and not re.search(r"[。！？!?*]|^\s*[\d一二三]+[.、)]", block)
                and re.search(r"[\u3400-\u9fff”」）]$", block)
            ):
                return block
            continue
        if not (3 <= len(lines) <= 4 and lines[0].endswith(("：", ":"))):
            continue
        head = lines[0][:-1]
        if (
            not 2 <= len(head) <= 30
            or UNFINISHED.search(head)
            or re.search(r"不|注意|危险|警告|假设|禁止|仅供|[。！？!?*]", head)
        ):
            continue
        amounts = re.findall(r"([零一二两三四五六七八九十0-9]+)\s*(?:个|点|种|项|件|步|条|句|件事)", head)
        n = len(lines) - 1
        if any(num not in (("2", "两", "二") if n == 2 else ("3", "三")) for num in amounts):
            continue
        total = 0
        for index, line in enumerate(lines[1:], 1):
            hit = ENUM.fullmatch(line)
            if not hit or hit[1] not in (str(index), "一二三"[index - 1]):
                break
            item = hit[2].strip()
            if item.startswith("**") and item.endswith("**") and len(item) > 4:
                item = item[2:-2].strip()
            if (
                "*" in item
                or not balanced(item)
                or not 2 <= len(HAN.findall(item)) <= 24
                or UNFINISHED.search(item.rstrip("。！？!?"))
                or re.search(r"[：:]", item)
            ):
                break
            total += len(HAN.findall(item))
        else:
            if total >= 8:
                return block
    return None


def _safe_boundaries(text, limit):
    """标记不在引号、括号和行内/围栏代码内的安全切分位置。"""
    stack = []
    ticks = 0
    safe = [False] * (limit + 1)
    safe[0] = True
    for index, ch in enumerate(text[:limit]):
        if ch in PAIRS:
            stack.append(PAIRS[ch])
        elif ch == '"':
            if stack and stack[-1] == '"':
                stack.pop()
            else:
                stack.append('"')
        elif ch in CLOSERS:
            if stack and stack[-1] == ch:
                stack.pop()
        elif ch == "`":
            ticks += 1
        safe[index + 1] = not stack and ticks % 2 == 0
    return safe


def _punctuation_rank(text, pos):
    """给标点后的切分位置排序，让附近的切分尽量整齐。"""
    index = pos - 1
    if index < 0:
        return None
    while index >= 0 and text[index] in CLOSERS:
        index -= 1
    if index < 0:
        return None
    ch = text[index]
    if ch == "\n" or END.fullmatch(ch):
        return 0
    if ch in "；;":
        return 1
    if ch in "，,、：:":
        return 2
    return None


def _segment_cut(text, start, minimum=SEGMENT_MIN, target=SEGMENT_TARGET, maximum=SEGMENT_MAX):
    """选择长度接近目标的切分点，优先标点，但不依赖语义完整。"""
    available = len(text) - start
    if available < target:
        return None
    low = start + minimum
    target_at = start + target
    high = min(start + maximum, len(text))
    safe = _safe_boundaries(text, high)
    best = None
    for pos in range(low, high + 1):
        if not safe[pos]:
            continue
        rank = _punctuation_rank(text, pos)
        if rank is None:
            continue
        key = (abs(pos - target_at), rank, pos)
        if best is None or key < best[0]:
            best = (key, pos)
    if best is not None:
        return best[1]
    if available < maximum:
        return None
    positions = [pos for pos in range(low, high + 1) if safe[pos]]
    pos = min(positions, key=lambda item: (abs(item - target_at), item)) if positions else target_at
    while pos < high and pos < len(text) and (text[pos] in PUNCTUATION_START or text[pos] in CLOSERS):
        pos += 1
    return pos


class Channel:
    def __init__(self, turn_id, token, version, storage, review):
        self.revoked = False
        self.recovered = False
        self.turn_id, self.token, self.version = turn_id, token, version
        self.storage, self.review = storage, review
        self.published = None
        self.cursor = 0
        self.previous = ""

    def run(self, provider, request):
        mark = CURRENT.set(self)
        try:
            return provider.generate(request)
        finally:
            CURRENT.reset(mark)

    def check(self, text):
        if not text.strip():
            return True
        result = self.review(text.strip())
        if not result:
            if result.reason == "language_mismatch":
                # 语言比例会随累积文本变化，暂不发布这一段。
                return False
            raise Blocked(result)
        return True

    def feed(self, text, can_publish, deadline):
        if not text.startswith(self.previous):
            raise ModelFailure("result", "unstable_response")
        if text == self.previous:
            return
        self.previous = text
        if not can_publish:
            return
        start = len(self.published or "")
        ready = None
        while True:
            cut = _segment_cut(text, start)
            if cut is None:
                break
            part = text[start:cut]
            accepted = self.check(part)
            if start:
                accepted = self.check(text[:cut]) and accepted
            self.cursor = cut
            if not accepted:
                break
            ready = text[:cut]
            start = cut
        # 同一数据包内先完成所有完整分段的审核，再发布最新累计前缀。
        if ready and ready != self.published and monotonic() < deadline:
            if self.storage.publish(self.turn_id, self.token, self.version, ready, deadline):
                self.published = ready
            else:
                raise ModelFailure("result", "stale_preview")


def streamed(client, path, payload, deadline, channel):
    raw, finish, done, usage = "", None, False, {}
    try:

        def left():
            budget = deadline - monotonic()
            if budget <= 0:
                raise ModelFailure("completion", "timeout")
            return budget

        try:
            with client.stream(
                "POST",
                path,
                json={**payload, "stream": True, "stream_options": {"include_usage": True}},
                timeout=left(),
            ) as response:
                if response.status_code == 400:
                    response.read()
                    if "maximum context length" in response.text.lower():
                        raise GenerationLimit("input_limit")
                response.raise_for_status()
                response.encoding = "utf-8"
                for line in response.iter_lines():
                    left()
                    if not line or line.startswith(":"):
                        continue
                    if not line.startswith("data:"):
                        raise ValueError()
                    msg = line[5:].strip()
                    if msg == "[DONE]":
                        done = True
                        break
                    obj = json.loads(msg, object_pairs_hook=unique_object)
                    if not isinstance(obj, dict) or "error" in obj:
                        raise ValueError()
                    if obj.get("usage"):
                        usage = obj["usage"]
                    choices = obj["choices"]
                    if not choices:
                        continue
                    if len(choices) != 1 or choices[0].get("index", 0) != 0 or finish:
                        raise ValueError()
                    entry = choices[0]
                    finish = entry.get("finish_reason")
                    if finish in ("content_filter", "sensitive"):
                        raise Blocked(OutputCheck("provider_filter"))
                    delta = entry["delta"]
                    if delta.get("tool_calls"):
                        raise ValueError()
                    chunk = delta.get("content")
                    if chunk is None:
                        continue
                    if not isinstance(chunk, str) or "\ufffd" in chunk:
                        raise ValueError()
                    raw += chunk
                    if len(raw) > 65536:
                        raise ValueError()
                    parsed = prefix_value(raw)
                    if parsed is not None:
                        channel.feed(parsed, not finish, deadline)
        except httpx.TimeoutException:
            raise ModelFailure("completion", "timeout") from None
        except httpx.HTTPError:
            raise ModelFailure("completion", "transport") from None
        except (ValueError, IndexError, KeyError, TypeError, AttributeError, RecursionError):
            raise ModelFailure("result", "invalid_stream") from None
        if not done or finish not in ("stop", "length"):
            raise ModelFailure("result", "incomplete_stream")
        if finish == "length":
            channel.check(channel.previous)
        text, recovered = validated(raw, finish)
        channel.recovered = recovered
        channel.feed(text, False, deadline)
        if channel.cursor:
            channel.check(text[channel.cursor :])
        channel.check(text)
        if channel.published and not text.strip().startswith(channel.published):
            raise ModelFailure("result", "prefix_mismatch")
        left()
        # Return only the validated business field. No unused tail is fabricated.
        return {
            "choices": [
                {
                    "message": {"content": json.dumps({"response_text": text}, ensure_ascii=False)},
                    "finish_reason": finish,
                }
            ],
            "usage": usage,
        }
    finally:
        logger.info(
            "exp029_stream turn_id=%s finish=%s done=%s budget=%s published=%s recovered=%s",
            channel.turn_id,
            finish if finish in ("stop", "length", "content_filter", "sensitive") else "other",
            done,
            payload.get("max_tokens"),
            bool(channel.published),
            channel.recovered,
        )
