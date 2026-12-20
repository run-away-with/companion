"""解析 EXP-029 外层 JSON，避免把内层字符串误当回复字段。"""

import json
import re

from app.contracts import GenerationLimit, ModelFailure

_FIELDS = {"response_text", "emotion_label", "memory_refs", "user_profile"}
# Observed final punctuation only. Never ignore prose, another object or a field.
_SUFFIX = re.compile(r"[)）。，,;；.!！]{1,3}")
_FENCE = re.compile(r"^\x60{3}(?:json)?[ \r\n\t]*", re.I)
_PARTIAL_ESCAPE = re.compile(r"\\u[0-9a-fA-F]{0,3}$")


def unique_object(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("duplicate key")
    return obj


def _invalid(*_):
    raise ValueError("invalid envelope")


def _metadata(pairs):
    obj = unique_object(pairs)
    if "response_text" in obj:
        _invalid()
    return obj


_DEC = json.JSONDecoder(object_pairs_hook=_metadata, parse_constant=_invalid)


def _at_eof(err, raw):
    return (
        err.pos == len(raw)
        or err.msg.startswith("Unterminated string")
        or (err.msg.startswith("Invalid \\u") and _PARTIAL_ESCAPE.search(raw))
    )


def _partial_metadata(raw):
    # A cut auxiliary container may end mid-list or mid-string. Inspect complete
    # keys even when the outer dictionary never closed (including escaped names).
    frames = []
    i = 0
    while i < len(raw):
        c = raw[i]
        if c == '"':
            try:
                token, i = _DEC.raw_decode(raw, i)
            except json.JSONDecodeError as exc:
                if not _at_eof(exc, raw):
                    _invalid()
                return
            if raw[i:].lstrip().startswith(":"):
                if not frames or token == "response_text" or token in frames[-1]:
                    _invalid()
                frames[-1].add(token)
        else:
            if c in "[{":
                frames.append(set())
            elif c in "]}":
                if not frames:
                    _invalid()
                frames.pop()
            i += 1


def _read(raw, finish):
    if not isinstance(raw, str) or len(raw) > 65536 or "\ufffd" in raw:
        _invalid()
    src = raw.strip()
    fence = _FENCE.match(src)
    if fence:
        src = src[fence.end() :].rstrip()
        if src.endswith(chr(96) * 3):
            src = src[:-3].rstrip()
        elif finish == "stop":
            _invalid()
    if not src:
        return None, True
    if src[0] != "{":
        # 模型偶发在 JSON 前附带一句说明，只解析 JSON 内的 response_text。
        start = src.find("{")
        if start < 0:
            if finish is None:
                return None, True
            _invalid()
        src = src[start:]

    def skip(pos):
        while pos < len(src) and src[pos] in " \r\n\t":
            pos += 1
        return pos

    pos = skip(1)
    body = None
    seen = set()
    while pos < len(src):
        if src[pos] != '"':
            if body is not None:
                return body, True
            _invalid()
        try:
            key, pos = _DEC.raw_decode(src, pos)
        except json.JSONDecodeError as exc:
            if body is not None:
                return body, True
            if _at_eof(exc, src):
                return None, True
            _invalid()
        except ValueError:
            if body is not None:
                return body, True
            raise
        if key == "response_text" and body is not None:
            _invalid()
        if body is None:
            if key not in _FIELDS or key in seen:
                _invalid()
            seen.add(key)
        pos = skip(pos)
        if pos == len(src):
            break
        if src[pos] != ":":
            if body is not None:
                return body, True
            _invalid()
        pos = skip(pos + 1)
        if pos == len(src):
            break
        if key == "response_text" and body is None and src[pos] != '"':
            _invalid()
        try:
            value, pos = _DEC.raw_decode(src, pos)
        except json.JSONDecodeError as exc:
            if body is not None:
                return body, True
            if not _at_eof(exc, src):
                _invalid()
            if key == "response_text":
                if finish is None and exc.msg.startswith("Unterminated string"):
                    # Temporary decoding only. A final reply always comes from raw_decode.
                    prefix = json.loads(src[pos:] + '"')
                    prefix.encode("utf-8")
                    return prefix.lstrip(), True
                return None, True
            _partial_metadata(src[pos:])
            break
        except ValueError:
            if body is not None:
                return body, True
            raise
        if key == "response_text":
            value.encode("utf-8")
            body = value.lstrip()
            if not body:
                _invalid()
        pos = skip(pos)
        if pos == len(src):
            break
        # Some stop responses close the object with a single ')' instead of '}'.
        # Match the entire remaining suffix only, never guess a string delimiter.
        if body is not None and src[pos:] in (")", "）"):
            return body, True
        if src[pos] == "}":
            tail = src[pos + 1 :].strip()
            if body is None:
                _invalid()
            if tail and not _SUFFIX.fullmatch(tail):
                # 正文已完整闭合，后续无效字符不再影响回复。
                return body, True
            return body, bool(tail)
        if src[pos] != ",":
            if body is not None:
                return body, True
            _invalid()
        pos = skip(pos + 1)
        if src[pos:] == "}" and body:
            return body, True
    return body, True


def prefix_value(raw):
    """Withhold all ambiguous, malformed or undecodable chunks."""
    try:
        return _read(raw, None)[0]
    except (ValueError, RecursionError, TypeError):
        return None


def validated(raw, finish):
    """Return a unique closed root string and whether a repair was needed."""
    if finish not in ("stop", "length"):
        raise ModelFailure("result", "unsupported_finish")
    try:
        body, repaired = _read(raw, finish)
    except (ValueError, RecursionError, TypeError):
        raise ModelFailure("result", "invalid_stream_result") from None
    if not body:
        if finish == "length":
            raise GenerationLimit("output_limit")
        raise ModelFailure("result", "incomplete_response_text")
    return body, repaired or finish == "length"
