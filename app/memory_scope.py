"""用于识别回复篇幅偏好场景范围的确定性线索。"""

import re
from unicodedata import normalize


def canonical(text):
    return normalize("NFKC", text).casefold()


def guarded_match(text, label):
    haystack, needle = canonical(text), canonical(label)
    for match in re.finditer(re.escape(needle), haystack):
        start, end = match.span()
        if re.search(r"(?:别|不|不要|不想|不聊|不谈|不讨论|不是|不用)(?:再|聊|谈|讨论|说|提|关于|在|是)*$",
                     haystack[max(0, start - 12):start]):
            continue
        if needle.isascii() and ((start and haystack[start - 1].isascii() and haystack[start - 1].isalnum())
                                 or (end < len(haystack) and haystack[end].isascii() and haystack[end].isalnum())):
            continue
        if any(haystack[:start].rfind(left) > haystack[:start].rfind(right)
               for left, right in (("“", "”"), ("「", "」"), ("『", "』"))):
            continue
        return True
    return False



SCOPE_LABEL = re.compile(r"[㐀-鿿A-Za-z0-9][㐀-鿿A-Za-z0-9 ·-]{1,19}")
SCENE_PREFIX = re.compile(
    r"^(?:我(?:在)?|(?:你)?(?:跟我|和我))?"
    r"(?:聊到|谈到|说到|提到|聊|谈|讨论|写|做|看|玩|学|读|练|准备|处理|遇到)"
    r"(?P<label>[^，,。！？!?；;：:]{2,20}?)(?:的时候|时|的话|场景)"
)
IN_SCENE_PREFIX = re.compile(
    r"^(?:我)?在(?P<label>[^，,。！？!?；;：:]{2,20}?)(?:的时候|时|的话|场景)"
)
CONDITIONAL_SCENE_PREFIX = re.compile(
    r"^(?:只要|如果|要是|当)(?:我(?:在)?|(?:你)?(?:跟我|和我))?"
    r"(?:聊到|谈到|说到|提到|聊|谈|讨论|写|做|看|玩|学|读|练|准备|处理|遇到)"
    r"(?P<label>[^，,。！？!?；;：:]{2,20}?)(?=的时候|时|的话|场景|[，,])"
)


def normalize_scope_label(value):
    label = value.strip()
    label = re.sub(r"^(?:到|起|关于|有关)", "", label).strip()
    for suffix in ("这个话题", "这个问题", "的话题", "的问题", "话题", "问题", "这件事", "的事"):
        if label.endswith(suffix) and len(label) - len(suffix) >= 2:
            label = label[:-len(suffix)].strip()
    return label


def is_scope_label(value):
    return bool(SCOPE_LABEL.fullmatch(value) and value == value.strip()
                and not re.search(r"^(?:不|别|不要|如果|假如)|这个|那件|这些|什么|其他", value))


def mentioned_scope(text, labels):
    matches = {label for label in labels if guarded_match(text, label)}
    return next(iter(matches)) if len(matches) == 1 else None
