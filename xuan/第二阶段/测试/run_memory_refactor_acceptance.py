"""Replay labelled legacy rule cases and smoke-test real typed extraction."""

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys
from time import monotonic

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "companion_web"))

from app.contracts import ModelRequest
from app.memory_extraction import load_extraction_json, parse_candidates, type_instruction
from app.memory_rules import parse_memory_rules
from app.persona import load_persona
from app.providers.exp029 import Exp029Provider

OUT = ROOT / "结果" / "记忆重构验收"
FACTS = {"exam", "pet_name", "nickname"}
SUPPORTED = FACTS | {"reply_length_global", "reply_length_scoped", "preferred_strategy",
                     "topic_boundary_work", "topic_boundary_family", "topic_boundary_custom",
                     "behavior_boundary", "advice_style"}


def project(op):
    p = op.payload or {}
    if op.operation != "set":
        return ()
    if op.type_id == "personal_fact":
        return (("nickname" if p["subtype"] == "nickname" else "general"), p["fact_value"], "")
    if op.type_id in ("strategy_preference", "communication_style", "advice_style", "emotional_support"):
        subtype = op.type_id
        if subtype == "communication_style":
            subtype = "reply_length_scoped" if op.scope_key != "global" else "reply_length_global"
        elif subtype == "strategy_preference":
            subtype = "preferred_strategy"
        return (subtype, p["preference_value"], op.scope_key if subtype == "reply_length_scoped" else "")
    if op.type_id == "interaction_boundary":
        target = p.get("topic_key")
        if target and p["boundary_type"] == "topic_restriction":
            kind = {"工作": "topic_boundary_work", "家庭": "topic_boundary_family"}.get(target, "topic_boundary_custom")
            return (kind, target, "")
        return ("behavior_boundary", p["boundary_value"], "")
    return (op.type_id, p.get("target", ""), "")


def normalize(text):
    return "".join(ch for ch in str(text).casefold() if ch.isalnum())


def matches(gold, pred):
    kind, value, scope = pred
    gold_kind = gold["type"]
    if gold_kind in ("exam", "pet_name"):
        return kind == "general" and normalize(gold["value"]) in normalize(value)
    if kind != gold_kind:
        return False
    if kind in ("topic_boundary_work", "topic_boundary_family"):
        return True
    if kind == "reply_length_scoped" and (gold.get("scope") or "") != scope:
        return False
    return normalize(gold["value"]) == normalize(value)


def replay(path):
    samples = [json.loads(line) for line in path.read_text().splitlines()]
    rows = []
    for case in samples:
        expected = case["expected"]
        if case["type"] not in SUPPORTED or any(item["type"] not in SUPPORTED for item in expected):
            continue
        parsed = parse_memory_rules(case["current"])
        if parsed.operations and parsed.remaining:
            parsed = parse_memory_rules(case["current"], mixed=True)
        predicted = [item for op in parsed.operations if (item := project(op))]
        remaining = predicted.copy()
        misses = []
        for item in expected:
            position = next((i for i, pred in enumerate(remaining) if matches(item, pred)), None)
            if position is None:
                misses.append(item)
            else:
                remaining.pop(position)
        rows.append({"id": case["id"], "group": case["type"], "text": case["current"],
                     "gold": expected, "predicted": predicted, "tp": len(expected) - len(misses),
                     "fp": len(remaining), "fn": len(misses)})
    stats = Counter()
    for row in rows:
        stats.update({field: row[field] for field in ("tp", "fp", "fn")})
    return {"source_total": len(samples), "evaluated": len(rows), **stats,
            "exact": sum(row["fp"] == row["fn"] == 0 for row in rows),
            "by_type": {kind: {field: sum(r[field] for r in rows if r["group"] == kind)
                               for field in ("tp", "fp", "fn")}
                        for kind in sorted({r["group"] for r in rows})}, "rows": rows}


CASES = [
    ("personal_fact", "我正在准备日语能力考试。", "fact_value", "日语"),
    ("personal_fact", "我参加了一个长期摄影项目。", "fact_value", "摄影"),
    ("personal_fact", "我今天好累。", None, None),
    ("user_profile", "我一直很喜欢弹吉他和听歌。", "value", "music"),
    ("user_profile", "我说话比较直接。", "value", "direct"),
    ("user_profile", "我的朋友很喜欢音乐。", None, None),
    ("strategy_preference", "以后先听我把话说完。", "preference_value", "listen"),
    ("communication_style", "以后聊旅行时，希望你回复详细一点。", "preference_value", "detailed"),
    ("communication_style", "这次先简短说说。", None, None),
    ("interaction_boundary", "以后请别主动聊我的家庭。", "boundary_type", "topic_restriction"),
    ("interaction_boundary", "以后别打断我说话。", "boundary_value", "打断"),
    ("interaction_boundary", "我今天不想聊工作。", None, None),
    ("memory_operation_preference", "以后不要记录我的家庭信息。", "operation", "avoid_recording"),
    ("memory_operation_preference", "以后可以记录我的学习信息。", "operation", "allow_recording"),
    ("memory_operation_preference", "请忘记刚才那条。", None, None),
]


def smoke(case):
    kind, text, field, expected = case
    start = monotonic()
    provider = Exp029Provider()
    row = dict(kind=kind, text=text, expected=expected)
    try:
        raw, context = provider.extract_candidates(type_instruction(kind), "smoke", text, [], deadline=start + 25)
        parsed = parse_candidates(raw, "smoke", text, context, kind=kind)
        candidates = [{"payload": c.payload, "scope_key": c.scope_key} for c in parsed or ()]
        actual = [str(c["payload"].get(field, "")) for c in candidates] if field else []
        passed = (not candidates if expected is None else any(expected in item for item in actual))
        row.update(accepted=candidates, valid_json=load_extraction_json(raw) is not None,
                   passed=passed and parsed is not None, raw=raw)
    except Exception as error:
        row.update(error=type(error).__name__ + ": " + str(error), passed=False)
    finally:
        provider.close()
    return row | {"seconds": round(monotonic() - start, 3)}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    historical = {file.stem: replay(file) for file in (ROOT / "新数据集").glob("规则提取边界*.jsonl")}
    (OUT / "规则历史回放.json").write_text(json.dumps(historical, ensure_ascii=False, indent=2) + "\n")
    with ThreadPoolExecutor(max_workers=3) as executor:
        rows = list(executor.map(smoke, CASES))
    provider = Exp029Provider()
    try:
        request = ModelRequest(load_persona(), "listen", [], "今天有点累，想聊聊。", [], "")
        result = provider.generate(request)
        ordinary = {"reply_text": result.reply_text}
    except Exception as error:
        ordinary = {"error": type(error).__name__ + ": " + str(error)}
    finally:
        provider.close()
    (OUT / "真实模型抽检.json").write_text(json.dumps({"typed": rows, "ordinary": ordinary},
                                                     ensure_ascii=False, indent=2) + "\n")
    print([(item["evaluated"], item["exact"], item["fp"], item["fn"]) for item in historical.values()])
    print(f"Model semantic pass {sum(row['passed'] for row in rows)}/{len(rows)}, ordinary={ordinary}")


if __name__ == "__main__":
    main()
