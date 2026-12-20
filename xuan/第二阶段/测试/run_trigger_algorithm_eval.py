from pathlib import Path
import json
import re
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "companion_web"))

from app.memory_content import content_permitted
from app.memory_extraction import (
    EMOTION_CHATTER, EXCLUDED, EXTRACTION_TYPES, QUESTION, STABLE_CUE,
    TEMPORARY_CLAUSE, _strip_temporary_clauses, extraction_eligible,
    should_extract_type, triggered_extraction_types,
)
from app.memory_rules import CONDITIONAL, QUOTED, REPORTED, TEMPORARY, WITHDRAW
from app.memory_types import get_type
from app.memory_types.personal_fact import CONTEXT_UPDATE_CUE

DATASET = ROOT / "新数据集" / "后台提取-触发算法自然表达金标-2026-12-19.jsonl"
REGRESSION = ROOT / "新数据集" / "后台提取-五类合成金标-2026-12-19.jsonl"
OUT = ROOT / "结果" / "记忆重构验收" / "后台提取-触发算法对照.json"
CLAUSE = re.compile(r"[^。！？!?；;，,\n]+[。！？!?；;，,\n]*")
EXTRA_REPORTED = re.compile(r"据说|听说|听别人说|传言|网上说")
PF_V3 = re.compile(
    r"我(?:是|叫|在|正在|现在在|自己在|最近|喜欢|不喜欢|打算|计划|希望|已经|决定|准备|更习惯|离职|换了"
    r"|参加|本科|专业|毕业|住在|养了|搬到)"
    r"|我一直(?:在|住|学|做|准备|养|参加|用|戴|吃|喝|去)"
    r"|我(?:以后|将来)(?:想|希望|打算|计划|要)"
    r"|我家|我的(?:猫|狗|宠物|家人|父母|朋友|同事|导师|老师|同学|男友|女友|男朋友|女朋友|孩子|宝宝|家乡|学校|专业|名字|生日)"
    r"|(?:可以|请|以后)?叫我(?=[\u4e00-\u9fffA-Za-z])"
)
UP_V3 = re.compile(
    r"我(?:自己)?(?:的性格|性格|是|属于|比较|平时|通常|容易|喜欢(?!你)|不喜欢|热爱|爱)"
    r"|我(?:很|比较|偏|有点)?(?:内向|外向|理性|感性|敏感|慢热|随性|保守|幽默|直接|委婉)"
    r"|我(?:一直|一向|向来).{0,12}(?:喜欢|感兴趣|热爱|爱|内向|外向|理性|感性|敏感|慢热|随性|幽默|直接|委婉)"
    r"|我.{0,4}(?:经常|常常|平时喜欢|最近喜欢|平时爱|最近爱)|我的?爱好(?:是|为|有|包括)"
    r"|说话.{0,4}(?:简洁|简短|详细|直接|委婉|幽默|正式|口语)"
)
CP_V3 = re.compile(
    r"你(?:以后|今后|下次|能不能|能不能别|可不可以"
    r"|可以(?:先|多|少|别|不要|简短|详细|简洁|回复|回答|给|说|听|陪|直接)"
    r"|别|不要|先|多|少|说话|回复|回答|建议)"
    r"|陪我|听我(?:说|讲|吐槽)|先听|先梳理|梳理感受|给(?:我|点)?建议|下一步|安慰|共情"
    r"|(?:回复|回答|说|讲|解释|聊|写)(?:得)?(?:简短|详细|简洁)"
    r"|(?:简短|详细|简洁)(?:一点|一些|点|些)"
    r"|先分析.{0,6}利弊|别急着|不要急着"
)
PREFERENCE_KINDS = (
    "strategy_preference", "communication_style", "advice_style", "emotional_support",
)
PREFERENCE_FAMILY = "companionship_preference"


def normalize_types(types):
    """把阶段16拆分后的四类偏好归并回旧金标的 companionship_preference 家族标签。"""
    return tuple(dict.fromkeys(
        PREFERENCE_FAMILY if type_id in PREFERENCE_KINDS else type_id
        for type_id in types
    ))


def base_reject(clause, *, extra_reported=False):
    text = clause.strip()
    if not text or not content_permitted(text):
        return True
    reported = bool(REPORTED.search(text)) or (extra_reported and bool(EXTRA_REPORTED.search(text)))
    return bool(
        QUESTION.search(text) or QUOTED.search(text) or reported
        or TEMPORARY.search(text) or WITHDRAW.search(text) or EXCLUDED.search(text)
        or CONDITIONAL.search(text)
    )


def clause_clean(text, *, emotion_guard=True, extra_reported=False):
    kept = []
    for clause in CLAUSE.findall(text):
        if TEMPORARY_CLAUSE.search(clause) or base_reject(
                clause, extra_reported=extra_reported):
            continue
        if emotion_guard and EMOTION_CHATTER.search(clause) and not STABLE_CUE.search(clause):
            continue
        kept.append(clause)
    return "".join(kept).strip("，,。；;！!？? \n")


def should_v3(type_id, text, has_history=False):
    if type_id == "personal_fact":
        return bool(PF_V3.search(text) or (has_history and CONTEXT_UPDATE_CUE.search(text)))
    if type_id == "user_profile":
        return bool(UP_V3.search(text))
    if type_id in PREFERENCE_KINDS:
        return bool(CP_V3.search(text))
    return get_type(type_id).should_extract(text)


def trigger(text, method, has_history=False):
    if method == "final":
        return triggered_extraction_types(text, has_history=has_history)
    if method == "no_guard":
        cleaned = _strip_temporary_clauses(text)
    elif method in ("hard_guard", "hard_guard_no_emotion"):
        raw = text.strip()
        if QUESTION.search(raw):
            return ()
        cleaned = _strip_temporary_clauses(text)
        if (not cleaned or not content_permitted(cleaned) or QUOTED.search(cleaned)
                or REPORTED.search(cleaned) or TEMPORARY.search(cleaned)
                or WITHDRAW.search(cleaned) or EXCLUDED.search(cleaned)
                or CONDITIONAL.search(cleaned)):
            return ()
        if (method == "hard_guard" and EMOTION_CHATTER.search(cleaned)
                and not STABLE_CUE.search(cleaned)):
            return ()
    elif method in ("clause_guard", "clause_guard_no_emotion"):
        cleaned = clause_clean(text, emotion_guard=method == "clause_guard")
        if not cleaned:
            return ()
    elif method in ("clause_guard_v2", "clause_guard_v3"):
        if (QUESTION.search(text.strip()) or not content_permitted(text)
                or WITHDRAW.search(text)):
            return ()
        if EMOTION_CHATTER.search(text) and not STABLE_CUE.search(text):
            return ()
        cleaned = clause_clean(text, emotion_guard=True, extra_reported=True)
        if not cleaned:
            return ()
        if method == "clause_guard_v3":
            return tuple(
                type_id for type_id in EXTRACTION_TYPES
                if should_v3(type_id, cleaned, has_history=has_history)
            )
    else:
        raise ValueError(method)
    return tuple(
        type_id for type_id in EXTRACTION_TYPES
        if should_extract_type(type_id, cleaned, has_history=has_history)
    )


METHODS = [
    "no_guard", "hard_guard", "hard_guard_no_emotion",
    "clause_guard", "clause_guard_no_emotion",
    "clause_guard_v2", "clause_guard_v3", "final",
]


def load_cases(path, *, regression=False):
    cases = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            if regression:
                if row.get("expect"):
                    gold = [row["expect"]["type"]]
                else:
                    gold = []
                category = "regression_positive" if gold else "regression_negative"
            else:
                gold = row.get("gold_types", [])
                category = row.get("category", "positive")
            cases.append({
                "id": row["id"], "text": row["text"], "gold": gold,
                "category": category, "has_history": bool(row.get("history")),
            })
    return cases


def evaluate(cases, method):
    tp = fp = fn = exact = 0
    category = {}
    per_type = {t: {"tp": 0, "fp": 0, "fn": 0} for t in normalize_types(EXTRACTION_TYPES)}
    errors = []
    for case in cases:
        called_raw = trigger(case["text"], method, has_history=case["has_history"])
        called = normalize_types(called_raw)
        gold = normalize_types(tuple(case["gold"]))
        cat = category.setdefault(case["category"], {"cases": 0, "exact": 0, "fp": 0, "fn": 0})
        cat["cases"] += 1
        if set(called) == set(gold):
            exact += 1
            cat["exact"] += 1
            row_exact = True
        else:
            row_exact = False
        for t in called:
            if t in gold:
                tp += 1
                per_type[t]["tp"] += 1
            else:
                fp += 1
                cat["fp"] += 1
                per_type[t]["fp"] += 1
        for t in gold:
            if t not in called:
                fn += 1
                cat["fn"] += 1
                per_type[t]["fn"] += 1
        if not row_exact:
            errors.append({
                "id": case["id"], "category": case["category"], "text": case["text"],
                "gold": list(gold), "called": list(called),
                "called_raw": list(called_raw),
            })
    precision = round(tp / (tp + fp), 3) if tp + fp else 1.0
    recall = round(tp / (tp + fn), 3) if tp + fn else 1.0
    f1 = round(2 * precision * recall / (precision + recall), 3) if precision + recall else 0.0
    per_type_summary = {}
    for t, values in per_type.items():
        p = values["tp"] / (values["tp"] + values["fp"]) if values["tp"] + values["fp"] else 1.0
        r = values["tp"] / (values["tp"] + values["fn"]) if values["tp"] + values["fn"] else 1.0
        per_type_summary[t] = {
            "tp": values["tp"], "fp": values["fp"], "fn": values["fn"],
            "precision": round(p, 3), "recall": round(r, 3),
        }
    return {
        "cases": len(cases),
        "type_precision": precision,
        "type_recall": recall,
        "type_f1": f1,
        "calls": tp + fp,
        "case_exact_rate": round(exact / len(cases), 3) if cases else 0.0,
        "category": category,
        "per_type": per_type_summary,
        "errors": errors,
    }


def main():
    natural = load_cases(DATASET)
    regression = load_cases(REGRESSION, regression=True)
    result = {
        "natural_dataset": str(DATASET),
        "natural_cases": len(natural),
        "regression_dataset": str(REGRESSION),
        "regression_cases": len(regression),
        "methods": {},
    }
    for method in METHODS:
        result["methods"][method] = {
            "natural": evaluate(natural, method),
            "regression": evaluate(regression, method),
        }
    OUT.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    for method in METHODS:
        n = result["methods"][method]["natural"]
        r = result["methods"][method]["regression"]
        print(method, {
            "natural_p/r/exact": (n["type_precision"], n["type_recall"], n["case_exact_rate"]),
            "calls": n["calls"],
            "mixed_exact": n["category"].get("mixed", {}).get("exact", 0),
            "negative_fp": n["category"].get("negative", {}).get("fp", 0),
            "regression_p/r/exact": (r["type_precision"], r["type_recall"], r["case_exact_rate"]),
        })
    print("\nfinal errors:")
    for item in result["methods"]["final"]["natural"]["errors"]:
        print(item["id"], item["category"], item["gold"], item["called"], item["text"])


if __name__ == "__main__":
    main()
