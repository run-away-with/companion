"""Compare deterministic intent rules offline without changing the application."""

import argparse
from collections import Counter
from difflib import SequenceMatcher
import json
from pathlib import Path
import re
from unicodedata import normalize

from app.strategy import CHANGE, QUOTED, REPORTED, SEPARATORS, decision, route_strategy


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "新数据集"
OLD_OUTPUT = ROOT / "结果/EXP-029-策略路由专项对照-2026-12-12.jsonl"
FRESH = DATA / "策略路由-无模型方法留出复测-2026-12-16.jsonl"

ACK = re.compile(r"^(?:那行|行(?:啊|吧)?|可以|成|好啊)\s*[,。 ]+")
REFER = re.compile(r"照([你我](?:刚才|刚刚|刚)?说的)(?:办|做|来)(?=(?:吧|就行)?[。.!? ]*$)")
ALIASES = (
    ("想个招", "帮我想个办法"),
    ("想个法子", "帮我想个办法"),
    ("让我从头讲", "先听我说"),
    ("让我说完", "先听我说完"),
)
TEMPLATES = {
    "listen": ("我只想说说", "先听我说完", "这会儿先听我讲", "不用给建议", "我想先吐槽一下"),
    "reflect": ("陪我理一理", "帮我梳理一下", "帮我想清楚为什么", "我想分清事实和猜测", "帮我看看各自的利弊"),
    "next_step": ("帮我想个办法", "能不能给我点建议", "给我一个开场白", "能帮我想个办法吗", "接下来我该怎么做"),
}
FUZZY_GUARD = re.compile(r"[不别没]|转述|引用|改口|等会儿|之后再|(?:先|再).{0,8}再")
PRESENT_LISTEN = re.compile(
    r"(?:让我|我想|我只想|我得先)(?:先)?(?:从头(?:讲|说)|把.{0,10}(?:讲完|说完)|先讲完)"
)
DELAY_ADVICE = re.compile(
    r"(?:法子|办法|建议|主意|方案).{0,8}(?:再问|再听|再谈|再聊|之后说)"
    r"|(?:过会儿|等会儿|晚点|等我.{0,8}(?:说完|讲完)).{0,8}(?:再问|再听|再聊|再谈|再商量|再给).{0,6}(?:法子|办法|建议|主意|方案)"
)
ADVICE_REQUEST = re.compile(
    r"(?:能不能|能否|可不可以|可以|帮我|给我|请|你能).{0,5}"
    r"(?:想|琢磨|找)(?:个|一个|点)?(?:招儿?|法子|路子)(?!牌|呼|募|聘)"
)
CAUSE_HYPOTHESIS = re.compile(
    r"我(?:在猜|猜|怀疑|总觉得|不确定|有点怀疑).{0,18}(?:是不是|会不会|是否|因为)"
    r".{0,14}(?:紧张|害怕|担心|不安|怕|焦虑|心慌|分心|委屈|介意|压力)"
)
ASK_OPINION = re.compile(r"(?:你怎么看|你怎么理解|你觉得呢|你看有(?:这|这个)可能吗|是这么回事吗)")
LOCAL_VETO = re.compile(r"(?:不(?:用|必|要|想|需要)|别|无需).{0,8}$")
LOCKED_SOURCES = {"explicit", "current", "continuation"}


def read_rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def normalize_ack(text):
    return ACK.sub("好,", normalize("NFKC", text).strip(), count=1)


def alias_result(args, baseline):
    if baseline.source in LOCKED_SOURCES:
        return baseline
    choice, text, preferences, history = args
    rewritten = normalize_ack(text)
    for spoken, canonical in ALIASES:
        rewritten = rewritten.replace(spoken, canonical)
    return route_strategy(choice, rewritten, preferences, history)


def fuzzy_result(args, baseline):
    if baseline.source in LOCKED_SOURCES:
        return baseline
    text = normalize("NFKC", args[1])
    if REPORTED.search(text) or QUOTED.search(text) or FUZZY_GUARD.search(text):
        return baseline
    clauses = [c.strip() for c in SEPARATORS.split(text)[::2] if 4 <= len(c.strip()) <= 50]
    if not clauses:
        return baseline
    scores = sorted(
        (max(SequenceMatcher(None, clause, phrase).ratio() for clause in clauses[-4:] for phrase in phrases), strategy)
        for strategy, phrases in TEMPLATES.items()
    )
    (score, strategy), (runner_up, _) = scores[-1], scores[-2]
    return decision(strategy, "current") if score >= .72 and score - runner_up >= .12 else baseline


def local_clauses(text):
    parts = SEPARATORS.split(text)
    for index in range(0, len(parts), 2):
        clause = parts[index].strip()
        introduced_as_quote = index >= 2 and parts[index-1] == ":" and REPORTED.search(parts[index-2])
        yield clause if clause and not (introduced_as_quote or REPORTED.search(clause)) else ""


def contextual_result(args, baseline):
    if baseline.source in LOCKED_SOURCES:
        return baseline
    choice, text, preferences, history = args
    rewritten = REFER.sub(r"按\1来", normalize_ack(text))
    result = route_strategy(choice, rewritten, preferences, history)
    if result.source in LOCKED_SOURCES:
        return result

    cleaned = QUOTED.sub(" ", rewritten)
    changes = list(CHANGE.finditer(cleaned))
    if changes:
        cleaned = cleaned[changes[-1].start():]
    clauses = list(local_clauses(cleaned))
    previous = ""
    candidates = []
    for clause in clauses:
        if not clause:
            previous = ""
            continue
        action = ADVICE_REQUEST.search(clause)
        if action and not LOCAL_VETO.search(clause[:action.start()]):
            candidates.append("next_step")
        listening = PRESENT_LISTEN.search(clause)
        if listening and not LOCAL_VETO.search(clause[:listening.start()]):
            candidates.append("listen")
        elif DELAY_ADVICE.search(clause):
            candidates.append("listen")
        if ASK_OPINION.search(clause) and (CAUSE_HYPOTHESIS.search(clause) or CAUSE_HYPOTHESIS.search(previous)):
            candidates.append("reflect")
        previous = clause
    return decision(candidates[-1], "current") if candidates else baseline


def input_cases():
    histories = {r["case_id"]: r["history"] for r in read_rows(DATA / "固定历史-输入.jsonl")}
    for row in read_rows(OLD_OUTPUT):
        if row["kind"] == "route":
            history = histories[row["case_id"]]
            yield "fixed", dict(id=row["case_id"], text=history[-1]["text"], history=history[:-1][-12:],
                                expected=row["expected"])
    for group, path in (("oral14", DATA / "策略路由-新说法复测-2026-12-16.jsonl"), ("fresh", FRESH)):
        for row in read_rows(path):
            yield group, {**row, "expected": [row["expected"]["strategy"]]}
    p7_replies = {
        (row["id"], row["turn"]): row["reply"]
        for row in read_rows(ROOT / "结果/EXP-029-策略路由-固定历史及P7复跑-2026-12-14.jsonl")
        if row["id"].startswith("P7-")
    }
    for row in read_rows(DATA / "策略路由-P7-答辩回放.jsonl"):
        history = [{"role":role,"text":text} for pair in row.get("history", []) for role,text in zip(("user","assistant"),pair)]
        preference = row.get("preference")
        for index, turn in enumerate(row["turns"], 1):
            if turn["reply_kind"] == "memory":
                # The frozen P7 memory turn stores the suggestion preference before ordinary chat.
                assert turn["text"] == "以后给我建议"
                preference = "next_step"
                continue
            yield "p7", dict(id=f"{row['id']}/{index}", text=turn["text"], history=history.copy(),
                             preference=preference, expected=[turn["strategy"]])
            history.extend(({"role":"user","text":turn["text"]},
                            {"role":"assistant","text":p7_replies[row["id"],index]}))


def run(output):
    counts = Counter()
    accuracy = Counter()
    regressions = Counter()
    methods = {"alias": alias_result, "fuzzy": fuzzy_result, "context": contextual_result}
    with output.open("x", encoding="utf-8") as out:
        for group, row in input_cases():
            pref = [{"kind":"preferred_strategy","value":row["preference"]}] if row.get("preference") else []
            args = (row.get("choice", "auto"), row["text"], pref, row.get("history", []))
            baseline = route_strategy(*args)
            outputs = {"current": baseline, **{name: method(args, baseline) for name,method in methods.items()}}
            expected = row["expected"]
            passed = {name: result.name in expected for name,result in outputs.items()}
            counts[group] += 1
            for name, correct in passed.items():
                accuracy[group,name] += correct
                regressions[group,name] += passed["current"] and not correct
            saved = dict(group=group, id=row["id"], expected=expected,
                         actual={name: {"strategy": r.name, "source":r.source} for name,r in outputs.items()},
                         passed=passed)
            out.write(json.dumps(saved,ensure_ascii=False)+"\n")
    for group, count in counts.items():
        print(group, count, {name: (accuracy[group,name], regressions[group,name]) for name in ("current", *methods)})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    run(parser.parse_args().output)
