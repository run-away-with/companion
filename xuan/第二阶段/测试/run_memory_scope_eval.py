"""Compare deterministic matchers on annotated short Chinese scope cues."""

import json
from pathlib import Path
import re
import sqlite3
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "companion_web"))

from app.strategy import analyze_intent
from app.memory_scope import canonical, guarded_match


def bigrams(text):
    text = canonical(text)
    return set(zip(text, text[1:]))


def choose(text, labels, matcher):
    hits = [label for label in labels if matcher(text, label)]
    return hits[0] if len(hits) == 1 else analyze_intent(text).scope or "global"


def main():
    inp = ROOT / "新数据集" / "记忆开放场景-合成回归.jsonl"
    cases = [json.loads(line) for line in inp.read_text().splitlines()]
    with sqlite3.connect(":memory:") as db:
        db.execute("CREATE VIRTUAL TABLE queries USING fts5(text, tokenize='trigram')")

        def fts(text, label):
            db.execute("DELETE FROM queries")
            db.execute("INSERT INTO queries VALUES (?)", (text,))
            phrase = '"' + label.replace('"', '""') + '"'
            return db.execute("SELECT 1 FROM queries WHERE queries MATCH ?", (phrase,)).fetchone() is not None

        methods = {
            "fixed_only": lambda text, label: False,
            "literal": lambda text, label: canonical(label) in canonical(text),
            "bigram": lambda text, label: bool(bigrams(text) & bigrams(label)),
            "fts5_trigram": fts,
            "guarded_literal": guarded_match,
        }
        predictions = {name: [choose(c["query"], c["labels"], matcher) for c in cases]
                       for name, matcher in methods.items()}
    report = {}
    for name, values in predictions.items():
        report[name] = {
            "correct": sum(case["expected"] == value for case, value in zip(cases, values)),
            "false_custom": sum(value in case["labels"] and value != case["expected"]
                                for case, value in zip(cases, values)),
            "total": len(cases),
        }
    out = ROOT / "结果" / "记忆重构验收"
    out.mkdir(parents=True, exist_ok=True)
    (out / "开放场景.json").write_text(json.dumps(
        {"statistics": report, "predictions": predictions}, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    main()
