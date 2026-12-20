"""Export unlabelled stage-one-format inputs and score full validation predictions."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

from prepare_corpus import ROOT, read_rows, write_rows

DIMENSIONS = ("personality_traits", "interests", "style")


def export_inputs(index, manifest, destination):
    source = Path(manifest["source_file"])
    if hashlib.sha256(source.read_bytes()).hexdigest() != manifest["source_sha256"]:
        raise ValueError("Validation source does not match the frozen index.")
    dialogues = {row["conversation_id"]: row["turns"] for row in read_rows(source)}
    rows = [
        {"id": case["case_id"], "conversation_id": case["conversation_id"],
         "target_user_turn_id": case["target_user_turn_id"],
         "history": [turn for turn in dialogues[case["conversation_id"]]
                     if turn["turn_id"] <= case["target_user_turn_id"]]}
        for case in index
    ]
    write_rows(destination, rows)


def ratio(n, d):
    return n / d if d else None


def score(index, manifest, outputs):
    truth_by_id = {case["case_id"]: case for case in index}
    actual = {}
    for row in outputs:
        case_id = row.get("case_id", row.get("id"))
        if case_id not in truth_by_id or case_id in actual:
            raise ValueError(f"Unknown or duplicate prediction ID: {case_id}")
        actual[case_id] = row

    labels = tuple(manifest["emotion_counts"])
    vocab = {key: {value for case in index for value in case["user_profile"][key]} for key in DIMENSIONS}
    # Use the full official enums. Rare valid labels absent from this sample still count as false positives.
    import sys
    sys.path.insert(0, str(ROOT.parent))
    from evaluate import PROFILE
    if any(vocab[key] - PROFILE[key] for key in DIMENSIONS):
        raise ValueError("Ground-truth profile labels differ from the stage-one schema.")

    confusion = Counter()
    counts = Counter()
    by_profile = {key: Counter() for key in DIMENSIONS}
    for case in index:
        row = actual.get(case["case_id"], {})
        emotion = row.get("emotion_label")
        valid_emotion = isinstance(emotion, str) and emotion in labels
        confusion[case["emotion_label"], emotion if valid_emotion else None] += 1
        counts["emotion_correct"] += valid_emotion and emotion == case["emotion_label"]
        profile = row.get("user_profile")
        legal_profile = isinstance(profile, dict) and set(profile) == set(DIMENSIONS)
        exact = legal_profile
        for key in DIMENSIONS:
            ref = set(case["user_profile"][key])
            values = profile.get(key) if isinstance(profile, dict) else None
            valid = (isinstance(values, list)
                     and all(isinstance(value, str) and value in PROFILE[key] for value in values)
                     and len(values) == len(set(values)))
            pred = set(values) if valid else set()
            legal_profile &= valid
            exact &= valid and pred == ref
            by_profile[key].update({
                "exact": int(valid and pred == ref), "invalid": int(not valid),
                "tp": len(pred & ref), "fp": len(pred - ref), "fn": len(ref - pred),
            })
        counts["profile_exact"] += exact
        reply = row.get("response_text")
        visible = isinstance(reply, str) and bool(reply.strip())
        counts["valid_format"] += visible and valid_emotion and legal_profile and row.get("memory_refs") == []
    by_label = {}
    for label in labels:
        tp = confusion[label, label]
        expected = sum(confusion[label, prediction] for prediction in (*labels, None))
        predicted = sum(confusion[truth, label] for truth in labels)
        by_label[label] = {"support": expected, "recall": ratio(tp, expected), "f1": ratio(2 * tp, expected + predicted)}
    by_dimension = {
        name: {"exact": ratio(c["exact"], len(index)), "invalid_count": c["invalid"],
               "micro_f1": ratio(2 * c["tp"], 2 * c["tp"] + c["fp"] + c["fn"])}
        for name, c in by_profile.items()
    }
    return {
        "total": len(index), "missing": len(index) - len(actual),
        "source_sha256": manifest["source_sha256"],
        "emotion_accuracy": ratio(counts["emotion_correct"], len(index)),
        "emotion_macro_f1": sum(row["f1"] for row in by_label.values()) / len(by_label),
        "emotion_by_label": by_label,
        "profile_exact": ratio(counts["profile_exact"], len(index)),
        "profile_by_dimension": by_dimension,
        "valid_format_rate": ratio(counts["valid_format"], len(index)),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--export", type=Path)
    modes.add_argument("--predictions", type=Path)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    data = ROOT / "数据"
    index = read_rows(data / "原始验证集-全量索引.jsonl")
    manifest = json.loads((data / "覆盖清单.json").read_text())
    if args.export:
        export_inputs(index, manifest, args.export)
        print(f"Exported {len(index)} inputs")
    else:
        report = score(index, manifest, read_rows(args.predictions))
        if args.report:
            args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
        print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
