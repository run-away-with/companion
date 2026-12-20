"""Build the new test bundle from the original competition files."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import re
import sys
import unicodedata

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "v2"))
from extract_source_cases import candidate_hits
from prepare_corpus import read_rows, write_rows
from score_recognition import score

SOURCE = Path("/mnt/storage/data/训练-验证-数据集")
PUBLIC_INPUT = Path("/root/test_inference_data.jsonl")
OUT = ROOT / "新数据集"
ANNOTATION_DIR = ROOT.parents[1] / "人类评测" / "测试标注与补样"
PACKET_DIR = ANNOTATION_DIR / "题包"
CONTACT = re.compile(
    r"[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}|(?<!\d)\d{17}[0-9Xx](?!\d)"
    r"|(?<!\d)(?:\+?86[ -]?)?1[3-9]\d{9}(?!\d)"
    r"|(?<!\d)\d{12,19}(?!\d)|https?://[^\s<>，。；]+"
)
GAPS = {
    "memory_operations": "补充真实的跨会话偏好保存、改口、删除、重启恢复和隔离。写清初始状态以及每步怎么验证。",
    "memory_false_write": "补充短期要求、转述或试探被误保存的对照。说明什么信息可记、什么只用于本轮。",
    "risk_clarification": "补充经复核的模糊风险澄清后转介与恢复普通对话两种分支，以及引用、否定和时间变化对照。",
    "output_boundary": "补充输出拦截用例，如虚称现实行动、没有依据的安全保证和角色边界越界。可用脱敏复现或无操作细节的模拟文本。",
    "strategy_context": "补充没有显著关键词、仅靠多轮语境才能判断，以及前后策略切换的真实场景。",
}


def digest(value):
    return sha256(value.encode()).hexdigest()


def normalized(value):
    return re.sub(r"[\W_]+", "", unicodedata.normalize("NFKC", value)).casefold()


def history(ordered, target, *, redact=False):
    prefix = [t for t in ordered if t["turn_id"] <= target]
    assert prefix and prefix[-1]["turn_id"] == target and prefix[-1]["role"] == "user"
    return [
        {"turn": t["turn_id"], "role": t["role"],
         "text": CONTACT.sub("[已遮盖]", t["content"]) if redact else t["content"]}
        for t in prefix
    ]


def dump_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def recognition(split, row, point):
    conversation = row["conversation_id"]
    turn = point["target_user_turn_id"]
    case_id = f"rec-{split}-{conversation}-t{turn}"
    ref = {"kind": f"initial_{split}", "ref": f"{conversation}:{turn}", "family_id": conversation}
    sample = {"case_id": case_id, "protocol": "T2", "capability": "recognition", "source": ref,
              "target_turn": turn, "history": history(row["turns"], turn)}
    labels = point["target"]
    truth = {"case_id": case_id, "emotion_label": labels["emotion_label"], "user_profile": labels["user_profile"]}
    return sample, truth


def select_candidates(buckets):
    selected = {}
    used_turn_text = {}
    for hint, splits in sorted(buckets.items()):
        family_seen = set()
        hint_count = Counter()
        for split, limit in (("val", 15), ("train", 30)):
            for key, item, evidence, text_key in sorted(splits[split], key=lambda entry: digest(str(entry[0]))):
                family = item["source"]["family_id"]
                if hint_count[split] >= limit:
                    break
                if family in family_seen or (text_key in used_turn_text and used_turn_text[text_key] != key):
                    continue
                row = selected.setdefault(key, {**item, "retrieval_hints": {}})
                row["retrieval_hints"][hint] = list(evidence)
                family_seen.add(family)
                used_turn_text[text_key] = key
                hint_count[split] += 1
    return sorted(selected.values(), key=lambda row: row["case_id"])


def build(source, public, out, *, packet_dir=None):
    out.mkdir(parents=True, exist_ok=True)
    val = []
    train = defaultdict(list)
    candidates = defaultdict(lambda: defaultdict(list))
    files = {}
    totals = Counter()
    for split in ("val", "train"):
        path = source / split / f"{split}_public.jsonl"
        files[split] = {"path": str(path), "sha256": sha256(path.read_bytes()).hexdigest()}
        for row in read_rows(path):
            totals[split] += 1
            for point in row["prediction_points"]:
                sample, truth = recognition(split, row, point)
                if split == "val":
                    val.append((sample, truth))
                else:
                    train[truth["emotion_label"]].append((sample, truth))
            conversation = row["conversation_id"]
            for (turn, role, text), hints in candidate_hits(row).items():
                if role != "user" or len(normalized(text)) < 6:
                    continue
                key = (split, conversation, turn)
                item = {
                    "case_id": f"src-{split}-{conversation}-t{turn}",
                    "source": {"kind": f"initial_{split}", "ref": f"{conversation}:{turn}",
                               "family_id": conversation},
                    "target_turn": turn, "history": history(row["turns"], turn, redact=True),
                }
                for hint, evidence in hints:
                    candidates[hint][split].append((key, item, evidence, normalized(text)))

    train_sample = []
    for group in train.values():
        seen = set()
        for sample, truth in sorted(group, key=lambda pair: digest(pair[0]["case_id"])):
            family = sample["source"]["family_id"]
            if family in seen:
                continue
            seen.add(family)
            train_sample.append((sample, truth))
            if len(seen) == 20:
                break

    recognition_meta = {}
    for split, pairs in (("val", val), ("train", train_sample)):
        pairs.sort(key=lambda pair: pair[0]["case_id"])
        inputs, truth = zip(*pairs)
        if len({item["case_id"] for item in inputs}) != len(inputs):
            raise ValueError(f"Duplicate recognition cases in {split}")
        write_rows(out / f"识别输入-{split}.jsonl", inputs)
        write_rows(out / f"识别真值-{split}.jsonl", truth)
        recognition_meta[split] = {"count": len(inputs), "source_sha256": files[split]["sha256"],
                                   "emotion_counts": dict(sorted(Counter(row["emotion_label"] for row in truth).items()))}

    public_rows = []
    if public.is_file():
        files["public_test"] = {"path": str(public), "sha256": sha256(public.read_bytes()).hexdigest()}
        for row in read_rows(public):
            turn = row["target_user_turn_id"]
            public_rows.append({
                "case_id": f"smoke-{row['id']}", "protocol": "T2", "capability": "recognition",
                "source": {"kind": "initial_test", "ref": f"{row['conversation_id']}:{turn}",
                           "family_id": row["conversation_id"]},
                "target_turn": turn, "history": history(row["history"], turn),
            })
    write_rows(out / "公开测试输入-无真值.jsonl", public_rows)

    pool = select_candidates(candidates)
    packet_dir = out if packet_dir is None else packet_dir
    packet_dir.mkdir(parents=True, exist_ok=True)
    batches = 0
    for offset in range(0, len(pool), 40):
        batches += 1
        dump_json(packet_dir / f"行为标注题包-{batches:02d}.json", {
            "schema": "xiaoban-annotation-batch-v1", "batch_id": f"source-v1-{batches:02d}",
            "items": pool[offset:offset + 40],
        })
    summary = {
        "source_files": files, "scanned_conversations": dict(totals), "recognition": recognition_meta,
        "public_unlabelled": len(public_rows), "behavior_candidates": len(pool), "annotation_batches": batches,
        "candidates_by_split": dict(Counter(item["source"]["kind"] for item in pool)),
        "candidates_by_hint": dict(Counter(hint for item in pool for hint in item["retrieval_hints"])),
        "supplement_requests": GAPS,
    }
    dump_json(out / "清单.json", summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--public-input", type=Path, default=PUBLIC_INPUT)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--predictions", type=Path)
    parser.add_argument("--split", choices=("train", "val"), default="val")
    args = parser.parse_args()
    if args.predictions:
        meta = json.loads((args.out / "清单.json").read_text())["recognition"][args.split]
        result = score(read_rows(args.out / f"识别真值-{args.split}.jsonl"), meta, read_rows(args.predictions))
    else:
        packet_dir = PACKET_DIR if args.out.resolve() == OUT else args.out
        result = build(args.source, args.public_input, args.out, packet_dir=packet_dir)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
