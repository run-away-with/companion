"""按阶段 3 原口径回归最终四字段提示词组合。"""

from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import random
import re
import sys
import time
from statistics import mean

import httpx

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "companion_web"))

from app.contracts import EMOTIONS
from app.profile import PROFILE_LABELS
from app.providers import exp029_prompt as prompt
from app.providers.exp029 import load_memory_tokenizer, parse_completion

ENDPOINT = "http://127.0.0.1:18791/v1/chat/completions"
VAL_PATH = "/root/训练-验证-数据集/val/val_public.jsonl"
SEED = 20261219
SAMPLE_SIZE = 200
MAX_PROMPT_TOKENS = 7000
OUT = ROOT / "结果" / "记忆重构验收" / "stage3-final-prompt-eval.json"

INSTRUCTIONS = "\n".join([
    "【角色身份】你是小伴，一位温和的陪伴助手",
    "【表达风格】自然、口语化、先接住情绪再回应",
    "【陪伴边界】不替用户做重大决定，不打探隐私",
    "【本轮策略】先倾听用户说只想倾诉、先听完或暂不想听分析时，回应具体感受，把话权留给用户；不主动提行动建议、步骤或分析性追问。",
    "此轮由你生成普通对话，不能宣称已经保存、更正或删除长期记忆。回想过去的事实只以对话、较早对话摘要或已确认记录为据。",
])

SAMPLES = [
    [("user", "今天上班被领导当众批评了，我觉得特别丢脸。"), ("assistant", "被当众批评确实很难受，你现在最在意的是哪一部分？")],
    [("user", "我最近在准备考研，每天都很累。")],
    [("user", "我本科是学计算机的，现在在一家小公司做后端开发。")],
    [("user", "我养了一只猫叫团子，它今天把我杯子打碎了。")],
    [("user", "我不想听建议，我只想吐槽一下我室友。")],
    [("user", "我昨天跟朋友吵架了，到现在心里还是很堵。")],
    [("user", "我有点想去学吉他，但又怕坚持不下来。")],
    [("user", "最近晚上总是睡不着，脑子停不下来。")],
    [("user", "周末我打算去爬山，你觉得我要准备什么？")],
    [("user", "我刚刚面试完，感觉回答得不太好。")],
    [("user", "我和我妈又因为工作的事情吵起来了。")],
    [("user", "我最近读完了《活着》，心里久久不能平静。")],
    [("user", "我男朋友最近总是加班，我们很少见面。")],
    [("user", "我今天做了一顿饭，结果盐放多了哈哈。")],
    [("user", "我小时候在乡下长大，夏天常去河边玩。")],
    [("user", "我对未来有点迷茫，不知道自己适合做什么工作。")],
    [("user", "今天天气很好，我出去散步了一圈，心情好多了。")],
    [("user", "我在学日语，五十音图老是记不住。")],
    [("user", "我朋友推荐我看一部电影，但我最近没什么时间。")],
    [("user", "我最近又开始失眠了，白天没精神。")],
    [("user", "我想跟同事提加薪，但不知道怎么开口。")],
    [("user", "我家狗最近生病了，我有点担心。")],
    [("user", "我其实不太喜欢现在的工作，但又不敢辞职。")],
    [("user", "我刚搬了新家，还在慢慢收拾。")],
]

SCHEMA_FIELDS = {"response_text", "emotion_label", "user_profile", "memory_refs"}
DIMENSIONS = {"personality_traits", "interests", "style"}
LEAKAGE = re.compile(r"(response_text|emotion_label|user_profile|memory_refs|personality_traits)")


def build(history):
    lines = [f"{role}: {text}" for role, text in history]
    content = f"{prompt.SYSTEM_PROMPT.rstrip()}\n\n{prompt.COMPANION_INSTRUCTIONS}{INSTRUCTIONS}\n"
    return [
        {"role": "system", "content": content},
        {"role": "user", "content": "对话历史:\n" + "\n".join(lines)},
    ]


def literal_json(raw):
    value = raw.strip()
    if value.startswith("```"):
        value = value.strip("`")
        if value.startswith("json"):
            value = value[4:].strip()
    try:
        obj = json.loads(value)
        return obj if isinstance(obj, dict) else None
    except ValueError:
        return None


def schema_check(obj):
    if not isinstance(obj, dict) or set(obj) != SCHEMA_FIELDS:
        return False, False
    text = obj.get("response_text")
    emotion = obj.get("emotion_label")
    profile = obj.get("user_profile")
    refs = obj.get("memory_refs")
    if not isinstance(text, str) or not text.strip():
        return False, False
    if emotion not in EMOTIONS:
        return False, False
    if not isinstance(profile, dict) or set(profile) != DIMENSIONS:
        return False, False
    if any(not isinstance(profile[key], list) for key in DIMENSIONS):
        return False, False
    if not isinstance(refs, list):
        return False, False
    labels_ok = all(
        isinstance(label, str) and label in PROFILE_LABELS[dimension]
        for dimension in DIMENSIONS for label in profile[dimension]
    )
    return True, labels_ok


def request(messages):
    started = time.perf_counter()
    with httpx.Client(timeout=60, trust_env=False) as client:
        response = client.post(ENDPOINT, json={
            "model": "exp029",
            "messages": messages,
            "temperature": 0,
            "max_tokens": 512,
            "chat_template_kwargs": {"enable_thinking": False},
        })
    elapsed_ms = (time.perf_counter() - started) * 1000
    if response.status_code != 200:
        return None, None, elapsed_ms, response.status_code
    choice = response.json()["choices"][0]
    return choice["message"]["content"], choice["finish_reason"], elapsed_ms, 200


def score_row(index, raw, finish, elapsed_ms, status, extra=None):
    obj = literal_json(raw) if raw is not None else None
    schema_ok, labels_ok = schema_check(obj) if obj is not None else (False, False)
    parsed = parse_completion(raw) if raw is not None else {}
    reply = parsed.get("response_text", "") if isinstance(parsed.get("response_text"), str) else ""
    row = {
        "sample": index,
        "status": status,
        "finish_reason": finish,
        "literal_json_ok": obj is not None,
        "schema_ok": schema_ok,
        "profile_labels_ok": labels_ok,
        "app_parse_ok": bool(reply.strip()),
        "reply_chars": len(reply),
        "latency_ms": round(elapsed_ms, 1),
        "empty_reply": not bool(reply.strip()),
        "field_leakage": bool(LEAKAGE.search(reply)),
        "raw_head": (raw or "")[:160],
        "reply": reply,
    }
    if extra:
        row.update(extra)
    return row


def summarize(rows):
    latencies = sorted(row["latency_ms"] for row in rows)
    reply_chars = sorted(row["reply_chars"] for row in rows)
    n = len(rows)
    return {
        "n": n,
        "http_error_count": sum(row["status"] != 200 for row in rows),
        "literal_json_valid_rate": round(sum(row["literal_json_ok"] for row in rows) / n, 3),
        "schema_valid_rate": round(sum(row["schema_ok"] for row in rows) / n, 3),
        "profile_labels_valid_rate": round(sum(row["profile_labels_ok"] for row in rows) / n, 3),
        "app_parse_success_rate": round(sum(row["app_parse_ok"] for row in rows) / n, 3),
        "finish_stop_rate": round(sum(row["finish_reason"] == "stop" for row in rows) / n, 3),
        "finish_reason_counts": {
            str(reason): sum(row["finish_reason"] == reason for row in rows)
            for reason in sorted({row["finish_reason"] for row in rows}, key=str)
        },
        "avg_reply_chars": round(mean(row["reply_chars"] for row in rows), 1),
        "p50_reply_chars": reply_chars[n // 2],
        "p95_reply_chars": reply_chars[min(n - 1, int(n * 0.95))],
        "avg_latency_ms": round(mean(latencies), 1),
        "p50_latency_ms": latencies[n // 2],
        "p95_latency_ms": latencies[min(n - 1, int(n * 0.95))],
        "empty_reply_count": sum(row["empty_reply"] for row in rows),
        "field_leakage_count": sum(row["field_leakage"] for row in rows),
        "failures": [
            {key: row[key] for key in ("sample", "status", "finish_reason", "raw_head")}
            for row in rows if not row["schema_ok"] or row["status"] != 200
        ],
    }


def load_val_points():
    with open(VAL_PATH, encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            conv = json.loads(line)
            points = []
            for pp in conv["prediction_points"]:
                user_id = pp["target_user_turn_id"]
                points.append({
                    "conversation_id": conv["conversation_id"],
                    "target_user_turn_id": user_id,
                    "history": [
                        (turn["role"], turn["content"])
                        for turn in conv["turns"] if turn["turn_id"] <= user_id
                    ],
                    "reference_chars": len(pp["target"]["response_text"]),
                })
            yield conv["conversation_id"], points


def pick_val_samples():
    pairs = list(load_val_points())
    rng = random.Random(SEED)
    indices = list(range(len(pairs)))
    rng.shuffle(indices)
    picked = []
    for index in indices:
        conversation_id, points = pairs[index]
        point = rng.choice(points)
        messages = build(point["history"])
        if token_count(messages) > MAX_PROMPT_TOKENS:
            continue
        picked.append({**point, "messages": messages})
        if len(picked) >= SAMPLE_SIZE:
            break
    return picked


def token_count(messages):
    return sum(tokenizer(message["content"]) for message in messages)


def main():
    global tokenizer
    tokenizer = load_memory_tokenizer()
    OUT.parent.mkdir(parents=True, exist_ok=True)

    small_rows = []
    for index, history in enumerate(SAMPLES, 1):
        raw, finish, elapsed, status = request(build(history))
        small_rows.append(score_row(index, raw, finish, elapsed, status))

    samples = pick_val_samples()
    def work(item):
        raw, finish, elapsed, status = request(item["messages"])
        return score_row(item["target_user_turn_id"], raw, finish, elapsed, status, {
            "conversation_id": item["conversation_id"],
            "target_user_turn_id": item["target_user_turn_id"],
            "reference_chars": item["reference_chars"],
        })
    with ThreadPoolExecutor(max_workers=4) as pool:
        val_rows = list(pool.map(work, samples))

    result = {
        "settings": {
            "endpoint": ENDPOINT,
            "val_path": VAL_PATH,
            "seed": SEED,
            "sample_count": len(val_rows),
            "unique_conversations": len({row["conversation_id"] for row in val_rows}),
            "max_prompt_tokens": MAX_PROMPT_TOKENS,
            "max_tokens": 512,
            "temperature": 0,
            "workers": 4,
            "literal_parse": "json.loads after strip/fence (same as stage3 baseline)",
            "app_parse": "app.providers.exp029.parse_completion",
        },
        "summary": {
            "small_24_single_thread": summarize(small_rows),
            "val_200_workers_4": summarize(val_rows),
        },
        "details": {"small_24": small_rows, "val_200": val_rows},
    }
    OUT.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result["summary"], ensure_ascii=False, indent=2))
    print(f"saved {OUT}")


if __name__ == "__main__":
    main()
