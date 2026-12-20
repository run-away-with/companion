"""Run LLM structured extraction on the rule-boundary cases and cache predictions."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
import re
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parent
DATASET = ROOT / "新数据集" / "规则提取边界案例-2026-12-17.jsonl"
OUT = ROOT / "结果" / "规则提取边界" / "llm_predictions.jsonl"
URL = "http://127.0.0.1:18791/v1/chat/completions"

SYSTEM = """你是记忆提取器。只从当前用户话语中提取“用户明确要求长期记住/长期生效”的记忆。
必须严格遵守：
1. 必须有明确长期记忆意图（“请记住/帮我记一下/以后/今后/长期”或明确禁令“以后别主动…”）。没有明确指令的普通陈述不提取。
2. 以下情况一律输出 {"items":[]}，即使句子里有偏好词：这次/今晚/今天/本轮/临时；上次/刚才/已经…了；如果/假如/要是/比如/假设；我朋友/同事/他/她说、希望、要求、让；对“你刚才/你今天”的评价。
3. 一句话可以提取多条。
4. 只输出 JSON：{"items":[{"type":"...","value":"...","scope":"..."}]}；没有记忆输出 {"items":[]}。
5. 类型与取值：
- reply_length_global: value=brief|detailed
- reply_length_scoped: value=brief|detailed，scope=technical（聊技术/代码时）|emotional_support（难过/倾诉时）
- preferred_strategy: value=listen（先听我说/先倾听/先陪我聊）|reflect（先帮我梳理）|next_step（一起想下一步/给建议）
- advice_style: value=pros_cons（先分析利弊/好处坏处）|direct（直接说结论/重点）|no_advice（先别给建议）
- tone_style: value=formal|casual|direct|humorous|no_emoji
- topic_boundary_work: value=work（工作/工作进度/上班/加班）
- topic_boundary_family: value=family（家庭/家里/家人）
- topic_boundary_custom: value=话题名词（其余话题，如前任/体重）
- behavior_boundary: value=行为短语
- nickname: value=称呼
- exam: value=备考/考试名称
- pet_name: value=宠物名
- pet_basic: value=养宠事实短语
- important_date: value=日期
- like_dislike: value=喜欢/讨厌的对象
- habit_routine: value=习惯短语
- relationship_person: value=人物名字或姓"""

EXAMPLES = [
    ("请记住以后叫我木木。", '{"items":[{"type":"nickname","value":"木木"}]}'),
    ("以后聊代码时简短一点。", '{"items":[{"type":"reply_length_scoped","value":"brief","scope":"technical"}]}'),
    ("今天别问我工作的事。", '{"items":[]}'),
    ("以后别主动提前任。", '{"items":[{"type":"topic_boundary_custom","value":"前任"}]}'),
]


def call(client, text):
    messages = [{"role": "system", "content": SYSTEM}]
    for user, assistant in EXAMPLES:
        messages.extend([{"role": "user", "content": user}, {"role": "assistant", "content": assistant}])
    messages.append({"role": "user", "content": text})
    response = client.post(URL, json={
        "model": "exp029",
        "messages": messages,
        "temperature": 0,
        "max_tokens": 300,
        "chat_template_kwargs": {"enable_thinking": False},
    })
    response.raise_for_status()
    raw = response.json()["choices"][0]["message"]["content"].strip()
    fenced = re.search(r"```(?:json)?\s*(.*?)\s*```", raw, re.S)
    if fenced:
        raw = fenced.group(1)
    try:
        data = json.loads(raw)
        items = data.get("items", []) if isinstance(data, dict) else []
    except ValueError:
        items = []
    clean = []
    for item in items:
        if isinstance(item, dict) and item.get("type") and item.get("value"):
            row = {"type": str(item["type"]), "value": str(item["value"])}
            if item.get("scope"):
                row["scope"] = str(item["scope"])
            clean.append(row)
    return clean, raw


def main():
    cases = [json.loads(line) for line in DATASET.read_text().splitlines() if line.strip()]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    existing = {}
    if OUT.exists():
        existing = {row["id"]: row for row in (json.loads(line) for line in OUT.read_text().splitlines() if line.strip())}
    todo = [case for case in cases if case["id"] not in existing]
    with httpx.Client(timeout=120, trust_env=False) as client, ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(lambda c: (c["id"], call(client, c["current"])), todo))
    for case_id, (items, raw) in results:
        existing[case_id] = {"id": case_id, "items": items, "raw": raw}
    OUT.write_text("\n".join(json.dumps(existing[c["id"]], ensure_ascii=False) for c in cases if c["id"] in existing) + "\n")
    print(f"cases={len(cases)} called={len(todo)} cached={len(existing)} -> {OUT}")


if __name__ == "__main__":
    main()
