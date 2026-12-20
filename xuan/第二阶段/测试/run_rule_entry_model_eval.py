"""Run EXP-029 on the frozen synthetic rule-entry comparison set."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
from time import monotonic

import httpx

ROOT = Path(__file__).resolve().parent
CASES = ROOT / "新数据集" / "规则入口收敛对照-2026-12-18.jsonl"
OUT = ROOT / "结果" / "规则入口收敛" / "exp029.jsonl"
SYSTEM = """
你是陪伴应用的严格规则命令分类实验。只输出 JSON 对象 {"operations":[],"remaining":""}。
只处理用户本轮真实、明确的命令。假设、疑问、转述、引用、临时要求、普通兴趣自述留给聊天。
operations 用字符串数组，每条命令一个字符串。允许以下格式：
set:nickname:名字、set:exam:考试名、set:pet_name:宠物名、
set:preferred_strategy:listen 或 reflect 或 next_step、
set:reply_length_global:brief 或 detailed、
set:reply_length_scoped:technical:detailed（作用域 technical 或 emotional_support，末尾 brief 或 detailed）、
set:topic_boundary_work:work、set:topic_boundary_family:family。
delete:类型（类型为以上已知记忆类型）。expire:exam 或 expire:exam:考试名。
block:范围 或 allow:范围 分别暂停/允许未来保存；范围仅 nickname、pet_name、exam、preferred_strategy、
reply_length、personal_fact、user_profile。单纯要求不聊某话题不等于禁止记录。
clarify:save、clarify:delete、clarify:scope 用在保存目标、删除目标、隐私范围不明确时。
仅当明确要求记住自己喜欢宠物（猫、狗、动物）时，允许 set:user_profile:pets。其余兴趣与自由文本偏好留给聊天。
context=latest 表示最近写入批次可证明是目标陪伴偏好，允许 delete:latest；否则模糊删除用 clarify:delete。
context=listen 表示之前使用的已保存偏好是倾听，允许将明确的“更想梳理而非只听”识别为
set:preferred_strategy:reflect:version；无此上下文时当轮普通聊天处理。
withdraw 表示明确撤回本轮命令或 context=pending 的在途提取；同轮明确更正用最终值。
分场景的持久篇幅可以从同一组明确并列设置继承，但临时或没有明确长期意图的聊天仍保留。
混合句同时返回操作和没有被操作消耗的原文，不能删除聊天、问句或情绪表达。无操作时原样返回 entire current。
"""


SCHEMA = {
    "type": "object",
    "properties": {
        "operations": {"type": "array", "items": {"type": "string"}, "maxItems": 6},
        "remaining": {"type": "string"},
    },
    "required": ["operations", "remaining"],
    "additionalProperties": False,
}


def example_messages(cases):
    messages = []
    for case in cases:
        messages.append({"role": "user", "content": json.dumps(
            {key: case[key] for key in ("current", "context")}, ensure_ascii=False
        )})
        messages.append({"role": "assistant", "content": json.dumps(
            {"operations": case["expected"], "remaining": case["remaining"]}, ensure_ascii=False
        )})
    return messages


def predict(client, case, examples):
    start = monotonic()
    try:
        response = client.post("http://127.0.0.1:18791/v1/chat/completions", json={
            "model": "exp029",
            "messages": [
                {"role": "system", "content": SYSTEM},
                *examples,
                {"role": "user", "content": json.dumps(
                    {key: case[key] for key in ("current", "context")}, ensure_ascii=False
                )},
            ],
            **({"structured_outputs": {"json": SCHEMA}} if examples else {}),
            "temperature": 0,
            "max_tokens": 240,
            "chat_template_kwargs": {"enable_thinking": False},
        })
        response.raise_for_status()
        raw = response.json()["choices"][0]["message"]["content"]
        parsed = json.loads(raw)
        operations = parsed["operations"]
        remaining = parsed["remaining"]
        if not isinstance(operations, list) or not all(isinstance(op, str) for op in operations):
            raise ValueError("operations field must contain strings")
        if not isinstance(remaining, str):
            raise ValueError("remaining field must be a string")
        result = {"operations": operations, "remaining": remaining, "raw": raw}
    except (httpx.HTTPError, ValueError, KeyError, TypeError) as error:
        result = {"operations": [], "remaining": case["current"], "error": str(error),
                  "raw": locals().get("raw")}
    return {"id": case["id"], "elapsed_ms": round((monotonic() - start) * 1000, 2), **result}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--few-shot", action="store_true")
    args = parser.parse_args()
    cases = [json.loads(line) for line in CASES.read_text().splitlines()]
    examples = []
    if args.few_shot:
        ids = {1, 2, 4, 15, 17, 27, 29, 37, 38, 49, 51, 52}
        examples = example_messages([case for case in cases if case["split"] == "dev"
                                     and int(case["id"].split("-")[1]) in ids])
    with httpx.Client(timeout=75, trust_env=False) as client, ThreadPoolExecutor(max_workers=8) as pool:
        rows = list(pool.map(lambda case: predict(client, case, examples), cases))
    output = OUT.with_name("exp029-fewshot.jsonl") if args.few_shot else OUT
    output.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))
    print(f"saved {len(rows)} predictions; errors {sum('error' in row for row in rows)}")


if __name__ == "__main__":
    main()
