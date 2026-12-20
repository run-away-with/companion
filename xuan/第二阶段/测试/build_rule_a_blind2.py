"""Build a second blind natural-expression verification set (2026-12-20, after freezing code)."""

from __future__ import annotations

import json
from pathlib import Path

from build_rule_a_gold import (
    CLARIFY_DELETE, CLARIFY_SAVE, behavior, boundary_del, fact, fact_del, length,
    length_del, op_pref, op_pref_del, strategy, strategy_del, topic,
)

OUT = Path(__file__).resolve().parent / "新数据集" / "规则直写-二次盲测-2026-12-20.jsonl"
CASES = []
_counter = [0]


def add(cell, category, text, ops=None, *, withdrawn=False, remaining=None, note=""):
    _counter[0] += 1
    CASES.append({
        "id": f"BL{_counter[0]:03d}", "cell": cell, "category": category, "text": text,
        "expected_ops": ops or [], "expected_withdrawn": withdrawn,
        "expected_remaining_contains": remaining, "note": note,
    })


# personal_fact
for text, value in [
    ("以后叫我阿虎。", "阿虎"),
    ("你以后就喊我小七吧。", "小七"),
    ("把我的名字改为南风。", "南风"),
    ("以后聊天时喊我阿川就行。", "阿川"),
]:
    add("personal_fact.set.nickname", "positive", text, [fact("nickname", value)])
for text in ("大家都叫我阿虎。", "以后叫我阿虎就好吗？"):
    add("personal_fact.set.nickname", "hard_negative", text, [])
for text in ("以后别叫我阿虎了。", "以后不再喊我阿虎了。", "删掉我的昵称。"):
    add("personal_fact.delete.nickname", "positive", text, [fact_del("nickname")])
for text in ("不是让你别叫我阿虎。", "别叫我的猫。"):
    add("personal_fact.delete.nickname", "hard_negative", text, [])
for text, value in [
    ("记住，我每周三去学画画。", "我每周三去学画画"),
    ("帮我记下来：我对花生过敏。", "我对花生过敏"),
]:
    add("personal_fact.set.general", "positive", text, [fact("general", value)])
for text in ("我每周三去学画画。", "记住不要太晚睡。"):
    add("personal_fact.set.general", "hard_negative", text, [])
add("personal_fact.delete.general", "positive", "删除关于我过敏的记忆。",
    [fact_del("general", target="过敏")])
add("personal_fact.delete.general", "hard_negative", "删掉过敏药提醒。", [])

# companionship preference
for text, value in [
    ("以后我想先让你听我说。", "listen"),
    ("以后先陪我理一理感受。", "reflect"),
]:
    add("companionship_preference.set.strategy", "positive", text, [strategy(value)])
for text in ("我现在想让你先听我说。", "以后先听我说好吗？"):
    add("companionship_preference.set.strategy", "hard_negative", text, [])
add("companionship_preference.delete.strategy", "positive", "以后别先帮我梳理了。",
    [strategy_del(value="reflect", all_values=False)])
for text, value in [
    ("以后回复短一点。", "brief"),
    ("以后解释得详细些。", "detailed"),
]:
    add("companionship_preference.set.length.global", "positive", text, [length(value)])
for text in ("以后我回复简短点。", "这次回复详细点。", "以后回复详细点吗？"):
    add("companionship_preference.set.length.global", "hard_negative", text, [])
add("companionship_preference.set.length.scoped", "positive", "以后聊工作时，回复简短点。",
    [length("brief", "工作")])
add("companionship_preference.delete.length", "positive", "以后聊工作时，不用太简短了。",
    [length_del(value="brief", scope="工作", all_values=False)])
add("companionship_preference.delete.length", "positive", "以后别回复得太详细了。",
    [length_del(value="detailed", scope="global", all_values=False)])

# interaction boundary
for text, key in [
    ("以后别主动提我的前任。", "前任"),
    ("今后工资的事都由我先提。", "工资"),
    ("以后别主动聊体检。", "体检"),
]:
    add("interaction_boundary.set.topic", "positive", text, [topic(key)])
for text in ("别再提了，我不想听。", "以后别主动提那些事。"):
    add("interaction_boundary.set.topic", "hard_negative", text, [])
for text, cue in [
    ("以后别总是拿我和别人比。", "拿我和"),
    ("以后别动不动就教训我。", "教训"),
]:
    add("interaction_boundary.set.behavior", "positive", text, [behavior(cue)])
for text in ("别教训我了。", "今天别拿我和别人比。"):
    add("interaction_boundary.set.behavior", "hard_negative", text, [])
for text, op in [
    ("取消体检话题边界。", boundary_del("topic_restriction", "体检")),
    ("以后可以主动聊体检了。", boundary_del("topic_restriction", "体检")),
]:
    add("interaction_boundary.delete", "positive", text, [op])
add("interaction_boundary.delete", "hard_negative", "我们聊聊体检吧。", [])

# operation preference
for text, target in [
    ("以后别保存我的过敏史。", "过敏史"),
    ("今后不要再记录我的行程。", "行程"),
]:
    add("memory_operation_preference.set.avoid", "positive", text, [op_pref("avoid_recording", target)])
for text in ("以后不要记错我的名字。",):
    add("memory_operation_preference.set.avoid", "hard_negative", text, [])
add("memory_operation_preference.set.avoid", "hard_negative", "别记我的行程了。",
    [fact_del("general", target="我的行程")])
for text, target in [
    ("以后你可以记录我的饮食信息。", "饮食"),
    ("允许你记住我的生日。", "生日"),
]:
    add("memory_operation_preference.set.allow", "positive", text, [op_pref("allow_recording", target)])
add("memory_operation_preference.set.allow", "hard_negative", "你可以记住我的名字吗？", [])
add("memory_operation_preference.delete", "positive", "取消关于饮食的记忆操作偏好。",
    [op_pref_del(target="饮食")])

# clarify / withdrawal
add("clarify", "positive", "把刚才保存的内容删掉。", [CLARIFY_DELETE])
add("clarify", "positive", "记住刚才说的。", [CLARIFY_SAVE])
add("withdrawal", "positive", "以后叫我阿杰，算了。", [], withdrawn=True)
add("withdrawal", "positive", "以后简短点，当我没说。", [], withdrawn=True)
add("withdrawal", "hard_negative", "算了，明天再说。", [])

# mixed
add("mixed", "mixed", "以后叫我南风，明天要早起。", [fact("nickname", "南风")], remaining="明天要早起")
add("mixed", "mixed", "以后别主动提工资，最近有点累。", [topic("工资")], remaining="最近有点累")

# meta / cross-type negatives
for cell, text in [
    ("interaction_boundary.set.topic", "你之前说过以后别主动提工作。"),
    ("memory_operation_preference.set.avoid", "以后不要忘记我的承诺。"),
    ("companionship_preference.set.length.global", "以后我回复简短点。"),
]:
    add(cell, "negative", text, [])

if __name__ == "__main__":
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", encoding="utf-8") as handle:
        for case in CASES:
            handle.write(json.dumps(case, ensure_ascii=False) + "\n")
    print(f"wrote {len(CASES)} cases to {OUT}")
