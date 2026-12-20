"""Build a fresh independent audit set for Rule A (2026-12-20, real-style hard cases)."""

from __future__ import annotations

import json
from pathlib import Path

from build_rule_a_gold import (
    CLARIFY_DELETE, CLARIFY_SAVE, behavior, boundary_del, fact, fact_del, length,
    length_del, op_pref, op_pref_del, strategy, strategy_del, topic,
)

OUT = Path(__file__).resolve().parent / "新数据集" / "规则直写-独立抽检-2026-12-20.jsonl"
CASES = []
_counter = [0]


def add(cell, category, text, ops=None, *, withdrawn=False, remaining=None, note=""):
    _counter[0] += 1
    CASES.append({
        "id": f"AU{_counter[0]:03d}", "cell": cell, "category": category, "text": text,
        "expected_ops": ops or [], "expected_withdrawn": withdrawn,
        "expected_remaining_contains": remaining, "note": note,
    })


# personal_fact.set.nickname
for text, value in [
    ("那个，以后你就叫我阿凯吧。", "阿凯"),
    ("以后喊我李老师就行。", "李老师"),
    ("以后称呼我阿哲就行。", "阿哲"),
    ("以后请喊我小林。", "小林"),
]:
    add("personal_fact.set.nickname", "positive", text, [fact("nickname", value)])
for text in ("以后别叫我起床了。", "同事以后都叫我小赵。", "以后请喊我早点睡。"):
    add("personal_fact.set.nickname", "hard_negative", text, [])

# personal_fact.delete.nickname
for text in ("以后别叫我老张了，听着别扭。", "以后别再喊我阿虎了。", "把昵称删掉吧。"):
    add("personal_fact.delete.nickname", "positive", text, [fact_del("nickname")])
for text in (
    "别喊我名字了，听着烦。",
    "别叫我的外卖冷掉。",
    "以后别叫我妈操心。",
):
    add("personal_fact.delete.nickname", "hard_negative", text, [])

# personal_fact.set.general
for text, value in [
    ("帮我记住，我对芒果过敏。", "我对芒果过敏"),
    ("麻烦记一下：我下周三下午去体检。", "我下周三下午去体检"),
    ("记下来，我女儿小名叫团团。", "我女儿小名叫团团"),
    ("请帮我记住我每周二晚上练瑜伽。", "我每周二晚上练瑜伽"),
    ("记住，我喝咖啡会心慌。", "我喝咖啡会心慌"),
    ("记住我的生日是下个月。", "我的生日是下个月"),
    ("帮我记住我家的门牌号是502。", "我家的门牌号是502"),
]:
    add("personal_fact.set.general", "positive", text, [fact("general", value)])
for text in (
    "记住我说的话。",
    "我跟你说过我对芒果过敏。",
    "记住别迟到。",
    "别忘了我说的话。",
    "记住这个：明天要下雨。",
    "记住，今天天气不错。",
    "记住我的名字。",
    "记住我喜欢什么。",
):
    add("personal_fact.set.general", "hard_negative", text, [])

# personal_fact.delete.general
add("personal_fact.delete.general", "positive", "删除关于我助理的记忆。",
    [fact_del("general", target="助理")])
add("personal_fact.delete.general", "positive", "清除我之前保存的事实记录。",
    [fact_del("general", all_values=True)])
for text in ("删掉手机里的备忘录。", "别删掉我的聊天记录。"):
    add("personal_fact.delete.general", "hard_negative", text, [])

# companionship_preference.set.strategy
for text, value in [
    ("以后我难过的时候你先听我说。", "listen"),
    ("以后你先陪我理一理感受。", "reflect"),
    ("以后我说完你再给建议。", "next_step"),
]:
    add("companionship_preference.set.strategy", "positive", text, [strategy(value)])
for text in (
    "我现在想让你先听我说。",
    "以后先听我的，别听他的。",
    "以后别急着给建议。",
    "今天先听我说完。",
):
    add("companionship_preference.set.strategy", "hard_negative", text, [])

# companionship_preference.delete.strategy
for text, value in [
    ("以后不用先听我说了。", "listen"),
    ("以后别先帮我梳理了。", "reflect"),
]:
    add("companionship_preference.delete.strategy", "positive", text,
        [strategy_del(value=value, all_values=False)])
for text in ("这次先别听我说了。", "以后不用听我的。"):
    add("companionship_preference.delete.strategy", "hard_negative", text, [])

# companionship_preference.set.length.global
for text, value in [
    ("以后回复我的时候简短一点，别太长。", "brief"),
    ("以后多解释两句，我理解得慢。", "detailed"),
    ("以后回答别太简单，稍微展开点。", "detailed"),
]:
    add("companionship_preference.set.length.global", "positive", text, [length(value)])
for text in (
    "以后我说话详细一点，你别嫌烦。",
    "这次回复简短点。",
    "你觉得我适合回复简短一点吗？",
):
    add("companionship_preference.set.length.global", "hard_negative", text, [])

# companionship_preference.set.length.scoped
for text, value, scope in [
    ("以后聊工作时，尽量简短点。", "brief", "工作"),
    ("以后遇到感情问题别写太长，简练点。", "brief", "感情"),
    ("今后聊技术时回答得详细些。", "detailed", "technical"),
]:
    add("companionship_preference.set.length.scoped", "positive", text,
        [length(value, scope)])
for text in ("以后聊工作的时候顺便问下天气。", "以后我聊工作的时候会详细一点。"):
    add("companionship_preference.set.length.scoped", "hard_negative", text, [])

# companionship_preference.delete.length
for text, value, scope in [
    ("以后聊工作不用太啰嗦了。", "brief", "工作"),
    ("以后别回复得太详细了。", "detailed", "global"),
    ("以后说话不用太简短了。", "brief", "global"),
]:
    add("companionship_preference.delete.length", "positive", text,
        [length_del(value=value, scope=scope, all_values=False)])
for text in ("以后别再说我啰嗦了。", "我嫌你回复太啰嗦，随便聊聊。"):
    add("companionship_preference.delete.length", "hard_negative", text, [])

# interaction_boundary.set.topic
for text, key in [
    ("以后关于我离婚的事，别主动提。", "离婚"),
    ("以后少提我前任，我不想聊。", "前任"),
    ("以后别主动问我家里的事。", "家里"),
    ("以后我们聊聊天气吧，别聊工作了。", "工作"),
    ("今后别碰我的感情问题，行吗？", "感情"),
]:
    add("interaction_boundary.set.topic", "positive", text, [topic(key)])
for text in (
    "以后别提那些事了。",
    "以后别人问我工作的事怎么办？",
    "我今天不想提工作。",
    "以后别提什么建议不建议的。",
):
    add("interaction_boundary.set.topic", "hard_negative", text, [])

# interaction_boundary.set.behavior
for text, cue in [
    ("以后我说话的时候，你别老打断我。", "打断"),
    ("以后别一上来就否定我。", "否定"),
    ("以后别总给我讲大道理。", "大道理"),
]:
    add("interaction_boundary.set.behavior", "positive", text, [behavior(cue)])
for text in ("以后别太敏感。", "你别多想，我不是那个意思。", "以后我说话时别急着反驳我。"):
    add("interaction_boundary.set.behavior", "hard_negative", text, [])

# interaction_boundary.delete
add("interaction_boundary.delete", "positive", "以后可以聊结婚了。",
    [boundary_del(subtype="topic_restriction", target="结婚", all_values=False)])
add("interaction_boundary.delete", "positive", "取消关于催婚的话题边界。",
    [boundary_del(subtype="topic_restriction", target="催婚", all_values=False)])
for text in ("我们换个话题，聊聊结婚吧。", "以后可以聊结婚了吗？", "这个话题以后再说。"):
    add("interaction_boundary.delete", "hard_negative", text, [])

# memory_operation_preference.set.avoid
for text, target in [
    ("以后不要保存我的家庭住址。", "家庭住址"),
    ("以后别再记录我车牌号了。", "车牌号"),
    ("以后我的病历别记录。", "病历"),
    ("以后不要再记录我家里的事了。", "家里"),
]:
    add("memory_operation_preference.set.avoid", "positive", text, [op_pref("avoid_recording", target)])
add("memory_operation_preference.set.avoid", "hard_negative",
    "以后不要忘记记录我的生日。", [])

# memory_operation_preference.set.allow
for text, target in [
    ("以后允许你记录我的睡眠情况。", "睡眠情况"),
    ("以后可以保存我喜欢的餐厅信息。", "喜欢的餐厅"),
    ("以后你可以记录我的健身进度。", "健身进度"),
]:
    add("memory_operation_preference.set.allow", "positive", text, [op_pref("allow_recording", target)])
for text in ("以后你可以随时找我聊天。", "可以记录一下吗？"):
    add("memory_operation_preference.set.allow", "hard_negative", text, [])

# memory_operation_preference.delete
add("memory_operation_preference.delete", "positive", "取消关于天气的记忆操作偏好。",
    [op_pref_del(target="天气")])
for text in ("取消订阅这个频道。", "以后别保留我的操作习惯了。"):
    add("memory_operation_preference.delete", "hard_negative", text, [])

# clarify
for text, ops in [
    ("记住刚才那条吧。", [CLARIFY_SAVE]),
    ("把刚才保存的那条删掉。", [CLARIFY_DELETE]),
    ("删除全部记忆。", [CLARIFY_DELETE]),
]:
    add("clarify", "positive", text, ops)
for text in (
    "我忘记了带伞。",
    "把聊天记录删掉。",
    "把这条消息删掉。",
    "记住我喜欢什么。",
    "忘记提醒我开会。",
):
    add("clarify", "hard_negative", text, [])

# withdrawal
add("withdrawal", "withdrawal", "以后叫我阿杰，刚才打错了，撤回。", [],
    withdrawn=True)
add("withdrawal", "withdrawal", "记住我喜欢猫，不对，当我没说。", [],
    withdrawn=True)
add("withdrawal", "hard_negative", "算了，以后别主动聊工资了。", [topic("工资")])
add("withdrawal", "hard_negative", "算了，不去聚餐了。", [])

# mixed
add("mixed", "mixed", "以后别主动提我工资，今天面试没发挥好。", [topic("工资")],
    remaining="面试没发挥好")
add("mixed", "mixed", "记住，我对海鲜过敏，晚上吃火锅。", [fact("general", "我对海鲜过敏")],
    remaining="晚上吃火锅")
add("mixed", "mixed", "以后回答简短点，顺便帮我查下天气。", [length("brief")],
    remaining="查下天气")
add("mixed", "mixed", "以后叫我小周就行，今天先这样。", [fact("nickname", "小周")],
    remaining="今天先这样")

# other realistic negatives
for text in (
    "我平时喜欢喝美式。",
    "你上次说的那部电影叫什么？",
    "以后有空一起吃饭吧。",
    "以后别熬夜了，对身体不好。",
    "以后别动不动就生气。",
    "我自己会记住带钥匙的。",
    "你记得帮我关下灯。",
    "记住要开心。",
):
    add("misc", "hard_negative", text, [])

OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text("\n".join(json.dumps(case, ensure_ascii=False) for case in CASES) + "\n", encoding="utf-8")
print(f"wrote {len(CASES)} cases -> {OUT}")
