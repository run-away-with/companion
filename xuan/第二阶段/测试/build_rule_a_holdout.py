"""Build an independent held-out natural-expression Rule A verification set."""

from __future__ import annotations

import json
from pathlib import Path

from build_rule_a_gold import (
    CLARIFY_DELETE, CLARIFY_SAVE, behavior, boundary_del, fact, fact_del, length,
    length_del, op_pref, op_pref_del, strategy, strategy_del, topic,
)

OUT = Path(__file__).resolve().parent / "新数据集" / "规则直写-自然表达独立验证-2026-12-20.jsonl"
CASES = []
_counter = [0]


def add(cell, category, text, ops=None, *, withdrawn=False, remaining=None, note=""):
    _counter[0] += 1
    CASES.append({
        "id": f"HV{_counter[0]:03d}", "cell": cell, "category": category, "text": text,
        "expected_ops": ops or [], "expected_withdrawn": withdrawn,
        "expected_remaining_contains": remaining, "note": note,
    })


# nickname
for text, value in [
    ("以后就喊我阿哲吧。", "阿哲"),
    ("你可以直接称呼我小北。", "小北"),
    ("把我的昵称设成豆豆。", "豆豆"),
    ("往后聊天时叫我阿岚就行。", "阿岚"),
]:
    add("personal_fact.set.nickname", "positive", text, [fact("nickname", value)])
for text in ("以后叫我早点起床。", "同事说以后喊我阿杰。", "能叫你阿明吗？"):
    add("personal_fact.set.nickname", "hard_negative", text, [])
for text, op in [
    ("不用再喊我阿哲了。", fact_del("nickname")),
    ("删掉我的昵称。", fact_del("nickname")),
]:
    add("personal_fact.delete.nickname", "positive", text, [op])
for text in ("别喊我名字了。", "别再叫我起床。"):
    add("personal_fact.delete.nickname", "hard_negative", text, [])

# general fact
for text, value in [
    ("记住：我喜欢喝乌龙茶。", "我喜欢喝乌龙茶"),
    ("帮我记着，我周三有考试。", "我周三有考试"),
    ("麻烦你帮我记下来，我钥匙放在玄关了。", "我钥匙放在玄关了"),
]:
    add("personal_fact.set.general", "positive", text, [fact("general", value)])
for text in ("我平时喜欢喝咖啡。", "记住别忘了带伞。", "听说记住我生日是好事。"):
    add("personal_fact.set.general", "hard_negative", text, [])
for text, ops in [
    ("删除关于我生日的记忆。", [fact_del("general", target="生日")]),
    ("忘掉我之前保存的事实记录。", [fact_del("general", all_values=True)]),
]:
    add("personal_fact.delete.general", "positive", text, ops)
for text in ("删掉我的备忘录。", "忘掉今天的会议纪要。"):
    add("personal_fact.delete.general", "hard_negative", text, [])

# strategy
for text, value in [
    ("以后都先听我讲完。", "listen"),
    ("以后先别急着给建议，先帮我梳理。", "reflect"),
    ("长期请先陪我梳理一下。", "reflect"),
]:
    add("companionship_preference.set.strategy", "positive", text, [strategy(value)])
for text in ("这次先听我说完。", "以后先听我说吗？", "他希望你以后先听他说。"):
    add("companionship_preference.set.strategy", "hard_negative", text, [])
for text, op in [
    ("以后别再给我建议了。", strategy_del(value="next_step", all_values=False)),
    ("以后不需要先听我讲了。", strategy_del(value="listen", all_values=False)),
]:
    add("companionship_preference.delete.strategy", "positive", text, [op])
for text in ("今天不用先听我说。", "以后别提什么建议不建议的。"):
    add("companionship_preference.delete.strategy", "hard_negative", text, [])

# length global
for text, value in [
    ("以后回复尽量简短。", "brief"),
    ("以后请把话说详细一点。", "detailed"),
    ("长期回复我别太简短。", "detailed"),
]:
    add("companionship_preference.set.length.global", "positive", text, [length(value)])
for text in ("以后我说话详细一点。", "这次回答简短一点。", "回答简短一点。", "你回答得太详细了。"):
    add("companionship_preference.set.length.global", "hard_negative", text, [])
for text, ops in [
    ("以后聊技术时，不用太详细了。", [length_del(value="detailed", scope="technical", all_values=False)]),
    ("以后不用回复得太啰嗦了。", [length_del(value="brief", scope="global", all_values=False)]),
]:
    add("companionship_preference.delete.length", "positive", text, ops)
for text in ("今天别写太长。", "你刚才说得不详细。"):
    add("companionship_preference.delete.length", "hard_negative", text, [])

# length scoped
for text, value, scope in [
    ("以后只要聊到代码，就说得简短些。", "brief", "technical"),
    ("以后谈感情的时候，回复别太简短。", "detailed", "感情"),
    ("以后聊到面试时，多讲一点。", "detailed", "面试"),
]:
    add("companionship_preference.set.length.scoped", "positive", text, [length(value, scope)])
for text in ("如果以后聊代码时简短些就好了。", "平时聊代码时简短些。", "以后聊代码时简短些吗？"):
    add("companionship_preference.set.length.scoped", "hard_negative", text, [])

# boundary topic
for text, key in [
    ("今后别主动碰我的感情问题。", "感情"),
    ("以后别老打听我的工资。", "工资"),
    ("以后考试的事都让我先开口。", "考试"),
]:
    add("interaction_boundary.set.topic", "positive", text, [topic(key)])
for text in ("别主动提那件事。", "以后别主动提那件事。", "我现在不想聊工作。", "我们聊聊边界感。",
             "今天别跟我提工资。"):
    add("interaction_boundary.set.topic", "hard_negative", text, [])
# "那件事" is correctly rejected as deictic; "别主动提那件事" is intentionally conservative.

# boundary behavior
for text, cue in [
    ("以后别拿我和同事比较。", "比较"),
    ("今后别老是对我讲大道理。", "大道理"),
    ("以后别动不动就打断我。", "打断"),
]:
    add("interaction_boundary.set.behavior", "positive", text, [behavior(cue)])
for text in ("别催我。", "今天别打断我。", "你总是打断别人说话。", "如果以后别催我就好了。"):
    add("interaction_boundary.set.behavior", "hard_negative", text, [])

# boundary delete
for text, op in [
    ("取消关于家庭的边界。", boundary_del("topic_restriction", "家庭")),
    ("不用再回避我的工作了。", boundary_del("topic_restriction", "工作")),
    ("以后可以主动聊工资了。", boundary_del("topic_restriction", "工资")),
]:
    add("interaction_boundary.delete", "positive", text, [op])
for text in ("以后可以聊工资了吗？", "取消我的边界感课程。", "今天可以聊工作。"):
    add("interaction_boundary.delete", "hard_negative", text, [])

# operation preference
for text, target in [
    ("以后别记录我的病史。", "病史"),
    ("今后不要再保存我的体检信息。", "体检"),
]:
    add("memory_operation_preference.set.avoid", "positive", text, [op_pref("avoid_recording", target)])
for text, note in [
    ("以后不要记仇。", "idiom, not memory"),
    ("别记我刚才说的了。", "withdrawal, not preference"),
    ("以后不要忘记我的称呼。", "do not forget"),
]:
    add("memory_operation_preference.set.avoid", "hard_negative", text, [],
        withdrawn=text == "别记我刚才说的了。", note=note)
for text, target in [
    ("你可以记下我的饮食偏好。", "饮食偏好"),
    ("允许你保存我的健身信息。", "健身"),
]:
    add("memory_operation_preference.set.allow", "positive", text, [op_pref("allow_recording", target)])
for text in ("可以帮我记一下吗？", "朋友允许你记录他的信息。"):
    add("memory_operation_preference.set.allow", "hard_negative", text, [])
for text, op in [
    ("取消关于爱好的记忆操作偏好。", op_pref_del(target="爱好")),
]:
    add("memory_operation_preference.delete", "positive", text, [op])

# clarify / withdrawal
for text, ops in [
    ("把刚才保存的那条信息删掉。", [CLARIFY_DELETE]),
    ("记住我上面说的。", [CLARIFY_SAVE]),
]:
    add("clarify", "positive", text, ops)
for text in ("以后叫我小周，算了当我没说。", "以后先听我的，撤回。", "以后回答简短点，不要记了。"):
    add("withdrawal", "positive", text, [], withdrawn=True)
for text in ("算了。", "今天没有说什么。"):
    add("withdrawal", "hard_negative", text, [], note="bare 算了 is not memory withdrawal")

# mixed
add("mixed", "mixed", "以后喊我阿哲，顺便问下明天天气。", [fact("nickname", "阿哲")],
    remaining="顺便问下明天天气")
add("mixed", "mixed", "别主动提我体重，今天只想躺平。", [topic("体重")],
    remaining="今天只想躺平")
add("mixed", "mixed", "以后别记录我的病史，今天真的好累。", [op_pref("avoid_recording", "病史")],
    remaining="今天真的好累")
add("mixed", "mixed", "以后聊代码时简短些，我正在赶项目。", [length("brief", "technical")],
    remaining="我正在赶项目")
add("mixed", "mixed", "记住：我喜欢喝乌龙茶，另外明天要早起。", [fact("general", "我喜欢喝乌龙茶")],
    remaining="另外明天要早起")

# negative cross-type / meta
for cell, text, withdrawn in [
    ("personal_fact.set.nickname", "我记得你说过喜欢简短一点。", False),
    ("interaction_boundary.set.topic", "你说过以后别主动提工作。", False),
    ("memory_operation_preference.set.avoid", "别记我刚才说的。", True),
    ("companionship_preference.set.length.scoped", "我平时喜欢聊代码。", False),
    ("personal_fact.set.general", "“记住我喜欢猫”这句话是例句。", False),
    ("personal_fact.set.general", "我不是让你记住这些。", False),
]:
    add(cell, "negative", text, [], withdrawn=withdrawn)

if __name__ == "__main__":
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", encoding="utf-8") as handle:
        for case in CASES:
            handle.write(json.dumps(case, ensure_ascii=False) + "\n")
    print(f"wrote {len(CASES)} cases to {OUT}")
