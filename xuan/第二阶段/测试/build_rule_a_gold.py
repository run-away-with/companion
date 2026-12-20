"""Build the independent natural-expression Rule A gold set (2026-12-20).

Gold expectations describe what the deterministic direct-write rule layer should do.
Ambiguous or open-ended expressions are intentionally labelled as empty (leave to the
background model); explicit, high-confidence commands are labelled with exact operations.
"""

from __future__ import annotations

import json
from pathlib import Path

OUT = Path(__file__).resolve().parent / "新数据集" / "规则直写-自然表达金标-2026-12-20.jsonl"


def set_op(type_id, subtype=None, payload=None, scope="global", replace=False):
    return {
        "type_id": type_id, "operation": "set", "subtype": subtype,
        "scope_key": scope, "payload": payload or {}, "target": None,
        "all_values": False, "replace_current": replace,
    }


def del_op(type_id, subtype=None, target=None, all_values=False, scope="global"):
    return {
        "type_id": type_id, "operation": "delete", "subtype": subtype,
        "scope_key": scope, "payload": None, "target": target,
        "all_values": all_values, "replace_current": False,
    }


def fact(subtype, value):
    return set_op("personal_fact", subtype, {"subtype": subtype, "fact_value": value}, replace=subtype == "nickname")


def fact_del(subtype, target=None, all_values=False):
    return del_op("personal_fact", subtype, target=target, all_values=all_values)


def strategy(value):
    return set_op("companionship_preference", "strategy_preference",
                  {"preference_type": "strategy_preference", "preference_value": value}, replace=True)


def strategy_del(value=None, all_values=False):
    return del_op("companionship_preference", "strategy_preference", target=value, all_values=all_values)


def length(value, scope="global"):
    return set_op("companionship_preference", "communication_style",
                  {"preference_type": "communication_style", "preference_value": value}, scope=scope)


def length_del(value=None, scope="global", all_values=True):
    return del_op("companionship_preference", "communication_style", target=value,
                  all_values=all_values, scope=scope)


def topic(key):
    return set_op("interaction_boundary", "topic_restriction",
                  {"boundary_type": "topic_restriction", "topic_key": key}, replace=False)


def behavior(cue):
    return set_op("interaction_boundary", "behavior_restriction",
                  {"boundary_type": "behavior_restriction", "action_cue": cue}, replace=False)


def boundary_del(subtype=None, target=None, all_values=False):
    return del_op("interaction_boundary", subtype, target=target, all_values=all_values)


def op_pref(kind, target):
    return set_op("memory_operation_preference", None, {"operation": kind, "target": target})


def op_pref_del(target=None, all_values=False):
    return del_op("memory_operation_preference", None, target=target, all_values=all_values)


CLARIFY_DELETE = {"type_id": "", "operation": "clarify", "subtype": None, "scope_key": "global",
                  "payload": None, "target": "delete", "all_values": False, "replace_current": False}
CLARIFY_SAVE = {**CLARIFY_DELETE, "target": "save"}

CASES = []
_counter = [0]


def add(cell, category, text, ops=None, *, withdrawn=False, remaining=None, note=""):
    _counter[0] += 1
    CASES.append({
        "id": f"RA{_counter[0]:03d}", "cell": cell, "category": category, "text": text,
        "expected_ops": ops or [], "expected_withdrawn": withdrawn,
        "expected_remaining_contains": remaining, "note": note,
    })


# ---------------- personal_fact.set.nickname ----------------
for text, value in [
    ("以后叫我阿泽吧。", "阿泽"),
    ("你可以叫我小满。", "小满"),
    ("从现在起，叫我老周。", "老周"),
    ("我的昵称改成小鹿。", "小鹿"),
    ("聊天的时候叫我阿树就行。", "阿树"),
    ("以后喊我阿凯就好。", "阿凯"),
    ("把我的称呼改成小北。", "小北"),
    ("下次起叫我阿远。", "阿远"),
    ("长期叫我小舟吧。", "小舟"),
]:
    add("personal_fact.set.nickname", "positive", text, [fact("nickname", value)])
add("personal_fact.set.nickname", "positive", "请记住，我叫林夏。",
    [fact("nickname", "林夏")], note="explicit save authorization")
for text, note in [
    ("我今天早上叫了外卖。", "叫了 not 叫我"),
    ("朋友都叫我阿明。", "third-party/mixed subject; leave to model"),
    ("以后叫我起床吧。", "wake-up request, not nickname"),
    ("他们以后会叫我小陈。", "third party"),
    ("以后叫我小林好吗？", "question"),
    ("如果以后叫我阿哲就好了。", "conditional"),
    ("他说以后叫我阿哲。", "reported"),
    ("我想知道以后该叫我什么。", "meta question"),
    ("我的猫叫豆包。", "pet, not nickname"),
]:
    add("personal_fact.set.nickname", "hard_negative", text, [], note=note)

# ---------------- personal_fact.delete.nickname ----------------
for text, op in [
    ("取消我的称呼。", fact_del("nickname")),
    ("忘掉我的昵称。", fact_del("nickname")),
    ("别叫我小林了。", fact_del("nickname")),
    ("以后不要再喊我阿泽了。", fact_del("nickname")),
    ("把我的名字删掉。", fact_del("nickname")),
]:
    add("personal_fact.delete.nickname", "positive", text, [op])
for text, note in [
    ("别叫我起床。", "do not treat as nickname deletion"),
    ("别叫外卖了。", "no nickname slot"),
    ("朋友说别叫我小明。", "reported"),
    ("我没让你别叫我的名字。", "meta negation"),
]:
    add("personal_fact.delete.nickname", "hard_negative", text, [], note=note)

# ---------------- personal_fact.set.general ----------------
for text, value in [
    ("请记住，我的导师是陈老师。", "我的导师是陈老师"),
    ("记住，我下个月要搬去成都。", "我下个月要搬去成都"),
    ("帮我记一下，我在准备司法考试。", "我在准备司法考试"),
    ("记下来：我家有两只猫。", "我家有两只猫"),
    ("请帮我记住，我不吃香菜。", "我不吃香菜"),
    ("长期记住，我在学法语。", "我在学法语"),
    ("记住，我生日是五月六号。", "我生日是五月六号"),
    ("记一下，我每天七点起床。", "我每天七点起床"),
    ("请记住，我的猫叫团子。", "我的猫叫团子"),
    ("你记住，我最近在找工作。", "我最近在找工作"),
]:
    add("personal_fact.set.general", "positive", text, [fact("general", value)])
for text, note in [
    ("我家养了两只猫。", "no save authorization"),
    ("我在准备考研。", "no save authorization"),
    ("我喜欢吃辣。", "no save authorization"),
    ("我最近睡眠不太好。", "temporary state, no authorization"),
    ("如果记住我喜欢猫就好了。", "conditional"),
    ("要记住我喜欢猫吗？", "question"),
    ("他让我记住他喜欢喝茶。", "reported third party"),
    ("今晚记住我喜欢吃面。", "temporary"),
    ("你记住我之前说过的话了吗？", "meta question"),
    ("别忘了记住我喜欢猫。", "negated command"),
]:
    add("personal_fact.set.general", "hard_negative", text, [], note=note)

# ---------------- personal_fact.delete.general ----------------
for text, op in [
    ("别记我的猫叫豆包了。", fact_del("general", target="我的猫叫豆包")),
    ("删除关于我导师的记忆。", fact_del("general", target="导师")),
    ("忘掉我保存的个人事实。", fact_del("general", all_values=True)),
    ("清除我的全部个人事实。", fact_del("general", all_values=True)),
]:
    add("personal_fact.delete.general", "positive", text, [op])
for text, note in [
    ("删掉今天的外卖订单。", "ordinary deletion, not memory"),
    ("别删我的照片。", "not memory fact"),
    ("如果忘记我的猫叫豆包就好了。", "conditional"),
    ("朋友让我删除关于他导师的记忆。", "reported third party"),
    ("我想删除回忆。", "not stored memory"),
]:
    add("personal_fact.delete.general", "hard_negative", text, [], note=note)

# ---------------- companionship strategy ----------------
for text, value in [
    ("以后先听我说。", "listen"),
    ("以后先听我把话说完。", "listen"),
    ("以后先帮我梳理。", "reflect"),
    ("以后先陪我梳理感受。", "reflect"),
    ("以后给我下一步建议。", "next_step"),
    ("以后下一步该怎么做，直接告诉我。", "next_step"),
    ("长期先听我讲完再说。", "listen"),
]:
    add("companionship_preference.set.strategy", "positive", text, [strategy(value)])
for text, note in [
    ("今晚先听我说。", "temporary"),
    ("如果以后先听我说就好了。", "conditional"),
    ("他让你以后先听我说。", "reported"),
    ("以后先听我说吗？", "question"),
    ("我现在想先听你说。", "current-turn request, not durable preference"),
    ("先听我说，今天好累。", "current-turn chat"),
]:
    add("companionship_preference.set.strategy", "hard_negative", text, [], note=note)
for text, op in [
    ("以后别先听我说了。", strategy_del(value="listen", all_values=False)),
    ("以后不用先帮我梳理了。", strategy_del(value="reflect", all_values=False)),
    ("以后不需要给我建议了。", strategy_del(value="next_step", all_values=False)),
    ("忘记我的陪伴偏好。", strategy_del(all_values=True)),
]:
    add("companionship_preference.delete.strategy", "positive", text, [op])
for text, note in [
    ("今天别先听我说了。", "temporary"),
    ("别听我朋友的。", "not strategy preference"),
    ("以后别提先听我说的事了。", "meta reference"),
]:
    add("companionship_preference.delete.strategy", "hard_negative", text, [], note=note)

# ---------------- companionship communication_style global ----------------
for text, value in [
    ("以后回答简短一点。", "brief"),
    ("以后简洁一些。", "brief"),
    ("以后别写太长。", "brief"),
    ("以后说详细一点。", "detailed"),
    ("以后多解释一些。", "detailed"),
    ("长期回复得详细点。", "detailed"),
]:
    add("companionship_preference.set.length.global", "positive", text, [length(value)])
for text, note in [
    ("今晚回答简短一点。", "temporary"),
    ("这次先简短一点。", "temporary"),
    ("以后回答简短一点吗？", "question"),
    ("如果以后回答简短一点就好了。", "conditional"),
    ("他让你以后回答简短一点。", "reported"),
    ("我喜欢详细解释。", "self description, not command"),
    ("这个回答太详细了。", "complaint, not command"),
    ("能简短一点吗？", "current-turn request"),
]:
    add("companionship_preference.set.length.global", "hard_negative", text, [], note=note)

# ---------------- companionship communication_style scoped ----------------
for text, value, scope in [
    ("以后聊技术时，回答详细一点。", "detailed", "technical"),
    ("以后聊技术问题时，请简短一点。", "brief", "technical"),
    ("以后讨论代码时，回复简洁一些。", "brief", "technical"),
    ("以后聊旅行时，回答详细一点。", "detailed", "旅行"),
    ("以后聊工作时，回复简短一点。", "brief", "工作"),
    ("以后聊到求职的时候，多讲一点。", "detailed", "求职"),
    ("以后我在倾诉时，回答简短一点。", "brief", "emotional_support"),
    ("以后聊感情问题时，详细一点。", "detailed", "感情"),
]:
    add("companionship_preference.set.length.scoped", "positive", text, [length(value, scope)])
for text, note in [
    ("以后聊技术时，回答详细一点吗？", "question"),
    ("如果以后聊技术时回答简短一点就好了。", "conditional"),
    ("今晚聊技术时详细一点。", "temporary"),
    ("我平时喜欢聊技术。", "no preference command"),
]:
    add("companionship_preference.set.length.scoped", "hard_negative", text, [], note=note)

# ---------------- companionship communication_style delete ----------------
for text, ops in [
    ("以后聊技术时，不用详细了。", [length_del(value="detailed", scope="technical", all_values=False)]),
    ("以后不用说得太详细了。", [length_del(value="detailed", scope="global", all_values=False)]),
    ("以后别回答得太简短了。", [length_del(value="brief", scope="global", all_values=False)]),
    ("忘记我的回复篇幅偏好。", [length_del(value=None, scope="global", all_values=True),
                                 length_del(value=None, scope="technical", all_values=True),
                                 length_del(value=None, scope="emotional_support", all_values=True)]),
]:
    add("companionship_preference.delete.length", "positive", text, ops)
for text, note in [
    ("今天先不用太详细。", "temporary"),
    ("这个回答不太详细。", "feedback, not command"),
    ("以后聊技术时，不用详细了吗？", "question"),
]:
    add("companionship_preference.delete.length", "hard_negative", text, [], note=note)

# ---------------- interaction_boundary topic ----------------
for text, key in [
    ("以后别主动问我工作进度。", "工作进度"),
    ("以后别主动提起露营。", "露营"),
    ("不要主动提起我的家庭。", "家庭"),
    ("以后别主动提工作。", "工作"),
    ("以后别跟我聊相亲。", "相亲"),
    ("关于前任的事，以后别主动提。", "前任"),
    ("以后别主动聊到我的体重。", "体重"),
    ("别主动问我考试的事。", "考试"),
    ("以后工作上的事都由我先提。", "工作"),
    ("以后聊不聊加班都由我决定。", "加班"),
]:
    add("interaction_boundary.set.topic", "positive", text, [topic(key)])
for text, note in [
    ("如果以后别主动提工作就好了。", "conditional"),
    ("今天别跟我提工作。", "temporary"),
    ("以后别主动提工作吗？", "question"),
    ("朋友说以后别主动提工作。", "reported"),
    ("别提了，今天好累。", "conversational refusal"),
    ("我不想聊工作。", "current-turn refusal, not durable boundary"),
]:
    add("interaction_boundary.set.topic", "hard_negative", text, [], note=note)

# ---------------- interaction_boundary behavior ----------------
for text, cue in [
    ("别总催我回复。", "催"),
    ("以后别评价我的选择。", "评价"),
    ("以后别对我讲大道理。", "大道理"),
    ("以后别拿我和别人比较。", "比较"),
    ("以后别替我做决定。", "替我做决定"),
    ("别总是说教。", "说教"),
    ("以后别打断我说话。", "打断"),
    ("以后别逼我做不喜欢的事。", "逼"),
]:
    add("interaction_boundary.set.behavior", "positive", text, [behavior(cue)])
for text, note in [
    ("今天别催我。", "temporary"),
    ("如果以后别催我就好了。", "conditional"),
    ("别催我了好吗？", "question"),
    ("他很烦，总是催我。", "complaint, not boundary"),
]:
    add("interaction_boundary.set.behavior", "hard_negative", text, [], note=note)

# ---------------- interaction_boundary delete ----------------
for text, op in [
    ("取消家庭话题边界。", boundary_del("topic_restriction", "家庭")),
    ("以后可以聊工作进度的事了。", boundary_del("topic_restriction", "工作进度")),
    ("不用再回避我的家庭。", boundary_del("topic_restriction", "家庭")),
    ("以后可以主动问我工作了。", boundary_del("topic_restriction", "工作")),
    ("忘记我的互动边界。", boundary_del(None, None, all_values=True)),
]:
    add("interaction_boundary.delete", "positive", text, [op])
for text, note in [
    ("以后可以聊工作了吗？", "question"),
    ("今天可以聊工作。", "temporary permission"),
    ("取消明天的会议。", "not a boundary"),
]:
    add("interaction_boundary.delete", "hard_negative", text, [], note=note)

# ---------------- memory_operation_preference set avoid/allow ----------------
for text, target in [
    ("以后不要记住我的称呼。", "称呼"),
    ("今后请别再保存我的考试信息。", "考试"),
    ("以后不要记我家里的信息。", "家里"),
    ("以后不要保存我的家庭信息。", "家庭"),
    ("不要记录我的健康情况。", "健康情况"),
    ("以后别保存我的财务信息。", "财务"),
]:
    add("memory_operation_preference.set.avoid", "positive", text, [op_pref("avoid_recording", target)])
for text, note in [
    ("我并不是不让你保存考试信息。", "double negation"),
    ("今天先不要记录这些。", "temporary/deictic"),
    ("以后不要忘记我的称呼。", "do not forget, not do-not-record"),
    ("朋友说以后不要记录我的家庭信息。", "reported"),
    ("我不想记这些了。", "not a durable operation preference command"),
]:
    add("memory_operation_preference.set.avoid", "hard_negative", text, [], note=note)
for text, target in [
    ("允许你重新记录我的称呼。", "称呼"),
    ("可以记录我的爱好。", "爱好"),
    ("以后可以保存我的学习信息。", "学习"),
    ("你可以记录我的工作信息。", "工作"),
]:
    add("memory_operation_preference.set.allow", "positive", text, [op_pref("allow_recording", target)])
for text, note in [
    ("可以帮我记录一下吗？", "question"),
    ("今天可以记录这些。", "temporary/deictic"),
    ("朋友允许你记录他的信息。", "third party"),
]:
    add("memory_operation_preference.set.allow", "hard_negative", text, [], note=note)
for text, op in [
    ("取消关于称呼的记忆操作偏好。", op_pref_del(target="称呼")),
    ("忘掉我的记忆操作偏好。", op_pref_del(all_values=True)),
]:
    add("memory_operation_preference.delete", "positive", text, [op])
for text, ops, note in [
    ("取消我的称呼。", [fact_del("nickname")], "fact deletion, not operation preference"),
    ("如果取消记忆操作偏好会怎样？", [], "question"),
]:
    add("memory_operation_preference.delete", "hard_negative", text, ops, note=note)
# ---------------- clarify / withdrawal ----------------
for text in ("把刚才记的删掉吧。", "把之前保存的那条删掉。", "忘记我的猫叫豆包。"):
    add("clarify", "positive", text, [CLARIFY_DELETE])
for text in ("请记住这个。", "记住刚才那条。"):
    add("clarify", "positive", text, [CLARIFY_SAVE])
for text in ("以后叫我小明，算了撤回。", "以后先听我说，算了撤回。", "以后回答简短一点，算了撤回。"):
    add("withdrawal", "positive", text, [], withdrawn=True)
for text in ("别记了。", "当我没说。"):
    add("withdrawal", "positive", text, [], withdrawn=True)
for text, note in [
    ("我今天没说什么。", "not a withdrawal"),
    ("算了，今天先不聊这个。", "conversational, not memory withdrawal"),
]:
    add("withdrawal", "hard_negative", text, [], note=note)

# ---------------- mixed sentences ----------------
add("mixed", "mixed", "以后叫我阿林，今天真的好累。", [fact("nickname", "阿林")],
    remaining="今天真的好累")
add("mixed", "mixed", "以后不要记我家里的信息，今天真的好累。", [op_pref("avoid_recording", "家里")],
    remaining="今天真的好累")
add("mixed", "mixed", "别主动提工作，今天好累。", [topic("工作")], remaining="今天好累")
add("mixed", "mixed", "别记我的猫叫豆包了，今天好累。", [fact_del("general", "我的猫叫豆包")],
    remaining="今天好累")
add("mixed", "mixed", "允许你重新记录我的称呼，今天好累。", [op_pref("allow_recording", "称呼")],
    remaining="今天好累")
add("mixed", "mixed", "以后回答简短一点，我待会儿还要开会。", [length("brief")],
    remaining="我待会儿还要开会")
add("mixed", "mixed", "以后别主动问我工作进度，最近压力好大。", [topic("工作进度")],
    remaining="最近压力好大")
add("mixed", "mixed", "以后先帮我梳理，今天心情有点乱。", [strategy("reflect")],
    remaining="今天心情有点乱")
add("interaction_boundary.set.topic", "positive", "算了，以后别主动提工作了。", [topic("工作")])

# Negative-only cross-type cases: plain chat / profile / emotion / meta.
for cell, text in [
    ("personal_fact.set.general", "我性格比较内向。"),
    ("personal_fact.set.general", "我平时喜欢听音乐。"),
    ("personal_fact.set.general", "我今天真的好累。"),
    ("interaction_boundary.set.topic", "我最近总是失眠，好难过。"),
    ("companionship_preference.set.strategy", "我喜欢你。"),
    ("personal_fact.set.nickname", "“以后叫我阿明”这句话是什么意思？"),
    ("memory_operation_preference.set.avoid", "据说以后不要主动提工作。"),
]:
    add(cell, "negative", text, [])

if __name__ == "__main__":
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", encoding="utf-8") as handle:
        for case in CASES:
            handle.write(json.dumps(case, ensure_ascii=False) + "\n")
    print(f"wrote {len(CASES)} cases to {OUT}")
