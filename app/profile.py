"""EXP-029 profile vocabulary shared by validation, recall and the prompt."""

import re
from unicodedata import normalize

PROFILE_LABELS = {
    "personality_traits": {
        "agreeable": "容易体谅他人", "assertive": "表达立场明确", "casual": "随性",
        "conservative": "偏保守", "emotionally_stable": "情绪较稳定", "extroverted": "偏外向",
        "high_conscientiousness": "注重计划和细节", "introverted": "偏内向",
        "open": "愿意尝试新事物", "sensitive": "感受较细腻",
    },
    "interests": {
        "art_design": "艺术设计", "career_development": "职业发展", "film_animation": "影视动漫",
        "games": "游戏", "music": "音乐", "pets": "宠物", "programming_technology": "编程技术",
        "reading_writing": "阅读写作", "social": "社交", "sports_fitness": "运动健身",
        "study_exam": "学习考试", "travel_outdoor": "旅行户外",
    },
    "style": {
        "brief": "简洁", "colloquial": "口语化", "detailed": "较详细", "direct": "直接",
        "emoji_user": "可适当用表情", "formal": "较正式", "high_emotional_expression": "感情表达较丰富",
        "humorous": "可以轻松幽默", "indirect": "委婉", "low_emotional_expression": "感情表达较克制",
        "rational": "偏理性",
    },
}

INTEREST_CUES = {
    "art_design": ("画画", "绘画", "设计", "艺术"),
    "career_development": ("职业", "求职", "面试", "换工作"),
    "film_animation": ("电影", "影视", "动漫", "动画", "追剧"),
    "games": ("游戏", "手游"),
    "music": ("音乐", "唱歌", "乐器", "听歌", "演唱会", "钢琴", "吉他"),
    "pets": ("宠物", "小猫", "小狗", "养猫", "养狗"),
    "programming_technology": ("编程", "代码", "写程序", "技术"),
    "reading_writing": ("阅读", "读书", "写作", "小说"),
    "social": ("社交", "聚会", "交朋友"),
    "sports_fitness": ("运动", "健身", "跑步", "篮球", "足球"),
    "study_exam": ("学习", "考试", "复习", "备考"),
    "travel_outdoor": ("旅行", "旅游", "户外", "露营", "徒步"),
}


def known_profile_label(dimension: str, label: str) -> bool:
    return label in PROFILE_LABELS.get(dimension, {})


# The reply model sees prior context. Only explicit self-description in the
# current user message can turn its label into a new confidence event.
def current_profile_evidence(dimension, label, text):
    if not 2 <= len(text) <= 160:
        return None
    normalized = normalize("NFKC", text).strip().rstrip("。.!！")
    if re.search(r"[，,；;。！？!?\n“”「」\"`]|假如|如果|别人|不喜欢|不再|没兴趣|这次|今天|最近", normalized):
        return None
    if dimension == "interests":
        match = re.fullmatch(r"我(?:一直|真的|特别|很|平时|本来){0,3}(?:喜欢|热爱|爱|痴迷于)(.+)", normalized)
        cues = (*INTEREST_CUES.get(label, ()), PROFILE_LABELS[dimension].get(label, ""))
        direct = bool(match and any(cue and cue in match[1] for cue in cues))
    else:
        value = PROFILE_LABELS.get(dimension, {}).get(label)
        if value is None or label in ("brief", "detailed"):
            return None
        aliases = "|".join(re.escape(term) for term in dict.fromkeys((value, value.removeprefix("偏"))))
        direct = bool(re.fullmatch(
            r"我(?:自己)?(?:的表达|说话|性格)?(?:是|属于|比较|一直|有点)?(?:" + aliases + ")",
            normalized,
        ))
    return text if direct else None
