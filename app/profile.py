"""EXP-029 画像词表，供校验、召回与提示词构建共用。"""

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
    "art_design": ("画画", "绘画", "设计", "艺术", "插画", "手绘", "涂鸦", "修图", "美术", "书法"),
    "career_development": ("职业", "求职", "面试", "换工作", "跳槽", "转行", "找工作", "简历", "晋升", "升职", "职业规划"),
    "film_animation": ("电影", "影视", "动漫", "动画", "追剧", "看剧", "番剧", "纪录片", "综艺", "追番", "二次元"),
    "games": ("游戏", "手游", "端游", "打游戏", "开黑", "电竞", "主机游戏", "掌机"),
    "music": ("音乐", "唱歌", "乐器", "听歌", "演唱会", "钢琴", "吉他", "民谣", "乐队", "说唱", "音乐会", "作曲", "架子鼓"),
    "pets": ("宠物", "小猫", "小狗", "养猫", "养狗", "猫咪", "狗狗", "猫猫", "撸猫", "遛狗", "毛孩子", "猫粮", "狗粮"),
    "programming_technology": ("编程", "代码", "写程序", "技术", "写代码", "程序员", "python", "java", "前端", "后端", "算法", "数据库", "调试", "开源", "github", "编程语言"),
    "reading_writing": ("阅读", "读书", "写作", "小说", "看书", "书单", "写文章", "散文", "诗歌", "网文", "文学", "随笔", "写小说"),
    "social": ("社交", "聚会", "交朋友", "聚餐", "派对", "约朋友", "人脉", "团建"),
    "sports_fitness": ("运动", "健身", "跑步", "篮球", "足球", "瑜伽", "游泳", "骑行", "羽毛球", "网球", "健身房", "撸铁", "马拉松"),
    "study_exam": ("学习", "考试", "复习", "备考", "考研", "考证", "刷题", "背单词", "网课", "考公", "雅思", "托福", "四六级", "研究生", "留学"),
    "travel_outdoor": ("旅行", "旅游", "户外", "露营", "徒步", "背包", "穷游", "自驾", "爬山", "登山", "野营", "出游", "度假"),
}


def interest_topics(text: str) -> set[str]:
    value = normalize("NFKC", text or "").casefold()
    return {
        label for label, cues in INTEREST_CUES.items()
        if any(normalize("NFKC", cue).casefold() in value for cue in cues)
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
