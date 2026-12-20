"""历史查询 profile：不同链路共享同一查询入口，但显式声明各自需要的历史范围。"""

from dataclasses import dataclass


@dataclass(frozen=True)
class HistoryProfile:
    name: str
    include_all_kinds: bool = False
    include_paused: bool = False
    prefer_remaining_text: bool = True


CHAT = HistoryProfile(name="chat", include_paused=True, prefer_remaining_text=False)
SAFETY = HistoryProfile(name="safety", include_all_kinds=True, prefer_remaining_text=False)
EXTRACTION = HistoryProfile(name="extraction", include_paused=False)
HISTORY_PROFILES = {profile.name: profile for profile in (CHAT, SAFETY, EXTRACTION)}


def history_profile(name: str) -> HistoryProfile:
    try:
        return HISTORY_PROFILES[name]
    except KeyError:
        raise ValueError(f"Unknown history profile: {name}") from None
