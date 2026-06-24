"""Query parsing: extract color / position / usage keywords for metadata boosting."""

from __future__ import annotations

import re
from dataclasses import dataclass, field

_COLORS = {
    "red": ["红", "red", "crimson", "scarlet"],
    "blue": ["蓝", "blue", "cyan", "navy", "azure"],
    "green": ["绿", "green", "lime", "emerald"],
    "yellow": ["黄", "yellow", "gold"],
    "orange": ["橙", "orange"],
    "purple": ["紫", "purple", "violet"],
    "white": ["白", "white"],
    "black": ["黑", "black", "dark"],
}

_POSITIONS = {
    "top": ["顶部", "上方", "上面", "top", "upper"],
    "bottom": ["底部", "下方", "下面", "bottom", "lower"],
    "left": ["左", "left", "左侧"],
    "right": ["右", "right", "右侧"],
    "center": ["中间", "中央", "center", "central", "middle"],
    "top-left": ["左上", "top-left", "upper-left"],
    "top-right": ["右上", "top-right", "upper-right"],
    "bottom-left": ["左下", "bottom-left", "lower-left"],
    "bottom-right": ["右下", "bottom-right", "lower-right"],
}

_USAGES = {
    "icon": ["图标", "icon", "logo", "symbol"],
    "background": ["背景", "background", "backdrop", "wallpaper"],
    "cover": ["封面", "cover", "header"],
    "illustration": ["插图", "illustration", "graphic"],
    "chart": ["图表", "chart", "diagram", "data"],
}


@dataclass
class ParsedQuery:
    raw: str
    colors: list[str] = field(default_factory=list)
    positions: list[str] = field(default_factory=list)
    usages: list[str] = field(default_factory=list)
    # True if query seems to be about a specific region/object (vs whole image)
    is_local: bool = False


def parse_query(query: str) -> ParsedQuery:
    q_lower = query.lower()
    colors = [k for k, synonyms in _COLORS.items() if any(s in q_lower for s in synonyms)]
    positions = [k for k, synonyms in _POSITIONS.items() if any(s in q_lower for s in synonyms)]
    usages = [k for k, synonyms in _USAGES.items() if any(s in q_lower for s in synonyms)]
    is_local = bool(positions or re.search(r"(区域|region|corner|角|局部|局部|icon|图标|object|物体)", q_lower))
    return ParsedQuery(raw=query, colors=colors, positions=positions, usages=usages, is_local=is_local)
