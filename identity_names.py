#!/usr/bin/env python3
"""Normalize concrete object identity names without changing attributes."""

from __future__ import annotations

import re


# These words describe an instance rather than its object identity.  Keep the
# list intentionally coarse and aligned with the selectable attribute system.
ATTRIBUTE_WORDS = {
    # colour / appearance
    "black", "blue", "brown", "cyan", "gold", "golden", "gray", "green",
    "grey", "orange", "pink", "purple", "red", "silver", "white", "yellow",
    "beige", "dark", "light", "bright", "transparent", "translucent",
    "multicolor", "multicolored", "colourful", "colorful",
    # size / proportion
    "tiny", "small", "medium", "large", "big", "huge", "mini", "miniature",
    "oversized", "long", "short", "wide", "narrow", "tall", "thin", "thick",
    # material
    "metallic", "metal", "wooden", "wood", "plastic", "ceramic", "rubber",
    "silicone", "fabric", "textile", "paper", "cardboard", "leather", "stone",
    "concrete", "glass", "steel", "aluminum", "aluminium", "iron", "copper",
    "foam", "porcelain",
    # shape / texture / condition
    "round", "circular", "square", "rectangular", "oval", "triangular",
    "cylindrical", "flat", "curved", "straight", "compact", "elongated",
    "irregular", "smooth", "rough", "granular", "fibrous", "ridged",
    "grooved", "mesh", "perforated", "bumpy", "wrinkled", "porous", "spongy",
    "striped", "spotted", "patterned", "glossy", "matte", "soft", "hard",
    "shiny", "dirty", "clean", "broken", "open", "closed",
}

ATTRIBUTE_PHRASES = {
    "block like", "sheet like", "ring like", "container like", "rod like",
    "tube like", "multi part",
}

# These modifiers describe what an object is used for, contains, or how it is
# configured.  They must not split one basic visual object class into many
# leaves (for example coffee cup / lidded cup / travel cup).
PURPOSE_FUNCTION_WORDS = {
    "baby", "bathroom", "beer", "beverage", "calligraphy", "cleaning", "coffee",
    "cooking", "decorative", "dining", "dispensing", "disposable",
    "drinking", "electric", "electronic", "foldable", "folding", "food",
    "garden", "gardening", "handled", "insulated", "kitchen",
    "laboratory", "lidded", "makeup", "manual", "measuring", "medical", "mixing",
    "office", "outdoor", "pet", "portable", "protective", "reusable",
    "paint", "painting", "serving", "soup", "spray", "storage", "tea",
    "thermal", "thermos", "toilet", "travel", "water", "wine", "writing",
}

PURPOSE_FUNCTION_PHRASES = {
    "for drinking", "for serving", "for storage", "for travel",
    "with a handle", "with handle", "with a lid", "with lid",
    "multi purpose", "multi use",
}

# Unambiguous subtype nouns that should share the same basic object identity.
# Ambiguous standalone words such as ``glass`` are deliberately not mapped:
# the vision step is instructed to emit ``cup`` for a drinking glass, while a
# piece of glass must remain possible as a material object.
BASIC_CATEGORY_ALIASES = {
    "goblet": "cup",
    "mug": "cup",
    "teacup": "cup",
    "thermos": "cup",
    "tumbler": "cup",
    "drinking glass": "cup",
    "wine glass": "cup",
}

ZH_ATTRIBUTE_TERMS = (
    "多色", "彩色", "透明", "半透明", "黑色", "蓝色", "棕色", "褐色", "青色",
    "金色", "灰色", "绿色", "橙色", "粉色", "紫色", "红色", "银色", "白色",
    "黄色", "米色", "深色", "浅色", "明亮", "微型", "小型", "中型", "大型",
    "超大", "细长", "宽大", "狭窄", "高大", "薄型", "厚重", "金属制", "金属",
    "木制", "木质", "塑料制", "塑料", "陶瓷制", "陶瓷", "橡胶制", "橡胶",
    "硅胶制", "硅胶", "织物", "纸质", "纸板", "皮革", "石制", "玻璃制",
    "玻璃", "钢制", "铝制", "铁制", "铜制", "泡沫", "瓷制", "圆形", "方形",
    "矩形", "椭圆形", "三角形", "圆柱形", "扁平", "弯曲", "笔直", "块状",
    "片状", "环状", "容器状", "杆状", "管状", "不规则", "平滑", "粗糙",
    "颗粒状", "纤维状", "有棱纹", "有凹槽", "网状", "多孔", "凹凸", "褶皱",
    "海绵状", "条纹", "斑点", "有图案", "光亮", "哑光", "柔软", "坚硬",
    "脏污", "干净", "破损", "打开的", "关闭的",
)


def strip_identity_attributes(value: object, fallback: str = "object") -> str:
    """Return a coarse basic object name without instance or purpose modifiers.

    A standalone ambiguous word such as ``orange`` or ``glass`` is retained:
    deleting the whole name would lose a potentially valid object identity.
    """
    original = " ".join(str(value or "").strip().lower().replace("_", " ").split())
    if not original:
        return fallback
    normalized = re.sub(r"[-/]", " ", original)
    normalized = " ".join(normalized.split())
    if normalized in BASIC_CATEGORY_ALIASES:
        return BASIC_CATEGORY_ALIASES[normalized]
    for phrase in sorted(
        ATTRIBUTE_PHRASES | PURPOSE_FUNCTION_PHRASES, key=len, reverse=True
    ):
        normalized = re.sub(rf"\b{re.escape(phrase)}\b", " ", normalized)
    tokens = re.findall(r"[a-z0-9']+", normalized)
    # In an English noun phrase the final token is normally the head noun.
    # Preserve it even when it is ambiguous with a material (soldering iron,
    # angle iron, drinking glass); coarse attributes occur before that noun.
    words = [
        word for index, word in enumerate(tokens)
        if (
            word not in ATTRIBUTE_WORDS | PURPOSE_FUNCTION_WORDS
            or index == len(tokens) - 1
        )
        and not word.isdigit()
    ]
    cleaned = " ".join(words).strip()
    cleaned = BASIC_CATEGORY_ALIASES.get(cleaned, cleaned)
    return cleaned or original or fallback


def strip_identity_attributes_zh(value: object, fallback: str = "待核对物体") -> str:
    original = "".join(str(value or "").strip().split())
    if not original:
        return fallback
    cleaned = original
    for term in sorted(ZH_ATTRIBUTE_TERMS, key=len, reverse=True):
        cleaned = cleaned.replace(term, "")
    cleaned = cleaned.strip(" -_/，、（）()")
    return cleaned or original or fallback
