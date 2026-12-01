"""Names visible in the cooking pot's recipe catalogue."""

import unicodedata


def recipe_name(name):
    return unicodedata.normalize("NFKC", name or "").strip().removeprefix("普通")


# These readings come from the small catalogue captions. The detail pane must
# still independently identify the full requested recipe before cooking.
_CARD_READINGS = {
    "友爰团子": "友爱团子",
    "璐璐卡营养镒": "璐璐卡营养餐",
    "璐璐卡爰心膳(改)": "璐璐卡爱心药膳(改)",
    "璐璐卡爰心药膳(改)": "璐璐卡爱心药膳(改)",
    "大块头炭烤": "大块头炭烤肉",
}


def recipe_card_name(caption):
    caption = recipe_name(caption)
    return _CARD_READINGS.get(caption, caption)


KNOWN_FOOD_RECIPES = (
    "玉米煎饼",
    "惊奇爆谷",
    "禽肉卷饼",
    "大块头炭烤肉",
    "甘味酱菜",
    "红萝排骨汤",
    "清爽沙拉",
    "浮浮云朵糖",
    "友爱团子",
    "星临者素肉丸",
    "红茄蜜",
    "飞燕舒芙蕾",
    "蜜汁新月薯",
    "小份波波饼",
    "谷仓满溢",
    "双色派派糖",
    "璐璐卡爱心药膳(改)",
    "璐璐卡营养餐",
    "金麦面包",
    "卷卷蛋饼",
)


def configured_recipes(cfg):
    default = "" if cfg.get("food_auto_select") else "惊奇爆谷"
    values = (cfg.get("food_recipe", default) or "").replace("，", ",").split(",")
    return list(dict.fromkeys(name for value in values if (name := recipe_name(value))))
