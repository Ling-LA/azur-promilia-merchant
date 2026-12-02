"""Dish names from the cooking catalogues, grouped by the required facility."""

import unicodedata


def recipe_name(name):
    title = unicodedata.normalize("NFKC", name or "").strip()
    for quality in ("普通", "优质", "卓越", "完美", "臻品"):
        if title.startswith(quality):
            return title[len(quality):].strip()
    return title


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


# The traveller's handbook lists 161 outputs for building-10001 and 212 for
# building-2027. Multiple output qualities belong to the same recipe card.
# https://azurpromiliahub.com/reference/home/building-10001/
# https://azurpromiliahub.com/reference/home/building-2027/
_POT_PRODUCT_RECIPES = (
    "玉米煎饼",
    "惊奇爆谷",
    "禽肉卷饼",
    "大块头炭烤肉",
    "甘味酱菜",
    "红萝排骨汤",
    "清爽沙拉",
    "浮浮云朵糖",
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
    "奶香薯泥",
    "红烩肉排",
    "新月炖肉",
    "狼牙月薯",
    "夏露露风味烤串",
    "蛋烧满味",
    "风拂麦田",
    "秋日田园派",
    "圆滚滚南瓜包",
    "汁汁炖肉",
    "派派酥",
    "跑得快",
    "火辣辣辣红果",
    "隔夜金麦",
    "中份波波饼",
    "幸运甜糕",
    "金红蜜语",
    "三花露",
    "滋滋盐焗肉",
)

# Cookbook 78 names both kitchens, but the handbook has no product record.
# https://nod.wiki/zh-cn/azur-promilia/items/cookbook-78?view=article
CATALOGUE_ONLY_FOOD_RECIPES = ("红茄烘蛋",)
POT_FOOD_RECIPES = _POT_PRODUCT_RECIPES + CATALOGUE_ONLY_FOOD_RECIPES

SHOP_ONLY_FOOD_RECIPES = (
    "友爱团子",
    "卷卷蛋饼",
    "红茄汁",
    "茄红肉丸",
    "暖洋洋炖菜",
    "浓郁茄汁烩面",
    "金麦腿扒千层",
    "丰获恩典",
    "南瓜杰克蛋糕",
    "珍珠薯泥",
    "大份波波饼",
)

KNOWN_FOOD_RECIPES = POT_FOOD_RECIPES + SHOP_ONLY_FOOD_RECIPES


def configured_recipes(cfg):
    default = "" if cfg.get("food_auto_select") else "惊奇爆谷"
    values = (cfg.get("food_recipe", default) or "").replace("，", ",").split(",")
    return list(dict.fromkeys(name for value in values if (name := recipe_name(value))))
