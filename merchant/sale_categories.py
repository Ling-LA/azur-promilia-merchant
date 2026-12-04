"""Allowlisted item names as printed on market cards."""

from .food_recipes import KNOWN_FOOD_RECIPES, recipe_name
from .gather_catalogue import CATALOGUE_MATERIALS, MATERIAL_GROUPS


SALE_CATEGORIES = {
    "sell_crafts": "工艺品",
    "sell_raw_materials": "原材料",
    "sell_minerals": "矿物",
    "sell_dishes": "料理",
    "sell_golden_crops": "黄金作物",
}

# Existing policies never allowed these stacks. Enable them only by selection.
BASIC_SALE_CATEGORIES = {"sell_raw_materials", "sell_minerals"}

# Items described in the catalogue as crafts for sale at the trading station.
# https://nod.wiki/zh-cn/azur-promilia/wiki?group=azur-inventory&page=8
CRAFTS = frozenset((
    "苗鸡木雕", "迷你狼神石俑", "皮制加多利摆件", "旋转小马音乐盒",
    "拼色皮革风景画", "铁艺花园雕塑", "森镜木鼓", "古力炉", "浮音风铃",
    "公正之仪摆件", "木关节岩蹄玩具", "彩窗装饰", "雕花首饰盒", "轻羽冠",
    "凝辉吊坠", "密文环饰", "新芽塔香", "凝质晶球", "软绒围巾", "灵角摆饰",
    "锋喙契印", "斑斓羽冠",
))

# CN home_exchange_item and common_item, joined on itemId (404 positive base prices).
# https://github.com/X-Zero-L/AzurPromiliaData/tree/6e932646c8d7a52dd1c87320774e9e4b6ed557b0/CN/tables
# The PC market planner independently has the same 404 item IDs and base prices.
# https://promilia.wiki/market/craft-sales
_CROPS = (
    "金麦", "丰盈玉米", "脆心红萝", "新月薯", "狼椒", "红茄",
    "糖心包菜", "水灵瓜", "金沙南瓜", "派派",
)
GOLDEN_CROPS = frozenset("耀目的" + crop for crop in _CROPS)

MINERALS = frozenset((
    "镜铁矿", "闪硝矿", "空铁矿", "闪锡矿", "苍火黄矿", "风铜矿", "焰光石原石", "白银",
    "坚岩", "尘石", "黄玉", "蓝晶", "镜铁锭", "青铜锭", "风铜锭", "空铁锭",
))
_RAW_MATERIALS = {
    "元素凝质", "兽灵之角", "凝形晶核", "坚岩砖", "尘石砖", "完整的兽皮", "密文轮盘",
    "幽光鳞片", "恒定核心", "斑斓飞羽", "新鲜的兽肉", "新鲜的禽肉", "新鲜的蛋",
    "星质原液", "月麻布", "木炭", "本质之砂", "白糖", "盐", "破损的兽皮",
    "磨损部件", "移形软壳", "空脉叶片", "粗糙皮革", "精鞣皮革", "细密软绒", "苔覆土壤",
    "蜜汁", "软木板", "硬木板", "遗落旧蜕", "醇厚的奶", "锋锐利喙", "顺滑凝脂", "鳞光薄膜",
    "云棉布", "软木", "纤维", "斑红菇", "红果", "清月果", "苦阳果", "桃荔子", "汁石",
    "岚灵花", "飞燕花", "金露花", "加杜莲", "硬木", "月麻", "云棉",
}
_PROCESSED_INGREDIENTS = {
    "金麦面粉", "玉米粉", "派派粉", "狼椒粉", "红茄酱", "新月薯泥",
}

# The exchange lists these five dishes without a quality prefix. Each remaining
# family below has five distinct trade items. Cooking unlocks use a separate list.
_UNGRADED_DISHES = {"金红蜜语", "飞燕舒芙蕾", "璐璐卡爱心药膳(改)", "三花露", "滋滋盐焗肉"}
_GRADED_DISHES = (
    "友爱团子", "双色派派糖", "大块头炭烤肉", "小份波波饼", "惊奇爆谷", "星临者素肉丸",
    "浮浮云朵糖", "清爽沙拉", "玉米煎饼", "璐璐卡营养餐", "甘味酱菜", "禽肉卷饼",
    "红茄蜜", "红萝排骨汤", "蜜汁新月薯", "卷卷蛋饼", "圆滚滚南瓜包", "夏露露风味烤串",
    "奶香薯泥", "幸运甜糕", "新月炖肉", "汁汁炖肉", "派派酥", "火辣辣辣红果", "狼牙月薯",
    "秋日田园派", "红烩肉排", "蛋烧满味", "蜂蜜松饼", "谷仓满溢", "跑得快", "金麦奶早餐",
    "金麦面包", "隔夜金麦", "风拂麦田", "丰获恩典", "南瓜杰克蛋糕", "浓郁茄汁烩面",
    "珍珠薯泥", "红茄汁", "红茄烘蛋", "茄红肉丸", "暖洋洋炖菜", "金麦腿扒千层",
)


def _graded_items(families):
    return {grade + name for name in families for grade in ("普通", "优质", "卓越", "完美", "臻品")}


SALE_CATALOGUE = {
    name: category for category, names in (
        ("sell_crafts", CRAFTS),
        ("sell_raw_materials", _RAW_MATERIALS | _graded_items((*_CROPS, *_PROCESSED_INGREDIENTS))),
        ("sell_minerals", MINERALS),
        ("sell_dishes", _UNGRADED_DISHES | _graded_items(_GRADED_DISHES)),
        ("sell_golden_crops", GOLDEN_CROPS),
    )
    for name in names
}

# Older policy names and card readings remain valid when encountered in the market.
_LEGACY_MINERALS = {"泞石", "细碎的星结之辉", "星结之辉"}
_LEGACY_RAW = (set(CATALOGUE_MATERIALS) - MINERALS - _LEGACY_MINERALS) | {"兽肉"}
_INGREDIENT_FAMILIES = {recipe_name(name) for name in MATERIAL_GROUPS["食材"]} | _PROCESSED_INGREDIENTS


def sale_category(name):
    if name in SALE_CATALOGUE:
        return SALE_CATALOGUE[name]
    if name in _LEGACY_MINERALS:
        return "sell_minerals"
    family = recipe_name(name)
    if name in _LEGACY_RAW or family in _INGREDIENT_FAMILIES:
        return "sell_raw_materials"
    if family in KNOWN_FOOD_RECIPES:
        return "sell_dishes"
    return None


def allowed_sale_category(name, cfg):
    category = sale_category(name)
    return category is not None and cfg.get(category, category not in BASIC_SALE_CATEGORIES) is True
