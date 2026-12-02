"""Trackable entries in the five tabs of the in-game resource catalogue."""

# The catalogue has its own entries. Crops of higher quality, seeds and other
# drops from the same world node do not automatically have a tracking entry.
# https://nod.wiki/zh-cn/azur-promilia/wiki?group=azur-world-collectible
MATERIAL_GROUPS = {
    "建材": (
        "月麻", "硬木", "软木", "镜铁矿", "闪硝矿", "空铁矿", "坚岩", "云棉",
        "闪锡矿", "尘石", "苍火黄矿", "焰光石原石", "细碎的星结之辉", "纤维", "风铜矿",
    ),
    "浆果": (
        "红果", "清月果", "苦阳果", "桃荔子", "汁石", "斑红菇", "雾荧蕈", "赤化汁石", "晶幽莓",
    ),
    "药材": (
        "曼德龙草", "水霖花", "余烬菇", "空之莲", "霜狼茅", "震雷果", "喵须草", "夜明菇", "薰影草",
    ),
    "花卉": ("加杜莲", "岚灵花", "飞燕花", "金露花"),
    "食材": (
        "普通金麦", "普通丰盈玉米", "普通脆心红萝", "普通新月薯", "普通狼椒", "普通红茄",
        "普通糖心包菜", "普通鹰咬豆", "普通金沙南瓜", "普通水灵瓜", "普通派派",
    ),
}
CATALOGUE_MATERIALS = tuple(name for names in MATERIAL_GROUPS.values() for name in names)

# Exact names of the same entries used by the in-game catalogue and world map.
_ALIASES = (frozenset(("星结之辉", "细碎的星结之辉")), frozenset(("鹰咬豆", "普通鹰咬豆")))
_TAB_Y = {"建材": 1015, "浆果": 477, "药材": 610, "花卉": 746, "食材": 880}


def catalogue_names(item):
    return next((group for group in _ALIASES if item in group), frozenset((item,)))


def catalogue_tabs(names):
    preferred = next((group for group, items in MATERIAL_GROUPS.items() if not names.isdisjoint(items)), None)
    return tuple(_TAB_Y[group] for group in sorted(_TAB_Y, key=lambda group: group != preferred))
