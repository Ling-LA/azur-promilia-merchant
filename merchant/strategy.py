from collections import Counter
import json
import math
import unicodedata

from .features import BACKGROUND_AVAILABLE
from .food_recipes import recipe_name
from .sale_categories import BASIC_SALE_CATEGORIES, SALE_CATEGORIES, allowed_sale_category, sale_category
from .vision import ROOT


def saved_settings(path=None):
    path = ROOT / "policy.json" if path is None else path
    try:
        text = path.read_text(encoding="utf-8-sig")
    except FileNotFoundError:
        return {}
    settings = json.loads(text) if text.strip() else {}
    if not isinstance(settings, dict):
        raise ValueError("策略配置应为对象")
    return settings


def dispatch_sites(cfg, *, legacy_default=True):
    legacy = cfg.get("daily_dispatch", legacy_default)
    if cfg.get("daily_dispatch") is False:
        return False, False
    return cfg.get("daily_labor_dispatch", legacy), cfg.get("daily_ranch_dispatch", legacy)


def food_target(cfg=None):
    cfg = saved_settings() if cfg is None else cfg
    if not isinstance(cfg, dict):
        raise ValueError("策略配置应为对象")
    value = cfg.get("food_target_satiety", 4000)
    if type(value) is not int or not 1000 <= value <= 999999:
        raise ValueError("补餐目标应为 1000 到 999999 之间的整数饱腹值")
    return value


def policy(cfg=None):
    if cfg is None:
        cfg = saved_settings()
    if not isinstance(cfg, dict):
        raise ValueError("策略配置应为对象")
    for key, default, minval, maxval in [
        ("high_order_reward", 100000, 1, 10**9),
        ("daily_refresh_limit", 6, 0, 1000),
        ("history_days", 14, 1, 365),
        ("minimum_rise_percent", 30, 0, 10000),
        ("minimum_stack_income", 500, 0, 10**9),
        ("maximum_actions_per_run", 100, 1, 1000),
        ("day_starts_at_hour", 4, 0, 23),
        ("production_wait_seconds", 15, 0, 86400),
    ]:
        value = cfg.setdefault(key, default)
        if type(value) is not int or not minval <= value <= maxval:
            raise ValueError(f"策略参数无效：{key}")
    cfg.pop("food_target_percent", None)
    cfg.setdefault("food_batch", 8)
    cfg["food_target_satiety"] = food_target(cfg)
    cfg.setdefault("food_auto_select", "food_recipe" not in cfg)
    if not BACKGROUND_AVAILABLE:
        cfg["background_run"] = False
    if type(cfg.setdefault("background_run", False)) is not bool:
        raise ValueError("后台运行开关必须为布尔值")
    cfg.pop("direct_game_launch", None)
    for key in (
        "daily_orders", "auto_refresh", "auto_craft", "auto_field_supply", "daily_sell",
        "daily_building", "daily_ranch", "daily_food", "daily_dispatch", "daily_seeds",
        "daily_labor_dispatch", "daily_ranch_dispatch", "gather_flight", "gather_avoid_obstacles",
        "gather_auto_battle", "ui_minimize_on_start", "food_auto_select",
        *SALE_CATEGORIES,
    ):
        if type(cfg.setdefault(key, key not in BASIC_SALE_CATEGORIES)) is not bool:
            raise ValueError(f"策略开关必须为布尔值：{key}")
    cfg["daily_labor_dispatch"], cfg["daily_ranch_dispatch"] = dispatch_sites(cfg)
    if type(cfg["food_batch"]) is not int or not 1 <= cfg["food_batch"] <= 100:
        raise ValueError("手动制作份数应在 1 到 100 之间")
    food = cfg.get("food_recipe", "惊奇爆谷")
    if not isinstance(food, str):
        raise ValueError("食谱应为用逗号分隔的名称")
    if not cfg["food_auto_select"] and not food.strip(" ,，"):
        raise ValueError("请勾选食谱或开启自动选食谱")
    if not isinstance(cfg.setdefault("sell_while_orders_pending", []), list) or not isinstance(
        cfg.setdefault("keep_stock", {}), dict
    ):
        raise ValueError("保留库存或待交单可售清单格式有误")
    if any(type(n) is not int or n < 0 for n in cfg["keep_stock"].values()):
        raise ValueError("保留库存必须是非负整数")
    return cfg


def valid_refresh_reading(remaining, last_remaining=None):
    return (
        type(remaining) is int
        and 0 <= remaining <= 9
        and (last_remaining is None or remaining <= last_remaining)
    )


def refresh_budget(remaining, limit, used, last_remaining=None):
    if not valid_refresh_reading(remaining, last_remaining):
        return 0
    return max(0, min(remaining, limit - used))


def refresh_candidate(candidates, cards, cfg, prices, blocked_slots, can_supply):
    # Rank by net sale value only if all alternatives have same-day quotes.
    # Otherwise use the printed rewards on the same basis for every alternative.
    priced = all(n["item"] in prices for c in candidates for n in c["needs"])
    higher_needs = Counter()
    for c in cards:
        if c["reward"] >= cfg["high_order_reward"]:
            for n in c["needs"]:
                if n["item"]:
                    higher_needs[n["item"]] += n["want"]

    def rank(c):
        needs = c["needs"]
        attainable = c["slot"] not in blocked_slots and all(
            n["have"] >= n["want"] or can_supply(n["item"]) for n in needs
        )
        value = c["reward"] - (
            sum(prices[n["item"]] * n["want"] for n in needs) if priced else 0
        )
        shortage = sum(max(0, n["want"] - n["have"]) for n in needs)
        competes = any(
            higher_needs[n["item"]] and n["have"] < higher_needs[n["item"]] + n["want"]
            for n in needs
        )
        return (
            attainable,
            value,
            not competes,
            shortage == 0,
            -shortage / sum(n["want"] for n in needs),
            -shortage,
            c["slot"],
        )

    return min(candidates, key=rank)


def complete_order(card):
    return bool(
        card["name"]
        and card["reward"]
        and card["needs"]
        and all(n["item"] for n in card["needs"])
        and card["state"]
        and card["state"] != "材料数量未识别"
    )


def has_free_refresh_control(card):
    return (
        card.get("refreshable") is True
        and card.get("state") == "材料不足"
        and card.get("tier") in {"普通", "中级", "高级"}
    )


def select_order(
    board,
    cfg,
    refresh_count,
    can_supply,
    *,
    prices=None,
    blocked_slots=(),
    waiting_slots=(),
    no_source_slots=(),
    original_source_slots=(),
    skip_refresh_slots=(),
    last_remaining=None,
    refresh_only=False,
    allow_quote_scan=False,
):
    def ready(o):
        return all(n["have"] >= n["want"] for n in o["needs"])

    cards = sorted(
        (o for o in board["orders"] if complete_order(o)),
        key=lambda o: -o["reward"],
    )

    def available(o):
        return (
            o["slot"] not in waiting_slots
            and o["slot"] not in no_source_slots
            and all(n["have"] >= n["want"] or can_supply(n["item"]) for n in o["needs"])
        )

    def supply(o):
        need = next(n for n in o["needs"] if n["have"] < n["want"])
        return "supply", o, need

    shortages = []
    for card in cards:
        if not ready(card):
            shortages.append(card)
        elif (
            not refresh_only
            and card["slot"] not in blocked_slots
            and card["slot"] not in waiting_slots
            and card["state"]
            in {"提交", "提交订单", "交付", "交付订单", "完成订单", "提交材料"}
        ):
            return "submit", card, None

    remaining = board.get("refresh")
    can_refresh = (
        cfg.get("auto_refresh", True)
        and refresh_budget(
            remaining, cfg["daily_refresh_limit"], refresh_count, last_remaining
        )
        > 0
    )
    if can_refresh:
        confirmed = [
            c
            for c in shortages
            if c["slot"] in no_source_slots
            and c["slot"] not in waiting_slots
            and c["slot"] not in skip_refresh_slots
            and has_free_refresh_control(c)
        ]
        if confirmed:
            return (
                "refresh",
                min(confirmed, key=lambda c: c["slot"] not in original_source_slots),
                None,
            )

    for card in shortages:
        if (
            not refresh_only
            and card["slot"] not in blocked_slots
            and card["reward"] >= cfg["high_order_reward"]
            and available(card)
        ):
            return supply(card)
    if cfg.get("auto_refresh", True) and refresh_count < cfg["daily_refresh_limit"]:
        candidates = [
            c
            for c in shortages
            if c.get("tier") == "普通"
            and c["reward"] < cfg["high_order_reward"]
            and c["slot"] not in waiting_slots
            and c["slot"] not in no_source_slots
            and c["slot"] not in skip_refresh_slots
            and c.get("refreshable", True)
        ]
        if candidates:
            if (
                not valid_refresh_reading(remaining, last_remaining)
                and not no_source_slots
            ):
                # Preserve replaceable orders until their free refresh budget is known.
                return None
            if refresh_budget(
                remaining, cfg["daily_refresh_limit"], refresh_count, last_remaining
            ):
                if (
                    allow_quote_scan
                    and not prices
                    and len(candidates) > 1
                    and all(n["item"] for c in candidates for n in c["needs"])
                ):
                    return "scan", None, None
                candidate = refresh_candidate(
                    candidates, cards, cfg, prices or {}, blocked_slots, can_supply
                )
                return "refresh", candidate, None
    if refresh_only:
        return None
    for card in shortages:
        if card["slot"] not in blocked_slots and available(card):
            return supply(card)
    return None


def reserved_for_orders(cards, routes):
    sources = {
        "闪硝矿": (),
        "苍火黄矿": (),
        "苔覆土壤": (),
        "镜铁矿": (),
        "公正之仪摆件": ("镜铁锭",),
        "镜铁锭": ("镜铁矿", "木炭"),
    }
    sources.update(
        {name: tuple(route.get("inputs", {})) for name, route in routes.items()}
    )
    protected = set()
    unresolved = False

    def include(item, path):
        nonlocal unresolved
        protected.add(item)
        if item not in sources or item in path:
            unresolved = True
            return
        for ingredient in sources[item]:
            include(ingredient, path | {item})

    for card in cards:
        if not card["needs"] or card["state"] == "材料数量未识别":
            unresolved = True
        for need in card["needs"]:
            protected.add(need["item"])
            if not need["item"]:
                unresolved = True
            elif need["have"] < need["want"]:
                include(need["item"], set())
    return protected, unresolved


def sale_value(product, ledger, cfg, orders_pending, protected=()):
    value, _ = assess_sale(product, ledger, cfg, orders_pending, protected)
    return value


def assess_sale(product, ledger, cfg, orders_pending, protected=()):
    """Return the whole-stack value or the rule that excluded this quote."""
    p = product
    if not p["price"] or not p["qty"] or not p["name"]:
        return None, "报价不完整"
    stock_names = {unicodedata.normalize("NFKC", p["name"]).strip()}
    if sale_category(p["name"]) in {"sell_dishes", "sell_raw_materials"}:
        # A family-level reserve covers graded dishes, crops and ingredients.
        stock_names.add(recipe_name(p["name"]))
    if any(
        name and unicodedata.normalize("NFKC", name).strip() in stock_names
        for name in protected
    ):
        return None, "订单用料预留"
    if orders_pending and p["name"] not in cfg["sell_while_orders_pending"]:
        return None, "订单未核清时保留"
    # Maximum mode selects a whole stack. Skip stacks with any protected stock.
    if any(
        qty and unicodedata.normalize("NFKC", name).strip() in stock_names
        for name, qty in cfg["keep_stock"].items()
    ):
        return None, "设置了保留库存"
    if not allowed_sale_category(p["name"], cfg):
        return None, "不在所选出售分类"
    total = p["qty"] * p["price"]
    if total < cfg["minimum_stack_income"]:
        return None, "整组收入低于门槛"
    baseline = ledger.median(p["name"], cfg["history_days"])
    history_rise = (p["price"] / baseline - 1) * 100 if baseline else None
    changes = [v for v in [p["rise"], history_rise] if v is not None]
    if not changes:
        return None, "涨幅未读到"
    if max(changes) + 1e-8 < cfg["minimum_rise_percent"]:
        return None, "涨幅低于门槛"
    return total, None


def expand_recipe(item, quantity, recipes, stock=None):
    """Return leaf-to-root operations, crediting leftovers across dependency branches."""
    inventory = Counter(stock or {})
    operations = []

    def visit(name, wanted, path):
        if name in path:
            raise ValueError("配方存在环：" + " → ".join((*path, name)))
        used = min(wanted, inventory[name])
        inventory[name] -= used
        wanted -= used
        if not wanted:
            return
        recipe = recipes[name]
        size = recipe["yield"]
        batches = math.ceil(wanted / size)
        for material, units in recipe.get("inputs", {}).items():
            visit(material, batches * units, (*path, name))
        operations.append((name, batches))
        inventory[name] += batches * size - wanted

    visit(item, quantity, ())
    return operations
