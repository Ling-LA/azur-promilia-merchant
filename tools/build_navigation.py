"""Rebuild navigation landmarks from full-size calibration captures."""

from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageFont, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from merchant.navigation import LANDMARKS, LANDMARK_SOURCES, edges
from merchant.window import normalize_frame
from merchant.vision import ASSETS, ROOT
from merchant.field import range_glyphs
from merchant.facility import ratio_glyphs
import cv2


if __name__ == "__main__":
    base = ROOT / "data/calibration"
    refs = {}
    for sample, scene in LANDMARK_SOURCES.items():
        source = {
            "pet": "navigation-start",
            "tracking_transfer": "tracking-transfer",
        }.get(sample, sample)
        with Image.open(base / f"{source}.png") as frame:
            reference = normalize_frame(frame)
            for i, box in enumerate(LANDMARKS[scene]):
                refs[f"{sample}{i}"] = edges(np.asarray(reference.crop(box)))
    for file, boxes in {
        "market_settlement": {"settlement_close": (2090, 207, 2137, 255)},
        "market_news": {"news_close": (2395, 223, 2441, 270)},
        "sale-confirm": {
            "sell_ok": (1638, 865, 1716, 900),
            "sell_cancel": (1245, 865, 1319, 901),
            "sell_body": (1124, 677, 1425, 706),
        },
        "sale-result": {
            "reward_title": (1234, 441, 1326, 490),
            "reward_hint": (1164, 1063, 1398, 1096),
        },
    }.items():
        with Image.open(base / f"{file}.png") as f:
            for name, box in boxes.items():
                refs[name] = edges(np.asarray(f.crop(box)))
    with Image.open(base / "craft-live.png") as f:
        refs["craft_max"] = edges(np.asarray(f.crop((2188, 1089, 2230, 1127))))
    with Image.open(base / "flax-prompt.png") as f:
        refs["pickup_key"] = edges(np.asarray(f.crop((1446, 750, 1468, 770))))
        refs["pickup_icon"] = edges(np.asarray(f.crop((1542, 743, 1576, 775))))
    with Image.open(base / "fruit-tree.png") as f:
        refs["ground_key"] = edges(np.asarray(f.crop((1448, 751, 1467, 769))))
        refs["axe_icon"] = edges(np.asarray(f.crop((1542, 743, 1576, 775))))
    for file, key in [
        ("catalog", "enable_tracking"),
        ("catalog_tracked", "disable_tracking"),
    ]:
        with Image.open(base / f"{file}.png") as f:
            refs[key] = edges(np.asarray(f.crop((1807, 1111, 1931, 1149))))
    for file in ("catalog", "catalog_tracked", "wood-start"):
        with Image.open(base / f"{file}.png") as f:
            refs[file + "_name"] = edges(np.asarray(f.crop((1835, 506, 1898, 540))))
            refs[file + "_portrait"] = edges(np.asarray(f.crop((1823, 340, 1915, 436))))
    for file, boxes in {
        "hub": {
            "building_basket": (478, 947, 541, 1002),
            "ranch_basket": (2187, 1137, 2251, 1192),
        },
        "kitchens": {"pot_tile": (1760, 398, 1814, 451)},
        "kitchen_all": {"all_recipes": (909, 218, 965, 267)},
    }.items():
        with Image.open(base / f"{file}.png") as frame:
            for key, box in boxes.items():
                refs[key] = edges(np.asarray(frame.crop(box)))
    np.savez_compressed(ASSETS / "navigation.npz", **refs)
    order_icons = {}
    for key, file in (
        ("hub_orders_icon", "hub.png"),
        ("hub_orders_icon_small", "house-start-empty-small.png"),
    ):
        with Image.open(base / file) as frame:
            icon = normalize_frame(frame.convert("RGB")).crop((2017, 1246, 2093, 1320))
            order_icons[key] = edges(np.asarray(icon))
    np.savez_compressed(ASSETS / "hub_order_entry.npz", **order_icons)
    digits = {}
    for size in (21, 24, 26):
        font = ImageFont.truetype("arialbd.ttf", size)
        for char in "0123456789":
            canvas = Image.new("L", (50, 50))
            ImageDraw.Draw(canvas).text((4, 3), char, fill=255, font=font)
            ink = np.float32(np.asarray(canvas.crop(canvas.getbbox())) > 110)
            digits[f"{char}-font{size}"] = cv2.resize(
                ink, (16, 24), interpolation=cv2.INTER_AREA
            )
    for name, x, y, value in [
        ("world", 1118, 365, "58"),
        ("live-now", 1112, 359, "56"),
        ("world-right", 2090, 613, "43"),
        ("world-center", 1300, 533, "43"),
        ("flight", 701, 595, "54"),
    ]:
        with Image.open(base / f"{name}.png") as f:
            glyphs = range_glyphs(f, x, y)
            if len(glyphs) == len(value):
                for i, (key, glyph) in enumerate(zip(value, glyphs)):
                    digits[f"{key}-{name}{i}"] = glyph
    with Image.open(ROOT / "tests/fixtures/flax-rock-range.png") as samples:
        for y, value in ((330, "99"), (465, "100")):
            for i, (digit, glyph) in enumerate(zip(value, range_glyphs(samples, 78, y), strict=True)):
                if digit in "19":
                    digits[f"{digit}-wall{y}-{i}"] = glyph
    np.savez_compressed(ASSETS / "digits.npz", **digits)
    regular = {}
    for name in ("arial.ttf", "segoeui.ttf", "msyh.ttc"):
        font = ImageFont.truetype(name, 28)
        for digit in "0123456789":
            c = Image.new("L", (50, 50))
            ImageDraw.Draw(c).text((3, 2), digit, font=font, fill=255)
            v = np.uint8(np.array(c) > 105)
            x, y, w, h = cv2.boundingRect(v)
            regular[f"{digit}-{name}"] = cv2.resize(
                v[y : y + h, x : x + w].astype(np.float32),
                (16, 24),
                interpolation=cv2.INTER_AREA,
            )
    for filename, digit in [
        ("craft-live", "1"),
        ("batch-two", "2"),
        ("soak-craft-three-leather", "3"),
    ]:
        with Image.open(base / f"{filename}.png") as f:
            v = np.uint8(np.array(f.crop((1905, 1086, 2008, 1133)).convert("L")) < 145)
            x, y, w, h = cv2.boundingRect(v)
            regular[digit] = cv2.resize(
                v[y : y + h, x : x + w].astype(np.float32),
                (16, 24),
                interpolation=cv2.INTER_AREA,
            )
    np.savez_compressed(ASSETS / "production_digits.npz", **regular)
    ratios = dict(regular)
    for file, entries in [
        ("forge", [(1732, 482, "235/3"), (1800, 622, "140/1")]),
        ("craft-live", [(1732, 482, "3/5")]),
        ("craft-active", [(1732, 482, "93/10")]),
        ("batch-two", [(1732, 482, "103/10")]),
        ("drum-recipe-1", [(1732, 482, "13万/3")]),
    ]:
        with Image.open(base / f"{file}.png") as f:
            for x, y, value in entries:
                glyphs = ratio_glyphs(f, x, y)
                if len(glyphs) == len(value):
                    for i, (c, g) in enumerate(zip(value, glyphs)):
                        ratios[f"{'slash' if c == '/' else c}-{file}-{x}-{i}"] = g
    np.savez_compressed(ASSETS / "ratios.npz", **ratios)
    with Image.open(base / "flight.png") as f:
        np.savez_compressed(
            ASSETS / "flight.npz",
            space=edges(np.array(f.crop((2395, 806, 2476, 833)))),
            ctrl=edges(np.array(f.crop((2420, 856, 2476, 882)))),
            wings=edges(np.array(f.crop((2295, 1302, 2368, 1362)))),
            gauge=edges(np.array(f.crop((1448, 1040, 1483, 1076)))),
        )
