"""Rebuild the compact visual references from the two supplied 2560×1440 captures."""

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from merchant import vision as v
from PIL import Image
import numpy as np


def build(board, market):
    refs = {}

    def field(im, box, key, value):
        refs[f"field:{key}:{value}#{len(refs)}"] = v.miniature(im.crop(box)).astype(
            "uint8"
        )
        if key == "name":
            shape = v.text_shape(im, box)
            if shape is not None:
                refs["name_shape:" + str(value) + "#" + str(len(refs))] = shape
        if key in {"detail_name", "product", "source"}:
            shape = v.text_shape(im, box)
            if shape is not None:
                refs[f"shape:{key}:{value}#{len(refs)}"] = shape
        if key in v.NUMBERS and key != "income":
            if key not in {"price", "qty"}:
                refs[f"mask:{key}:{value}#{len(refs)}"] = v.ink(im.crop(box), key)
            for digit, glyph in v.split_digits(im.crop(box), key, str(value)):
                refs[f"glyph:{key}:{digit}#{len(refs)}"] = glyph

    for scene, im, header in (
        ("orders", board, v.BOARD_HEAD),
        ("market", market, v.SALE_HEAD),
    ):
        refs["title:" + scene] = v.white_title(im)
        refs["head:" + scene] = v.miniature(im.crop(header))
        field(im, v.BALANCE, "balance", 13493)
    refs["max"] = v.miniature(market.crop(v.MAX_MODE))
    refs["submit_head"] = v.miniature(board.crop((998, 524, 1101, 563)))
    for i, dx in enumerate((0, 404, 807)):
        refs[f"card_head:{i}"] = v.miniature(
            board.crop((998 + dx, 524, 1101 + dx, 563))
        )
    refs["rise:35"] = v.miniature(market.crop((1211, 423, 1296, 500)))
    field(market, v.WEEK, "week", "7477/10000000")
    field(market, v.INCOME, "income", 0)
    field(board, v.QUOTA, "quota", "3/15")
    field(board, v.REFRESH, "refresh", 6)
    rows = v.card_rows(market)
    labels = [
        ("密文环饰", 36, 56),
        ("软木板", 280, 7),
        ("尘石砖", 355, 5),
        ("风铜锭", 60, 11),
        ("月麻布", 7, 27),
        ("粗糙皮革", 150, 5),
        ("木炭", 140, 2),
        ("盐", 20, 1),
        ("青铜锭", 162, 13),
        ("坚岩砖", 6, 11),
    ]
    for row, values in zip(rows, labels, strict=True):
        for (key, (box, _)), value in zip(
            v.sale_boxes(row).items(), values, strict=True
        ):
            field(market, box, key, value)
    titles = ("高级镜铁工艺品", "烟花工坊大采购", "苔覆土壤大批收购")
    demand = [
        [("公正之仪摆件", "0/15")],
        [("闪硝矿", "6/20"), ("苍火黄矿", "0/67")],
        [("苔覆土壤", "65/133")],
    ]
    for i, title in enumerate(titles):
        for key, (box, _) in v.order_boxes(i).items():
            field(
                board,
                box,
                key,
                {
                    "name": title,
                    "reward": (160000, 15000, 15000)[i],
                    "state": "材料不足",
                }[key],
            )
        for cx, (item, ratio) in zip(v.order_layout(board, i), demand[i], strict=True):
            field(board, (cx - 57, 653, cx + 57, 690), "ratio", ratio)
            refs["item:" + item] = v.signature(board, cx)
    from merchant.facility import PRODUCT, STOCK, UNITS, INGREDIENTS, FACILITY_BOXES

    base = v.ROOT / "data" / "calibration"
    v.ASSETS.mkdir(exist_ok=True)
    if (base / "cart.png").exists():
        cart = Image.open(base / "cart.png")
        for row, values in zip(
            v.card_rows(cart), labels[1:] + [("镜铁锭", 3, 16)], strict=True
        ):
            for (key, (box, _)), value in zip(
                v.sale_boxes(row).items(), values, strict=True
            ):
                field(cart, box, key, value)
        field(cart, v.INCOME, "income", 2016)
    if (base / "orders.png").exists():
        first = Image.open(base / "orders.png")
        field(first, v.REFRESH, "refresh", 6)
    if (base / "board-live.png").exists():
        live = Image.open(base / "board-live.png")
        for i, title in enumerate(titles):
            field(live, v.order_boxes(i)["name"][0], "name", title)
    if (base / "source.png").exists() and (base / "forge.png").exists():
        for file, name, source in [
            ("material", "公正之仪摆件", "家园-工作室"),
            ("ingot", "镜铁锭", "家园-熔炼铺"),
            ("ore", "镜铁矿", "家园-镜铁矿场"),
        ]:
            im = Image.open(base / (file + ".png"))
            field(im, (1090, 482, 1790, 551), "detail_name", name)
            field(im, (1135, 765, 1620, 814), "source", source)
        if (base / "soil.png").exists():
            im = Image.open(base / "soil.png")
            field(im, (1090, 482, 1790, 551), "detail_name", "苔覆土壤")
            field(im, (1135, 839, 1620, 888), "source", "家园牧场产出")
        for key, name, stock, ratios in (
            ("source", "公正之仪摆件", 0, ["3/5"]),
            ("forge", "镜铁锭", 3, ["235/3", "140/1"]),
        ):
            im = Image.open(base / (key + ".png")).convert("RGB")
            for box, group, value in (
                (PRODUCT[0], "product", name),
                (STOCK[0], "stock", stock),
                (UNITS[0], "units", 1),
            ):
                field(im, box, group, value)
            for (x, y), ratio in zip(INGREDIENTS, ratios):
                field(im, (x - 69, y + 32, x + 84, y + 86), "ingredient", ratio)
        facilities = {}
        for scene, keys in (
            (
                "material",
                ["details", "source_arrow", "source_pin", "detail_stock_head"],
            ),
            ("source", ["workshop", "stocklabel", "ready", "emptyqueue"]),
            ("mine", ["gather", "gather_head", "emptycell"]),
            ("ranch", ["ranch_head", "ranch_collect"]),
        ):
            im = Image.open(base / (scene + ".png"))
            for key in keys:
                facilities[key] = v.miniature(im.crop(FACILITY_BOXES[key])).astype(
                    np.uint8
                )
        np.savez_compressed(v.ASSETS / "facility.npz", **facilities)
    for filename, product in (
        ("drum-recipe-0", "森镜木鼓"),
        ("drum-recipe-1", "软木板"),
        ("soak-craft-three-leather", "精鞣皮革"),
    ):
        path = base / (filename + ".png")
        if path.is_file():
            with Image.open(path) as frame:
                refs["shape:product:" + product] = v.text_shape(frame, PRODUCT[0])
                for size in ((1280, 720), (1366, 768), (1600, 900), (1920, 1080)):
                    smaller = frame.resize(size).resize(frame.size)
                    refs[f"shape:product:{product}#{size[1]}"] = v.text_shape(
                        smaller, PRODUCT[0]
                    )
    np.savez_compressed(v.ASSETS / "reference.npz", **refs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("board")
    parser.add_argument("market")
    args = parser.parse_args()
    build(Image.open(args.board).convert("RGB"), Image.open(args.market).convert("RGB"))
