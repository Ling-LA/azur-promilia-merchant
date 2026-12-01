"""Compile annotated card crops into reusable character, number and item templates."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from merchant import vision as v
import numpy as np
from PIL import Image


if __name__ == "__main__":
    labels = (
        Path(__file__)
        .with_name("bag_labels.tsv")
        .read_text(encoding="utf-8-sig")
        .splitlines()
    )
    out = {}
    tile = Image.new("RGB", (1741, 1160))
    for i, line in enumerate(labels):
        name, qty, price = line.split()
        im = Image.open(
            v.ROOT / "data" / "calibration" / "bag" / f"{i:03}.png"
        ).convert("RGB")
        tile.paste(im, (875, 348))
        row = v.card_rows(tile)[0]
        boxes = v.sale_boxes(row)
        shape = v.text_shape(tile, boxes["name"][0])
        if shape is not None:
            out["name_shape:" + name + f"#bag{i}"] = shape
        out[f"icon:{name}#bag{i}"] = v.miniature(
            im.crop((234, 41, 347, 130)), (24, 24)
        ).astype("uint8")
        for k, value in [("qty", qty), ("price", price)]:
            patch = tile.crop(boxes[k][0])
            out[f"field:{k}:{value}#bag{i}"] = v.miniature(patch).astype("uint8")
            for n, (digit, glyph) in enumerate(v.split_digits(patch, k, value)):
                # Keep distinct examples while avoiding redundant glyph comparisons.
                prefix = f"glyph:{k}:{digit}#"
                if not any(
                    np.array_equal(glyph, ref)
                    for key, ref in out.items()
                    if key.startswith(prefix)
                ):
                    out[prefix + f"bag{i}-{n}"] = glyph
    np.savez_compressed(v.ASSETS / "catalog.npz", **out)
