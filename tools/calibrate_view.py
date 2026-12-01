"""Capture a reversible UI transition, guarded by a patch from the previous capture."""

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from PIL import Image
from merchant.vision import ROOT, miniature, difference
from merchant.window import Game, Stopped


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("before")
    a.add_argument("after")
    a.add_argument("x", type=int)
    a.add_argument("y", type=int)
    a.add_argument("--scroll", type=int)
    a.add_argument("--key")
    args = a.parse_args()
    base = ROOT / "data" / "calibration"
    g = Game()
    try:
        g.focus()
        x, y = args.x, args.y
        patch = (max(0, x - 100), max(0, y - 36), min(2560, x + 100), min(1440, y + 36))
        with Image.open(base / (args.before + ".png")) as im:
            target = miniature(im.crop(patch))
        if difference(target, miniature(g.frame().crop(patch))) > 14:
            raise Stopped("前置画面发生变化")
        if args.scroll is not None:
            g.scroll(x, y, args.scroll)
        elif args.key:
            g.hold(args.key, 0.12)
        else:
            g.click(x, y)
        g.sleep(1.5)
        frame = g.frame()
        frame.save(base / (args.after + ".png"))
        frame.thumbnail((1280, 720))
        frame.save(base / "latest.png")
        (base / "result.txt").write_text(args.after, encoding="utf-8")
    except Exception as error:
        (base / "result.txt").write_text(str(error), encoding="utf-8")
        raise
