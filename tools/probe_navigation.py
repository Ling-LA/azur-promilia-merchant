"""Check reversible navigation on the foreground client when calibrating a layout."""

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from merchant.ocr import OCR
from merchant.vision import ROOT, Reader
from merchant.window import Game, Stopped


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("page", choices=["orders", "market", "material"])
    args = parser.parse_args()
    base = ROOT / "data" / "calibration"
    base.mkdir(parents=True, exist_ok=True)
    try:
        g, r = Game(), Reader(OCR())
        g.focus()
        scene = r.scene(g.frame())
        if args.page == "material":
            if scene != "orders":
                raise Stopped("材料详情需要从订单看板开始")
            board = r.read(g.frame())
            g.click(board["orders"][0]["needs"][0]["center"], 622)
        elif args.page != scene:
            if scene not in {"market", "orders"}:
                raise Stopped("未识别到行商页")
            g.click(122, 1268)
        g.sleep(1.1)
        frame = g.frame()
        frame.save(base / (args.page + ".png"))
        after = r.scene(frame)
        if args.page != "material" and after != args.page:
            raise Stopped(f"点击后仍处于 {after}")
        print(f"{scene} -> {after}", flush=True)
        (base / "result.txt").write_text(f"{scene} -> {after}", encoding="utf-8")
    except Exception as error:
        (base / "result.txt").write_text(str(error), encoding="utf-8")
        raise
