"""Build a contact sheet of unique visible bag entries for profile calibration."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from PIL import Image, ImageDraw
from merchant.engine import Runner
from merchant.ocr import OCR
from merchant.store import Ledger
from merchant.strategy import policy
from merchant.vision import ROOT, Reader, miniature, difference, card_rows, text_shape
from merchant.window import Game


def main():
    dest = ROOT / "data" / "calibration" / "bag"
    dest.mkdir(exist_ok=True, parents=True)
    game = Game()
    game.focus()
    runner = Runner(game, Reader(OCR()), Ledger(), policy())
    runner.page("market")
    runner.top()

    def identify(card):
        return miniature(card.crop((234, 41, 347, 130)), (24, 24)), text_shape(
            card, (14, 13, 245, 61)
        )

    icons = [identify(Image.open(p)) for p in sorted(dest.glob("[0-9][0-9][0-9].png"))]
    for _ in range(90):
        frame = game.frame()
        for x, y, _, _ in card_rows(frame):
            if y + 150 > 1152 or y < 346:
                continue
            card = frame.crop((x, y, x + 425, y + 155))
            icon, shape = identify(card)
            if shape is None or any(
                difference(old, icon) < 10
                and prior is not None
                and (prior ^ shape).sum() / max(1, (prior | shape).sum()) < 0.34
                for old, prior in icons
            ):
                continue
            card.save(dest / f"{len(icons):03}.png")
            icons.append((icon, shape))
        before = miniature(frame.crop((875, 350, 1739, 1130)))
        runner.scroll(-2)
        if (
            difference(before, miniature(game.frame().crop((875, 350, 1739, 1130))))
            < 1.5
        ):
            break
    for start in range(0, len(icons), 32):
        sheet = Image.new("RGB", (4 * 267, 8 * 113), "white")
        draw = ImageDraw.Draw(sheet)
        for i in range(start, min(start + 32, len(icons))):
            x = (i - start) % 4 * 267
            y = (i - start) // 4 * 113
            card = Image.open(dest / f"{i:03}.png")
            sheet.paste(card.resize((255, 93)), (x, y + 15))
            draw.text((x, y), str(i), fill="black")
        sheet.save(dest / f"sheet-{start:03}.png")
    runner.top()


if __name__ == "__main__":
    main()
