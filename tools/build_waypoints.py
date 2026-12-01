"""Extract the two activated waypoint designs and the inactive control."""

from pathlib import Path
import sys

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from merchant.vision import ASSETS, ROOT


if __name__ == "__main__":
    # Coordinates refer to the labelled capture, excluding all annotation strokes.
    with Image.open(ROOT / "data/calibration/waypoint-labels.png") as photo:
        refs = {}
        for name, (x, y) in {
            "leaf": (299, 601),
            "flame": (1543, 616),
            "inactive": (2286, 1009),
        }.items():
            refs[name] = np.asarray(
                photo.convert("RGB").crop((x - 21, y - 30, x + 21, y + 31))
            )
    np.savez_compressed(ASSETS / "waypoints.npz", **refs)
