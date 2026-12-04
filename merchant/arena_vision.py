"""Read encounter-only HUD and arena landmarks from a visible world frame."""

from dataclasses import dataclass
from functools import lru_cache

import cv2
import numpy as np
from PIL import Image

from .vision import ASSETS


@dataclass(frozen=True)
class ArenaEvidence:
    reason: str = ""
    keys: tuple = ()
    combat_active: bool = False


def _crop(frame, box, width=1280):
    scale = frame.width / width
    area = frame.crop(tuple(round(v * scale) for v in box)).convert("RGB")
    size = (box[2] - box[0], box[3] - box[1])
    if area.size != size:
        area = area.resize(size, Image.Resampling.BILINEAR)
    return np.asarray(area)


def _letter_strokes(rgb):
    grey = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    return cv2.morphologyEx(grey, cv2.MORPH_TOPHAT, np.ones((5, 5), np.uint8))


@lru_cache(maxsize=1)
def _templates():
    with np.load(ASSETS / "encounter_labels.npz") as data:
        return dict(data)


def _label(frame, box, name, threshold):
    strokes = _letter_strokes(_crop(frame, box))
    score = cv2.matchTemplate(strokes, _templates()[name], cv2.TM_CCOEFF_NORMED)
    return score.max() >= threshold


def battle_intro(frame):
    return abs(frame.width / frame.height - 16 / 9) <= 0.04 and _label(
        frame, (507, 264, 775, 317), "battle", 0.46
    )


def active_enemy(frame):
    """An entry banner, or the combo counter together with a floating HP bar."""
    if abs(frame.width / frame.height - 16 / 9) > 0.04:
        return False
    if battle_intro(frame):
        return True
    if not _label(frame, (277, 216, 386, 257), "combo", 0.53):
        return False
    return visible_enemy_hp(frame)


def trial_attack_objective(frame):
    """Recognise the trial exit icon, objective heading and a primary-attack instruction."""
    return (
        isinstance(frame, Image.Image)
        and abs(frame.width / frame.height - 16 / 9) <= 0.04
        and _label(frame, (17, 15, 60, 55), "trial_exit", 0.82)
        and _label(frame, (44, 198, 103, 215), "trial_objective", 0.80)
        and (
            _label(frame, (70, 220, 99, 236), "trial_heavy", 0.78)
            or _label(frame, (134, 237, 187, 254), "trial_chain", 0.78)
        )
    )


def visible_enemy_hp(frame):
    """Find a floating red HP gauge. A visible gauge alone also occurs before aggro."""
    return enemy_hp_offset(frame) is not None


def enemy_hp_offset(frame):
    """Horizontal displacement [-1, 1] of the nearest-to-centre visible HP bar."""
    if abs(frame.width / frame.height - 16 / 9) > 0.04:
        return None
    rgb = _crop(frame, (168, 105, 1114, 523)).astype(np.int16)
    red, green, blue = rgb.transpose(2, 0, 1)
    hp = np.uint8(
        (red > 125) & (red - green > 38) & (red - blue > 24) & (green - blue < 45)
    )
    hp = cv2.morphologyEx(hp, cv2.MORPH_CLOSE, np.ones((1, 4), np.uint8))
    hp = cv2.morphologyEx(hp, cv2.MORPH_OPEN, np.ones((1, 24), np.uint8))
    stats = cv2.connectedComponentsWithStats(hp)[2][1:]
    offsets = [
        (168 + x + w / 2 - 640) / 640
        for x, _, w, h, a in stats
        if 25 <= w <= 160 and 2 <= h <= 6 and a >= 0.68 * w * h
    ]
    return min(offsets, key=abs, default=None)


def _boss_bar(frame):
    # The fixed red HP gauge starts at x=435 in the 720p HUD. A level label
    # stays on its left even when the separate, white stance gauge is empty.
    rgb = _crop(frame, (427, 49, 850, 86)).astype(np.int16)
    red, green, blue = rgb.transpose(2, 0, 1)
    hp = np.uint8((red > 118) & (red - green > 39) & (red - blue > 31))
    if np.count_nonzero(hp[12:21, 11:36].mean(axis=1) > 0.9) < 2:
        return False
    return _label(frame, (366, 54, 430, 77), "level", 0.60)


def _sunya_core(frame):
    # The dark, round core has a luminous blue-white halo and vertical light
    # trails. Cold terrain, the bright ring after purification, and the dark
    # silhouettes of ordinary creatures do not have this combination.
    rgb = _crop(frame, (106, 3, 578, 272), 640).astype(np.int16)
    red, green, blue = rgb.transpose(2, 0, 1)
    pale = (
        (red > 108) & (green > 128) & (blue > 161) & (blue - red > 20) & (blue > green)
    )
    if pale[::4, ::4].mean() < 0.40:
        return None
    dark = np.uint8((red < 102) & (green < 104) & (blue < 151))
    _, _, stats, centres = cv2.connectedComponentsWithStats(dark)
    luminous = (red >= 150) & (green >= 192) & (blue >= 238) & (blue - red >= 14)
    for (_, _, w, h, area), (cx, cy) in zip(stats[1:], centres[1:]):
        if not (
            6 <= w <= 45
            and 6 <= h <= 45
            and 0.72 <= w / h <= 1.35
            and 0.54 <= area / (w * h) <= 0.93
        ):
            continue
        radius = (w + h) / 4
        half = round(4 * radius)
        x, y = round(cx), round(cy)
        if min(x, y, rgb.shape[1] - x - 1, rgb.shape[0] - y - 1) < half:
            continue
        yy, xx = np.ogrid[-half : half + 1, -half : half + 1]
        distance = np.hypot(xx, yy) / radius
        patch = luminous[y - half : y + half + 1, x - half : x + half + 1]
        rim = (distance >= 1.08) & (distance <= 1.65)
        if patch[rim].mean() < 0.45:
            continue
        if patch[: half // 2].mean() < 0.013 or patch[-half // 2 :].mean() < 0.018:
            continue
        return x + 106
    return None


ANNOUNCEMENTS = {
    "area": (390, 49, 895, 99),
    "area_subtitle": (390, 95, 895, 143),
    "entry": (385, 219, 900, 277),
    "entry_subtitle": (385, 274, 900, 326),
    "notice": (390, 330, 895, 384),
    "notice_detail": (390, 381, 895, 432),
}
EXIT_TEXT = ("即将脱离战斗", "正在脱离战斗", "脱离战斗倒计时")


def _read_labels(frame, ocr, boxes):
    scale = frame.width / 1280
    return ocr.fields(
        frame,
        {
            name: (tuple(round(n * scale) for n in box), True)
            for name, box in boxes.items()
        },
    )


def exit_countdown(frame, ocr):
    """Check the central escape announcement even while boss/wave HUD is visible."""
    if ocr is None or abs(frame.width / frame.height - 16 / 9) > 0.04:
        return False
    labels = _read_labels(frame, ocr, ANNOUNCEMENTS)
    return any(
        text in labels.get(field, "") for field in ANNOUNCEMENTS for text in EXIT_TEXT
    )


def arena_evidence(frame, ocr=None):
    """Classify a confirmed encounter and, where visible, give an outward bearing."""
    if abs(frame.width / frame.height - 16 / 9) > 0.04:
        return ArenaEvidence()
    boss = _boss_bar(frame)
    core = _sunya_core(frame)
    keys = ()
    if core is not None:
        # Movement is camera-relative. A visible core is in front of the
        # player, so run back and away from its lateral position.
        keys = ("S", "D") if core < 250 else ("S", "A") if core > 390 else ("S",)
    if boss:
        return ArenaEvidence("首领血条", keys, combat_active=True)
    wave = _label(frame, (12, 179, 170, 249), "waves", 0.60)
    challenge = _label(frame, (12, 149, 170, 221), "challenge", 0.63)
    if wave and (challenge or active_enemy(frame)):
        return ArenaEvidence("苏亚战场凶兽波次", keys, combat_active=True)
    if ocr is not None:
        # Only centre-screen announcements are authoritative here. A pinned
        # quest mentioning a faraway boss or Suya area is always on the left.
        labels = _read_labels(
            frame,
            ocr,
            {
                **ANNOUNCEMENTS,
                "challenge": (15, 161, 160, 194),
                "waves": (15, 194, 230, 230),
            },
        )
        wave = wave or "清除凶兽波次" in labels.get("waves", "")
        challenge = challenge or "挑战目标" in labels.get("challenge", "")
        if wave and (challenge or active_enemy(frame)):
            return ArenaEvidence("苏亚战场凶兽波次", keys, combat_active=True)
        announcements = [
            label
            for field, label in labels.items()
            if field not in ("challenge", "waves")
        ]
        for label in announcements:
            for text in EXIT_TEXT:
                if text in label:
                    return ArenaEvidence(text, keys, combat_active=True)
        for label in announcements:
            for text in (
                "苏亚化区域",
                "苏亚净化",
                "净化苏亚核心",
                "战场边界",
                "战斗区域边界",
                "离开战斗区域",
                "脱离战斗区域",
                "首领战",
                "世界首领",
            ):
                if text in label:
                    return ArenaEvidence(text, keys)
    return ArenaEvidence("苏亚核心", keys) if core is not None else ArenaEvidence()
