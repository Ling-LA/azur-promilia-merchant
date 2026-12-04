"""Measure world terrain movement independently of HUD and interaction rows."""

from dataclasses import dataclass

import cv2
import numpy as np
from PIL import Image


@dataclass(frozen=True)
class MotionEvidence:
    state: str
    pixels: float | None
    regions: int


# In 640x360 screen coordinates. Use both sides of the character, away from
# the shortcut bar, minimap, party list, pickup rows and flight controls.
REGIONS = (
    (108, 54, 174, 92),
    (455, 53, 522, 94),
    (25, 183, 105, 237),
    (469, 112, 530, 156),
    (61, 247, 150, 293),
    (470, 250, 531, 294),
)


def world_gray(frame):
    if frame.size == (2560, 1440):
        return np.asarray(frame.reduce(4).convert("L"))
    return np.asarray(frame.convert("L").resize((640, 360), Image.Resampling.BILINEAR))


class LandingStability:
    """Observe settled terrain during descent, then again with the character HUD."""

    def __init__(self):
        self.phase = None
        self.anchor = None
        self.since = 0.0
        self.sampled_at = 0.0
        self.still_samples = 0

    def settled(self, phase, frame, now):
        if self.phase != phase or now - self.sampled_at > 3:
            self.phase, self.anchor, self.since = phase, frame, now
            self.sampled_at, self.still_samples = now, 0
            return False
        if now - self.sampled_at < 0.4:
            return False
        self.sampled_at = now
        before, after = world_gray(self.anchor), world_gray(frame)

        def stationary(left, top, right, bottom, minimum):
            a, b = before[top:bottom, left:right], after[top:bottom, left:right]
            return min(a.std(), b.std()) >= 6 and cv2.matchTemplate(
                a, b, cv2.TM_CCOEFF_NORMED
            )[0, 0] >= minimum

        # Independently track the lower body against the ground and textured
        # scenery on either side. The camera can settle before the avatar,
        # while a nearby moving enemy can fill the entire outer flank.
        if (stationary(255, 197, 383, 300, 0.82)
                and (stationary(210, 140, 255, 220, 0.93) or stationary(190, 220, 250, 300, 0.93))
                and (stationary(380, 140, 430, 220, 0.93) or stationary(380, 220, 440, 300, 0.93))):
            self.still_samples += 1
            return self.still_samples >= 2 and now - self.since >= 0.85
        self.anchor, self.since = frame, now
        self.still_samples = 0
        return False


def marker_displacement(before, after, old, new):
    """Return badge displacement beyond camera motion, in 2560-wide reference pixels.

    The two badge positions use the pixel coordinates of their respective
    frames. Weak or one-sided terrain registration yields no measurement.
    """
    if not isinstance(before, Image.Image) or not isinstance(after, Image.Image):
        return None
    if (
        old is None
        or new is None
        or any(
            abs(frame.width / frame.height - 16 / 9) > 0.04 for frame in (before, after)
        )
    ):
        return None
    # In 640x360 coordinates, omit the minimap, party, interaction list,
    # avatar and action bar. A falling tree can fill most of the centre.
    terrain = np.zeros((360, 640), dtype=np.uint8)
    terrain[35:328, 7:570] = 255
    terrain[:105, :115] = 0
    terrain[120:270, 375:525] = 0
    terrain[138:340, 230:400] = 0
    terrain[285:, 355:] = 0
    sift = cv2.SIFT_create(nfeatures=520)
    samples = []
    for frame, badge in ((before, old), (after, new)):
        mask = terrain.copy()
        xy = np.array((640 * badge.x / frame.width, 360 * badge.y / frame.height))
        x, y = np.rint(xy).astype(int)
        cv2.rectangle(mask, (x - 15, y - 15), (x + 15, y + 26), 0, -1)
        features, desc = sift.detectAndCompute(world_gray(frame), mask)
        if desc is None or len(features) < 12:
            return None
        samples.append((np.float32([k.pt for k in features]), desc, xy))
    (previous, a, old_xy), (current, b, new_xy) = samples
    pairs = cv2.BFMatcher().knnMatch(a, b, k=2)
    matches = [m for m, n in pairs if m.distance < 0.72 * n.distance]
    if len(matches) < 12:
        return None
    source = previous[[m.queryIdx for m in matches]]
    target = current[[m.trainIdx for m in matches]]
    affine, inliers = cv2.estimateAffinePartial2D(
        source, target, method=cv2.RANSAC, ransacReprojThreshold=2
    )
    if affine is None:
        return None
    good = inliers.ravel().astype(bool)
    if good.sum() < 12 or good.mean() < 0.50:
        return None
    for anchors in (source[good], target[good]):
        width, height = np.ptp(anchors, axis=0)
        if (
            width < 100
            or height < 50
            or (anchors[:, 0] < 230).sum() < 4
            or (anchors[:, 0] > 420).sum() < 4
        ):
            return None
    # A single local similarity is credible for moderate camera shifts.
    # Large turns, cuts and parallax can project a nearby badge incorrectly.
    scale = np.hypot(affine[0, 0], affine[1, 0])
    angle = np.degrees(np.arctan2(affine[1, 0], affine[0, 0]))
    if not 0.85 <= scale <= 1.18 or abs(angle) > 15:
        return None
    fitted = source[good] @ affine[:, :2].T + affine[:, 2]
    errors = np.linalg.norm(fitted - target[good], axis=1)
    if np.quantile(errors, 0.75) > 1.0:
        return None
    expected = affine[:, :2] @ old_xy + affine[:, 2]
    return float(4 * np.linalg.norm(new_xy - expected))


def world_motion(previous, current, *, require_unchanged_regions=False):
    """Return background motion in 640x360 pixels, or unknown for weak evidence.

    Use consecutive world views. Character motion and camera rotation can both
    move the background. Callers must know which inputs were sent to infer a
    blocked movement, and check the tracked resource distance independently.
    """
    if (
        previous.size != current.size
        or abs(previous.width / previous.height - 16 / 9) > 0.04
    ):
        return MotionEvidence("unknown", None, 0)
    before, after = world_gray(previous), world_gray(current)
    points, groups = [], []
    for region, (x, y, right, bottom) in enumerate(REGIONS):
        patch = before[y:bottom, x:right]
        if require_unchanged_regions:
            # After a badge vanishes, unchanged areas cannot outvote a moved
            # or replaced hillside. Compare the texture at fixed coordinates
            # even when a displaced patch loses all its optical-flow matches.
            current_patch = after[y:bottom, x:right]
            contrasts = (patch.std(), current_patch.std())
            if max(contrasts) >= 6 and (
                min(contrasts) < 4
                or cv2.matchTemplate(patch, current_patch, cv2.TM_CCOEFF_NORMED)[0, 0] < 0.75
            ):
                return MotionEvidence("unknown", None, 0)
        corners = cv2.goodFeaturesToTrack(patch, 16, 0.035, 5)
        if corners is not None:
            points.append(corners + np.float32((x, y)))
            groups.extend([region] * len(corners))
    if not points:
        return MotionEvidence("unknown", None, 0)
    initial = np.concatenate(points)
    lk = dict(winSize=(15, 15), maxLevel=2)
    tracked, valid, error = cv2.calcOpticalFlowPyrLK(before, after, initial, None, **lk)
    back, returned, _ = cv2.calcOpticalFlowPyrLK(after, before, tracked, None, **lk)
    good = (
        valid.ravel().astype(bool)
        & returned.ravel().astype(bool)
        & (error.ravel() < 16)
    )
    good &= np.linalg.norm((back - initial).reshape(-1, 2), axis=1) < 0.9
    deltas = (tracked - initial).reshape(-1, 2)
    groups = np.array(groups)
    evidence = []
    for region in range(len(REGIONS)):
        local = deltas[good & (groups == region)]
        if len(local) < 5:
            continue
        lengths = np.linalg.norm(local, axis=1)
        median = float(np.median(lengths))
        state = "unknown"
        if np.quantile(lengths, 0.75) < 0.65:
            state = "still"
        elif (
            np.quantile(lengths, 0.25) > 1.4
            and np.linalg.norm(np.median(local, axis=0)) > 0.75 * median
        ):
            state = "changed"
        evidence.append((region, state, median))
    # Require independent agreement on both sides. A moving branch, particle
    # burst, animated wing or unreadable sky by itself cannot decide a result.
    for state in ("still", "changed"):
        matching = [
            (region, pixels)
            for region, observed, pixels in evidence
            if observed == state
        ]
        if (
            len(matching) >= 3
            and len(matching) >= 0.75 * len(evidence)
            and len({region % 2 for region, _ in matching}) == 2
        ):
            return MotionEvidence(
                state,
                float(np.median([pixels for _, pixels in matching])),
                len(matching),
            )
    return MotionEvidence("unknown", None, len(evidence))
