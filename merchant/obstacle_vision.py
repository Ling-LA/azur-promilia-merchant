"""Two-frame, screen-only obstacle evidence during straight walking or flight."""

from dataclasses import dataclass
from functools import lru_cache

import cv2
import numpy as np
from PIL import Image


@dataclass(frozen=True)
class ObstacleObservation:
    blocked: bool
    side: str | None
    reason: str
    confidence: float


@dataclass(frozen=True)
class _Shape:
    kind: str
    x: float
    sides: tuple[float, float]
    rim_y: float | None = None


SIZE = (480, 270)


def _scene(frame, target):
    rgb = np.asarray(frame.convert("RGB").resize(SIZE, Image.Resampling.BILINEAR))
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2Lab)
    visible = np.zeros(lab.shape[:2], np.uint8)
    # Avoid the minimap, quest list, party, controls and bottom HUD. Both
    # shoulders remain visible. The avatar itself never supplies a boundary.
    visible[29:230, 121:366] = 1
    visible[108:193, 213:267] = 0
    visible[193:230, 199:277] = 0
    visible[132:175, 264:366] = 0  # interaction rows
    if target is not None:
        x, y = int(target[0] * 480 / 2560), int(target[1] * 270 / 1440)
        cv2.rectangle(visible, (x - 10, y - 11), (x + 10, y + 19), 0, -1)
    return lab, visible


def _lane(lab, visible, left, right):
    """Look for a continuous, similarly coloured tread from near to far."""
    samples = []
    for top, bottom in ((188, 221), (176, 188), (114, 132)):
        roi = lab[top:bottom, left:right]
        mask = visible[top:bottom, left:right].astype(bool)
        if mask.mean() < 0.65:
            return 0.0
        sample = roi[mask].astype(np.float32)
        sample[:, 0] *= 0.48  # allow ground receiving different light
        samples.append(sample)
    # A featureless sky or blank panel is not evidence of walkable space.
    if np.ptp(np.percentile(samples[0][:, 0], [10, 90])) < 3:
        return 0.0
    near = np.median(samples[0], axis=0)
    return min(
        float((np.linalg.norm(s - near, axis=1) < 18).mean()) for s in samples[1:]
    )


@lru_cache(maxsize=1)
def _line_detector():
    return cv2.createLineSegmentDetector(cv2.LSD_REFINE_NONE)


def _uprights(lab, visible):
    # Use only the scene ROI. The upper edge of the character mask would
    # itself look like an object if drawn into the input before detection.
    crop = lab[25:196, 119:367, 0]
    lines = _line_detector().detect(crop)[0]
    edges = []
    if lines is None:
        return edges
    for x1, y1, x2, y2 in lines.reshape(-1, 4):
        x1, x2 = x1 + 119, x2 + 119
        y1, y2 = y1 + 25, y2 + 25
        if y2 < y1:
            x1, y1, x2, y2 = x2, y2, x1, y1
        dy = y2 - y1
        if dy < 23 or y1 > 93 or y2 < 100 or abs(x2 - x1) > 0.34 * dy:
            continue
        slope = (x2 - x1) / dy
        ys = np.arange(int(y1) + 1, int(y2))
        xs = np.rint(x1 + (ys - y1) * slope).astype(int)
        good = visible[ys, xs].astype(bool)
        if good.sum() < 21 or ys[good][-1] < 99:
            continue
        edges.append(
            (
                float(x1 + (105 - y1) * slope),
                float(slope),
                int(ys[good][0]),
                int(ys[good][-1]),
            )
        )
    return sorted(edges)


def _post(lab, visible, edges):
    for i, (a, sa, a0, a1) in enumerate(edges):
        for b, sb, b0, b1 in edges[i + 1 :]:
            width = b - a
            # Architecture and trunks have two upright sides. Treads and
            # road boundaries diverge towards the near end of the view.
            if not 9 <= width <= 85 or abs(sb - sa) > 0.26:
                continue
            if a > 250 or b < 230 or abs((a + b) / 2 - 240) > 33:
                continue
            if min(a1, b1) - max(a0, b0) >= 21 and max(a1, b1) >= 106:
                # A doorway also has two parallel edges. Check that the
                # space between them looks like a single solid material, and
                # that material ends at *both* boundaries along the span.
                solid = 0
                for y in np.linspace(max(a0, b0) + 3, min(a1, b1) - 3, 5).astype(int):
                    left, right = round(a + (y - 105) * sa), round(b + (y - 105) * sb)
                    if not visible[y, left - 4 : right + 5].all():
                        continue
                    row = np.median(lab[y - 2 : y + 3], axis=0)
                    inner = row[left + 2 : right - 1]
                    if len(inner) < 5:
                        continue
                    center = np.median(inner, axis=0)
                    ends = [np.median(inner[:3], axis=0), np.median(inner[-3:], axis=0)]
                    exterior = [
                        np.median(row[left - 6 : left - 2], axis=0),
                        np.median(row[right + 3 : right + 7], axis=0),
                    ]
                    beyond = [
                        np.median(row[left - 24 : left - 12], axis=0),
                        np.median(row[right + 12 : right + 24], axis=0),
                    ]
                    if all(
                        np.linalg.norm(background - center) < 15
                        for background in beyond
                    ):
                        continue
                    if (
                        max(np.linalg.norm(end - center) for end in ends) < 23
                        and min(
                            np.linalg.norm(end - out)
                            for end, out in zip(ends, exterior)
                        )
                        > 11
                    ):
                        solid += 1
                if solid >= 3:
                    return (a + b) / 2
    return None


def _surface(lab, visible, edges):
    """Find a raised, connected face reaching next to the avatar's shoulder."""
    # Work on 120x68 cells. Surface colour is learned from this view, rather
    # than assigning terrain types to fixed colours (day/night vary greatly).
    cells = cv2.resize(lab, (120, 68), interpolation=cv2.INTER_AREA).astype(np.float32)
    cells[:, :, 0] *= 0.48
    usable = cv2.resize(visible, (120, 68), interpolation=cv2.INTER_NEAREST).astype(
        bool
    )
    yy, xx = np.indices(usable.shape)
    front = usable & (abs(xx - 60) <= 7) & (yy >= 19) & (yy <= 26)
    shoulders = (
        usable & (abs(xx - 60) >= 7) & (abs(xx - 60) <= 13) & (yy >= 35) & (yy <= 46)
    )
    if front.sum() < 65:
        return None
    prototypes = []
    for x in (60, 55, 65):
        if not usable[23, x]:
            continue
        color = np.median(cells[21:26, x - 1 : x + 2], axis=(0, 1))
        if any(np.linalg.norm(color - old) < 5 for old in prototypes):
            continue
        prototypes.append(color)
        match = (np.linalg.norm(cells - color, axis=2) < 15) & usable
        islands = cv2.connectedComponents(match.astype(np.uint8))[1]
        which = islands[23, x]
        if not which:
            continue
        face = islands == which
        if face[front].mean() < 0.52 or face[shoulders].sum() < 12:
            continue
        side_cover = tuple(
            float(face[29:47, lo:hi].sum() / max(1, usable[29:47, lo:hi].sum()))
            for lo, hi in ((34, 50), (70, 86))
        )
        near_cover = tuple(
            float(face[47:56, lo:hi].mean()) for lo, hi in ((34, 50), (70, 86))
        )
        # Flat ground can fill the scene too. Require an upright edge running
        # down the face, or a bounded silhouette rising above the horizon and
        # meeting different terrain beneath it. Sky and open ground fail these.
        structure = any(
            125 < x1 < 355
            and end > 135
            and end - start > 49
            and face[
                25,
                max(0, min(119, round(x1 / 4))) - 2 : max(0, min(119, round(x1 / 4)))
                + 3,
            ].any()
            for x1, _, start, end in edges
        )
        ys, xs = np.where(face)
        cutout = (
            xs.min() > 32
            and xs.max() < 88
            and ys.min() < 18
            and ys.min() > 8
            and ys.max() < 53
            and max(near_cover) < 0.22
        )
        if not structure and not cutout:
            continue
        return float(np.median(xs[ys <= 27]) * 4), side_cover, near_cover
    return None


def _planes(lab, visible, edges, flight):
    """A nearby wall continues from above the horizon to below the shoulders.

    Its material must reach both a broad outer strip and the edge of the
    path. Samples above/below the avatar work even with a flying mount.
    """
    color = lab.astype(np.float32)
    color[:, :, 0] *= 0.25
    faces = []
    outboard_faces = []
    clear = []
    materials = []
    for lo, hi, il, ir in ((140, 190, 181, 209), (293, 349, 269, 295)):
        sample = color[105:132, lo:hi][visible[105:132, lo:hi].astype(bool)]
        if len(sample) < 600:
            return None
        prototype = np.median(sample, axis=0)
        materials.append(prototype)
        # In flight the outer wing can repeatedly hide the upper half of
        # the broad shoulder strip. The narrower strip beyond it remains visible.
        far_left, far_right = (122, 142) if lo < 240 else (338, 358)
        start, end = min(lo, il, far_left), max(hi, ir, far_right)
        distance = np.linalg.norm(color[40:215, start:end] - prototype, axis=2)

        def cover(y, left, right):
            area = distance[y - 40 : y - 27, left - start : right - start]
            mask = visible[y : y + 13, left:right]
            if mask.mean() < 0.72:
                return 0.0
            return float((area[mask.astype(bool)] < 15).mean())

        outer = [cover(y, lo, hi) for y in (44, 64, 84, 110, 177, 201)]
        inner = [cover(y, il, ir) for y in (80, 106, 177)]
        reaches_path = np.median(inner) >= 0.53
        # A large unrelated building at the horizon can fill the upper
        # strip; it also has to occupy the near corridor on this side.
        faces.append(min(outer) >= 0.46 and np.mean(outer) >= 0.74 and reaches_path)
        outboard_faces.append(
            flight and min(outer[2:]) >= 0.78 and min(inner) >= 0.60
            and all(cover(y, far_left, far_right) >= 0.78 for y in (44, 64))
        )
        # An open flight lane shows distant scenery above and different,
        # nearer ground beneath; similarly coloured foliage gives no route.
        open_above = 1 - max(outer[:2])
        clear.append(float(open_above) if min(outer[4:]) > 0.58 else 0.0)
    if not any(faces) and not any(outboard_faces):
        return None
    if flight and np.linalg.norm(materials[0] - materials[1]) < 8:
        # Ground seen from a steep angle, fog and blank frames can cover
        # both flanks in the same colour. Require a substantial structural
        # edge outside the mount's wings before accepting this case.
        if not any(
            (x < 195 or x > 285) and bottom - top >= 28
            for x, _, top, bottom in _uprights(lab, visible)
        ):
            return None
    if not any(faces):
        # This proves a continuous face beside the wing. The near part of
        # the opposite lane can still be a tree, so only request a climb.
        sign = int(outboard_faces[1]) - int(outboard_faces[0])
        return _Shape("翼侧岩壁遮挡航路", 240 + sign * 12, (0.0, 0.0))
    # In flight the rider's own wings can make upright edges unreliable.
    # Airborne detection always requires a broad continuous face. On foot
    # also require the rim of the wall to meet the forward corridor.
    border = [x for x, s, top, end in edges if 210 <= x <= 268 and end - top >= 39]
    if not flight and not border:
        return None
    lanes = []
    for i, (lo, hi) in enumerate(((136, 198), (282, 344))):
        if faces[i]:
            lanes.append(0.0)
        elif flight:
            lanes.append(clear[i])
        else:
            lanes.append(min(1.0, _lane(lab, visible, lo, hi) * 1.55))
    sign = int(faces[1]) - int(faces[0])
    return _Shape("前方大面积立面", 240 + sign * 12, tuple(lanes))


def _flight_cliff(lab, visible):
    # An oblique rock face can fill *both* shoulder samples. Its outer rim
    # and the opening beyond it remain visible beside the moving wings.
    cells = cv2.resize(lab, (120, 68), interpolation=cv2.INTER_AREA).astype(np.float32)
    cells[:, :, 0] *= 0.40
    usable = cv2.resize(visible, (120, 68), interpolation=cv2.INTER_NEAREST).astype(bool)
    for flipped in (False, True):
        view = cells[:, ::-1] if flipped else cells
        mask = usable[:, ::-1] if flipped else usable
        material = np.median(view[26:32, 31:43], axis=(0, 1))
        face = np.linalg.norm(view - material, axis=2) < 15
        if min(face[8:18, 30:38].mean(), face[34:49, 32:43].mean()) < 0.78:
            continue
        # Require the face to reach the forward path as well as the flank.
        shoulder = mask[24:33, 46:57]
        if not shoulder.any() or face[24:33, 46:57][shoulder].mean() < 0.55:
            continue
        rims = []
        for y in (8, 12, 16, 20, 24):
            band = face[y:y + 3]
            for x in range(88, 63, -1):
                if (band[:, x - 4:x].mean() >= 0.65
                        and band[:, x + 1:x + 5].mean() <= 0.15
                        and band[:, x + 5:99].mean() <= 0.20):
                    rims.append(x)
                    break
        if len(rims) < 3:
            continue
        middle = float(np.median(rims))
        aligned = [x for x in rims if abs(x - middle) <= 5]
        if len(aligned) >= 3:
            rim = float(np.median(aligned) * 4)
            return _Shape("前方岩壁边缘", 480 - rim if flipped else rim,
                          (0.70, 0.0) if flipped else (0.0, 0.70))
    return None


def _low_rock_face(lab, visible):
    # The top of a low ledge stays below the wings. Look for its material
    # below a continuous rim on both flanks, excluding the rider and marker.
    cells = cv2.resize(lab, (120, 68), interpolation=cv2.INTER_AREA).astype(np.float32)
    mask = cv2.resize(visible, (120, 68), interpolation=cv2.INTER_NEAREST).astype(bool)
    samples = [cells[45:52, x:x + 10][mask[45:52, x:x + 10]] for x in (33, 74)]
    if any(len(sample) < 32 for sample in samples):
        return None
    left, right = (np.median(sample, axis=0) for sample in samples)
    if max(left[0], right[0]) > 133 or np.linalg.norm(left[1:] - right[1:]) > 10:
        return None
    material = (left + right) / 2
    if np.linalg.norm(material[1:] - 128) > 19:
        return None
    delta = cells - material
    delta[:, :, 0] *= 0.55
    face = np.linalg.norm(delta, axis=2) < 14
    lip = []
    for x in (32, 35, 38, 41, 44, 47, 73, 76, 79, 82, 85, 88):
        for y in range(17, 37):
            if (mask[y - 3:y + 4, x:x + 2].all()
                    and face[y - 3:y - 1, x:x + 2].mean() <= 0.25
                    and face[y + 1:y + 6, x:x + 2].mean() >= 0.80
                    and face[y + 7:y + 12, x:x + 2].mean() >= 0.75):
                lip.append((x, y))
                break
    left_rim = [(x, y) for x, y in lip if x < 60]
    right_rim = [(x, y) for x, y in lip if x > 60]
    if min(len(left_rim), len(right_rim)) < 4:
        return None
    slope = np.median([(b - a) / (j - i) for i, a in left_rim for j, b in right_rim])
    height = np.median([y - slope * (x - 60) for x, y in lip])
    if abs(slope) > 0.5 or any(
        sum(abs(y - height - slope * (x - 60)) < 1.8 for x, y in flank) < 4
        for flank in (left_rim, right_rim)
    ):
        return None
    # A ground/sky horizon also forms a long boundary. Require textured
    # scenery immediately beyond the crest, as well as a uniform front face.
    texture = []
    for x, y in lip:
        patch = cells[y - 7:y - 2, x - 1:x + 3, 0]
        texture.append(np.ptp(patch))
    if np.median(texture) < 20:
        return None
    return _Shape("前方低矮岩壁", 240, (0.0, 0.0), float(height * 4))


def _vine_rock_face(lab, visible):
    """Look past hanging leaves for a shaded face spanning both flight lanes."""
    cells = cv2.resize(lab, (120, 68), interpolation=cv2.INTER_AREA).astype(np.float32)
    usable = cv2.resize(visible, (120, 68), interpolation=cv2.INTER_NEAREST).astype(bool)
    for flipped in (False, True):
        view = cells[:, ::-1] if flipped else cells
        mask = usable[:, ::-1] if flipped else usable
        # Learn the stone from the near, outboard face. Crevices are much
        # darker higher up, but the lit and shaded facets share their chroma.
        sample = view[13:51, 75:90][mask[13:51, 75:90]]
        sample = sample[(sample[:, 0] > 15) & (sample[:, 0] < 175)]
        if len(sample) < 150:
            continue
        # Leaves overlap the rock even on the outer flank. Use the less
        # green half of the samples instead of averaging stone and leaves.
        stone_tint = sample[:, 1] - sample[:, 2]
        material = np.median(sample[stone_tint >= np.median(stone_tint), 1:], axis=0)
        light, green, yellow = view.transpose(2, 0, 1)
        rock = (np.linalg.norm(view[:, :, 1:] - material, axis=2) < 11) & (light > 15) & (light < 175)

        def coverage(feature, x, y, w, h):
            region = mask[y:y + h, x:x + w]
            if region.mean() < 0.5:
                return 0.0
            return feature[y:y + h, x:x + w][region].mean()

        def outboard_wall(x):
            bands = [coverage(rock, x, y, 6, 4) for y in (13, 18, 23, 28, 43, 48)]
            return min(bands) >= 0.35 and sum(band >= 0.60 for band in bands) >= 5

        if not any(outboard_wall(x) for x in (74, 78, 82, 85)):
            continue
        shaded = rock[13:51, 75:90] & mask[13:51, 75:90]
        if np.ptp(np.percentile(light[13:51, 75:90][shaded], [10, 90])) < 25:
            continue
        # Stone must continue inward around the mount on both sides. An
        # isolated cliff at the edge of an open route does not close the path.
        def shoulder_face(x):
            lower = max(coverage(rock, x, y, 6, 4) for y in (38, 43))
            return min(lower, coverage(rock, x, 22, 6, 4), coverage(rock, x, 27, 6, 4)) >= 0.55

        if not all(any(shoulder_face(x) for x in xs) for xs in ((40, 44, 48), (66, 67, 69))):
            continue
        leaves = (green < material[0] - 8) & (yellow > material[1] + 10) & (light < 145)
        if all(coverage(leaves, 31, y, 15, 5) >= 0.25 for y in (13, 22, 28)):
            return _Shape("藤蔓遮挡的连续岩面", 224 if flipped else 256, (0.0, 0.0))
    return None


def _shape(lab, visible, flight):
    if flight:
        vine_face = _vine_rock_face(lab, visible)
        if vine_face is not None:
            return vine_face
    edges = [] if flight else _uprights(lab, visible)
    plane = _planes(lab, visible, edges, flight)
    if plane is not None:
        return plane
    if flight:
        return _flight_cliff(lab, visible) or _low_rock_face(lab, visible)
    lanes = [_lane(lab, visible, 136, 198), _lane(lab, visible, 282, 344)]
    # A long upright intruding into a side route reduces the available width.
    for i, (lo, hi) in enumerate(((136, 198), (282, 344))):
        if any(lo <= x <= hi and end >= 125 for x, _, _, end in edges):
            lanes[i] *= 0.45
    surface = _surface(lab, visible, edges)
    if surface is not None:
        x, side_cover, near_cover = surface
        for i in range(2):
            lanes[i] *= 1 - max(side_cover[i], near_cover[i])
        return _Shape("前方立面", x, tuple(lanes))
    x = _post(lab, visible, edges)
    if x is not None:
        return _Shape("前方柱状轮廓", x, tuple(lanes))
    return None


def stair_curb(frame, target):
    """Find a stair flight where repeated treads meet the same receding curb."""
    if not isinstance(frame, Image.Image) or abs(frame.width / frame.height - 16 / 9) > .04:
        return None
    x, y = target[0] / 4, target[1] / 4
    if abs(x - 320) > 45 or not 75 <= y <= 165:
        return None
    gray = np.asarray(frame.convert("L").resize((640, 360), Image.Resampling.BILINEAR))
    if x < 320:
        gray, x = cv2.flip(gray, 1), 639 - x
    detected = cv2.createLineSegmentDetector().detect(gray)[0]
    if detected is None:
        return None
    curbs, edges = [], []
    for x1, y1, x2, y2 in detected.reshape(-1, 4):
        if x1 > x2:
            x1, y1, x2, y2 = x2, y2, x1, y1
        width, height = x2 - x1, y2 - y1
        if height >= 30 and .7 * height < width < 1.6 * height and x1 > 345 and y2 > 175:
            slope = width / height
            curbs.append((slope, x1 - slope * y1))
        if not (145 < y1 < 328 and width >= 29 and abs(height) <= .09 * width):
            continue
        # Only examine treads bordering the projected route past the rider.
        route_x = x + (320 - x) * (y1 - y) / (360 - y)
        if x1 >= route_x - 100 and x2 >= route_x + 20:
            edges.append(tuple(map(float, (x1, y1, x2, y2, route_x))))
    for slope, intercept in curbs:
        hits = []
        for left, top, right, level, route_x in edges:
            # The visible outside of a solid curb and the tips of the treads
            # diverge toward the camera. Both converge toward the same heading.
            if abs(right - (slope * level + intercept)) > 18 + .16 * (level - 145):
                continue
            joined = [start for start, _, end, bottom, _ in edges
                      if abs(end - left) < 13 and abs(bottom - top) < 4 and start < left]
            left = min([left, *joined])
            if left <= route_x + 65:
                hits.append((level, right - left))
        hits.sort()
        treads = []
        for level, width in hits:
            if treads and level - treads[-1][0] < 6:
                treads[-1] = max(treads[-1], (level, width), key=lambda row: row[1])
            else:
                treads.append((level, width))
        far = [(v, w) for v, w in treads if v < 205]
        middle = [(v, w) for v, w in treads if 205 <= v <= 275]
        near = [(v, w) for v, w in treads if v > 275]
        if len(treads) < 6 or len(far) < 2 or len(middle) < 2 or not near:
            continue
        far_spacing = np.median(np.diff([v for v, _ in far]))
        lower_spacing = np.median(np.diff([v for v, _ in middle + near]))
        if (near[-1][0] - far[0][0] >= 100 and lower_spacing >= 1.25 * far_spacing
                and max(w for _, w in near) >= 1.35 * np.median([w for _, w in far])):
            return slope * 200 + intercept
    return None


def stairs_on_heading(previous, current, target):
    first = stair_curb(previous, target)
    second = stair_curb(current, target)
    return first is not None and second is not None and abs(first - second) <= 16


def obstacle_ahead(previous, current, *, target=None, flight=False):
    """Compare two straight-ahead frames. Target uses 2560x1440 pixels.

    The caller supplies only world frames taken on the same heading. Flight
    checks broad surfaces outside the mount; walking also checks upright
    objects. An unreadable side yields no directional recommendation.
    """
    unknown = ObstacleObservation(False, None, "", 0.0)
    if not all(
        isinstance(f, Image.Image)
        and f.height
        and f.width >= 240
        and abs(f.width / f.height - 16 / 9) < 0.05
        for f in (previous, current)
    ):
        return unknown
    after, after_mask = _scene(current, target)
    found = _shape(after, after_mask, flight)
    if found is None:
        return unknown
    before, before_mask = _scene(previous, target)
    valid = before_mask.astype(bool) & after_mask.astype(bool)
    if found.kind == "藤蔓遮挡的连续岩面":
        # The wing beats can shift the median of the whole view even when
        # the rock remains still; compare the visible scenery outside them.
        valid[:, 172:308] = False
    if np.median(np.abs(after[:, :, 0].astype(int) - before[:, :, 0])[valid]) > 22:
        return unknown
    prior = _shape(before, before_mask, flight)
    if prior is None or abs(prior.x - found.x) > 22:
        return unknown
    if found.rim_y is not None and (
        prior.rim_y is None or abs(found.rim_y - prior.rim_y) > 12
    ):
        return unknown
    scores = np.minimum(prior.sides, found.sides)
    best = int(np.argmax(scores))
    side = ("left", "right")[best] if scores[best] >= 0.48 else None
    if prior.kind != found.kind and side is None:
        return unknown
    confidence = 0.78 + 0.12 * float(scores[best])
    return ObstacleObservation(True, side, found.kind, confidence)
