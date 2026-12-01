from dataclasses import dataclass
import re

import cv2
import numpy as np
from PIL import Image

from .facility import Unavailable
from .navigation import HOME_RECEIPTS, SceneUnavailable, recipe_depth
from .vision import difference, miniature


TITLE = ((100, 214, 322, 287), False)
TABS = {"生产": 833, "装饰": 1027, "商品": 1222, "冒险": 1415}
BUILDINGS = (205, 185, 2040, 1200)
GRID = [(x, 331, x + 168, 1225) for x in range(690, 1375, 171)]
TWO_COLUMNS = [(682, 186, 1115, 1226), (1126, 186, 1575, 1226)]
MODEL_BOXES = {
    "工作室": (355, 515, 438, 555),
    "熔炼铺": (380, 525, 430, 563),
    "制革铺": (353, 522, 425, 560),
}


def active_tab(facility, frame):
    selected = []
    for name, x in TABS.items():
        rgb = np.asarray(frame.crop((x - 40, 207, x + 40, 304)), dtype=int)
        r, g, b = rgb.transpose(2, 0, 1)
        if ((r - g > 32) & (g - b > 38) & (r > 170)).sum() >= 180:
            selected.append(name)
    if len(selected) == 1:
        name = selected[0]
        x = TABS[name]
        if (
            facility.values(frame, {"tab": ((x - 56, 257, x + 56, 319), False)})["tab"]
            == name
        ):
            return name
        # Orange text can disappear in monochrome OCR. The four-tab layout
        # is fixed: two other named tabs at their expected positions and the
        # single orange icon still identify the selected category.
        labels = facility.values(
            frame,
            {tab: ((cx - 56, 257, cx + 56, 319), False) for tab, cx in TABS.items()},
        )
        if (
            labels[name] not in TABS.keys() - {name}
            and sum(labels[tab] == tab for tab in TABS if tab != name) >= 2
        ):
            return name
    raise Unavailable("工作室当前选中页签的图标和文字未能核对")


def building_points(frame, model):
    # The physical building appears on both its production panel and its card.
    # Its worker, level badge and task bubble can change independently.
    left, top, right, bottom = BUILDINGS
    area = np.asarray(
        frame.crop(BUILDINGS).resize(
            ((right - left + 1) // 2, (bottom - top + 1) // 2), Image.Resampling.LANCZOS
        )
    )
    points = []
    for factor in (0.47, 0.50, 0.52):
        tile = cv2.resize(
            model, None, fx=factor, fy=factor, interpolation=cv2.INTER_AREA
        )
        scores = cv2.matchTemplate(area, tile, cv2.TM_CCOEFF_NORMED)
        for _ in range(12):
            _, score, _, (x, y) = cv2.minMaxLoc(scores)
            if score < 0.84:
                break
            cx, cy = x + tile.shape[1] // 2, y + tile.shape[0] // 2
            xy = (left + 2 * cx, top + 2 * cy)
            if not any(
                abs(px - xy[0]) < 70 and abs(py - xy[1]) < 70 for px, py in points
            ):
                points.append(xy)
            scores[max(y - 32, 0) : y + 33, max(x - 32, 0) : x + 33] = -1
    return points


@dataclass
class WorkshopRecipe:
    facility: object
    title: str
    name: str
    model: np.ndarray
    tab: str | None
    depth: int

    @classmethod
    def capture(cls, facility, frame, name):
        if (
            facility.scene(frame) != "production"
            or facility.product(frame)[0] != name
            or not name
        ):
            raise Unavailable(f"保存配方时无法核对正在查看的 {name}")
        title = facility.values(frame, {"title": TITLE})["title"]
        if not re.fullmatch(r"[\u4e00-\u9fff]{2,8}", title):
            raise Unavailable(f"保存 {name} 配方时无法核对生产设施名称")
        model = np.asarray(frame.crop(MODEL_BOXES.get(title, (355, 515, 424, 555))))
        if model.std(axis=(0, 1)).max() < 15:
            raise Unavailable(f"无法辨认 {title} 的建筑模型")
        tab = active_tab(facility, frame) if title == "工作室" else None
        return cls(facility, title, name, model, tab, recipe_depth(frame))

    def same_facility(self, frame):
        if self.facility.scene(frame) != "production":
            return False
        if self.facility.values(frame, {"title": TITLE})["title"] != self.title:
            return False
        x, y, r, b = MODEL_BOXES.get(self.title, (355, 515, 424, 555))
        area = np.asarray(frame.crop((x - 10, y - 8, r + 10, b + 8)))
        score = cv2.matchTemplate(area, self.model, cv2.TM_CCOEFF_NORMED).max()
        return score >= 0.82

    def open_building(self):
        fac = self.facility
        nav = fac.nav
        nav.go("buildings")
        fac.game.scroll(1100, 760, 36)
        previous = None
        for _ in range(24):
            fac.game.sleep(0.45)
            frame, _ = nav.wait({"buildings"})
            points = building_points(frame, self.model)
            if len(points) > 1:
                raise Unavailable(
                    f"当前建筑列表可见多个匹配的 {self.title}，无法区分原设施"
                )
            if points:
                nav.click(*points[0])
                frame, _ = nav.wait({"production"})
                if self.same_facility(frame):
                    return frame
                raise Unavailable(f"打开建筑后未能核对 {self.title} 的标题和模型")
            thumb = miniature(frame.crop(BUILDINGS))
            if previous is not None and difference(thumb, previous) < 1.1:
                break
            previous = thumb
            fac.game.scroll(1100, 760, -3)
        raise Unavailable(f"建筑列表中未能定位 {self.title} 的模型")

    def visible_recipe(self, frame):
        boxes = GRID if self.tab else TWO_COLUMNS
        for box in boxes:
            for text, (x, y) in self.facility.nav.labels(frame, box):
                click_y = y - 52 if self.tab else y
                if text == self.name and box[1] <= click_y < box[3]:
                    return x, click_y
        return None

    def selected(self, frame):
        return (
            self.facility.product(frame)[0] == self.name
            and self.facility.values(frame, {"title": TITLE})["title"] == self.title
        )

    def restore(self):
        fac = self.facility
        nav = fac.nav
        frame = fac.game.frame()
        scene = nav.scene(frame)
        for _ in range(4):
            if scene != "unknown":
                break
            fac.game.sleep(0.18)
            frame = fac.game.frame()
            scene = nav.scene(frame)
        if scene in HOME_RECEIPTS:
            nav.close_home_receipts(scene, {"production", "details", "gather", "ranch"})
            frame = fac.game.frame()
            scene = nav.scene(frame)
        if scene == "production":
            # A claim can briefly change the worker/model while the selected
            # item and facility title are already back on the parent recipe.
            if self.selected(frame):
                return frame
            depth = recipe_depth(frame)
            if depth > self.depth or not self.same_facility(frame):
                try:
                    frame, scene = nav.leave_recipe(frame, depth)
                except SceneUnavailable:
                    # An unchanged panel is still usable if the local list
                    # contains the recipe; otherwise look for its building.
                    frame = fac.game.frame()
                    scene = nav.scene(frame)
                if scene == "production" and self.selected(frame):
                    return frame
        elif scene in {"gather", "ranch", "details"}:
            if scene == "details":
                nav.click(2105, 470)
            else:
                nav.press("ESC")
            frame, scene = nav.wait(
                {"production", "buildings", "hub", "world", "orders", "details"}
                - {scene}
            )
            if scene == "production" and self.selected(frame):
                return frame
        if not self.same_facility(frame):
            frame = self.open_building()
        if fac.product(frame)[0] == self.name:
            return frame
        if self.tab and active_tab(fac, frame) != self.tab:
            nav.click(TABS[self.tab], 250)
            frame, _ = nav.wait({"production"})
            if not self.same_facility(frame) or active_tab(fac, frame) != self.tab:
                raise Unavailable(f"{self.title} 未能切回「{self.tab}」配方")
        previous = None
        for step in range(25):
            point = self.visible_recipe(frame)
            if point:
                nav.click(*point)
                for _ in range(4):
                    frame, _ = nav.wait({"production"})
                    if self.same_facility(frame) and fac.product(frame)[0] == self.name:
                        return frame
                    fac.game.sleep(0.2)
                raise Unavailable(f"选择 {self.name} 后右侧产品名称未能核对")
            thumb = miniature(frame.crop((686, 348 if self.tab else 196, 1578, 1220)))
            if previous is not None and difference(previous, thumb) < 1.1:
                break
            # First try the current viewport, then sweep once from the top.
            previous = thumb if step else None
            fac.game.scroll(1220, 803, 36 if step == 0 else -3)
            fac.game.sleep(0.45)
            frame, _ = nav.wait({"production"})
            if not self.same_facility(frame):
                raise Unavailable(f"查找 {self.name} 时生产设施发生变化")
        raise Unavailable(f"{self.title} 的配方中未能核对 {self.name}")
