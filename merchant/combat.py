"""Recognise combat and leave its aggro range using the visible world HUD."""

import math
import time

import cv2
import numpy as np

from .enemy_indicators import enemy_directions
from .vision import ASSETS
from .window import Stopped


class CombatEncounter(Exception):
    def __init__(self, *, avoid_target=False):
        super().__init__()
        self.avoid_target = avoid_target
        self.receipt = None
        self.before = None
        self.points = 0


class CombatHUD:
    # In the field, P and C stay on-screen throughout an encounter. The gift
    # and home icons disappear in combat and return together on disengagement.
    # Boss health is optional: ordinary enemies do not have a boss health bar.
    box = (1774, 38, 2494, 90)
    icons = {"p": 2356, "c": 2456, "shop": 2170, "home": 2267}

    def __init__(self, game, log):
        self.game = game
        self.log = log
        self.next_check = 0.0
        with np.load(ASSETS / "combat_hud.npz") as refs:
            self.refs = dict(refs)

    def state(self, strip):
        if strip.size != (self.box[2] - self.box[0], self.box[3] - self.box[1]):
            return "unknown"
        mask = np.uint8(np.asarray(strip.convert("RGB")).min(2) > 208) * 255

        def score(key):
            x = self.icons[key] - self.box[0]
            patch = mask[2:50, x - 4 : x + 36]
            return cv2.matchTemplate(patch, self.refs[key], cv2.TM_CCOEFF_NORMED).max()

        if score("p") < 0.64 or score("c") < 0.64:
            return "unknown"
        menu = score("shop"), score("home")
        if min(menu) > 0.65:
            return "clear"
        # The full world toolbar retracts in battle. If only the two nearest
        # icons are obscured by lighting, an overlay or animation, the F1/F2
        # icons farther left still identify a world toolbar in transition.
        function_menu = []
        for name, left in (("f1", 1782), ("f2", 1878)):
            x = left - self.box[0]
            patch = mask[7:49, x - 4 : x + 41]
            function_menu.append(
                cv2.matchTemplate(patch, self.refs[name], cv2.TM_CCOEFF_NORMED).max()
            )
        if min(function_menu) > 0.62 and max(menu) > 0.65:
            return "clear"
        if max(*function_menu, *menu) >= 0.38:
            return "unknown"
        # A washed-out strip hides white UI sprites just as well as combat.
        # In that case the absent icons have no evidentiary value.
        for left in (1782, 1878, self.icons["shop"], self.icons["home"]):
            x = left - self.box[0]
            if (mask[8:43, x : x + 32] != 0).mean() > 0.85:
                return "unknown"
        return "combat"

    def confirm(self, strip):
        if self.state(strip) == "combat":
            self.game.sleep(0.15)
            if self.state(self.game.region(self.box)) == "combat":
                raise CombatEncounter()

    def observe(self, frame):
        state = self.state(frame.crop(self.box))
        directions = enemy_directions(frame) if state != "unknown" else ()
        return ("combat" if directions else state), directions

    def frame(self, frame):
        state, directions = self.observe(frame)
        if state != "combat":
            return
        self.game.sleep(0.15)
        confirmed, fresh = self.observe(self.game.frame())
        if confirmed == "combat":
            raise CombatEncounter(avoid_target=bool(fresh and directions))

    def poll(self):
        now = time.monotonic()
        if now >= self.next_check:
            self.next_check = now + 0.28
            self.frame(self.game.frame())
        return False

    @staticmethod
    def escape_keys(directions):
        # Minimise movement toward the nearest bearing in the worst case.
        # Screen up is forward (W) while screen down is behind the rider.
        choices = (
            (("W",), 0, -1),
            (("S",), 0, 1),
            (("A",), -1, 0),
            (("D",), 1, 0),
            (("W", "A"), -1, -1),
            (("W", "D"), 1, -1),
            (("S", "A"), -1, 1),
            (("S", "D"), 1, 1),
        )

        def cost(choice):
            _, x, y = choice
            length = math.hypot(x, y)
            toward = [(x * dx + y * dy) / length for dx, dy in directions]
            return max(toward), sum(toward)

        return min(choices, key=cost)[0]

    def retreat(self):
        self.log("采集遇敌，暂停采集并核对撤离方向。", flush=True)
        deadline = time.monotonic() + 48
        clear_since = unknown_since = None
        steps = 0
        battle_seen = False
        last_keys = ()
        last_bearing_keys = ()
        while time.monotonic() < deadline:
            state, directions = self.observe(self.game.frame())
            now = time.monotonic()
            if state == "clear":
                battle_seen = False
                clear_since = now if clear_since is None else clear_since
                unknown_since = None
                if now - clear_since >= 1.2:
                    self.log(
                        "敌方方位标已消失，大世界界面持续正常，已脱战。", flush=True
                    )
                    return
                self.game.sleep(0.25)
                continue
            clear_since = None
            if state == "unknown":
                battle_seen = False
                unknown_since = now if unknown_since is None else unknown_since
                if now - unknown_since >= 4:
                    raise Stopped("撤离时无法确认大世界界面，已停止移动")
                self.game.sleep(0.25)
                continue
            unknown_since = None
            if not battle_seen:
                battle_seen = True
                self.game.sleep(0.15)
                continue
            if directions:
                keys = self.escape_keys(directions)
                last_bearing_keys = keys
                if keys != last_keys:
                    self.log(
                        f"识别到 {len(directions)} 个敌方方位标，向 {'+'.join(keys)} 撤离。",
                        flush=True,
                    )
            elif last_bearing_keys:
                keys = last_bearing_keys
            else:
                lanes = (("S",), ("S", "A"), ("S", "D"))
                keys = lanes[(steps // 7) % len(lanes)]
            last_keys = keys

            def changed():
                latest, bearings = self.observe(self.game.frame())
                return latest != "combat" or bool(
                    bearings and self.escape_keys(bearings) != keys
                )

            interrupted = self.game.hold(
                (*keys, "SHIFT") if steps == 0 else keys,
                min(0.65, deadline - now),
                changed,
            )
            if interrupted:
                battle_seen = False
            steps += 1
        raise Stopped("持续后撤后仍未核实脱战，已停止采集")
