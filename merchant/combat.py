"""Handle forced encounters using the visible world HUD."""

import math
import time
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeout

import cv2
import numpy as np
from PIL import Image

from .arena_vision import (
    active_enemy,
    arena_evidence,
    battle_intro,
    enemy_hp_offset,
    exit_countdown,
    trial_attack_objective,
    visible_enemy_hp,
)
from .enemy_indicators import enemy_directions
from .combat_skills import cooldown_skills, on_foot_skills_visible, skill_buttons
from .vision import ASSETS
from .window import Stopped
from .world_motion import LandingStability, world_motion


class CombatEncounter(Exception):
    def __init__(
        self,
        *,
        avoid_target=False,
        arena=None,
        first_frame=None,
        intro_time=None,
        return_keys=(),
    ):
        super().__init__()
        self.avoid_target = avoid_target
        self.arena = arena
        self.first_frame = first_frame
        self.intro_time = intro_time
        self.return_keys = return_keys
        self.receipt = None
        self.before = None
        self.points = 0


class _ArenaText:
    """Keep Windows OCR off the input thread and at most one scan in flight."""

    def __init__(self, game, ocr):
        self.game, self.ocr = game, ocr
        self.pool = ThreadPoolExecutor(max_workers=1)
        self.pending = None

    def scan(self, frame, *, holding=False):
        if self.pending is not None and not self.pending.done():
            if holding:
                return None
            self.wait(self.pending)
        self.pending = self.pool.submit(arena_evidence, frame, self.ocr)
        if not holding:
            return self.wait(self.pending)
        # An uncertain HUD must release the movement key promptly even when
        # the Windows OCR process has stalled. Never queue old screenshots.
        try:
            return self.pending.result(timeout=0.04)
        except FutureTimeout:
            return None

    def wait(self, future):
        while not future.done():
            self.game.check()
            try:
                return future.result(timeout=0.05)
            except FutureTimeout:
                continue
        return future.result()

    def close(self):
        self.pool.shutdown(wait=False, cancel_futures=True)

    def check_exit(self, frame):
        if self.pending is None or self.pending.done():
            self.pending = self.pool.submit(exit_countdown, frame, self.ocr)
            return self.pending
        return None


class _EscapePath:
    directions = (
        ("W",),
        ("W", "D"),
        ("D",),
        ("S", "D"),
        ("S",),
        ("S", "A"),
        ("A",),
        ("W", "A"),
    )

    def __init__(self, return_keys):
        self.return_keys = return_keys
        self.keys = self.original = ()
        self.has_core = self.exiting = False
        self.detours = 0
        self.last_frame = self.pending = self.cue_check = None
        self.cue_started = self.stall_scan_started = 0.0
        self.next_probe = 0.0
        self.still = 0
        self.probe = None
        self.probe_started = 0.0
        self.moved = 0
        self.outward_keys = ()
        self.pending_action = None
        self.message = ""
        self.unverified_since = None

    def set_heading(self, keys):
        if self.original != keys and not self.exiting:
            self.original = self.keys = keys
            self.last_frame = self.pending = self.probe = None
            self.moved = self.still = 0
        return self.keys

    def warning_heading(self, keys):
        if self.original in self.directions and keys != self.original:
            # Neighbouring minimap sectors flicker at their shared boundary.
            # Keep probing the same wall until movement is actually verified.
            sector = self.directions.index(self.original)
            adjacent = (self.directions[(sector + 1) % 8], self.directions[(sector - 1) % 8])
            if keys in adjacent and (self.probe or self.moved < 2):
                return self.keys
        return self.set_heading(keys)

    def choose(self, cue, bearings, frame=None, text=None):
        # A visible core gives a heading away from its position. Else use the
        # enemies' bearings or reverse the player's actual approach.
        if cue and not self.has_core and not self.exiting:
            if self.keys and text is not None and cue != self.keys:
                if self.cue_check is None:
                    self.cue_check = text.check_exit(frame)
                    self.cue_started = time.monotonic()
                if self.cue_check is None or not self.cue_check.done():
                    return self.keys
                self.exiting = self.cue_check.result()
                self.cue_check = None
                if self.exiting or time.monotonic() - self.cue_started > 1.5:
                    return self.keys
            self.set_heading(cue)
            self.has_core = True
        elif not self.keys:
            self.keys = self.original = (
                CombatHUD.escape_keys(bearings)
                if bearings
                else self.return_keys or ("S",)
            )
        return self.keys

    def check_stall(self, frame, text, *, is_flying=None):
        self.message = ""
        if (
            self.exiting
            or not isinstance(frame, Image.Image)
        ):
            return False
        now = time.monotonic()
        if self.pending is not None:
            if not self.pending.done():
                if now - self.stall_scan_started >= 4 and now - self.unverified_since >= 12:
                    raise Stopped("持续未核实撤离位移，脱战倒计时识别未完成，已停止移动")
                return False
            self.exiting = self.pending.result()
            self.pending = None
            self.still = 0
            if self.exiting or now - self.stall_scan_started > 1.5:
                return False
            previous_keys = self.keys
            if self.pending_action == "outward":
                self.keys = self.outward_keys
                self.probe = "outward"
                self.message = "已从两侧地形核实移动，转向外撤并复查是否绕过障碍。"
            else:
                if not self.probe:
                    motion = world_motion(self.last_frame, frame).state
                    if motion == "changed" or (motion == "unknown" and self.pending_action != "unreadable"):
                        return False
                sector = next(
                    (i for i, k in enumerate(self.directions) if set(k) == set(self.original)), 4,
                )
                flying = is_flying is not None and is_flying(frame) is True
                # The first ground probes are perpendicular to the obstruction.
                # A mount can try clearing the roof before skirting either side.
                offsets = (0, 2, -2) if flying else (2, -2, 1, -1)
                if self.detours >= len(offsets):
                    raise Stopped("撤离路线多次试探仍未核实能绕开障碍，已停止顶墙")
                offset = offsets[self.detours]
                self.detours += 1
                if offset:
                    self.keys = self.directions[(sector + offset) % 8]
                    diagonal = 1 if offset > 0 else -1
                    self.outward_keys = self.directions[(sector + diagonal) % 8]
                else:
                    self.keys, self.outward_keys = ("SPACE",), self.original
                self.probe = "around"
                self.message = f"撤离位移未核实，已核对无脱战倒计时，尝试 {'+'.join(self.keys)} 并复查两侧地形。"
            self.probe_started = now
            self.moved = 0
            self.last_frame = frame
            self.next_probe = now + 0.4
            return self.keys != previous_keys
        if now < self.next_probe:
            return False
        self.next_probe = now + (0.4 if self.probe else 1.0)
        if self.last_frame is not None:
            motion = world_motion(self.last_frame, frame).state
            self.still = self.still + 1 if motion == "still" else 0
            self.moved = self.moved + 1 if motion == "changed" else 0
        if self.unverified_since is None or self.moved >= 2:
            self.unverified_since = now
        self.last_frame = frame
        if self.probe == "outward" and self.moved >= 2:
            self.message = "绕行后已连续核实向外移动，继续撤离。"
            self.probe = None
            self.detours = 0
        if self.probe == "around" and self.moved >= 2:
            self.pending_action = "outward"
        elif self.still >= 2 or (self.probe and now - self.probe_started >= 2.5):
            self.pending_action = "detour"
        elif not self.probe and now - self.unverified_since >= 4:
            self.pending_action = "unreadable"
        else:
            return False
        if text is None:
            if now - self.unverified_since >= 12:
                raise Stopped("持续未核实撤离位移，且无法核对脱战倒计时，已停止移动")
            return False
        # Keep the current key held through a real exit countdown, including
        # when one starts in the middle of a short detour.
        self.pending = text.check_exit(frame)
        self.stall_scan_started = now
        if self.pending is None and now - self.unverified_since >= 12:
            raise Stopped("持续未核实撤离位移，脱战倒计时识别未就绪，已停止移动")
        return False


class CombatHUD:
    # In the standard field HUD the gift and home icons retract during combat.
    # The boss gauge and encounter overlays also identify alternate HUD layouts.
    box = (1774, 38, 2494, 90)
    icons = {"p": 2356, "c": 2456, "shop": 2170, "home": 2267}

    def __init__(self, game, log, ocr=None, *, auto_battle=True, is_flying=None):
        self.game = game
        self.log = log
        self.ocr = ocr
        self.auto_battle = auto_battle
        self.is_flying = is_flying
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
        if not isinstance(frame, Image.Image) or frame.width == 0 or frame.height == 0:
            return "unknown", ()
        state = self.state(frame.crop(self.box))
        if state != "combat" and (
            active_enemy(frame) or arena_evidence(frame).combat_active
        ):
            state = "combat"
        if (
            state == "unknown"
            and getattr(self.game, "uses_aligned_pointer", False) is True
            and trial_attack_objective(frame)
            and on_foot_skills_visible(frame)
            and visible_enemy_hp(frame)
        ):
            state = "combat"
        directions = enemy_directions(frame) if state != "unknown" else ()
        return ("warning" if directions and state == "clear" else state), directions

    def frame(self, frame):
        state, directions = self.observe(frame)
        if state not in ("combat", "warning"):
            return
        self.game.sleep(0.15)
        second = self.game.frame()
        confirmed, fresh = self.observe(second)
        if confirmed in ("combat", "warning"):
            # Preserve a short-lived boss intro across the interrupted gather stack.
            arena = arena_evidence(frame)
            if not arena.reason:
                arena = arena_evidence(second)
            held = getattr(self.game, "held_walk", ())
            opposite = {"W": "S", "S": "W", "A": "D", "D": "A"}
            return_keys = (
                tuple(opposite[k] for k in held if k in opposite)
                if isinstance(held, tuple)
                else ()
            )
            raise CombatEncounter(
                avoid_target=bool(fresh and directions),
                arena=arena,
                first_frame=frame,
                return_keys=return_keys,
                intro_time=(
                    time.monotonic()
                    if state == confirmed == "combat"
                    and (battle_intro(frame) or battle_intro(second))
                    else None
                ),
            )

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

    def resolve(self, encounter=None):
        """Return boundary, warning, fought, or clear after a verified world HUD."""
        text = _ArenaText(self.game, self.ocr) if self.ocr is not None else None
        try:
            return self._resolve(encounter, text)
        finally:
            if text is not None:
                text.close()

    def _resolve(self, encounter, text):
        started = time.monotonic()
        deadline = started + 48
        arena = encounter.arena if encounter is not None else None
        if (
            encounter is not None
            and encounter.first_frame is not None
            and self.ocr is not None
            and not (arena and arena.reason)
        ):
            # Navigation has now released its keys. Read any transient entry title.
            arena = text.scan(encounter.first_frame)
        boundary = bool(arena and arena.reason)
        heading = ()
        escape_path = _EscapePath(
            encounter.return_keys if encounter is not None else ()
        )
        if boundary and arena.keys:
            escape_path.choose(arena.keys, ())
        mode = "clear"
        previous_state = None
        state_since = started
        next_scan = aim_at = approach_at = 0.0
        next_skill = started + 1.0
        footing = LandingStability()
        grounded = False
        dismounted_at = None
        skill_index = 0
        skills = ("Q", "E", "R")
        aligned = getattr(self.game, "uses_aligned_pointer", False) is True
        background_attacked = False
        unconfirmed_skills = set()
        intro_time = encounter.intro_time if encounter is not None else None

        next_countdown_scan = 0.0

        def current_state(frame, *, holding=False):
            nonlocal next_countdown_scan
            state, bearings = self.observe(frame)
            now = time.monotonic()
            if (
                not boundary
                and state in ("warning", "clear")
                and intro_time is not None
                and now - intro_time < 3.0
                and visible_enemy_hp(frame)
            ):
                # The entry banner disappears before the first attack registers.
                # A passive monster's HP never starts or renews this grace period.
                state = "combat"
            if (
                (boundary or mode == "warning")
                and state in ("clear", "unknown")
                and text is not None
                and (holding or now >= next_countdown_scan)
            ):
                # Some arenas restore the top toolbar while their exit countdown
                # is still on screen. Keep holding through that countdown.
                result = text.scan(frame, holding=holding)
                countdown = result is not None and result.reason in (
                    "即将脱离战斗", "正在脱离战斗", "脱离战斗倒计时",
                )
                if result is not None and result.combat_active and (boundary or countdown):
                    state = "combat"
                    if countdown:
                        escape_path.exiting = True
                elif not holding:
                    next_countdown_scan = time.monotonic() + 0.65
            return state, bearings

        while time.monotonic() < deadline:
            frame = self.game.frame()
            state, bearings = current_state(frame)
            now = time.monotonic()
            if state != previous_state:
                state_since, previous_state = now, state
                grounded = False
                footing.phase = None
            elapsed = now - state_since
            if state == "clear":
                if elapsed >= 1.2:
                    self.log("已脱战，大世界界面已恢复。", flush=True)
                    return "boundary" if boundary else mode
                self.game.sleep(0.20)
                continue
            if state == "unknown":
                if elapsed >= 6:
                    raise Stopped("遇敌后无法确认大世界界面，已停止输入")
                self.game.sleep(0.20)
                continue

            scan = self.ocr is not None and now >= next_scan
            evidence = text.scan(frame) if scan else arena_evidence(frame)
            if evidence.reason:
                arena, boundary = evidence, True
            if boundary and mode != "boundary":
                mode, deadline = "boundary", now + 90
                keys = escape_path.choose(arena.keys, bearings)
                if escape_path.has_core:
                    basis = "远离可见核心"
                elif bearings:
                    basis = "远离敌方方位标"
                elif escape_path.return_keys:
                    basis = "沿刚才的来路返回"
                else:
                    basis = "没有可确认的外撤方向，先向后直行"
                self.log(
                    f"识别到{arena.reason}，开始脱离战场。{basis}，持续按住 {'+'.join(keys)}。",
                    flush=True,
                )
            if scan:
                next_scan = time.monotonic() + 2.5
                # OCR can take longer than an attack animation. Reacquire the HUD.
                continue
            if elapsed < 0.15:
                self.game.sleep(0.15)
                continue
            if boundary or state == "warning" or escape_path.exiting or not self.auto_battle:
                if boundary:
                    keys = escape_path.choose(arena.keys, bearings, frame, text)
                else:
                    if mode == "clear":
                        mode = "warning"
                        self.log("采集遇敌，正在撤离。", flush=True)
                    heading = (
                        self.escape_keys(bearings) if bearings else heading or ("S",)
                    )
                    keys = escape_path.warning_heading(heading)

                def redirected():
                    nonlocal arena, boundary
                    latest = self.game.frame()
                    hud, directions = current_state(latest, holding=True)
                    if hud not in ("combat", "warning"):
                        return True
                    spotted = arena_evidence(latest)
                    if boundary:
                        if (
                            escape_path.choose(spotted.keys, directions, latest, text)
                            != keys
                        ):
                            arena = spotted
                            return True
                    elif spotted.reason:
                        arena, boundary = spotted, True
                        return True
                    elif hud == "combat" and self.auto_battle and not escape_path.exiting:
                        return True
                    elif directions and escape_path.warning_heading(self.escape_keys(directions)) != keys:
                        return True
                    changed = escape_path.check_stall(latest, text, is_flying=self.is_flying)
                    if escape_path.message:
                        self.log(escape_path.message, flush=True)
                    return changed

                # A continuous hold also covers the exit countdown at an arena edge.
                duration = deadline - time.monotonic()
                if not boundary and not escape_path.exiting:
                    duration = min(2.0, duration)
                if duration > 0:
                    self.game.hold(keys, duration, redirected)
                continue

            if mode != "fought":
                mode, deadline = "fought", now + 90
                self.log("普通遇敌，开始自动战斗。", flush=True)
            if battle_intro(frame):
                if intro_time is None:
                    intro_time = now
                self.game.sleep(0.15)
                continue
            if elapsed < 0.65:
                # Allow the encounter title, local health bars and arena to appear.
                self.game.sleep(0.15)
                continue
            if self.is_flying is not None:
                mounted = self.is_flying(frame)
                if mounted:
                    grounded = False
                    if dismounted_at is None and footing.phase != "descent":
                        self.log("普通遇敌时仍在骑乘，继续下降并观察地面。", flush=True)
                    if dismounted_at is not None:
                        if now - dismounted_at > 7:
                            raise Stopped("已尝试退出骑乘，仍看到飞行控件，已停止攻击")
                        self.game.sleep(0.2)
                    elif footing.settled("descent", frame, now):
                        self.game.hold("T", 0.10)
                        self.game.sleep(0.45)
                        dismounted_at = time.monotonic()
                    else:
                        self.game.hold("CTRL", 0.7)
                    continue
                if not on_foot_skills_visible(frame):
                    grounded = False
                    footing.phase = None
                    if dismounted_at is not None and now - dismounted_at > 7:
                        raise Stopped("已尝试退出骑乘，未确认角色步战技能栏，已停止攻击")
                    self.game.sleep(0.2)
                    continue
                if not grounded:
                    grounded = footing.settled("on_foot", frame, now)
                    if not grounded:
                        self.game.sleep(0.2)
                        continue
                    dismounted_at = None
                    self.log("已核实步战技能栏，角色和脚边地形均已站稳。", flush=True)
            if aligned:
                buttons = skill_buttons(frame)
                if not buttons or not visible_enemy_hp(frame):
                    self.game.sleep(0.16)
                    continue
                # Only a second current combat frame authorizes the next press.
                fresh = self.game.frame()
                if (
                    current_state(fresh)[0] != "combat"
                    or not visible_enemy_hp(fresh)
                    or arena_evidence(fresh).reason
                    or battle_intro(fresh)
                    or (self.is_flying is not None and self.is_flying(fresh))
                    or skill_buttons(fresh) != buttons
                ):
                    self.game.sleep(0.16)
                    continue
                skill = None
                if background_attacked and now >= next_skill and not trial_attack_objective(fresh):
                    cooling = cooldown_skills(fresh)
                    for _ in skills:
                        key = skills[skill_index]
                        skill_index = (skill_index + 1) % len(skills)
                        if key in buttons and key not in cooling and key not in unconfirmed_skills:
                            skill = key
                            break
                if skill is None:
                    self.game.hold_left_at(1250, 784, 2.0)
                    background_attacked = True
                else:
                    self.game.click(*buttons[skill])
                    self.game.sleep(0.18)
                    receipt = self.game.frame()
                    if skill in cooldown_skills(receipt):
                        self.log(f"已识别 {skill} 技能冷却。", flush=True)
                    else:
                        unconfirmed_skills.add(skill)
                    next_skill = time.monotonic() + 1.4
                intro_time = -math.inf
                self.game.sleep(0.16)
                continue
            if now >= aim_at:
                offset = enemy_hp_offset(frame)
                yaw = None
                if offset is not None:
                    yaw = offset * 1.1
                elif bearings:
                    dx, dy = min(bearings, key=lambda direction: direction[1])
                    yaw = math.atan2(dx, -dy)
                if yaw is not None and abs(yaw) > 0.30:
                    self.game.turn(round(max(-220, min(220, yaw * 160))))
                    aim_at = now + 0.75
                    self.game.sleep(0.10)
                    continue
                if yaw is not None and now >= approach_at:
                    self.game.hold("W", 0.24)
                    approach_at = now + 1.6
                    continue
            # Each frame authorizes just one attack. The client handles skill
            # cooldowns and energy. Normal attacks fill the gaps between attempts.
            if now >= next_skill:
                cooling = cooldown_skills(frame)
                for _ in skills:
                    skill = skills[skill_index]
                    skill_index = (skill_index + 1) % len(skills)
                    if skill not in cooling:
                        self.game.hold(skill, 0.08)
                        break
                else:
                    self.game.tap_left()
                next_skill = now + 1.4
            else:
                self.game.tap_left()
            intro_time = -math.inf
            self.game.sleep(0.16)

        if boundary or mode == "warning":
            raise Stopped("持续移动后仍未核实脱战，已停止采集")
        raise Stopped("自动战斗超时，仍未确认战斗结束，已停止采集")
