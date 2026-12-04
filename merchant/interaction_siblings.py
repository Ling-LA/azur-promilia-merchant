"""Distinguish adjacent copies of a resource option at a single world marker."""

from dataclasses import dataclass
import math

import cv2
import numpy as np
from PIL import Image

from .interaction_caption import PREFIX, caption_signature, same_caption


def layout(field, frame, row, dy=0):
    """Numbers of adjacent copies above and below the selected F row."""
    if not isinstance(frame, Image.Image) or not row:
        return None
    base = field.prompt_key_offset(frame)
    if base is None:
        return None
    if not field.same_resource_row(frame, row, dy=dy):
        return None
    counts = []
    anchor_shape = None
    for direction in (-1, 1):
        count = 0
        for i in range(1, 5):
            other_dy = dy + direction * i * 72
            other = field.resource_row(frame, other_dy)
            if not other or other[0] != row[0]:
                break
            if not field.same_resource_row(frame, row, observed=other, dy=other_dy):
                # OCR may name the selected line while only the printed shape
                # is legible on the adjacent one. Compare the two separate rows.
                if row[1].startswith(PREFIX) or not other[1].startswith(PREFIX):
                    break
                if anchor_shape is None:
                    anchor_shape = caption_signature(frame, base + dy)
                if not same_caption(anchor_shape, other[1]):
                    break
            count += 1
        if count == 4:
            return None  # A clipped run cannot establish its endpoints.
        counts.append(count)
    return tuple(counts)


def vacated(field, frame, dy):
    base = field.prompt_key_offset(frame)
    if base is None:
        return False
    if field.resource_row(frame, dy):
        return False
    # Another label beside an unrecognised icon can be a character or an exit.
    text = field.r.ocr.fields(
        frame, {"caption": ((1600, 735 + base + dy, 1910, 783 + base + dy), False)}
    )
    return not any("\u3400" <= letter <= "\u9fff" for letter in text["caption"])


def stationary_minimap(before, after):
    # Follow terrain on both sides of the player. Ignore the rotating centre
    # arrow, compass rim and other fixed HUD elements.
    box = (56, 68, 283, 296)
    a, b = (np.asarray(frame.crop(box).convert("L")) for frame in (before, after))
    y, x = np.ogrid[: a.shape[0], : a.shape[1]]
    radius = (x - 114) ** 2 + (y - 115) ** 2
    mask = np.uint8((radius > 32**2) & (radius < 95**2)) * 255
    points = cv2.goodFeaturesToTrack(a, 65, 0.04, 8, mask=mask)
    if points is None or len(points) < 12:
        return False
    moved, valid, _ = cv2.calcOpticalFlowPyrLK(a, b, points, None)
    fixed = valid.ravel().astype(bool) & (
        np.linalg.norm(moved[:, 0] - points[:, 0], axis=1) <= 2
    )
    xs = points[:, 0, 0][fixed]
    return len(xs) >= 0.8 * len(points) and sum(xs < 114) >= 3 and sum(xs >= 114) >= 3


@dataclass(frozen=True)
class RejectedSibling:
    row: tuple
    slots: tuple


@dataclass(frozen=True)
class SiblingOption:
    row: tuple
    marker: object
    slots: tuple
    direction: int
    remaining: int
    promoted: bool = False
    needs_scroll: bool = False
    vacated_offset: int | None = None

    def still_selected(self, field, frame):
        return layout(field, frame, self.row) == self.slots and (
            self.vacated_offset is None or vacated(field, frame, self.vacated_offset)
        )

    def observe(self, field, sprite, *, empty_dy=None, before_action=None):
        from .field import same_close_marker

        last = None
        for i in range(2):
            if i:
                field.g.sleep(0.16)
            frame, _ = field.nav.wait({"world"})
            marker = field.marker(frame, sprite, self.marker)
            if not same_close_marker(self.marker, marker) and not (
                before_action is not None
                and marker is not None
                and self.marker.metres is not None
                and self.marker.metres <= 6
                and marker.metres is not None
                and marker.metres <= 6
                and abs(marker.metres - self.marker.metres) <= 1
                and math.hypot(marker.x - self.marker.x, marker.y - self.marker.y) <= 90
                and stationary_minimap(before_action, frame)
            ):
                return None
            if last and not same_close_marker(last[1], marker):
                return None
            slots = layout(field, frame, self.row)
            if (
                slots is None
                or (last and slots != last[2])
                or (empty_dy is not None and not vacated(field, frame, empty_dy))
            ):
                return None
            last = (frame, marker, slots)
        return last

    def restore(self, field, sprite):
        current = self.observe(field, sprite, empty_dy=self.vacated_offset)
        if not current or current[2] != self.slots:
            return None
        if not self.needs_scroll:
            return self, current[0], current[1]
        # The preceding receipt is settled. Moving the wheel alone cannot
        # identify another copy: the former neighbour must pass across F.
        if not field.scroll_prompt(field.prompt_key_offset(current[0]), -self.direction):
            return None
        field.g.sleep(0.22)
        selected = self.observe(field, sprite)
        above, below = self.slots
        rotated = (above + self.direction, below - self.direction)
        if selected and selected[2] == rotated:
            option = SiblingOption(
                self.row, self.marker, rotated, self.direction, self.remaining
            )
            return option, selected[0], selected[1]
        from .field import same_close_marker

        frame, _ = field.nav.wait({"world"})
        if field.selected_prompt_key(frame) and same_close_marker(
            self.marker, field.marker(frame, sprite, self.marker)
        ):
            if field.scroll_prompt(field.prompt_key_offset(frame), self.direction):
                field.g.sleep(0.22)
                self.observe(field, sprite)
        return None


def next_sibling(field, sprite, reached, guard, *, work_finished=False):
    from .field import Marker, same_close_marker

    row = reached.get("pick_row")
    marker = reached.get("pick_marker")
    if not row or not isinstance(marker, Marker):
        return None, False
    prior = reached.get("sibling")
    if prior and prior.remaining <= 1:
        return None, True
    slots = prior.slots if prior else reached.get("same_rows")
    if not slots or not any(slots) or layout(field, guard, row) != slots:
        return None, bool(prior or reached.get("ambiguous_siblings"))
    above, below = slots
    direction = prior.direction if prior else (1 if below else -1)
    available = below if direction == 1 else above
    if not available and prior and prior.promoted:
        # A confirmed vacancy removed the previously selected physical row.
        # The remaining untried row may now be on the other side of F.
        direction = -direction
        available = below if direction == 1 else above
    if not available:
        return None, True
    remaining = min(available, prior.remaining - 1) if prior else available
    group = SiblingOption(tuple(row), marker, slots, direction, remaining)
    after = group.observe(
        field,
        sprite,
        before_action=guard if work_finished or row[0] == "pickup" else None,
    )
    if after is None:
        return None, True
    reduced = (above, below - 1) if direction == 1 else (above - 1, below)
    alternate = (above - 1, below) if direction == 1 else (above, below - 1)
    if (prior is None or prior.promoted) and after[2] == alternate:
        direction = -direction
        reduced = alternate
    if after[2] == reduced:
        # Removing the lower option can move F up to the surviving upper row.
        # Check the actual vacated screen position, even when F also moved.
        old_f = field.prompt_key_offset(guard)
        new_f = field.prompt_key_offset(after[0])
        old_positions = {old_f + i * 72 for i in range(-above, below + 1)}
        new_positions = {new_f + i * 72 for i in range(-reduced[0], reduced[1] + 1)}
        missing = old_positions - new_positions
        if len(missing) != 1 or not new_positions <= old_positions:
            return None, True
        vacant_offset = missing.pop() - new_f
        # A falling tree can move the portrait with the camera. The vanished
        # slot identifies the remaining row; use the current portrait as its
        # guard anchor. This is never evidence that a point was completed.
        remaining = sum(reduced) + 1
        if prior:
            remaining = min(remaining, prior.remaining - 1)
        group = SiblingOption(group.row, after[1], reduced, direction, remaining)
        still = group.observe(field, sprite, empty_dy=vacant_offset)
        if still and still[2] == reduced:
            return SiblingOption(
                group.row,
                still[1],
                reduced,
                direction,
                remaining,
                True,
                vacated_offset=vacant_offset,
            ), True
        return None, True
    if after[2] != slots or not same_close_marker(marker, after[1]):
        return None, True

    return SiblingOption(
        group.row, marker, slots, direction, remaining, needs_scroll=True
    ), True


def _local_positions(field, frame, row, shape):
    """Absolute row offsets and selected offset for a known local source."""
    current = field.resource_row(frame)
    if current != row and not (
        current
        and current[0] == row[0]
        and current[1].startswith(PREFIX)
        and shape
        and same_caption(shape, current[1])
    ):
        return None
    slots = layout(field, frame, current)
    if slots is None:
        return None
    base = field.prompt_key_offset(frame)
    return tuple(base + i * 72 for i in range(-slots[0], slots[1] + 1)), base


def _empty_local_slots(field, frame, offsets):
    from .wood_source import resource_interaction_icon

    if not offsets:
        return True
    if any(resource_interaction_icon(frame, dy) for dy in offsets):
        return False
    labels = field.r.ocr.fields(
        frame,
        {dy: ((1600, 735 + dy, 1910, 783 + dy), False) for dy in offsets},
    )
    return all(
        not any("\u3400" <= ch <= "\u9fff" for ch in labels[dy]) for dy in offsets
    )


@dataclass(frozen=True)
class LocalSibling:
    """A remaining, named interaction after tracking moved to another node."""

    row: tuple
    shape: str | None
    marker: object
    reference: Image.Image
    positions: tuple
    selected: int
    original_positions: tuple

    def _world_marker(self, field, sprite, frame):
        from .field import Marker, PickupFeedback
        from .world_motion import world_motion

        if self.marker is PickupFeedback.CLEARED:
            # There is no new bearing to corroborate this slot. Require static
            # world terrain as well as the minimap and the physical row checks.
            if (
                field.marker(frame, sprite) is None
                and stationary_minimap(self.reference, frame)
                and world_motion(
                    self.reference, frame, require_unchanged_regions=True
                ).state == "still"
            ):
                return self.marker
            return None
        seen = field.marker(frame, sprite, self.marker)
        if (
            isinstance(seen, Marker)
            and (
                self.marker.metres is None
                or (seen.metres is not None and abs(seen.metres - self.marker.metres) <= 2)
            )
            and math.hypot(seen.x - self.marker.x, seen.y - self.marker.y) <= 45
            and stationary_minimap(self.reference, frame)
        ):
            return seen
        return None

    def ready(self, field, sprite, frame):
        """Recheck the new bearing and the selected surviving slot before F."""
        return bool(
            self._world_marker(field, sprite, frame)
            and _local_positions(field, frame, self.row, self.shape)
            == (self.positions, self.selected)
            and _empty_local_slots(
                field, frame, set(self.original_positions) - set(self.positions)
            )
        )

    def after_pick(self, field, sprite, on_frame=None):
        """Return (observed world marker, next local option) after one row truly vanished."""
        from .field import Marker

        observed = None
        previous_marker = None
        for attempt in range(2):
            if attempt:
                field.g.sleep(0.16)
            frame, _ = field.nav.wait({"world"})
            if on_frame is not None:
                on_frame(frame)
            marker = self._world_marker(field, sprite, frame)
            if marker is None:
                return None
            if isinstance(previous_marker, Marker) and (
                math.hypot(marker.x - previous_marker.x, marker.y - previous_marker.y)
                > 40
                or (
                    marker.metres is not None and previous_marker.metres is not None
                    and abs(marker.metres - previous_marker.metres) > 2
                )
            ):
                return None
            previous_marker = marker
            group = _local_positions(field, frame, self.row, self.shape)
            if group is None:
                if (
                    len(self.positions) != 1
                    or field.prompt_key_offset(frame) is not None
                ):
                    return None
                group = (), None
            positions, selected = group
            if (
                len(positions) != len(self.positions) - 1
                or not set(positions).issubset(self.positions)
                or (attempt and group != observed)
                or not _empty_local_slots(
                    field, frame, set(self.original_positions) - set(positions)
                )
            ):
                return None
            observed = group
        remaining = None
        if positions:
            remaining = LocalSibling(
                self.row,
                self.shape,
                marker,
                frame,
                positions,
                selected,
                self.original_positions,
            )
        return marker, remaining


def local_sibling_after_handoff(field, item, sprite, reached, guard, following):
    """Use the near row group verified before the previous F and a confirmed handoff."""
    from .field import Marker, PickupFeedback, SOURCE_OUTPUTS
    from .gather_catalogue import catalogue_names

    slots = reached.get("same_rows")
    if not slots and reached.get("sibling"):
        slots = reached["sibling"].slots
    expected = reached.get("pick_row")
    old = reached.get("pick_marker")
    if (
        not slots
        or not any(slots)
        or not expected
        or reached.get("ambiguous_siblings")
        or not isinstance(old, Marker)
        or old.metres is None
        or old.metres > 6
        or (not isinstance(following, Marker) and following is not PickupFeedback.CLEARED)
    ):
        return None
    if isinstance(following, Marker):
        separation = math.hypot(following.x - old.x, following.y - old.y)
        if following.metres is None and separation <= 120:
            return None
        if following.metres is not None and following.metres <= 6 and (
            abs(following.metres - old.metres) < 6 and separation <= 90
        ):
            # A small wobble around the old nearby portrait is not a handoff.
            # For an overlapping pin use next_sibling's original-marker guards.
            return None
    current = field.resource_row(guard)
    if not current or not field.same_resource_row(guard, expected, observed=current):
        return None
    name = next(
        (
            text
            for text in (expected[1], current[1])
            if text in catalogue_names(item) or item in SOURCE_OUTPUTS.get(text, ())
        ),
        None,
    )
    if not name and all(label.startswith(PREFIX) for label in (expected[1], current[1])):
        # An isolated earlier F and this item's inventory already proved the
        # printed source on this same game-day route. A glyph match alone
        # against a previously unseen source cannot name the material.
        route = field.gathering_routes.get(item)
        if route and route.day == field.db.day and any(
            icon == current[0] and same_caption(shape, current[1])
            for icon, shape in route.verified_visual_rows
        ):
            name = current[1]
    if not name or layout(field, guard, current) != tuple(slots):
        return None
    base = field.prompt_key_offset(guard)
    positions = tuple(base + i * 72 for i in range(-slots[0], slots[1] + 1))
    prior = LocalSibling(
        (current[0], name),
        caption_signature(guard, base),
        following,
        guard,
        positions,
        base,
        positions,
    )
    evidence = prior.after_pick(field, sprite)
    return evidence[1] if evidence else None
