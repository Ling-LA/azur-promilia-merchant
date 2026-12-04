import unittest
from pathlib import Path
from unittest.mock import Mock

import numpy as np
from PIL import Image, ImageDraw, ImageOps

from merchant.obstacle_vision import obstacle_ahead, stairs_on_heading
from merchant.field import Field, Marker
from merchant.window import StopRequested


def replay(index):
    # Each tile retains only the scene around the path. Menu, minimap, player
    # identifier and bottom HUD are outside the archived crop.
    path = Path(__file__).parent / "fixtures" / "obstacle_corridors.webp"
    frames = []
    with Image.open(path) as tiles:
        width, height = 259, 214
        for col in (0, 1):
            box = (col * width, index * height, (col + 1) * width, (index + 1) * height)
            frame = Image.new("RGB", (480, 270))
            frame.paste(tiles.crop(box), (112, 20))
            frames.append(frame)
    return frames


def straight_path():
    rgb = np.empty((270, 480, 3), np.int16)
    rgb[:74] = [107, 166, 220]
    rgb[74:112] = [75, 91, 62]
    rgb[112:] = [109, 106, 83]
    noise = np.random.default_rng(73).integers(-10, 11, size=(270, 480, 1))
    return Image.fromarray((rgb + noise).astype(np.uint8))


class ObstacleVisionTests(unittest.TestCase):
    def test_day_and_night_stair_treads_belong_to_the_same_receding_curb(self):
        frames = []
        with Image.open(Path(__file__).parent / "fixtures/mounted-stair-treads.webp") as tiles:
            for i in range(3):
                frame = Image.new("L", (640, 360))
                frame.paste(tiles.crop((0, i * 224, 387, (i + 1) * 224)), (230, 109))
                frames.append(frame)
        day, night1, night2 = frames
        self.assertTrue(stairs_on_heading(night1, night2, (1387, 507)))
        self.assertTrue(stairs_on_heading(day, night2, (1387, 507)))
        self.assertFalse(stairs_on_heading(day, night2, (1700, 507)))
        self.assertFalse(stairs_on_heading(day, replay(4)[0], (1387, 507)))

    def test_flat_wall_vines_rims_wings_and_ordinary_corridors_do_not_qualify_as_stairs(self):
        for index in range(6):
            self.assertFalse(stairs_on_heading(*replay(index), (1387, 507)))
        fixtures = Path(__file__).parent / "fixtures"
        for name, position, tile_width in [
            ("flight-vines-and-rock.webp", (112, 20), 259),
            ("flight-wing-wall.webp", (112, 20), 259),
            ("flight-rock-rim.webp", (78, 24), None),
            ("flight-low-rock-wall.webp", (110, 24), None),
        ]:
            with Image.open(fixtures / name) as tiles:
                width = tile_width or tiles.width
                for left in range(0, tiles.width, width):
                    view = Image.new("RGB", (480, 270))
                    view.paste(tiles.crop((left, 0, left + width, tiles.height)), position)
                    self.assertFalse(stairs_on_heading(view, view, (1387, 507)), (name, left))
        # Evenly spaced horizontal wall courses alone give no stair perspective.
        wall = Image.new("L", (640, 360), 95)
        draw = ImageDraw.Draw(wall)
        for y in range(125, 335, 12):
            draw.line((280, y, 595, y), fill=185, width=2)
        draw.line((395, 135, 593, 327), fill=210, width=2)
        self.assertFalse(stairs_on_heading(wall, wall, (1387, 507)))

    def test_recorded_corridors_drive_the_expected_movement(self):
        # Coordinates of the resource badges in the archived gameplay crops,
        # expressed in the reference resolution used by Field.marker().
        cases = (
            (0, Marker(1350, 278, 341), False, "A"),
            (1, Marker(1306, 278, 334), False, "W"),
            (4, Marker(1350, 800, 92), True, "SPACE"),
            (5, Marker(1360, 1237, 54), False, "D"),
        )
        for row, marker, flight, expected in cases:
            with self.subTest(corridor=row):
                before, after = replay(row)
                nav = Mock()
                nav.wait.side_effect = [
                    (before, "world"), (before, "world"), (after, "world"),
                    StopRequested("回放结束"),
                ]
                field = Field(nav, Mock(), Mock())
                field.marker = Mock(return_value=marker)
                field.takeoff = Mock(return_value=flight)
                field.flying = Mock(return_value=flight)
                field.combat.poll = Mock(return_value=False)
                with self.assertRaisesRegex(StopRequested, "回放结束"):
                    field.approach("月麻", object(), flight=flight)
                self.assertEqual(
                    [call.args[0] for call in nav.g.hold.call_args_list],
                    ["W", "W", expected],
                )

    def test_recorded_stone_wall_leaves_room_on_the_left(self):
        result = obstacle_ahead(*replay(0))
        self.assertTrue(result.blocked)
        self.assertEqual(result.side, "left")

    def test_recorded_tree_has_a_right_hand_route(self):
        result = obstacle_ahead(*replay(5))
        self.assertTrue(result.blocked)
        self.assertEqual(result.side, "right")

    def test_open_ground_and_nearby_companion(self):
        for row in (1, 2):
            with self.subTest(row=row):
                self.assertFalse(obstacle_ahead(*replay(row)).blocked)

    def test_flight_over_a_field_with_wings_in_view(self):
        self.assertFalse(obstacle_ahead(*replay(3), flight=True).blocked)

    def test_vines_in_front_of_the_22m_rock_face_and_an_open_canopy(self):
        frames = []
        with Image.open(Path(__file__).parent / "fixtures/flight-vines-and-rock.webp") as tiles:
            for x in range(0, tiles.width, 259):
                frame = Image.new("RGB", (480, 270))
                frame.paste(tiles.crop((x, 0, x + 259, 214)), (112, 20))
                frames.append(frame)
        wall, canopy_before, canopy_after, approach, stalled = frames
        for view, x in ((wall, 1333), (ImageOps.mirror(wall), 1227)):
            result = obstacle_ahead(view, view, target=(x, 763), flight=True)
            self.assertEqual(result.reason, "藤蔓遮挡的连续岩面")
            self.assertTrue(result.blocked)
            self.assertIsNone(result.side)
        self.assertFalse(obstacle_ahead(canopy_before, canopy_after, flight=True).blocked)
        self.assertFalse(obstacle_ahead(canopy_before, wall, target=(1333, 763), flight=True).blocked)
        live = obstacle_ahead(approach, stalled, target=(1327, 765), flight=True)
        self.assertEqual(live.reason, "藤蔓遮挡的连续岩面")
        self.assertIsNone(live.side)

    def test_user_59m_cliff_has_a_persistent_exit_beyond_the_wings(self):
        frame = Image.new("RGB", (480, 270))
        with Image.open(Path(__file__).parent / "fixtures/flight-rock-rim.webp") as rim:
            frame.paste(rim, (78, 24))
        for view, side in ((frame, "right"), (ImageOps.mirror(frame), "left")):
            with self.subTest(side=side):
                self.assertEqual(obstacle_ahead(view, view, target=(1307, 670), flight=True).side, side)
                self.assertFalse(obstacle_ahead(replay(3)[0], view, flight=True).blocked)
        # A change confined to the moving wing cannot create a new exit.
        changed = frame.copy()
        changed.paste(replay(3)[1].crop((168, 40, 299, 105)), (168, 40))
        self.assertEqual(obstacle_ahead(frame, changed, flight=True).side, "right")

    def test_flight_between_tree_and_wall_has_no_confirmed_side(self):
        result = obstacle_ahead(*replay(4), flight=True)
        self.assertTrue(result.blocked)
        self.assertIsNone(result.side)

    def test_recorded_103m_stall_with_a_wing_across_the_rock_face(self):
        frames = []
        with Image.open(Path(__file__).parent / "fixtures/flight-wing-wall.webp") as pair:
            for x in (0, 259):
                frame = Image.new("RGB", (480, 270))
                frame.paste(pair.crop((x, 0, x + 259, 214)), (112, 20))
                frames.append(frame)
        marker = Marker(1205, 599, 103)
        view = obstacle_ahead(*frames, flight=True, target=(marker.x, marker.y))
        self.assertTrue(view.blocked)
        self.assertIsNone(view.side)
        for previous, expected in ((103, "SPACE"), (108, "W")):
            with self.subTest(previous=previous):
                nav = Mock()
                nav.wait.side_effect = [(frames[0], "world"), (frames[0], "world"),
                                        (frames[1], "world"), StopRequested("回放结束")]
                field = Field(nav, Mock(), Mock())
                field.marker = Mock(side_effect=[Marker(1205, 599, previous)] * 2 + [marker])
                field.takeoff = Mock(return_value=True)
                field.flying = Mock(return_value=True)
                field.combat.poll = Mock(return_value=False)
                with self.assertRaisesRegex(StopRequested, "回放结束"):
                    field.approach("月麻", object(), flight=True)
                self.assertEqual([c.args[0] for c in nav.g.hold.call_args_list],
                                 ["W", "W", expected])

    def test_user_eleven_metre_low_wall_in_flight_requires_matching_rim_in_both_frames(self):
        frame = Image.new("RGB", (480, 270))
        with Image.open(Path(__file__).parent / "fixtures/flight-low-rock-wall.webp") as crop:
            frame.paste(crop, (110, 24))
        for view in (frame, ImageOps.mirror(frame)):
            result = obstacle_ahead(view, view, target=(1205, 800), flight=True)
            self.assertTrue(result.blocked)
            self.assertEqual(result.reason, "前方低矮岩壁")
            self.assertIsNone(result.side)
        self.assertFalse(obstacle_ahead(replay(3)[0], frame, flight=True).blocked)
        horizon = Image.new("RGB", (480, 270), (120, 176, 214))
        ImageDraw.Draw(horizon).rectangle((0, 103, 479, 269), fill=(62, 67, 73))
        self.assertFalse(obstacle_ahead(horizon, horizon, flight=True).blocked)

    def test_flight_goes_toward_clear_side_in_both_directions(self):
        frame = straight_path()
        ImageDraw.Draw(frame).rectangle((246, 0, 480, 269), fill=(138, 144, 153))
        for screenshot, direction in (
            (frame, "left"),
            (ImageOps.mirror(frame), "right"),
        ):
            with self.subTest(direction=direction):
                self.assertEqual(
                    obstacle_ahead(screenshot, screenshot, flight=True).side, direction
                )

    def test_open_doorway_between_pillars(self):
        scene = straight_path()
        draw = ImageDraw.Draw(scene)
        for x in (208, 263):
            draw.rectangle((x, 31, x + 7, 171), fill=(35, 34, 55))
        self.assertFalse(obstacle_ahead(scene, scene).blocked)

    def test_irregular_rock_must_persist_in_front_of_the_character(self):
        clear = straight_path()
        rock = clear.copy()
        outline = [
            (180, 147),
            (185, 99),
            (199, 73),
            (221, 58),
            (242, 51),
            (273, 72),
            (283, 142),
            (254, 171),
            (196, 162),
        ]
        ImageDraw.Draw(rock).polygon(outline, fill=(70, 80, 94))
        self.assertFalse(obstacle_ahead(clear, rock).blocked)
        self.assertEqual(obstacle_ahead(rock, rock).side, "right")

    def test_blank_frames_and_camera_cut(self):
        for flight in (False, True):
            for color in ("black", "gray", "white"):
                frame = Image.new("RGB", (960, 540), color)
                self.assertFalse(obstacle_ahead(frame, frame, flight=flight).blocked)
        self.assertFalse(obstacle_ahead(replay(1)[0], replay(0)[1]).blocked)

    def test_excludes_the_avatar_hud_and_marked_target(self):
        scene = straight_path()
        draw = ImageDraw.Draw(scene)
        draw.rectangle((225, 110, 256, 218), fill=(230, 205, 57))
        draw.rectangle((15, 30, 75, 130), fill=(230, 205, 57))
        draw.rectangle((228, 74, 246, 124), fill=(17, 36, 67))
        target = (236 * 2560 / 480, 91 * 1440 / 270)
        self.assertTrue(obstacle_ahead(scene, scene).blocked)
        self.assertFalse(obstacle_ahead(scene, scene, target=target).blocked)


if __name__ == "__main__":
    unittest.main()
