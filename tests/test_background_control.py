import unittest
from unittest.mock import Mock, patch

from merchant.background import BackgroundGame
from merchant.background_display import GameAudio
from merchant.window import Stopped


class BackgroundControlTests(unittest.TestCase):
    def test_world_without_keyboard_response_stops_after_one_key(self):
        game, nav = Mock(), Mock()
        nav.scene.return_value = "world"
        with patch("merchant.background.time.monotonic", side_effect=[0, 8]):
            with self.assertRaisesRegex(Stopped, "未响应后台"):
                BackgroundGame.verify_world_controls(game, nav)
        game.hold.assert_called_once_with("M", 0.12)
        game.click.assert_not_called()

    def test_opens_map_then_returns_to_world(self):
        game, nav = Mock(), Mock()
        nav.scene.side_effect = ["world", "map", "world"]
        BackgroundGame.verify_world_controls(game, nav)
        self.assertEqual([c.args[0] for c in game.hold.call_args_list], ["M", "ESC"])

    def test_each_audio_session_restores_its_own_mute(self):
        from pycaw import pycaw

        audio = GameAudio(42)
        active, muted, other = Mock(), Mock(), Mock()
        for session, pid, key, state in (
            (active, 42, "a", 0),
            (muted, 42, "b", 1),
            (other, 55, "c", 0),
        ):
            session.ProcessId, session.InstanceIdentifier = pid, key
            session.SimpleAudioVolume.GetMute.return_value = state
        device = Mock()
        device.AudioSessionManager.GetSessionEnumerator.return_value.GetCount.return_value = 3
        with (
            patch.object(pycaw.AudioUtilities, "GetAllDevices", return_value=[device]),
            patch.object(pycaw, "AudioSession", side_effect=[active, muted, other] * 2),
        ):
            audio.mute()
            audio.mute()
            audio.restore()
        self.assertEqual(
            [c.args[0] for c in active.SimpleAudioVolume.SetMute.call_args_list], [1, 0]
        )
        muted.SimpleAudioVolume.SetMute.assert_called_once_with(1, None)
        other.SimpleAudioVolume.SetMute.assert_not_called()
