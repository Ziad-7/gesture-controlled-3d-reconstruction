import unittest
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np

from gestures.static import IDLE, Gate, Recognizer, classify, faces_camera


def hand(extended, thumb=False, pinch=False):
    """Idealized skeleton. Finger numbers start at zero for the index."""
    p = np.zeros((21, 3))
    for i, x in enumerate((-.45, 0., .29, .5)):
        base = 5 + 4*i
        p[base:base+4, 0] = x
        p[base:base+4, 1] = [1, 1.35, 1.6, 1.8] if i in extended else [1, 1.2, .96, .76]
    p[4] = p[8] if pinch else (-1.4, 1, 0) if thumb else (-.15, .85, 0)
    return p


class StaticTests(unittest.TestCase):
    def test_facing_for_both_hands_and_tilt(self):
        for side, sign in (("Right", 1), ("Left", -1)):
            p = hand(range(4), thumb=True) * [sign, 1, 1]
            self.assertTrue(faces_camera(p, side, .95))
            self.assertFalse(faces_camera(p * [-1, 1, 1], side, .95))
            self.assertFalse(faces_camera(p, side, .55))
            for degrees, expected in [(30, True), (65, False), (90, False)]:
                angle = np.radians(degrees)
                tilted = p.copy()
                tilted[:, 0] = p[:, 0] * np.cos(angle)
                tilted[:, 2] = p[:, 0] * np.sin(angle)
                self.assertEqual(faces_camera(tilted, side, .98), expected)
        self.assertFalse(faces_camera(np.zeros((21, 3)), "Right", .99))

    def test_turning_away_stops_zoom_and_requires_a_fresh_hold(self):
        frame = np.zeros((100, 100, 3), np.uint8)
        for points, cmd in [(hand([]), "zoom_out"), (hand(range(4), thumb=True), "zoom_in")]:
            rec = Recognizer.__new__(Recognizer)
            rec.mp, rec.detector, rec.gate, rec.timestamp = Mock(), Mock(), Gate(), -1
            side = SimpleNamespace(category_name="Left", score=.98)
            def landmarks(p):
                return [SimpleNamespace(x=x, y=y, z=z) for x, y, z in p]
            out = rec.detector.detect_for_video.return_value
            out.handedness = [[side]]
            def process(t, direction):
                world = points * [direction, -1, 1]
                out.hand_world_landmarks = [landmarks(world)]
                out.hand_landmarks = [landmarks(world * .2 + [.5, .75, 0])]
                return rec.process(frame, time_s=t)
            self.assertEqual(process(0., 1).command, IDLE)
            self.assertEqual(process(.29, 1).command, cmd)
            blocked = process(.30, -1)
            self.assertEqual((blocked.pose, blocked.command, blocked.progress), (IDLE, IDLE, 0.))
            self.assertTrue(blocked.turn_hand)
            self.assertEqual(process(.55, -1).command, IDLE)
            self.assertEqual(process(.60, 1).command, IDLE)
            self.assertEqual(process(.89, 1).command, cmd)

    def test_classes_across_scales_and_positions(self):
        poses = {"three": hand([0, 1, 2]), "three2": hand([0, 1], thumb=True),
                 "open_palm": hand(range(4), thumb=True), "fist": hand([]),
                 "ok": hand([1, 2, 3], pinch=True)}
        for pose, points in poses.items():
            for size in (.03, 1, 150):
                for reflected in (1, -1):
                    sample = points[:, [1, 0, 2]] * [size, size*reflected, size] + [117, 18, -4]
                    self.assertEqual(classify(sample)[0], pose)

    def test_unknown_and_invalid(self):
        for sample in (hand([0, 1]), hand([3]), hand([0]), hand(range(4)), hand([], thumb=True),
                       np.zeros((21, 3)), np.full((21, 3), np.nan)):
            self.assertEqual(classify(sample)[0], IDLE)

    def test_visible_pinch_with_uncertain_depth(self):
        p = hand(range(4), thumb=True)
        p[8, 1] = 1.71  # slightly bent index, with noisy 3D thumb position
        xy = p[:, :2].copy()
        xy[4] = xy[8] + [.1, 0]
        for scale in (30, 110):
            self.assertEqual(classify(p, xy * scale)[0], "ok")
        apart = xy.copy()
        apart[4] = apart[8] + [.25, 0]
        self.assertNotEqual(classify(p, apart)[0], "ok")
        p[8, 1] = 1.9
        self.assertEqual(classify(p, xy)[0], "open_palm")

    def test_motion_starts_only_after_confirmation_and_stops_immediately(self):
        for pose, expected, delay in (("three2", "rotate_left", .16), ("ok", "rotate_right", .16),
                                      ("open_palm", "zoom_in", .28), ("fist", "zoom_out", .28)):
            gate = Gate()
            self.assertEqual(gate.update(pose, 0)[0], IDLE)
            self.assertEqual(gate.update(pose, delay-.01)[0], IDLE)
            self.assertEqual(gate.update(pose, delay, 12), (expected, 1., delay*1000+12))
            self.assertEqual(gate.update(pose, delay+.04)[0], expected)
            self.assertEqual(gate.update(IDLE, delay+.05)[0], IDLE)

    def test_zoom_after_rotation_requires_deliberate_hold(self):
        gate = Gate()
        gate.update("three2", 0.)
        self.assertEqual(gate.update("three2", .18)[0], "rotate_left")
        for now in (.2, .4, .6, .8, .94):
            self.assertEqual(gate.update("fist", now)[0], IDLE)
        self.assertEqual(gate.update("fist", .96)[0], "zoom_out")

    def test_release_before_zoom_uses_normal_delay(self):
        gate = Gate()
        gate.update("ok", 0.)
        gate.update("ok", .18)
        gate.update(IDLE, .35)
        gate.update("open_palm", .50)
        self.assertEqual(gate.update("open_palm", .79)[0], "zoom_in")

    def test_gap_or_pose_change_restarts_confirmation(self):
        gate = Gate()
        for pose, now in (("three2", 0), ("three2", .5), ("fist", .6), ("three2", .7)):
            self.assertEqual(gate.update(pose, now)[0], IDLE)

    def test_reset_once_until_release(self):
        gate = Gate()
        commands = [gate.update("three" if i != 10 else IDLE, i/10)[0] for i in range(24)]
        self.assertEqual(commands.count("reset"), 1)
        self.assertEqual(commands[8], "reset")
        self.assertEqual(gate.update("three", 3.)[0], IDLE)
        self.assertTrue(gate.reset_locked)
        for i in range(31, 37):
            gate.update(IDLE, i/10)
        commands = [gate.update("three", i/10)[0] for i in range(37, 49)]
        self.assertEqual(commands.count("reset"), 1)
