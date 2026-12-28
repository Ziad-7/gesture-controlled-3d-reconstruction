"""Exercise the animation without a camera, GL context or reconstruction."""

import numpy as np
import pytest

from app.gesture_control import POSES
from app.orbit_demo import ACTIONS, CUTS, RIG, OrbitDemo, chapter, hand_motion, project


def test_interactive_loop_and_paused_seeking():
    demo = OrbitDemo()
    seen = set()
    for frame in range(round(CUTS[-1] * 30) + 2):
        demo.tick(frame / 30)
        seen.add(chapter(demo.position))
    assert seen == set(range(4))
    assert demo.position == pytest.approx(1 / 30)
    demo.paused = True
    for i in range(4):
        demo.seek(i)
        position = demo.position
        demo.tick(30 + i)
        assert demo.position == position and chapter(position) == i


def test_pose_sequence_and_projection():
    assert set(RIG) == set(POSES)
    for i, action in enumerate(ACTIONS):
        assert RIG[action].shape == (21, 2)
        assert hand_motion(CUTS[3] + i * 2.6 + 1)[0] == action
    endpoints = [hand_motion(9 + (i + 0.95) * 2.6)[2:] for i in range(5)]
    assert endpoints[0][0] > 0 > endpoints[2][0]
    assert endpoints[1][1] > 1 > endpoints[3][1]
    assert endpoints[-1] == pytest.approx((0, 1))
    assert np.allclose(project(np.eye(3), 1.7, 0.5).T @ project(np.eye(3), 1.7, 0.5), np.eye(3))
