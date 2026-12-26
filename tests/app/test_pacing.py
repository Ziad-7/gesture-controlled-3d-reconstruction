"""Tests for the frame pacing rule (no window is opened)."""

import pytest

from app.pacing import ACTIVE_S, IDLE_AFTER_S, IDLE_S, frame_sleep


def test_active_frames_are_not_held_back_at_60_hz():
    assert frame_sleep(now=10.0, last_frame=10.0 - 1 / 60, last_active=10.0) == 0.0


def test_active_loop_without_vsync_is_capped():
    assert frame_sleep(now=10.0, last_frame=9.998, last_active=10.0) == pytest.approx(ACTIVE_S - 0.002)


def test_slows_down_only_after_the_idle_delay():
    last_frame = 10.0 - 1 / 60
    assert frame_sleep(10.0, last_frame, last_active=10.0 - IDLE_AFTER_S + 0.01) == 0.0
    assert frame_sleep(10.0, last_frame, last_active=10.0 - IDLE_AFTER_S) == pytest.approx(IDLE_S - 1 / 60)


def test_first_input_after_idle_is_drawn_at_once():
    assert frame_sleep(now=10.0, last_frame=10.0 - IDLE_S, last_active=10.0) == 0.0


def test_sleep_is_never_negative_or_longer_than_one_frame():
    assert frame_sleep(now=10.0, last_frame=2.0, last_active=0.0) == 0.0  # after a slow load
    assert frame_sleep(now=10.0, last_frame=11.0, last_active=0.0) == IDLE_S
