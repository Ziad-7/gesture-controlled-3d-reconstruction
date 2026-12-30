"""The portraits are standalone 3D assets, independent of personal photo folders."""

import numpy as np
import pytest

from app.team import (
    INTRO_END, MEMBERS, MIN_SPEED, RADIUS, REVEAL, STEP, TeamGallery,
    entrance_position, reveal_amount, ring_transform,
)


@pytest.mark.parametrize("name", MEMBERS)
def test_team_mesh(name, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    mesh = TeamGallery.load(name)
    assert mesh.colors.shape == mesh.vertices.shape
    assert 0 <= mesh.colors.min() <= mesh.colors.max() <= 1
    assert np.isfinite(mesh.vertices).all()
    assert len(mesh.faces) and mesh.faces.min() >= 0 and mesh.faces.max() < len(mesh.vertices)
    extents = np.ptp(mesh.vertices, axis=0)
    assert (extents > 0).all()
    # The five final busts have a shared chest crop and stand upright on Z.
    assert 3.2 < extents[2] < 3.8
    assert extents[2] > extents[1]
    assert 0.8 < extents[2] / extents[0] < 1.3
    assert np.isclose(mesh.vertices[:, 2].min(), 0)
    assert np.ptp(mesh.colors, axis=0).min() > 0


def test_ring_keeps_all_members_upright_and_wraps():
    for i in range(len(MEMBERS)):
        front = ring_transform(i, i)
        assert np.allclose(front[:3, 3], (0, -RADIUS, 0))
        assert np.allclose(ring_transform(i, i + len(MEMBERS)), front)
        mid = ring_transform(i, 0.67)
        assert np.isclose(np.linalg.norm(mid[:3, 3]), RADIUS)
        assert np.allclose(mid[:3, 2], (0, 0, 1))
        assert np.allclose(mid[:3, :3].T @ mid[:3, :3], np.eye(3))


def test_manual_focus_takes_short_route_and_pauses_the_ring():
    gallery = TeamGallery()
    gallery.position = gallery.destination = len(MEMBERS) - 1
    gallery.focus(0)
    assert not gallery.playing
    assert gallery.destination == len(MEMBERS)
    gallery.focus(len(MEMBERS) - 1)
    assert gallery.destination == len(MEMBERS) - 1


def test_each_portrait_fades_in_once_and_is_solid_at_the_front():
    for i in range(len(MEMBERS)):
        start = i * STEP
        assert reveal_amount(i, start) == 0
        assert reveal_amount(i, start + REVEAL / 2) == pytest.approx(0.5)
        assert reveal_amount(i, start + REVEAL) == pytest.approx(1)
        assert entrance_position(start + REVEAL) == pytest.approx(i)
        assert reveal_amount(i, INTRO_END) == pytest.approx(1)


def test_turntable_slows_at_each_member_without_stopping():
    speed = np.diff([entrance_position(t) for t in np.linspace(0, INTRO_END, 1001)]) * 1000 / INTRO_END
    assert min(speed) == pytest.approx(MIN_SPEED, abs=0.002)
    assert max(speed) > 3 * min(speed)
    assert speed[-1] == pytest.approx(MIN_SPEED, abs=0.002)


def test_pause_freezes_both_clocks():
    gallery = TeamGallery()
    gallery.advance(0.85)
    gallery.toggle()
    before = gallery.elapsed, gallery.position
    gallery.advance(0.25)
    assert (gallery.elapsed, gallery.position) == before
    gallery.toggle()
    gallery.advance(0.05)
    assert gallery.position > before[1]
    gallery.advance(INTRO_END)
    assert gallery.position == len(MEMBERS) - 1
    gallery.advance(0.1)
    assert gallery.position > len(MEMBERS) - 1
    gallery.toggle()
    stopped = gallery.position
    gallery.advance(3)
    assert gallery.position == stopped
    gallery.toggle()
    gallery.advance(0.05)
    assert gallery.position > stopped


def test_inspect_ends_reveal_and_returns_to_selected_member():
    gallery = TeamGallery()
    gallery.select(3)
    assert gallery.index == 3 and not gallery.playing
    gallery.select(None)
    gallery.advance(0.1)
    assert gallery.position == 3 and gallery.elapsed == INTRO_END
