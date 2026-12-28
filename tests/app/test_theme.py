"""Tests for the text and layout scale (no window is opened)."""

import argparse
from dataclasses import fields

import pytest

from app.__main__ import parse_scale
from app.theme import THEME


def test_scale_applies_to_every_size_and_nothing_else():
    big = THEME.scaled(1.5)
    assert big.scale == 1.5
    for f in fields(THEME):
        before, after = getattr(THEME, f.name), getattr(big, f.name)
        if f.name == "scale":
            continue
        if isinstance(before, float):
            assert after == pytest.approx(1.5 * before, abs=0.5) and after == int(after), f.name
        else:
            assert after == before, f.name


def test_scale_one_changes_nothing():
    assert THEME.scaled(1.0) == THEME


def test_px_gives_whole_pixels_and_keeps_thin_lines():
    assert THEME.px(7) == 7
    assert THEME.scaled(1.5).px(10) == 15
    assert THEME.scaled(0.8).px(1) == 1
    assert THEME.scaled(2.0).px(0) == 0


@pytest.mark.parametrize("text", ["0.8", "1", "1.25", "2.0"])
def test_scale_option_accepts_the_range(text):
    assert parse_scale(text) == float(text)


@pytest.mark.parametrize("text", ["0.79", "2.1", "-1", "nan", "inf", "big"])
def test_scale_option_rejects_the_rest(text):
    with pytest.raises(argparse.ArgumentTypeError):
        parse_scale(text)


def test_theme_preference_round_trip(tmp_path, monkeypatch):
    from app.theme import THEMES, preference_file, preferred_theme, remember_theme

    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    assert preferred_theme() == THEME
    for theme in THEMES.values():
        remember_theme(theme.scaled(1.5))
        assert preferred_theme() == theme
    remember_theme(THEME)
    assert preferred_theme() == THEME
    preference_file().write_bytes(b"unknown")
    assert preferred_theme() == THEME
    preference_file().write_bytes(b"\xff")
    assert preferred_theme() == THEME
