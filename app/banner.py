"""What the large hand-control banner shows, and for how long. No GUI code; the time is an argument."""

from __future__ import annotations

from dataclasses import dataclass, replace

from .gesture_control import POSES, HandMessage

FADE_S = 0.3
COMMAND_HOLD_S = 0.7  # after release, before the fade: gone after 1 s
WARN_HOLD_S = 0.2  # bridges single camera frames without a pose
RESET_HOLD_S = 1.7  # with the fade, 2 s
ACTIONS = {action for _, action in POSES.values()}
SHORTER = {"Move your whole hand into view": "Show your whole hand"}  # too long for large text


@dataclass(frozen=True)
class Banner:
    title: str
    tone: str  # "good": happening now (or reset just done), "warn": not yet, "idle": over, fading out
    progress: float
    alpha: float = 1.0


class BannerTimer:
    """Turns the current hand message into the banner to draw, or None."""

    def __init__(self):
        self.clear()

    def clear(self) -> None:
        self._last: Banner | None = None  # last command or warning shown
        self._last_time = 0.0
        self._reset_time: float | None = None

    def view_reset(self, now: float) -> None:
        """Call when the viewer has reset the view."""
        self._reset_time, self._last = now, None

    def update(self, message: HandMessage | None, active: bool, now: float) -> Banner | None:
        """``message`` is None without a hand. ``active``: the viewer is moving right now."""
        if message is not None and active:
            self._reset_time = None
            return self._show(Banner(message.title, "good", 1.0), now)
        if self._reset_time is not None:
            alpha = _alpha(now - self._reset_time, RESET_HOLD_S)
            if alpha > 0:
                return Banner("View reset", "good", 1.0, alpha)
            self._reset_time = None
        if message is not None and message.tone == "warn":
            # while confirming, the title names a command that is not running yet, so show the note
            title = message.note if message.title in ACTIONS else SHORTER.get(message.title, message.title)
            return self._show(Banner(title, "warn", message.progress), now)
        if self._last is None:
            return None
        hold = COMMAND_HOLD_S if self._last.tone == "good" else WARN_HOLD_S
        alpha = _alpha(now - self._last_time, hold)
        if alpha <= 0:
            self._last = None
            return None
        return replace(self._last, tone="idle", progress=0.0, alpha=alpha)

    def _show(self, banner: Banner, now: float) -> Banner:
        self._last, self._last_time = banner, now
        return banner


def _alpha(age: float, hold: float) -> float:
    """1 during the hold, then down to 0 within the fade."""
    return min(1.0, max(0.0, (hold + FADE_S - age) / FADE_S))
