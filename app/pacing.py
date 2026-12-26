"""How long the viewer sleeps between frames. No GUI code, so it can be tested without a window."""

ACTIVE_S = 0.008  # vsync sets the active rate; this only caps it when vsync does not hold the loop back
IDLE_S = 0.040  # about 25 fps; at 50 ms, input after a pause took over 60 ms to show
IDLE_AFTER_S = 1.0


def frame_sleep(now: float, last_frame: float, last_active: float) -> float:
    """Seconds to sleep at the end of a frame.

    ``last_frame`` is when the previous frame finished and ``last_active`` when something last moved.
    A frame that saw input has ``last_active == now``, so it is never held back by the idle rate.
    """
    interval = ACTIVE_S if now - last_active < IDLE_AFTER_S else IDLE_S
    return max(0.0, min(interval, last_frame + interval - now))
