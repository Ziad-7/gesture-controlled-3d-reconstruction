"""View commands shared by the keyboard, the toolbar and gesture recognition.

The gesture track (G1-G3) recognises six classes: rotate left, rotate right,
zoom in, zoom out, reset and "no command". Any producer can push them:

    bus.push(Command.ROTATE_LEFT, score=0.93)            # same process

or, from a separate webcam process, send one JSON message per prediction over
UDP to the viewer started with ``--listen 5005``:

    {"command": "rotate_left", "score": 0.93}

The viewer drains the bus once per frame, so producers never touch GUI state.
"""

from __future__ import annotations

import json
import queue
import socket
import threading
import time
from dataclasses import dataclass
from enum import Enum


class Command(str, Enum):
    ROTATE_LEFT = "rotate_left"
    ROTATE_RIGHT = "rotate_right"
    ZOOM_IN = "zoom_in"
    ZOOM_OUT = "zoom_out"
    RESET = "reset"
    NONE = "none"

    @property
    def label(self) -> str:
        return "no command" if self is Command.NONE else self.value.replace("_", " ")

    @classmethod
    def parse(cls, text: str) -> Command:
        key = text.strip().lower().replace(" ", "_").replace("-", "_")
        aliases = {"no_command": "none", "nothing": "none", "": "none"}
        return cls(aliases.get(key, key))


@dataclass
class CommandEvent:
    command: Command
    score: float | None
    source: str
    time: float


class CommandBus:
    """Thread-safe queue of view commands, plus the last event for the status pill."""

    def __init__(self, min_score: float = 0.0):
        self.min_score = min_score
        self._queue: queue.Queue[CommandEvent] = queue.Queue()
        self.last: CommandEvent | None = None

    def push(self, command: Command | str, score: float | None = None, source: str = "gesture") -> None:
        if isinstance(command, str):
            command = Command.parse(command)
        if score is not None and score < self.min_score:
            return
        self._queue.put(CommandEvent(command, score, source, time.time()))

    def drain(self) -> list[CommandEvent]:
        events = []
        while True:
            try:
                events.append(self._queue.get_nowait())
            except queue.Empty:
                break
        if events:
            self.last = events[-1]
        return [e for e in events if e.command is not Command.NONE]


def listen_udp(bus: CommandBus, port: int = 5005, host: str = "127.0.0.1") -> threading.Thread:
    """Feed the bus from JSON messages sent over UDP (for a separate gesture process)."""
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.bind((host, port))  # bind here so a port clash fails loudly at start-up

    def run():
        while True:
            data, _ = sock.recvfrom(4096)
            for line in data.decode("utf-8", "replace").splitlines():
                try:
                    msg = json.loads(line)
                    bus.push(msg["command"], msg.get("score"), source="gesture")
                except (ValueError, KeyError, TypeError):
                    continue

    thread = threading.Thread(target=run, name="gesture-udp", daemon=True)
    thread.start()
    return thread


def send_udp(command: Command | str, score: float | None = None, port: int = 5005, host: str = "127.0.0.1") -> None:
    """Helper for the gesture side: ``send_udp("zoom_in", 0.88)``."""
    cmd = command.value if isinstance(command, Command) else command
    payload = json.dumps({"command": cmd, "score": score}).encode("utf-8")
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
        sock.sendto(payload, (host, port))
