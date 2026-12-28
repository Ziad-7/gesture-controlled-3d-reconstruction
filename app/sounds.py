"""Small local effects. Audio is optional and never blocks the drawing loop."""

from pathlib import Path
import sys

SOUNDS = Path(__file__).with_name("assets") / "sounds"


class Effects:
    def __init__(self):
        self.muted = False
        self.active = False

    def toggle(self):
        self.stop()
        self.muted = not self.muted

    def play(self, name):
        if self.muted:
            return
        path = SOUNDS / (name + ".wav")
        try:
            if sys.platform == "win32":
                import winsound

                winsound.PlaySound(str(path), winsound.SND_FILENAME | winsound.SND_ASYNC | winsound.SND_NODEFAULT)
            else:
                import sounddevice
                from scipy.io import wavfile

                rate, data = wavfile.read(path)
                sounddevice.play(data, rate, blocking=False)
            self.active = True
        except (ImportError, OSError, RuntimeError, ValueError):
            self.active = False

    def stop(self):
        if not self.active:
            return
        self.active = False
        try:
            if sys.platform == "win32":
                import winsound

                winsound.PlaySound(None, 0)
            else:
                import sounddevice

                sounddevice.stop()
        except (ImportError, OSError, RuntimeError):
            pass
