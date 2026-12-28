"""Play the studio opening in the existing GL window, timed to the source clip."""

from pathlib import Path
import time

import polyscope.imgui as ui

from .gl_texture import Texture

CLIP = Path(__file__).with_name("assets") / "dust_v2_pure_minimal.mp4"


class Opening:
    def __init__(self):
        self.capture = None
        self.texture = None
        self.started = None

    def begin(self):
        import cv2

        self.close()
        video = cv2.VideoCapture(str(CLIP))
        self.fps = video.get(cv2.CAP_PROP_FPS)
        self.count = int(video.get(cv2.CAP_PROP_FRAME_COUNT))
        if not video.isOpened() or self.fps <= 0 or self.count <= 0:
            video.release()
            return
        self.capture = video
        self.frame = -1
        self.started = None

    def close(self):
        if self.capture is not None:
            self.capture.release()
            self.capture = None

    def advance(self, now):
        import cv2

        if self.started is None:
            self.started = now
        target = int((now - self.started) * self.fps)
        if target >= self.count:
            self.close()
            return False
        if target > self.frame:
            # Skip uploads when the display is slower than the video.
            while self.frame < target:
                if not self.capture.grab():
                    self.close()
                    return False
                self.frame += 1
            ok, bgr = self.capture.retrieve()
            if not ok:
                self.close()
                return False
            if self.texture is None:
                self.texture = Texture()
            self.texture.update(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        return True

    def draw(self, c, width, height):
        now = time.monotonic()
        c.dl.AddRectFilled((0, 0), (width, height), c.ink("#0A090C"))
        if ui.IsKeyPressed(ui.ImGuiKey_Escape, False):
            self.close()
            c.effects.stop()
            return False
        first = self.started is None
        if not self.advance(now):
            c.effects.stop()
            return False
        if first:
            c.effects.play("dust")
        h, w = self.texture.shape[:2]
        scale = min(width / w, height / h)
        x, y = (width - w * scale) / 2, (height - h * scale) / 2
        c.dl.AddImage(ui.ImTextureRef(self.texture.id), (x, y), (width - x, height - y))
        return True
