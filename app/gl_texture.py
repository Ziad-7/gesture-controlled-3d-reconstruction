"""A small RGB or RGBA texture that ImGui can draw.

Polyscope has no call for a 2D image inside an ImGui panel, so this uses the
OpenGL 1.1 functions every driver exports. Call it only from the draw callback,
where Polyscope's OpenGL context is current.
"""

from __future__ import annotations

import ctypes
import ctypes.util
import sys

import numpy as np

TEXTURE_2D, BINDING_2D = 0x0DE1, 0x8069
RGB, RGB8, UNSIGNED_BYTE = 0x1907, 0x8051, 0x1401
RGBA, RGBA8 = 0x1908, 0x8058
MAG_FILTER, MIN_FILTER, WRAP_S, WRAP_T = 0x2800, 0x2801, 0x2802, 0x2803
LINEAR, CLAMP_TO_EDGE = 0x2601, 0x812F
UNPACK_ALIGNMENT = 0x0CF5


def _library():
    if sys.platform == "win32":
        return ctypes.WinDLL("opengl32")
    return ctypes.CDLL(ctypes.util.find_library("GL") or ctypes.util.find_library("OpenGL"))


class Texture:
    def __init__(self):
        self.gl = _library()
        self.id = 0
        self.shape: tuple[int, ...] | None = None

    def update(self, image: np.ndarray) -> int:
        """Upload an RGB or transparent RGBA uint8 image and return the texture id."""
        gl = self.gl
        image = np.ascontiguousarray(image, dtype=np.uint8)
        if image.ndim != 3 or image.shape[2] not in (3, 4):
            raise ValueError("Expected RGB or RGBA pixels")
        fmt, storage = (RGBA, RGBA8) if image.shape[2] == 4 else (RGB, RGB8)
        h, w = image.shape[:2]
        previous, alignment = ctypes.c_int(0), ctypes.c_int(4)
        gl.glGetIntegerv(BINDING_2D, ctypes.byref(previous))
        gl.glGetIntegerv(UNPACK_ALIGNMENT, ctypes.byref(alignment))
        if not self.id:
            name = ctypes.c_uint(0)
            gl.glGenTextures(1, ctypes.byref(name))
            self.id = name.value
        gl.glBindTexture(TEXTURE_2D, self.id)
        gl.glPixelStorei(UNPACK_ALIGNMENT, 1)
        data = image.ctypes.data_as(ctypes.c_void_p)
        if image.shape != self.shape:
            for key, value in (
                (MAG_FILTER, LINEAR),
                (MIN_FILTER, LINEAR),
                (WRAP_S, CLAMP_TO_EDGE),
                (WRAP_T, CLAMP_TO_EDGE),
            ):
                gl.glTexParameteri(TEXTURE_2D, key, value)
            gl.glTexImage2D(TEXTURE_2D, 0, storage, w, h, 0, fmt, UNSIGNED_BYTE, data)
            self.shape = image.shape
        else:
            gl.glTexSubImage2D(TEXTURE_2D, 0, 0, 0, w, h, fmt, UNSIGNED_BYTE, data)
        gl.glPixelStorei(UNPACK_ALIGNMENT, alignment.value)  # leave Polyscope's state as it was
        gl.glBindTexture(TEXTURE_2D, previous.value)
        return self.id
