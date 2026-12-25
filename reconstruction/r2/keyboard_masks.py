"""Approximate, hand-traced silhouettes for the eleven R1 keyboard photographs."""

from pathlib import Path
import cv2
import numpy as np

# Vertices measured on upright 240 x 320 previews. Exclude the cast shadows.
OUTLINES = [
    [(93, 134), (143, 135), (214, 252), (211, 266), (97, 271)],
    [(29, 228), (136, 117), (185, 133), (183, 151), (130, 290), (29, 238)],
    [(6, 187), (176, 123), (219, 156), (220, 166), (52, 276)],
    [(9, 204), (38, 152), (214, 161), (236, 218), (234, 225), (12, 212)],
    [(5, 194), (42, 151), (210, 173), (217, 239), (8, 202)],
    [(22, 180), (60, 148), (209, 189), (184, 257), (24, 187)],
    [(45, 168), (90, 147), (197, 217), (195, 228), (133, 273)],
    [(70, 129), (116, 113), (192, 226), (191, 234), (97, 268)],
    [(84, 272), (112, 171), (151, 166), (171, 276), (86, 282)],
    [(42, 223), (149, 120), (199, 122), (199, 133), (131, 263), (44, 232)],
    [(18, 229), (161, 139), (212, 153), (211, 167), (82, 291)],
]


def main():
    folder = Path("data/objects/keyboard/masks")
    folder.mkdir(exist_ok=True)
    for i, outline in enumerate(OUTLINES, 1):
        target = folder / f"{i}.png"
        if target.exists():
            raise FileExistsError(target)
        mask = np.zeros((4000, 3000), np.uint8)
        cv2.fillPoly(mask, [np.rint(np.array(outline) * 12.5).astype(np.int32)], 255)
        if not cv2.imwrite(str(target), mask):
            raise OSError(target)


if __name__ == "__main__":
    main()
