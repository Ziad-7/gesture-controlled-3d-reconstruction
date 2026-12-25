"""Optional local U2NetP inference for custom objects. Inspect masks before export."""

import argparse
from pathlib import Path
import cv2
import numpy as np


def propose(net, photo):
    image = cv2.imread(str(photo), cv2.IMREAD_REDUCED_COLOR_4)
    if image is None:
        raise ValueError(f"Unreadable image: {photo}")
    rgb = cv2.resize(image, (320, 320))[:, :, ::-1].astype("f") / 255
    normalized = (rgb - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225]
    net.setInput(normalized.transpose(2, 0, 1)[None].astype("f"))
    probability = net.forward(net.getUnconnectedOutLayersNames())[0].squeeze()
    h, w = cv2.imread(str(photo), cv2.IMREAD_GRAYSCALE).shape
    return (cv2.resize(probability, (w, h)) > 0.5).astype("uint8") * 255


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("model", type=Path, help="Local u2netp.onnx")
    args = parser.parse_args()
    net = cv2.dnn.readNetFromONNX(str(args.model))
    folder = args.folder / "masks"
    folder.mkdir(exist_ok=True)
    for photo in sorted(args.folder.iterdir()):
        if photo.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
            continue
        target = folder / (photo.stem + ".png")
        if target.exists():
            continue
        if not cv2.imwrite(str(target), propose(net, photo)):
            raise OSError(target)


if __name__ == "__main__":
    main()
