"""Run the trained gesture bundle on a webcam with OpenCV."""
import argparse
import json
from collections import deque, Counter
from pathlib import Path

import cv2
import joblib
import torch
from PIL import Image
import gesture_fusion_v4 as g


class StableCommands:
    def __init__(self, window=5, votes=4):
        self.recent = deque(maxlen=window)
        self.votes = votes

    def update(self, label):
        if label == "no_command":
            self.recent.clear()
            return "no_command"
        self.recent.append(label)
        winner, count = Counter(self.recent).most_common(1)[0]
        return winner if count >= self.votes else "no_command"


class GestureRecognizer:
    def __init__(self, bundle):
        root = Path(bundle)
        self.config = json.loads((root / "config.json").read_text(encoding="utf-8"))
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model, self.classes = g.load_cnn(root / self.config["checkpoint"], self.device) \
            if "checkpoint" in self.config else g.load_cnn(root / "best_resnet18_crop_v3.pt", self.device)
        if self.classes != self.config["classes"]:
            raise ValueError("Checkpoint and configuration class orders differ")
        self.detector = g.make_detector(root / "hand_landmarker.task")
        self.alpha = float(self.config.get("landmark_weight", 0))
        self.svm = joblib.load(root / "landmark_svm.joblib") if self.alpha else None

    def predict(self, bgr_frame):
        import numpy as np
        im = Image.fromarray(cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB))
        if self.svm is not None:
            return g.predict(im, self.detector, self.model, self.svm,
                             self.alpha, self.classes, self.device)
        found = g.extract(im, self.detector)
        if found is None:
            return "no_command", 1.0
        crop, _ = found
        with torch.inference_mode():
            logits = self.model(g.crop_tensor(crop)[None].to(self.device)).cpu().numpy()
        p = g.probabilities(logits)[0]
        i = int(np.argmax(p))
        return self.classes[i], float(p[i])

    def close(self):
        self.detector.close()


def main():
    parser = argparse.ArgumentParser()
    here = Path(__file__).resolve().parent
    default_bundle = here / "gesture_v4_bundle"
    if not default_bundle.is_dir():
        default_bundle = here / "V4_results" / "gesture_v4_bundle"
    parser.add_argument("--bundle", default=str(default_bundle))
    parser.add_argument("--camera", type=int, default=0)
    args = parser.parse_args()
    recognizer = GestureRecognizer(args.bundle)
    camera = cv2.VideoCapture(args.camera)
    if not camera.isOpened():
        recognizer.close()
        raise RuntimeError("Could not open the webcam")
    stable_commands = StableCommands()
    try:
        while True:
            ok, frame = camera.read()
            if not ok:
                break
            label, score = recognizer.predict(frame)
            stable = stable_commands.update(label)
            cv2.putText(frame, f"{stable} | {label} {score:.2f}", (15, 35),
                        cv2.FONT_HERSHEY_SIMPLEX, .75, (0, 255, 0), 2)
            cv2.imshow("Gesture recognition - Q to quit", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        camera.release()
        recognizer.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
