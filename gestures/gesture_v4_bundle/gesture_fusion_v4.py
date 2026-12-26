"""MediaPipe, V3 ResNet and landmark SVM fusion for G2."""
import io
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps


def make_detector(asset):
    import mediapipe as mp
    from mediapipe.tasks import python
    from mediapipe.tasks.python import vision
    options = vision.HandLandmarkerOptions(
        base_options=python.BaseOptions(model_asset_path=str(asset)),
        running_mode=vision.RunningMode.IMAGE, num_hands=2,
        min_hand_detection_confidence=0.5)
    return vision.HandLandmarker.create_from_options(options)


def extract(im, detector):
    """Return a V3 style JPEG crop and invariant landmark features, or None."""
    import mediapipe as mp
    im = ImageOps.exif_transpose(im).convert("RGB")
    rgb = np.ascontiguousarray(np.asarray(im))
    result = detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
    if not result.hand_landmarks:
        return None
    h, w = rgb.shape[:2]
    hands = []
    for hand in result.hand_landmarks:
        pts = np.array([[p.x*w, p.y*h, p.z*w] for p in hand], dtype=np.float64)
        lo, hi = pts[:, :2].min(axis=0), pts[:, :2].max(axis=0)
        hands.append((float(np.prod(hi-lo)), pts, lo, hi))
    _, pts, lo, hi = max(hands, key=lambda item: item[0])
    side = float(max(hi-lo) * 1.5)
    if side < 12:
        return None
    cx, cy = (lo+hi)/2
    box = (max(0, int(cx-side/2)), max(0, int(cy-side/2)),
           min(w, int(cx+side/2)), min(h, int(cy+side/2)))
    if box[2] <= box[0] or box[3] <= box[1]:
        return None
    # V3 used JPEG quality 95 when storing the crop.
    buffer = io.BytesIO()
    im.crop(box).save(buffer, format="JPEG", quality=95)
    buffer.seek(0)
    with Image.open(buffer) as crop:
        crop = crop.convert("RGB").copy()
    return crop, landmark_features(pts)


def landmark_features(pts):
    pts = pts - pts[0]
    axis = pts[9, :2]
    scale = max(float(np.linalg.norm(axis)), 1e-6)
    ey = axis / scale
    ex = np.array([ey[1], -ey[0]])
    xy = np.column_stack((pts[:, :2] @ ex, pts[:, :2] @ ey)) / scale
    # Canonicalize handedness for the agreed static poses.
    if xy[5, 0] < xy[17, 0]:
        xy[:, 0] *= -1
    xyz = np.column_stack((xy, pts[:, 2]/scale))
    a, b = np.triu_indices(21, 1)
    distances = np.linalg.norm(xyz[a]-xyz[b], axis=1)
    return np.concatenate((xyz.ravel(), distances)).astype(np.float32)


def crop_tensor(crop):
    import torch
    im = ImageOps.pad(crop.convert("RGB"), (224, 224),
                      method=Image.Resampling.BILINEAR, color=(124,116,104))
    x = torch.from_numpy(np.array(im, dtype=np.float32)).permute(2, 0, 1)/255
    mean = torch.tensor([.485, .456, .406])[:, None, None]
    std = torch.tensor([.229, .224, .225])[:, None, None]
    return (x-mean)/std


def load_cnn(checkpoint, device):
    import torch
    from torch import nn
    from torchvision.models import resnet18
    ckpt = torch.load(checkpoint, map_location=device, weights_only=True)
    classes = ckpt["classes"]
    model = resnet18(weights=None)
    model.fc = nn.Sequential(nn.Dropout(.2), nn.Linear(model.fc.in_features, len(classes)))
    model.load_state_dict(ckpt["model"])
    return model.to(device).eval(), classes


def probabilities(scores, temperature=1.0):
    scores = np.asarray(scores, dtype=np.float64) / temperature
    scores = scores - scores.max(axis=-1, keepdims=True)
    e = np.exp(scores)
    return e / e.sum(axis=-1, keepdims=True)


def landmark_probabilities(svm, features):
    scores = svm.decision_function(np.atleast_2d(features))
    if scores.ndim == 1:
        raise ValueError("Expected a multiclass SVM")
    probs = probabilities(scores)
    ordered = np.zeros((len(probs), len(svm.classes_)))
    ordered[:, np.asarray(svm.classes_, dtype=int)] = probs
    return ordered


def predict(im, detector, model, svm, alpha, classes, device):
    """alpha is the landmark weight. No detected hand returns no_command."""
    import torch
    found = extract(im, detector)
    if found is None:
        return "no_command", 1.0
    crop, features = found
    with torch.inference_mode():
        logits = model(crop_tensor(crop)[None].to(device)).cpu().numpy()
    p = (1-alpha)*probabilities(logits)[0] + alpha*landmark_probabilities(svm, features)[0]
    i = int(p.argmax())
    return classes[i], float(p[i])
