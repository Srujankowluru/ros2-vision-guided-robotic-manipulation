"""YOLO object detection wrapper (Ultralytics), independent of ROS."""
from __future__ import annotations

import os
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np

# Repository root: robot_ws/src/vision_manipulation/vision_manipulation/detection.py -> 4 levels up.
# When installed by colcon this path does not exist, so callers should pass absolute paths
# or set VISION_MANIPULATION_ROOT.
_SOURCE_ROOT = Path(__file__).resolve().parents[4]


def repo_root() -> Path:
    env = os.environ.get('VISION_MANIPULATION_ROOT')
    return Path(env) if env else _SOURCE_ROOT


def default_model_path() -> Path:
    """Fine-tuned pick-and-place weights if present, else the COCO-pretrained YOLO11n."""
    models = repo_root() / 'models'
    tuned = models / 'pick_place_yolo11n.pt'
    return tuned if tuned.exists() else models / 'yolo11n.pt'


@dataclass
class Detection:
    label: str
    confidence: float
    x1: float
    y1: float
    x2: float
    y2: float
    class_id: int = -1

    @property
    def center(self):
        return (0.5 * (self.x1 + self.x2), 0.5 * (self.y1 + self.y2))

    @property
    def width(self) -> float:
        return self.x2 - self.x1

    @property
    def height(self) -> float:
        return self.y2 - self.y1

    def to_dict(self):
        return asdict(self)


def validate_detection(det: Detection, image_width: int, image_height: int,
                       min_confidence: float = 0.0, min_size_px: float = 1.0):
    """Reject malformed detections before they reach localization. Returns (ok, reason)."""
    vals = (det.x1, det.y1, det.x2, det.y2, det.confidence)
    if not all(np.isfinite(v) for v in vals):
        return False, 'non-finite values'
    if det.confidence < min_confidence:
        return False, f'confidence {det.confidence:.2f} < {min_confidence:.2f}'
    if det.x2 <= det.x1 or det.y2 <= det.y1:
        return False, 'degenerate box'
    if det.width < min_size_px or det.height < min_size_px:
        return False, f'box smaller than {min_size_px} px'
    if det.x2 <= 0 or det.y2 <= 0 or det.x1 >= image_width or det.y1 >= image_height:
        return False, 'box outside image'
    return True, 'ok'


class YoloDetector:
    """Thin wrapper around an Ultralytics YOLO model.

    ``weights`` may be a ``.pt`` path. If the file does not exist and its name is
    an official Ultralytics asset (e.g. ``yolo11n.pt``), Ultralytics downloads it
    to that location (~5.4 MB).
    """

    def __init__(self, weights=None, confidence: float = 0.25, iou: float = 0.45,
                 image_size: int = 640, device: str = 'cpu'):
        from ultralytics import YOLO  # imported lazily: heavy and optional for tests

        self.weights = Path(weights) if weights else default_model_path()
        self.weights.parent.mkdir(parents=True, exist_ok=True)
        self.model = YOLO(str(self.weights))
        self.confidence = confidence
        self.iou = iou
        self.image_size = image_size
        self.device = device
        self.class_names = dict(self.model.names)

    def detect(self, image_bgr: np.ndarray):
        if image_bgr is None or image_bgr.ndim != 3 or image_bgr.shape[2] != 3:
            raise ValueError('expected an HxWx3 BGR image')
        result = self.model.predict(image_bgr, conf=self.confidence, iou=self.iou,
                                    imgsz=self.image_size, device=self.device, verbose=False)[0]
        dets = []
        boxes = result.boxes
        if boxes is None:
            return dets
        xyxy = boxes.xyxy.cpu().numpy()
        conf = boxes.conf.cpu().numpy()
        cls = boxes.cls.cpu().numpy().astype(int)
        for (x1, y1, x2, y2), c, k in zip(xyxy, conf, cls):
            dets.append(Detection(label=self.class_names.get(int(k), str(k)), confidence=float(c),
                                  x1=float(x1), y1=float(y1), x2=float(x2), y2=float(y2),
                                  class_id=int(k)))
        return dets


_PALETTE = {
    'red_cube': (40, 40, 230),
    'green_cube': (40, 180, 40),
    'blue_cube': (230, 90, 30),
}


def draw_detections(image_bgr: np.ndarray, detections, thickness: int = 2) -> np.ndarray:
    """Return a copy of the image with boxes, labels and confidence scores."""
    out = image_bgr.copy()
    for d in detections:
        color = _PALETTE.get(d.label, (0, 220, 255))
        p1, p2 = (int(round(d.x1)), int(round(d.y1))), (int(round(d.x2)), int(round(d.y2)))
        cv2.rectangle(out, p1, p2, color, thickness)
        text = f'{d.label} {d.confidence:.2f}'
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
        ty = max(p1[1] - 4, th + 2)
        cv2.rectangle(out, (p1[0], ty - th - 3), (p1[0] + tw + 2, ty + 2), color, -1)
        cv2.putText(out, text, (p1[0] + 1, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                    (255, 255, 255), 1, cv2.LINE_AA)
    return out
