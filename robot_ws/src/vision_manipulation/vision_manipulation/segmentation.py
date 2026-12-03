"""Object masks: the interface, a depth-and-table heuristic, and an optional learned model.

`MaskProvider.masks(rgb, depth, detections)` returns one boolean (H, W) mask per detection, or None where it could
not produce one. Three providers:

* `GroundTruthMask` (tests and the synthetic evaluation only): masks supplied by the caller.
* `DepthTableMask`: a classical heuristic. Inside the detection box it keeps the pixels whose 3D point lies above
  the support plane and joins the pixel nearest the box centre. It uses no learning and no colour, it needs a
  valid support-plane height, and it fails where the object is flush with the table or where another object's
  pixels touch it (two touching cubes merge into one mask). It is the stand-in used when no segmentation weights
  exist.
* `YoloSegMask`: an Ultralytics `-seg` model (synthetic `models/cube_seg_v1.pt`, real OCID `models/ocid_seg_v1.pt`,
  or COCO zero-shot). Given external detections it returns, per detection, the predicted instance whose box matches
  it (`assign_instances`), so it can sit behind a separate detector (`detection.BoxDetector`).

A mask is a claim about which pixels belong to the object; `mask_quality` reports numbers a caller can gate on.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import cv2
import numpy as np

from .detection import Detection
from .geometry import CameraIntrinsics, apply_transform, deproject


class MaskProvider(Protocol):
    def masks(self, rgb: np.ndarray | None, depth_m: np.ndarray, detections: list[Detection]) -> list[np.ndarray | None]:
        ...


@dataclass
class GroundTruthMask:
    """Return caller-supplied masks. Used where the mask is the independent variable of an experiment."""
    given: list

    def masks(self, rgb, depth_m, detections):
        return list(self.given)


@dataclass
class DepthTableMask:
    intr: CameraIntrinsics
    T_robot_camera: np.ndarray
    support_z: float = 0.0
    margin_m: float = 0.008
    box_pad_px: int = 4
    min_pixels: int = 12

    def masks(self, rgb, depth_m, detections):
        h, w = depth_m.shape
        # Height of every pixel's 3D point above the support plane. Computed once per image.
        vs, us = np.mgrid[0:h, 0:w]
        ok = np.isfinite(depth_m)
        pts = deproject(us[ok], vs[ok], depth_m[ok], self.intr)
        z = np.full((h, w), np.nan, np.float32)
        z[ok] = apply_transform(self.T_robot_camera, pts)[:, 2]
        above = np.isfinite(z) & (z > self.support_z + self.margin_m)
        out = []
        for det in detections:
            x1, y1 = max(int(np.floor(det.x1)) - self.box_pad_px, 0), max(int(np.floor(det.y1)) - self.box_pad_px, 0)
            x2, y2 = min(int(np.ceil(det.x2)) + self.box_pad_px, w), min(int(np.ceil(det.y2)) + self.box_pad_px, h)
            if x2 <= x1 or y2 <= y1:
                out.append(None)
                continue
            roi = above[y1:y2, x1:x2].astype(np.uint8)
            n, lab = cv2.connectedComponents(roi, connectivity=8)
            if n <= 1:
                out.append(None)
                continue
            cu, cv_ = int(np.clip(det.center[0] - x1, 0, x2 - x1 - 1)), int(np.clip(det.center[1] - y1, 0, y2 - y1 - 1))
            k = lab[cv_, cu]
            if k == 0:  # the centre pixel is not foreground (e.g. a hole): take the largest component
                k = 1 + int(np.argmax(np.bincount(lab[lab > 0])[1:]))
            m = np.zeros((h, w), bool)
            m[y1:y2, x1:x2] = lab == k
            out.append(m if m.sum() >= self.min_pixels else None)
        return out


class YoloSegMask:
    """Ultralytics segmentation model as a mask provider. `masks` matches model instances to given boxes by box IoU;
    `predict` returns the model's own boxes and masks. Weights: `models/yolo11n-seg.pt` is the COCO-pretrained model
    (zero-shot, class-agnostic use); a cube-specific one is trained by `scripts/train_seg.py`.

    `rgb` is RGB channel order. Ultralytics treats a numpy image as BGR (that is what it trained on, reading files
    with OpenCV), so it is flipped here. Results produced before this flip existed (perception_v2 `v2b`, real_ocid `v1`)
    fed RGB unflipped, i.e. with red and blue swapped."""

    def __init__(self, weights: str, conf: float = 0.5, device: str = 'cpu'):
        from ultralytics import YOLO  # noqa: PLC0415 - optional heavy import
        self.model, self.conf, self.device = YOLO(weights), conf, device

    def predict(self, rgb, shape):
        """The model's own instances as (box, mask) pairs, masks resized to `shape` = (H, W). No external boxes."""
        bgr = np.ascontiguousarray(rgb[..., ::-1])
        res = self.model.predict(bgr, conf=self.conf, device=self.device, verbose=False)[0]
        if res.masks is None:
            return []
        h, w = shape
        out = []
        for m, b, c in zip(res.masks.data.cpu().numpy(), res.boxes.xyxy.cpu().numpy(), res.boxes.conf.cpu().numpy()):
            mm = cv2.resize(m.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST).astype(bool)
            out.append((Detection('red_cube', float(c), *[float(v) for v in b]), mm))
        return out

    def masks(self, rgb, depth_m, detections):
        return assign_instances(detections, self.predict(rgb, depth_m.shape))


def box_iou(a: Detection, b: Detection) -> float:
    ix = max(0.0, min(a.x2, b.x2) - max(a.x1, b.x1)) * max(0.0, min(a.y2, b.y2) - max(a.y1, b.y1))
    return ix / max((a.x2 - a.x1) * (a.y2 - a.y1) + (b.x2 - b.x1) * (b.y2 - b.y1) - ix, 1e-9)


def assign_instances(detections: list[Detection], instances: list, min_iou: float = 0.3) -> list[np.ndarray | None]:
    """For each external detection, the mask of the instance whose own box overlaps it most (box IoU > min_iou).

    `instances` are (Detection, mask) pairs from a segmenter. This is how a box-free instance segmenter is put behind
    a separate detector: the detector decides which objects exist, the segmenter only supplies their pixels. An instance
    may serve two detections (duplicate boxes); a detection with no overlapping instance gets None."""
    out = []
    for det in detections:
        best, best_iou = None, min_iou
        for box, m in instances:
            iou = box_iou(det, box)
            if iou > best_iou:
                best, best_iou = m, iou
        out.append(best)
    return out


def mask_quality(mask: np.ndarray, others: list[np.ndarray] | None = None, depth_clean: np.ndarray | None = None) -> dict:
    """Numbers a caller can gate on: pixels, whether the mask touches the image border, contact with other masks."""
    area = int(mask.sum())
    ys, xs = np.nonzero(mask)
    h, w = mask.shape
    touches = bool(area and (xs.min() == 0 or ys.min() == 0 or xs.max() == w - 1 or ys.max() == h - 1))
    contact = 0
    if others and area:
        ring = cv2.dilate(mask.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool) & ~mask
        contact = int(sum(int((ring & o).sum()) for o in others if o is not None))
    q = {'area_px': area, 'touches_border': touches, 'contact_px_with_other_masks': contact}
    if depth_clean is not None and area:
        q['valid_depth_fraction'] = float(np.isfinite(depth_clean[mask]).mean())
    return q
