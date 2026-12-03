#!/usr/bin/env python3
"""Run YOLO detection on images and save annotated results.

Default (no --images): builds outputs/figures/detection_examples.png with
  * the COCO-pretrained YOLO11n on Ultralytics' bundled street image (common objects),
  * the COCO-pretrained YOLO11n on a simulated work-cell image (it has no cube class),
  * the fine-tuned YOLO11n on held-out simulated work-cell images.

Custom images:
    python scripts/run_detection.py --images path/to/img.png dir/ --weights models/yolo11n.pt
Per-image detections (label, confidence, box) go to outputs/metrics/detection_examples.json.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / 'robot_ws/src/vision_manipulation'))
from vision_manipulation.detection import YoloDetector, draw_detections  # noqa: E402

COCO = REPO / 'models/yolo11n.pt'
TUNED = REPO / 'models/pick_place_yolo11n.pt'
VAL = REPO / 'data/pick_place_yolo/images/val'


def collect(paths):
    out = []
    for p in map(Path, paths):
        out += sorted(x for x in p.iterdir() if x.suffix.lower() in ('.png', '.jpg', '.jpeg')) \
            if p.is_dir() else [p]
    return out


def run(detector, image_path):
    img = cv2.imread(str(image_path))
    if img is None:
        raise FileNotFoundError(image_path)
    t0 = time.perf_counter()
    dets = detector.detect(img)
    ms = 1000 * (time.perf_counter() - t0)
    return img, dets, ms


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--images', nargs='*', help='image files or directories')
    ap.add_argument('--weights', default=None)
    ap.add_argument('--conf', type=float, default=0.4)
    ap.add_argument('--device', default='cpu')
    ap.add_argument('--figure', default=str(REPO / 'outputs/figures/detection_examples.png'))
    ap.add_argument('--metrics', default=str(REPO / 'outputs/metrics/detection_examples.json'))
    args = ap.parse_args()

    panels = []        # (title, annotated_bgr)
    records = []
    if args.images:
        det = YoloDetector(args.weights or (TUNED if TUNED.exists() else COCO), args.conf, device=args.device)
        jobs = [(det, p, Path(det.weights).name) for p in collect(args.images)]
    else:
        import ultralytics
        coco = YoloDetector(COCO, args.conf, device=args.device)
        jobs = [(coco, Path(ultralytics.__file__).parent / 'assets' / 'bus.jpg', 'COCO-pretrained YOLO11n')]
        val_images = sorted(VAL.glob('*.png')) if VAL.exists() else []
        if val_images:
            jobs.append((coco, val_images[0], 'COCO-pretrained YOLO11n (no cube class)'))
        if TUNED.exists():
            tuned = YoloDetector(TUNED, args.conf, device=args.device)
            jobs += [(tuned, p, 'fine-tuned YOLO11n (held-out sim image)') for p in val_images[:4]]
        else:
            print('note: models/pick_place_yolo11n.pt not found - run scripts/train_detector.py')

    for detector, path, title in jobs:
        img, dets, ms = run(detector, path)
        rel = Path(path).relative_to(REPO) if Path(path).is_relative_to(REPO) else Path(path)
        records.append({'image': str(rel),
                        'weights': Path(detector.weights).name, 'inference_ms': round(ms, 1),
                        'detections': [{**d.to_dict(), 'confidence': round(d.confidence, 4)} for d in dets]})
        summary = ', '.join(f'{d.label} {d.confidence:.2f}' for d in dets) or 'no detections'
        print(f'{Path(path).name} [{Path(detector.weights).name}] {ms:.0f} ms: {summary}')
        panels.append((f'{title}\n{len(dets)} detections', draw_detections(img, dets)))

    Path(args.metrics).parent.mkdir(parents=True, exist_ok=True)
    Path(args.metrics).write_text(json.dumps({'confidence_threshold': args.conf, 'device': args.device,
                                              'results': records}, indent=2))
    cols = min(3, len(panels))
    rows = (len(panels) + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(5.2 * cols, 4.2 * rows), squeeze=False)
    for ax in axes.ravel():
        ax.axis('off')
    for ax, (title, im) in zip(axes.ravel(), panels):
        ax.imshow(cv2.cvtColor(im, cv2.COLOR_BGR2RGB))
        ax.set_title(title, fontsize=9)
    fig.suptitle('YOLO detection examples (boxes, class labels, confidence scores)', fontsize=11)
    fig.tight_layout()
    Path(args.figure).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.figure, dpi=110)
    print(f'saved {args.figure}')


if __name__ == '__main__':
    main()
