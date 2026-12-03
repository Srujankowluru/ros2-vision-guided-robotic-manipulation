#!/usr/bin/env python3
"""Fine-tune a class-agnostic YOLO11n box detector (COCO-pretrained, models/yolo11n.pt) for the detector -> mask cascade.

    python scripts/train_object_detector.py --data data/seg_ocid_v1/data.yaml --epochs 12 --name ocid_det_v1
    python scripts/train_object_detector.py --data data/seg_synth_v1/data.yaml --epochs 30 --name cube_det_v1

It trains on the SAME images and splits as the segmenters (scripts/train_seg.py); Ultralytics derives each box from
the instance polygon. The detector therefore sees exactly what the segmenter saw and nothing more, so the cascade
comparison is not confounded by extra training data. Writes data/runs/det/<name>/, models/<name>.pt and
outputs/metrics/det_training_<name>.json. CPU training.
"""
import argparse
import json
import shutil
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', required=True)
    ap.add_argument('--epochs', type=int, default=12)
    ap.add_argument('--imgsz', type=int, default=640)
    ap.add_argument('--batch', type=int, default=16)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--workers', type=int, default=6)
    ap.add_argument('--name', required=True)
    ap.add_argument('--resume', action='store_true', help='continue an interrupted run from data/runs/det/<name>/weights/last.pt (same settings)')
    a = ap.parse_args()
    from ultralytics import YOLO
    if (REPO / 'models' / f'{a.name}.pt').exists() and not a.resume:
        raise SystemExit(f'models/{a.name}.pt exists; choose a new --name')
    t0 = time.time()
    # same augmentation policy as the segmenters
    aug = (dict(fliplr=0.5, flipud=0.0, hsv_h=0.015, hsv_s=0.5, hsv_v=0.4, mosaic=1.0) if 'ocid' in a.data
           else dict(fliplr=0.5, flipud=0.5, hsv_h=0.5, hsv_s=0.5, hsv_v=0.4, mosaic=0.5))
    if a.resume:
        # Ultralytics restores the optimiser, scheduler and epoch from last.pt and keeps the original arguments
        model = YOLO(str(REPO / 'data' / 'runs' / 'det' / a.name / 'weights' / 'last.pt'))
        model.train(resume=True)
    else:
        model = YOLO(str(REPO / 'models' / 'yolo11n.pt'))
        model.train(data=str(REPO / a.data), task='detect', epochs=a.epochs, imgsz=a.imgsz, batch=a.batch, device='cpu',
                    workers=a.workers, seed=a.seed, project=str(REPO / 'data' / 'runs' / 'det'), name=a.name, exist_ok=False,
                    patience=0, plots=False, verbose=False, **aug)
    best = REPO / 'data' / 'runs' / 'det' / a.name / 'weights' / 'best.pt'
    shutil.copy(best, REPO / 'models' / f'{a.name}.pt')
    m = YOLO(str(best)).val(data=str(REPO / a.data), imgsz=a.imgsz, device='cpu', verbose=False, plots=False,
                            project=str(REPO / 'data' / 'runs' / 'det'), name=f'{a.name}_val')
    out = {'name': a.name, 'task': 'detect (class-agnostic)', 'epochs': a.epochs, 'imgsz': a.imgsz, 'seed': a.seed,
           'train_seconds': round(time.time() - t0), 'val_box_map50_95': float(m.box.map), 'val_box_map50': float(m.box.map50),
           'val_precision': float(m.box.mp), 'val_recall': float(m.box.mr),
           'data': ('REAL OCID ARID20 val sequences' if 'ocid' in a.data else 'SYNTHETIC renders, in-domain validation'),
           'augmentation': aug}
    p = REPO / 'outputs' / 'metrics' / f'det_training_{a.name}.json'
    p.write_text(json.dumps(out, indent=2))
    print(out)


if __name__ == '__main__':
    main()
