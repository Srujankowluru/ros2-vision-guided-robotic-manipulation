#!/usr/bin/env python3
"""Fine-tune YOLO11n-seg (COCO-pretrained, models/yolo11n-seg.pt) on the synthetic cube dataset.

    python scripts/train_seg.py [--data data/seg_synth_v1/data.yaml] [--epochs 30] [--name cube_seg_v1]

Writes ultralytics logs to data/runs/seg/<name>/ and copies the best weights to models/<name>.pt.
CPU training (the project .venv has a CPU-only torch).
"""
import argparse
import json
import shutil
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', default='data/seg_synth_v1/data.yaml')
    ap.add_argument('--epochs', type=int, default=30)
    ap.add_argument('--imgsz', type=int, default=640)
    ap.add_argument('--batch', type=int, default=16)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--name', default='cube_seg_v1')
    a = ap.parse_args()
    from ultralytics import YOLO
    t0 = time.time()
    model = YOLO(str(REPO / 'models' / 'yolo11n-seg.pt'))
    # synthetic renders: flips and strong hue shifts are harmless; real photos (path contains 'ocid'): keep them mild
    aug = (dict(fliplr=0.5, flipud=0.0, hsv_h=0.015, hsv_s=0.5, hsv_v=0.4, mosaic=1.0) if 'ocid' in a.data
           else dict(fliplr=0.5, flipud=0.5, hsv_h=0.5, hsv_s=0.5, hsv_v=0.4, mosaic=0.5))
    model.train(data=str(REPO / a.data), epochs=a.epochs, imgsz=a.imgsz, batch=a.batch, device='cpu', workers=8,
                seed=a.seed, project=str(REPO / 'data' / 'runs' / 'seg'), name=a.name, exist_ok=False, patience=0,
                plots=False, verbose=False, **aug)
    best = REPO / 'data' / 'runs' / 'seg' / a.name / 'weights' / 'best.pt'
    shutil.copy(best, REPO / 'models' / f'{a.name}.pt')
    m = YOLO(str(best)).val(data=str(REPO / a.data), imgsz=a.imgsz, device='cpu', verbose=False, plots=False)
    out = {'name': a.name, 'epochs': a.epochs, 'imgsz': a.imgsz, 'seed': a.seed, 'train_seconds': round(time.time() - t0),
           'val_box_map50_95': float(m.box.map), 'val_mask_map50_95': float(m.seg.map), 'val_mask_map50': float(m.seg.map50),
           'data': ('REAL OCID ARID20 val sequences' if 'ocid' in a.data else 'SYNTHETIC renders, in-domain validation'), 'augmentation': aug}
    p = REPO / 'outputs' / 'metrics' / f'seg_training_{a.name}.json'
    p.write_text(json.dumps(out, indent=2))
    print(out)


if __name__ == '__main__':
    main()
