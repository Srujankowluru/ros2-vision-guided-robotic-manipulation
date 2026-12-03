#!/usr/bin/env python3
"""Fine-tune the COCO-pretrained YOLO11n on the simulated cube dataset.

This is transfer learning from pretrained weights (not training from scratch):
a few dozen epochs on ~240 rendered images, which runs on CPU.

    python scripts/train_detector.py --epochs 30            # CPU
    python scripts/train_detector.py --epochs 30 --device 0 # CUDA GPU (needs a CUDA torch build)

Outputs
    models/pick_place_yolo11n.pt               best weights (git-ignored)
    outputs/metrics/detector_training.json     final validation metrics + settings
    data/runs/                                 Ultralytics run directory (git-ignored)
"""
import argparse
import json
import shutil
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--data', default=str(REPO / 'data/pick_place_yolo/dataset.yaml'))
    ap.add_argument('--weights', default=str(REPO / 'models/yolo11n.pt'))
    ap.add_argument('--epochs', type=int, default=30)
    ap.add_argument('--imgsz', type=int, default=640)
    ap.add_argument('--batch', type=int, default=16)
    ap.add_argument('--device', default='cpu')
    ap.add_argument('--workers', type=int, default=4)
    args = ap.parse_args()

    from ultralytics import YOLO

    model = YOLO(args.weights)
    t0 = time.time()
    model.train(
        data=args.data, epochs=args.epochs, imgsz=args.imgsz, batch=args.batch,
        device=args.device, workers=args.workers, project=str(REPO / 'data/runs'),
        name='pick_place', exist_ok=True, seed=0, deterministic=True, plots=True, verbose=False,
        patience=15,
        # colour is the class identity: keep hue augmentation tiny
        hsv_h=0.005, hsv_s=0.3, hsv_v=0.3, degrees=0.0, fliplr=0.5, mosaic=1.0,
    )
    train_time = time.time() - t0

    best = REPO / 'data/runs/pick_place/weights/best.pt'
    dst = REPO / 'models/pick_place_yolo11n.pt'
    shutil.copy(best, dst)

    metrics = YOLO(str(dst)).val(data=args.data, imgsz=args.imgsz, device=args.device,
                                 split='val', plots=False, verbose=False,
                                 project=str(REPO / 'data/runs'), name='pick_place_val',
                                 exist_ok=True)
    names = metrics.names
    per_class = {names[int(c)]: {'mAP50_95': float(metrics.box.maps[int(c)])}
                 for c in metrics.box.ap_class_index}
    summary = {
        'base_weights': Path(args.weights).name,
        'epochs': args.epochs, 'imgsz': args.imgsz, 'device': args.device,
        'train_time_s': round(train_time, 1),
        'val_precision': float(metrics.box.mp), 'val_recall': float(metrics.box.mr),
        'val_mAP50': float(metrics.box.map50), 'val_mAP50_95': float(metrics.box.map),
        'per_class': per_class,
        'note': 'Validation images are held-out renders from the same Gazebo scene; '
                'performance on real camera images is not measured.',
    }
    out = REPO / 'outputs/metrics/detector_training.json'
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
