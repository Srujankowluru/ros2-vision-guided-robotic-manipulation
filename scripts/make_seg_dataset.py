#!/usr/bin/env python3
"""Render a SYNTHETIC instance-segmentation dataset (YOLO-seg format) from the ray-cast scenes.

    python scripts/make_seg_dataset.py [--train 900] [--val 150] [--out data/seg_synth_v1]

One class ('cube': cubes and the tall occluder box). Labels are the VISIBLE part of each object (largest contour),
so occluded objects get partial masks. Train and val scenes use disjoint seed ranges from the benchmark seeds
(evaluate_perception_v2.py uses seeds 0-9). Photometric level is 'std'; the 'shift' level is only used at test time.
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / 'robot_ws' / 'src' / 'vision_manipulation'))
sys.path.insert(0, str(REPO / 'tests'))
from synthetic import workcell_camera  # noqa: E402

from vision_manipulation import evaluation_v2 as V  # noqa: E402
from vision_manipulation.evaluation import NOISE_LEVELS  # noqa: E402


def write_split(root: Path, split: str, n: int, seed0: int, intr, T):
    (root / 'images' / split).mkdir(parents=True, exist_ok=True)
    (root / 'labels' / split).mkdir(parents=True, exist_ok=True)
    n_inst = 0
    for i in range(n):
        rng = np.random.default_rng(seed0 + i)
        kind = V.KINDS[i % len(V.KINDS)]
        objs = V.sample_scene_v2(rng, kind)
        fr = V.render_scene(intr, T, objs, NOISE_LEVELS['ideal'], rng, 'std')
        h, w = fr.rgb.shape[:2]
        lines = []
        for j in range(len(objs)):
            m = fr.mask(j).astype(np.uint8)
            if m.sum() < 30:
                continue
            cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            c = max(cs, key=cv2.contourArea)
            if len(c) < 3:
                continue
            pts = (c.reshape(-1, 2) / [w, h]).clip(0, 1)
            lines.append('0 ' + ' '.join(f'{v:.5f}' for v in pts.ravel()))
            n_inst += 1
        name = f'{split}_{i:05d}'
        cv2.imwrite(str(root / 'images' / split / f'{name}.png'), fr.rgb[:, :, ::-1])
        (root / 'labels' / split / f'{name}.txt').write_text('\n'.join(lines))
    return n_inst


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--train', type=int, default=900)
    ap.add_argument('--val', type=int, default=150)
    ap.add_argument('--out', default='data/seg_synth_v1')
    a = ap.parse_args()
    root = (REPO / a.out).resolve()
    intr, T = workcell_camera()
    info = {'train_images': a.train, 'val_images': a.val, 'train_seed0': 100000, 'val_seed0': 200000,
            'kinds': V.KINDS, 'note': 'SYNTHETIC renders; one class; visible-part labels'}
    info['train_instances'] = write_split(root, 'train', a.train, 100000, intr, T)
    info['val_instances'] = write_split(root, 'val', a.val, 200000, intr, T)
    (root / 'data.yaml').write_text(f'path: {root}\ntrain: images/train\nval: images/val\nnames:\n  0: cube\n')
    (root / 'dataset_info.json').write_text(json.dumps(info, indent=2))
    print(info)


if __name__ == '__main__':
    main()
