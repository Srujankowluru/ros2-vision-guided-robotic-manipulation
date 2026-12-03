#!/usr/bin/env python3
"""YOLO-seg training set from the REAL OCID RGB-D dataset (RGB + instance labels), one class 'object'.

    python scripts/make_ocid_seg_dataset.py [--out data/seg_ocid_v1]

Source: ~/datasets/ocid/OCID-dataset (not part of this repository). Train/val come ONLY from ARID20 (table and floor
sequences; val = every 6th sequence so no sequence is split). ARID10 and YCB10 are never used for training: they
are the held-out test sets of evaluate_real_ocid.py, with different objects and clutter. Label convention
verified on sample frames: 0 background, 1 floor, 2 table, >= 3 objects.
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

OCID = Path.home() / 'datasets' / 'ocid' / 'OCID-dataset'
MIN_AREA = 150


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default='data/seg_ocid_v1')
    a = ap.parse_args()
    root = Path(__file__).resolve().parents[1] / a.out
    seqs = sorted(p.parent for p in (OCID / 'ARID20').rglob('rgb') if p.is_dir())
    info = {'source': str(OCID / 'ARID20'), 'sequences': len(seqs), 'train_images': 0, 'val_images': 0, 'instances': 0}
    for si, seq in enumerate(seqs):
        split = 'val' if si % 6 == 5 else 'train'
        (root / 'images' / split).mkdir(parents=True, exist_ok=True)
        (root / 'labels' / split).mkdir(parents=True, exist_ok=True)
        for f in sorted((seq / 'rgb').glob('*.png')):
            lab = cv2.imread(str(seq / 'label' / f.name), cv2.IMREAD_UNCHANGED)
            img = cv2.imread(str(f))
            h, w = lab.shape
            lines = []
            for k in np.unique(lab):
                if k < 3:
                    continue
                m = (lab == k).astype(np.uint8)
                if m.sum() < MIN_AREA:
                    continue
                cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                c = max(cs, key=cv2.contourArea)
                if len(c) < 3:
                    continue
                pts = (c.reshape(-1, 2) / [w, h]).clip(0, 1)
                lines.append('0 ' + ' '.join(f'{v:.5f}' for v in pts.ravel()))
            name = f'{seq.parent.parent.parent.name}_{seq.parent.parent.name}_{seq.parent.name}_{seq.name}_{f.stem}'.replace(' ', '_')
            cv2.imwrite(str(root / 'images' / split / f'{name}.jpg'), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
            (root / 'labels' / split / f'{name}.txt').write_text('\n'.join(lines))
            info[f'{split}_images'] += 1
            info['instances'] += len(lines)
    (root / 'data.yaml').write_text(f'path: {root.resolve()}\ntrain: images/train\nval: images/val\nnames:\n  0: object\n')
    (root / 'dataset_info.json').write_text(json.dumps(info, indent=2))
    print(info)


if __name__ == '__main__':
    main()
