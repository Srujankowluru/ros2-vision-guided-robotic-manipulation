"""Summarise segmenter validation metrics across training seeds 0/1/2."""
import json, statistics as st
from pathlib import Path
REPO = Path(__file__).resolve().parents[1]
OUT = REPO / 'outputs' / 'metrics' / 'seg_multiseed_v1.json'

def load(name):
    return json.loads((REPO / 'outputs' / 'metrics' / f'seg_training_{name}.json').read_text())

groups = {
    'cube_seg (synthetic in-domain)': ['cube_seg_v1', 'cube_seg_s1', 'cube_seg_s2'],
    'ocid_seg (ARID20 val)': ['ocid_seg_v1', 'ocid_seg_s1', 'ocid_seg_s2'],
}
rows = {}
for g, names in groups.items():
    mets = [load(n) for n in names]
    mm = [m['val_mask_map50_95'] for m in mets]
    bm = [m['val_box_map50_95'] for m in mets]
    rows[g] = {
        'runs': [{k: m[k] for k in ('name','seed','val_mask_map50_95','val_mask_map50','val_box_map50_95','train_seconds')} for m in mets],
        'mask_map50_95': {'mean': st.mean(mm), 'stdev': st.stdev(mm), 'min': min(mm), 'max': max(mm)},
        'box_map50_95': {'mean': st.mean(bm), 'stdev': st.stdev(bm), 'min': min(bm), 'max': max(bm)},
    }
OUT.write_text(json.dumps(rows, indent=2))
print(json.dumps(rows, indent=2))
print('->', OUT)
