"""Benchmark v2 plumbing: scene kinds, mask metrics, the learned-mask adapter and the aggregation. No weights needed."""
import sys
from pathlib import Path

import numpy as np
import pytest
from synthetic import workcell_camera

from vision_manipulation import evaluation_v2 as V
from vision_manipulation.evaluation import NOISE_LEVELS, SIZE
from vision_manipulation.segmentation import YoloSegMask
from vision_manipulation.synthetic_scene import COLOURS, render

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import evaluate_perception_v2 as EV2  # noqa: E402

INTR, T = workcell_camera()


def test_scene_kinds_have_the_intended_geometry():
    rng = np.random.default_rng(0)
    for _ in range(20):
        iso = V.sample_scene_v2(rng, 'isolated')
        assert all(np.hypot(o.center[0] - iso[0].center[0], o.center[1] - iso[0].center[1]) > 0.14 for o in iso[1:])
        occ = V.sample_scene_v2(rng, 'occluded')
        assert occ[1].height and occ[1].height >= 0.05 and occ[1].center[0] > occ[0].center[0]
        tch = V.sample_scene_v2(rng, 'touching')
        d = np.hypot(tch[1].center[0] - tch[0].center[0], tch[1].center[1] - tch[0].center[1])
        assert SIZE - 1e-9 <= d <= SIZE + 0.0031     # flush along the target's own axis, gap 0-3 mm
        assert len({o.label for o in tch}) == len(tch)


def test_default_render_is_unchanged_and_colours_can_be_overridden():
    objs = V.sample_scene_v2(np.random.default_rng(1), 'isolated')
    a = render(INTR, T, [o.__class__('red_cube', o.center, o.size, o.yaw) for o in objs[:1]])
    ys, xs = np.nonzero(a.mask(0))
    assert a.rgb[ys[0], xs[0]].tolist() != list((150, 135, 110))
    assert abs(int(a.rgb[ys, xs, 0].max()) - COLOURS['red_cube'][0]) <= 1    # top face is unshaded
    b = render(INTR, T, objs[:1], colours={'obj0': (10, 200, 10)}, table_rgb=(1, 2, 3))
    assert b.rgb[0, 0].tolist() == [1, 2, 3]
    assert b.depth_gt[0, 0] == pytest.approx(a.depth_gt[0, 0])   # colour does not touch geometry


def test_photometric_shift_is_stronger_than_std():
    rgb = np.full((60, 80, 3), 120, np.uint8)
    rng = np.random.default_rng(0)
    std = np.mean([V.photometric_jitter(rgb, rng, 'std').astype(float).std() for _ in range(10)])
    shift = np.mean([V.photometric_jitter(rgb, rng, 'shift').astype(float).std() for _ in range(10)])
    assert shift > 2 * std


def test_iou_dice():
    a = np.zeros((10, 10), bool)
    b = a.copy()
    a[:5] = True
    b[:5, :5] = True
    assert V.iou_dice(a, b) == pytest.approx((0.5, 2 * 25 / 75))
    assert V.iou_dice(None, a) == (0.0, 0.0)


def test_evaluate_scene_without_a_learned_model_reports_gt_and_rule():
    rng = np.random.default_rng(3)
    objs = V.sample_scene_v2(rng, 'isolated')
    fr = V.render_scene(INTR, T, objs, NOISE_LEVELS['ideal'], rng)
    rec = V.evaluate_scene(fr, INTR, T, rng)
    assert set(rec['sources']) == {'gt_exact', 'gt', 'rule'}
    e = rec['sources']['gt_exact']
    assert e['mask_iou'] == pytest.approx(1.0) and e['decision'] == 'accept' and e['xy_mm'] < 2
    g = rec['sources']['gt']
    assert g['decision'] == 'accept' and g['pose'] and g['xy_mm'] < 5 and g['mask_iou'] > 0.8
    assert rec['methods']['A_gtbox']['pos_mm'] > 20      # naive box centre misses by centimetres


class _Arr:
    def __init__(self, a):
        self.a = np.asarray(a)

    def cpu(self):
        return self

    def numpy(self):
        return self.a


class _Res:
    def __init__(self, masks, boxes, conf):
        self.masks = type('M', (), {'data': _Arr(masks)})()
        self.boxes = type('B', (), {'xyxy': _Arr(boxes), 'conf': _Arr(conf)})()


def test_yolo_predict_adapter_resizes_masks_and_keeps_boxes():
    m = np.zeros((1, 24, 32), np.float32)
    m[0, 6:12, 8:16] = 1
    fake = object.__new__(YoloSegMask)
    fake.conf, fake.device = 0.5, 'cpu'
    fake.model = type('Y', (), {'predict': lambda self, *a, **k: [_Res(m, [[8, 6, 16, 12]], [0.9])]})()
    out = fake.predict(np.zeros((48, 64, 3), np.uint8), (48, 64))
    assert len(out) == 1
    det, mask = out[0]
    assert mask.shape == (48, 64) and mask.sum() == 4 * m.sum() and det.confidence == pytest.approx(0.9)


def test_risk_coverage_and_false_accept_bookkeeping():
    recs = []
    for sig, err in [(1, 1), (1, 2), (2, 3), (2, 4), (5, 12), (6, 15), (8, 30), (9, 40)]:
        recs.append({'pose': True, 'decision': 'accept' if sig < 6 else 'reject', 'xy_mm': float(err), 'pos_mm': float(err),
                     'yaw_deg': 1.0, 'sigma_xy_mm': float(sig), 'mask_iou': 0.9, 'mask_dice': 0.95})
    s = EV2.summarize_source(recs)
    assert s['accept_rate'] == 5 / 8 and s['accepted_xy_gt_10mm'] == 1 and s['accepted_n'] == 5
    rc = EV2.risk_coverage(recs, 8)
    assert rc['spearman_error_sigma'] > 0.9
    assert rc['low_sigma_half']['frac_le_5mm'] == 1.0 and rc['high_sigma_half']['frac_le_5mm'] == 0.0
    assert rc['curve'][-1]['coverage_of_all_scenes'] == 1.0
