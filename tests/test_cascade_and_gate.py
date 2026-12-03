"""Detector -> mask cascade plumbing and the Gazebo gate (verify against the baseline, fall back only without a pose).

Synthetic scenes and fake models only: no weights, no ROS, no Gazebo.
"""
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml
from synthetic import workcell_camera

from vision_manipulation import evaluation_v2 as V
from vision_manipulation.detection import BoxDetector, Detection, match_boxes
from vision_manipulation.evaluation import NOISE_LEVELS
from vision_manipulation.localization import LocalizationResult, LocalizerConfig, localize_detection
from vision_manipulation.perception_pipeline import ACCEPT, PerceptionPipeline, PipelineConfig, gate
from vision_manipulation.segmentation import GroundTruthMask, YoloSegMask, assign_instances, box_iou
from vision_manipulation.synthetic_scene import SceneObject, mask_bbox, render

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import evaluate_cascade_real as ECR  # noqa: E402

INTR, T = workcell_camera()
SIZE = 0.05
RED = SceneObject('red_cube', (0.50, -0.10, 0.025), SIZE, 0.3)


def D(x1, y1, x2, y2, c=0.9):
    return Detection('red_cube', c, x1, y1, x2, y2)


# ----------------------------------------------------------------- matching
def test_box_iou_and_greedy_one_to_one_matching_by_confidence():
    assert box_iou(D(0, 0, 10, 10), D(0, 0, 10, 10)) == pytest.approx(1.0)
    assert box_iou(D(0, 0, 10, 10), D(5, 0, 15, 10)) == pytest.approx(1 / 3)
    truth = [D(0, 0, 10, 10), D(50, 50, 60, 60)]
    pred = [D(1, 0, 10, 10, 0.6), D(0, 0, 10, 10, 0.9), D(100, 100, 110, 110, 0.8)]
    pairs, fp, fn = match_boxes(pred, truth)
    assert [(p, t) for p, t, _ in pairs] == [(1, 0)]       # the higher-confidence duplicate wins
    assert sorted(fp) == [0, 2] and fn == [1]


def test_assign_instances_gives_each_detection_the_best_overlapping_instance_or_none():
    m1, m2 = np.zeros((20, 20), bool), np.zeros((20, 20), bool)
    m1[0:10, 0:10], m2[10:20, 10:20] = True, True
    inst = [(D(0, 0, 10, 10), m1), (D(10, 10, 20, 20), m2)]
    out = assign_instances([D(1, 1, 10, 10), D(10, 10, 19, 19), D(0, 12, 6, 20)], inst)
    assert out[0] is m1 and out[1] is m2 and out[2] is None


# ----------------------------------------------------------------- channel order
class _Boxes:
    def __init__(self, xyxy, conf):
        self.xyxy = type('A', (), {'cpu': lambda s: type('N', (), {'numpy': lambda s2: np.asarray(xyxy, float)})()})()
        self.conf = type('A', (), {'cpu': lambda s: type('N', (), {'numpy': lambda s2: np.asarray(conf, float)})()})()


def test_models_receive_bgr_when_given_rgb():
    seen = {}

    def predict(img, **k):
        seen['px'] = img[0, 0].tolist()
        return [type('R', (), {'boxes': _Boxes([[1, 2, 3, 4]], [0.7]), 'masks': None})()]

    rgb = np.zeros((4, 4, 3), np.uint8)
    rgb[..., 0] = 200                                       # red in RGB
    det = object.__new__(BoxDetector)
    det.model, det.label, det.confidence, det.iou, det.image_size, det.device = type('Y', (), {'predict': lambda s, img, **k: predict(img, **k)})(), 'red_cube', 0.25, 0.5, 640, 'cpu'
    out = det.detect(rgb)
    assert seen['px'] == [0, 0, 200] and out[0].label == 'red_cube' and out[0].confidence == pytest.approx(0.7)
    seg = object.__new__(YoloSegMask)
    seg.model, seg.conf, seg.device = det.model, 0.25, 'cpu'
    seen.clear()
    assert seg.predict(rgb, (4, 4)) == [] and seen['px'] == [0, 0, 200]


# ----------------------------------------------------------------- synthetic cascade
class _OracleDetector:
    """Returns the true boxes of the visible objects, optionally dropping the target or adding a spurious box."""
    def __init__(self, frame, drop_target=False, spurious=False):
        self.boxes = [mask_bbox(frame.mask(j), 'red_cube', 0.9) for j in range(len(frame.objects)) if frame.mask(j).any()]
        if drop_target:
            self.boxes = self.boxes[1:]
        if spurious:
            self.boxes.append(D(5, 5, 40, 40, 0.5))

    def detect(self, rgb):
        return list(self.boxes)


def _scene(seed=3, kind='isolated'):
    rng = np.random.default_rng(seed)
    objs = V.sample_scene_v2(rng, kind)
    return V.render_scene(INTR, T, objs, NOISE_LEVELS['ideal'], rng), objs


def test_cascade_with_perfect_boxes_matches_the_exact_oracle_and_leaves_other_sources_unchanged():
    frame, _ = _scene()
    a = V.evaluate_scene(frame, INTR, T, np.random.default_rng(9))
    b = V.evaluate_scene(frame, INTR, T, np.random.default_rng(9), detector=_OracleDetector(frame))
    for s in ('gt_exact', 'gt', 'rule'):
        assert a['sources'][s] == b['sources'][s]
    assert b['detection']['target_found'] and b['detection']['fp'] == 0 and b['detection']['fn'] == 0
    assert b['sources']['det+gt_exact']['mask_iou'] == pytest.approx(1.0)
    assert b['sources']['det+gt_exact']['pos_mm'] == pytest.approx(b['sources']['gt_exact']['pos_mm'], abs=1e-6)


def test_cascade_records_a_detector_miss_and_counts_spurious_boxes():
    frame, _ = _scene()
    miss = V.evaluate_scene(frame, INTR, T, np.random.default_rng(9), detector=_OracleDetector(frame, drop_target=True))
    assert not miss['detection']['target_found']
    for s in V.CASCADE_SOURCES:
        assert miss['sources'][s]['decision'] == 'reject' and 'detector missed' in miss['sources'][s]['reasons'][0]
    fp = V.evaluate_scene(frame, INTR, T, np.random.default_rng(9), detector=_OracleDetector(frame, spurious=True))
    assert fp['detection']['fp'] == 1 and fp['sources']['det+gt_exact']['fp_accepted'] == 0   # an oracle mask is None for it


def test_ap50_is_one_for_a_perfect_ranking_and_lower_when_a_false_positive_ranks_first():
    assert ECR.ap50([(0.9, 1), (0.8, 1)], 2) == pytest.approx(1.0)
    assert ECR.ap50([(0.9, 0), (0.8, 1), (0.7, 1)], 2) < 1.0
    assert ECR.ap50([(0.9, 1)], 2) == pytest.approx(0.5)


# ----------------------------------------------------------------- the Gazebo gate
def _pipeline_and_baseline(objs, idx=0):
    f = render(INTR, T, objs)
    ms = [f.mask(i) for i in range(len(objs))]
    dets = [mask_bbox(m, o.label) for m, o in zip(ms, objs)]
    res = PerceptionPipeline(INTR, T, PipelineConfig()).process(f.depth, dets, provider=GroundTruthMask(ms))
    base = localize_detection(dets[idx], f.depth, INTR, T, LocalizerConfig(object_sizes_m={'red_cube': SIZE, 'green_cube': SIZE}))
    return res.objects[idx], base


def test_gate_publishes_an_accepted_pose_that_the_baseline_confirms():
    rep, base = _pipeline_and_baseline([RED])
    assert rep.decision == ACCEPT and base.ok
    g = gate(rep, base)
    assert g.source == 'pointcloud' and g.disagreement_xy_m < 0.005
    assert np.allclose(g.position, rep.method.detail['pose'].position) and g.yaw == rep.best_grasp.tool_yaw


def test_gate_refuses_an_accepted_pose_the_baseline_contradicts_or_cannot_check():
    rep, base = _pipeline_and_baseline([RED])
    moved = LocalizationResult('red_cube', 0.9, 'OK', 'ok', position=base.position + [0.03, 0.0, 0.0])
    g = gate(rep, moved)
    assert g.source is None and g.status.startswith('VERIFY_FAILED: estimators disagree')
    assert gate(rep, moved, verify=False).source == 'pointcloud'
    blind = LocalizationResult('red_cube', 0.9, 'NO_DEPTH', 'no valid depth')
    assert gate(rep, blind).status.startswith('VERIFY_FAILED: baseline cannot check')


def test_gate_falls_back_only_when_the_pipeline_has_no_pose():
    rep, base = _pipeline_and_baseline([RED])
    rep.method, rep.decision, rep.reasons = None, 'reject', ['no mask for this detection']
    g = gate(rep, base)
    assert g.source == 'baseline_fallback' and np.allclose(g.position, base.position) and 'no mask' in g.status
    assert gate(rep, base, fallback=False).source is None
    assert gate(None, base).source == 'baseline_fallback'


def test_gate_does_not_let_the_baseline_override_a_refusal_of_a_pose():
    wall = SceneObject('green_cube', (0.575, -0.10, 0.06), SIZE, 0.0, 0.12)   # hides most of the red cube
    rep, base = _pipeline_and_baseline([RED, wall])
    assert rep.decision != ACCEPT and rep.method is not None and rep.method.ok
    g = gate(rep, base)
    assert g.source is None and g.status.split(':')[0] in ('REOBSERVE', 'REJECT')


def test_pick_place_yaml_enables_verification_and_restricted_fallback():
    cfg = yaml.safe_load((Path(__file__).resolve().parents[1] / 'robot_ws/src/vision_manipulation/config/pick_place.yaml').read_text())
    p = cfg['object_localizer']['ros__parameters']
    assert p['localization_method'] == 'baseline'
    assert p['verify_with_baseline'] is True and p['fallback_to_baseline'] is True
    assert 0 < p['max_estimator_disagreement_m'] <= 0.025      # inside the 25 mm per-side jaw slack
