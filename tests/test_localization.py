"""Depth-based 3D localization against exact ray-cast ground truth."""
import numpy as np
import pytest
from synthetic import box_pixel_bbox, render_depth, workcell_camera

from vision_manipulation import localization as L
from vision_manipulation.detection import Detection
from vision_manipulation.geometry import apply_transform, deproject, depth_to_metres

SIZE = 0.05
CFG = L.LocalizerConfig(object_sizes_m={'red_cube': SIZE})


def scene(center, yaw=0.0):
    intr, T = workcell_camera()
    depth = render_depth(intr, T, [(center, (SIZE,) * 3, yaw)])
    det = Detection('red_cube', 0.9, *box_pixel_bbox(intr, T, center, (SIZE,) * 3, yaw))
    return intr, T, depth, det


@pytest.mark.parametrize('center,yaw', [
    ((0.50, -0.15, 0.025), 0.0),
    ((0.62, 0.02, 0.025), 0.3),
    ((0.40, -0.32, 0.025), -0.2),
    ((0.70, 0.35, 0.025), 0.7),
])
def test_localizes_cube_centre_within_3mm(center, yaw):
    intr, T, depth, det = scene(center, yaw)
    res = L.localize_detection(det, depth, intr, T, CFG)
    assert res.ok, res.reason
    assert np.linalg.norm(res.position - center) < 0.003
    # yaw is recovered modulo the cube's 90 deg symmetry
    d = (res.yaw - yaw + np.pi / 4) % (np.pi / 2) - np.pi / 4
    assert abs(d) < np.deg2rad(4)


def test_bbox_centre_ray_is_not_the_object_centre():
    """Deprojecting the 2D box centre with its depth hits the cube's front/top surface,
    not its centre; the estimator must do better than that naive approach."""
    center = (0.50, -0.15, 0.025)
    intr, T, depth, det = scene(center)
    u, v = det.center
    naive = apply_transform(T, deproject(u, v, depth[int(v), int(u)], intr))[0]
    ours = L.localize_detection(det, depth, intr, T, CFG).position
    assert np.linalg.norm(naive - center) > 0.01
    assert np.linalg.norm(ours - center) < np.linalg.norm(naive - center) / 3


def test_millimetre_depth_gives_same_result():
    center = (0.55, 0.1, 0.025)
    intr, T, depth, det = scene(center)
    mm = np.nan_to_num(depth * 1000.0, nan=0.0).round().astype(np.uint16)
    res_m = L.localize_detection(det, depth_to_metres(depth, '32FC1'), intr, T, CFG)
    res_mm = L.localize_detection(det, depth_to_metres(mm, '16UC1'), intr, T, CFG)
    assert np.linalg.norm(res_m.position - res_mm.position) < 0.002


def test_depth_unit_conversion():
    raw = np.array([[0, 1500], [65535, 250]], dtype=np.uint16)
    m = depth_to_metres(raw, '16UC1')
    assert np.isnan(m[0, 0]) and m[0, 1] == pytest.approx(1.5) and m[1, 1] == pytest.approx(0.25)
    f = depth_to_metres(np.array([[np.inf, -1.0, 0.8]], dtype=np.float32), '32FC1')
    assert np.isnan(f[0, 0]) and np.isnan(f[0, 1]) and f[0, 2] == pytest.approx(0.8)
    with pytest.raises(ValueError):
        depth_to_metres(raw, 'rgb8')


def test_missing_depth_is_rejected():
    intr, T, depth, det = scene((0.5, -0.15, 0.025))
    depth[:] = np.nan
    res = L.localize_detection(det, depth, intr, T, CFG)
    assert res.status == L.MISSING_DEPTH and res.position is None


def test_partially_missing_depth_still_works():
    center = (0.5, -0.15, 0.025)
    intr, T, depth, det = scene(center)
    rng = np.random.default_rng(0)
    depth[rng.random(depth.shape) < 0.3] = np.nan       # 30 % dropout
    res = L.localize_detection(det, depth, intr, T, CFG)
    assert res.ok and np.linalg.norm(res.position - center) < 0.006


def test_out_of_range_depth_is_rejected():
    intr, T, depth, det = scene((0.5, -0.15, 0.025))
    res = L.localize_detection(det, depth * 10.0, intr, T, CFG)
    assert res.status == L.OUT_OF_RANGE


@pytest.mark.parametrize('bad', [
    Detection('red_cube', 0.9, 100, 100, 100, 150),        # zero width
    Detection('red_cube', 0.2, 100, 100, 140, 150),        # low confidence
    Detection('red_cube', 0.9, 700, 500, 760, 560),        # outside image
    Detection('red_cube', float('nan'), 100, 100, 140, 150),
    Detection('red_cube', 0.9, 100, 100, 103, 103),        # too small
])
def test_invalid_detections_are_rejected(bad):
    intr, T, depth, _ = scene((0.5, -0.15, 0.025))
    assert L.localize_detection(bad, depth, intr, T, CFG).status == L.INVALID_DETECTION


def test_box_on_empty_table_has_no_object_points():
    intr, T = workcell_camera()
    depth = render_depth(intr, T, [])
    det = Detection('red_cube', 0.9, 300, 200, 340, 240)
    assert L.localize_detection(det, depth, intr, T, CFG).status == L.NO_OBJECT_POINTS


def test_unreachable_target_is_flagged():
    center = (0.82, 0.40, 0.025)       # visible, inside the table box, but 0.91 m from the base axis
    intr, T, depth, det = scene(center)
    res = L.localize_detection(det, depth, intr, T, CFG)
    assert res.status == L.UNREACHABLE
    assert np.linalg.norm(res.position - center) < 0.006   # position is still reported


def test_mismatched_depth_size_is_rejected():
    intr, T, depth, det = scene((0.5, -0.15, 0.025))
    assert L.localize_detection(det, depth[:240], intr, T, CFG).status == L.INVALID_DETECTION


def test_unknown_object_height_assumes_resting_on_table():
    center = (0.5, -0.15, 0.025)
    intr, T, depth, det = scene(center)
    det.label = 'unknown_thing'
    res = L.localize_detection(det, depth, intr, T, CFG)
    assert res.ok and np.linalg.norm(res.position - center) < 0.005
