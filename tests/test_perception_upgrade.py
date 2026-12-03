"""Perception upgrade: depth filtering, point-cloud pose with uncertainty, grasp ranking, relevance, decisions.

All on synthetic ray-cast scenes with exact ground truth (no Gazebo, no ROS).
"""
import numpy as np
import pytest
import yaml
from synthetic import workcell_camera

from vision_manipulation import evaluation as E
from vision_manipulation.depth_filter import DepthFilterConfig, clean_depth, region_valid_fraction
from vision_manipulation.grasp import GraspConfig, generate_grasps
from vision_manipulation.perception_pipeline import ACCEPT, REJECT, PerceptionPipeline, PipelineConfig
from vision_manipulation.pointcloud import PoseConfig, estimate_cube_pose
from vision_manipulation.segmentation import DepthTableMask, GroundTruthMask, mask_quality
from vision_manipulation.synthetic_scene import SceneObject, SensorNoise, mask_bbox, render
from vision_manipulation.task_relevance import Candidate, parse_instruction, rank_candidates

INTR, T = workcell_camera()
SIZE = 0.05
RED = SceneObject('red_cube', (0.50, -0.10, 0.025), SIZE, 0.3)


def frame_for(objs, noise=None, seed=0):
    return render(INTR, T, objs, noise=noise or SensorNoise(), rng=np.random.default_rng(seed))


def err_mm(res, truth):
    return float(np.linalg.norm(np.asarray(res.position) - np.asarray(truth.center)) * 1000)


# ----------------------------------------------------------------- depth filtering
def test_clean_depth_marks_invalid_and_out_of_range_as_nan():
    d = np.full((20, 20), 1.0, np.float32)
    d[0, 0], d[1, 1], d[2, 2], d[3, 3] = np.nan, 0.0, -1.0, 9.0
    out, st = clean_depth(d, DepthFilterConfig(remove_flying=False))
    assert np.isnan(out[[0, 1, 2, 3], [0, 1, 2, 3]]).all()
    assert st.n_invalid_input == 4 and st.valid_fraction == pytest.approx(396 / 400)


def test_flying_pixels_between_foreground_and_background_are_removed_but_clean_edges_are_kept():
    d = np.full((20, 20), 2.0, np.float32)
    d[:, :10] = 1.0                      # a clean step edge: nothing in between
    d[10, 10] = 1.5                      # a flying pixel on the edge
    out, st = clean_depth(d)
    assert np.isnan(out[10, 10]) and st.n_flying == 1
    assert np.isfinite(out[5, 9]) and np.isfinite(out[5, 10])


def test_region_valid_fraction():
    d = np.ones((10, 10), np.float32)
    d[:5] = np.nan
    assert region_valid_fraction(d, np.ones((10, 10), bool)) == pytest.approx(0.5)


# ----------------------------------------------------------------- synthetic scene
def test_noise_model_reproduces_its_parameters_and_ideal_is_exact():
    f = frame_for([RED], SensorNoise(sigma0_m=0.004, hole_fraction=0.1), seed=3)
    valid = np.isfinite(f.depth_gt)
    assert np.isnan(f.depth[valid]).mean() == pytest.approx(0.1, abs=0.01)
    both = valid & np.isfinite(f.depth)
    assert np.std(f.depth[both] - f.depth_gt[both]) == pytest.approx(0.004, rel=0.1)
    ideal = frame_for([RED])
    np.testing.assert_array_equal(np.nan_to_num(ideal.depth), np.nan_to_num(ideal.depth_gt))


def test_visible_fraction_drops_when_a_tall_box_stands_in_front():
    tall = SceneObject('green_cube', (0.57, -0.10, 0.06), SIZE, 0.0, 0.12)
    assert frame_for([RED]).visible_fraction(0) == pytest.approx(1.0)
    assert frame_for([RED, tall]).visible_fraction(0) < 0.5


# ----------------------------------------------------------------- the three-way comparison
def run_all(objs, noise=None, seed=0):
    f = frame_for(objs, noise, seed)
    return f, E.run_methods(f, INTR, T, np.random.default_rng(seed), boundary_px=0.0, box_jitter_px=0.0)


def test_ideal_unoccluded_cube_ranking_naive_worst_geometry_best():
    f, r = run_all([RED])
    a, b, c = (err_mm(r[k], RED) for k in ('A_box_centre_depth', 'B_mask_depth_gtmask', 'C_mask_pointcloud_gtmask'))
    assert a > 25            # naive deprojection lands on the near surface (the 33 mm in STATUS.md)
    assert 5 < b < 20        # mask centroid of visible faces is biased toward the camera
    assert c < 2.5
    assert E.yaw_error_deg(r['C_mask_pointcloud_gtmask'].yaw, RED.yaw) < 2.0


def test_occlusion_aware_fit_beats_the_other_estimators_behind_a_tall_occluder():
    tall = SceneObject('green_cube', (0.575, -0.09, 0.06), SIZE, 0.0, 0.12)
    f, r = run_all([RED, tall])
    assert f.visible_fraction(0) < 0.5
    c, d = err_mm(r['C_mask_pointcloud_gtmask'], RED), err_mm(r['D_box_points_existing'], RED)
    assert c < 6 and d > 3 * c


def test_all_methods_return_a_reason_when_nothing_is_visible():
    wall = SceneObject('green_cube', (0.56, -0.10, 0.5), 0.2, 0.0, 1.0)  # hides the cube completely
    f, r = run_all([RED, wall])
    assert f.visible_fraction(0) == 0.0
    assert all(not v.ok for v in r.values())


def test_uncertainty_is_small_when_unoccluded_and_large_when_an_edge_is_hidden():
    _, r = run_all([RED])
    clear = r['C_mask_pointcloud_gtmask'].sigma_xy
    # Points of only the middle band of the top face: both ends of the u axis are unconfirmed edges.
    g = np.random.default_rng(0)
    pts = np.column_stack([g.uniform(-0.01, 0.01, 400) + 0.5, g.uniform(-0.025, 0.025, 400), np.full(400, SIZE)])
    flags = np.zeros(len(pts), bool)
    flags[np.abs(pts[:, 1]) > 0.0245] = True  # only the two long sides are reliable edges
    est = estimate_cube_pose(pts, SIZE, PoseConfig(), reliable_boundary=flags)
    assert est.ok and 'ambiguous_axis' in est.flags
    assert est.sigma_xy > 5 * clear and est.sigma_xy > 0.008


def test_a_merged_mask_is_flagged_not_trusted():
    g = np.random.default_rng(1)
    one = np.column_stack([g.uniform(0.475, 0.525, 500), g.uniform(-0.125, -0.075, 500), np.full(500, SIZE)])
    two = np.column_stack([g.uniform(0.525, 0.575, 500), g.uniform(-0.125, -0.075, 500), np.full(500, SIZE)])
    est = estimate_cube_pose(np.vstack([one, two]), SIZE, PoseConfig())
    assert 'oversize_extent' in est.flags


def test_a_taller_object_in_the_mask_is_flagged_as_not_a_flat_cube():
    g = np.random.default_rng(2)
    pts = np.column_stack([g.uniform(0.475, 0.525, 500), g.uniform(-0.125, -0.075, 500), np.full(500, 0.12)])
    assert 'top_height_differs_from_flat_cube' in estimate_cube_pose(pts, SIZE, PoseConfig()).flags


def test_noisy_depth_keeps_error_inside_reported_sigma_most_of_the_time():
    inside, n = 0, 12
    for s in range(n):
        obj = SceneObject('red_cube', (0.45 + 0.02 * s, -0.2 + 0.03 * s, 0.025), SIZE, 0.1 * s)
        f, r = run_all([obj], E.NOISE_LEVELS['moderate'], seed=s)
        c = r['C_mask_pointcloud_gtmask']
        inside += err_mm(c, obj) / 1000 <= 2 * c.sigma_xy
    assert inside >= 0.75 * n


def test_existing_localizer_is_still_reachable_through_the_comparison():
    f, r = run_all([RED])
    assert err_mm(r['D_box_points_existing'], RED) < 3.0


# ----------------------------------------------------------------- masks
def test_heuristic_mask_on_an_isolated_cube_is_close_to_the_truth():
    f = frame_for([RED])
    det = mask_bbox(f.mask(0))
    m = DepthTableMask(INTR, T).masks(None, f.depth, [det])[0]
    gt = f.mask(0)
    assert (m & gt).sum() / (m | gt).sum() > 0.8


def test_heuristic_mask_merges_touching_objects_which_is_its_documented_limit():
    other = SceneObject('green_cube', (0.55, -0.10, 0.025), SIZE, 0.0)
    f = frame_for([RED, other])
    det = mask_bbox(f.mask(0))
    m = DepthTableMask(INTR, T).masks(None, f.depth, [det])[0]
    assert m.sum() > 1.4 * f.mask(0).sum()


def test_mask_quality_reports_contact_with_other_masks():
    a = np.zeros((10, 10), bool)
    a[2:5, 2:5] = True
    b = np.zeros((10, 10), bool)
    b[2:5, 5:8] = True
    q = mask_quality(a, [b])
    assert q['contact_px_with_other_masks'] > 0 and not q['touches_border']


# ----------------------------------------------------------------- grasps
def test_isolated_cube_gets_valid_candidates_and_a_planner_compatible_yaw():
    g = generate_grasps((0.5, -0.1, 0.025), 0.3, SIZE, 0.001, 0.01, None)
    assert g[0].valid and all(-np.pi / 2 <= c.tool_yaw < np.pi / 2 for c in g)
    assert g[0].tcp[2] == pytest.approx(0.025 + GraspConfig().grasp_height_offset_m)


def test_neighbour_beside_one_pad_invalidates_that_jaw_direction_and_the_best_grasp_avoids_it():
    # A neighbour 8 cm away along world y (inside the open jaw path for a jaw axis along y).
    nb = np.array([[0.5, -0.1 + 0.07 + dx, 0.02] for dx in np.linspace(-0.01, 0.01, 7)])
    cands = generate_grasps((0.5, -0.1, 0.025), 0.0, SIZE, 0.001, 0.01, nb)
    invalid = [c for c in cands if not c.valid]
    assert invalid and 'neighbouring' in invalid[0].reason
    best = cands[0]
    # tool yaw 0 closes the jaws along world y, which puts a pad on the neighbour; +-90 deg closes them along x
    assert best.valid and abs(abs(best.tool_yaw) - np.pi / 2) < 0.1 and invalid[0].tool_yaw == pytest.approx(0.0)


def test_large_position_uncertainty_consumes_the_jaw_margin_and_leaves_no_valid_grasp():
    cands = generate_grasps((0.5, -0.1, 0.025), 0.0, SIZE, 0.015, 0.01, None)
    assert not any(c.valid for c in cands)
    assert 'uncertainty' in cands[0].reason


def test_unreachable_target_has_no_valid_grasp():
    assert not any(c.valid for c in generate_grasps((0.95, 0.0, 0.025), 0.0, SIZE, 0.001, 0.01, None))


# ----------------------------------------------------------------- task relevance
def test_instruction_parsing_and_ranking():
    q = parse_instruction('Pick the green cube')
    assert q['colours'] == ['green'] and q['understood']
    cands = [Candidate('red_cube', np.array([0.4, 0.0, 0.025])), Candidate('green_cube', np.array([0.6, 0.2, 0.025]))]
    ranked, _ = rank_candidates('pick the green cube', cands)
    assert ranked[0].label == 'green_cube' and ranked[0].score == 1.0 and ranked[1].score == 0.0
    ranked, _ = rank_candidates('pick the nearest cube', cands)
    assert ranked[0].label == 'red_cube'
    ranked, _ = rank_candidates('pick the cube closest to the place zone', cands, place_zone=(0.6, 0.2, 0.0))
    assert ranked[0].label == 'green_cube'


def test_unknown_instruction_matches_nothing_instead_of_guessing():
    ranked, q = rank_candidates('sing a song', [Candidate('red_cube', np.zeros(3))])
    assert not q['understood'] and ranked[0].score == 0.0


def test_least_occluded_prefers_the_more_visible_object():
    cands = [Candidate('red_cube', np.zeros(3), 0.4), Candidate('green_cube', np.zeros(3), 0.9)]
    ranked, _ = rank_candidates('pick the least occluded cube', cands)
    assert ranked[0].label == 'green_cube'


# ----------------------------------------------------------------- pipeline decisions
def pipeline_on(objs, noise=None, instruction=None, seed=0, masks='gt'):
    f = frame_for(objs, noise, seed)
    ms = [f.mask(i) for i in range(len(objs))]
    dets = [mask_bbox(m, o.label) for m, o in zip(ms, objs)]
    pipe = PerceptionPipeline(INTR, T, PipelineConfig())
    return pipe.process(f.depth, dets, provider=GroundTruthMask(ms) if masks == 'gt' else None, instruction=instruction), f


def test_clear_scene_is_accepted_and_the_pose_goes_to_the_planner_in_its_convention():
    res, _ = pipeline_on([RED, SceneObject('green_cube', (0.60, 0.15, 0.025), SIZE, 0.2)], instruction='pick the green cube')
    assert [r.decision for r in res.objects] == [ACCEPT, ACCEPT]
    sel = res.selection
    assert sel.action == 'grasp' and sel.index == 1 and sel.position[2] == pytest.approx(0.025, abs=0.003)
    assert -np.pi / 2 <= sel.tool_yaw < np.pi / 2


def test_heavily_hidden_target_is_not_accepted_and_the_selection_says_reobserve_or_abort():
    wall = SceneObject('green_cube', (0.575, -0.10, 0.06), SIZE, 0.0, 0.12)
    res, f = pipeline_on([RED, wall], instruction='pick the red cube')
    assert res.objects[0].decision != ACCEPT
    assert res.selection.action in ('reobserve', 'abort')


def test_low_confidence_and_unknown_class_are_rejected_with_reasons():
    f = frame_for([RED])
    pipe = PerceptionPipeline(INTR, T, PipelineConfig())
    d = mask_bbox(f.mask(0), 'red_cube', 0.2)
    assert pipe.process(f.depth, [d], provider=GroundTruthMask([f.mask(0)])).objects[0].decision == REJECT
    d2 = mask_bbox(f.mask(0), 'mystery', 0.9)
    r = pipe.process(f.depth, [d2], provider=GroundTruthMask([f.mask(0)])).objects[0]
    assert r.decision == REJECT and 'no known size' in r.reasons[0]


def test_instruction_that_matches_nothing_aborts():
    res, _ = pipeline_on([RED], instruction='pick the blue cube')
    assert res.selection.action == 'abort'


def test_unreachable_cube_is_rejected():
    far = SceneObject('red_cube', (0.84, 0.0, 0.025), SIZE, 0.0)
    res, _ = pipeline_on([far])
    assert res.objects[0].decision == REJECT


# ----------------------------------------------------------------- evaluation helpers
def test_yaw_error_folds_by_ninety_degrees_and_bootstrap_brackets_the_mean():
    assert E.yaw_error_deg(0.0, np.pi / 2) == pytest.approx(0.0, abs=1e-9)
    assert E.yaw_error_deg(np.deg2rad(10), np.deg2rad(-5)) == pytest.approx(15.0)
    lo, hi = E.bootstrap_ci(np.arange(100.0))
    assert lo < 49.5 < hi


def test_sampled_scenes_are_valid_and_reproducible():
    a = E.sample_scene(np.random.default_rng(5), 0)
    b = E.sample_scene(np.random.default_rng(5), 0)
    assert [o.center for o in a.objects] == [o.center for o in b.objects]
    for o in a.objects[1:]:
        if o.height is None:
            assert np.hypot(o.center[0] - a.objects[0].center[0], o.center[1] - a.objects[0].center[1]) > 0.1


def test_pick_place_yaml_keeps_the_baseline_localizer_as_default():
    import pathlib
    cfg = yaml.safe_load((pathlib.Path(__file__).resolve().parents[1] / 'robot_ws/src/vision_manipulation/config/pick_place.yaml').read_text())
    assert cfg['object_localizer']['ros__parameters']['localization_method'] == 'baseline'
