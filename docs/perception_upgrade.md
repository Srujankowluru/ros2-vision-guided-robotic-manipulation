# Perception upgrade: mask + point cloud + geometry, with uncertainty

Status: **implemented and unit-tested; measured only on synthetic ray-cast scenes with an assumed noise model.**
It has **not** been run in Gazebo, with a trained segmenter, or on a real sensor. The default
`localization_method` is still `baseline`, so the 18/18 Gazebo pick-and-place result in the README was produced
by the old path and is unaffected by this work.

## What was added

| Stage | Module | What it does |
|---|---|---|
| Synthetic RGB-D scenes | `synthetic_scene.py` | Ray-casts cubes onto a table through the real camera model. Noise: depth sigma `sigma0 + k z^2`, holes, flying pixels at depth edges. Returns per-pixel object ids, so visibility is known exactly. |
| Depth cleaning | `depth_filter.py` | Invalid-depth handling (NaN / 0 / out of range), flying-pixel removal at depth edges, per-region valid fraction. |
| Segmentation | `segmentation.py` | `GroundTruthMask` (oracle, boundary perturbed), `DepthTableMask` (classical foreground rule, merges touching objects), `YoloSegMask` (**NOT RUN**: no segmentation weights were trained). |
| Point cloud and geometry | `pointcloud.py` | Back-projects masked pixels, keeps the top face of a known-size cube, fits yaw from the outline and the centre from edge positions. Where an edge is hidden by an occluder it anchors on the opposite edge, and reports a larger `sigma_xy` / `sigma_yaw`. |
| Localization variants | `localization_methods.py` | A: box centre + depth. B: mask + depth centroid. C: mask + point cloud + geometric fit. D: the repository's earlier estimator (box + depth points + min-area rectangle). |
| Grasp candidates | `grasp.py` | Top-down parallel-jaw candidates at several yaws and offsets; invalid if the jaw margin is consumed by the pose uncertainty, a pad would sit on a neighbour's points, or the target is out of reach; ranked by a heuristic score. |
| Task relevance | `task_relevance.py` | Rule-based parse of an instruction ("the red cube", "left of the blue one", "put it in the zone") into a relevance score per candidate. |
| Decision | `perception_pipeline.py` | ACCEPT / REOBSERVE / REJECT from valid-depth fraction, pose flags, uncertainty vs. jaw slack, relevance and grasp validity. Only ACCEPT results go to the planner, with the chosen tool yaw. |
| ROS wiring | `object_localizer.py`, `config/pick_place.yaml` | Parameters `localization_method` (`baseline` default, or `pointcloud`) and `instruction`; publishes only accepted objects plus `/vision/perception_report`. Import-checked under ROS Jazzy; **not run against the Gazebo stack**. |

## Evaluation protocol

`python scripts/evaluate_perception.py` (seed 0, 150 scenes per noise level, 30 stability scenes x 5 repeats).
Each scene has a 5 cm target cube, in 60 % of scenes a 5-14 cm tall occluder placed 5-17 cm toward the camera, and 1-2 distractor cubes. Error is the distance between the
estimated and true box centre; yaw error is modulo 90 degrees. Occlusion is bucketed by the target's visible
pixel fraction (none / light / heavy). Intervals are bootstrap 95 % CIs. Full tables, all three noise levels:
`outputs/metrics/perception_synthetic_eval.md` and `.json`.

The "gtmask" variants use ground-truth masks with a randomly eroded or dilated boundary. They stand in for a good
segmenter that does not exist in this repository. The "heuristic" variants use `DepthTableMask` and are the
more realistic of the two for what the repository can actually run today.

## Results (moderate noise, assumed: about 3 mm std at 1.1 m, 2 % holes, some flying pixels; 150 scenes)

| Method | 3D error mean [95 % CI] (mm) | median | within 10 mm | yaw median / p95 (deg) | stability RMS (mm) | heavy occlusion, median (mm) |
|---|---|---|---|---|---|---|
| A box centre + depth | 33.9 [32.4, 35.9] | 32.6 | 5 % | 20.2 / 43.6 | 0.42 | 31.8 (n=11) |
| B mask + depth (gt mask) | 12.3 [11.0, 13.9] | 11.1 | 37 % | 0.9 / 13.8 | 0.12 | 15.2 (n=11) |
| **C mask + point cloud + geometry (gt mask)** | **3.2 [2.4, 4.2]** | **1.8** | **96 %** | **0.8 / 3.1** | 0.19 | **3.1** (n=11) |
| B mask + depth (heuristic mask) | 25.5 [21.5, 29.7] | 10.9 | 33 % | 1.2 / 34.4 | 0.20 | 68.9 (n=11) |
| C (heuristic mask) | 15.6 [10.6, 20.8] | 1.6 | 81 % | 0.9 / 30.6 | 0.22 | 86.5 (n=11) |
| D existing estimator | 18.8 [14.8, 23.0] | 4.4 | 70 % | 1.4 / 31.4 | 2.35 | 65.5 (n=11) |

What this supports:

* Geometry matters more than the choice of box or mask. Taking a depth centroid (B) leaves a ~11 mm bias even with
  a good mask because visible side faces pull the centroid; fitting the top face (C) removes most of it.
* With a good mask, C has a median error around 2-4 mm across the noise levels and keeps its yaw within a few
  degrees. Error grows with sensor noise (mean 1.2 mm ideal, 3.2 moderate, 4.8 heavy), as it should.
* The uncertainty is informative: under moderate and heavy noise, the error is within 2 sigma in 94 % / 99 % of
  cases, and error correlates with the reported sigma (r = 0.66 / 0.88). With ideal depth the sigma is
  over-confident (68 % within 2 sigma, median sigma 0.5 mm), which is a known weakness.
* The heuristic mask is the bottleneck. `DepthTableMask` merges touching objects, so C's mean error under
  heuristic masks (15.6 mm) is dominated by a tail of merged-object cases (p95 about 90-100 mm). Its median
  (1.6 mm) shows the geometry is fine when the mask is right.

## Decision stage: not acting on bad poses

| Moderate noise | accept | reobserve | reject | accepted with xy error > 10 mm | accepted with error > 25 mm |
|---|---|---|---|---|---|
| pipeline, gt masks | 147 | 0 | 3 | 0 of 147 | 0 of 147 |
| pipeline, heuristic masks | 117 | 17 | 16 | 0 of 117 | 0 of 117 |
| baseline D, acts on every pose | 150 | 0 | 0 | 45 of 150 | 24 of 150 |

Under the other two noise levels the pipeline accepted at most one pose with an xy error above 10 mm (heavy noise,
1 of 140 and 1 of 127) and none above 25 mm. The cost of that safety is availability: with heuristic masks the
pipeline declines 22 % of scenes at moderate noise (reobserve + reject). The baseline always acts, and 24 of 150
of its poses would have missed the 25 mm jaw slack. This is a statement about the estimator, not about grasp
success: whether a 25 mm error actually causes a failed grasp was not tested.

The accept/reject thresholds (top-height consistency, extent check, sigma bias factor) were tuned on a separate
development seed (11); the numbers above are from seed 0.

> **Correction (see `docs/perception_v2.md`):** the error/sigma correlation of 0.66 above is a Pearson value on the v1 scenes and does not hold under rank correlation in v2 (Spearman 0.15-0.35). Do not cite it as validated uncertainty.

## Not done / caveats

* **Synthetic scenes and an assumed noise model.** Not Gazebo, not a real sensor. A real RGB-D camera has noise
  structure (multipath, reflective surfaces, temperature drift) that is not modelled. No claim about real-camera
  accuracy follows.
* **No trained segmenter.** The gt-mask rows are an oracle with perturbed boundaries. `YoloSegMask` is a wrapper
  that was **NOT RUN**; no instance-segmentation model has been trained on this scene.
* **Known cube size and shape.** The geometric fit assumes a 5 cm cube resting on the table. It is not a general
  object pose estimator.
* **Grasp ranking is a heuristic** (alignment, jaw margin, neighbour clearance, reach). It was never validated
  against grasp outcomes in simulation or on hardware.
* **Relevance parsing is rule-based**, covering a small fixed vocabulary of colours, relations and zones. It is
  not a language model.
* **Gazebo integration tested (2026-12-02).** `localization_method: pointcloud` drove the arm in 32 trials; see `docs/perception_v2.md`, Part 4. The text below predates that run. `localization_method: pointcloud` imports and unit-tests but has not driven the
  arm; the default stays `baseline`.
* **Sim shortcuts remain.** The Gazebo depth image is ideal, and the `DetachableJoint` grasp assist holds the cube
  during transport. Neither is evidence of physically realistic grasping, and nothing here removes them.
* The occlusion experiment covers a single tall cube between the camera and the target. Clutter against the MoveIt
  planning scene (non-target cubes as collision objects) is not addressed.
