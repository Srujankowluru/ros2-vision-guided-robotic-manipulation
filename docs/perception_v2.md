# Perception v2: learned masks vs oracle and rule-based masks, synthetic and real

Status: **measured, with the limits stated below.** Two evaluations, kept separate on purpose:

1. **Synthetic benchmark** (`scripts/evaluate_perception_v2.py`, tag `v2b`): ray-cast cubes with exact 3D ground
   truth, assumed depth noise. Gives pose errors, which need ground truth.
2. **Real OCID benchmark** (`scripts/evaluate_real_ocid.py`, tag `v1`): real RGB-D photos with instance masks. OCID
   has **no object poses**, so this file reports mask quality only. No real-data 3D or yaw error is claimed.

Nothing here runs in Gazebo, on a robot, or grasps anything.

## Mask sources compared

| source | what it is | role |
|---|---|---|
| `gt_exact` | the true visible mask, unperturbed | oracle upper bound |
| `gt` | the true mask with a random 1 px boundary error | a harsher-than-real stand-in; **not** an upper bound (it is worse than the learned model) |
| `rule` | the repository's depth-above-table rule (`DepthTableMask`) | existing heuristic. Given the true box, which is optimistic |
| `yolo_ft` | YOLO11n-seg fine-tuned on synthetic renders (`models/cube_seg_v1.pt`) | learned, **in-domain** (same generator, disjoint seeds) |
| `yolo_coco` | COCO-pretrained YOLO11n-seg, zero-shot (`models/yolo11n-seg.pt`) | learned, out of domain |
| `yolo_ocid` | YOLO11n-seg fine-tuned on real OCID ARID20 (`models/ocid_seg_v1.pt`) | learned, real data; scored only on held-out ARID10 and YCB10 |

Box-based localizers (A, D) are reported in `results_v2b.md`. Every mask source feeds the same point-cloud geometry
(`mask_pointcloud`) and the same accept / reobserve / reject stage.

## Part 1: synthetic benchmark (tag `v2b`)

Seeds 0-4, 40 scenes per (seed, condition, scene kind) = **600 scenes per condition**, none with the target fully
hidden. Scene kinds: isolated, occluded (a tall box toward the camera), touching (a cube flush against the target,
0-3 mm gap). CIs are bootstrap over scenes. Full tables: `outputs/metrics/perception_v2/results_v2b.md`.

### Headline: moderate depth noise, standard photometric variation (600 scenes)

| mask source | mask IoU | 3D error mean [95 % CI] mm | accepted | accepted with xy error > 10 mm |
|---|---|---|---|---|
| gt_exact (oracle) | 1.00 | 1.6 [1.5, 1.8] | 586 / 600 | 0 of 586 |
| gt (perturbed) | 0.88 | 2.6 [2.3, 3.1] | 580 / 600 | 2 of 580 |
| **yolo_ft (learned, in-domain)** | **0.93** | **1.8 [1.6, 2.2]** | **582 / 600** | **0 of 582** |
| rule (heuristic, true boxes) | 0.73 | 22.0 [19.5, 24.8] | 341 / 600 | **4 of 341** |
| yolo_coco (zero-shot) | 0.60 | 27.6 [24.3, 30.9] | 188 / 600 | 0 of 188 |

Box-centre + depth (A, same true boxes): 34.5 mm mean. Existing estimator (D): 19.4 mm.

### All four noise and photometric conditions (mean 3D error mm; false accepts = accepted with xy > 10 mm)

| condition | gt_exact | gt | yolo_ft | rule | yolo_coco |
|---|---|---|---|---|---|
| ideal, std | 0.6 | 2.1 (2 of 576) | 0.9 (0 of 583) | 19.0 (0 of 323) | 24.8 (0 of 192) |
| moderate, std | 1.6 | 2.6 (2 of 580) | 1.8 (0 of 582) | 22.0 (4 of 341) | 27.6 (0 of 188) |
| heavy, std | 3.8 | 4.3 (3 of 563) | 4.2 (2 of 573) | 20.6 (**21 of 395**) | 27.5 (0 of 181) |
| moderate, shift (stronger, unseen RGB) | 1.7 | 2.6 (0 of 582) | 1.9 (0 of 548) | 20.3 (4 of 352) | 22.1 (0 of 85) |

### By scene kind (moderate noise, std)

| kind | gt_exact | yolo_ft mask IoU / err mm | rule mask IoU / err mm | rule accepted with > 10 mm |
|---|---|---|---|---|
| isolated | 1.5 | 0.95 / 1.6 | 0.88 / 1.5 | 0 of 200 |
| occluded | 2.1 | 0.89 / 2.3 | 0.65 / 50.5 | 0 of 82 |
| touching | 1.3 | 0.94 / 1.5 | 0.65 / 14.0 | 4 of 59 |

The rule's failures are where expected: occlusion (its mask grows into the occluder) and touching neighbours
(merged masks). The learned model does not show those failures in this benchmark, but it has only been tested
where its training generator put them.

### Uncertainty (sigma_xy) versus error

Ranking the poses by reported sigma_xy gives **weak ranking power**: Spearman rho between error and sigma is
0.15-0.35 for `yolo_ft` across conditions. The sigma is conservative: the error lies within 2 sigma in 90-99 %
of poses. But low and high sigma poses have similar accuracy, so **sigma does not single out the bad poses.** Coverage
versus accuracy (`outputs/figures/perception_v2b_coverage.png`) is flat near 100 % for the oracle and learned masks,
and falls steeply for the rule. This contradicts the earlier moderate-noise number (correlation 0.66 in
`perception_upgrade.md`). That number was a Pearson correlation on the v1 scenes, which are dominated by a few large
errors, so it does not transfer to rank-based use. Do not cite 0.66 as a validated uncertainty signal.

## Part 2: real OCID (tag `v1`, 670 frames, sequences of ARID10, ARID20, YCB10, stride 2)

Instance masks (labels >= 3, >= 150 px), real Asus Xtion depth (intrinsics fitted from OCID's organised point
clouds). The table plane is found per frame by RANSAC on table-labelled pixels, which uses the labels for that
calibration and for scoring only. CIs resample whole sequences.

### Held-out comparison: ARID10 + YCB10 only (the subsets `yolo_ocid` never trained on)

| mask source | objects | mask IoU [95 % CI] | recall at IoU >= 0.5 |
|---|---|---|---|
| rule (given true boxes) | 1920 | **0.73** [0.71, 0.74] | **92 %** |
| yolo_ocid (trained on ARID20 only) | 1920 | 0.68 [0.64, 0.72] | 77 % |
| yolo_synth (synthetic-trained) | 1920 | 0.30 [0.26, 0.34] | 26 % |
| yolo_coco (zero-shot) | 1920 | 0.25 [0.22, 0.28] | 25 % |

Per subset: on ARID10 `yolo_ocid` reaches 0.74 IoU, level with the rule (0.73); on YCB10 it reaches 0.60, below the
rule (0.71). **On these held-out real frames the classical rule with true boxes is better than the model trained on
about 900 OCID images.** The learned model is not yet an improvement on the heuristic. The rule is optimistic
because it is handed the true boxes; a real pipeline would need a detector in front of it.

The pooled table in `results_v1.md` (all subsets) is **not** comparable across sources: `yolo_ocid` was only scored on
the held-out subsets. Use the held-out table above.

### Real depth (over evaluated frames)

* Invalid (zero) depth inside object pixels: 0.0 %; over the whole image: 11.4 %.
* Flying pixels removed by `clean_depth`: 0.02 % of the image.
* Valid depth inside objects after filtering: 99.9 %.

So real depth on this sensor is far more complete than the synthetic `moderate` (2 % holes) assumption on object
pixels. The synthetic benchmark is therefore pessimistic on holes and optimistic on other noise sources. No claim
about real pose accuracy follows, because OCID has no poses.

## What the learned segmenter is and is not

* `yolo_ft` (synthetic) is strong **only in its own domain**. On real OCID it reaches 0.30 IoU. The domain gap is
  large: a simple shaded render does not teach a real segmenter.
* `yolo_ocid` transfers to held-out real scenes better than the synthetic model, but is weaker than the classical
  rule given true boxes. Its training set is one dataset (about 900 images, 52 sequences), with 12 epochs on CPU.
  Better results would need more data, more epochs, and a detector in front.
* The learned masks in the synthetic benchmark (`yolo_ft`) are close to the oracle. That supports the geometry,
  not the perception system. It does not show that the system works on real images.

## Part 3: detector in front of the masks, real RGB-D (2026-12-02)

`scripts/evaluate_cascade_real.py`: class-agnostic YOLO11n detector (box IoU >= 0.5 for a match), then one of three mask
sources. Two real datasets, reported separately, never pooled:

- **OCID ARID10 + YCB10** (`outputs/metrics/cascade_real/ocid_v1.*`, 320 frames, 1920 objects). The detector `det` is
  `models/ocid_det_v1.pt`, trained on ARID20 only.
- **YCB-Video BOP-19 test keyframes** (`outputs/metrics/cascade_real/ycbv_v1.*`, 900 frames, 4125 objects). Never used for training.

| Cascade (end-to-end mask IoU, 95% CI) | OCID ARID10 + YCB10 | YCB-Video |
|---|---|---|
| detector + learned mask (`det+learned`) | **0.66** [0.61, 0.71] | **0.61** [0.54, 0.67] |
| detector + classical rule (`det+rule`) | 0.61 [0.57, 0.65] | 0.51 [0.46, 0.56] |
| detector + oracle mask (ceiling for these boxes) | 0.83 [0.78, 0.87] | 0.81 [0.75, 0.86] |
| detector AP50 (fine-tuned / COCO zero-shot) | 0.81 / 0.45 | 0.53 / 0.36 |
| detector precision / recall at confidence 0.25 | 0.74 / 0.83 | 0.28 / 0.81 (9.5 false positives per frame) |

Reading these:
- With the detector in front, the learned mask now beats the rule on both real sets. Part 2 found the opposite with true boxes
  (`gtbox+rule` 0.73 vs `gtbox+learned` 0.71). The rule is handed the true boxes in Part 2, so Part 2's ranking does not
  transfer to the real pipeline.
- Most of the loss on OCID comes from the segmenter (about 0.27 IoU lost even with true boxes). On YCB-Video the detector is the
  bigger problem: precision is 0.28, so about 9 false boxes per frame, and most of them get a mask.
- The detector is a class-agnostic box detector. Its training data is one dataset with 12 epochs. These are mask-level scores only.
  No object pose is evaluated.

## Part 4: closed-loop Gazebo trials, localizer comparison (2026-12-02)

`scripts/run_closed_loop_trials.py` drives the full stack (Gazebo, MoveIt 2, the pipeline) for 32 trials per method:
18 nominal, 6 touching, 6 stacked, 2 unreachable, all with the same seed (7) and layouts. Results in
`outputs/metrics/closed_loop/trials_{baseline,pointcloud}_v1.json`, videos in `data/runs/closed_loop/`.

| Scenario (trials) | baseline | pointcloud |
|---|---|---|
| nominal (18) | 18 success; published xy error 1.1 mm mean, 1.3 max | 18 success; 0.9 mm mean, 1.2 max |
| touching (6) | 3 success, 2 grasp failed, 1 execution failed; published xy error 14.2 mm mean, 25.1 max | 6 refused by the perception gate (REOBSERVE: top face larger than one cube) |
| stacked (6) | 6 success; 1.4 mm mean | 6 refused by the perception gate (REOBSERVE: top height does not match a cube on the table) |
| unreachable (2) | 2 refused by perception (correctly) | 2 refused (REJECT, beyond reach) |

- **Pointcloud is conservative, not better.** It gives the same nominal success and slightly lower error. It refuses every touching and
  stacked target instead of attempting them, so it never grasps the difficult scenes at all. Baseline grasped 3 of the 6 touching
  targets, so this is a trade-off, not an improvement.
- **The result depends on the network.** A first baseline run (`trials_baseline_v1.SHARED_NETWORK_RUN.json`) was invalid. Another
  ROS 2 system (nav2, amcl, a second `robot_state_publisher`) joined this stack over the shared network and published conflicting TF
  frames. The run gave 15/17 valid nominal and 0/6 touching and stacked. `env.sh` now sets `ROS_DOMAIN_ID=77` and
  `ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST`. Both campaigns above were re-run on the isolated network. The isolated baseline (18/18
  nominal) matches the November evaluation (18/18).
- **Setup failures excluded from the counts above:** none in the isolated runs. A first pointcloud run failed at the start with the gripper
  spawner timing out; its log is kept (`campaign_pointcloud_v1_FAILED_gripper_spawner_startup.log`) and the rerun did not hit it.
- **Not the new detectors.** The Gazebo pipeline uses `models/pick_place_yolo11n.pt` (the original detector on 300 synthetic renders),
  not `ocid_det_v1` or `cube_det_v1`. The new models are measured only in Part 3 (real images) and on the synthetic benchmark.
- Simulation shortcuts still apply: Gazebo `DetachableJoint` holds the cube after the fingers close, and depth is ideal (no noise).


## Part 5: multi-seed segmenters and closed-loop with `cube_det_v1` (2026-12-03)

Multi-seed validation (`outputs/metrics/seg_multiseed_v1.json`): `cube_seg` mask mAP50-95 over seeds 0/1/2 is 0.830 ± 0.003. Training variance is small on the synthetic val set.

Closed-loop, baseline localizer, `models/cube_det_v1.pt` vs the original `pick_place_yolo11n.pt` (`trials_baseline_cube_det_v1.json` vs `trials_baseline_v1.json`):

| Scenario | `pick_place_yolo11n` (3-class) | `cube_det_v1` (class-agnostic + colour crop) |
|---|---|---|
| nominal (18) | 18 success; xy err 1.1 mm | 11 success, 3 refused, 4 placed off target; xy err 10.1 mm |
| touching (6) | 3 success | 1 success |
| stacked (6) | 6 success | 2 success |
| unreachable (2) | 2 refused | 1 refused, 1 placed off target |

The new detector is worse in closed loop on this Gazebo scene. The cascade gains on real RGB-D (Part 3) do not transfer to this class-aware pick-and-place stack without a class-aware detector.


## Limitations

* The synthetic segmenter was trained and tested on the same generator (disjoint seeds). It is in-domain by design.
* `yolo_ocid` has no object poses to evaluate against. Real 3D accuracy is not measured.
* The OCID "rule" row uses true boxes (optimistic). The learned rows have no detector in front either.
* One training run per model, one seed. No variance across training seeds is reported.
* The table plane in OCID is fitted per frame, so the real pipeline's own calibration is not tested.
* The decision stage (accept / reobserve / reject) and its thresholds were tuned on dev seed 11 in v1 and reused here,
  so the synthetic decision numbers are not held out.
* `YoloSegMask` loads Ultralytics weights; the Gazebo runs (Part 4) use the original pick-and-place detector, not these masks.
* The Gazebo trials need an isolated ROS network (`ROS_DOMAIN_ID` and localhost discovery, set in `env.sh`); see Part 4.
* One seed of the segmenter and of the detector (`cube_det_v1`, `ocid_det_v1`); both detectors were trained by resuming an interrupted run (`--resume`; the `train_seconds` in their JSON counts only the resumed part).
* Grasp success, the instruction parser and the Gazebo integration are not evaluated here.

## Reproduce

```bash
python scripts/make_seg_dataset.py                       # synthetic seg set (train seeds 100000+, val 200000+)
python scripts/train_seg.py --epochs 30                  # -> models/cube_seg_v1.pt           (val mask mAP50-95 0.83, in-domain)
python scripts/make_ocid_seg_dataset.py                  # real OCID ARID20 train/val
python scripts/train_seg.py --data data/seg_ocid_v1/data.yaml --epochs 12 --name ocid_seg_v1   # val mask mAP50-95 0.78
python scripts/evaluate_perception_v2.py --seeds 0 1 2 3 4 --scenes 40 --tag v2b --procs 1     # ~11 min
python scripts/evaluate_real_ocid.py --tag v1 --stride 2                                          # ~4 min
python scripts/plot_perception_v2.py --tag v2b
```

Superseded run: `results_v2.*` used the perturbed `gt` as the only oracle. `v2b` adds `gt_exact`; all other rows
match `v2` exactly, which is a determinism check. Use `v2b`.
