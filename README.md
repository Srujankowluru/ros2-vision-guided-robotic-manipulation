# UR5e vision-guided pick and place (ROS 2 + Gazebo)

Colored cubes on a table, fixed RGB-D camera, UR5e + gripper. Detect → localize in `base_link` → MoveIt pick/place → verify. All of this is **Gazebo Harmonic** on **ROS 2 Jazzy**. No real robot in these numbers.

```text
RGB-D (Gazebo)
   → YOLO11n detect
   → depth + TF → 3D in base_link
   → MoveIt 2 (IK + plan + execute)
   → gripper + scene re-check
```

<p align="center">
  <img src="screenshots/yolo_detection.png" width="32%" alt="YOLO detections">
  <img src="screenshots/rgbd_localization.png" width="32%" alt="RGB-D localization">
  <img src="screenshots/pick_place_trajectory.png" width="32%" alt="Pick-place trajectory">
</p>

<p align="center"><i>Left → right: detections, 3D localization, planned trajectory. Sim renders / plots, not a physical cell.</i></p>

## Results (logged runs)

From `outputs/metrics/evaluation_results.json` via `scripts/evaluate.py`.

| Metric | Value |
|---|---|
| Detector (60 held-out sim images, 169 cubes) | precision 0.999, recall 1.0, mAP50-95 **0.995** |
| 3D localization vs GT (live node, 56) | mean **1.26 mm**, max 1.42 mm |
| MoveIt IK during trials | **100%** (72 poses) |
| Plan + execute (7 stages × 18 trials) | **126/126** |
| Pick-and-place (18 random layouts) | **18/18** (vision verifier and Gazebo GT) |
| Placement error (GT, XY) | mean 0.74 mm, max 1.05 mm |

These are the original **3-class detector baseline** results. The later detector comparison in [Part 5 of the perception report](docs/perception_v2.md#part-5-multi-seed-segmenters-and-closed-loop-with-cube_det_v1-2026-12-03) is a separate, controlled 32-trial campaign and is reported separately below.

![Pipeline scores](assets/pipeline_scores.png)

<p align="center">
  <img src="assets/yolo_training_results.png" width="48%" alt="YOLO training curves">
  <img src="assets/yolo_confusion_matrix.png" width="48%" alt="Confusion matrix">
</p>

## How localization avoids the obvious bug

Using the 2D box centre as a 3D point hits the **front face** of the cube (~3 cm short). The localizer instead:

1. Back-projects valid depth pixels inside the box  
2. Transforms to `base_link` with TF at the image stamp  
3. Drops table points  
4. Fits a min-area rectangle for x, y, yaw  
5. Sets z from the top surface (95th percentile) minus half the known height  

Rejects (bad box, empty depth, out of reach, …) go to `/vision/rejected_objects`.

## Perception notes and latest detector comparison

The optional mask + point-cloud path and its full evaluation are documented in [`docs/perception_v2.md`](docs/perception_v2.md).

- The synthetic segmenter reached mask mAP50-95 **0.830 ± 0.003** across three validation seeds. This is an in-domain synthetic validation result, not a real-camera result.
- In the separate 32-trial Gazebo comparison using the baseline localizer, the original 3-class detector achieved **18/18** nominal, **3/6** touching and **6/6** stacked successes. `cube_det_v1` (class-agnostic detector + colour crop) achieved **11/18**, **1/6** and **2/6**, respectively; on unreachable targets it refused one and placed one off target.
- Therefore, `cube_det_v1` was worse in this closed-loop Gazebo setup. The real RGB-D cascade results in Part 3 are a separate evaluation and do not establish improved Gazebo manipulation performance.

![Perception coverage](assets/perception_v2b_coverage.png)

## Quick start

Full install: [`INSTALLATION.md`](INSTALLATION.md).

```bash
source env.sh
scripts/start_stack.sh all          # GUI=true RVIZ=true if you want windows

ros2 param set /manipulation_controller target_class green_cube
ros2 param set /task_verifier target_class green_cube
ros2 service call /manipulation_controller/pick_and_place std_srvs/srv/Trigger

python scripts/run_pick_place_trials.py --trials 18 --random --negative
python scripts/evaluate.py
pytest tests -q
bash scripts/stop_sim.sh
```

## Layout

```text
robot_description/     URDF / SRDF
simulation/            Gazebo world + models
robot_ws/src/vision_manipulation/   nodes, launch, config
scripts/               dataset, train detector, trials, evaluate
outputs/               metrics + figures from measured runs
screenshots/ · assets/ README media
```

Weights and datasets are generated locally (gitignored).

## Caveats (read before citing)

- **Sim only.** Ideal depth; real RGB-D will be worse than ~1 mm.  
- **Grasp assist.** After finger-width check, a Gazebo detachable joint holds the cube in transit. Friction-only grasp was not the scored protocol.  
- **Same-domain detector.** The original detector was fine-tuned on this scene’s renders.  
- **Simple layouts.** Isolated 5 cm cubes, fixed camera, spacing kept for planning.

MIT for this repo’s code. UR description / MoveIt packages and Ultralytics weights keep their own licenses.
