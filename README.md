# ROS 2 Vision-Guided Robotic Manipulation (Pick-and-Place)

A UR5e arm with a two-finger gripper picks colored cubes off a table and places
them in a target zone, guided by a fixed RGB-D camera. Everything runs in
**Gazebo Harmonic simulation** on ROS 2 Jazzy with MoveIt 2. No real robot or
real camera was used.

```
camera (Gazebo RGB-D) -> image_subscriber -> object_detector (YOLO11n)
   -> object_localizer (depth + TF2 -> base_link) -> manipulation_controller (MoveIt 2)
   -> gripper (ros2_control) -> task_verifier (re-observes the scene)
```

## Results (simulation, measured)

All numbers come from `outputs/metrics/evaluation_results.json`, produced by
`scripts/evaluate.py` from logged runs. See [STATUS.md](STATUS.md) for what is
and is not verified.

| Metric | Value |
|---|---|
| Detection, held-out sim renders (60 images, 169 cubes) | precision 0.999, recall 1.0, mAP50-95 0.995 |
| Detection confidence on true positives | mean 0.976 |
| 3D localization error, offline (169 detections) | mean 1.26 mm (naive box-centre deprojection: 33.4 mm) |
| 3D localization error, live node vs. ground truth (56) | mean 1.26 mm, max 1.42 mm |
| MoveIt IK reachability during trials (72 poses) | 100 % |
| Motion planning + execution (7 arm stages x 18 trials) | 126/126 succeeded, median planning 0.011–0.015 s |
| Pick-and-place, 18 randomized layouts | **18/18** by the vision verifier and by Gazebo ground truth |
| Placement error (ground truth, XY) | mean 0.74 mm, max 1.05 mm |
| Unreachable target (0.91 m from the base) | refused before any arm motion |

![detections](screenshots/yolo_detection.png)
![localization](screenshots/rgbd_localization.png)
![trajectory](screenshots/pick_place_trajectory.png)

The same three figures are stored under `outputs/figures/`. They are Gazebo renders and plots from the logged runs, not photographs of a physical robot.

### Read these numbers with the caveats

* **Grasp assist.** The fingers physically close on the cube, and the
  controller checks from the finger joint positions that an object of the
  expected width is between them. After that check, a Gazebo `DetachableJoint` holds the
  cube during transport. Friction-only holding is not evaluated.
* **Ideal sensor.** Simulated depth has no noise, holes, or multipath. The
  ~1 mm error is a lower bound. On a real RGB-D sensor, expect several mm or more.
* **Same-domain detector.** The detector was fine-tuned on renders of this
  scene. Its scores say nothing about real images. The COCO-pretrained model
  labels the same cubes "kite" (top-middle panel above).
* **Simple scene.** Three isolated 5 cm cubes on a flat table, one fixed
  camera, no clutter or occlusion between objects.

## How it works

**Detection.** `yolo11n.pt` (COCO-pretrained, 2.6 M parameters) was fine-tuned
for 30 epochs on CPU, using 300 Gazebo renders (240 train, 60 val) of randomized
layouts. The labels come from projecting each cube's ground-truth 3D corners
into the image (`scripts/collect_sim_dataset.py`), not from color thresholds.

**Localization** (`vision_manipulation/localization.py`). The localizer does not
use the 2D box centre as a 3D point, because that lands on the cube's front face
33 mm away from its centre. Instead it:

1. Back-projects every valid depth pixel inside the box using the camera
   intrinsics from `CameraInfo`.
2. Transforms the points to `base_link` with the TF2 transform at the image
   timestamp.
3. Removes points on the table plane.
4. Fits a minimum-area rectangle to the object's XY footprint, which gives x, y
   and yaw. The yaw is modulo 90° for a cube.
5. Sets z to the top surface (95th percentile) minus half the known object
   height.

Detections with a bad box, missing or out-of-range depth, no points above the
table, or a position outside the workspace or arm reach are rejected with a reason.
The reason is published on `/vision/rejected_objects`.

**Manipulation** (`manipulation_controller.py`). The controller talks to
`move_group` over its standard ROS interfaces:

* It solves collision-aware IK (`/compute_ik`) for pre-grasp, grasp, pre-place
  and place before moving. Free-space goals are seeded from the home
  configuration.
* It uses OMPL RRTConnect for free-space moves and `/compute_cartesian_path`
  for the vertical approach and retreat, with the table and pedestal added as
  collision objects.
* It executes on `scaled_joint_trajectory_controller` through
  `/execute_trajectory`.
* It drives the gripper through a `JointTrajectoryController`.
* On failure it opens the gripper and returns home.

**Verification** (`task_verifier.py`). After returning home, the verifier waits
for a fresh camera observation. Success requires that the gripper is open, the
target is observed, and it lies within 4 cm (XY) and 3 cm (Z) of the place
location. Gazebo ground truth is reported alongside but is not used for the
decision.

## Nodes and topics

| Node | In | Out |
|---|---|---|
| `image_subscriber` | `/camera/image`, `/camera/depth_image`, `/camera/camera_info` | time-synchronized, validated `/vision/rgb`, `/vision/depth`, `/vision/camera_info` (2 Hz) |
| `object_detector` | `/vision/rgb` | `/vision/detections` (`Detection2DArray`), `/vision/detections_image` |
| `object_localizer` | detections, depth, camera info, TF | `/vision/objects_3d` (`Detection3DArray`, `base_link`), `/vision/object_markers`, `/vision/rejected_objects` |
| `manipulation_controller` | `/vision/objects_3d`, `/joint_states` | services `~/pick_and_place`, `~/go_home`; `/pick_place/result` (JSON report) |
| `task_verifier` | `/vision/objects_3d`, `/joint_states`, `/sim/ground_truth/*` | service `/task_verifier/verify` |

Parameters live in `robot_ws/src/vision_manipulation/config/pick_place.yaml`.

## Quick start

Installation, build and model training are covered in [INSTALLATION.md](INSTALLATION.md).

```bash
source env.sh
scripts/start_stack.sh all          # Gazebo (headless) + MoveIt + 5 nodes; GUI=true RVIZ=true for windows
ros2 param set /manipulation_controller target_class green_cube
ros2 param set /task_verifier target_class green_cube
ros2 service call /manipulation_controller/pick_and_place std_srvs/srv/Trigger

python scripts/run_pick_place_trials.py --trials 18 --random --negative   # batch trials
python scripts/evaluate.py                                                # metrics + figures
python scripts/run_detection.py                                           # detection figure
python -m pytest tests -q                                                 # 47 tests
bash scripts/stop_sim.sh            # run on its own, not chained with other commands
```

Alternatively, `ros2 launch vision_manipulation bringup.launch.py` starts everything from one launch file.

## Repository layout

```
robot_description/   URDF/Xacro (UR5e + gripper + camera + grasp assist), SRDF, view launch
simulation/          Gazebo world and models (table, pedestal, cubes, place zone)
robot_ws/src/vision_manipulation/
  vision_manipulation/  5 nodes + geometry / detection / localization libraries
  launch/               simulation, moveit, pipeline, bringup
  config/               pick_place.yaml, controllers, bridge, RViz
scripts/             dataset collection, training, detection demo, trials, evaluation
tests/               unit tests (geometry, transforms, localization, detection)
outputs/             figures and metrics from the runs above
```

The robot model reuses `ur_description`, `ur_moveit_config` and `ur_simulation_gz`. Model weights and the dataset are generated locally and are not committed.

## Limitations

* Simulation only. Real hardware would need drivers, a real gripper and a
  camera-to-robot calibration (see INSTALLATION.md, section 7).
* The grasp is held by a simulated joint after a finger-position check.
* There is one fixed camera and no re-detection during the motion. The plan
  uses one snapshot of the target, taken at most 3 s before the request.
* The table and pedestal are the only collision objects. Other cubes are not
  added to the planning scene, so the randomized layouts keep cubes at least
  12 cm apart.
* Cubes of known size only. Unknown heights fall back to "resting on the table".

Further notes: [docs/architecture.md](docs/architecture.md), [docs/implementation.md](docs/implementation.md), [docs/limitations.md](docs/limitations.md). License: MIT (`LICENSE`). The UR description packages keep their own licenses. YOLO11n weights are downloaded by Ultralytics and are not committed.
