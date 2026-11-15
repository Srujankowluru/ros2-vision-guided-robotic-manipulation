# STATUS

Last updated: 2026-11-14. Machine: Ubuntu 24.04.5, ROS 2 Jazzy, Gazebo Harmonic
(gz-sim 8.15.0), MoveIt 2.12.4, Python 3.12.3, CPU inference/training.

## COMPLETED
- Environment inspection and `INSTALLATION.md`. Python dependencies are in a
  project venv (no sudo, system packages untouched).
- Work cell built from existing robot models:
  - Robot description: UR5e (`ur_description`), a custom 2-finger gripper,
    and a fixed RGB-D camera in the URDF.
  - Gazebo world: table, pedestal, three cubes and a place zone.
  - MoveIt configuration: `ur_moveit_config` with a custom SRDF.
- Five ROS 2 nodes, launch files, YAML configuration, and a colcon build with
  the 5 entry points.
- YOLO11n (COCO-pretrained) fine-tuned on 300 simulated renders. The
  detection example figure was produced.
- Depth-based 3D localization in `base_link` (intrinsics + TF2), with
  validation of units, missing depth, invalid boxes and reachability.
- MoveIt 2 motion: IK reachability, collision-aware OMPL and Cartesian
  planning, execution, gripper open/close, return home.
- End-to-end pick-and-place in Gazebo:
  - 18 randomized trials, independently verified by camera and by Gazebo
    ground truth.
  - One unreachable-target test.
- `evaluation_results.json` and the three figures. 47 unit tests. Re-run on 2026-11-15: 47 passed, with ROS 2 Jazzy sourced and `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1` so the Jazzy pytest plugin does not load. The two URDF tests call `xacro` and fail if ROS is not sourced.
- Local git repository with an initial commit.

## RUNNING
- Nothing. The simulation was stopped after the evaluation.

## BLOCKED_EXTERNAL_ACTION
- **GitHub upload.** The folder is prepared locally for the name
  `ros2-vision-guided-robotic-manipulation`. No remote exists and nothing was
  pushed. Upload it yourself. Do not upload `.venv/`, `robot_ws/build/`,
  `robot_ws/install/`, `robot_ws/log/`, `data/`, or `models/`.
- **Git author identity.** The existing commit uses a repo-local placeholder
  (`ram.kowluru <ram.kowluru@localhost>`). Set your own identity before new
  commits. Do not amend the published history.
- **Real hardware.** No robot, gripper or camera is available. Running on real
  hardware needs drivers and camera-to-robot calibration (INSTALLATION.md, section 7).

## NOT_COMPLETED
- Real-camera detection dataset and evaluation.
- Friction-only grasping (without the simulated DetachableJoint).
- Adding non-target objects to the MoveIt planning scene (cluttered scenes).
- GPU (CUDA) PyTorch install. CPU was sufficient.

## ROS2_STATUS
Working. ROS 2 Jazzy (rmw_fastrtps). The package builds with colcon,
`ros2 pkg executables vision_manipulation` lists all 5 nodes, and all of them
ran in the trials.

## GAZEBO_STATUS
Working. Gazebo Harmonic with `gz_ros2_control`:
- The world loads headless (or with `GUI=true`).
- The RGB-D camera streams at about 4 Hz on CPU rendering.
- 3 controllers are active, and ground-truth poses are bridged to ROS.

## MOVEIT_STATUS
Working. MoveIt 2.12.4 `move_group` with OMPL, plus a custom URDF/SRDF and
controller mapping. IK, FK, Cartesian paths, planning-scene updates and
trajectory execution were all used in the trials.

## DETECTION_STATUS
Working, **in simulation**:
- Fine-tuned YOLO11n on 60 held-out renders (169 cubes): precision 0.999,
  recall 1.0, mAP50-95 0.995, mean true-positive confidence 0.976.
- About 25 ms per image on CPU in the node.
- The COCO-pretrained model runs (bus.jpg: bus 0.94, 4 persons) but labels the
  cubes "kite".
- Not evaluated on real images.

## LOCALIZATION_STATUS
Working, **with ideal simulated depth**:
- 3D error against Gazebo ground truth is 1.26 mm mean, both offline (169
  detections) and live (56).
- Naive 2D box-centre deprojection gives 33.4 mm on the same data, for
  comparison.
- Rejection paths are covered by unit tests and exercised live. A cube 0.91 m
  from the base was rejected as UNREACHABLE.
- Real-sensor accuracy is unknown and will be worse.

## MOTION_PLANNING_STATUS
Tested:
- 126 of 126 arm planning requests succeeded (7 stages x 18 trials). Median
  planning time was 11–15 ms per stage.
- IK reachability was 72/72 for reachable targets.
- Two problems were found and fixed along the way:
  - OMPL failed on a far-right target (about 1 in 9 trials) when IK goals were
    chained from the pre-grasp solution. Seeding the free-space goals from home
    fixed it.
  - Gripper fingers locked at their joint limits in DART. A 3 mm limit margin
    fixed it.

## EXECUTION_STATUS
Complete pick-and-place **demonstrated in Gazebo simulation**:
- 18/18 randomized trials succeeded, judged by the vision verifier and by
  ground truth.
- Mean placement error was 0.74 mm (max 1.05 mm), with a mean trial time of
  20.8 s.
- The grasp is held by a Gazebo DetachableJoint once the finger positions
  confirm an object between the fingers.
- No real-robot execution.

## TEST_RESULTS
- `python -m pytest tests -q`: **47 passed** (geometry, transforms, URDF and
  camera consistency, localization including failure cases, detection with
  COCO and fine-tuned weights).
- `flake8 --select E,F,W`: clean.
- Integration results: `outputs/metrics/pick_place_trials.json` and
  `outputs/metrics/evaluation_results.json`.

## NEXT_ACTIONS
1. Push to GitHub (INSTALLATION.md, section 6).
2. Add depth noise and holes to the simulated camera, and re-measure
   localization.
3. Add the non-target cubes to the planning scene, then test cluttered and
   occluded layouts.
4. Evaluate friction-only grasping (disable `use_sim_grasp_assist`).
5. For real hardware: `ur_robot_driver`, a gripper driver, a camera driver,
   hand-eye calibration, and a real-image detection dataset.
