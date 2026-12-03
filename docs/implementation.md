# Implementation

- `robot_description/` adds the gripper and the fixed RGB-D camera to the UR5e and provides the MoveIt SRDF.
- `scripts/collect_sim_dataset.py` renders the training images in Gazebo. The recorded set is 300 training images and 60 held-out images. Those files are git-ignored under `data/`.
- `scripts/train_detector.py` fine-tunes COCO-pretrained YOLO11n. Weights under `models/` are git-ignored. `yolo11n.pt` is the COCO starting point; `pick_place_yolo11n.pt` is the fine-tuned detector.
- The localizer back-projects depth pixels inside the box using the camera intrinsics, drops points on the table plane, and takes the footprint's minimum-area rectangle. Depth in these runs is simulated and noise-free.
- The controller plans with MoveIt 2 and commands the gripper through `ros2_control`. After the finger joints show an object of the expected width, a Gazebo `DetachableJoint` holds the cube. That joint is a simulation aid, not a measured friction grasp.
- `scripts/run_pick_place_trials.py` runs the randomized trials. `scripts/evaluate.py` writes `outputs/metrics/evaluation_results.json` from the logs.
- `tests/` covers detection geometry, localization edge cases, and transforms without starting Gazebo.
