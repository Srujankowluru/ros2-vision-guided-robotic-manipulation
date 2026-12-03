# Installation

## 1. Environment detected on the development machine (2026-11-14)

| Component | Found | Notes |
|---|---|---|
| OS | Ubuntu 24.04.5 LTS (kernel 6.17 OEM) | |
| ROS 2 | Jazzy (`/opt/ros/jazzy`, `ros-jazzy-desktop`), RMW `rmw_fastrtps_cpp` | `ros2 doctor` reports distribution status *active* |
| Python | 3.12.3 (system) | |
| Gazebo | Gazebo Harmonic, gz-sim 8.15.0 (`ros-jazzy-gz-sim-vendor`) | via `ros-jazzy-ros-gz` 1.0.24 |
| MoveIt 2 | 2.12.4 (`ros-jazzy-moveit`) | OMPL, KDL kinematics |
| ros2_control | `ros-jazzy-ros2-controllers` 4.42, `ros-jazzy-gz-ros2-control` 1.2.20 | |
| RViz | `rviz2` 14.1 | |
| Robot descriptions | `ur_description` 3.5.1, `ur_moveit_config` 3.9.0, `ur_simulation_gz` 2.5.0 | Franka/Panda **not** installed, so the UR5e is used |
| GPU | NVIDIA RTX PRO 2000 Blackwell Laptop (8 GB), driver 595.99 | not required; CPU is used |
| PyTorch / Ultralytics | **missing** from the system | installed into a project virtual environment (below) |
| GitHub CLI (`gh`) | **missing** | see section 5 |

Nothing was installed system-wide and no `sudo` was used. All ROS 2, Gazebo and
MoveIt components were already present.

## 2. System packages (only needed on a fresh machine)

These are the apt packages this project depends on. On the development machine
all of them were already installed.

```bash
# ROS 2 Jazzy apt repository: https://docs.ros.org/en/jazzy/Installation/Ubuntu-Install-Debs.html
sudo apt update
sudo apt install -y \
  ros-jazzy-desktop \
  ros-jazzy-moveit \
  ros-jazzy-ros-gz ros-jazzy-gz-ros2-control \
  ros-jazzy-ros2-controllers \
  ros-jazzy-ur-description ros-jazzy-ur-moveit-config ros-jazzy-ur-simulation-gz ros-jazzy-ur-robot-driver \
  ros-jazzy-vision-msgs ros-jazzy-xacro ros-jazzy-joint-state-publisher-gui \
  python3-colcon-common-extensions python3-venv python3-pip
```

`ros-jazzy-ur-robot-driver` provides `ur_controllers` (the scaled joint
trajectory controller used in simulation).

## 3. Python dependencies (project virtual environment, no sudo)

The venv must see the apt-installed ROS Python packages (`rclpy`, `cv_bridge`,
`tf2_ros`, ...), hence `--system-site-packages`. CPU-only PyTorch keeps the
download small (~200 MB instead of several GB).

```bash
cd ros2-vision-guided-robotic-manipulation
python3 -m venv --system-site-packages .venv
source .venv/bin/activate
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
```

`numpy` is pinned to `<2` and `opencv-python` to `<4.11` because the Ubuntu 24.04
builds of `cv_bridge`, SciPy and Matplotlib are compiled against numpy 1.26.

Versions installed on the development machine: torch 2.15.0+cpu,
torchvision 0.29.2+cpu, ultralytics 8.4.212, opencv-python 4.10.0.84, numpy 1.26.4.

**Optional GPU training/inference.** The Blackwell GPU needs a CUDA 12.8+
PyTorch build (several GB). Only if you want it:

```bash
pip install --force-reinstall torch torchvision --index-url https://download.pytorch.org/whl/cu128
# then: python scripts/train_detector.py --device 0   /   pipeline.launch.py device:=0
```

## 4. Build the ROS 2 workspace

Build with the venv's interpreter so the node entry points use
`#!/usr/bin/env python3` and therefore run inside the venv:

```bash
source /opt/ros/jazzy/setup.bash
source .venv/bin/activate
cd robot_ws
python -m colcon build --symlink-install
cd ..
source env.sh          # ROS + venv + overlay + VISION_MANIPULATION_ROOT
```

Rebuild after editing **any** package file (nodes, launch, config, URDF,
world) and restart the affected nodes. With this ament_python package and the
venv-based colcon build, both the Python modules and the data files are
copied into `install/`; `--symlink-install` does not make source edits live.

## 5. Model weights and dataset (generated, not committed)

```bash
source env.sh
scripts/start_stack.sh sim                                   # Gazebo, headless
python scripts/collect_sim_dataset.py --train 240 --val 60   # ~10 min, 22 MB in data/
python scripts/train_detector.py --epochs 30                 # ~15 min on 16 CPU cores
bash scripts/stop_sim.sh
```

`models/yolo11n.pt` (5.4 MB, COCO-pretrained) is downloaded automatically by
Ultralytics on first use. `models/pick_place_yolo11n.pt` is produced by the
training script. Neither is committed.

## 6. GitHub (manual, because `gh` is not installed / authenticated)

Option A, GitHub CLI (needs an interactive login by you):

```bash
sudo apt install gh            # or: snap install gh, or a release tarball into ~/.local/bin (no sudo)
gh auth login
gh repo create ros2-vision-guided-robotic-manipulation --public --source=. --remote=origin --push
```

Option B, plain git: create an empty repository named
`ros2-vision-guided-robotic-manipulation` at https://github.com/new (no README,
no .gitignore), then:

```bash
git remote add origin git@github.com:<YOUR_USER>/ros2-vision-guided-robotic-manipulation.git
git branch -M main
git push -u origin main
```

## 7. Real hardware (not done)

For a real UR arm and RGB-D camera you would additionally need `ur_robot_driver`
configured for the robot IP, a real gripper driver exposing a
`FollowJointTrajectory` (or adapted gripper) interface, a camera driver (e.g.
`realsense2_camera`), and an extrinsic hand-eye/work-cell calibration replacing
the URDF camera pose. None of this was attempted.
