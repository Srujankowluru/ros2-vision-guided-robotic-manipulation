# Architecture

Ubuntu 24.04, ROS 2 Jazzy, Gazebo Harmonic, MoveIt 2, UR5e, a custom two-finger gripper, and one fixed RGB-D camera. The robot description is URDF/Xacro with `ros2_control`. Perception is YOLO11n (Ultralytics) and OpenCV. Poses move through TF2.

```text
Gazebo RGB-D
  -> image_subscriber
  -> object_detector (YOLO11n)
  -> object_localizer (depth back-projection, camera intrinsics, TF2 into base_link)
  -> manipulation_controller (MoveIt 2: OMPL and Cartesian planning, gripper)
  -> task_verifier (looks again and checks the place zone)
```

The five nodes live in `robot_ws/src/vision_manipulation`. The world is `simulation/worlds/pick_place.sdf`. This is a simulated workcell. No physical UR5e was used.
