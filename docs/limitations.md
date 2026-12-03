# Limitations

- Simulation only. There is no physical UR5e, gripper, or camera, and no hand-eye calibration.
- Training and test images are renders of the same Gazebo scene and lighting. The detector's precision 0.999, recall 1.0, and mAP@50–95 0.995 are on that held-out render set (60 images, 169 cubes), not on real photographs.
- Depth is noise-free simulated depth. The 1.26 mm mean 3D error is against Gazebo ground truth in that condition.
- The cube is held by a simulated detachable joint after a finger-position check.
- Other cubes are not added to the MoveIt planning scene. Layouts keep cubes at least 12 cm apart.
- The 18/18 trial success and 0.74 mm mean placement error are simulated. 126/126 is the count of motion requests in those trials, not a hardware statistic.
- The perception upgrade (mask + point cloud + geometry, uncertainty, grasp ranking) was evaluated only on synthetic scenes with an assumed noise model, using oracle or classical masks; no segmentation model was trained, and the Gazebo integration was not run. See `docs/perception_upgrade.md`.
- The grasp-candidate ranking and instruction parsing are heuristics that have not been validated against grasp outcomes.
- Learned segmentation: the synthetic YOLO model is in-domain and reaches only 0.30 mask IoU on real OCID images. The OCID-trained model (about 900 images, CPU, 12 epochs) is below the classical rule on held-out real frames. See `docs/perception_v2.md`.
- Real OCID evaluation covers masks only. It has no object poses, so no real-data 3D error is reported.
- The reported uncertainty ranks errors poorly in the v2 benchmark. Do not present it as a reliable confidence signal.
