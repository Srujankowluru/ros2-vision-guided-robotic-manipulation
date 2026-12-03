#!/usr/bin/env bash
# Stop every process started by the simulation / MoveIt / pipeline launch files.
for pattern in "ros2 launch vision_manipulation" "gz sim" "parameter_bridge" "robot_state_publisher" \
               "move_group" "vision_manipulation/lib" "controller_manager/spawner"; do
  pkill -INT -f "$pattern" 2>/dev/null
done
sleep 3
for pattern in "gz sim" "parameter_bridge" "move_group" "vision_manipulation/lib"; do
  pkill -KILL -f "$pattern" 2>/dev/null
done
exit 0
