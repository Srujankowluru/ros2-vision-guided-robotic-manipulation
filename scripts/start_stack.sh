#!/usr/bin/env bash
# Start the stack in the background with logs in /tmp/vm_*.log.
#   scripts/start_stack.sh sim            Gazebo + controllers + bridge
#   scripts/start_stack.sh sim moveit     + move_group
#   scripts/start_stack.sh all            + the five pipeline nodes
# Set GUI=true for the Gazebo GUI, RVIZ=true for RViz, LOCALIZATION_METHOD=pointcloud for the point-cloud estimator.
# MODEL_PATH=/abs/path/to.pt selects the detector weights.
set -e
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$REPO/env.sh"
ARGS="$*"
has() { [[ " $ARGS " == *" $1 "* ]] || [[ " $ARGS " == *" all "* ]]; }

if has sim; then
  nohup ros2 launch vision_manipulation simulation.launch.py gui:="${GUI:-false}" > /tmp/vm_sim.log 2>&1 &
  echo "simulation starting (log /tmp/vm_sim.log)"
  for _ in $(seq 90); do
    n=$(timeout 2 ros2 control list_controllers 2>/dev/null | grep -c ' active' || true)
    [ "$n" -ge 3 ] && break
    # bail early if gazebo already died
    if ! pgrep -f "gz sim" >/dev/null; then echo "gazebo died during startup"; break; fi
    sleep 2
  done
  echo "controllers: $(timeout 2 ros2 control list_controllers 2>/dev/null | awk '{print $1":"$3}' | tr '\n' ' ')"
fi
if has moveit; then
  nohup ros2 launch vision_manipulation moveit.launch.py rviz:="${RVIZ:-false}" > /tmp/vm_moveit.log 2>&1 &
  echo "move_group starting (log /tmp/vm_moveit.log)"
  for _ in $(seq 30); do grep -q "You can start planning now" /tmp/vm_moveit.log && break; sleep 2; done
fi
if has pipeline || has all; then
  MODEL_ARG=()
  if [ -n "${MODEL_PATH:-}" ]; then MODEL_ARG+=(model_path:="${MODEL_PATH}"); fi
  nohup ros2 launch vision_manipulation pipeline.launch.py localization_method:="${LOCALIZATION_METHOD:-}" \
    "${MODEL_ARG[@]}" > /tmp/vm_pipeline.log 2>&1 &
  echo "pipeline starting (log /tmp/vm_pipeline.log, localization_method=${LOCALIZATION_METHOD:-from yaml}, model=${MODEL_PATH:-default})"
fi
