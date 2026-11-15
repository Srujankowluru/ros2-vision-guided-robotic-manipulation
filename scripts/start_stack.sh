#!/usr/bin/env bash
# Start the stack in the background with logs in /tmp/vm_*.log.
#   scripts/start_stack.sh sim            Gazebo + controllers + bridge
#   scripts/start_stack.sh sim moveit     + move_group
#   scripts/start_stack.sh all            + the five pipeline nodes
# Set GUI=true for the Gazebo GUI and RVIZ=true for RViz.
set -e
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$REPO/env.sh"
want() { [[ " $* " == *" all "* ]] || [[ " $ARGS " == *" $1 "* ]]; }
ARGS="$*"

if want sim || [[ "$ARGS" == *all* ]]; then
  nohup ros2 launch vision_manipulation simulation.launch.py gui:="${GUI:-false}" > /tmp/vm_sim.log 2>&1 &
  echo "simulation starting (log /tmp/vm_sim.log)"
  for _ in $(seq 60); do
    [ "$(ros2 control list_controllers 2>/dev/null | grep -c ' active')" -ge 3 ] && break
    sleep 2
  done
  echo "controllers: $(ros2 control list_controllers 2>/dev/null | awk '{print $1":"$3}' | tr '\n' ' ')"
fi
if want moveit || [[ "$ARGS" == *all* ]]; then
  nohup ros2 launch vision_manipulation moveit.launch.py rviz:="${RVIZ:-false}" > /tmp/vm_moveit.log 2>&1 &
  echo "move_group starting (log /tmp/vm_moveit.log)"
  for _ in $(seq 30); do grep -q "You can start planning now" /tmp/vm_moveit.log && break; sleep 2; done
fi
if [[ "$ARGS" == *all* ]] || want pipeline; then
  nohup ros2 launch vision_manipulation pipeline.launch.py > /tmp/vm_pipeline.log 2>&1 &
  echo "pipeline starting (log /tmp/vm_pipeline.log)"
fi
