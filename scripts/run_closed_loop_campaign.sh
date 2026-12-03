#!/usr/bin/env bash
# Start the full stack with one localization method, run the closed-loop trials, stop the stack.
#   scripts/run_closed_loop_campaign.sh baseline   baseline_v1  [extra args for run_closed_loop_trials.py]
#   scripts/run_closed_loop_campaign.sh pointcloud pointcloud_v1
# Everything runs in this one shell, so the trial runner shares the stack's ROS 2 network.
# Logs: /tmp/vm_*.log (stack), data/runs/closed_loop/<tag>/campaign.log (trials).
set -e
METHOD="$1"; TAG="$2"; shift 2
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO"
export ROS_HOME="${ROS_HOME:-$REPO/robot_ws/log/ros_home}" ROS_LOG_DIR="${ROS_LOG_DIR:-$REPO/robot_ws/log/ros_home/log}"
mkdir -p "$ROS_LOG_DIR" "data/runs/closed_loop/$TAG"
source env.sh
# torch in the detector node otherwise takes every core; results do not depend on the thread count
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
bash scripts/stop_sim.sh
LOCALIZATION_METHOD="$METHOD" MODEL_PATH="${MODEL_PATH:-}" bash scripts/start_stack.sh all
for _ in $(seq 60); do grep -q "localizing into frame" /tmp/vm_pipeline.log 2>/dev/null && break; sleep 2; done
sleep 15
set +e
python3 scripts/run_closed_loop_trials.py --tag "$TAG" --expect-method "$METHOD" "$@" 2>&1 | tee "data/runs/closed_loop/$TAG/campaign.log"
status=${PIPESTATUS[0]}
cp /tmp/vm_pipeline.log "data/runs/closed_loop/$TAG/pipeline.log"
bash scripts/stop_sim.sh
exit "$status"
