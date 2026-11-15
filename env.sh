# Source this file from the repository root:  source env.sh
# Order matters: ROS first, then the venv (adds torch/ultralytics on top of the
# system packages), then the colcon overlay.
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source /opt/ros/jazzy/setup.bash
[ -f "$REPO_ROOT/.venv/bin/activate" ] && source "$REPO_ROOT/.venv/bin/activate"
[ -f "$REPO_ROOT/robot_ws/install/setup.bash" ] && source "$REPO_ROOT/robot_ws/install/setup.bash"
export VISION_MANIPULATION_ROOT="$REPO_ROOT"
# Keep Ultralytics from writing runs/ and weights into random working directories.
export YOLO_CONFIG_DIR="$REPO_ROOT/.ultralytics"
