# Source this file from the repository root:  source env.sh
# Order matters: ROS first, then the venv (adds torch/ultralytics on top of the
# system packages), then the colcon overlay.
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source /opt/ros/jazzy/setup.bash
# Not .venv/bin/activate: it hard-codes the directory the venv was created in and breaks when the repo is moved.
if [ -x "$REPO_ROOT/.venv/bin/python" ]; then
  export VIRTUAL_ENV="$REPO_ROOT/.venv"
  export PATH="$VIRTUAL_ENV/bin:$PATH"
  # ROS entry points use /usr/bin/python3; put the venv on PYTHONPATH so ultralytics/torch import.
  export PYTHONPATH="$VIRTUAL_ENV/lib/python3.12/site-packages${PYTHONPATH:+:$PYTHONPATH}"
fi
[ -f "$REPO_ROOT/robot_ws/install/setup.bash" ] && source "$REPO_ROOT/robot_ws/install/setup.bash"
export VISION_MANIPULATION_ROOT="$REPO_ROOT"
# Isolate this stack from other ROS 2 systems on the network. Without this, nodes from another machine
# (nav2, amcl, a second robot_state_publisher) joined this graph and published conflicting TF frames.
export ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-77}"
export ROS_AUTOMATIC_DISCOVERY_RANGE="${ROS_AUTOMATIC_DISCOVERY_RANGE:-LOCALHOST}"
# Keep Ultralytics from writing runs/ and weights into random working directories.
export YOLO_CONFIG_DIR="$REPO_ROOT/.ultralytics"
# Gazebo RGB-D needs a GL backend. If the NVIDIA driver is mismatched (nvidia-smi fails),
# force software rendering so headless Gazebo does not segfault.
if ! nvidia-smi >/dev/null 2>&1; then
  export LIBGL_ALWAYS_SOFTWARE="${LIBGL_ALWAYS_SOFTWARE:-1}"
  export __GLX_VENDOR_LIBRARY_NAME="${__GLX_VENDOR_LIBRARY_NAME:-mesa}"
  export GALLIUM_DRIVER="${GALLIUM_DRIVER:-llvmpipe}"
fi
