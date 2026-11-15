import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
# Make the package importable from the source tree (no colcon build required).
sys.path.insert(0, str(REPO / 'robot_ws' / 'src' / 'vision_manipulation'))
