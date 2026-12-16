"""The Franka Panda + parallel gripper: constants and frame helpers (the worlds themselves: bep.world.objects).

Conventions
-----------
* The table top is the plane z = 0; the robot base is at the world origin.
* The control vector is the MuJoCo actuator vector: 7 arm joint position targets + one gripper command
  (0..255 maps to a 0..0.08 m finger opening).
* A tool-centre-point site ``pinch`` sits between the finger pads.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

ASSET_DIR = Path(__file__).resolve().parents[1] / "assets"
GRIPPER_MAX_WIDTH = 0.08
HOME_Q = np.array([0.0, 0.0, 0.0, -2.2, 0.0, 2.2, 0.7853981634], dtype=np.float64)


def width_to_ctrl(width):
    return np.clip(np.asarray(width) / GRIPPER_MAX_WIDTH * 255.0, 0.0, 255.0)


def yaw_rot(yaw: float) -> np.ndarray:
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def ee_down_rot(yaw: float) -> np.ndarray:
    """Gripper pointing down (pinch z = -world z) with its x-axis at ``yaw``."""
    return yaw_rot(yaw) @ np.diag([1.0, -1.0, -1.0])

