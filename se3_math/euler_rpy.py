"""欧拉角 RPY ↔ 旋转矩阵原语（URDF 外旋 XYZ / 内旋 ZYX 约定，纯 NumPy）。"""

from __future__ import annotations

import math

import numpy as np

from se3_math.rotation_matrix import validate_rotation_matrix
from se3_math.validators import as_finite_float


def rpy_to_rotmat(roll: float, pitch: float, yaw: float) -> np.ndarray:
    """URDF ``<origin rpy>`` 约定：``Rz(yaw) @ Ry(pitch) @ Rx(roll)``（弧度）。"""
    r = as_finite_float(roll, "roll")
    p = as_finite_float(pitch, "pitch")
    y = as_finite_float(yaw, "yaw")
    cr, sr = math.cos(r), math.sin(r)
    cp, sp = math.cos(p), math.sin(p)
    cy, sy = math.cos(y), math.sin(y)
    return np.array(
        [
            [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
            [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
            [-sp, cp * sr, cp * cr],
        ],
        dtype=np.float64,
    )


def rotmat_to_rpy_deg(R: np.ndarray) -> tuple[float, float, float]:
    """将 3x3 旋转矩阵分解为外旋 XYZ / 内旋 ZYX 欧拉角 ``(roll, pitch, yaw)``（度，含万向锁保护）。"""
    m = validate_rotation_matrix(R)
    sp = max(-1.0, min(1.0, -float(m[2, 0])))
    pitch = math.asin(sp)
    if abs(abs(sp) - 1.0) < 1e-12:
        roll = 0.0
        yaw = math.atan2(-float(m[0, 1]), float(m[1, 1]))
    else:
        roll = math.atan2(float(m[2, 1]), float(m[2, 2]))
        yaw = math.atan2(float(m[1, 0]), float(m[0, 0]))
    return (math.degrees(roll), math.degrees(pitch), math.degrees(yaw))


__all__ = [
    "rotmat_to_rpy_deg",
    "rpy_to_rotmat",
]
