"""欧拉角 RPY ↔ 旋转矩阵原语（外旋 XYZ / 内旋 ZYX 约定，纯 NumPy）。"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from se3_math.rotation_matrix import validate_rotation_matrix
from se3_math.validators import as_finite_float, as_real_numeric_array


def rpy_to_rotmat(roll: float, pitch: float, yaw: float) -> np.ndarray:
    """外旋 XYZ / 内旋 ZYX 合成：``Rz(yaw) @ Ry(pitch) @ Rx(roll)``（输入单位：弧度）。"""
    r = as_finite_float(roll, "roll")
    p = as_finite_float(pitch, "pitch")
    y = as_finite_float(yaw, "yaw")
    return _rpy_matrix(r, p, y)


def rpy_to_rotmats(rpy: Any) -> np.ndarray:
    """将 (N, 3) 弧度数组逐行转换为 (N, 3, 3) 旋转矩阵。"""
    angles = as_real_numeric_array(rpy, "rpy", ndim=2)
    if angles.shape[1] != 3:
        raise ValueError(f"Expected rpy shape (N, 3), got {angles.shape}.")
    return _rpy_matrix(*angles.T)


def _rpy_matrix(r: float | np.ndarray, p: float | np.ndarray, y: float | np.ndarray) -> np.ndarray:
    cos, sin = (math.cos, math.sin) if isinstance(r, float) else (np.cos, np.sin)
    cr, sr = cos(r), sin(r)
    cp, sp = cos(p), sin(p)
    cy, sy = cos(y), sin(y)
    rot = np.empty((*np.shape(r), 3, 3), dtype=np.float64)
    rot[..., 0, 0], rot[..., 0, 1], rot[..., 0, 2] = cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr
    rot[..., 1, 0], rot[..., 1, 1], rot[..., 1, 2] = sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr
    rot[..., 2, 0], rot[..., 2, 1], rot[..., 2, 2] = -sp, cp * sr, cp * cr
    return rot


def rotmat_to_rpy_deg(R: Any) -> tuple[float, float, float]:
    """将 ``3x3`` 旋转矩阵分解为外旋 XYZ / 内旋 ZYX 欧拉角 ``(roll, pitch, yaw)``（度，含万向锁消歧）。"""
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
    "rpy_to_rotmats",
]
