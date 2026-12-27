"""前左上基准系 FLU (+X前, +Y左, +Z上) 与标准光学系 (+X右, +Y下, +Z前) 旋转转换原语。

光轴角约定：
- ``elevation_pitch_deg``：光轴 ``+Z_opt`` 相对水平面的俯仰仰角，朝下（``-Z_flu``）为负；
- ``yaw_deg``：光轴水平投影相对 ``+X_flu`` 的右手偏航角；
- ``roll_deg``：绕光轴 ``+Z_opt`` 的右手滚转角（``0°`` 时 ``+X_opt`` 严格水平朝右）。
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from se3_math.euler_rpy import rpy_to_rotmat
from se3_math.rotation_matrix import validate_rotation_matrix
from se3_math.validators import as_finite_float, freeze_array

# 零俯仰/零偏航/零滚转时：+Z_opt -> +X_flu, +X_opt -> -Y_flu, +Y_opt -> -Z_flu
R_FLU_FROM_OPTICAL_ZERO: np.ndarray = freeze_array(
    [
        [0.0, 0.0, 1.0],
        [-1.0, 0.0, 0.0],
        [0.0, -1.0, 0.0],
    ]
)


def optical_angles_to_rotmat(
    elevation_pitch_deg: float,
    yaw_deg: float,
    roll_deg: float = 0.0,
) -> np.ndarray:
    """将光轴角 ``(elevation_pitch_deg, yaw_deg, roll_deg)`` 转为 ``R_{FLU <- optical}``。"""
    el = as_finite_float(elevation_pitch_deg, "elevation_pitch_deg")
    yaw = as_finite_float(yaw_deg, "yaw_deg")
    roll = as_finite_float(roll_deg, "roll_deg")
    r_level = rpy_to_rotmat(0.0, math.radians(-el), math.radians(yaw)) @ R_FLU_FROM_OPTICAL_ZERO
    rad_roll = math.radians(roll)
    cr, sr = math.cos(rad_roll), math.sin(rad_roll)
    rz_opt = np.array([[cr, -sr, 0.0], [sr, cr, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    return validate_rotation_matrix(r_level @ rz_opt)


def rotmat_to_optical_angles_deg(R_flu_from_optical: Any) -> tuple[float, float, float]:
    """从 ``R_{FLU <- optical}`` 提取 ``(elevation_pitch_deg, yaw_deg, roll_deg)``。"""
    R = validate_rotation_matrix(R_flu_from_optical)
    zc = R[:, 2]
    el_deg = math.degrees(math.asin(float(np.clip(zc[2], -1.0, 1.0))))
    horiz = math.hypot(float(zc[0]), float(zc[1]))
    if horiz > 1e-9:
        yaw_deg = math.degrees(math.atan2(float(zc[1]), float(zc[0])))
    else:
        xc = R[:, 0]
        yaw_deg = math.degrees(math.atan2(float(xc[0]), float(-xc[1])))
    r_level = rpy_to_rotmat(0.0, math.radians(-el_deg), math.radians(yaw_deg)) @ R_FLU_FROM_OPTICAL_ZERO
    r_rel = r_level.T @ R
    roll_deg = math.degrees(math.atan2(float(r_rel[1, 0]), float(r_rel[0, 0])))
    return el_deg, yaw_deg, roll_deg


__all__ = [
    "R_FLU_FROM_OPTICAL_ZERO",
    "optical_angles_to_rotmat",
    "rotmat_to_optical_angles_deg",
]
