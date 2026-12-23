"""SO(3) 轴角 / 旋转向量指对数映射原语（罗德里格斯公式与双约定 180° 分支，纯 NumPy）。"""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np

from se3_math.validators import as_finite_float, as_float_array


def axis_angle_to_rotmat(axis: Sequence[float] | np.ndarray, angle_rad: float) -> np.ndarray:
    """罗德里格斯公式（转轴自动单位化；``angle_rad == 0`` 返回 ``I_3``，非零角度零轴抛异常）。"""
    theta = as_finite_float(angle_rad, "angle_rad")
    a = as_float_array(axis, (3,), "axis")
    if theta == 0.0:
        return np.eye(3, dtype=np.float64)
    norm = float(np.linalg.norm(a))
    if not math.isfinite(norm) or norm <= 1e-12:
        raise ValueError("Rotation axis norm is zero for a non-zero angle.")
    x, y, z = a / norm
    c, s = math.cos(theta), math.sin(theta)
    omc = 1.0 - c
    return np.array(
        [
            [c + x * x * omc, x * y * omc - z * s, x * z * omc + y * s],
            [y * x * omc + z * s, c + y * y * omc, y * z * omc - x * s],
            [z * x * omc - y * s, z * y * omc + x * s, c + z * z * omc],
        ],
        dtype=np.float64,
    )


def rotmat_to_rotvec(R: np.ndarray, *, canonicalize_pi_axis: bool = True) -> np.ndarray:
    """SO(3) 对数映射 ``axis * angle``。

    - ``canonicalize_pi_axis=True``：机载 C1 约定，180° 分支优先按 ``sv`` 投影与首个非零分量固定轴符号；
    - ``canonicalize_pi_axis=False``：离线标定 Stage 2 约定，180° 分支直接取 ``R + I`` 最大列范数列向量。
    """
    Rm = as_float_array(R, (3, 3), "R")
    sv = 0.5 * np.array([Rm[2, 1] - Rm[1, 2], Rm[0, 2] - Rm[2, 0], Rm[1, 0] - Rm[0, 1]], dtype=np.float64)
    st = float(np.linalg.norm(sv))
    ct = max(-1.0, min(1.0, 0.5 * (float(np.trace(Rm)) - 1.0)))
    theta = math.atan2(st, ct)
    if theta < 1e-12:
        return np.zeros(3, dtype=np.float64) if not canonicalize_pi_axis else sv.copy()
    if (ct >= 0.0 or st > 1e-6) if canonicalize_pi_axis else (st > 1e-8):
        return np.zeros(3, dtype=np.float64) if st == 0.0 else (theta / st) * sv
    B = Rm + np.eye(3, dtype=np.float64)
    axis = B[:, int(np.argmax(np.linalg.norm(B, axis=0)))]
    n = float(np.linalg.norm(axis))
    axis = axis / n if n > 1e-12 else np.array([1.0, 0.0, 0.0], dtype=np.float64)
    if not canonicalize_pi_axis:
        return theta * axis
    proj = float(np.dot(axis, sv))
    if abs(proj) > 1e-12:
        if proj < 0.0:
            axis = -axis
    else:
        for c in axis:
            if abs(float(c)) > 1e-12:
                if c < 0.0:
                    axis = -axis
                break
    return theta * axis


__all__ = [
    "axis_angle_to_rotmat",
    "rotmat_to_rotvec",
]
