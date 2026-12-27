"""SO(3) 轴角与旋转向量指对数映射原语（罗德里格斯公式与 π 对映轴消歧，纯 NumPy）。"""

from __future__ import annotations

import math
from typing import Any, Sequence

import numpy as np

from se3_math.validators import as_finite_float, as_float_array, as_strict_bool


def axis_angle_to_rotmat(axis: Sequence[float] | np.ndarray, angle_rad: float) -> np.ndarray:
    """罗德里格斯公式（转轴自动单位化；``angle_rad == 0`` 返回 ``I_3``，非零转角配零轴抛异常）。"""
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


def rotmat_to_rotvec(R: Any, *, canonicalize_pi_axis: bool = True) -> np.ndarray:
    """SO(3) 对数映射 ``axis * angle``（``angle in [0, pi]``）。

    在 ``theta ≈ pi`` 处 ``R(u, pi) == R(-u, pi)`` 存在对映轴二义性：
    - ``canonicalize_pi_axis=True``：优先与残余反对称向量同向，精确 ``pi`` 时翻转至首个非零分量为正以保证半球唯一性；
    - ``canonicalize_pi_axis=False``：直接取 ``R + I`` 最大范数列向量单位化后的原始方向。
    """
    as_strict_bool(canonicalize_pi_axis, "canonicalize_pi_axis")
    Rm = as_float_array(R, (3, 3), "R")
    sv = 0.5 * np.array([Rm[2, 1] - Rm[1, 2], Rm[0, 2] - Rm[2, 0], Rm[1, 0] - Rm[0, 1]], dtype=np.float64)
    st = float(np.linalg.norm(sv))
    ct = max(-1.0, min(1.0, 0.5 * (float(np.trace(Rm)) - 1.0)))
    theta = math.atan2(st, ct)
    if theta < 1e-12:
        return sv.copy() if canonicalize_pi_axis else np.zeros(3, dtype=np.float64)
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
        for comp in axis:
            if abs(float(comp)) > 1e-12:
                if comp < 0.0:
                    axis = -axis
                break
    return theta * axis


__all__ = [
    "axis_angle_to_rotmat",
    "rotmat_to_rotvec",
]
