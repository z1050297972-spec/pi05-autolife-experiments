"""SO(3) 旋转矩阵校验、正交度诊断与测地夹角原语（纯 NumPy）。"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from se3_math.validators import as_finite_float, as_float_array, reject_booleans


def validate_rotation_matrix(R: Any, *, atol: float = 1e-5) -> np.ndarray:
    """校验 3x3 右手正交旋转矩阵 SO(3)，返回 float64 副本。

    先拒绝布尔/非实数/MaskedArray/非 ``(3, 3)``/非有限值，再校验
    ``max|R^T R - I| <= atol`` 且 ``|det(R) - 1| <= atol``。
    """
    tol = as_finite_float(atol, "atol")
    if tol < 0.0:
        raise ValueError(f"atol must be >= 0, got {tol}.")
    arr = as_float_array(R, (3, 3), "rotation matrix R")
    ortho_err = float(np.max(np.abs(arr.T @ arr - np.eye(3))))
    if ortho_err > tol:
        raise ValueError(f"Matrix is not orthonormal: max|R^T R - I| = {ortho_err:.3e} > {tol}.")
    det = float(np.linalg.det(arr))
    if abs(det - 1.0) > tol:
        raise ValueError(f"Matrix determinant must be +1 (proper rotation), got det = {det:.6f}.")
    return arr


def so3_orthogonality_metrics(R: Any) -> dict[str, float]:
    """返回 ``||R^T R - I||_F``、``det(R)`` 与 ``|det(R) - 1|``。"""
    Rm = as_float_array(R, (3, 3), "rotation matrix R")
    det_val = float(np.linalg.det(Rm))
    return {
        "orthogonality_fro_err": float(np.linalg.norm(Rm.T @ Rm - np.eye(3), ord="fro")),
        "det": det_val,
        "det_err": abs(det_val - 1.0),
    }


def geodesic_angle_deg_unchecked(R_a: np.ndarray, R_b: np.ndarray) -> float:
    """内部高速 SO(3) 测地角（度，调用方已确保输入属于合法 SO(3)）。"""
    R_err = R_a.T @ R_b
    sin_vec = 0.5 * np.array(
        [R_err[2, 1] - R_err[1, 2], R_err[0, 2] - R_err[2, 0], R_err[1, 0] - R_err[0, 1]],
        dtype=np.float64,
    )
    sin_theta = float(np.linalg.norm(sin_vec))
    cos_theta = 0.5 * (float(np.trace(R_err)) - 1.0)
    return math.degrees(math.atan2(sin_theta, cos_theta))


def geodesic_angle_deg(R_a: np.ndarray, R_b: np.ndarray) -> float:
    """两旋转矩阵间的 SO(3) 测地角（度），atan2 形式在 0° / 180° 附近保持满精度。"""
    Ra = validate_rotation_matrix(R_a)
    Rb = validate_rotation_matrix(R_b)
    return geodesic_angle_deg_unchecked(Ra, Rb)


def _as_rotmat_batch(obj: Any, name: str) -> np.ndarray:
    if isinstance(obj, np.ma.MaskedArray):
        raise ValueError(f"{name} must not be a MaskedArray.")
    reject_booleans(obj, name)
    raw = obj if isinstance(obj, np.ndarray) else np.asarray(obj)
    if raw.dtype == np.bool_ or raw.dtype.kind not in ("i", "u", "f"):
        raise ValueError(f"{name} must have real numeric dtype, got {raw.dtype}.")
    if raw.ndim < 2 or raw.shape[-2:] != (3, 3):
        raise ValueError(f"{name} must have trailing shape (..., 3, 3), got {raw.shape}.")
    arr = raw.astype(np.float64, copy=False)
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} contains non-finite values.")
    return arr


def geodesic_angle_deg_batch(R_a: np.ndarray, R_b: np.ndarray) -> np.ndarray:
    """批量 SO(3) 测地角（度），输入形状 ``(..., 3, 3)``，采用 atan2 保持 0°/180° 满精度。"""
    Ra = _as_rotmat_batch(R_a, "R_a")
    Rb = _as_rotmat_batch(R_b, "R_b")
    R_rel = np.matmul(np.swapaxes(Ra, -1, -2), Rb)
    s0 = 0.5 * (R_rel[..., 2, 1] - R_rel[..., 1, 2])
    s1 = 0.5 * (R_rel[..., 0, 2] - R_rel[..., 2, 0])
    s2 = 0.5 * (R_rel[..., 1, 0] - R_rel[..., 0, 1])
    sin_theta = np.sqrt(s0 * s0 + s1 * s1 + s2 * s2)
    cos_theta = 0.5 * (R_rel[..., 0, 0] + R_rel[..., 1, 1] + R_rel[..., 2, 2] - 1.0)
    return np.degrees(np.arctan2(sin_theta, cos_theta))


__all__ = [
    "geodesic_angle_deg",
    "geodesic_angle_deg_batch",
    "geodesic_angle_deg_unchecked",
    "so3_orthogonality_metrics",
    "validate_rotation_matrix",
]
