"""SO(3) 旋转矩阵校验、SVD 最近正交投影、正交度诊断、测地夹角与测地插值原语（纯 NumPy）。"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from se3_math.axis_angle import axis_angle_to_rotmat, rotmat_to_rotvec
from se3_math.validators import as_finite_float, as_float_array, as_real_numeric_array, as_strict_bool


def validate_rotation_matrix(R: Any, *, atol: float = 1e-5) -> np.ndarray:
    """校验 ``3x3`` 右手正交旋转矩阵 ``SO(3)``，返回 ``float64`` 副本。"""
    tol = as_finite_float(atol, "atol", min_val=0.0)
    arr = as_float_array(R, (3, 3), "rotation matrix R")
    ortho_err = float(np.max(np.abs(arr.T @ arr - np.eye(3))))
    if ortho_err > tol:
        raise ValueError(f"Matrix is not orthonormal: max|R^T R - I| = {ortho_err:.3e} > {tol}.")
    det = float(np.linalg.det(arr))
    if abs(det - 1.0) > tol:
        raise ValueError(f"Matrix determinant must be +1 (proper rotation), got det = {det:.6f}.")
    return arr


def project_to_so3(mat: Any) -> np.ndarray:
    """用 SVD 将有限 ``3x3`` 实矩阵投影至 Frobenius 范数最近的右手正交矩阵 ``SO(3)``（``det = +1``）。"""
    m = as_float_array(mat, (3, 3), "mat")
    u, _, vt = np.linalg.svd(m)
    sign = 1.0 if float(np.linalg.det(u @ vt)) >= 0.0 else -1.0
    projected = u @ np.diag([1.0, 1.0, sign]) @ vt
    return validate_rotation_matrix(projected)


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
    """免校验高速 ``SO(3)`` 测地角（度，调用方须确保输入属于合法 ``SO(3)``）。"""
    R_err = R_a.T @ R_b
    sin_vec = 0.5 * np.array(
        [R_err[2, 1] - R_err[1, 2], R_err[0, 2] - R_err[2, 0], R_err[1, 0] - R_err[0, 1]],
        dtype=np.float64,
    )
    sin_theta = float(np.linalg.norm(sin_vec))
    cos_theta = 0.5 * (float(np.trace(R_err)) - 1.0)
    return math.degrees(math.atan2(sin_theta, cos_theta))


def geodesic_angle_deg(R_a: Any, R_b: Any) -> float:
    """两旋转矩阵间的 ``SO(3)`` 测地角（度），采用 ``atan2`` 在 ``0° / 180°`` 附近保持满精度。"""
    Ra = validate_rotation_matrix(R_a)
    Rb = validate_rotation_matrix(R_b)
    return geodesic_angle_deg_unchecked(Ra, Rb)


def _as_rotmat_batch(obj: Any, name: str) -> np.ndarray:
    arr = as_real_numeric_array(obj, name, dtype=np.float64, copy=False)
    if arr.ndim < 2 or arr.shape[-2:] != (3, 3):
        raise ValueError(f"{name} must have trailing shape (..., 3, 3), got {arr.shape}.")
    return arr


def geodesic_angle_deg_batch(R_a: Any, R_b: Any) -> np.ndarray:
    """批量 ``SO(3)`` 测地角（度），输入形状 ``(..., 3, 3)``。"""
    Ra = _as_rotmat_batch(R_a, "R_a")
    Rb = _as_rotmat_batch(R_b, "R_b")
    R_rel = np.matmul(np.swapaxes(Ra, -1, -2), Rb)
    s0 = 0.5 * (R_rel[..., 2, 1] - R_rel[..., 1, 2])
    s1 = 0.5 * (R_rel[..., 0, 2] - R_rel[..., 2, 0])
    s2 = 0.5 * (R_rel[..., 1, 0] - R_rel[..., 0, 1])
    sin_theta = np.sqrt(s0 * s0 + s1 * s1 + s2 * s2)
    cos_theta = 0.5 * (R_rel[..., 0, 0] + R_rel[..., 1, 1] + R_rel[..., 2, 2] - 1.0)
    return np.degrees(np.arctan2(sin_theta, cos_theta))


def slerp_rotmat(
    R0: Any,
    R1: Any,
    alpha: float,
    *,
    canonicalize_pi_axis: bool = False,
) -> np.ndarray:
    """在 ``SO(3)`` 上沿最短测地线由 ``R0`` 向 ``R1`` 插值旋转矩阵。"""
    as_strict_bool(canonicalize_pi_axis, "canonicalize_pi_axis")
    R0_v = validate_rotation_matrix(R0)
    R1_v = validate_rotation_matrix(R1)
    a = as_finite_float(alpha, "alpha")
    rvec = rotmat_to_rotvec(R0_v.T @ R1_v, canonicalize_pi_axis=canonicalize_pi_axis)
    angle = float(np.linalg.norm(rvec))
    if angle < 1e-12:
        return R0_v.copy()
    return R0_v @ axis_angle_to_rotmat(rvec / angle, angle * a)


__all__ = [
    "geodesic_angle_deg",
    "geodesic_angle_deg_batch",
    "geodesic_angle_deg_unchecked",
    "project_to_so3",
    "slerp_rotmat",
    "so3_orthogonality_metrics",
    "validate_rotation_matrix",
]
