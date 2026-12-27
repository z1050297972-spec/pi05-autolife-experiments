"""列优先 6D 旋转表示 ``[r00, r10, r20, r01, r11, r21]`` ↔ SO(3) 原语（纯 NumPy）。

采用尺度无关两遍 Gram-Schmidt 正交化与叉乘还原严格 ``SO(3)``，支持独立控制列范数下限 ``norm_eps`` 与
单位列夹角正弦下限 ``collinear_eps``。
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from se3_math.rotation_matrix import so3_orthogonality_metrics, validate_rotation_matrix
from se3_math.validators import as_finite_float, as_finite_vec, as_float_array, as_real_numeric_array


def rotmat_to_rot6d_col_major(R: Any) -> np.ndarray:
    """旋转矩阵前两列按列优先展平：``[r00, r10, r20, r01, r11, r21]``。"""
    Rm = validate_rotation_matrix(R)
    return np.concatenate([Rm[:, 0], Rm[:, 1]]).astype(np.float64)


def rot6d_col_major_to_rotmat(
    rot6d: Any,
    *,
    eps: float = 1e-8,
    norm_eps: float | None = None,
    collinear_eps: float | None = None,
) -> np.ndarray:
    """尺度无关两遍 Gram-Schmidt + 叉乘还原严格 ``SO(3)``（正交与行列式误差 ``< 1e-10``）。"""
    col_tol = as_finite_float(eps if norm_eps is None else norm_eps, "norm_eps")
    sin_tol = as_finite_float(eps if collinear_eps is None else collinear_eps, "collinear_eps")
    if col_tol <= 0.0 or sin_tol <= 0.0:
        raise ValueError(f"rot6d tolerances must be > 0, got norm_eps={col_tol}, collinear_eps={sin_tol}.")
    v = as_float_array(rot6d, (6,), "rot6d")
    a1, a2 = v[0:3], v[3:6]
    n1 = float(np.linalg.norm(a1))
    if not math.isfinite(n1) or n1 < col_tol:
        raise ValueError(f"Degenerate rot6d first column (norm={n1:.3e} < {col_tol:.1e}).")
    n2_raw = float(np.linalg.norm(a2))
    if not math.isfinite(n2_raw) or n2_raw < col_tol:
        raise ValueError(f"Degenerate rot6d second column (norm={n2_raw:.3e} < {col_tol:.1e}).")

    b1 = a1 / n1
    a2_unit = a2 / n2_raw
    u2 = a2_unit - float(np.dot(b1, a2_unit)) * b1
    n2 = float(np.linalg.norm(u2))
    if not math.isfinite(n2) or n2 < sin_tol:
        raise ValueError(f"Collinear or degenerate rot6d second column (sin_theta={n2:.3e} < {sin_tol:.1e}).")
    b2 = u2 / n2
    # 第二遍 Gram-Schmidt 消除接近共线时的舍入损失
    u2_re = b2 - float(np.dot(b1, b2)) * b1
    n2_re = float(np.linalg.norm(u2_re))
    if not math.isfinite(n2_re) or n2_re < col_tol:
        raise ValueError(
            f"Collinear or degenerate rot6d second column after re-orthogonalization (norm={n2_re:.3e} < {col_tol:.1e})."
        )
    b2 = u2_re / n2_re
    b3 = np.cross(b1, b2)
    n3 = float(np.linalg.norm(b3))
    if not math.isfinite(n3) or n3 < col_tol:
        raise ValueError("Degenerate cross product while restoring SO(3) from rot6d.")
    R = np.column_stack([b1, b2, b3 / n3]).astype(np.float64)
    metrics = so3_orthogonality_metrics(R)
    if not (metrics["orthogonality_fro_err"] < 1e-10 and metrics["det_err"] < 1e-10):
        raise ValueError(
            "Restored rotation failed SO(3) validation "
            f"(orth_err={metrics['orthogonality_fro_err']:.3e}, det_err={metrics['det_err']:.3e})."
        )
    return R


def strict_rot6d_col_major_to_rotmat(rot6d: Any) -> np.ndarray:
    """严格拒绝非数值向量、列范数小于 1e-8 或夹角正弦小于 1e-6 的输入。"""
    v = as_finite_vec(rot6d, 6, "rot6d")
    return rot6d_col_major_to_rotmat(v, norm_eps=1e-8, collinear_eps=1e-6)


def rot6d_col_major_to_rotmat_batch(rot6d: Any, *, input_ortho_tol: float = 1e-3) -> np.ndarray:
    """批量版：``(..., 6)`` → ``(..., 3, 3)``，并拒绝偏离近似正交容差 ``input_ortho_tol`` 的输入。"""
    tol = as_finite_float(input_ortho_tol, "input_ortho_tol", min_val=0.0)
    arr = as_real_numeric_array(rot6d, "rot6d", dtype=np.float64, copy=False)
    if arr.ndim < 1 or arr.shape[-1] != 6:
        raise ValueError(f"Expected last dim 6 for rot6d, got shape={arr.shape}")
    col0_raw, col1_raw = arr[..., 0:3], arr[..., 3:6]
    n0 = np.linalg.norm(col0_raw, axis=-1, keepdims=True)
    n1 = np.linalg.norm(col1_raw, axis=-1, keepdims=True)
    if np.any(n0 < 1e-6) or np.any(n1 < 1e-6):
        raise ValueError("Degenerate near-zero column in rot6d input.")
    dot_raw = np.abs(np.sum((col0_raw / n0) * (col1_raw / n1), axis=-1))
    norm_err = np.maximum(np.abs(n0[..., 0] - 1.0), np.abs(n1[..., 0] - 1.0))
    if np.any(norm_err > tol) or np.any(dot_raw > tol):
        raise ValueError(
            f"Input rot6d violates orthonormality tolerance ({tol}): "
            f"max_norm_err={float(np.max(norm_err)):.3e}, max_dot={float(np.max(dot_raw)):.3e}"
        )
    b0 = col0_raw / n0
    b1 = col1_raw
    for _ in range(2):
        b1 = b1 - np.sum(b0 * b1, axis=-1, keepdims=True) * b0
        nb1 = np.linalg.norm(b1, axis=-1, keepdims=True)
        if np.any(nb1 < 1e-6):
            raise ValueError("Collinear columns in rot6d input.")
        b1 = b1 / nb1
    R = np.stack([b0, b1, np.cross(b0, b1)], axis=-1)
    ortho_err = np.linalg.norm(np.matmul(np.swapaxes(R, -1, -2), R) - np.eye(3), axis=(-2, -1))
    dets = np.linalg.det(R)
    if np.any(ortho_err > 1e-10) or np.any(np.abs(dets - 1.0) > 1e-10):
        raise ValueError(
            f"Orthonormalized rot6d failed SO(3) check: "
            f"max_ortho_err={float(np.max(ortho_err)):.3e}, min_det={float(np.min(dets)):.6f}"
        )
    return R


__all__ = [
    "rot6d_col_major_to_rotmat",
    "rot6d_col_major_to_rotmat_batch",
    "rotmat_to_rot6d_col_major",
    "strict_rot6d_col_major_to_rotmat",
]
