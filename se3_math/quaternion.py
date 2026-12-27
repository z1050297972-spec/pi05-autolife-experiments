"""单位四元数 ``[qx, qy, qz, qw]`` 规范化、Hamilton 乘法、SLERP 与旋转矩阵互转原语（纯 NumPy）。

支持两种零模长判定度量（``norm_metric``）：
- ``"linf"``：按无穷范数 ``max(|q|) < zero_tol`` 拒收，且先除以无穷范数预缩放以防 ``1e200`` 平方上溢；
- ``"l2"``：按欧氏二范数 ``||q||_2 <= zero_tol`` 拒收。
"""

from __future__ import annotations

import math
from typing import Any, Literal, Sequence

import numpy as np

from se3_math.rotation_matrix import validate_rotation_matrix
from se3_math.validators import as_finite_float, as_finite_vec, as_float_array


def normalize_quat_xyzw(
    quat: Any,
    *,
    name: str = "quat_xyzw",
    norm_metric: Literal["linf", "l2"] = "linf",
    zero_tol: float = 1e-12,
) -> np.ndarray:
    """将四元数 ``[qx, qy, qz, qw]`` 规范化为单位四元数。"""
    tol = as_finite_float(zero_tol, "zero_tol")
    if tol <= 0.0:
        raise ValueError(f"zero_tol must be > 0, got {tol}.")
    q = as_float_array(quat, (4,), name)
    if norm_metric == "linf":
        scale = float(np.max(np.abs(q)))
        if scale < tol:
            raise ValueError(f"{name} has near-zero norm: {q.tolist()}")
        qs = q / scale
        n = float(np.linalg.norm(qs))
        if not math.isfinite(n) or n <= 0.0:
            raise ValueError(f"{name} has invalid norm.")
        return (qs / n).astype(np.float64)
    if norm_metric == "l2":
        norm = float(np.linalg.norm(q))
        if not math.isfinite(norm) or norm <= tol:
            raise ValueError(f"{name} has near-zero norm: {q.tolist()}")
        return (q / norm).astype(np.float64)
    raise ValueError(f"Unsupported norm_metric {norm_metric!r}; expected 'linf' or 'l2'.")


def align_quat_hemisphere(
    q_ref: Sequence[float] | np.ndarray,
    q_target: Sequence[float] | np.ndarray,
) -> tuple[np.ndarray, bool]:
    """将 ``q_target`` 翻转至与 ``q_ref`` 同半球，返回 ``(q, flipped)``。"""
    qr = normalize_quat_xyzw(q_ref, name="q_ref")
    qt = normalize_quat_xyzw(q_target, name="q_target")
    return ((-qt).astype(np.float64), True) if float(np.dot(qr, qt)) < 0.0 else (qt, False)


def quat_geodesic_angle_rad(
    q1: Sequence[float] | np.ndarray,
    q2: Sequence[float] | np.ndarray,
) -> float:
    """两四元数间 ``SO(3)`` 测地夹角（弧度），采用 ``4 * atan2(||a-b||, ||a+b||)`` 满精度形式。"""
    a = normalize_quat_xyzw(q1, name="q1")
    b = normalize_quat_xyzw(q2, name="q2")
    if float(np.dot(a, b)) < 0.0:
        b = -b
    return float(4.0 * math.atan2(float(np.linalg.norm(a - b)), float(np.linalg.norm(a + b))))


def quat_geodesic_angle_deg(
    q1: Sequence[float] | np.ndarray,
    q2: Sequence[float] | np.ndarray,
) -> float:
    """两四元数间 ``SO(3)`` 测地夹角（度）。"""
    return math.degrees(quat_geodesic_angle_rad(q1, q2))


def quat_mul_xyzw(
    q1: Sequence[float] | np.ndarray,
    q2: Sequence[float] | np.ndarray,
) -> np.ndarray:
    """Hamilton 四元数乘法 ``q1 * q2``（``[qx, qy, qz, qw]``）。"""
    x1, y1, z1, w1 = normalize_quat_xyzw(q1, name="q1")
    x2, y2, z2, w2 = normalize_quat_xyzw(q2, name="q2")
    return normalize_quat_xyzw(
        np.array(
            [
                w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
                w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
                w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            ],
            dtype=np.float64,
        ),
        name="quat_mul",
    )


def rotvec_to_quat_xyzw(rotvec: Sequence[float] | np.ndarray) -> np.ndarray:
    """旋转向量 ``axis * angle`` → 单位四元数 ``[qx, qy, qz, qw]``。"""
    rv = as_finite_vec(rotvec, 3, "rotvec")
    ang = float(np.linalg.norm(rv))
    if ang < 1e-12:
        return np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
    axis = rv / ang
    s = math.sin(0.5 * ang)
    return normalize_quat_xyzw(
        np.array([axis[0] * s, axis[1] * s, axis[2] * s, math.cos(0.5 * ang)], dtype=np.float64),
        name="rotvec_quat",
    )


def quat_slerp_xyzw(
    q1: Sequence[float] | np.ndarray,
    q2: Sequence[float] | np.ndarray,
    t: float,
) -> np.ndarray:
    """最短弧球面线性插值 SLERP（含 ``180°`` 对跖奇异分支的确定性选轴与同半球对齐）。"""
    alpha = as_finite_float(t, "t")
    if not (0.0 <= alpha <= 1.0):
        raise ValueError(f"SLERP t must be in [0, 1], got {alpha}")
    a = normalize_quat_xyzw(q1, name="q1")
    b, _ = align_quat_hemisphere(a, q2)
    dot = max(-1.0, min(1.0, float(np.dot(a, b))))
    if dot > 0.9995:
        return normalize_quat_xyzw((1.0 - alpha) * a + alpha * b, name="slerp_nlerp")
    theta = math.acos(dot)
    sin_t = math.sin(theta)
    if sin_t < 1e-8:
        q_rel = quat_mul_xyzw(b, np.array([-a[0], -a[1], -a[2], a[3]], dtype=np.float64))
        an = float(np.linalg.norm(q_rel[:3]))
        axis = q_rel[:3] / an if an > 1e-12 else np.array([1.0, 0.0, 0.0], dtype=np.float64)
        for comp in axis:
            if abs(float(comp)) > 1e-12:
                axis = -axis if comp < 0.0 else axis
                break
        return align_quat_hemisphere(a, quat_mul_xyzw(rotvec_to_quat_xyzw(axis * (math.pi * alpha)), a))[0]
    return normalize_quat_xyzw(
        (math.sin((1.0 - alpha) * theta) * a + math.sin(alpha * theta) * b) / sin_t,
        name="slerp",
    )


def _unit_quat_xyzw_to_rotmat(unit_q: np.ndarray) -> np.ndarray:
    x, y, z, w = unit_q
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def quat_xyzw_to_rotmat(
    quat: Any,
    *,
    name: str = "quat_xyzw",
    norm_metric: Literal["linf", "l2"] = "linf",
    zero_tol: float = 1e-12,
) -> np.ndarray:
    """四元数 ``[qx, qy, qz, qw]`` → ``3x3`` 旋转矩阵。"""
    return _unit_quat_xyzw_to_rotmat(
        normalize_quat_xyzw(quat, name=name, norm_metric=norm_metric, zero_tol=zero_tol)
    )


def rotmat_to_quat_xyzw(rotmat: Any) -> np.ndarray:
    """Shepperd 数值稳定算法：``3x3`` 旋转矩阵 → 单位四元数 ``[qx, qy, qz, qw]``。"""
    R = as_float_array(rotmat, (3, 3), "rotmat")
    tr = float(R[0, 0] + R[1, 1] + R[2, 2])
    if tr > 0.0:
        s = math.sqrt(tr + 1.0) * 2.0
        q = [R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1], 0.25 * s * s]
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2.0
        q = [0.25 * s * s, R[0, 1] + R[1, 0], R[0, 2] + R[2, 0], R[2, 1] - R[1, 2]]
    elif R[1, 1] > R[2, 2]:
        s = math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2.0
        q = [R[0, 1] + R[1, 0], 0.25 * s * s, R[1, 2] + R[2, 1], R[0, 2] - R[2, 0]]
    else:
        s = math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2.0
        q = [R[0, 2] + R[2, 0], R[1, 2] + R[2, 1], 0.25 * s * s, R[1, 0] - R[0, 1]]
    return normalize_quat_xyzw(np.array(q, dtype=np.float64) / s, name="rotmat_quat")


def strict_rotmat_to_quat_xyzw(R: Any) -> np.ndarray:
    """先严格校验 ``validate_rotation_matrix(R)`` 再转为单位四元数。"""
    m = validate_rotation_matrix(R)
    return rotmat_to_quat_xyzw(m)


__all__ = [
    "align_quat_hemisphere",
    "normalize_quat_xyzw",
    "quat_geodesic_angle_deg",
    "quat_geodesic_angle_rad",
    "quat_mul_xyzw",
    "quat_slerp_xyzw",
    "quat_xyzw_to_rotmat",
    "rotmat_to_quat_xyzw",
    "rotvec_to_quat_xyzw",
    "strict_rotmat_to_quat_xyzw",
]
