"""SO(3) / SE(3) 几何原语的单一真源（纯 numpy，随 AutoLife 310 机载同步）。

约定：
- 四元数一律为 ``[qx, qy, qz, qw]``（与 AutoLife ROS 2 / scipy 一致）；
- 6D 旋转一律为列优先 ``[r00, r10, r20, r01, r11, r21]``（旋转矩阵前两列）；
- RPY 为 URDF 约定 ``R = Rz(yaw) @ Ry(pitch) @ Rx(roll)``；
- 全部函数 fail-closed：拒绝 bool / NaN / Inf / 零范数 / 非正交输入。
"""

from __future__ import annotations

import math
from typing import Any, Sequence

import numpy as np

# ---------------------------------------------------------------------------
# 数值校验
# ---------------------------------------------------------------------------


def reject_booleans(obj: Any, name: str) -> None:
    """递归拒绝 bool / np.bool_（含 object 数组与嵌套序列）。"""
    if isinstance(obj, (bool, np.bool_)):
        raise ValueError(f"{name} must be numeric, not boolean.")
    if isinstance(obj, np.ndarray):
        if obj.dtype == np.bool_:
            raise ValueError(f"{name} must have numeric dtype, not bool.")
        if obj.dtype == object:
            for item in obj.flat:
                reject_booleans(item, name)
        return
    if isinstance(obj, (list, tuple)):
        for item in obj:
            reject_booleans(item, name)


def as_finite_float(value: object, name: str) -> float:
    """严格转换为有限实数标量。"""
    if isinstance(value, (bool, np.bool_, np.timedelta64, np.datetime64, complex, np.complexfloating, str, bytes)) or value is np.ma.masked:
        raise ValueError(f"{name} must be finite real, got {type(value).__name__}: {value!r}")
    try:
        out = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must be finite real, got {type(value).__name__}: {value!r}") from exc
    if not math.isfinite(out):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return out


def as_finite_vec(value: object, length: int, name: str) -> np.ndarray:
    """严格转换为长度 ``length`` 的有限 float64 一维向量。"""
    if isinstance(value, np.ma.MaskedArray):
        raise ValueError(f"{name} must not be a MaskedArray.")
    if not isinstance(value, np.ndarray):
        if not isinstance(value, (list, tuple)) or len(value) != length:
            raise ValueError(f"{name} must be 1D numeric len {length}.")
        return np.array([as_finite_float(x, f"{name}[{i}]") for i, x in enumerate(value)], dtype=np.float64)
    if value.dtype.kind not in ("i", "u", "f") or value.dtype == np.bool_ or value.ndim != 1 or value.shape[0] != length:
        raise ValueError(f"{name} must be 1D numeric len {length}, got shape={value.shape}, dtype={value.dtype}")
    out = value.astype(np.float64, copy=True)
    if not np.all(np.isfinite(out)):
        raise ValueError(f"{name} contains non-finite values.")
    return out


def as_float_array(obj: Any, shape: tuple[int, ...], name: str) -> np.ndarray:
    """严格转换为指定形状的有限实数 float64 数组（拒绝 bool / 字符串 / 复数 / MaskedArray）。"""
    if isinstance(obj, np.ma.MaskedArray):
        raise ValueError(f"{name} must not be a MaskedArray.")
    reject_booleans(obj, name)
    if isinstance(obj, np.ndarray):
        if obj.shape != shape:
            raise ValueError(f"{name} must have shape {shape}, got {obj.shape}.")
        if obj.dtype == object:
            flat = [as_finite_float(x, name) for x in obj.flat]
            return np.array(flat, dtype=np.float64).reshape(shape)
        if obj.dtype.kind not in ("i", "u", "f") or obj.dtype == np.bool_:
            raise ValueError(f"{name} must have real numeric dtype, got {obj.dtype}.")
        arr = obj.astype(np.float64, copy=True)
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"{name} contains non-finite values.")
        return arr
    try:
        raw = np.asarray(obj, dtype=object)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a numeric array: {exc}") from exc
    if raw.shape != shape:
        raise ValueError(f"{name} must have shape {shape}, got {raw.shape}.")
    flat = [as_finite_float(x, name) for x in raw.flat]
    return np.array(flat, dtype=np.float64).reshape(shape)


def validate_rotation_matrix(R: Any, *, atol: float = 1e-5) -> np.ndarray:
    """校验 3x3 右手正交旋转矩阵 SO(3)，返回 float64 副本。"""
    arr = np.asarray(R, dtype=np.float64)
    if arr.shape != (3, 3):
        raise ValueError(f"Expected 3x3 rotation matrix, got shape {arr.shape}.")
    if not np.all(np.isfinite(arr)):
        raise ValueError("Rotation matrix contains non-finite values (NaN or Inf).")
    ortho_err = float(np.max(np.abs(arr.T @ arr - np.eye(3))))
    if ortho_err > atol:
        raise ValueError(f"Matrix is not orthonormal: max|R^T R - I| = {ortho_err:.3e} > {atol}.")
    det = float(np.linalg.det(arr))
    if abs(det - 1.0) > atol:
        raise ValueError(f"Matrix determinant must be +1 (proper rotation), got det = {det:.6f}.")
    return arr.copy()


def so3_orthogonality_metrics(R: Any) -> dict[str, float]:
    """返回 ``||R^T R - I||_F`` 与 ``|det(R) - 1|``。"""
    Rm = as_float_array(R, (3, 3), "rotation matrix R")
    det_val = float(np.linalg.det(Rm))
    return {
        "orthogonality_fro_err": float(np.linalg.norm(Rm.T @ Rm - np.eye(3), ord="fro")),
        "det": det_val,
        "det_err": abs(det_val - 1.0),
    }


# ---------------------------------------------------------------------------
# 四元数 [qx, qy, qz, qw]
# ---------------------------------------------------------------------------


def normalize_quat_xyzw(quat: Sequence[float] | np.ndarray, *, name: str = "quat_xyzw") -> np.ndarray:
    q = as_finite_vec(quat, 4, name)
    scale = float(np.max(np.abs(q)))
    if not math.isfinite(scale) or scale == 0.0:
        raise ValueError(f"{name} has zero norm: {q.tolist()}")
    qs = q / scale
    n = float(np.linalg.norm(qs))
    if not math.isfinite(n) or n <= 1e-12 or (scale <= 1.0 and scale * n <= 1e-12):
        raise ValueError(f"{name} has near-zero norm: {q.tolist()}")
    return (qs / n).astype(np.float64)


def align_quat_hemisphere(q_ref: np.ndarray, q_target: np.ndarray) -> tuple[np.ndarray, bool]:
    """把 ``q_target`` 翻到与 ``q_ref`` 同半球，返回 ``(q, flipped)``。"""
    qr, qt = normalize_quat_xyzw(q_ref, name="q_ref"), normalize_quat_xyzw(q_target, name="q_target")
    return ((-qt).astype(np.float64), True) if float(np.dot(qr, qt)) < 0.0 else (qt, False)


def quat_geodesic_angle_rad(q1: np.ndarray, q2: np.ndarray) -> float:
    a, b = normalize_quat_xyzw(q1, name="q1"), normalize_quat_xyzw(q2, name="q2")
    if float(np.dot(a, b)) < 0.0:
        b = -b
    return float(4.0 * math.atan2(float(np.linalg.norm(a - b)), float(np.linalg.norm(a + b))))


def quat_geodesic_angle_deg(q1: np.ndarray, q2: np.ndarray) -> float:
    return math.degrees(quat_geodesic_angle_rad(q1, q2))


def quat_mul_xyzw(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    x1, y1, z1, w1 = normalize_quat_xyzw(q1, name="q1")
    x2, y2, z2, w2 = normalize_quat_xyzw(q2, name="q2")
    return normalize_quat_xyzw(np.array([
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2, w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2, w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
    ], dtype=np.float64), name="quat_mul")


def quat_slerp_xyzw(q1: np.ndarray, q2: np.ndarray, t: float) -> np.ndarray:
    """最短弧 SLERP（含 180° 奇异分支的确定性转轴）。"""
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
        for c in axis:
            if abs(float(c)) > 1e-12:
                axis = -axis if c < 0.0 else axis
                break
        return align_quat_hemisphere(a, quat_mul_xyzw(rotvec_to_quat_xyzw(axis * (math.pi * alpha)), a))[0]
    return normalize_quat_xyzw((math.sin((1.0 - alpha) * theta) * a + math.sin(alpha * theta) * b) / sin_t, name="slerp")


def quat_xyzw_to_rotmat(quat_xyzw: Sequence[float] | np.ndarray) -> np.ndarray:
    x, y, z, w = normalize_quat_xyzw(quat_xyzw, name="quat_xyzw")
    return np.array([
        [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
        [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
        [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
    ], dtype=np.float64)


def rotmat_to_quat_xyzw(rotmat: np.ndarray) -> np.ndarray:
    """Shepperd 数值稳定算法：3x3 旋转矩阵 → 单位四元数。"""
    R = np.asarray(rotmat, dtype=np.float64)
    if R.shape != (3, 3) or not np.all(np.isfinite(R)):
        raise ValueError(f"rotmat must be finite (3, 3), got shape={R.shape}")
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


def rotvec_to_quat_xyzw(rotvec: Sequence[float] | np.ndarray) -> np.ndarray:
    rv = as_finite_vec(rotvec, 3, "rotvec")
    ang = float(np.linalg.norm(rv))
    if ang < 1e-12:
        return np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
    axis, s = rv / ang, math.sin(0.5 * ang)
    return normalize_quat_xyzw(np.array([axis[0] * s, axis[1] * s, axis[2] * s, math.cos(0.5 * ang)], dtype=np.float64))


# ---------------------------------------------------------------------------
# 旋转矩阵：RPY / 轴角 / 旋转向量 / 测地角
# ---------------------------------------------------------------------------


def rpy_to_rotmat(roll: float, pitch: float, yaw: float) -> np.ndarray:
    """URDF ``<origin rpy>`` 约定：``Rz(yaw) @ Ry(pitch) @ Rx(roll)``（弧度）。"""
    r, p, y = float(roll), float(pitch), float(yaw)
    if not (math.isfinite(r) and math.isfinite(p) and math.isfinite(y)):
        raise ValueError(f"Non-finite Euler angles: ({roll}, {pitch}, {yaw}).")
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


def axis_angle_to_rotmat(axis: Sequence[float] | np.ndarray, angle_rad: float) -> np.ndarray:
    """罗德里格斯公式（转轴自动单位化）。"""
    theta = float(angle_rad)
    if not math.isfinite(theta):
        raise ValueError(f"Non-finite rotation angle: {angle_rad}.")
    if theta == 0.0:
        return np.eye(3, dtype=np.float64)
    a = np.asarray(axis, dtype=np.float64)
    if a.shape != (3,) or not np.all(np.isfinite(a)):
        raise ValueError(f"Axis must be a finite 3-vector, got {axis!r}.")
    norm = float(np.linalg.norm(a))
    if norm <= 1e-12:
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
    """SO(3) 对数映射 ``axis * angle``（``canonicalize_pi_axis=True`` 时在 180° 分支固定轴符号）。"""
    sv = 0.5 * np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]], dtype=np.float64)
    st = float(np.linalg.norm(sv))
    ct = max(-1.0, min(1.0, 0.5 * (float(np.trace(R)) - 1.0)))
    theta = math.atan2(st, ct)
    if theta < 1e-12:
        return np.zeros(3, dtype=np.float64) if not canonicalize_pi_axis else sv.copy()
    if (ct >= 0.0 or st > 1e-6) if canonicalize_pi_axis else (st > 1e-8):
        return np.zeros(3, dtype=np.float64) if st == 0.0 else (theta / st) * sv
    B = R + np.eye(3, dtype=np.float64)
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


def geodesic_angle_deg(R_a: np.ndarray, R_b: np.ndarray) -> float:
    """两旋转矩阵间的 SO(3) 测地角（度），atan2 形式在 0° / 180° 附近保持满精度。"""
    Ra, Rb = validate_rotation_matrix(R_a), validate_rotation_matrix(R_b)
    R_err = Ra.T @ Rb
    sin_vec = 0.5 * np.array([R_err[2, 1] - R_err[1, 2], R_err[0, 2] - R_err[2, 0], R_err[1, 0] - R_err[0, 1]])
    return math.degrees(math.atan2(float(np.linalg.norm(sin_vec)), 0.5 * (float(np.trace(R_err)) - 1.0)))


def geodesic_angle_deg_batch(R_a: np.ndarray, R_b: np.ndarray) -> np.ndarray:
    """批量 SO(3) 测地角（度），输入形状 ``(..., 3, 3)``。"""
    R_rel = np.matmul(np.swapaxes(R_a, -1, -2), R_b)
    tr = R_rel[..., 0, 0] + R_rel[..., 1, 1] + R_rel[..., 2, 2]
    return np.degrees(np.arccos(np.clip((tr - 1.0) * 0.5, -1.0, 1.0)))


# ---------------------------------------------------------------------------
# 列优先 6D 旋转
# ---------------------------------------------------------------------------


def rotmat_to_rot6d_col_major(R: Any) -> np.ndarray:
    """旋转矩阵前两列按列优先展平：``[r00, r10, r20, r01, r11, r21]``。"""
    reject_booleans(R, "rotation matrix R")
    Rm = validate_rotation_matrix(R)
    return np.concatenate([Rm[:, 0], Rm[:, 1]]).astype(np.float64)


def rot6d_col_major_to_rotmat(
    rot6d: Any,
    *,
    eps: float = 1e-8,
    norm_eps: float | None = None,
    collinear_eps: float | None = None,
) -> np.ndarray:
    """尺度无关两遍 Gram-Schmidt + 叉乘，还原严格 SO(3)。

    - ``norm_eps``：原始列最小范数下限（未传时取 ``eps``）；
    - ``collinear_eps``：两列夹角正弦 ``|sin(theta)|`` 下限（未传时取 ``eps``；真机预置与 C1 传 ``1e-6``）。
    """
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
    a2_unit = a2 / n2_raw  # 先单位化再投影，使共线检测严格尺度无关
    u2 = a2_unit - float(np.dot(b1, a2_unit)) * b1
    n2 = float(np.linalg.norm(u2))
    if not math.isfinite(n2) or n2 < sin_tol:
        raise ValueError(f"Collinear or degenerate rot6d second column (sin_theta={n2:.3e} < {sin_tol:.1e}).")
    b2 = u2 / n2
    u2_re = b2 - float(np.dot(b1, b2)) * b1  # 二次正交修正，近共线输入也收敛到机器精度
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


def rot6d_col_major_to_rotmat_batch(rot6d: np.ndarray, *, input_ortho_tol: float = 1e-3) -> np.ndarray:
    """批量版：``(..., 6)`` → ``(..., 3, 3)``，并拒绝明显非正交的输入。"""
    arr = np.asarray(rot6d, dtype=np.float64)
    if arr.shape[-1] != 6:
        raise ValueError(f"Expected last dim 6 for rot6d, got shape={arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError("Non-finite values detected in rot6d array.")
    c0_raw, c1_raw = arr[..., 0:3], arr[..., 3:6]
    n0 = np.linalg.norm(c0_raw, axis=-1, keepdims=True)
    n1 = np.linalg.norm(c1_raw, axis=-1, keepdims=True)
    if np.any(n0 < 1e-6) or np.any(n1 < 1e-6):
        raise ValueError("Degenerate near-zero column in rot6d input.")
    dot_raw = np.abs(np.sum((c0_raw / n0) * (c1_raw / n1), axis=-1))
    norm_err = np.maximum(np.abs(n0[..., 0] - 1.0), np.abs(n1[..., 0] - 1.0))
    if np.any(norm_err > input_ortho_tol) or np.any(dot_raw > input_ortho_tol):
        raise ValueError(
            f"Input rot6d violates orthonormality tolerance ({input_ortho_tol}): "
            f"max_norm_err={float(np.max(norm_err)):.3e}, max_dot={float(np.max(dot_raw)):.3e}"
        )
    b0 = c0_raw / n0
    b1 = c1_raw
    for _ in range(2):  # 两遍 Gram-Schmidt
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


# ---------------------------------------------------------------------------
# SE(3)
# ---------------------------------------------------------------------------


def make_se3(R: Any, p: Any) -> np.ndarray:
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = np.asarray(R, dtype=np.float64).reshape(3, 3)
    T[:3, 3] = np.asarray(p, dtype=np.float64).reshape(3)
    return T


def invert_se3(T: np.ndarray) -> np.ndarray:
    Tm = np.asarray(T, dtype=np.float64).reshape(4, 4)
    Rt = Tm[:3, :3].T
    out = np.eye(4, dtype=np.float64)
    out[:3, :3] = Rt
    out[:3, 3] = -(Rt @ Tm[:3, 3])
    return out


def pose_to_se3(pos: Any, quat_xyzw: Any) -> np.ndarray:
    return make_se3(quat_xyzw_to_rotmat(quat_xyzw), as_finite_vec(pos, 3, "pos"))
