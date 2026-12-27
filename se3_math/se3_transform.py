"""SE(3) 4x4 齐次刚体变换构造、校验、解析求逆、列优先 9D 编解码与位姿误差原语（纯 NumPy）。"""

from __future__ import annotations

import math
from typing import Any, Literal

import numpy as np

from se3_math.axis_angle import axis_angle_to_rotmat
from se3_math.quaternion import quat_xyzw_to_rotmat
from se3_math.rot6d import rot6d_col_major_to_rotmat, rotmat_to_rot6d_col_major
from se3_math.rotation_matrix import geodesic_angle_deg, project_to_so3, validate_rotation_matrix
from se3_math.validators import as_finite_float, as_finite_vec, as_float_array


def make_se3(R: Any, p: Any) -> np.ndarray:
    """轻量 ``SE(3)`` 构造：仅校验 ``R (3, 3)`` 与 ``p (3,)`` 为有限实数，跳过正交性检查。"""
    Rm = as_float_array(R, (3, 3), "R")
    pv = as_float_array(p, (3,), "p")
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = Rm
    T[:3, 3] = pv
    return T


def validate_se3(T: Any, *, atol: float = 1e-5) -> np.ndarray:
    """严格校验 ``4x4 SE(3)`` 齐次变换矩阵（``SO(3)`` 左上块 + 底行 ``[0, 0, 0, 1]``），返回 ``float64`` 副本。"""
    tol = as_finite_float(atol, "atol", min_val=0.0)
    arr = as_float_array(T, (4, 4), "SE(3) matrix")
    validate_rotation_matrix(arr[:3, :3], atol=tol)
    bottom_expected = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
    if not np.allclose(arr[3, :], bottom_expected, atol=tol, rtol=0.0):
        raise ValueError(f"Invalid SE(3) bottom row {arr[3, :].tolist()}; expected [0, 0, 0, 1].")
    arr[3, :] = bottom_expected
    return arr


def make_validated_se3(R: Any, t: Any) -> np.ndarray:
    """由合法 ``SO(3)`` 旋转矩阵 ``R`` 与有限三维平移向量 ``t`` 构造严格 ``4x4 SE(3)`` 矩阵。"""
    Rm = validate_rotation_matrix(R)
    tv = as_float_array(t, (3,), "translation vector t")
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = Rm
    T[:3, 3] = tv
    return T


def mean_se3(poses: Any) -> np.ndarray:
    """相邻刚体位姿等权平均，平移取算术均值，旋转使用弦距均值。"""
    matrices = [validate_se3(t) for t in poses]
    if not matrices:
        raise ValueError("Expected at least one pose")
    mean = np.mean(matrices, axis=0)
    if np.linalg.det(mean[:3, :3]) <= 1e-12:
        raise ValueError("Rotations are too dispersed for a local pose mean")
    return make_validated_se3(project_to_so3(mean[:3, :3]), mean[:3, 3])


def invert_se3(T: Any) -> np.ndarray:
    """轻量解析求逆 ``[[R^T, -R^T t], [0, 1]]``（调用方保证输入已处于 ``SE(3)`` 流形）。"""
    return _invert_matrix(as_float_array(T, (4, 4), "SE(3) matrix"))


def _invert_matrix(Tm: np.ndarray) -> np.ndarray:
    Rt = Tm[:3, :3].T
    out = np.eye(4, dtype=np.float64)
    out[:3, :3] = Rt
    out[:3, 3] = -(Rt @ Tm[:3, 3])
    return out


def invert_validated_se3(T: Any) -> np.ndarray:
    """先严格校验 ``validate_se3(T)`` 再解析求逆 ``[[R^T, -R^T t], [0, 1]]``。"""
    return _invert_matrix(validate_se3(T))


def pose_to_se3(
    pos: Any,
    quat_xyzw: Any,
    *,
    norm_metric: Literal["linf", "l2"] = "linf",
) -> np.ndarray:
    """由三维位置与四元数 ``[qx, qy, qz, qw]`` 构造 ``4x4 SE(3)`` 矩阵。"""
    return make_se3(quat_xyzw_to_rotmat(quat_xyzw, norm_metric=norm_metric), as_finite_vec(pos, 3, "pos"))


def pose_to_se3_strict(pos: Any, quat_xyzw: Any) -> np.ndarray:
    """将位置与严格单位四元数 ``[qx, qy, qz, qw]``（``|norm - 1| <= 1e-4``）构造为 4x4 SE(3)。"""
    q = as_finite_vec(quat_xyzw, 4, "quat_xyzw")
    qn = float(np.linalg.norm(q))
    if not (abs(qn - 1.0) <= 1e-4):
        raise ValueError(f"quat_xyzw must be unit-length (|norm-1|<=1e-4), got norm={qn:.6g}")
    return pose_to_se3(pos, q)


def se3_to_pose9d_col_major(T: Any) -> np.ndarray:
    """校验 ``SE(3)`` 后打包为列优先 9D 位姿 ``[x, y, z, r00, r10, r20, r01, r11, r21]``。"""
    Tm = validate_se3(T)
    return np.concatenate([Tm[:3, 3], rotmat_to_rot6d_col_major(Tm[:3, :3])]).astype(np.float64)


def pose9d_col_major_to_se3(
    pose9d: Any,
    *,
    eps: float = 1e-8,
    norm_eps: float | None = None,
    collinear_eps: float | None = None,
) -> np.ndarray:
    """将列优先 9D 位姿经双阈值 Gram-Schmidt 还原为严格 ``4x4 SE(3)``。"""
    v = as_float_array(pose9d, (9,), "pose9d")
    Rm = rot6d_col_major_to_rotmat(v[3:9], eps=eps, norm_eps=norm_eps, collinear_eps=collinear_eps)
    return make_validated_se3(Rm, v[0:3])


def se3_error(T_a: Any, T_b: Any) -> dict[str, float]:
    """计算两个合法 ``SE(3)`` 位姿间的欧氏位置误差（``m / mm``）与测地旋转角误差（``deg``）。"""
    Ta = validate_se3(T_a)
    Tb = validate_se3(T_b)
    pos_err_m = float(np.linalg.norm(Ta[:3, 3] - Tb[:3, 3]))
    rot_err_deg = float(geodesic_angle_deg(Ta[:3, :3], Tb[:3, :3]))
    return {
        "pos_err_m": pos_err_m,
        "pos_err_mm": pos_err_m * 1000.0,
        "rot_err_deg": rot_err_deg,
    }


def delta_se3_from_axis_angle(
    axis: Any,
    angle_deg: float,
    translation_m: Any = (0.0, 0.0, 0.0),
) -> np.ndarray:
    """由转轴、角度（度）与局部平移构造严格 ``4x4 SE(3)`` 局部变换增量。"""
    ax = as_float_array(axis, (3,), "rotation axis")
    ang = as_finite_float(angle_deg, "angle_deg")
    tv = as_float_array(translation_m, (3,), "translation_m")
    Rm = axis_angle_to_rotmat(ax, math.radians(ang))
    return make_validated_se3(Rm, tv)


__all__ = [
    "delta_se3_from_axis_angle",
    "invert_se3",
    "invert_validated_se3",
    "make_se3",
    "make_validated_se3",
    "mean_se3",
    "pose9d_col_major_to_se3",
    "pose_to_se3",
    "pose_to_se3_strict",
    "se3_error",
    "se3_to_pose9d_col_major",
    "validate_se3",
]
