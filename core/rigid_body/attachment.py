"""通用刚体固连（rigid attachment）参考系换算与远端局部增量相似变换算子（纯 NumPy）。"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from se3_math.rotation_matrix import validate_rotation_matrix
from se3_math.se3_transform import invert_se3, invert_validated_se3, validate_se3
from se3_math.validators import as_finite_float


def parallel_linkage_retraction(gap: float, *, length: float, offset: float) -> float:
    """对称平行四连杆相对零间距的轴向回缩，所有长度同单位，负值表示伸出。"""
    radius = as_finite_float(length, "length", min_val=0.)
    if radius == 0.:
        raise ValueError("length must be positive.")
    b = as_finite_float(offset, "offset", min_val=0., max_val=radius)
    half = .5 * as_finite_float(gap, "gap", min_val=0., max_val=2. * (radius + b))
    return math.sqrt(radius**2 - b**2) - math.sqrt(max(0., radius**2 - (half - b)**2))


def attach_distal_frame(T_ref_body: Any, T_body_distal: Any) -> np.ndarray:
    """右乘固连偏置进入远端系：``T_{ref <- distal} = T_{ref <- body} @ T_{body <- distal}``。"""
    T_rb = validate_se3(T_ref_body)
    T_bd = validate_se3(T_body_distal)
    return validate_se3(T_rb @ T_bd)


def detach_distal_frame(T_ref_distal: Any, T_body_distal: Any) -> np.ndarray:
    """右乘逆固连偏置退回刚体基准系：``T_{ref <- body} = T_{ref <- distal} @ inv(T_{body <- distal})``。"""
    T_rd = validate_se3(T_ref_distal)
    return validate_se3(T_rd @ invert_validated_se3(T_body_distal))


def conjugate_rigid_delta_se3(
    T_ref_body: Any,
    delta_T_distal: Any,
    T_body_distal: Any,
) -> np.ndarray:
    """通过共轭相似变换将远端局部 ``SE(3)`` 增量作用到刚体基准系：
    ``T_{ref <- body} @ T_{body <- distal} @ delta_T_distal @ inv(T_{body <- distal})``。
    """
    T_rb = validate_se3(T_ref_body)
    dT = validate_se3(delta_T_distal)
    T_bd = validate_se3(T_body_distal)
    return validate_se3(T_rb @ T_bd @ dT @ invert_se3(T_bd))


def conjugate_rigid_delta_rot(
    R_ref_body: Any,
    delta_R_distal: Any,
    R_body_distal: Any,
) -> np.ndarray:
    """通过正交共轭相似变换将远端局部 ``SO(3)`` 旋转增量作用到刚体基准系：
    ``R_{ref <- body} @ R_{body <- distal} @ delta_R_distal @ R_{body <- distal}^T``。
    """
    R_rb = validate_rotation_matrix(R_ref_body)
    dR = validate_rotation_matrix(delta_R_distal)
    R_bd = validate_rotation_matrix(R_body_distal)
    return validate_rotation_matrix(R_rb @ R_bd @ dR @ R_bd.T)


__all__ = [
    "attach_distal_frame",
    "conjugate_rigid_delta_rot",
    "conjugate_rigid_delta_se3",
    "detach_distal_frame",
    "parallel_linkage_retraction",
]
