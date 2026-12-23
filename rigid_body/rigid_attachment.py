"""通用刚体固连（rigid attachment）参考系换算与局部增量相似变换算子（纯 NumPy）。

设参考系为 ``ref``，机器人连杆接口系为 ``body``，其上固连的远端规范参考系为 ``distal``，
常数刚体偏置为 ``T_{body <- distal}``：
- 右乘进入远端系：``T_{ref <- distal} = T_{ref <- body} @ T_{body <- distal}``；
- 逆退回连杆系：``T_{ref <- body} = T_{ref <- distal} @ inv(T_{body <- distal})``；
- 远端局部增量相似变换：
  ``T_{ref <- body}^{cmd} = T_{ref <- body} @ T_{body <- distal} @ Delta_T_{distal} @ inv(T_{body <- distal})``。
"""

from __future__ import annotations

from typing import Any

import numpy as np

from rigid_body.autolife_extrinsics import ArmSide, validate_side
from se3_math.rotation_matrix import validate_rotation_matrix
from se3_math.se3_transform import invert_validated_se3, validate_se3

# 松灵 three_locator_node 驱动在发布 /pika_pose_l, /pika_pose_r 前已内置右乘：
# M_rot(roll=0, pitch=+70°, yaw=180°) 与 M_trans(+0.172, 0, -0.076) m，禁止二次叠加。
THREE_LOCATOR_BAKED_RPY_DEG: tuple[float, float, float] = (0.0, 70.0, 180.0)
THREE_LOCATOR_BAKED_TRANS_M: tuple[float, float, float] = (0.172, 0.0, -0.076)

R_PIKA_FROM_CANONICAL: np.ndarray = np.eye(3, dtype=np.float64)
R_PIKA_FROM_CANONICAL.setflags(write=False)


def get_pika_canonical_rotation(side: ArmSide) -> np.ndarray:
    """返回松灵 Pika 端常数旋转外参 ``R_{pika <- E*}``（左右手标称值均为 ``I_3``）。"""
    validate_side(side)
    return R_PIKA_FROM_CANONICAL.copy()


def attach_distal_frame(T_ref_body: Any, T_body_distal: Any) -> np.ndarray:
    """右乘换参考点：``T_{ref <- distal} = T_{ref <- body} @ T_{body <- distal}``。"""
    T_rb = validate_se3(T_ref_body)
    T_bd = validate_se3(T_body_distal)
    return validate_se3(T_rb @ T_bd)


def detach_distal_frame(T_ref_distal: Any, T_body_distal: Any) -> np.ndarray:
    """逆退回连杆接口系：``T_{ref <- body} = T_{ref <- distal} @ inv(T_{body <- distal})``。"""
    T_rd = validate_se3(T_ref_distal)
    T_bd = validate_se3(T_body_distal)
    return validate_se3(T_rd @ invert_validated_se3(T_bd))


def conjugate_rigid_delta_se3(
    T_ref_body: Any,
    Delta_T_distal: Any,
    T_body_distal: Any,
) -> np.ndarray:
    """刚体末端局部增量相似变换：进远端系 → 右乘 ``Delta_T_distal`` → 退回连杆接口系。"""
    T_rb = validate_se3(T_ref_body)
    dT = validate_se3(Delta_T_distal)
    T_bd = validate_se3(T_body_distal)
    return validate_se3(T_rb @ T_bd @ dT @ invert_validated_se3(T_bd))


def conjugate_rigid_delta_rot(
    R_ref_body: Any,
    delta_R_distal: Any,
    R_body_distal: Any,
) -> np.ndarray:
    """纯旋转相似变换：``R_{ref <- body}^{cmd} = R_{ref <- body} @ R_{body <- distal} @ delta_R @ R_{body <- distal}^T``。"""
    R_rb = validate_rotation_matrix(R_ref_body)
    dR = validate_rotation_matrix(delta_R_distal)
    R_bd = validate_rotation_matrix(R_body_distal)
    return validate_rotation_matrix(R_rb @ R_bd @ dR @ R_bd.T)


__all__ = [
    "R_PIKA_FROM_CANONICAL",
    "THREE_LOCATOR_BAKED_RPY_DEG",
    "THREE_LOCATOR_BAKED_TRANS_M",
    "attach_distal_frame",
    "conjugate_rigid_delta_rot",
    "conjugate_rigid_delta_se3",
    "detach_distal_frame",
    "get_pika_canonical_rotation",
]
