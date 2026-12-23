"""异构末端坐标系对齐到规范指尖系 ``E*``（+X 前 / +Y 左 / +Z 上，纯 NumPy）。

统一封装 Pika（``R_{pika <- E*} = I_3``）与 AutoLife 310（``R_{robot <- E*} = Rx(+90°)``）
双端常数外参组装、正反坐标系转换与 ``SE(3)`` / ``SO(3)`` 相似变换，内部直接复用
``rigid_body.rigid_attachment`` 与 ``rigid_body.autolife_extrinsics``。
"""

from __future__ import annotations

from typing import Any

import numpy as np

from relative_pose.contract_20d import ArmSide, validate_gripper_ref, validate_side
from rigid_body.autolife_extrinsics import (
    AUTOLIFE_R_ROBOT_FROM_E_STAR as R_AUTOLIFE_FROM_CANONICAL,
    get_autolife_T_robot_from_e_star,
)
from rigid_body.rigid_attachment import (
    attach_distal_frame,
    conjugate_rigid_delta_rot,
    conjugate_rigid_delta_se3,
    detach_distal_frame,
)
from se3_math.rotation_matrix import validate_rotation_matrix
from se3_math.se3_transform import make_validated_se3, validate_se3
from se3_math.validators import as_float_array

# 松灵 three_locator_node 驱动在发布 /pika_pose_l, /pika_pose_r 前已内置右乘：
# M_rot(roll=0, pitch=+70°, yaw=180°) 与 M_trans(+0.172, 0, -0.076) m，禁止二次叠加。
THREE_LOCATOR_BAKED_RPY_DEG: tuple[float, float, float] = (0.0, 70.0, 180.0)
THREE_LOCATOR_BAKED_TRANS_M: tuple[float, float, float] = (0.172, 0.0, -0.076)

R_PIKA_FROM_CANONICAL: np.ndarray = np.eye(3, dtype=np.float64)
R_PIKA_FROM_CANONICAL.setflags(write=False)


# ---------------------------------------------------------------------------
# 纯旋转对齐（SO(3)）
# ---------------------------------------------------------------------------


def get_pika_canonical_rotation(side: ArmSide) -> np.ndarray:
    """返回松灵 Pika 端常数旋转外参 ``R_{pika <- E*}``（左右手标称值均为 ``I_3``）。"""
    validate_side(side)
    return R_PIKA_FROM_CANONICAL.copy()


def get_autolife_canonical_rotation(side: ArmSide) -> np.ndarray:
    """返回 AutoLife 310 端常数旋转外参 ``R_{robot <- E*}``（左右手均为 ``Rx(+90°)``）。"""
    validate_side(side)
    return R_AUTOLIFE_FROM_CANONICAL.copy()


def pika_rot_to_canonical(R_world_pika: np.ndarray, side: ArmSide = "left") -> np.ndarray:
    """将 Pika 定位器朝向 ``R_{W <- pika}`` 右乘对齐到规范指尖朝向 ``R_{W <- E*}``。"""
    R_wp = validate_rotation_matrix(R_world_pika)
    return R_wp @ get_pika_canonical_rotation(side)


def canonical_rot_to_pika(R_world_canonical: np.ndarray, side: ArmSide = "left") -> np.ndarray:
    """将规范指尖朝向 ``R_{W <- E*}`` 还原为 Pika 坐标系朝向 ``R_{W <- pika}``。"""
    R_we = validate_rotation_matrix(R_world_canonical)
    return R_we @ get_pika_canonical_rotation(side).T


def autolife_rot_to_canonical(R_base_robot: np.ndarray, side: ArmSide = "left") -> np.ndarray:
    """将 AutoLife 310 手腕朝向 ``R_{B <- robot}`` 右乘对齐到规范指尖朝向 ``R_{B <- E*}``。"""
    R_br = validate_rotation_matrix(R_base_robot)
    return R_br @ get_autolife_canonical_rotation(side)


def canonical_rot_to_autolife(R_base_canonical: np.ndarray, side: ArmSide = "left") -> np.ndarray:
    """将规范指尖朝向 ``R_{B <- E*}`` 还原为 AutoLife 310 手腕朝向 ``R_{B <- robot}``。"""
    R_be = validate_rotation_matrix(R_base_canonical)
    return R_be @ get_autolife_canonical_rotation(side).T


def apply_canonical_delta_rotation(
    R_base_robot: np.ndarray,
    delta_R_canonical: np.ndarray,
    side: ArmSide = "left",
) -> np.ndarray:
    """纯旋转相似变换：进 ``E*`` → 叠加局部旋转增量 ``delta_R`` → 退回 AutoLife 手腕。"""
    return conjugate_rigid_delta_rot(R_base_robot, delta_R_canonical, get_autolife_canonical_rotation(side))


# ---------------------------------------------------------------------------
# 刚体 SE(3) 外参组装与正反坐标换算
# ---------------------------------------------------------------------------


def get_autolife_canonical_transform(
    side: str,
    *,
    reference: str = "pad_bbox_center",
    t_override_m: Any | None = None,
) -> np.ndarray:
    """返回 AutoLife 310 手腕接口系到规范指尖系 ``E*`` 的 4x4 外参 ``T_{robot <- E*}``。"""
    valid_side = validate_side(side)
    valid_ref = validate_gripper_ref(reference)
    return get_autolife_T_robot_from_e_star(valid_side, reference=valid_ref, t_override_m=t_override_m)


def get_nominal_pika_canonical_transform(
    side: str = "left",
    *,
    t_override_m: Any | None = None,
) -> np.ndarray:
    """返回松灵 Pika 驱动输出系到规范指尖系 ``E*`` 的标称 4x4 外参 ``T_{pika <- E*}``。"""
    valid_side = validate_side(side)
    R_pe = get_pika_canonical_rotation(valid_side)
    t_pe = np.zeros(3, dtype=np.float64) if t_override_m is None else as_float_array(t_override_m, (3,), "t_override_m")
    return make_validated_se3(R_pe, t_pe)


def pika_pose_to_canonical(
    T_W_pika: Any,
    side: str = "left",
    *,
    T_pika_E: Any | None = None,
) -> np.ndarray:
    """松灵原始位姿 → 规范指尖系：``T_{W <- E*} = T_{W <- pika} @ T_{pika <- E*}``。"""
    valid_side = validate_side(side)
    T_pe = get_nominal_pika_canonical_transform(valid_side) if T_pika_E is None else validate_se3(T_pika_E)
    return attach_distal_frame(T_W_pika, T_pe)


def canonical_pose_to_pika(
    T_W_E: Any,
    side: str = "left",
    *,
    T_pika_E: Any | None = None,
) -> np.ndarray:
    """规范指尖系 → 松灵驱动系：``T_{W <- pika} = T_{W <- E*} @ inv(T_{pika <- E*})``。"""
    valid_side = validate_side(side)
    T_pe = get_nominal_pika_canonical_transform(valid_side) if T_pika_E is None else validate_se3(T_pika_E)
    return detach_distal_frame(T_W_E, T_pe)


def autolife_wrist_to_canonical(
    T_B_robot: Any,
    side: str,
    *,
    T_robot_E: Any | None = None,
    reference: str = "pad_bbox_center",
) -> np.ndarray:
    """AutoLife 手腕位姿 → 规范指尖系：``T_{B <- E*} = T_{B <- robot} @ T_{robot <- E*}``。"""
    valid_side = validate_side(side)
    T_re = (
        get_autolife_canonical_transform(valid_side, reference=reference)
        if T_robot_E is None
        else validate_se3(T_robot_E)
    )
    return attach_distal_frame(T_B_robot, T_re)


def canonical_to_autolife_wrist(
    T_B_E: Any,
    side: str,
    *,
    T_robot_E: Any | None = None,
    reference: str = "pad_bbox_center",
) -> np.ndarray:
    """规范指尖系 → AutoLife 目标手腕位姿：``T_{B <- robot} = T_{B <- E*} @ inv(T_{robot <- E*})``。"""
    valid_side = validate_side(side)
    T_re = (
        get_autolife_canonical_transform(valid_side, reference=reference)
        if T_robot_E is None
        else validate_se3(T_robot_E)
    )
    return detach_distal_frame(T_B_E, T_re)


def apply_canonical_delta_se3(
    T_ref_body: Any,
    Delta_T_E: Any,
    T_body_E: Any,
) -> np.ndarray:
    """通用 ``SE(3)`` 相似变换：进 ``E*`` → 右乘局部动作 ``Delta_T_E`` → 退回刚体接口系。"""
    return conjugate_rigid_delta_se3(T_ref_body, Delta_T_E, T_body_E)


def apply_canonical_delta_to_autolife_wrist(
    T_B_robot: Any,
    Delta_T_E: Any,
    side: str,
    *,
    T_robot_E: Any | None = None,
    reference: str = "pad_bbox_center",
) -> np.ndarray:
    """AutoLife 310 推理侧核心相似变换：由当前手腕位姿与 ``E*`` 局部增量反推目标手腕指令。"""
    valid_side = validate_side(side)
    T_re = (
        get_autolife_canonical_transform(valid_side, reference=reference)
        if T_robot_E is None
        else validate_se3(T_robot_E)
    )
    return conjugate_rigid_delta_se3(T_B_robot, Delta_T_E, T_re)


__all__ = [
    "R_AUTOLIFE_FROM_CANONICAL",
    "R_PIKA_FROM_CANONICAL",
    "THREE_LOCATOR_BAKED_RPY_DEG",
    "THREE_LOCATOR_BAKED_TRANS_M",
    "apply_canonical_delta_rotation",
    "apply_canonical_delta_se3",
    "apply_canonical_delta_to_autolife_wrist",
    "autolife_rot_to_canonical",
    "autolife_wrist_to_canonical",
    "canonical_pose_to_pika",
    "canonical_rot_to_autolife",
    "canonical_rot_to_pika",
    "canonical_to_autolife_wrist",
    "get_autolife_canonical_rotation",
    "get_autolife_canonical_transform",
    "get_nominal_pika_canonical_transform",
    "get_pika_canonical_rotation",
    "pika_pose_to_canonical",
    "pika_rot_to_canonical",
]
