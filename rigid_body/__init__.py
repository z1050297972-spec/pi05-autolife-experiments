"""``rigid_body`` —— 刚体固连与 AutoLife 310 机载零依赖核心导出。

IMPORTANT（机载同步边界）:
AutoLife 310 机载端只同步 ``rigid_body/{__init__.py, rigid_attachment.py, autolife_extrinsics.py}``，
仅依赖 Python 标准库、``numpy`` 与 ``se3_math``。
后续 Wave 2 新增的 URDF / STL / IK / 离线标定子模块**严禁**在本 ``__init__.py`` 顶层导入，
以免破坏机载零重依赖契约或引入缺失文件错误。
"""

from __future__ import annotations

from rigid_body.autolife_extrinsics import (
    AUTOLIFE_CANONICAL_TRANSLATION_M,
    AUTOLIFE_HEAD_FK_CHAIN,
    AUTOLIFE_LEG_WAIST_JOINTS,
    AUTOLIFE_NECK_JOINTS,
    AUTOLIFE_R_LINK_FROM_OPTICAL,
    AUTOLIFE_R_ROBOT_FROM_E_STAR,
    AUTOLIFE_T_HEAD_LINK_TO_OPTICAL,
    VALID_GRIPPER_REFS,
    ArmSide,
    GripperRef,
    compute_autolife_head_camera_pose,
    compute_autolife_head_camera_pose_analytic,
    get_autolife_T_robot_from_e_star,
    validate_gripper_ref,
    validate_side,
)
from rigid_body.rigid_attachment import (
    R_PIKA_FROM_CANONICAL,
    THREE_LOCATOR_BAKED_RPY_DEG,
    THREE_LOCATOR_BAKED_TRANS_M,
    attach_distal_frame,
    conjugate_rigid_delta_rot,
    conjugate_rigid_delta_se3,
    detach_distal_frame,
    get_pika_canonical_rotation,
)

__all__ = [
    "AUTOLIFE_CANONICAL_TRANSLATION_M",
    "AUTOLIFE_HEAD_FK_CHAIN",
    "AUTOLIFE_LEG_WAIST_JOINTS",
    "AUTOLIFE_NECK_JOINTS",
    "AUTOLIFE_R_LINK_FROM_OPTICAL",
    "AUTOLIFE_R_ROBOT_FROM_E_STAR",
    "AUTOLIFE_T_HEAD_LINK_TO_OPTICAL",
    "ArmSide",
    "GripperRef",
    "R_PIKA_FROM_CANONICAL",
    "THREE_LOCATOR_BAKED_RPY_DEG",
    "THREE_LOCATOR_BAKED_TRANS_M",
    "VALID_GRIPPER_REFS",
    "attach_distal_frame",
    "compute_autolife_head_camera_pose",
    "compute_autolife_head_camera_pose_analytic",
    "conjugate_rigid_delta_rot",
    "conjugate_rigid_delta_se3",
    "detach_distal_frame",
    "get_autolife_T_robot_from_e_star",
    "get_pika_canonical_rotation",
    "validate_gripper_ref",
    "validate_side",
]
