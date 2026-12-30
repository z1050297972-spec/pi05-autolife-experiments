"""``rigid_body`` —— 通用刚体附着/共轭变换与串联关节链解析正运动学原语包（仅依赖标准库、NumPy 与 ``se3_math``）。"""

from __future__ import annotations

from rigid_body.attachment import (
    attach_distal_frame,
    conjugate_rigid_delta_rot,
    conjugate_rigid_delta_se3,
    detach_distal_frame,
    parallel_linkage_retraction,
)
from rigid_body.serial_chain import (
    JointKind,
    SerialJointSpec,
    forward_kinematics_serial_chain,
)

__all__ = [
    "JointKind",
    "SerialJointSpec",
    "attach_distal_frame",
    "conjugate_rigid_delta_rot",
    "conjugate_rigid_delta_se3",
    "detach_distal_frame",
    "forward_kinematics_serial_chain",
    "parallel_linkage_retraction",
]
