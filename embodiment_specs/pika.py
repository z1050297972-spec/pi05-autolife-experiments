"""松灵 Pika 采集端固件内置偏置、原始传感器通道标识与规范指尖系 ``E*`` 刚体转换（零磁盘 I/O）。"""

from __future__ import annotations

from typing import Any

import numpy as np

from embodiment_specs.types import ArmSide, validate_side
from rigid_body import attach_distal_frame, detach_distal_frame
from se3_math import (
    as_float_array,
    freeze_array,
    make_validated_se3,
    validate_rotation_matrix,
)

# 松灵 three_locator_node 发布 /pika_pose_{l,r} 前已在驱动内部右乘该标称偏置，下游禁止重复叠加。
THREE_LOCATOR_BAKED_RPY_DEG: tuple[float, float, float] = (0.0, 70.0, 180.0)
THREE_LOCATOR_BAKED_TRANS_M: np.ndarray = freeze_array([0.172, 0.0, -0.076])

R_PIKA_FROM_CANONICAL: np.ndarray = freeze_array(np.eye(3, dtype=np.float64))

# 距指尖最前缘（distal_tip）沿 -X_{E*} 后退量，12.5 mm 对齐 AutoLife 25.00 mm 接触垫中点。
DEFAULT_PAD_CENTER_SETBACK_M: float = 0.0125
REFERENCE_SETBACK_M: dict[str, float] = {
    "distal_tip": 0.0,
    "pad_bbox_center": DEFAULT_PAD_CENTER_SETBACK_M,
    "pad_area_centroid": 0.014617,
}

HEAD_RAW_CHANNEL: str = "camera/color/pikaDepthCamera_h"
LEFT_RAW_CHANNEL: str = "camera/color/pikaDepthCamera_l"
RIGHT_RAW_CHANNEL: str = "camera/color/pikaDepthCamera_r"
HEAD_POSE_CHANNEL: str = "localization/pose/pika_h"
LEFT_POSE_CHANNEL: str = "localization/pose/pika_l"
RIGHT_POSE_CHANNEL: str = "localization/pose/pika_r"
LEFT_GRIPPER_CHANNEL: str = "gripper/encoder/pika_l"
RIGHT_GRIPPER_CHANNEL: str = "gripper/encoder/pika_r"

PIKA_HEAD_COLOR_FRAME = "camera_h_color_optical_frame"
PIKA_HEAD_COLOR_TOPIC = "/camera_h/color/image_raw"
PIKA_HEAD_POSE_TOPIC = "/pika_pose_h"
PIKA_WORLD_FRAME = "base_link"

PIKA_LIVE_POSE_TOPICS: dict[ArmSide, str] = {
    "left": "/pika_pose_l",
    "right": "/pika_pose_r",
}


def get_pika_canonical_rotation(side: str = "left") -> np.ndarray:
    """返回 Pika 端常数旋转外参 ``R_{pika <- E*}`` 的可写副本。"""
    validate_side(side)
    return R_PIKA_FROM_CANONICAL.copy()


def get_nominal_pika_canonical_transform(
    side: str = "left",
    *,
    t_override_m: Any | None = None,
) -> np.ndarray:
    """返回 Pika 驱动输出系到规范指尖系 ``E*`` 的 4x4 外参 ``T_{pika <- E*}``（缺省平移为零残差）。"""
    valid_side = validate_side(side)
    R_pe = get_pika_canonical_rotation(valid_side)
    t_pe = (
        np.zeros(3, dtype=np.float64)
        if t_override_m is None
        else as_float_array(t_override_m, (3,), "t_override_m")
    )
    return make_validated_se3(R_pe, t_pe)


def pika_pose_to_canonical(
    T_W_pika: Any,
    side: str = "left",
    *,
    T_pika_E: Any | None = None,
) -> np.ndarray:
    validate_side(side)
    T_pe = get_nominal_pika_canonical_transform(side) if T_pika_E is None else T_pika_E
    return attach_distal_frame(T_W_pika, T_pe)


def canonical_pose_to_pika(
    T_W_E: Any,
    side: str = "left",
    *,
    T_pika_E: Any | None = None,
) -> np.ndarray:
    validate_side(side)
    T_pe = get_nominal_pika_canonical_transform(side) if T_pika_E is None else T_pika_E
    return detach_distal_frame(T_W_E, T_pe)


def pika_rot_to_canonical(R_W_pika: Any, side: str = "left") -> np.ndarray:
    R_wp = validate_rotation_matrix(R_W_pika)
    return validate_rotation_matrix(R_wp @ get_pika_canonical_rotation(side))


def canonical_rot_to_pika(R_W_E: Any, side: str = "left") -> np.ndarray:
    R_we = validate_rotation_matrix(R_W_E)
    return validate_rotation_matrix(R_we @ get_pika_canonical_rotation(side).T)


__all__ = [
    "DEFAULT_PAD_CENTER_SETBACK_M",
    "HEAD_POSE_CHANNEL",
    "HEAD_RAW_CHANNEL",
    "LEFT_GRIPPER_CHANNEL",
    "LEFT_POSE_CHANNEL",
    "LEFT_RAW_CHANNEL",
    "PIKA_HEAD_COLOR_FRAME",
    "PIKA_HEAD_COLOR_TOPIC",
    "PIKA_HEAD_POSE_TOPIC",
    "PIKA_LIVE_POSE_TOPICS",
    "PIKA_WORLD_FRAME",
    "REFERENCE_SETBACK_M",
    "RIGHT_GRIPPER_CHANNEL",
    "RIGHT_POSE_CHANNEL",
    "RIGHT_RAW_CHANNEL",
    "R_PIKA_FROM_CANONICAL",
    "THREE_LOCATOR_BAKED_RPY_DEG",
    "THREE_LOCATOR_BAKED_TRANS_M",
    "canonical_pose_to_pika",
    "canonical_rot_to_pika",
    "get_nominal_pika_canonical_transform",
    "get_pika_canonical_rotation",
    "pika_pose_to_canonical",
    "pika_rot_to_canonical",
]
