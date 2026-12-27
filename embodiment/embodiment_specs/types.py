"""具身双臂侧别与平行夹爪规范接触参考点枚举及校验。"""

from __future__ import annotations

from typing import Literal, cast

ArmSide = Literal["left", "right"]
GripperRef = Literal["pad_bbox_center", "pad_area_centroid", "distal_tip"]

VALID_ARM_SIDES: tuple[ArmSide, ...] = ("left", "right")
VALID_GRIPPER_REFS: tuple[GripperRef, ...] = (
    "pad_bbox_center",
    "pad_area_centroid",
    "distal_tip",
)


def validate_side(side: str) -> ArmSide:
    if not isinstance(side, str) or side not in VALID_ARM_SIDES:
        raise ValueError(f"Unsupported arm side {side!r}; expected one of {VALID_ARM_SIDES}.")
    return cast(ArmSide, side)


def validate_gripper_ref(reference: str) -> GripperRef:
    if not isinstance(reference, str) or reference not in VALID_GRIPPER_REFS:
        raise ValueError(
            f"Unsupported gripper reference {reference!r}; expected one of {VALID_GRIPPER_REFS}."
        )
    return cast(GripperRef, reference)


__all__ = [
    "ArmSide",
    "GripperRef",
    "VALID_ARM_SIDES",
    "VALID_GRIPPER_REFS",
    "validate_gripper_ref",
    "validate_side",
]
