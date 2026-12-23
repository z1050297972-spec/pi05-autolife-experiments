"""双臂夹爪绝对开合度 ``g ∈ [0, 1]`` 的校验、截断与物理开度线性归一化（纯 NumPy）。"""

from __future__ import annotations

from typing import Any

import numpy as np

from se3_math.validators import as_finite_float, reject_booleans

DEFAULT_PIKA_MAX_OPEN_M: float = 0.0967
ARM_OFFSETS: tuple[int, int] = (0, 10)  # 左臂 [0:10]，右臂 [10:20]


def parse_gripper_01(value: Any, name: str, *, clip: bool = False) -> tuple[float, bool]:
    """校验绝对夹爪值 ∈ ``[0, 1]``；``clip=True`` 时截断并返回 ``(值, 是否截断)``。"""
    reject_booleans(value, name)
    if not isinstance(value, (int, float, np.integer, np.floating)):
        raise ValueError(f"{name} must be a finite real number, got {type(value).__name__}.")
    fv = as_finite_float(value, name)
    if 0.0 <= fv <= 1.0:
        return fv, False
    if clip:
        return min(1.0, max(0.0, fv)), True
    raise ValueError(f"{name} must be in [0, 1], got {fv!r}.")


def normalize_gripper_01(
    distance_m: float,
    *,
    max_open_m: float = DEFAULT_PIKA_MAX_OPEN_M,
    min_close_m: float = 0.0,
    clip: bool = True,
) -> float:
    """将物理夹爪开度（米）线性归一化到绝对开合度 ``g ∈ [0, 1]``（0=全闭，1=全开）。"""
    d = as_finite_float(distance_m, "distance_m")
    hi = as_finite_float(max_open_m, "max_open_m")
    lo = as_finite_float(min_close_m, "min_close_m")
    if hi <= lo:
        raise ValueError(f"max_open_m ({hi}) must be strictly greater than min_close_m ({lo}).")
    g = (d - lo) / (hi - lo)
    if clip:
        return min(1.0, max(0.0, g))
    if not (0.0 <= g <= 1.0):
        raise ValueError(f"Normalized gripper {g} outside [0, 1] for distance_m={d}.")
    return g


__all__ = [
    "ARM_OFFSETS",
    "DEFAULT_PIKA_MAX_OPEN_M",
    "normalize_gripper_01",
    "parse_gripper_01",
]
