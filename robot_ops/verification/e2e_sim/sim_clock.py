"""确定性虚拟时钟与位姿边界守卫（底层几何与校验一律委托 ``se3_math``）。"""

from __future__ import annotations

from typing import Any

import numpy as np

from se3_math import (
    as_finite_float,
    as_finite_int,
    pose_to_se3_strict,
    se3_error,
    validate_se3,
)

__all__ = [
    "VirtualClock",
    "pose_to_se3_strict",
    "se3_error_tuple",
    "validate_se3_matrix",
]


def validate_se3_matrix(T: Any, name: str = "SE(3) matrix") -> np.ndarray:
    """严格校验 4x4 SE(3) 矩阵（委托 ``se3_math.validate_se3``，放宽正交容差至 1e-4）。"""
    try:
        return validate_se3(T, atol=1e-4)
    except ValueError as exc:
        raise ValueError(f"{name}: {exc}") from exc


def se3_error_tuple(T_target: np.ndarray, T_actual: np.ndarray) -> tuple[float, float]:
    """返回两个 SE(3) 位姿间的位置误差（mm）与测地旋转误差（deg）。"""
    err = se3_error(T_target, T_actual)
    return float(err["pos_err_mm"]), float(err["rot_err_deg"])


class VirtualClock:
    """确定性离线虚拟单调/挂钟时钟，支持 ``robot_safety`` 执行器节拍推进。"""

    def __init__(
        self,
        *,
        start_mono_ns: int = 100_000_000_000,
        start_wall_ns: int = 1_797_702_252_000_000_000,
    ) -> None:
        self.mono_ns = as_finite_int(start_mono_ns, "start_mono_ns", min_val=0)
        self.wall_ns = as_finite_int(start_wall_ns, "start_wall_ns", min_val=0)

    def monotonic_ns(self) -> int:
        return self.mono_ns

    def wall_ns_now(self) -> int:
        return self.wall_ns

    def sleep(self, dt_s: float) -> None:
        dt = as_finite_float(dt_s, "dt_s", min_val=0.0)
        if dt > 0.0:
            dn = int(round(dt * 1e9))
            self.mono_ns += dn
            self.wall_ns += dn
