"""确定性虚拟时钟与轻量数值/位姿边界守卫（底层几何与校验一律复用 ``se3_math``）。"""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np

from se3_math.quaternion import quat_xyzw_to_rotmat
from se3_math.se3_transform import make_se3, se3_error, validate_se3
from se3_math.validators import as_finite_float, as_finite_int, as_finite_vec, reject_booleans

__all__ = [
    "VirtualClock",
    "is_bool_like",
    "parse_finite_vec",
    "pose_to_se3_strict",
    "req_finite_float",
    "req_strict_int",
    "se3_error_tuple",
    "validate_se3_matrix",
]


def is_bool_like(v: Any) -> bool:
    """判断是否为 Python ``bool`` 或 ``np.bool_``。"""
    return isinstance(v, (bool, np.bool_))


def req_strict_int(
    value: Any,
    name: str,
    *,
    min_val: int | None = None,
    max_val: int | None = None,
) -> int:
    """严格校验精确整数及上下界（基于 ``se3_math.validators.as_finite_int``）。"""
    iv = as_finite_int(value, name)
    if min_val is not None and iv < min_val:
        raise ValueError(f"{name}={iv} must be >= {min_val}.")
    if max_val is not None and iv > max_val:
        raise ValueError(f"{name}={iv} must be <= {max_val}.")
    return iv


def req_finite_float(
    value: Any,
    name: str,
    *,
    min_val: float | None = None,
    max_val: float | None = None,
) -> float:
    """严格校验有限实数标量及上下界（拒绝 ndarray 与 bool，基于 ``se3_math.validators.as_finite_float``）。"""
    if isinstance(value, np.ndarray):
        raise ValueError(f"{name} must be finite real, got {type(value).__name__}: {value!r}")
    fv = as_finite_float(value, name)
    if min_val is not None and fv < min_val:
        raise ValueError(f"{name}={fv} must be >= {min_val}.")
    if max_val is not None and fv > max_val:
        raise ValueError(f"{name}={fv} must be <= {max_val}.")
    return fv


def parse_finite_vec(value: Any, length: int, name: str) -> np.ndarray:
    """严格校验定长有限实数一维向量（拒绝 MaskedArray 与 bool）。"""
    if isinstance(value, np.ma.MaskedArray):
        raise ValueError(f"{name} must not be a MaskedArray.")
    reject_booleans(value, name)
    return as_finite_vec(value, length, name)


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


def pose_to_se3_strict(pos: Sequence[float] | np.ndarray, quat_xyzw: Sequence[float] | np.ndarray) -> np.ndarray:
    """将位置与严格单位四元数 ``[qx, qy, qz, qw]``（``|norm - 1| <= 1e-4``）构造为 4x4 SE(3)。"""
    q = parse_finite_vec(quat_xyzw, 4, "quat_xyzw")
    qn = float(np.linalg.norm(q))
    if not (abs(qn - 1.0) <= 1e-4):
        raise ValueError(f"quat_xyzw must be unit-length (|norm-1|<=1e-4), got norm={qn:.6g}")
    return make_se3(quat_xyzw_to_rotmat(q), parse_finite_vec(pos, 3, "pos"))


class VirtualClock:
    """确定性离线虚拟单调/挂钟时钟，支持 ``robot_safety`` 执行器节拍推进。"""

    def __init__(
        self,
        *,
        start_mono_ns: int = 100_000_000_000,
        start_wall_ns: int = 1_797_702_252_000_000_000,
    ) -> None:
        self.mono_ns = req_strict_int(start_mono_ns, "start_mono_ns", min_val=0)
        self.wall_ns = req_strict_int(start_wall_ns, "start_wall_ns", min_val=0)

    def monotonic_ns(self) -> int:
        return self.mono_ns

    def wall_ns_now(self) -> int:
        return self.wall_ns

    def sleep(self, dt_s: float) -> None:
        dt = req_finite_float(dt_s, "dt_s", min_val=0.0)
        if dt > 0.0:
            dn = int(round(dt * 1e9))
            self.mono_ns += dn
            self.wall_ns += dn
