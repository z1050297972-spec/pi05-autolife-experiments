"""严格单调一维分段线性插值原语（支持正反双向插值与 ``[0, 1]`` 归一化映射，纯 NumPy）。"""

from __future__ import annotations

from dataclasses import InitVar, dataclass, field
import math
from typing import Any, Sequence

import numpy as np

from se3_math.validators import as_finite_float, as_strict_bool, bound_scalar, reject_booleans


def _parse_and_validate_knots(
    knots: Any,
    *,
    name: str,
) -> tuple[tuple[float, float], ...]:
    if isinstance(knots, (str, bytes, bytearray, np.ma.MaskedArray)) or knots is np.ma.masked:
        raise ValueError(f"{name} must be a sequence of (x, y) pairs.")
    if isinstance(knots, np.ndarray):
        reject_booleans(knots, name)
        if knots.ndim != 2 or knots.shape[1] != 2 or knots.shape[0] < 2:
            raise ValueError(f"{name} must contain at least 2 (x, y) points, got shape={knots.shape}.")
    elif not isinstance(knots, Sequence) or len(knots) < 2:
        raise ValueError(f"{name} must contain at least 2 (x, y) points.")

    parsed: list[tuple[float, float]] = []
    for idx, pair in enumerate(knots):
        if isinstance(pair, (str, bytes, bytearray, np.ma.MaskedArray)) or pair is np.ma.masked:
            raise ValueError(f"{name}[{idx}] must be an (x, y) pair, got {pair!r}.")
        if isinstance(pair, np.ndarray):
            reject_booleans(pair, f"{name}[{idx}]")
            if pair.ndim != 1 or pair.shape[0] != 2:
                raise ValueError(f"{name}[{idx}] must have length 2, got shape={pair.shape}.")
        elif not isinstance(pair, (tuple, list)) or len(pair) != 2:
            raise ValueError(f"{name}[{idx}] must be an (x, y) pair, got {pair!r}.")
        parsed.append(
            (
                as_finite_float(pair[0], f"{name}[{idx}].x"),
                as_finite_float(pair[1], f"{name}[{idx}].y"),
            )
        )

    for idx in range(len(parsed) - 1):
        if not (parsed[idx][0] < parsed[idx + 1][0]):
            raise ValueError(f"{name} requires strictly increasing x coordinates.")

    decreasing = parsed[1][1] < parsed[0][1]
    for idx in range(len(parsed) - 1):
        y0, y1 = parsed[idx][1], parsed[idx + 1][1]
        if decreasing:
            if not (y0 > y1):
                raise ValueError(f"{name} requires strictly monotonic y coordinates.")
        else:
            if not (y0 < y1):
                raise ValueError(f"{name} requires strictly monotonic y coordinates.")
    return tuple(parsed)


@dataclass(frozen=True)
class MonotonicPiecewiseLinear1D:
    """不可变一维严格单调分段线性双射曲线 ``y = f(x)``。

    要求节点数 ``>= 2``，``x`` 严格递增，``y`` 严格单调递增或严格单调递减；
    归一化区间 ``[0, 1]`` 始终按 ``(y - y_min) / (y_max - y_min)`` 定义，端点严格钉死 ``0.0`` 与 ``1.0``。
    """

    knots: tuple[tuple[float, float], ...]
    name: InitVar[str] = "knots"
    x_min: float = field(init=False)
    x_max: float = field(init=False)
    y_min: float = field(init=False)
    y_max: float = field(init=False)
    y_span: float = field(init=False)
    decreasing: bool = field(init=False)
    _x_asc: np.ndarray = field(init=False, repr=False, compare=False)
    _y_by_x: np.ndarray = field(init=False, repr=False, compare=False)
    _y_asc: np.ndarray = field(init=False, repr=False, compare=False)
    _x_by_y_asc: np.ndarray = field(init=False, repr=False, compare=False)
    _u_asc: np.ndarray = field(init=False, repr=False, compare=False)

    def __post_init__(self, name: str) -> None:
        parsed = _parse_and_validate_knots(self.knots, name=name)
        x_asc = np.array([pt[0] for pt in parsed], dtype=np.float64)
        y_by_x = np.array([pt[1] for pt in parsed], dtype=np.float64)
        decreasing = bool(parsed[1][1] < parsed[0][1])
        if decreasing:
            y_min = float(y_by_x[-1])
            y_max = float(y_by_x[0])
            y_asc = y_by_x[::-1].copy()
            x_by_y_asc = x_asc[::-1].copy()
        else:
            y_min = float(y_by_x[0])
            y_max = float(y_by_x[-1])
            y_asc = y_by_x.copy()
            x_by_y_asc = x_asc.copy()
        y_span = y_max - y_min
        if not math.isfinite(y_span) or y_span <= 0.0:
            raise ValueError(f"Invalid y_span={y_span} for knots.")
        u_asc = ((y_asc - y_min) / y_span).astype(np.float64)
        # 端点严格钉死精确 0.0 与 1.0，消除除法浮点尾差
        u_asc[0] = 0.0
        u_asc[-1] = 1.0
        if not np.all(np.diff(u_asc) > 0.0):
            raise ValueError("Normalized y knots lost strict monotonicity due to floating-point precision.")
        for arr in (x_asc, y_by_x, y_asc, x_by_y_asc, u_asc):
            arr.setflags(write=False)

        object.__setattr__(self, "knots", parsed)
        object.__setattr__(self, "x_min", float(x_asc[0]))
        object.__setattr__(self, "x_max", float(x_asc[-1]))
        object.__setattr__(self, "y_min", y_min)
        object.__setattr__(self, "y_max", y_max)
        object.__setattr__(self, "y_span", y_span)
        object.__setattr__(self, "decreasing", decreasing)
        object.__setattr__(self, "_x_asc", x_asc)
        object.__setattr__(self, "_y_by_x", y_by_x)
        object.__setattr__(self, "_y_asc", y_asc)
        object.__setattr__(self, "_x_by_y_asc", x_by_y_asc)
        object.__setattr__(self, "_u_asc", u_asc)

    @classmethod
    def from_knots(
        cls,
        knots: Sequence[tuple[float, float]],
        *,
        name: str = "knots",
        x_bounds: tuple[float, float] | None = None,
        min_y: float | None = None,
    ) -> MonotonicPiecewiseLinear1D:
        """从节点序列构造曲线，支持可选 ``x_bounds=(lo, hi)`` 包络与 ``min_y`` 下界校验。"""
        curve = cls(knots, name=name)
        if x_bounds is not None:
            if not isinstance(x_bounds, (tuple, list)) or len(x_bounds) != 2:
                raise ValueError(f"x_bounds for {name} must be a (min_x, max_x) pair, got {x_bounds!r}.")
            xb_lo = as_finite_float(x_bounds[0], f"{name}.x_bounds[0]")
            xb_hi = as_finite_float(x_bounds[1], f"{name}.x_bounds[1]")
            if xb_lo > xb_hi:
                raise ValueError(f"Invalid x_bounds for {name}: {xb_lo} > {xb_hi}.")
            if curve.x_min < xb_lo or curve.x_max > xb_hi:
                raise ValueError(
                    f"{name} x range [{curve.x_min}, {curve.x_max}] outside [{xb_lo}, {xb_hi}]."
                )
        if min_y is not None:
            min_y_f = as_finite_float(min_y, "min_y")
            if curve.y_min < min_y_f:
                raise ValueError(f"{name} minimum y ({curve.y_min}) must be >= {min_y_f}.")
        return curve

    def eval_y(
        self,
        x: float,
        *,
        clip: bool = False,
        tol: float = 0.0,
        name: str = "x",
    ) -> float:
        """正向分段线性插值 ``y = f(x)``；``tol > 0`` 允许越界容差窗口内先钳位至 ``[x_min, x_max]``。"""
        as_strict_bool(clip, "clip")
        x_val = as_finite_float(x, name)
        tol_val = as_finite_float(tol, "tol", min_val=0.0)
        if clip:
            x_clamped = max(self.x_min, min(self.x_max, x_val))
        else:
            lo_tol = self.x_min - tol_val
            hi_tol = self.x_max + tol_val
            if x_val < lo_tol or x_val > hi_tol:
                raise ValueError(f"{name}={x_val} outside [{lo_tol}, {hi_tol}].")
            x_clamped = max(self.x_min, min(self.x_max, x_val))
        if x_clamped <= self.x_min:
            return float(self._y_by_x[0])
        if x_clamped >= self.x_max:
            return float(self._y_by_x[-1])
        y = float(np.interp(x_clamped, self._x_asc, self._y_by_x))
        return max(self.y_min, min(self.y_max, y))

    def eval_x(
        self,
        y: float,
        *,
        clip: bool = False,
        name: str = "y",
    ) -> float:
        """反向分段线性插值 ``x = f^{-1}(y)``。"""
        y_clamped = bound_scalar(y, self.y_min, self.y_max, clip=clip, name=name)
        if y_clamped <= self.y_min:
            return float(self._x_by_y_asc[0])
        if y_clamped >= self.y_max:
            return float(self._x_by_y_asc[-1])
        x = float(np.interp(y_clamped, self._y_asc, self._x_by_y_asc))
        return max(self.x_min, min(self.x_max, x))

    def eval_normalized_01(
        self,
        x: float,
        *,
        clip: bool = False,
        tol: float = 0.0,
        name: str = "x",
    ) -> float:
        """计算 ``u_01 = (f(x) - y_min) / y_span``，端点严格钉死 ``0.0`` 与 ``1.0``。"""
        y = self.eval_y(x, clip=clip, tol=tol, name=name)
        if y <= self.y_min:
            return 0.0
        if y >= self.y_max:
            return 1.0
        return max(0.0, min(1.0, (y - self.y_min) / self.y_span))

    def eval_x_from_normalized_01(
        self,
        u_01: float,
        *,
        clip: bool = False,
        name: str = "u_01",
    ) -> float:
        """由归一化值 ``u_01 in [0, 1]``（对应 ``y_min + u_01 * y_span``）反插值求 ``x``。"""
        u = bound_scalar(u_01, 0.0, 1.0, clip=clip, name=name)
        if u <= 0.0:
            return float(self._x_by_y_asc[0])
        if u >= 1.0:
            return float(self._x_by_y_asc[-1])
        x = float(np.interp(u, self._u_asc, self._x_by_y_asc))
        return max(self.x_min, min(self.x_max, x))


__all__ = [
    "MonotonicPiecewiseLinear1D",
]
