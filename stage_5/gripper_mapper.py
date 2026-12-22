"""AutoLife 310 夹爪 4 点分段线性标定与变化率限幅模块（Stage 5）。

物理标定口径：
- 归一化开合度 ``g in [0.0, 1.0]``：``0.0`` = 完全闭合（0.0 cm），``1.0`` = 完全张开（9.0 cm）。
- AutoLife 310 电机位置 ``[0.0, 360.0]``：``0.0`` = 完全张开（9.0 cm），``360.0`` = 完全闭合（0.0 cm）。
- 实测 4 点标定表：``0↔9.00cm, 150↔5.25cm, 250↔2.25cm, 360↔0.00cm``。
零 torch / 零 lerobot / 零 rclpy 依赖。
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

import numpy as np

FACTORY_GRIPPER_OPEN_DEG: float = 0.0
FACTORY_GRIPPER_CLOSE_DEG: float = 360.0
DEFAULT_GRIPPER_CALIBRATION_KNOTS: tuple[tuple[float, float], ...] = (
    (0.0, 9.00),
    (150.0, 5.25),
    (250.0, 2.25),
    (360.0, 0.00),
)
DEFAULT_PIKA_MAX_GAP_M: float = 0.0967

def _req_float(value: object, name: str) -> float:
    if isinstance(value, (bool, np.bool_, np.timedelta64, np.datetime64, complex, np.complexfloating, str, bytes)) or value is np.ma.masked:
        raise ValueError(f"{name} must be a finite real number, got {type(value).__name__}: {value!r}")
    try:
        out = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must be a finite real number, got {type(value).__name__}: {value!r}") from exc
    if not math.isfinite(out):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return out

def _bound(val: float, lo: float, hi: float, clamp: bool, name: str) -> float:
    if clamp:
        return max(lo, min(hi, val))
    if not (lo <= val <= hi):
        raise ValueError(f"{name}={val} outside [{lo}, {hi}].")
    return val

@dataclass(frozen=True)
class GripperStepClampResult:
    """单步夹爪变化率限幅结果。"""
    current_01: float
    raw_target_01: float
    clamped_target_01: float
    target_motor_deg: float
    target_gap_cm: float
    range_clamped: bool
    step_clamped: bool
    @property
    def clamped(self) -> bool:
        return self.range_clamped or self.step_clamped

class GripperMapper:
    """AutoLife 310 夹爪 4 点分段线性标定映射器。"""
    def __init__(self, calibration_knots: Sequence[tuple[float, float]] = DEFAULT_GRIPPER_CALIBRATION_KNOTS) -> None:
        if len(calibration_knots) < 2:
            raise ValueError("calibration_knots must contain at least 2 (motor_deg, gap_cm) points.")
        parsed: list[tuple[float, float]] = []
        for idx, pair in enumerate(calibration_knots):
            if not isinstance(pair, (tuple, list)) or len(pair) != 2:
                raise ValueError(f"calibration_knots[{idx}] must be (motor_deg, gap_cm), got {pair!r}")
            parsed.append((_req_float(pair[0], f"knots[{idx}].deg"), _req_float(pair[1], f"knots[{idx}].gap")))
        for idx in range(len(parsed) - 1):
            if not (parsed[idx][0] < parsed[idx + 1][0]) or not (parsed[idx][1] > parsed[idx + 1][1]):
                raise ValueError("calibration_knots require strictly increasing motor_deg and decreasing gap_cm.")
        if parsed[0][0] < FACTORY_GRIPPER_OPEN_DEG or parsed[-1][0] > FACTORY_GRIPPER_CLOSE_DEG or parsed[-1][1] < 0.0:
            raise ValueError("calibration_knots outside physical [0, 360] deg or negative gap_cm.")
        self._knots = tuple(parsed)
        self._motor_deg = np.array([p[0] for p in parsed], dtype=np.float64)
        self._gap_cm = np.array([p[1] for p in parsed], dtype=np.float64)
        self._min_gap_cm, self._max_gap_cm = float(self._gap_cm[-1]), float(self._gap_cm[0])
        self._gap_span_cm = self._max_gap_cm - self._min_gap_cm
        self._g_asc = ((self._gap_cm[::-1] - self._min_gap_cm) / self._gap_span_cm).astype(np.float64)
        self._g_asc[0], self._g_asc[-1] = 0.0, 1.0
        self._deg_asc = self._motor_deg[::-1].astype(np.float64)
        self._gap_asc = self._gap_cm[::-1].astype(np.float64)
    knots = property(lambda self: self._knots)
    min_motor_deg = property(lambda self: float(self._motor_deg[0]))
    max_motor_deg = property(lambda self: float(self._motor_deg[-1]))
    min_gap_cm = property(lambda self: self._min_gap_cm)
    max_gap_cm = property(lambda self: self._max_gap_cm)
    def gripper_01_to_gap_cm(self, g_01: float, *, clamp: bool = False) -> float:
        g = _bound(_req_float(g_01, "g_01"), 0.0, 1.0, clamp, "g_01")
        return self._min_gap_cm + g * self._gap_span_cm
    def gap_cm_to_gripper_01(self, gap_cm: float, *, clamp: bool = False) -> float:
        gap = _bound(_req_float(gap_cm, "gap_cm"), self._min_gap_cm, self._max_gap_cm, clamp, "gap_cm")
        return (gap - self._min_gap_cm) / self._gap_span_cm
    def gripper_01_to_motor_deg(self, g_01: float, *, clamp: bool = False) -> float:
        g = _bound(_req_float(g_01, "g_01"), 0.0, 1.0, clamp, "g_01")
        return float(np.interp(g, self._g_asc, self._deg_asc))
    def motor_deg_to_gripper_01(self, motor_deg: float, *, encoder_overshoot_tol_deg: float = 0.0) -> float:
        deg = _req_float(motor_deg, "motor_deg")
        tol = _bound(_req_float(encoder_overshoot_tol_deg, "encoder_overshoot_tol_deg"), 0.0, 30.0, False, "tol")
        lo, hi = self.min_motor_deg, self.max_motor_deg
        if deg < lo - tol or deg > hi + tol:
            raise ValueError(f"motor_deg={deg} outside allowed encoder range [{lo - tol}, {hi + tol}].")
        gap = float(np.interp(max(lo, min(hi, deg)), self._motor_deg, self._gap_cm))
        return max(0.0, min(1.0, (gap - self._min_gap_cm) / self._gap_span_cm))
    def motor_deg_to_gripper_01_saturated(self, motor_deg: float) -> float:
        deg = max(self.min_motor_deg, min(self.max_motor_deg, _req_float(motor_deg, "motor_deg")))
        gap = float(np.interp(deg, self._motor_deg, self._gap_cm))
        return max(0.0, min(1.0, (gap - self._min_gap_cm) / self._gap_span_cm))
    def motor_deg_to_gap_cm(self, motor_deg: float, *, clamp: bool = False) -> float:
        deg = _bound(_req_float(motor_deg, "motor_deg"), self.min_motor_deg, self.max_motor_deg, clamp, "motor_deg")
        return float(np.interp(deg, self._motor_deg, self._gap_cm))
    def gap_cm_to_motor_deg(self, gap_cm: float, *, clamp: bool = False) -> float:
        gap = _bound(_req_float(gap_cm, "gap_cm"), self._min_gap_cm, self._max_gap_cm, clamp, "gap_cm")
        return float(np.interp(gap, self._gap_asc, self._deg_asc))
    @staticmethod
    def pika_distance_m_to_gripper_01(distance_m: float, *, max_open_m: float = DEFAULT_PIKA_MAX_GAP_M, clamp: bool = True) -> float:
        dist, max_open = _req_float(distance_m, "distance_m"), _req_float(max_open_m, "max_open_m")
        if max_open <= 0.0:
            raise ValueError(f"max_open_m must be > 0, got {max_open}")
        return _bound(dist / max_open, 0.0, 1.0, clamp, "pika_gripper_01")
    def clamp_step(
        self,
        current_01: float,
        target_01: float,
        max_step_01: float,
        *,
        prev_cmd_01: float | None = None,
        allowed_bounds_01: tuple[float, float] | None = None,
    ) -> GripperStepClampResult:
        """单步夹爪范围裁切 + 相对当前反馈与上条指令的双重变化率交集限幅。"""
        cur = _bound(_req_float(current_01, "current_01"), 0.0, 1.0, False, "current_01")
        raw_tgt = _req_float(target_01, "target_01")
        max_step = _req_float(max_step_01, "max_step_01")
        if not (0.0 < max_step <= 1.0):
            raise ValueError(f"max_step_01 must be in (0, 1], got {max_step}")
        lo, hi = max(0.0, cur - max_step), min(1.0, cur + max_step)
        if prev_cmd_01 is not None:
            prev = _bound(_req_float(prev_cmd_01, "prev_cmd_01"), 0.0, 1.0, False, "prev_cmd_01")
            lo, hi = max(lo, prev - max_step), min(hi, prev + max_step)
        if allowed_bounds_01 is not None:
            b_lo, b_hi = _req_float(allowed_bounds_01[0], "bounds[0]"), _req_float(allowed_bounds_01[1], "bounds[1]")
            if b_lo > b_hi:
                raise ValueError(f"Invalid allowed_bounds_01: {allowed_bounds_01}")
            lo, hi = max(lo, b_lo), min(hi, b_hi)
        if lo > hi + 1e-12:
            raise ValueError(f"Empty feasible gripper interval [{lo:.4f}, {hi:.4f}].")
        if lo > hi:
            lo = hi = 0.5 * (lo + hi)
        range_clamped = raw_tgt < 0.0 or raw_tgt > 1.0
        tgt_in = max(0.0, min(1.0, raw_tgt))
        clamped_tgt = max(0.0, min(1.0, max(lo, min(hi, tgt_in))))
        return GripperStepClampResult(
            current_01=cur,
            raw_target_01=raw_tgt,
            clamped_target_01=clamped_tgt,
            target_motor_deg=self.gripper_01_to_motor_deg(clamped_tgt),
            target_gap_cm=self.gripper_01_to_gap_cm(clamped_tgt),
            range_clamped=range_clamped,
            step_clamped=abs(clamped_tgt - tgt_in) > 1e-12,
        )
DEFAULT_GRIPPER_MAPPER = GripperMapper()

__all__ = [
    "DEFAULT_GRIPPER_CALIBRATION_KNOTS", "DEFAULT_GRIPPER_MAPPER", "DEFAULT_PIKA_MAX_GAP_M",
    "FACTORY_GRIPPER_CLOSE_DEG", "FACTORY_GRIPPER_OPEN_DEG", "GripperMapper", "GripperStepClampResult",
]
