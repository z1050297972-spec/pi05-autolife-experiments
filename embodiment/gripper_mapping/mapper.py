"""Pika 与 AutoLife 310 双端夹爪 1:1 物理开度（m）映射、分段线性电机角标定与步长限幅唯一真源。"""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
from typing import Any, Literal

from embodiment_specs import AUTOLIFE_GRIPPER_MAX_OPEN_M, autolife_gripper_command_window
from gripper_mapping.config_loader import (
    DEFAULT_GRIPPER_CONFIG_PATH,
    AutolifeGripperConfig,
    GripperMappingConfig,
    PikaGripperConfig,
    load_gripper_config,
)
from se3_math.piecewise_linear import MonotonicPiecewiseLinear1D
from se3_math.validators import as_finite_float, as_strict_bool, bound_scalar, reject_booleans

GripperProfile = Literal["pika", "autolife", "autolife_real", "autolife_model"]
GRIPPER_PROFILES: tuple[GripperProfile, ...] = ("pika", "autolife", "autolife_real", "autolife_model")

DEFAULT_PIKA_MAX_OPEN_M: float = 0.0967
DEFAULT_AUTOLIFE_MAX_OPEN_M: float = AUTOLIFE_GRIPPER_MAX_OPEN_M
DEFAULT_AUTOLIFE_CALIBRATION_KNOTS_DEG_M: tuple[tuple[float, float], ...] = (
    (0.0, 0.0900),
    (150.0, 0.0525),
    (250.0, 0.0225),
    (360.0, 0.0000),
)
# 吸收 Parquet float32 落盘往返的单 ULP 尾差（如 float32(0.0967) == 0.0967000052）
F32_BOUND_TOL_M: float = 1e-7


def _validate_bounds_m(min_close_m: float, max_open_m: float) -> tuple[float, float]:
    lo = as_finite_float(min_close_m, "min_close_m", min_val=0.0)
    hi = as_finite_float(max_open_m, "max_open_m")
    if hi <= lo:
        raise ValueError(f"max_open_m ({hi}) must be strictly greater than min_close_m ({lo}).")
    return lo, hi


def _scaled_to_m_bounded(
    val_scaled: float,
    scale_per_m: float,
    lo_m: float,
    hi_m: float,
    clip: bool,
    name: str,
) -> float:
    """将 mm/cm 标量换算为 m 并校验边界；吸收十进制比例往返产生的 4-ULP 二进制浮点尾差。"""
    as_strict_bool(clip, "clip")
    v = as_finite_float(val_scaled, name)
    d_m = v / scale_per_m
    if clip:
        return bound_scalar(d_m, lo_m, hi_m, clip=True, name=name)
    eps_lo = 4.0 * math.ulp(lo_m) if lo_m > 0.0 else 0.0
    eps_hi = 4.0 * math.ulp(hi_m)
    if lo_m - eps_lo <= d_m <= hi_m + eps_hi:
        return max(lo_m, min(hi_m, d_m))
    raise ValueError(f"{name}={v} outside [{lo_m * scale_per_m}, {hi_m * scale_per_m}].")


def parse_gripper_m(
    value: Any,
    name: str = "opening_m",
    *,
    max_open_m: float = DEFAULT_PIKA_MAX_OPEN_M,
    min_close_m: float = 0.0,
    clip: bool = False,
) -> tuple[float, bool]:
    """校验物理夹爪开度 ``d ∈ [min_close_m, max_open_m]``（米）；吸收 ``1e-7`` m float32 单 ULP 尾差。"""
    as_strict_bool(clip, "clip")
    reject_booleans(value, name)
    fv = as_finite_float(value, name)
    lo, hi = _validate_bounds_m(min_close_m, max_open_m)
    if lo <= fv <= hi:
        return fv, False
    if lo - F32_BOUND_TOL_M <= fv <= hi + F32_BOUND_TOL_M:
        return min(hi, max(lo, fv)), False
    if clip:
        return min(hi, max(lo, fv)), True
    raise ValueError(f"{name} must be in [{lo}, {hi}] m, got {fv!r}.")


def clamp_gripper_m(
    distance_m: float,
    *,
    max_open_m: float = DEFAULT_PIKA_MAX_OPEN_M,
    min_close_m: float = 0.0,
    clip: bool = True,
) -> float:
    """保留 1:1 真实物理夹爪开度（米），``clip=True`` 时钳制在 ``[min_close_m, max_open_m]``。"""
    val, _ = parse_gripper_m(
        distance_m,
        "distance_m",
        max_open_m=max_open_m,
        min_close_m=min_close_m,
        clip=clip,
    )
    return val


def parse_gripper_01(
    value: Any,
    name: str = "gripper_01",
    *,
    clip: bool = False,
) -> tuple[float, bool]:
    """校验 AutoLife 安全层内部行程比 ``∈ [0, 1]``。"""
    as_strict_bool(clip, "clip")
    reject_booleans(value, name)
    fv = as_finite_float(value, name)
    if 0.0 <= fv <= 1.0:
        return fv, False
    if clip:
        return bound_scalar(fv, 0.0, 1.0, clip=True, name=name), True
    raise ValueError(f"{name} must be in [0, 1], got {fv!r}.")


def autolife_gripper_01_to_m(
    g_01: Any,
    name: str = "gripper_01",
    *,
    max_open_m: float = DEFAULT_AUTOLIFE_MAX_OPEN_M,
    min_close_m: float = 0.0,
    clip: bool = False,
) -> float:
    """将 AutoLife ``gripper_01`` 行程比还原为 1:1 真实物理开度（米）。"""
    lo, hi = _validate_bounds_m(min_close_m, max_open_m)
    g, _ = parse_gripper_01(g_01, name, clip=clip)
    return lo + g * (hi - lo)


def opening_m_to_autolife_gripper_01(
    opening_m: Any,
    name: str = "opening_m",
    *,
    max_open_m: float = DEFAULT_AUTOLIFE_MAX_OPEN_M,
    min_close_m: float = 0.0,
    clip: bool = True,
) -> float:
    """将 1:1 物理开度目标（米）换算为 AutoLife ``target_gripper_01``（超出上界且 ``clip=True`` 时自然饱和）。"""
    lo, hi = _validate_bounds_m(min_close_m, max_open_m)
    d, _ = parse_gripper_m(opening_m, name, max_open_m=hi, min_close_m=lo, clip=clip)
    return max(0.0, min(1.0, (d - lo) / (hi - lo)))


@dataclass(frozen=True)
class GripperStepClampResult:
    """单步夹爪物理范围裁切与双重变化率交集限幅结果。"""

    current_01: float
    raw_target_01: float
    clamped_target_01: float
    target_motor_deg: float
    target_opening_m: float
    range_clamped: bool
    step_clamped: bool

    @property
    def target_gap_cm(self) -> float:
        return self.target_opening_m * 100.0

    @property
    def clamped(self) -> bool:
        return self.range_clamped or self.step_clamped


class PikaGripperMapper:
    """Pika 夹爪 1:1 真实物理开度（m / mm）量程校验与边界钳制器（不暴露任何 ``[0, 1]`` 归一化接口）。"""

    def __init__(self, cfg: PikaGripperConfig) -> None:
        if not isinstance(cfg, PikaGripperConfig):
            raise ValueError(f"Expected PikaGripperConfig, got {type(cfg).__name__}.")
        self._cfg = cfg

    @property
    def min_open_m(self) -> float:
        return self._cfg.min_open_m

    @property
    def max_open_m(self) -> float:
        return self._cfg.max_open_m

    @property
    def span_m(self) -> float:
        return self._cfg.span_m

    @property
    def min_open_mm(self) -> float:
        return self._cfg.min_open_m * 1000.0

    @property
    def max_open_mm(self) -> float:
        return self._cfg.max_open_m * 1000.0

    def clamp_opening_m(self, opening_m: float, *, clip: bool = False) -> float:
        return bound_scalar(opening_m, self._cfg.min_open_m, self._cfg.max_open_m, clip=clip, name="opening_m")

    def clamp_opening_mm(self, opening_mm: float, *, clip: bool = False) -> float:
        return _scaled_to_m_bounded(
            opening_mm, 1000.0, self._cfg.min_open_m, self._cfg.max_open_m, clip, "opening_mm"
        ) * 1000.0

    def summary_dict(self) -> dict[str, Any]:
        return {
            "min_open_m": self._cfg.min_open_m,
            "max_open_m": self._cfg.max_open_m,
            "min_open_mm": self.min_open_mm,
            "max_open_mm": self.max_open_mm,
        }


class AutolifeGripperRangeMapper:
    """AutoLife 310 夹爪分段电机角标定、1:1 物理开度（m / cm / mm）、``[0, 1]`` 行程比换算与步长限幅器。"""

    def __init__(self, cfg: AutolifeGripperConfig) -> None:
        if not isinstance(cfg, AutolifeGripperConfig):
            raise ValueError(f"Expected AutolifeGripperConfig, got {type(cfg).__name__}.")
        self._motor_min_deg = cfg.motor_min_deg
        self._motor_max_deg = cfg.motor_max_deg
        self._encoder_overshoot_tol_deg = cfg.encoder_overshoot_tol_deg
        self._curve = cfg.curve

    @property
    def curve(self) -> MonotonicPiecewiseLinear1D:
        return self._curve

    @property
    def knots_deg_m(self) -> tuple[tuple[float, float], ...]:
        return self._curve.knots

    @property
    def motor_min_deg(self) -> float:
        return self._motor_min_deg

    @property
    def motor_max_deg(self) -> float:
        return self._motor_max_deg

    @property
    def min_motor_deg(self) -> float:
        return self._curve.x_min

    @property
    def max_motor_deg(self) -> float:
        return self._curve.x_max

    @property
    def encoder_overshoot_tol_deg(self) -> float:
        return self._encoder_overshoot_tol_deg

    @property
    def min_open_m(self) -> float:
        return self._curve.y_min

    @property
    def max_open_m(self) -> float:
        return self._curve.y_max

    @property
    def span_m(self) -> float:
        return self._curve.y_span

    @property
    def min_gap_cm(self) -> float:
        return self._curve.y_min * 100.0

    @property
    def max_gap_cm(self) -> float:
        return self._curve.y_max * 100.0

    @property
    def min_open_mm(self) -> float:
        return self._curve.y_min * 1000.0

    @property
    def max_open_mm(self) -> float:
        return self._curve.y_max * 1000.0

    def _resolve_tol_deg(self, encoder_overshoot_tol_deg: float | None) -> float:
        if encoder_overshoot_tol_deg is None:
            return self._encoder_overshoot_tol_deg
        return bound_scalar(
            encoder_overshoot_tol_deg,
            0.0,
            30.0,
            clip=False,
            name="encoder_overshoot_tol_deg",
        )

    def clamp_opening_m(self, opening_m: float, *, clip: bool = False) -> float:
        return bound_scalar(opening_m, self.min_open_m, self.max_open_m, clip=clip, name="opening_m")

    def clamp_opening_mm(self, opening_mm: float, *, clip: bool = False) -> float:
        return _scaled_to_m_bounded(
            opening_mm, 1000.0, self.min_open_m, self.max_open_m, clip, "opening_mm"
        ) * 1000.0

    def opening_m_to_01(self, opening_m: float, *, clip: bool = False) -> float:
        d = bound_scalar(opening_m, self.min_open_m, self.max_open_m, clip=clip, name="opening_m")
        return max(0.0, min(1.0, (d - self.min_open_m) / self.span_m))

    def gripper_01_to_opening_m(self, g_01: float, *, clip: bool = False) -> float:
        g = bound_scalar(g_01, 0.0, 1.0, clip=clip, name="g_01")
        return self.min_open_m + g * self.span_m

    def opening_mm_to_01(self, opening_mm: float, *, clip: bool = False) -> float:
        d_m = _scaled_to_m_bounded(opening_mm, 1000.0, self.min_open_m, self.max_open_m, clip, "opening_mm")
        return max(0.0, min(1.0, (d_m - self.min_open_m) / self.span_m))

    def gripper_01_to_opening_mm(self, g_01: float, *, clip: bool = False) -> float:
        return self.gripper_01_to_opening_m(g_01, clip=clip) * 1000.0

    def gripper_01_to_gap_cm(self, g_01: float, *, clip: bool = False) -> float:
        return self.gripper_01_to_opening_m(g_01, clip=clip) * 100.0

    def gap_cm_to_gripper_01(self, gap_cm: float, *, clip: bool = False) -> float:
        d_m = _scaled_to_m_bounded(gap_cm, 100.0, self.min_open_m, self.max_open_m, clip, "gap_cm")
        return max(0.0, min(1.0, (d_m - self.min_open_m) / self.span_m))

    def motor_deg_to_opening_m(self, motor_deg: float, *, clip: bool = False) -> float:
        return self._curve.eval_y(motor_deg, clip=clip, tol=0.0, name="motor_deg")

    def opening_m_to_motor_deg(self, opening_m: float, *, clip: bool = False) -> float:
        return self._curve.eval_x(opening_m, clip=clip, name="opening_m")

    def motor_deg_to_gap_cm(self, motor_deg: float, *, clip: bool = False) -> float:
        return self.motor_deg_to_opening_m(motor_deg, clip=clip) * 100.0

    def gap_cm_to_motor_deg(self, gap_cm: float, *, clip: bool = False) -> float:
        d_m = _scaled_to_m_bounded(gap_cm, 100.0, self.min_open_m, self.max_open_m, clip, "gap_cm")
        return self._curve.eval_x(d_m, clip=False, name="opening_m")

    def motor_deg_to_opening_mm(self, motor_deg: float, *, clip: bool = False) -> float:
        return self.motor_deg_to_opening_m(motor_deg, clip=clip) * 1000.0

    def opening_mm_to_motor_deg(self, opening_mm: float, *, clip: bool = False) -> float:
        d_m = _scaled_to_m_bounded(opening_mm, 1000.0, self.min_open_m, self.max_open_m, clip, "opening_mm")
        return self._curve.eval_x(d_m, clip=False, name="opening_m")

    def motor_deg_to_opening_m_with_tol(
        self, motor_deg: float, *, encoder_overshoot_tol_deg: float | None = None
    ) -> float:
        tol = self._resolve_tol_deg(encoder_overshoot_tol_deg)
        return self._curve.eval_y(motor_deg, clip=False, tol=tol, name="motor_deg")

    def motor_deg_to_01(self, motor_deg: float, *, encoder_overshoot_tol_deg: float | None = None) -> float:
        tol = self._resolve_tol_deg(encoder_overshoot_tol_deg)
        return self._curve.eval_normalized_01(motor_deg, clip=False, tol=tol, name="motor_deg")

    def motor_deg_to_01_saturated(self, motor_deg: float) -> float:
        return self._curve.eval_normalized_01(motor_deg, clip=True, tol=0.0, name="motor_deg")

    def gripper_01_to_motor_deg(self, g_01: float, *, clip: bool = False) -> float:
        return self._curve.eval_x_from_normalized_01(g_01, clip=clip, name="g_01")

    @property
    def command_bounds_01(self) -> tuple[float, float]:
        lo, hi = autolife_gripper_command_window(self.min_motor_deg, self.max_motor_deg)
        return self.motor_deg_to_01(hi), self.motor_deg_to_01(lo)

    def command_target_01(self, target_01: float) -> float:
        """只投影待发目标，不改变标定曲线或反馈行程比。"""
        return bound_scalar(target_01, *self.command_bounds_01, clip=True, name="target_01")

    def clamp_step(
        self,
        current_01: float,
        target_01: float,
        max_step_01: float,
        *,
        prev_cmd_01: float | None = None,
        allowed_bounds_01: tuple[float, float] | None = None,
        for_command: bool = False,
    ) -> GripperStepClampResult:
        """单步夹爪物理范围裁切 + 相对当前反馈与上一拍指令的双重变化率区间交集限幅。"""
        cur = bound_scalar(current_01, 0.0, 1.0, clip=False, name="current_01")
        raw_tgt = as_finite_float(target_01, "target_01")
        max_step = as_finite_float(max_step_01, "max_step_01")
        if not (0.0 < max_step <= 1.0):
            raise ValueError(f"max_step_01 must be in (0.0, 1.0], got {max_step}.")

        # 在求变化率交集之前纳入控制器边界，避免事后裁角突破单步限幅。
        min_g, max_g = self.command_bounds_01 if as_strict_bool(for_command, "for_command") else (0.0, 1.0)
        lo = max(min_g, cur - max_step)
        hi = min(max_g, cur + max_step)
        if prev_cmd_01 is not None:
            prev = bound_scalar(prev_cmd_01, 0.0, 1.0, clip=False, name="prev_cmd_01")
            lo = max(lo, prev - max_step)
            hi = min(hi, prev + max_step)
        if allowed_bounds_01 is not None:
            if not isinstance(allowed_bounds_01, (tuple, list)) or len(allowed_bounds_01) != 2:
                raise ValueError(f"allowed_bounds_01 must be a (lo, hi) pair, got {allowed_bounds_01!r}.")
            b_lo = as_finite_float(allowed_bounds_01[0], "allowed_bounds_01[0]")
            b_hi = as_finite_float(allowed_bounds_01[1], "allowed_bounds_01[1]")
            if b_lo > b_hi:
                raise ValueError(f"Invalid allowed_bounds_01: {allowed_bounds_01!r}.")
            lo = max(lo, b_lo)
            hi = min(hi, b_hi)

        if lo > hi + 1e-12:
            raise ValueError(f"Empty feasible gripper interval [{lo:.4f}, {hi:.4f}].")
        if lo > hi:
            lo = hi = 0.5 * (lo + hi)

        range_clamped = raw_tgt < min_g or raw_tgt > max_g
        tgt_in = max(min_g, min(max_g, raw_tgt))
        clamped_tgt = max(min_g, min(max_g, max(lo, min(hi, tgt_in))))
        return GripperStepClampResult(
            current_01=cur,
            raw_target_01=raw_tgt,
            clamped_target_01=clamped_tgt,
            target_motor_deg=self.gripper_01_to_motor_deg(clamped_tgt),
            target_opening_m=self.gripper_01_to_opening_m(clamped_tgt),
            range_clamped=range_clamped,
            step_clamped=abs(clamped_tgt - tgt_in) > 1e-12,
        )

    def summary_dict(self) -> dict[str, Any]:
        return {
            "min_open_m": self.min_open_m,
            "max_open_m": self.max_open_m,
            "min_open_mm": self.min_open_mm,
            "max_open_mm": self.max_open_mm,
            "min_motor_deg": self.min_motor_deg,
            "max_motor_deg": self.max_motor_deg,
            "encoder_overshoot_tol_deg": self._encoder_overshoot_tol_deg,
            "calibration_knots_deg_m": [[float(d), float(o)] for d, o in self.knots_deg_m],
        }


class UnifiedGripperMapper:
    """Pika 与 AutoLife 310 双端 1:1 真实物理开度（m）映射聚合器。"""

    def __init__(self, pika: PikaGripperMapper, autolife: AutolifeGripperRangeMapper) -> None:
        self._pika = pika
        self._autolife = autolife

    @property
    def pika(self) -> PikaGripperMapper:
        return self._pika

    @property
    def autolife(self) -> AutolifeGripperRangeMapper:
        return self._autolife

    @property
    def max_policy_open_m(self) -> float:
        return max(self._pika.max_open_m, self._autolife.max_open_m)

    def for_profile(self, profile: GripperProfile) -> PikaGripperMapper | AutolifeGripperRangeMapper:
        if profile == "pika":
            return self._pika
        if profile in ("autolife", "autolife_real", "autolife_model"):
            return self._autolife
        raise ValueError(f"Unsupported gripper profile {profile!r}; expected one of {GRIPPER_PROFILES}.")

    def clamp_opening_m(self, profile: GripperProfile, opening_m: float, *, clip: bool = False) -> float:
        return self.for_profile(profile).clamp_opening_m(opening_m, clip=clip)

    def clamp_opening_mm(self, profile: GripperProfile, opening_mm: float, *, clip: bool = False) -> float:
        return self.for_profile(profile).clamp_opening_mm(opening_mm, clip=clip)

    def opening_m_to_autolife_c1_01(self, opening_m: float, *, clip: bool = True) -> float:
        return self._autolife.opening_m_to_01(opening_m, clip=clip)

    def autolife_c1_01_to_opening_m(self, g_01: float, *, clip: bool = False) -> float:
        return self._autolife.gripper_01_to_opening_m(g_01, clip=clip)

    def pika_opening_m_to_autolife_opening_m(self, opening_m: float, *, clip: bool = False) -> float:
        d_pika = self._pika.clamp_opening_m(opening_m, clip=clip)
        return self._autolife.clamp_opening_m(d_pika, clip=True)

    def pika_opening_mm_to_autolife_opening_mm(self, opening_mm: float, *, clip: bool = False) -> float:
        d_pika_m = _scaled_to_m_bounded(
            opening_mm, 1000.0, self._pika.min_open_m, self._pika.max_open_m, clip, "opening_mm"
        )
        return self._autolife.clamp_opening_m(d_pika_m, clip=True) * 1000.0

    def pika_opening_m_to_autolife_motor_deg(self, opening_m: float, *, clip: bool = False) -> float:
        return self._autolife.opening_m_to_motor_deg(self.pika_opening_m_to_autolife_opening_m(opening_m, clip=clip))

    def autolife_motor_deg_to_pika_opening_m(
        self, motor_deg: float, *, encoder_overshoot_tol_deg: float | None = None
    ) -> float:
        open_m = self._autolife.motor_deg_to_opening_m_with_tol(
            motor_deg, encoder_overshoot_tol_deg=encoder_overshoot_tol_deg
        )
        return self._pika.clamp_opening_m(open_m, clip=True)

    def summary_dict(self) -> dict[str, Any]:
        return {
            "mapping_policy": "physical_opening_1to1_m",
            "gripper_unit": "m",
            "shared_min_open_m": max(self._pika.min_open_m, self._autolife.min_open_m),
            "shared_max_open_m": min(self._pika.max_open_m, self._autolife.max_open_m),
            "autolife_saturation_above_m": self._autolife.max_open_m,
            "span_ratio_autolife_over_pika": self._autolife.span_m / self._pika.span_m,
            "pika": self._pika.summary_dict(),
            "autolife": self._autolife.summary_dict(),
        }


DEFAULT_PIKA_GRIPPER_CONFIG: PikaGripperConfig = PikaGripperConfig(
    min_open_m=0.0,
    max_open_m=DEFAULT_PIKA_MAX_OPEN_M,
)
DEFAULT_AUTOLIFE_GRIPPER_CONFIG: AutolifeGripperConfig = AutolifeGripperConfig(
    motor_min_deg=0.0,
    motor_max_deg=360.0,
    encoder_overshoot_tol_deg=5.0,
    calibration_knots_deg_m=DEFAULT_AUTOLIFE_CALIBRATION_KNOTS_DEG_M,
)
DEFAULT_PIKA_GRIPPER_MAPPER: PikaGripperMapper = PikaGripperMapper(DEFAULT_PIKA_GRIPPER_CONFIG)
DEFAULT_AUTOLIFE_GRIPPER_MAPPER: AutolifeGripperRangeMapper = AutolifeGripperRangeMapper(
    DEFAULT_AUTOLIFE_GRIPPER_CONFIG
)
DEFAULT_AUTOLIFE_MOTOR_TO_OPENING_CURVE = DEFAULT_AUTOLIFE_GRIPPER_MAPPER.curve
DEFAULT_UNIFIED_GRIPPER_MAPPER: UnifiedGripperMapper = UnifiedGripperMapper(
    pika=DEFAULT_PIKA_GRIPPER_MAPPER,
    autolife=DEFAULT_AUTOLIFE_GRIPPER_MAPPER,
)


def build_gripper_mapper(
    cfg: GripperMappingConfig | Path | str | Any | None = None,
    *,
    config_path: Path | str = DEFAULT_GRIPPER_CONFIG_PATH,
) -> UnifiedGripperMapper:
    """从 ``GripperMappingConfig``（或包含 ``pika_gripper``/``autolife_gripper`` 的配置，或配置文件路径）构建统一夹爪映射器。"""
    if isinstance(cfg, (Path, str)):
        resolved_cfg: Any = load_gripper_config(cfg)
    elif cfg is None:
        resolved_cfg = load_gripper_config(config_path)
    else:
        resolved_cfg = cfg
    return UnifiedGripperMapper(
        pika=PikaGripperMapper(resolved_cfg.pika_gripper),
        autolife=AutolifeGripperRangeMapper(resolved_cfg.autolife_gripper),
    )


__all__ = [
    "AutolifeGripperRangeMapper",
    "DEFAULT_AUTOLIFE_CALIBRATION_KNOTS_DEG_M",
    "DEFAULT_AUTOLIFE_GRIPPER_CONFIG",
    "DEFAULT_AUTOLIFE_GRIPPER_MAPPER",
    "DEFAULT_AUTOLIFE_MAX_OPEN_M",
    "DEFAULT_AUTOLIFE_MOTOR_TO_OPENING_CURVE",
    "DEFAULT_PIKA_GRIPPER_CONFIG",
    "DEFAULT_PIKA_GRIPPER_MAPPER",
    "DEFAULT_PIKA_MAX_OPEN_M",
    "DEFAULT_UNIFIED_GRIPPER_MAPPER",
    "F32_BOUND_TOL_M",
    "GRIPPER_PROFILES",
    "GripperProfile",
    "GripperStepClampResult",
    "PikaGripperMapper",
    "UnifiedGripperMapper",
    "autolife_gripper_01_to_m",
    "build_gripper_mapper",
    "clamp_gripper_m",
    "opening_m_to_autolife_gripper_01",
    "parse_gripper_01",
    "parse_gripper_m",
]
