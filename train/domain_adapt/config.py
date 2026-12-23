"""AutoLife 310 跨本体域适应配置模型、模式/概率校验、预设构建与 CLI/字典解析。"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, fields
import math
from typing import Any, Mapping

from relative_pose.contract_20d import VALID_STATE_MODES

VALID_DA_PRESETS: tuple[str, ...] = ("v1", "v2_vis_servo")


def _validate_prob(name: str, value: float) -> None:
    if not math.isfinite(value) or value < 0.0 or value > 1.0:
        raise ValueError(f"{name} must be a finite float in [0.0, 1.0], got {value!r}")


def _validate_range(name: str, bounds: tuple[float, float], *, positive: bool = False) -> None:
    if len(bounds) != 2:
        raise ValueError(f"{name} must be a 2-tuple (lo, hi), got {bounds!r}")
    lo, hi = float(bounds[0]), float(bounds[1])
    if not (math.isfinite(lo) and math.isfinite(hi)) or lo > hi:
        raise ValueError(f"{name} must satisfy finite lo <= hi, got {bounds!r}")
    if positive and lo <= 0.0:
        raise ValueError(f"{name} lower bound must be > 0, got {bounds!r}")


def _validate_non_negative(name: str, value: float) -> None:
    if not math.isfinite(value) or value < 0.0:
        raise ValueError(f"{name} must be finite and >= 0, got {value!r}")


def validate_domain_adapt_mode(mode: str, *, caller: str = "domain_adapt") -> str:
    """校验域适应状态模式仅允许 ``'umi_ego'`` 或 ``'umi'``。"""
    if mode not in VALID_STATE_MODES:
        raise ValueError(f"Unsupported mode={mode!r} for {caller}.")
    return mode


@dataclass(frozen=True)
class AutolifeDomainAdaptConfig:
    """AutoLife 310 光学 FOV 对齐、外观重着色、光度扰动与相机系 SE(3) 状态域适应超参。"""

    # 头部相机等效视场角裁剪比例（保留 640x480 的比例；越小表示越放大以匹配 310）
    head_scale_range: tuple[float, float] = (0.58, 0.76)       # 中心接近 0.650 = 393.5/605.2
    head_shift_xy: tuple[float, float] = (0.07, 0.08)          # 归一化 [-1, 1] 平移半幅
    head_rot_deg: float = 6.0

    # 腕部相机（实机因果消融证实的主导视觉伺服通道）
    wrist_scale_range: tuple[float, float] = (0.50, 0.68)      # 中心约 0.59 (~1.63x 放大)
    wrist_shift_x: float = 0.10
    wrist_shift_y_range: tuple[float, float] = (-0.06, 0.28)   # 覆盖瓶子偏上与偏下视角
    wrist_rot_deg: float = 24.0                                # 覆盖 AutoLife 310 ~15-22° 腕摄地平线滚转

    # 光度扰动（保留绿瓶色相的同时泛化光照与白平衡）
    color_jitter_prob: float = 0.85
    contrast_range: tuple[float, float] = (0.75, 1.25)
    brightness_range: tuple[float, float] = (-0.12, 0.12)
    saturation_range: tuple[float, float] = (0.75, 1.25)
    rgb_gain_range: tuple[float, float] = (0.93, 1.07)
    blur_prob: float = 0.0
    blur_sigma_range: tuple[float, float] = (0.3, 1.0)

    # 头摄底区黑色 Pika 夹爪 → 浅灰/白色重着色；腕摄底角残留黑指尖背景中和
    gripper_recolor_prob: float = 0.55
    wrist_corner_recolor_prob: float = 0.50

    # 双手共享刚体相机系 SE(3) 扰动（保持双爪相对位姿与局部 E* 动作 100% 不变）
    state_shift_prob: float = 0.85
    state_dx_range_m: tuple[float, float] = (-0.06, 0.20)
    state_dy_range_m: tuple[float, float] = (-0.08, 0.06)
    state_dz_range_m: tuple[float, float] = (-0.04, 0.24)      # 覆盖 Z_C 至 ~0.88 m（实机瓶深 0.766 m）

    state_rot_prob: float = 0.60
    state_rot_deg_xyz: tuple[float, float, float] = (6.0, 4.0, 4.0)

    # 独立本体感受微噪（匹配真机伺服滞后与编码器噪声）
    state_xyz_noise_std_m: float = 0.004
    state_gripper_noise_std: float = 0.012
    state_xyz_dropout_prob: float = 0.0
    state_xyz_dropout_left_m: tuple[float, float, float] = (-0.06, 0.09, 0.61)
    state_xyz_dropout_right_m: tuple[float, float, float] = (0.14, 0.08, 0.58)

    # 同步扩张 observation.state [q01, q99] 统计界防止 PI05 256-bin [-1, +1] 状态分词饱和
    stats_dx_expand_m: tuple[float, float] = (-0.05, 0.18)
    stats_dy_expand_m: tuple[float, float] = (-0.08, 0.08)
    stats_dz_expand_m: tuple[float, float] = (-0.03, 0.22)
    stats_rot6d_expand: float = 0.06

    def __post_init__(self) -> None:
        _validate_range("head_scale_range", self.head_scale_range, positive=True)
        _validate_range("wrist_scale_range", self.wrist_scale_range, positive=True)
        _validate_range("wrist_shift_y_range", self.wrist_shift_y_range)
        _validate_range("contrast_range", self.contrast_range, positive=True)
        _validate_range("brightness_range", self.brightness_range)
        _validate_range("saturation_range", self.saturation_range)
        _validate_range("rgb_gain_range", self.rgb_gain_range, positive=True)
        _validate_range("blur_sigma_range", self.blur_sigma_range, positive=True)
        _validate_range("state_dx_range_m", self.state_dx_range_m)
        _validate_range("state_dy_range_m", self.state_dy_range_m)
        _validate_range("state_dz_range_m", self.state_dz_range_m)
        _validate_range("stats_dx_expand_m", self.stats_dx_expand_m)
        _validate_range("stats_dy_expand_m", self.stats_dy_expand_m)
        _validate_range("stats_dz_expand_m", self.stats_dz_expand_m)
        for p_name in (
            "color_jitter_prob",
            "blur_prob",
            "gripper_recolor_prob",
            "wrist_corner_recolor_prob",
            "state_shift_prob",
            "state_rot_prob",
            "state_xyz_dropout_prob",
        ):
            _validate_prob(p_name, float(getattr(self, p_name)))
        for nn_name in (
            "head_rot_deg",
            "wrist_shift_x",
            "wrist_rot_deg",
            "state_xyz_noise_std_m",
            "state_gripper_noise_std",
            "stats_rot6d_expand",
        ):
            _validate_non_negative(nn_name, float(getattr(self, nn_name)))
        if len(self.head_shift_xy) != 2 or any(not math.isfinite(v) or v < 0.0 for v in self.head_shift_xy):
            raise ValueError(f"head_shift_xy must be 2 non-negative finite floats, got {self.head_shift_xy!r}")
        if len(self.state_rot_deg_xyz) != 3 or any(not math.isfinite(v) or v < 0.0 for v in self.state_rot_deg_xyz):
            raise ValueError(f"state_rot_deg_xyz must be 3 non-negative finite floats, got {self.state_rot_deg_xyz!r}")


def make_domain_adapt_config(preset: str = "v1") -> AutolifeDomainAdaptConfig:
    """按预设名称构造 AutoLife 310 域适应超参配置（``'v1'`` 或 ``'v2_vis_servo'``）。"""
    if preset == "v1":
        return AutolifeDomainAdaptConfig()
    if preset == "v2_vis_servo":
        return AutolifeDomainAdaptConfig(
            head_scale_range=(0.58, 0.72),
            head_shift_xy=(0.07, 0.08),
            head_rot_deg=6.0,
            wrist_scale_range=(0.38, 0.52),
            wrist_shift_x=0.10,
            wrist_shift_y_range=(-0.06, 0.26),
            wrist_rot_deg=24.0,
            gripper_recolor_prob=0.60,
            wrist_corner_recolor_prob=0.65,
            state_shift_prob=1.0,
            state_dx_range_m=(-0.10, 0.20),
            state_dy_range_m=(-0.10, 0.10),
            state_dz_range_m=(-0.08, 0.24),
            state_rot_prob=0.70,
            state_rot_deg_xyz=(8.0, 5.0, 5.0),
            state_xyz_noise_std_m=0.015,
            state_gripper_noise_std=0.030,
            state_xyz_dropout_prob=0.30,
            state_xyz_dropout_left_m=(-0.06, 0.09, 0.61),
            state_xyz_dropout_right_m=(0.14, 0.08, 0.58),
            stats_dx_expand_m=(-0.08, 0.18),
            stats_dy_expand_m=(-0.09, 0.09),
            stats_dz_expand_m=(-0.06, 0.22),
            stats_rot6d_expand=0.08,
        )
    raise ValueError(f"Unknown autolife domain-adapt preset: {preset!r} (expected 'v1' or 'v2_vis_servo')")


def domain_adapt_config_from_dict(
    raw: Mapping[str, Any], *, preset: str | None = None
) -> AutolifeDomainAdaptConfig:
    """从字典（如 JSON 配置）构造 ``AutolifeDomainAdaptConfig``，支持在预设上按字段覆盖。"""
    base = make_domain_adapt_config(preset) if preset is not None else AutolifeDomainAdaptConfig()
    valid_fields = {f.name: f for f in fields(AutolifeDomainAdaptConfig)}
    unknown = sorted(set(raw.keys()) - set(valid_fields.keys()))
    if unknown:
        raise ValueError(f"Unknown AutolifeDomainAdaptConfig fields: {unknown}")
    kwargs: dict[str, Any] = {name: getattr(base, name) for name in valid_fields}
    for k, v in raw.items():
        if isinstance(getattr(base, k), tuple) and isinstance(v, list):
            kwargs[k] = tuple(float(x) for x in v)
        else:
            kwargs[k] = v
    return AutolifeDomainAdaptConfig(**kwargs)


def add_domain_adapt_cli_args(parser: argparse.ArgumentParser) -> None:
    """向 CLI ``ArgumentParser`` 注册标准 AutoLife 域适应开关与预设参数。"""
    parser.add_argument(
        "--autolife-domain-adapt",
        action="store_true",
        help="开启 AutoLife 310 光学视场角对齐 + 腕摄旋转/黑爪中和 + 相机系 SE(3) 状态域随机化",
    )
    parser.add_argument(
        "--autolife-da-preset",
        type=str,
        default="v1",
        choices=VALID_DA_PRESETS,
        help="域适应超参预设（v1 或 v2_vis_servo）",
    )
    parser.add_argument("--autolife-da-seed", type=int, default=2026, help="域随机化基础随机种子")


__all__ = [
    "AutolifeDomainAdaptConfig",
    "VALID_DA_PRESETS",
    "add_domain_adapt_cli_args",
    "domain_adapt_config_from_dict",
    "make_domain_adapt_config",
    "validate_domain_adapt_mode",
]
