"""AutoLife 310 跨本体域适应配置模型、预设构建与 CLI/字典解析。"""

from __future__ import annotations

import argparse
from collections.abc import Mapping
from dataclasses import dataclass, fields
from typing import Any

from gripper_mapping import DEFAULT_PIKA_MAX_OPEN_M
from policy_contract import validate_state_mode
from se3_math import as_finite_float, as_finite_vec

VALID_DA_PRESETS: tuple[str, ...] = ("v1", "v2_vis_servo", "v3_virtual_cam")

_INTERVAL_SPECS: tuple[tuple[str, bool], ...] = (
    ("head_scale_range", True),
    ("wrist_scale_range", True),
    ("wrist_shift_y_range", False),
    ("contrast_range", True),
    ("brightness_range", False),
    ("saturation_range", False),
    ("rgb_gain_range", True),
    ("blur_sigma_range", True),
    ("state_dx_range_m", False),
    ("state_dy_range_m", False),
    ("state_dz_range_m", False),
    ("stats_dx_expand_m", False),
    ("stats_dy_expand_m", False),
    ("stats_dz_expand_m", False),
)

_PROB_FIELDS: tuple[str, ...] = (
    "color_jitter_prob",
    "blur_prob",
    "state_shift_prob",
    "state_rot_prob",
    "state_xyz_dropout_prob",
)

_NON_NEGATIVE_FIELDS: tuple[str, ...] = (
    "head_rot_deg",
    "wrist_shift_x",
    "wrist_rot_deg",
    "state_xyz_noise_std_m",
    "state_gripper_noise_std",
    "stats_rot6d_expand",
)


def validate_domain_adapt_mode(mode: str, *, caller: str = "domain_adapt") -> str:
    """校验域适应状态模式仅允许 ``'umi_ego'`` 或 ``'umi'``。"""
    try:
        return validate_state_mode(mode)
    except ValueError as exc:
        raise ValueError(f"Unsupported mode={mode!r} for {caller}.") from exc


@dataclass(frozen=True)
class AutolifeDomainAdaptConfig:
    """AutoLife 310 光学 FOV 对齐、光度扰动与 20D 状态域适应超参。"""

    # 头部相机等效视场角保留比例（中心接近 0.650 = 393.5 / 605.2）
    head_scale_range: tuple[float, float] = (0.58, 0.76)
    head_shift_xy: tuple[float, float] = (0.07, 0.08)
    head_rot_deg: float = 6.0

    # 腕部相机（实机因果消融证实的主导视觉伺服通道，覆盖 ~15-22° 地平线滚转）
    wrist_scale_range: tuple[float, float] = (0.50, 0.68)
    wrist_shift_x: float = 0.10
    wrist_shift_y_range: tuple[float, float] = (-0.06, 0.28)
    wrist_rot_deg: float = 24.0

    # 光度扰动（保留目标色相的同时泛化光照与白平衡）
    color_jitter_prob: float = 0.85
    contrast_range: tuple[float, float] = (0.75, 1.25)
    brightness_range: tuple[float, float] = (-0.12, 0.12)
    saturation_range: tuple[float, float] = (0.75, 1.25)
    rgb_gain_range: tuple[float, float] = (0.93, 1.07)
    blur_prob: float = 0.0
    blur_sigma_range: tuple[float, float] = (0.3, 1.0)

    # 双手共享刚体相机系 SE(3) 扰动（保持双爪相对位姿与局部 E* 动作不变）
    state_shift_prob: float = 0.85
    state_dx_range_m: tuple[float, float] = (-0.06, 0.20)
    state_dy_range_m: tuple[float, float] = (-0.08, 0.06)
    state_dz_range_m: tuple[float, float] = (-0.04, 0.24)

    state_rot_prob: float = 0.60
    state_rot_deg_xyz: tuple[float, float, float] = (6.0, 4.0, 4.0)

    # 独立本体感受微噪（匹配真机伺服滞后与编码器噪声，单位：米）
    state_xyz_noise_std_m: float = 0.004
    state_gripper_noise_std: float = 0.0012
    state_gripper_max_open_m: float = DEFAULT_PIKA_MAX_OPEN_M
    state_xyz_dropout_prob: float = 0.0
    state_xyz_dropout_left_m: tuple[float, float, float] = (-0.06, 0.09, 0.61)
    state_xyz_dropout_right_m: tuple[float, float, float] = (0.14, 0.08, 0.58)

    # 同步扩张 observation.state [q01, q99] 统计界，防止 PI05 256-bin [-1, +1] 状态分词饱和
    stats_dx_expand_m: tuple[float, float] = (-0.05, 0.18)
    stats_dy_expand_m: tuple[float, float] = (-0.08, 0.08)
    stats_dz_expand_m: tuple[float, float] = (-0.03, 0.22)
    stats_rot6d_expand: float = 0.06

    def __post_init__(self) -> None:
        for r_name, positive in _INTERVAL_SPECS:
            raw_bounds = getattr(self, r_name)
            vec = as_finite_vec(raw_bounds, 2, r_name)
            lo, hi = float(vec[0]), float(vec[1])
            if lo > hi:
                raise ValueError(f"{r_name} must satisfy lo <= hi, got {raw_bounds!r}.")
            if positive and lo <= 0.0:
                raise ValueError(f"{r_name} lower bound must be > 0, got {raw_bounds!r}.")
            object.__setattr__(self, r_name, (lo, hi))

        for p_name in _PROB_FIELDS:
            val = as_finite_float(getattr(self, p_name), p_name, min_val=0.0, max_val=1.0)
            object.__setattr__(self, p_name, val)

        for nn_name in _NON_NEGATIVE_FIELDS:
            val = as_finite_float(getattr(self, nn_name), nn_name, min_val=0.0)
            object.__setattr__(self, nn_name, val)

        max_open = as_finite_float(self.state_gripper_max_open_m, "state_gripper_max_open_m")
        if max_open <= 0.0:
            raise ValueError(f"state_gripper_max_open_m must be > 0, got {self.state_gripper_max_open_m!r}.")
        object.__setattr__(self, "state_gripper_max_open_m", max_open)

        head_shift = as_finite_vec(self.head_shift_xy, 2, "head_shift_xy")
        if any(float(v) < 0.0 for v in head_shift):
            raise ValueError(f"head_shift_xy must be 2 non-negative finite floats, got {self.head_shift_xy!r}.")
        object.__setattr__(self, "head_shift_xy", (float(head_shift[0]), float(head_shift[1])))

        rot_xyz = as_finite_vec(self.state_rot_deg_xyz, 3, "state_rot_deg_xyz")
        if any(float(v) < 0.0 for v in rot_xyz):
            raise ValueError(f"state_rot_deg_xyz must be 3 non-negative finite floats, got {self.state_rot_deg_xyz!r}.")
        object.__setattr__(self, "state_rot_deg_xyz", tuple(float(v) for v in rot_xyz))

        drop_l = as_finite_vec(self.state_xyz_dropout_left_m, 3, "state_xyz_dropout_left_m")
        object.__setattr__(self, "state_xyz_dropout_left_m", tuple(float(v) for v in drop_l))

        drop_r = as_finite_vec(self.state_xyz_dropout_right_m, 3, "state_xyz_dropout_right_m")
        object.__setattr__(self, "state_xyz_dropout_right_m", tuple(float(v) for v in drop_r))


def make_domain_adapt_config(preset: str = "v1") -> AutolifeDomainAdaptConfig:
    """按预设名称构造 AutoLife 310 域适应超参配置。"""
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
            state_shift_prob=1.0,
            state_dx_range_m=(-0.10, 0.20),
            state_dy_range_m=(-0.10, 0.10),
            state_dz_range_m=(-0.08, 0.24),
            state_rot_prob=0.70,
            state_rot_deg_xyz=(8.0, 5.0, 5.0),
            state_xyz_noise_std_m=0.015,
            state_gripper_noise_std=0.0030,
            state_xyz_dropout_prob=0.30,
            state_xyz_dropout_left_m=(-0.06, 0.09, 0.61),
            state_xyz_dropout_right_m=(0.14, 0.08, 0.58),
            stats_dx_expand_m=(-0.08, 0.18),
            stats_dy_expand_m=(-0.09, 0.09),
            stats_dz_expand_m=(-0.06, 0.22),
            stats_rot6d_expand=0.08,
        )
    if preset == "v3_virtual_cam":
        # 离线已完成虚拟相机对齐与重力调平，禁止二次大幅裁剪，仅保留轻度抖动与状态微噪
        return AutolifeDomainAdaptConfig(
            head_scale_range=(0.92, 1.06),
            head_shift_xy=(0.06, 0.10),
            head_rot_deg=3.5,
            wrist_scale_range=(0.92, 1.06),
            wrist_shift_x=0.06,
            wrist_shift_y_range=(-0.06, 0.06),
            wrist_rot_deg=6.0,
            color_jitter_prob=0.85,
            state_shift_prob=0.0,
            state_rot_prob=0.0,
            state_xyz_noise_std_m=0.010,
            state_gripper_noise_std=0.0025,
            state_xyz_dropout_prob=0.0,
            stats_dx_expand_m=(0.0, 0.0),
            stats_dy_expand_m=(0.0, 0.0),
            stats_dz_expand_m=(0.0, 0.0),
            stats_rot6d_expand=0.0,
        )
    raise ValueError(f"Unknown autolife domain-adapt preset: {preset!r} (expected one of {VALID_DA_PRESETS})")


def domain_adapt_config_from_dict(
    raw: Mapping[str, Any],
    *,
    preset: str | None = None,
) -> AutolifeDomainAdaptConfig:
    """从字典（如 JSON 配置）构造 ``AutolifeDomainAdaptConfig``，支持在预设上按字段覆盖。"""
    if not isinstance(raw, Mapping):
        raise ValueError(f"raw must be a mapping, got {type(raw).__name__}.")
    base = make_domain_adapt_config(preset) if preset is not None else AutolifeDomainAdaptConfig()
    valid_fields = {f.name: f for f in fields(AutolifeDomainAdaptConfig)}
    unknown = sorted(set(raw.keys()) - set(valid_fields.keys()))
    if unknown:
        raise ValueError(f"Unknown AutolifeDomainAdaptConfig fields: {unknown}")
    kwargs: dict[str, Any] = {name: getattr(base, name) for name in valid_fields}
    for k, v in raw.items():
        if isinstance(getattr(base, k), tuple) and isinstance(v, list):
            kwargs[k] = tuple(as_finite_float(x, f"{k}[{i}]") for i, x in enumerate(v))
        else:
            kwargs[k] = v
    return AutolifeDomainAdaptConfig(**kwargs)


def add_domain_adapt_cli_args(parser: argparse.ArgumentParser) -> None:
    """向 CLI ``ArgumentParser`` 注册标准 AutoLife 域适应开关与预设参数。"""
    parser.add_argument(
        "--autolife-domain-adapt",
        action="store_true",
        help="开启 AutoLife 310 视场角对齐、平移与滚转、光度扰动及 20D 状态微噪与 SE(3) 微扰",
    )
    parser.add_argument(
        "--autolife-da-preset",
        type=str,
        default="v1",
        choices=VALID_DA_PRESETS,
        help="域适应超参预设（v1、v2_vis_servo 或 v3_virtual_cam）",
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
