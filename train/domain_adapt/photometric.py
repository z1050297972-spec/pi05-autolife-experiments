"""亮度、对比度、饱和度、RGB 通道增益与高斯模糊光度扰动算子。"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from train.domain_adapt.config import AutolifeDomainAdaptConfig
from train.domain_adapt.gripper_appearance import (
    _recolor_head_black_grippers_chw,
    _recolor_wrist_black_corners_chw,
)


def apply_gaussian_blur_chw(
    img: torch.Tensor,
    sigma: float,
    *,
    kernel_size: int = 3,
) -> torch.Tensor:
    """对 CHW 图像执行可分离 2D 高斯模糊（支持 ``uint8`` 或 ``float32 [0, 1]``）。"""
    if kernel_size < 1 or kernel_size % 2 == 0:
        raise ValueError(f"kernel_size must be a positive odd integer, got {kernel_size}")
    if sigma <= 0.0:
        raise ValueError(f"sigma must be > 0, got {sigma}")
    was_uint8 = img.dtype == torch.uint8
    x = img.to(dtype=torch.float32) / 255.0 if was_uint8 else img.to(dtype=torch.float32)
    half = kernel_size // 2
    coords = torch.arange(-half, half + 1, dtype=torch.float32, device=x.device)
    k1d = torch.exp(-0.5 * (coords / float(sigma)) ** 2)
    k1d = k1d / k1d.sum()
    c = x.shape[0]
    kh = k1d.view(1, 1, 1, kernel_size).expand(c, 1, 1, kernel_size)
    kv = k1d.view(1, 1, kernel_size, 1).expand(c, 1, kernel_size, 1)
    y = x.unsqueeze(0)
    y = F.pad(y, (half, half, half, half), mode="replicate")
    y = F.conv2d(y, kh, groups=c)
    y = F.conv2d(y, kv, groups=c).squeeze(0).clamp_(0.0, 1.0)
    if was_uint8:
        return (y * 255.0).round().to(dtype=torch.uint8)
    return y


def apply_color_jitter_chw(
    x: torch.Tensor,
    rng: np.random.Generator,
    cfg: AutolifeDomainAdaptConfig,
) -> torch.Tensor:
    """对 float32 ``[0, 1]`` CHW 张量施加对比度、亮度、饱和度与 RGB 通道增益扰动。"""
    contrast = float(rng.uniform(*cfg.contrast_range))
    brightness = float(rng.uniform(*cfg.brightness_range))
    sat = float(rng.uniform(*cfg.saturation_range))
    gains = torch.tensor(
        [float(rng.uniform(*cfg.rgb_gain_range)) for _ in range(3)],
        dtype=torch.float32,
        device=x.device,
    ).view(3, 1, 1)

    mean = x.mean(dim=(1, 2), keepdim=True)
    x = (x - mean) * contrast + mean + brightness
    gray = (0.2989 * x[0] + 0.5870 * x[1] + 0.1140 * x[2]).unsqueeze(0)
    x = gray + (x - gray) * sat
    x = x * gains
    return x.clamp_(0.0, 1.0)


def _apply_photometric_chw(
    img: torch.Tensor,
    rng: np.random.Generator,
    cfg: AutolifeDomainAdaptConfig,
    *,
    recolor_bottom_black_grippers: bool = False,
    recolor_wrist_black_corners: bool = False,
) -> torch.Tensor:
    """组合夹爪外观重着色、光度抖动与可选高斯模糊（保持 uint8 / float32 dtype 不变）。"""
    was_uint8 = img.dtype == torch.uint8
    x = img.to(dtype=torch.float32) / 255.0 if was_uint8 else img.clone().to(dtype=torch.float32)

    if recolor_bottom_black_grippers and float(rng.random()) < cfg.gripper_recolor_prob:
        _recolor_head_black_grippers_chw(x, rng)

    if recolor_wrist_black_corners and float(rng.random()) < cfg.wrist_corner_recolor_prob:
        _recolor_wrist_black_corners_chw(x, rng)

    if float(rng.random()) < cfg.color_jitter_prob:
        x = apply_color_jitter_chw(x, rng, cfg)

    if cfg.blur_prob > 0.0 and float(rng.random()) < cfg.blur_prob:
        sigma = float(rng.uniform(*cfg.blur_sigma_range))
        x = apply_gaussian_blur_chw(x, sigma)

    if was_uint8:
        return (x * 255.0).round().to(dtype=torch.uint8)
    return x


apply_photometric_chw = _apply_photometric_chw

__all__ = [
    "_apply_photometric_chw",
    "apply_color_jitter_chw",
    "apply_gaussian_blur_chw",
    "apply_photometric_chw",
]
