"""头摄与双腕等效 FOV 缩放、随机平移与滚转仿射变换算子（单遍双线性 grid_sample）。"""

from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F

from train.domain_adapt.config import AutolifeDomainAdaptConfig


def _affine_crop_rotate_chw(
    img: torch.Tensor,
    *,
    scale: float,
    angle_deg: float,
    tx: float,
    ty: float,
) -> torch.Tensor:
    """像素各向同性中心裁剪 + 平移 + 旋转（单遍双线性 ``grid_sample``）。

    输入输出均为 CHW 张量 ``(3, H, W)``，原样保持 ``uint8`` 或 ``float32 [0, 1]``。
    ``scale`` 为保留原视场角比例（例如 ``0.65`` 对应 1.54x 放大）。
    """
    was_uint8 = img.dtype == torch.uint8
    x = img.to(dtype=torch.float32) / 255.0 if was_uint8 else img.to(dtype=torch.float32)
    _, h, w = x.shape
    aspect = float(w) / float(h)
    rad = math.radians(angle_deg)
    c, s = math.cos(rad), math.sin(rad)

    theta = torch.tensor(
        [
            [scale * c, -scale * s / aspect, tx],
            [scale * s * aspect, scale * c, ty],
        ],
        dtype=torch.float32,
        device=x.device,
    ).unsqueeze(0)
    grid = F.affine_grid(theta, size=(1, 3, h, w), align_corners=False)
    warped = F.grid_sample(
        x.unsqueeze(0),
        grid,
        mode="bilinear",
        padding_mode="border",
        align_corners=False,
    ).squeeze(0)
    warped = warped.clamp_(0.0, 1.0)
    if was_uint8:
        return (warped * 255.0).round().to(dtype=torch.uint8)
    return warped


affine_crop_rotate_chw = _affine_crop_rotate_chw


def warp_head_camera_chw(
    img: torch.Tensor,
    cfg: AutolifeDomainAdaptConfig,
    rng: np.random.Generator,
    *,
    deterministic_eval: bool = False,
) -> torch.Tensor:
    """对头部相机图像执行 65% 等效 FOV 对齐与小幅平移/滚转扰动。"""
    if deterministic_eval:
        scale, angle, tx, ty = 0.65, 0.0, 0.0, 0.0
    else:
        scale = float(rng.uniform(*cfg.head_scale_range))
        angle = float(rng.uniform(-cfg.head_rot_deg, cfg.head_rot_deg))
        tx = float(rng.uniform(-cfg.head_shift_xy[0], cfg.head_shift_xy[0]))
        ty = float(rng.uniform(-cfg.head_shift_xy[1], cfg.head_shift_xy[1]))
    return _affine_crop_rotate_chw(img, scale=scale, angle_deg=angle, tx=tx, ty=ty)


def warp_wrist_camera_chw(
    img: torch.Tensor,
    cfg: AutolifeDomainAdaptConfig,
    rng: np.random.Generator,
    *,
    deterministic_eval: bool = False,
) -> torch.Tensor:
    """对腕部相机图像执行等效 FOV 放大、垂直平移与地平线滚转仿射变换。"""
    if deterministic_eval:
        scale = 0.5 * (cfg.wrist_scale_range[0] + cfg.wrist_scale_range[1])
        angle, tx, ty = 0.0, 0.0, 0.06
    else:
        scale = float(rng.uniform(*cfg.wrist_scale_range))
        angle = float(rng.uniform(-cfg.wrist_rot_deg, cfg.wrist_rot_deg))
        max_shift = max(0.0, 1.0 - scale - 0.02)
        tx = float(np.clip(rng.uniform(-cfg.wrist_shift_x, cfg.wrist_shift_x), -max_shift, max_shift))
        ty = float(np.clip(rng.uniform(*cfg.wrist_shift_y_range), -max_shift, max_shift))
    return _affine_crop_rotate_chw(img, scale=scale, angle_deg=angle, tx=tx, ty=ty)


__all__ = [
    "_affine_crop_rotate_chw",
    "affine_crop_rotate_chw",
    "warp_head_camera_chw",
    "warp_wrist_camera_chw",
]
