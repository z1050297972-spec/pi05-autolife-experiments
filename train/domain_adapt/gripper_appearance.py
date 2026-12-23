"""跨本体夹爪外观域适应：头摄黑爪→AutoLife 白爪重着色与腕摄底角黑指尖中和。"""

from __future__ import annotations

import numpy as np
import torch


def _recolor_head_black_grippers_chw(x: torch.Tensor, rng: np.random.Generator) -> None:
    """软掩码提亮头摄底区 44% 内的低饱和暗色塑料像素（黑色 Pika 爪 → 浅灰/白色 AutoLife 爪）。

    严格排除绿色瓶身与暖棕木桌像素；原地修改 ``x``（float32 ``[0, 1]`` CHW）。
    """
    _, h, _ = x.shape
    y_cut = int(round(h * 0.56))
    bot = x[:, y_cut:, :]
    c_max = bot.max(dim=0).values
    c_min = bot.min(dim=0).values
    c_mean = bot.mean(dim=0)
    sat = c_max - c_min
    not_green = ((bot[1] - bot[0]) < 0.03) & ((bot[1] - bot[2]) < 0.03)
    not_warm = (bot[0] - bot[2]) < 0.06
    w_dark = ((0.25 - c_mean) / 0.10).clamp(0.0, 1.0)
    w_gray = ((0.08 - sat) / 0.04).clamp(0.0, 1.0)
    alpha = (w_dark * w_gray) * (not_green & not_warm).to(dtype=torch.float32)
    if float(alpha.max().item()) > 0.05:
        lift = float(rng.uniform(0.48, 0.74))
        tint = torch.tensor(
            [lift * float(rng.uniform(0.97, 1.03)) for _ in range(3)],
            dtype=torch.float32,
            device=x.device,
        ).view(3, 1, 1)
        lifted = (bot + tint).clamp(0.0, 0.92)
        x[:, y_cut:, :] = bot * (1.0 - alpha.unsqueeze(0)) + lifted * alpha.unsqueeze(0)


def _recolor_wrist_black_corners_chw(x: torch.Tensor, rng: np.random.Generator) -> None:
    """软掩码中和腕摄底部左右外角残留的黑色 Pika 指尖（AutoLife 310 腕摄视角无黑指）。

    原地修改 ``x``（float32 ``[0, 1]`` CHW）。
    """
    _, h, w = x.shape
    y_cut = int(round(h * 0.72))
    x_l = int(round(w * 0.26))
    x_r = int(round(w * 0.74))
    bg = x[:, int(round(h * 0.45)) : int(round(h * 0.65)), :].mean(dim=(1, 2), keepdim=True)
    bg = (bg * float(rng.uniform(0.85, 1.12))).clamp(0.18, 0.82)
    for xs, xe in ((0, x_l), (x_r, w)):
        patch = x[:, y_cut:, xs:xe]
        c_max = patch.max(dim=0).values
        c_min = patch.min(dim=0).values
        c_mean = patch.mean(dim=0)
        sat = c_max - c_min
        not_green = ((patch[1] - patch[0]) < 0.02) & ((patch[1] - patch[2]) < 0.02)
        w_dark = ((0.16 - c_mean) / 0.07).clamp(0.0, 1.0)
        w_gray = ((0.06 - sat) / 0.03).clamp(0.0, 1.0)
        alpha = (w_dark * w_gray) * not_green.to(dtype=torch.float32) * 0.85
        if float(alpha.max().item()) > 0.05:
            x[:, y_cut:, xs:xe] = patch * (1.0 - alpha.unsqueeze(0)) + bg.expand_as(patch) * alpha.unsqueeze(0)


recolor_head_black_grippers_chw = _recolor_head_black_grippers_chw
recolor_wrist_black_corners_chw = _recolor_wrist_black_corners_chw

__all__ = [
    "_recolor_head_black_grippers_chw",
    "_recolor_wrist_black_corners_chw",
    "recolor_head_black_grippers_chw",
    "recolor_wrist_black_corners_chw",
]
