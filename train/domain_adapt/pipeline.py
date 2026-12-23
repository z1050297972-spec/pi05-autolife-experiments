"""AutoLife 310 跨本体域适应主变换管线：按严格顺序组合 FOV 仿射、外观/光度扰动与 SE(3) 状态增广。"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch

from relative_pose.contract_20d import (
    HEAD_CAM_KEY,
    LEFT_WRIST_CAM_KEY,
    RIGHT_WRIST_CAM_KEY,
    VALID_STATE_MODES,
)
from train.domain_adapt.camera_fov_warp import warp_head_camera_chw, warp_wrist_camera_chw
from train.domain_adapt.config import AutolifeDomainAdaptConfig
from train.domain_adapt.photometric import _apply_photometric_chw
from train.domain_adapt.se3_state_aug import _augment_state_20d


def apply_autolife_domain_adapt_sample(
    item: dict[str, Any],
    cfg: AutolifeDomainAdaptConfig,
    rng: np.random.Generator | None = None,
    *,
    deterministic_eval: bool = False,
    mode: str = "umi_ego",
) -> dict[str, Any]:
    """对单条训练/评估样本施加校准后的 AutoLife 310 FOV 对齐与跨本体域随机化。"""
    if mode not in VALID_STATE_MODES:
        raise ValueError(f"Unsupported mode={mode!r} for apply_autolife_domain_adapt_sample.")
    g = rng if rng is not None else np.random.default_rng()
    out = dict(item)

    # 1. 头摄（base_0_rgb）：65% 光学 FOV 对齐 + 小幅抖动 + 黑爪重着色 + 光度扰动
    if HEAD_CAM_KEY in out and isinstance(out[HEAD_CAM_KEY], torch.Tensor):
        img = warp_head_camera_chw(out[HEAD_CAM_KEY], cfg, g, deterministic_eval=deterministic_eval)
        if not deterministic_eval:
            img = _apply_photometric_chw(img, g, cfg, recolor_bottom_black_grippers=True)
        out[HEAD_CAM_KEY] = img

    # 2. 双腕（left_wrist_0_rgb, right_wrist_0_rgb）：光学 FOV 对齐 + 垂直平移 + 滚转 + 暗角中和 + 光度扰动
    for cam_key in (LEFT_WRIST_CAM_KEY, RIGHT_WRIST_CAM_KEY):
        if cam_key in out and isinstance(out[cam_key], torch.Tensor):
            img = warp_wrist_camera_chw(out[cam_key], cfg, g, deterministic_eval=deterministic_eval)
            if not deterministic_eval:
                img = _apply_photometric_chw(
                    img,
                    g,
                    cfg,
                    recolor_bottom_black_grippers=False,
                    recolor_wrist_black_corners=True,
                )
            out[cam_key] = img

    # 3. 20D 状态增广（umi_ego 执行头摄系共享 SE(3) 微扰；umi 锁定左爪 I_4 + 右腕微噪）
    if not deterministic_eval and "observation.state" in out and isinstance(out["observation.state"], torch.Tensor):
        st = out["observation.state"]
        if st.ndim == 1 and st.shape[0] == 20:
            out["observation.state"] = _augment_state_20d(st, cfg, g, mode=mode)

    return out


__all__ = ["apply_autolife_domain_adapt_sample"]
