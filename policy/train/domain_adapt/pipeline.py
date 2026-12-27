"""AutoLife 310 跨本体域适应主变换管线，依次执行 FOV 仿射、光度扰动与 20D 状态增广。"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch

from policy_contract import (
    HEAD_CAM_KEY,
    LEFT_WRIST_CAM_KEY,
    RIGHT_WRIST_CAM_KEY,
    resolve_effective_state_format,
)
from se3_math import as_strict_bool
from train.domain_adapt.camera_fov_warp import warp_head_camera_chw, warp_wrist_camera_chw
from train.domain_adapt.config import AutolifeDomainAdaptConfig
from train.domain_adapt.photometric import apply_photometric_chw
from train.domain_adapt.se3_state_aug import augment_state_20d


def apply_autolife_domain_adapt_sample(
    item: dict[str, Any],
    cfg: AutolifeDomainAdaptConfig,
    rng: np.random.Generator | None = None,
    *,
    deterministic_eval: bool = False,
    mode: str = "umi_ego",
    state_format: str | None = None,
) -> dict[str, Any]:
    """对单条训练/评估样本施加校准后的 AutoLife 310 FOV 对齐与跨本体域随机化。"""
    as_strict_bool(deterministic_eval, "deterministic_eval")
    resolved_fmt = resolve_effective_state_format(
        mode, state_format, caller="apply_autolife_domain_adapt_sample"
    )
    g = rng if rng is not None else np.random.default_rng()
    out = dict(item)

    if HEAD_CAM_KEY in out and isinstance(out[HEAD_CAM_KEY], torch.Tensor):
        img = warp_head_camera_chw(out[HEAD_CAM_KEY], cfg, g, deterministic_eval=deterministic_eval)
        if not deterministic_eval:
            img = apply_photometric_chw(img, g, cfg)
        out[HEAD_CAM_KEY] = img

    for cam_key in (LEFT_WRIST_CAM_KEY, RIGHT_WRIST_CAM_KEY):
        if cam_key in out and isinstance(out[cam_key], torch.Tensor):
            img = warp_wrist_camera_chw(out[cam_key], cfg, g, deterministic_eval=deterministic_eval)
            if not deterministic_eval:
                img = apply_photometric_chw(img, g, cfg)
            out[cam_key] = img

    if not deterministic_eval and "observation.state" in out and isinstance(out["observation.state"], torch.Tensor):
        st = out["observation.state"]
        if st.ndim == 1 and st.shape[0] == 20:
            out["observation.state"] = augment_state_20d(st, cfg, g, mode=mode, state_format=resolved_fmt)

    return out


__all__ = ["apply_autolife_domain_adapt_sample"]
