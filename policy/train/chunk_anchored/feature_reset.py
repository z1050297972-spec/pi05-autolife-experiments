"""预训练 ``pi05_base`` 32D 陈旧 ``input_features`` 重置钩子（适配 20D 双臂块锚定数据集）。"""

from __future__ import annotations

import logging
from typing import Any

from se3_math import as_strict_bool

_LOGGER = logging.getLogger("train.pi05_chunk_anchored")


def reset_stale_pretrained_input_features_if_needed(
    policy_cfg: Any,
    ds_meta: Any,
    *,
    is_resume: bool,
) -> bool:
    """从 32D ``pi05_base`` 微调 20D 数据集时清空陈旧的 ``input_features``，使 ``make_policy`` 按真实维度重建。"""
    as_strict_bool(is_resume, "is_resume")
    if is_resume:
        return False
    input_feats = getattr(policy_cfg, "input_features", None)
    if not input_feats:
        return False
    ds_state_shape = tuple(ds_meta.features["observation.state"]["shape"])
    cfg_state = input_feats.get("observation.state")
    cfg_state_shape = tuple(cfg_state.shape) if cfg_state is not None else None
    ds_cam_keys = set(ds_meta.camera_keys)
    cfg_cam_keys = {
        k
        for k in input_feats
        if k.startswith("observation.images.") and ".empty_camera_" not in k
    }
    if cfg_state_shape != ds_state_shape or cfg_cam_keys != ds_cam_keys:
        _LOGGER.info(
            "Resetting pretrained input_features (state %s->%s, cams %s->%s) so make_policy adapts to 20D chunk-anchored dataset.",
            cfg_state_shape,
            ds_state_shape,
            sorted(cfg_cam_keys),
            sorted(ds_cam_keys),
        )
        policy_cfg.input_features = {}
        return True
    return False


__all__ = ["reset_stale_pretrained_input_features_if_needed"]
