"""``train.domain_adapt`` —— Pika → AutoLife 310 跨本体视场角、光度与状态域适应算子包。"""

from __future__ import annotations

from policy_contract import (
    HEAD_CAM_KEY,
    LEFT_WRIST_CAM_KEY,
    RIGHT_WRIST_CAM_KEY,
    VALID_STATE_MODES,
)
from train.domain_adapt.camera_fov_warp import (
    affine_crop_rotate_chw,
    warp_head_camera_chw,
    warp_wrist_camera_chw,
)
from train.domain_adapt.config import (
    VALID_DA_PRESETS,
    AutolifeDomainAdaptConfig,
    add_domain_adapt_cli_args,
    domain_adapt_config_from_dict,
    make_domain_adapt_config,
    validate_domain_adapt_mode,
)
from train.domain_adapt.photometric import (
    apply_color_jitter_chw,
    apply_gaussian_blur_chw,
    apply_photometric_chw,
)
from train.domain_adapt.pipeline import apply_autolife_domain_adapt_sample
from train.domain_adapt.se3_state_aug import (
    augment_state_20d,
    expand_state_stats_for_domain_adapt,
)

__all__ = [
    "AutolifeDomainAdaptConfig",
    "HEAD_CAM_KEY",
    "LEFT_WRIST_CAM_KEY",
    "RIGHT_WRIST_CAM_KEY",
    "VALID_DA_PRESETS",
    "VALID_STATE_MODES",
    "add_domain_adapt_cli_args",
    "affine_crop_rotate_chw",
    "apply_autolife_domain_adapt_sample",
    "apply_color_jitter_chw",
    "apply_gaussian_blur_chw",
    "apply_photometric_chw",
    "augment_state_20d",
    "domain_adapt_config_from_dict",
    "expand_state_stats_for_domain_adapt",
    "make_domain_adapt_config",
    "validate_domain_adapt_mode",
    "warp_head_camera_chw",
    "warp_wrist_camera_chw",
]
