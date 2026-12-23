"""``train.domain_adapt`` —— Pika → AutoLife 310 跨本体光学/外观/状态域适应单功能算子包。

单功能模块划分：
- ``config``：``AutolifeDomainAdaptConfig``、模式/概率校验、预设与字典/CLI 解析
- ``camera_fov_warp``：头摄与双腕等效 FOV 缩放/平移/滚转仿射变换
- ``gripper_appearance``：头摄黑爪→白爪重着色与腕摄底角暗爪中和
- ``photometric``：亮度/对比度/饱和度/通道增益与高斯模糊光度扰动
- ``se3_state_aug``：头摄虚拟外参 SE(3) 微扰、20D 状态同步变换与统计量边界扩张
- ``pipeline``：组合全部算子的单样本域适应主入口 ``apply_autolife_domain_adapt_sample``
"""

from __future__ import annotations

from relative_pose.contract_20d import (
    HEAD_CAM_KEY,
    LEFT_WRIST_CAM_KEY,
    RIGHT_WRIST_CAM_KEY,
    VALID_STATE_MODES,
)
from train.domain_adapt.camera_fov_warp import (
    _affine_crop_rotate_chw,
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
from train.domain_adapt.gripper_appearance import (
    _recolor_head_black_grippers_chw,
    _recolor_wrist_black_corners_chw,
    recolor_head_black_grippers_chw,
    recolor_wrist_black_corners_chw,
)
from train.domain_adapt.photometric import (
    _apply_photometric_chw,
    apply_color_jitter_chw,
    apply_gaussian_blur_chw,
    apply_photometric_chw,
)
from train.domain_adapt.pipeline import apply_autolife_domain_adapt_sample
from train.domain_adapt.se3_state_aug import (
    _augment_state_20d,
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
    "_affine_crop_rotate_chw",
    "_apply_photometric_chw",
    "_augment_state_20d",
    "_recolor_head_black_grippers_chw",
    "_recolor_wrist_black_corners_chw",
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
    "recolor_head_black_grippers_chw",
    "recolor_wrist_black_corners_chw",
    "validate_domain_adapt_mode",
    "warp_head_camera_chw",
    "warp_wrist_camera_chw",
]
