"""``virtual_camera`` —— 三路纯 RGB 相机内外参配置、单文件标定 I/O 与统一虚拟相机重映射模块。"""

from __future__ import annotations

from virtual_camera.config_loader import (
    CAMERA_SLOTS,
    DEFAULT_VIRTUAL_CAMERA_CONFIG_PATH,
    CameraExtrinsic,
    CameraIntrinsics,
    CameraSlot,
    CanonicalFingertipConfig,
    VirtualCameraConfig,
    VirtualCameraLayerConfig,
    has_virtual_camera_sections,
    load_virtual_camera_config,
    parse_virtual_camera_config_mapping,
)
from virtual_camera.legacy_io import (
    load_camera_intrinsics,
    load_ego_extrinsics_se3,
)
from virtual_camera.optical_frames import (
    R_FLU_FROM_OPTICAL_ZERO,
    optical_angles_to_rotmat,
    rotmat_to_optical_angles_deg,
)
from virtual_camera.rig import (
    EMBODIMENT_PROFILES,
    EmbodimentProfile,
    PikaGravityLeveledHeadRemapper,
    VirtualCameraRig,
    VirtualCameraView,
    build_virtual_camera_rig,
    build_virtual_camera_view,
    head_camera_extrinsic,
    project_points_in_camera_to_raw_uv,
)

__all__ = [
    "CAMERA_SLOTS",
    "CameraExtrinsic",
    "CameraIntrinsics",
    "CameraSlot",
    "CanonicalFingertipConfig",
    "DEFAULT_VIRTUAL_CAMERA_CONFIG_PATH",
    "EMBODIMENT_PROFILES",
    "EmbodimentProfile",
    "PikaGravityLeveledHeadRemapper",
    "R_FLU_FROM_OPTICAL_ZERO",
    "VirtualCameraConfig",
    "VirtualCameraLayerConfig",
    "VirtualCameraRig",
    "VirtualCameraView",
    "build_virtual_camera_rig",
    "build_virtual_camera_view",
    "head_camera_extrinsic",
    "has_virtual_camera_sections",
    "load_camera_intrinsics",
    "load_ego_extrinsics_se3",
    "load_virtual_camera_config",
    "optical_angles_to_rotmat",
    "parse_virtual_camera_config_mapping",
    "project_points_in_camera_to_raw_uv",
    "rotmat_to_optical_angles_deg",
]
