"""方案 A 跨模块冻结契约（导出器 ↔ 训练 ↔ 数据工具 ↔ 推理 ↔ 真机）。

只放常量，不放逻辑；任何字段变更都必须同步 pika_studio 的 ``pika_to_lerobot_pi05.py``。
"""

from __future__ import annotations

from typing import Literal

# --- 20D 双臂布局（每臂：xyz + 列优先 rot6d + 绝对夹爪 [0,1]） -------------------
STATE_20D_NAMES: tuple[str, ...] = (
    "left_x", "left_y", "left_z",
    "left_r00", "left_r10", "left_r20", "left_r01", "left_r11", "left_r21",
    "left_gripper",
    "right_x", "right_y", "right_z",
    "right_r00", "right_r10", "right_r20", "right_r01", "right_r11", "right_r21",
    "right_gripper",
)
ACTION_20D_NAMES: tuple[str, ...] = (
    "left_dx", "left_dy", "left_dz",
    "left_dr00", "left_dr10", "left_dr20", "left_dr01", "left_dr11", "left_dr21",
    "left_gripper",
    "right_dx", "right_dy", "right_dz",
    "right_dr00", "right_dr10", "right_dr20", "right_dr01", "right_dr11", "right_dr21",
    "right_gripper",
)

# --- 数据集元数据（info.json / autolife_deploy_meta.json / pi05_chunk_anchored_stats.json）
EXPECTED_ACTION_SEMANTICS = "canonical_e_star_20d"
EXPECTED_ACTION_CHUNK_REPRESENTATION = "chunk_anchored_se3"
EXPECTED_PARQUET_ACTION_STORAGE = "step_delta_e_star_20d_composable_to_chunk_anchored"
EXPECTED_ROTATION_6D_ORDER = "column_major_r00_r10_r20_r01_r11_r21"
EXPECTED_CHUNK_STATS_SCHEMA = "pika_pi05_chunk_anchored_stats_v1"

# --- 采集模式：umi_ego（头摄 + 双腕）/ umi（仅双腕） ------------------------------
StateMode = Literal["umi_ego", "umi"]
VALID_STATE_MODES: tuple[StateMode, ...] = ("umi_ego", "umi")
EXPECTED_STATE_FORMAT_BY_MODE: dict[str, str] = {
    "umi_ego": "canonical_c_e_star_20d",
    "umi": "canonical_inter_hand_e_star_20d",
}
EXPECTED_EMPTY_CAMERAS_BY_MODE: dict[str, int] = {"umi_ego": 0, "umi": 1}

# --- 相机：Pika 原始通道 → LeRobot 特征键 ------------------------------------------
HEAD_RAW_CHANNEL = "camera/color/pikaDepthCamera_h"
LEFT_RAW_CHANNEL = "camera/color/pikaDepthCamera_l"
RIGHT_RAW_CHANNEL = "camera/color/pikaDepthCamera_r"
HEAD_CAM_KEY = "observation.images.base_0_rgb"
LEFT_WRIST_CAM_KEY = "observation.images.left_wrist_0_rgb"
RIGHT_WRIST_CAM_KEY = "observation.images.right_wrist_0_rgb"
EXPECTED_CAMERA_FEATURE_MAP_BY_MODE: dict[str, dict[str, str]] = {
    "umi_ego": {
        HEAD_RAW_CHANNEL: HEAD_CAM_KEY,
        LEFT_RAW_CHANNEL: LEFT_WRIST_CAM_KEY,
        RIGHT_RAW_CHANNEL: RIGHT_WRIST_CAM_KEY,
    },
    "umi": {
        LEFT_RAW_CHANNEL: LEFT_WRIST_CAM_KEY,
        RIGHT_RAW_CHANNEL: RIGHT_WRIST_CAM_KEY,
    },
}

# --- AutoLife 夹爪规范参考点（Stage 2.3） -------------------------------------------
GripperRef = Literal["pad_bbox_center", "pad_area_centroid", "distal_tip"]
VALID_GRIPPER_REFS: tuple[GripperRef, ...] = ("pad_bbox_center", "pad_area_centroid", "distal_tip")
