"""``data_pipeline.raw_sync`` —— 原始 Pika 多传感器同步体检、精确纳秒对齐与连续切段子包。

单功能模块划分：
- ``models``：原始通道常量（引自 ``embodiment_specs``）与不可变数据模型
- ``timestamp_cadence``：精确 int64 纳秒解析、有理数帧率步长边界与最近邻匹配
- ``channel_loader``：传感器子目录发现与流加载
- ``sync_stats``：N 组频率与跨通道对等同步差统计
- ``pose_jump_detector``：基于 ``se3_math`` 的 SO(3) 高频位姿跳变与冻结检测
- ``duplicate_frame_dp``：O(N) 动态规划重复图像帧消解
- ``segment_slicer``：连续段切分、最短片段过滤与尾部静态裁剪
- ``episode_aligner``：单集对齐总编排 ``align_and_filter_episode``
- ``filter_cli``：终端报告格式化与 CLI 入口
"""

from __future__ import annotations

from data_pipeline.raw_sync.channel_loader import (
    IGNORED_FILENAMES,
    discover_all_raw_channels,
    discover_episode_dirs,
    load_episode_streams,
    load_gripper_json_distance_m,
    load_raw_channel,
    read_episode_instruction,
)
from data_pipeline.raw_sync.double_click_trim import (
    DEFAULT_DOUBLE_CLICK_TRIM_CONFIG,
    DoubleClickTrimConfig,
    DoubleClickTrimResult,
    detect_bimanual_double_click_cutoff_ns,
)
from data_pipeline.raw_sync.duplicate_frame_dp import resolve_duplicate_camera_matches
from data_pipeline.raw_sync.episode_aligner import align_and_filter_episode
from data_pipeline.raw_sync.filter_cli import (
    build_arg_parser,
    format_plan_summary,
    main,
)
from data_pipeline.raw_sync.models import (
    ChannelGroupStat,
    EpisodeFilterPlan,
    FilterConfig,
    GRIPPER_CHANNELS,
    HEAD_POSE_CHANNEL,
    HEAD_RAW_CHANNEL,
    LEFT_GRIPPER_CHANNEL,
    LEFT_POSE_CHANNEL,
    LEFT_RAW_CHANNEL,
    PeerDeltaGroupStat,
    PoseChannelReport,
    PoseJumpEvent,
    RIGHT_GRIPPER_CHANNEL,
    RIGHT_POSE_CHANNEL,
    RIGHT_RAW_CHANNEL,
    RawChannelStream,
    SegmentSlice,
    UMI_CAMERA_CHANNELS,
    UMI_EGO_CAMERA_CHANNELS,
    UMI_EGO_POSE_CHANNELS,
    UMI_POSE_CHANNELS,
)
from data_pipeline.raw_sync.pose_jump_detector import (
    POSE_BOUNDARY_EPS,
    detect_pose_freeze_runs,
    detect_raw_pose_jumps,
    geodesic_angle_deg,
    geodesic_angle_deg_batch,
    map_pose_jumps_to_aligned_frames,
    position_jump_coherence,
    rpy_to_rotmats,
)
from data_pipeline.raw_sync.segment_slicer import (
    build_continuous_segments,
    trim_static_tail,
)
from data_pipeline.raw_sync.sync_stats import (
    compute_channel_group_stats,
    compute_peer_delta_group_stats,
)
from data_pipeline.raw_sync.timestamp_cadence import (
    NS_PER_MS,
    NS_PER_SEC,
    build_causal_zoh_grid,
    cadence_bounds_ns,
    detect_cadence_breaks,
    frame_interval_error_ratio_ns,
    match_camera_causal_zoh,
    nearest_indices,
    parse_timestamp_ns,
    window_edges_ns,
)

__all__ = [
    "ChannelGroupStat",
    "DEFAULT_DOUBLE_CLICK_TRIM_CONFIG",
    "DoubleClickTrimConfig",
    "DoubleClickTrimResult",
    "EpisodeFilterPlan",
    "FilterConfig",
    "GRIPPER_CHANNELS",
    "HEAD_POSE_CHANNEL",
    "HEAD_RAW_CHANNEL",
    "IGNORED_FILENAMES",
    "LEFT_GRIPPER_CHANNEL",
    "LEFT_POSE_CHANNEL",
    "LEFT_RAW_CHANNEL",
    "NS_PER_MS",
    "NS_PER_SEC",
    "POSE_BOUNDARY_EPS",
    "PeerDeltaGroupStat",
    "PoseChannelReport",
    "PoseJumpEvent",
    "RIGHT_GRIPPER_CHANNEL",
    "RIGHT_POSE_CHANNEL",
    "RIGHT_RAW_CHANNEL",
    "RawChannelStream",
    "SegmentSlice",
    "UMI_CAMERA_CHANNELS",
    "UMI_EGO_CAMERA_CHANNELS",
    "UMI_EGO_POSE_CHANNELS",
    "UMI_POSE_CHANNELS",
    "align_and_filter_episode",
    "build_arg_parser",
    "build_causal_zoh_grid",
    "build_continuous_segments",
    "cadence_bounds_ns",
    "compute_channel_group_stats",
    "compute_peer_delta_group_stats",
    "detect_bimanual_double_click_cutoff_ns",
    "detect_cadence_breaks",
    "detect_pose_freeze_runs",
    "detect_raw_pose_jumps",
    "discover_all_raw_channels",
    "discover_episode_dirs",
    "format_plan_summary",
    "frame_interval_error_ratio_ns",
    "geodesic_angle_deg",
    "geodesic_angle_deg_batch",
    "load_episode_streams",
    "load_gripper_json_distance_m",
    "load_raw_channel",
    "main",
    "map_pose_jumps_to_aligned_frames",
    "match_camera_causal_zoh",
    "nearest_indices",
    "parse_timestamp_ns",
    "position_jump_coherence",
    "read_episode_instruction",
    "resolve_duplicate_camera_matches",
    "rpy_to_rotmats",
    "trim_static_tail",
    "window_edges_ns",
]
