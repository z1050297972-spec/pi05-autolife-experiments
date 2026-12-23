"""原始采集多通道同步体检的数据模型与通道常量（Pika UMI+Ego / Pure UMI）。"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Any

import numpy as np

# UMI + Ego（8 核心通道）与纯 UMI（6 核心通道）所需原始通道常量
UMI_EGO_CAMERA_CHANNELS: tuple[str, ...] = (
    "camera/color/pikaDepthCamera_h",
    "camera/color/pikaDepthCamera_l",
    "camera/color/pikaDepthCamera_r",
)
UMI_CAMERA_CHANNELS: tuple[str, ...] = (
    "camera/color/pikaDepthCamera_l",
    "camera/color/pikaDepthCamera_r",
)
UMI_EGO_POSE_CHANNELS: tuple[str, ...] = (
    "localization/pose/pika_h",
    "localization/pose/pika_l",
    "localization/pose/pika_r",
)
UMI_POSE_CHANNELS: tuple[str, ...] = (
    "localization/pose/pika_l",
    "localization/pose/pika_r",
)
GRIPPER_CHANNELS: tuple[str, ...] = (
    "gripper/encoder/pika_l",
    "gripper/encoder/pika_r",
)
HEAD_POSE_CHANNEL = "localization/pose/pika_h"


@dataclass(frozen=True)
class FilterConfig:
    """原始多传感器对齐与质量过滤的校验配置。"""

    mode: str = "umi_ego"  # "umi_ego" 或 "umi"
    target_fps: float = 30.0
    reference_channel: str = "camera/color/pikaDepthCamera_l"
    max_interval_error_ratio: float = 0.20
    max_camera_sync_delta_ms: float = 20.0
    max_highrate_sync_delta_ms: float = 10.0
    reject_duplicate_camera_match: bool = True
    raw_pose_jump_mm: float = 5.0
    raw_pose_jump_deg: float = 2.0
    split_on_hand_pose_jump: bool = True
    split_on_head_pose_jump: bool = False
    min_segment_frames: int = 90
    num_groups: int = 10

    def __post_init__(self) -> None:
        if self.mode not in ("umi_ego", "umi"):
            raise ValueError(f"mode must be 'umi_ego' or 'umi', got {self.mode!r}")
        for name, val in (
            ("target_fps", self.target_fps),
            ("max_interval_error_ratio", self.max_interval_error_ratio),
            ("max_camera_sync_delta_ms", self.max_camera_sync_delta_ms),
            ("max_highrate_sync_delta_ms", self.max_highrate_sync_delta_ms),
            ("raw_pose_jump_mm", self.raw_pose_jump_mm),
            ("raw_pose_jump_deg", self.raw_pose_jump_deg),
        ):
            if not math.isfinite(val) or val <= 0.0:
                raise ValueError(f"{name} must be a finite positive float, got {val!r}")
        if self.max_interval_error_ratio >= 1.0:
            raise ValueError(
                f"max_interval_error_ratio must be < 1.0 (a 1-frame drop is 1.0), got {self.max_interval_error_ratio!r}"
            )
        if self.min_segment_frames < 2:
            raise ValueError(f"min_segment_frames must be >= 2, got {self.min_segment_frames!r}")
        if self.num_groups < 1:
            raise ValueError(f"num_groups must be >= 1, got {self.num_groups!r}")
        if self.reference_channel not in self.camera_channels:
            raise ValueError(
                f"reference_channel {self.reference_channel!r} must be one of {self.camera_channels}"
            )

    @property
    def camera_channels(self) -> tuple[str, ...]:
        return UMI_EGO_CAMERA_CHANNELS if self.mode == "umi_ego" else UMI_CAMERA_CHANNELS

    @property
    def pose_channels(self) -> tuple[str, ...]:
        return UMI_EGO_POSE_CHANNELS if self.mode == "umi_ego" else UMI_POSE_CHANNELS

    @property
    def highrate_channels(self) -> tuple[str, ...]:
        return self.pose_channels + GRIPPER_CHANNELS

    @property
    def core_channels(self) -> tuple[str, ...]:
        return self.camera_channels + self.highrate_channels


@dataclass(frozen=True)
class RawChannelStream:
    """单个传感器通道严格递增的精确 int64 纳秒时间戳与文件名序列。"""

    channel: str
    timestamps_ns: np.ndarray  # shape (N,), int64 nanoseconds, strictly increasing
    filenames: tuple[str, ...]  # length N


@dataclass(frozen=True)
class ChannelGroupStat:
    """单个传感器通道在重叠窗口内的分组频率统计。"""

    channel: str
    raw_count: int
    overall_hz: float | None
    group_hz: list[float | None]
    mean_hz: float | None
    std_hz: float | None
    min_hz: float | None
    max_hz: float | None
    dt_p50_ms: float | None
    dt_p95_ms: float | None
    dt_max_ms: float | None


@dataclass(frozen=True)
class PeerDeltaGroupStat:
    """跨通道对等同步时间差 |t_peer - t_ref|（ms）分组统计与全时间轴超限计数。"""

    channel: str
    is_camera: bool
    tolerance_ms: float
    group_mean_ms: list[float | None]
    group_max_ms: list[float | None]
    mean_of_group_means_ms: float | None
    overlap_p50_ms: float | None
    overlap_p95_ms: float | None
    overlap_max_ms: float | None
    overlap_exceed_count: int
    out_of_overlap_exceed_count: int
    duplicate_match_count: int


@dataclass(frozen=True)
class PoseJumpEvent:
    """原始高频位姿流中单次超阈值的相邻帧跳变事件。"""

    raw_index_from: int
    raw_index_to: int
    t_from_sec: float
    t_to_sec: float
    dt_ms: float
    dp_mm: float
    drot_deg: float
    dxyz_mm: tuple[float, float, float]


@dataclass(frozen=True)
class PoseChannelReport:
    """单个定位器通道的原始高频位姿跳变筛查与欧拉角翻折审计报告。"""

    channel: str
    raw_count: int
    raw_max_dp_mm: float
    raw_max_drot_deg: float
    euler_wrap_count: int  # 仅诊断统计（非异常，绝不据此过滤）
    jump_events: list[PoseJumpEvent]
    direction_coherence_median: float | None  # >=2 次位置跳变时与平均跳变方向的余弦相似度中位数


@dataclass(frozen=True)
class SegmentSlice:
    """对齐后参考时间轴上的左闭右开连续切片 [start, end)。"""

    start: int
    end: int
    length: int
    t_start_sec: float
    t_end_sec: float
    duration_s: float


@dataclass(frozen=True)
class EpisodeFilterPlan:
    """单条 episode 的可审查对齐计划、诊断统计与保留连续片段。"""

    episode_dir: str
    config: dict[str, Any]
    overlap_start_sec: float
    overlap_end_sec: float
    overlap_duration_s: float
    total_ref_frames: int
    interval_breaks: list[dict[str, Any]]
    sync_bad_frames: list[int]
    duplicate_camera_frames: list[int]
    pose_jump_breaks: list[dict[str, Any]]
    optional_channel_warnings: list[str]
    channel_group_stats: list[ChannelGroupStat]
    peer_delta_group_stats: list[PeerDeltaGroupStat]
    pose_reports: list[PoseChannelReport]
    kept_segments: list[SegmentSlice]
    short_segments: list[SegmentSlice]
    kept_frames: int
    kept_ratio: float
    verdict: str  # "PASS", "WARN", "REJECT"
    verdict_reasons: list[str]
    segment_matched_files: list[dict[str, list[str]]]
    segment_ref_timestamps: list[list[float]]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


__all__ = [
    "ChannelGroupStat",
    "EpisodeFilterPlan",
    "FilterConfig",
    "GRIPPER_CHANNELS",
    "HEAD_POSE_CHANNEL",
    "PeerDeltaGroupStat",
    "PoseChannelReport",
    "PoseJumpEvent",
    "RawChannelStream",
    "SegmentSlice",
    "UMI_CAMERA_CHANNELS",
    "UMI_EGO_CAMERA_CHANNELS",
    "UMI_EGO_POSE_CHANNELS",
    "UMI_POSE_CHANNELS",
]
