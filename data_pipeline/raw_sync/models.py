"""原始采集多通道同步体检的数据模型与通道集合（通道路径唯一真源来自 ``embodiment_specs``）。"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

from embodiment_specs import (
    HEAD_POSE_CHANNEL,
    HEAD_RAW_CHANNEL,
    LEFT_GRIPPER_CHANNEL,
    LEFT_POSE_CHANNEL,
    LEFT_RAW_CHANNEL,
    RIGHT_GRIPPER_CHANNEL,
    RIGHT_POSE_CHANNEL,
    RIGHT_RAW_CHANNEL,
)
from policy_contract import validate_state_mode
from se3_math import as_finite_float, as_finite_int, as_positive_int, as_strict_bool

UMI_EGO_CAMERA_CHANNELS: tuple[str, ...] = (
    HEAD_RAW_CHANNEL,
    LEFT_RAW_CHANNEL,
    RIGHT_RAW_CHANNEL,
)
UMI_CAMERA_CHANNELS: tuple[str, ...] = (
    LEFT_RAW_CHANNEL,
    RIGHT_RAW_CHANNEL,
)
UMI_EGO_POSE_CHANNELS: tuple[str, ...] = (
    HEAD_POSE_CHANNEL,
    LEFT_POSE_CHANNEL,
    RIGHT_POSE_CHANNEL,
)
UMI_POSE_CHANNELS: tuple[str, ...] = (
    LEFT_POSE_CHANNEL,
    RIGHT_POSE_CHANNEL,
)
GRIPPER_CHANNELS: tuple[str, ...] = (
    LEFT_GRIPPER_CHANNEL,
    RIGHT_GRIPPER_CHANNEL,
)


@dataclass(frozen=True)
class FilterConfig:
    """原始多传感器对齐与质量过滤的校验配置。"""

    mode: str = "umi_ego"
    require_head_pose: bool | None = None
    target_fps: float = 30.0
    reference_channel: str = LEFT_RAW_CHANNEL

    max_interval_error_ratio: float = 0.20
    max_camera_sync_delta_ms: float = 20.0
    max_highrate_sync_delta_ms: float = 10.0
    reject_duplicate_camera_match: bool = True

    raw_pose_jump_mm: float = 5.0
    raw_pose_jump_deg: float = 2.0

    split_on_hand_pose_jump: bool = True
    split_on_head_pose_jump: bool = False

    min_segment_frames: int = 30
    num_groups: int = 10

    bridge_single_frame_drops: bool = False
    max_bridged_camera_age_periods: float = 2.2
    trim_double_click: bool = False
    drop_idle_tail_fragments: bool = False
    idle_tail_max_frames: int = 120
    idle_tail_open_floor_m: float = 0.082
    idle_tail_max_stroke_m: float = 0.005

    def __post_init__(self) -> None:
        validate_state_mode(self.mode)
        if self.require_head_pose is not None:
            as_strict_bool(self.require_head_pose, "require_head_pose")
        if self.mode == "umi" and self.require_head_pose is True:
            raise ValueError("require_head_pose=True is incompatible with mode='umi'")
        for name, flag in (
            ("reject_duplicate_camera_match", self.reject_duplicate_camera_match),
            ("split_on_hand_pose_jump", self.split_on_hand_pose_jump),
            ("split_on_head_pose_jump", self.split_on_head_pose_jump),
            ("bridge_single_frame_drops", self.bridge_single_frame_drops),
            ("trim_double_click", self.trim_double_click),
            ("drop_idle_tail_fragments", self.drop_idle_tail_fragments),
        ):
            as_strict_bool(flag, name)
        for name, val in (
            ("target_fps", self.target_fps),
            ("max_interval_error_ratio", self.max_interval_error_ratio),
            ("max_camera_sync_delta_ms", self.max_camera_sync_delta_ms),
            ("max_highrate_sync_delta_ms", self.max_highrate_sync_delta_ms),
            ("raw_pose_jump_mm", self.raw_pose_jump_mm),
            ("raw_pose_jump_deg", self.raw_pose_jump_deg),
            ("max_bridged_camera_age_periods", self.max_bridged_camera_age_periods),
        ):
            fval = as_finite_float(val, name)
            if fval <= 0.0:
                raise ValueError(f"{name} must be a finite positive float, got {val!r}")
        if self.max_interval_error_ratio >= 1.0:
            raise ValueError(
                f"max_interval_error_ratio must be < 1.0 (a 1-frame drop is 1.0), got {self.max_interval_error_ratio!r}"
            )
        as_finite_int(self.min_segment_frames, "min_segment_frames", min_val=2)
        as_positive_int(self.num_groups, "num_groups")
        as_positive_int(self.idle_tail_max_frames, "idle_tail_max_frames")
        as_finite_float(self.idle_tail_open_floor_m, "idle_tail_open_floor_m", min_val=0.0)
        as_finite_float(self.idle_tail_max_stroke_m, "idle_tail_max_stroke_m", min_val=0.0)
        if self.reference_channel not in self.camera_channels:
            raise ValueError(
                f"reference_channel {self.reference_channel!r} must be one of {self.camera_channels}"
            )

    @property
    def effective_require_head_pose(self) -> bool:
        if self.require_head_pose is not None:
            return self.require_head_pose
        return self.mode == "umi_ego"

    @property
    def camera_channels(self) -> tuple[str, ...]:
        return UMI_EGO_CAMERA_CHANNELS if self.mode == "umi_ego" else UMI_CAMERA_CHANNELS

    @property
    def pose_channels(self) -> tuple[str, ...]:
        return UMI_EGO_POSE_CHANNELS if self.effective_require_head_pose else UMI_POSE_CHANNELS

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
    timestamps_ns: np.ndarray
    filenames: tuple[str, ...]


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
    """跨通道对等同步时间差 ``|t_peer - t_ref|``（ms）分组统计与全时间轴超限计数。"""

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
    euler_wrap_count: int
    jump_events: list[PoseJumpEvent]
    direction_coherence_median: float | None


@dataclass(frozen=True)
class SegmentSlice:
    """对齐后参考时间轴上的左闭右开连续切片 ``[start, end)``。"""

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
    verdict: str
    verdict_reasons: list[str]
    segment_matched_files: list[dict[str, list[str]]]
    segment_ref_timestamps: list[list[float]]
    total_grid_frames: int = 0
    trimmed_ref_frames: int = 0
    trimmed_double_click: dict[str, Any] | None = None
    bridged_camera_frames_by_channel: dict[str, int] | None = None
    total_bridged_camera_frames: int = 0
    dropped_idle_tail_segments: list[tuple[int, int, int]] | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


__all__ = [
    "ChannelGroupStat",
    "EpisodeFilterPlan",
    "FilterConfig",
    "GRIPPER_CHANNELS",
    "HEAD_POSE_CHANNEL",
    "HEAD_RAW_CHANNEL",
    "LEFT_GRIPPER_CHANNEL",
    "LEFT_POSE_CHANNEL",
    "LEFT_RAW_CHANNEL",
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
]
