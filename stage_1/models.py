"""Stage 1 data models and channel constants for Pika sensor alignment & filtering."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Any

import numpy as np

# Core channels required for UMI + Ego (8 channels) vs Pure UMI (6 channels)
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
    """Validated configuration for Stage 1 alignment and quality filtering."""

    mode: str = "umi_ego"  # "umi_ego" or "umi"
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
    """Strictly ascending raw timestamps (exact int64 ns) and filenames for one sensor channel."""

    channel: str
    timestamps_ns: np.ndarray  # shape (N,), int64 nanoseconds, strictly increasing
    filenames: tuple[str, ...]  # length N


@dataclass(frozen=True)
class ChannelGroupStat:
    """Per-group frequency summary (over overlap window) for one sensor channel."""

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
    """Overlap-consistent |t_peer - t_ref| sync delta stats (ms) + full-timeline rejection counts."""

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
    """Single threshold-crossing transition in a raw high-rate pose stream."""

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
    """Raw high-rate pose anomaly screening & Euler wrap-around report for one tracker."""

    channel: str
    raw_count: int
    raw_max_dp_mm: float
    raw_max_drot_deg: float
    euler_wrap_count: int  # Diagnostic only (NOT an error, never filtered)
    jump_events: list[PoseJumpEvent]
    direction_coherence_median: float | None  # Cosine similarity to mean jump vector if >= 2 pos jumps


@dataclass(frozen=True)
class SegmentSlice:
    """Half-open index slice [start, end) into the aligned reference timeline."""

    start: int
    end: int
    length: int
    t_start_sec: float
    t_end_sec: float
    duration_s: float


@dataclass(frozen=True)
class EpisodeFilterPlan:
    """Inspectable alignment plan, diagnostics, and surviving continuous segments."""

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
