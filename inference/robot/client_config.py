"""机器人端推理客户端的配置、边界校验与会话结果数据类。"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from inference.shared.protocol import VALID_IMAGE_ENCODINGS, ImageEncoding
from relative_pose.gripper_norm import parse_gripper_01
from se3_math.validators import as_finite_vec

__all__ = ["ClientConfig", "SessionSummary"]


@dataclass
class ClientConfig:
    """同步滚动推理客户端配置（默认值与 CLI 默认值保持一致）。"""

    server_url: str = "http://127.0.0.1:8080"
    token: str = ""
    task: str = "pick up the object"
    mode: str = "dry_run"  # dry_run | step_confirm | closed_loop_safe
    image_encoding: ImageEncoding = "raw_rgb224"
    state_format: str = "eef20d"
    steps: int = 5  # <= 0 表示一直运行，直到中断或急停
    k_exec: int = 10
    hz: float = 10.0
    post_chunk_settle_s: float = 0.0
    active_arms: tuple[str, ...] = ("right",)
    max_step_m: float = 0.015
    max_rot_deg: float = 5.0
    max_gripper_step_01: float = 0.15
    test_scale_m: float = 0.01
    connect_timeout_s: float = 1.5
    read_timeout_s: float = 3.0
    write_timeout_s: float = 2.0
    health_timeout_s: float = 1.0
    obs_timeout_s: float = 1.0
    max_frame_age_ms: float = 250.0
    max_camera_skew_ms: float = 100.0
    max_consecutive_timeouts: int = 1
    heartbeat_interval_s: float = 0.0  # > 0 时启用后台 /health 心跳看门狗
    save_frames: bool = False
    log_dir: str | Path | None = None
    install_signal_handlers: bool = True
    gripper_reference: str = "pad_bbox_center"
    neck_deg_fallback: tuple[float, float, float] | None = None
    leg_waist_deg_fallback: tuple[float, float, float, float] | None = None
    allow_state_format_mismatch: bool = False
    pre_pose: str = "none"  # none | umi_ego_ready
    pre_pose_state_20d: tuple[float, ...] | None = None
    pre_pose_max_steps: int = 80
    pre_pose_pos_tol_m: float = 0.015
    pre_pose_rot_tol_deg: float = 3.5
    pre_pose_gripper_tol_01: float = 0.06
    strict_init_state: bool = False
    init_state_ood_limit: float = 1.15

    @property
    def require_full_head_pose(self) -> bool:
        """实机模式下 canonical_c 编码必须拿到完整头部位姿（拒绝零腰角静默偏差）。"""
        return self.mode != "dry_run" and self.state_format == "canonical_c_e_star_20d"

    def validate(self) -> None:
        """构造期参数边界检查（越界直接抛出 ``ValueError``）。"""
        if self.image_encoding not in VALID_IMAGE_ENCODINGS:
            raise ValueError(f"Invalid image_encoding: {self.image_encoding!r}")
        if self.max_consecutive_timeouts < 1:
            raise ValueError("max_consecutive_timeouts must be >= 1")
        if not self.token or not self.token.strip():
            raise ValueError("Client Bearer token must be non-empty")
        if isinstance(self.k_exec, bool) or not isinstance(self.k_exec, int) or self.k_exec < 1:
            raise ValueError(f"k_exec must be int >= 1, got {self.k_exec!r}")
        if not np.isfinite(self.hz) or not (0.5 <= float(self.hz) <= 100.0):
            raise ValueError(f"hz must be finite in [0.5, 100.0], got {self.hz!r}")
        if not np.isfinite(self.max_step_m) or not (0.0 < float(self.max_step_m) < 0.05):
            raise ValueError(f"max_step_m must be finite in (0, 0.05), got {self.max_step_m!r}")
        if not np.isfinite(self.max_rot_deg) or not (0.0 < float(self.max_rot_deg) <= 30.0):
            raise ValueError(f"max_rot_deg must be finite in (0, 30.0], got {self.max_rot_deg!r}")
        if not np.isfinite(self.max_gripper_step_01) or not (
            0.0 < float(self.max_gripper_step_01) <= 1.0
        ):
            raise ValueError(
                f"max_gripper_step_01 must be finite in (0, 1.0], got {self.max_gripper_step_01!r}"
            )
        for tname in (
            "connect_timeout_s",
            "read_timeout_s",
            "write_timeout_s",
            "health_timeout_s",
            "obs_timeout_s",
        ):
            tv = getattr(self, tname)
            if not np.isfinite(tv) or float(tv) <= 0.0:
                raise ValueError(f"{tname} must be finite > 0, got {tv!r}")
        if self.pre_pose_state_20d is not None:
            st = as_finite_vec(self.pre_pose_state_20d, 20, "target_state_20d")
            parse_gripper_01(st[9], "left_gripper", clip=False)
            parse_gripper_01(st[19], "right_gripper", clip=False)


@dataclass
class SessionSummary:
    """``SyncInferenceClient.run()`` 的返回结果。"""

    steps_completed: int
    estopped: bool
    stop_reason: str | None
    log_path: Path | None
    rtt_ms_mean: float | None
    infer_ms_mean: float | None
    last_chunk_shape: tuple[int, int] | None
    has_norm_stats: bool | None
    action_semantics: str | None
