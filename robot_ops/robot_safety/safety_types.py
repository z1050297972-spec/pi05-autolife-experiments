"""AutoLife 310 机载安全围栏核心常量、枚举、异常与不可变数据结构。"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any

import numpy as np

from device_connect.autolife_ros2_protocol import (
    ALLOWED_GRIPPER_COMMAND_KEYS,
    REQUIRED_EEF_COMMAND_KEYS,
)
from embodiment_specs import (
    AUTOLIFE_GRIPPER_MODEL_GAP_MPS,
    ArmSide,
    DEFAULT_MIN_BIMANUAL_TIP_SEP_M,
    DEFAULT_NODE_ID,
    DEFAULT_SAFE_WS_MAX_M,
    DEFAULT_SAFE_WS_MIN_M,
    FACTORY_EEF_MAX_STEP_M,
    FACTORY_EEF_WS_MAX_M,
    FACTORY_EEF_WS_MIN_M,
    VALID_ARM_SIDES,
)
from gripper_mapping import AutolifeGripperRangeMapper, GripperStepClampResult
from policy_contract import ActionSemantics, VALID_ACTION_SEMANTICS
from se3_math import freeze_array, validate_se3
from se3_math.rot6d import strict_rot6d_col_major_to_rotmat as rot6d_col_major_to_rotmat
from se3_math.validators import (
    as_finite_float,
    as_finite_vec,
    as_positive_int,
    as_strict_bool,
    bound_scalar,
)

ESTOP_MANUAL_RESET_ACK: str = "CONFIRM_MANUAL_RESET"

_DEFAULT_STEP_M = 0.015
_DEFAULT_ROT_DEG = 5.0
HARD_MAX_ROT_DEG: float = 30.0
HARD_MAX_TEST_SCALE_M: float = 0.02
HARD_MIN_HZ: float = 0.5
HARD_MAX_HZ: float = 100.0
MAX_FUTURE_SKEW_S: float = 0.005


class ExecutionMode(str, Enum):
    DRY_RUN = "dry_run"
    STEP_CONFIRM = "step_confirm"
    CLOSED_LOOP_SAFE = "closed_loop_safe"


class ObservationReadError(RuntimeError):
    def __init__(self, message: str, *, kind: str = "read_error") -> None:
        super().__init__(message)
        self.kind = kind


class PublishAbortedError(RuntimeError):
    """指令下发前被急停、关闭、代次切换、看门狗或观测过期门禁阻断。"""


def _serialize(v: Any) -> Any:
    if isinstance(v, np.ndarray):
        return v.astype(np.float64).tolist()
    if isinstance(v, Enum):
        return v.value
    if isinstance(v, tuple):
        return [_serialize(x) for x in v]
    return v.to_dict() if hasattr(v, "to_dict") else v


class _DictMixin:
    def to_dict(self) -> dict[str, Any]:
        return {k: _serialize(v) for k, v in self.__dict__.items()}


@dataclass
class RobotObservation(_DictMixin):
    ts_ns: int
    left_pos: np.ndarray
    left_quat_xyzw: np.ndarray
    right_pos: np.ndarray
    right_quat_xyzw: np.ndarray
    left_gripper_01: float
    right_gripper_01: float
    neck_deg: np.ndarray | None = None
    left_arm_deg: np.ndarray | None = None
    right_arm_deg: np.ndarray | None = None
    recv_monotonic_ns: int | None = None
    source_eef_ts_s: float | None = None
    source_joints_ts_s: float | None = None
    leg_waist_deg: np.ndarray | None = None
    head_pos: np.ndarray | None = None
    head_quat_xyzw: np.ndarray | None = None

    def copy(self, *, read_only: bool = False) -> RobotObservation:
        as_strict_bool(read_only, "read_only")

        def _cp(a: np.ndarray | None) -> np.ndarray | None:
            if a is None:
                return None
            out = np.array(a, copy=True)
            if read_only:
                out.setflags(write=False)
            return out

        return RobotObservation(
            self.ts_ns,
            _cp(self.left_pos),  # type: ignore[arg-type]
            _cp(self.left_quat_xyzw),  # type: ignore[arg-type]
            _cp(self.right_pos),  # type: ignore[arg-type]
            _cp(self.right_quat_xyzw),  # type: ignore[arg-type]
            self.left_gripper_01,
            self.right_gripper_01,
            _cp(self.neck_deg),
            _cp(self.left_arm_deg),
            _cp(self.right_arm_deg),
            self.recv_monotonic_ns,
            self.source_eef_ts_s,
            self.source_joints_ts_s,
            _cp(self.leg_waist_deg),
            _cp(self.head_pos),
            _cp(self.head_quat_xyzw),
        )

    def get_arm_pose(self, side: ArmSide) -> tuple[np.ndarray, np.ndarray]:
        if side not in VALID_ARM_SIDES:
            raise ValueError(f"Invalid arm side: {side!r}")
        if side == "left":
            return np.array(self.left_pos, copy=True), np.array(self.left_quat_xyzw, copy=True)
        return np.array(self.right_pos, copy=True), np.array(self.right_quat_xyzw, copy=True)

    def get_arm_joints_deg(self, side: ArmSide) -> np.ndarray | None:
        if side not in VALID_ARM_SIDES:
            raise ValueError(f"Invalid arm side: {side!r}")
        arr = self.left_arm_deg if side == "left" else self.right_arm_deg
        return None if arr is None else np.array(arr, copy=True)

    def get_gripper_01(self, side: ArmSide) -> float:
        if side not in VALID_ARM_SIDES:
            raise ValueError(f"Invalid arm side: {side!r}")
        return float(self.left_gripper_01 if side == "left" else self.right_gripper_01)


@dataclass(frozen=True)
class SafetyConfig(_DictMixin):
    """不可变安全围栏配置（含四重硬性边界与三道实测物理熔断参数）。"""

    mode: ExecutionMode = ExecutionMode.DRY_RUN
    active_arms: tuple[ArmSide, ...] = ("right",)
    max_step_m: float = _DEFAULT_STEP_M
    max_rot_deg: float = _DEFAULT_ROT_DEG
    max_gripper_step_01: float = 0.15
    ws_min_m: tuple[float, float, float] = DEFAULT_SAFE_WS_MIN_M
    ws_max_m: tuple[float, float, float] = DEFAULT_SAFE_WS_MAX_M
    command_timeout_s: float = 1.0
    obs_max_age_s: float = 1.0
    anchor_max_age_s: float | None = None
    max_consecutive_stale_obs: int = 3
    max_sync_skew_s: float = 0.2
    ws_entry_tol_m: float | None = None
    max_anchor_drift_m: float | None = None
    max_anchor_rot_drift_deg: float | None = None
    max_feedback_rot_jump_deg: float = 60.0
    confirm_max_drift_m: float | None = None
    confirm_max_rot_drift_deg: float | None = None
    table_height_m: float | None = None
    table_clearance_m: float = 0.05
    fingertip_table_margin_m: float = 0.0
    min_bimanual_tip_sep_m: float = DEFAULT_MIN_BIMANUAL_TIP_SEP_M
    max_test_scale_m: float = 0.01
    max_test_rot_deg: float | None = None
    base_test_session_max_drift_m: float = 0.015
    base_test_session_max_rot_deg: float | None = None
    base_test_allow_gripper_motion: bool = False
    base_test_gripper_max_delta_01: float = 0.15
    install_signal_handlers: bool = True
    enable_runtime_kinematic_fuses: bool = True
    min_vel_dt_s: float = 0.02
    vel_pos_deadzone_m: float = 0.004
    vel_rot_deadzone_deg: float = 1.0
    max_measured_eef_vel_mps: float = 0.40
    max_measured_eef_rot_vel_dps: float = 90.0
    joint_deadzone_deg: float = 1.0
    max_measured_joint_step_deg: float = 15.0
    max_measured_joint_vel_dps: float = 90.0
    tracking_stall_pos_err_m: float | None = None
    tracking_stall_rot_err_deg: float | None = None
    tracking_stall_min_progress_m: float | None = None
    tracking_stall_min_progress_deg: float | None = None
    max_consecutive_tracking_stall: int = 5
    dynamic_e: bool = False
    T_base_from_table: np.ndarray | None = None

    def __post_init__(self) -> None:
        set_attr = lambda k, v: object.__setattr__(self, k, v)

        def _positive_bounded(
            val: object,
            name: str,
            hi: float | None = None,
            strict_hi: bool = False,
        ) -> float:
            x = as_finite_float(val, name)
            if x <= 0.0 or (hi is not None and (x >= hi if strict_hi else x > hi)):
                raise ValueError(f"{name}={x} out of range (hi={hi}).")
            return x

        mode_val = (
            self.mode
            if isinstance(self.mode, ExecutionMode)
            else ExecutionMode(str(self.mode).strip().lower())
        )
        set_attr("mode", mode_val)

        arms = tuple(self.active_arms)
        if not arms or any(a not in VALID_ARM_SIDES for a in arms) or len(set(arms)) != len(arms):
            raise ValueError(f"Invalid active_arms: {self.active_arms!r}")
        set_attr("active_arms", arms)

        for bk in (
            "dynamic_e",
            "base_test_allow_gripper_motion",
            "install_signal_handlers",
            "enable_runtime_kinematic_fuses",
        ):
            as_strict_bool(getattr(self, bk), bk)

        ms = _positive_bounded(self.max_step_m, "max_step_m", FACTORY_EEF_MAX_STEP_M, True)
        mr = _positive_bounded(self.max_rot_deg, "max_rot_deg", HARD_MAX_ROT_DEG)
        set_attr("max_step_m", ms)
        set_attr("max_rot_deg", mr)
        set_attr("max_gripper_step_01", _positive_bounded(self.max_gripper_step_01, "max_gripper_step_01", 1.0))

        ws_min = as_finite_vec(self.ws_min_m, 3, "ws_min_m")
        ws_max = as_finite_vec(self.ws_max_m, 3, "ws_max_m")
        clr = as_finite_float(self.table_clearance_m, "table_clearance_m", min_val=0.0)
        set_attr("table_clearance_m", clr)
        if self.T_base_from_table is not None:
            table = validate_se3(self.T_base_from_table)
            if table[2, 2] <= 0.:
                raise ValueError("Table +Z must point up.")
            set_attr("T_base_from_table", freeze_array(table))

        for k, hi in (("fingertip_table_margin_m", 0.05), ("min_bimanual_tip_sep_m", 0.25)):
            set_attr(k, bound_scalar(getattr(self, k), 0.0, hi, clip=False, name=k))

        if self.table_height_m is not None:
            th = as_finite_float(self.table_height_m, "table_height_m")
            set_attr("table_height_m", th)
            ws_min[2] = max(ws_min[2], th + clr)

        for i in range(3):
            if (
                ws_min[i] < FACTORY_EEF_WS_MIN_M[i] - 1e-12
                or ws_max[i] > FACTORY_EEF_WS_MAX_M[i] + 1e-12
                or not (ws_min[i] < ws_max[i])
            ):
                raise ValueError(
                    f"Workspace axis {i} [{ws_min[i]}, {ws_max[i]}] violates factory bounds."
                )
        set_attr("ws_min_m", tuple(float(x) for x in ws_min))
        set_attr("ws_max_m", tuple(float(x) for x in ws_max))

        oa = _positive_bounded(self.obs_max_age_s, "obs_max_age_s")
        set_attr("command_timeout_s", _positive_bounded(self.command_timeout_s, "command_timeout_s"))
        set_attr("obs_max_age_s", oa)
        aa = (
            max(3.0, 3.0 * oa)
            if self.anchor_max_age_s is None
            else _positive_bounded(self.anchor_max_age_s, "anchor_max_age_s")
        )
        if aa < oa:
            raise ValueError("anchor_max_age_s must be >= obs_max_age_s")
        set_attr("anchor_max_age_s", aa)
        set_attr("max_sync_skew_s", _positive_bounded(self.max_sync_skew_s, "max_sync_skew_s"))

        for ik in ("max_consecutive_stale_obs", "max_consecutive_tracking_stall"):
            set_attr(ik, as_positive_int(getattr(self, ik), ik))

        wt = self.feedback_step_m if self.ws_entry_tol_m is None else as_finite_float(self.ws_entry_tol_m, "ws_entry_tol_m")
        if not (0.0 <= wt < FACTORY_EEF_MAX_STEP_M):
            raise ValueError(f"ws_entry_tol_m={wt} out of [0, {FACTORY_EEF_MAX_STEP_M}).")
        set_attr("ws_entry_tol_m", wt)

        for k, default, hi, strict in (
            ("max_anchor_drift_m", self.feedback_step_m, ms, False),
            ("max_anchor_rot_drift_deg", min(_DEFAULT_ROT_DEG, mr), mr, False),
            ("max_feedback_rot_jump_deg", None, 180.0, False),
            ("confirm_max_drift_m", min(0.005, 0.5 * ms), None, False),
            ("confirm_max_rot_drift_deg", min(1.0, 0.5 * mr), None, False),
            ("max_test_scale_m", None, min(HARD_MAX_TEST_SCALE_M, ms), False),
            ("max_test_rot_deg", min(2.0, mr), mr, False),
            ("base_test_session_max_drift_m", None, FACTORY_EEF_MAX_STEP_M, True),
            ("base_test_session_max_rot_deg", min(_DEFAULT_ROT_DEG, mr), HARD_MAX_ROT_DEG, False),
            ("base_test_gripper_max_delta_01", None, 1.0, False),
            ("min_vel_dt_s", None, None, False),
            ("max_measured_eef_vel_mps", None, None, False),
            ("max_measured_eef_rot_vel_dps", None, None, False),
            ("max_measured_joint_step_deg", None, None, False),
            ("max_measured_joint_vel_dps", None, None, False),
        ):
            raw_v = getattr(self, k)
            set_attr(
                k,
                default if (raw_v is None and default is not None) else _positive_bounded(raw_v, k, hi, strict),
            )

        for k in ("vel_pos_deadzone_m", "vel_rot_deadzone_deg", "joint_deadzone_deg"):
            set_attr(k, as_finite_float(getattr(self, k), k, min_val=0.0))

        sp = (
            min(0.012, 0.8 * ms)
            if self.tracking_stall_pos_err_m is None
            else _positive_bounded(self.tracking_stall_pos_err_m, "tracking_stall_pos_err_m")
        )
        sr = (
            min(4.0, 0.8 * mr)
            if self.tracking_stall_rot_err_deg is None
            else _positive_bounded(self.tracking_stall_rot_err_deg, "tracking_stall_rot_err_deg")
        )
        set_attr("tracking_stall_pos_err_m", sp)
        set_attr("tracking_stall_rot_err_deg", sr)
        set_attr(
            "tracking_stall_min_progress_m",
            min(0.001, 0.25 * sp)
            if self.tracking_stall_min_progress_m is None
            else _positive_bounded(self.tracking_stall_min_progress_m, "tracking_stall_min_progress_m"),
        )
        set_attr(
            "tracking_stall_min_progress_deg",
            min(0.3, 0.25 * sr)
            if self.tracking_stall_min_progress_deg is None
            else _positive_bounded(self.tracking_stall_min_progress_deg, "tracking_stall_min_progress_deg"),
        )

    @property
    def feedback_step_m(self) -> float:
        """放大指令步长时，保持原有的反馈容差。"""
        return min(self.max_step_m, _DEFAULT_STEP_M)

    def rotation_step_deg(self, hz: float | None) -> float:
        """按执行周期约束指令，避免提高频率后才由反馈超速熔断。"""
        if hz is None:
            return self.max_rot_deg
        rate = as_finite_float(hz, "hz", min_val=HARD_MIN_HZ, max_val=HARD_MAX_HZ)
        return min(self.max_rot_deg, self.max_measured_eef_rot_vel_dps / rate)

    def gripper_substep_01(self, hz: float, span_m: float) -> float:
        """在四连杆速度预算中保留 5% 余量，再与原单步开度保护取交集。"""
        rate = as_finite_float(hz, "hz", min_val=HARD_MIN_HZ, max_val=HARD_MAX_HZ)
        return min(self.max_gripper_step_01, .95 * AUTOLIFE_GRIPPER_MODEL_GAP_MPS / rate / span_m)

    def clamp_gripper_step(
        self, mapper: AutolifeGripperRangeMapper, current: float, target: float, *,
        prev_cmd_01: float | None, hz: float | None, adaptive_substeps: bool,
        allowed_bounds_01: tuple[float, float] | None = None,
    ) -> GripperStepClampResult:
        """反算手腕和发布前复核共用指令窗口、反馈与上拍指令约束。"""
        limit = (self.gripper_substep_01(hz, mapper.span_m)
                 if adaptive_substeps and hz is not None else self.max_gripper_step_01)
        return mapper.clamp_step(
            current, target, limit, prev_cmd_01=prev_cmd_01,
            allowed_bounds_01=allowed_bounds_01, for_command=True,
        )

    @property
    def inactive_arms(self) -> tuple[ArmSide, ...]:
        return tuple(a for a in VALID_ARM_SIDES if a not in self.active_arms)


@dataclass
class ActionChunkInput:
    frame_seq: int
    anchor_obs: RobotObservation
    raw_chunk: np.ndarray
    action_semantics: ActionSemantics = "base_uncalibrated_test"
    test_scale_m: float = 0.01
    test_rot_scale_deg: float | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    adaptive_substeps: bool = False


@dataclass(frozen=True)
class ArmBubbleConstraint:
    anchor_pos: np.ndarray
    anchor_quat_xyzw: np.ndarray
    max_pos_radius_m: float
    max_rot_deg: float
    gripper_bounds_01: tuple[float, float] | None = None


@dataclass(frozen=True)
class ArmCommandTarget(_DictMixin):
    side: ArmSide
    active: bool
    target_pos: np.ndarray
    target_quat_xyzw: np.ndarray
    target_gripper_01: float
    target_gripper_deg: float
    raw_delta_pos: np.ndarray
    clamped_delta_pos: np.ndarray
    raw_rot_deg: float
    clamped_rot_deg: float
    pos_step_clamped: bool
    rot_step_clamped: bool
    ws_clamped: bool
    quat_sign_flipped: bool
    gripper_step_clamped: bool

    @property
    def clamped(self) -> bool:
        return (
            self.pos_step_clamped
            or self.rot_step_clamped
            or self.ws_clamped
            or self.gripper_step_clamped
        )


@dataclass(frozen=True)
class SafeStepResult(_DictMixin):
    accepted: bool
    published: bool
    mode: ExecutionMode
    step_index: int
    clamped: bool
    estop_triggered: bool
    rejection_reason: str | None
    left: ArmCommandTarget | None
    right: ArmCommandTarget | None
    eef_payload: dict[str, list[float]] | None
    gripper_payload: dict[str, list[float]] | None
    ts_ns: int = 0
    eef_published: bool = False
    gripper_published: bool = False
    partial_publish: bool = False
    retryable: bool = False


@dataclass(frozen=True)
class ChunkExecutionReport(_DictMixin):
    frame_seq: int
    mode: ExecutionMode
    action_semantics: ActionSemantics
    requested_steps: int
    executed_steps: int
    published_steps: int
    clamped_steps: int
    rejected_steps: int
    aborted: bool
    abort_reason: str | None
    estop_active: bool
    estop_reason: str | None
    step_results: tuple[SafeStepResult, ...]
    elapsed_s: float
    eef_published_steps: int = 0
    gripper_published_steps: int = 0
    partial_publish_steps: int = 0
    chunk_rejected: bool = False
    retryable: bool = False

    # 供 inference / studio 遥测日志消费的只读属性
    @property
    def clipped_steps(self) -> int:
        return self.clamped_steps

    @property
    def estopped(self) -> bool:
        return self.estop_active

    @property
    def stop_reason(self) -> str | None:
        return self.estop_reason if self.estop_reason is not None else self.abort_reason

    @property
    def steps(self) -> tuple[SafeStepResult, ...]:
        return self.step_results

    def to_dict(self) -> dict[str, Any]:
        d = {k: _serialize(v) for k, v in self.__dict__.items()}
        d.update(
            {
                "clipped_steps": self.clamped_steps,
                "estopped": self.estop_active,
                "stop_reason": self.stop_reason,
            }
        )
        return d


__all__ = [
    "ALLOWED_GRIPPER_COMMAND_KEYS",
    "ActionChunkInput",
    "ActionSemantics",
    "ArmBubbleConstraint",
    "ArmCommandTarget",
    "ArmSide",
    "ChunkExecutionReport",
    "DEFAULT_MIN_BIMANUAL_TIP_SEP_M",
    "DEFAULT_NODE_ID",
    "DEFAULT_SAFE_WS_MAX_M",
    "DEFAULT_SAFE_WS_MIN_M",
    "ESTOP_MANUAL_RESET_ACK",
    "ExecutionMode",
    "FACTORY_EEF_MAX_STEP_M",
    "FACTORY_EEF_WS_MAX_M",
    "FACTORY_EEF_WS_MIN_M",
    "HARD_MAX_HZ",
    "HARD_MAX_ROT_DEG",
    "HARD_MAX_TEST_SCALE_M",
    "HARD_MIN_HZ",
    "MAX_FUTURE_SKEW_S",
    "ObservationReadError",
    "PublishAbortedError",
    "REQUIRED_EEF_COMMAND_KEYS",
    "RobotObservation",
    "SafeStepResult",
    "SafetyConfig",
    "VALID_ACTION_SEMANTICS",
    "VALID_ARM_SIDES",
    "rot6d_col_major_to_rotmat",
]
