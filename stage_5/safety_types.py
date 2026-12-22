"""Stage 5 契约 C1 安全常量、枚举/异常、严格类型与负载校验、以及核心数据类。

零 torch / 零 lerobot / 零 pickle / 零顶层 rclpy 依赖。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Literal, Mapping, Sequence

import numpy as np

from common.geometry import as_finite_float, as_finite_vec, normalize_quat_xyzw
from common.geometry import rot6d_col_major_to_rotmat as _rot6d_col_major_to_rotmat

from .gripper_mapper import DEFAULT_GRIPPER_MAPPER, GripperMapper

ArmSide = Literal["left", "right"]
ActionSemantics = Literal["base_uncalibrated_test", "delta_eef_7d", "canonical_e_star_20d"]
VALID_ARM_SIDES: tuple[ArmSide, ...] = ("left", "right")
VALID_ACTION_SEMANTICS: tuple[ActionSemantics, ...] = ("base_uncalibrated_test", "delta_eef_7d", "canonical_e_star_20d")
DEFAULT_NODE_ID: str = "0_310"
ESTOP_MANUAL_RESET_ACK: str = "CONFIRM_MANUAL_RESET"
# AutoLife 310 原厂底层安全常量（严禁超出）
FACTORY_EEF_WS_MIN_M: tuple[float, float, float] = (0.05, -0.75, 0.25)
FACTORY_EEF_WS_MAX_M: tuple[float, float, float] = (0.80, 0.75, 1.45)
FACTORY_EEF_MAX_STEP_M: float = 0.05  # 原厂硬限 50mm，Stage 5 强制 max_step_m < 0.05
HARD_MAX_ROT_DEG: float = 30.0
HARD_MAX_TEST_SCALE_M: float = 0.02
HARD_MIN_HZ: float = 0.5
HARD_MAX_HZ: float = 100.0
MAX_FUTURE_SKEW_S: float = 0.005
REQUIRED_EEF_COMMAND_KEYS: tuple[str, ...] = ("pos_left_in_robot", "quat_left_in_robot", "pos_right_in_robot", "quat_right_in_robot")
_ALLOWED_GRIPPER_KEYS: tuple[str, ...] = ("left_gripper_target_joints_position", "right_gripper_target_joints_position")


class ExecutionMode(str, Enum):
    DRY_RUN = "dry_run"
    STEP_CONFIRM = "step_confirm"
    CLOSED_LOOP_SAFE = "closed_loop_safe"


class ObservationReadError(RuntimeError):
    def __init__(self, message: str, *, kind: str = "read_error") -> None:
        super().__init__(message)
        self.kind = kind


class PublishAbortedError(RuntimeError):
    """提交发布前因急停、关闭、代次失效、看门狗或观测超期被安全阻断。"""


# ---------------------------------------------------------------------------
# Fail-Closed 严格类型校验与 C1 严格 rot6d 包装
# ---------------------------------------------------------------------------


def _as_strict_bool(value: object, name: str) -> bool:
    if type(value) is not bool:
        raise TypeError(f"{name} must be bool, got {type(value).__name__}: {value!r}")
    return value


def _as_strict_int(value: object, name: str) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise TypeError(f"{name} must be int, got {type(value).__name__}: {value!r}")
    return int(value)


def _as_strict_float_array(value: object, *, expected_ndim: int, name: str) -> np.ndarray:
    if isinstance(value, np.ma.MaskedArray):
        raise ValueError(f"{name} must not be a MaskedArray.")
    arr = np.asarray(value)
    if arr.dtype.kind not in ("f", "i", "u") or arr.dtype == np.bool_ or arr.ndim != expected_ndim:
        raise ValueError(f"{name} must be real numeric array ndim={expected_ndim}, got shape={arr.shape}, dtype={arr.dtype}")
    out = arr.astype(np.float64, copy=True)
    if not np.all(np.isfinite(out)):
        raise ValueError(f"{name} contains NaN or Inf.")
    return out


def rot6d_col_major_to_rotmat(rot6d: Sequence[float] | np.ndarray) -> np.ndarray:
    """C1 安全层版本：先校验一维有限实数向量，近共线输入（sinθ < 1e-6）一律拒收。"""
    v = as_finite_vec(rot6d, 6, "rot6d")
    return _rot6d_col_major_to_rotmat(v, norm_eps=1e-8, collinear_eps=1e-6)


# ---------------------------------------------------------------------------
# AutoLife 310 下发负载校验与序列化辅助
# ---------------------------------------------------------------------------


def validate_eef_command_payload(payload: Mapping[str, Any]) -> dict[str, list[float]]:
    if not isinstance(payload, Mapping) or set(payload.keys()) != set(REQUIRED_EEF_COMMAND_KEYS):
        raise ValueError(f"EEF payload keys must equal {REQUIRED_EEF_COMMAND_KEYS}.")
    return {
        "pos_left_in_robot": as_finite_vec(payload["pos_left_in_robot"], 3, "pos_left_in_robot").tolist(),
        "quat_left_in_robot": normalize_quat_xyzw(payload["quat_left_in_robot"], name="quat_left_in_robot").tolist(),
        "pos_right_in_robot": as_finite_vec(payload["pos_right_in_robot"], 3, "pos_right_in_robot").tolist(),
        "quat_right_in_robot": normalize_quat_xyzw(payload["quat_right_in_robot"], name="quat_right_in_robot").tolist(),
    }


def validate_gripper_command_payload(payload: Mapping[str, Any], *, gripper_mapper: GripperMapper = DEFAULT_GRIPPER_MAPPER) -> dict[str, list[float]]:
    if not isinstance(payload, Mapping) or not payload:
        raise ValueError("Gripper command payload must be a non-empty mapping.")
    out: dict[str, list[float]] = {}
    for key, raw in payload.items():
        if key not in _ALLOWED_GRIPPER_KEYS:
            raise ValueError(f"Invalid gripper key {key!r}; expected subset of {_ALLOWED_GRIPPER_KEYS}")
        deg = float(as_finite_vec(raw, 1, key)[0])
        if deg < gripper_mapper.min_motor_deg - 1e-6 or deg > gripper_mapper.max_motor_deg + 1e-6:
            raise ValueError(f"Gripper {key}={deg} outside [{gripper_mapper.min_motor_deg}, {gripper_mapper.max_motor_deg}].")
        out[key] = [max(gripper_mapper.min_motor_deg, min(gripper_mapper.max_motor_deg, deg))]
    return out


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


# ---------------------------------------------------------------------------
# 契约 C1 核心数据类
# ---------------------------------------------------------------------------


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
        def _cp(a: np.ndarray | None) -> Any:
            if a is None:
                return None
            out = np.array(a, copy=True)
            if read_only:
                out.setflags(write=False)
            return out

        return RobotObservation(
            self.ts_ns, _cp(self.left_pos), _cp(self.left_quat_xyzw), _cp(self.right_pos), _cp(self.right_quat_xyzw),
            self.left_gripper_01, self.right_gripper_01, _cp(self.neck_deg), _cp(self.left_arm_deg), _cp(self.right_arm_deg),
            self.recv_monotonic_ns, self.source_eef_ts_s, self.source_joints_ts_s,
            _cp(self.leg_waist_deg), _cp(self.head_pos), _cp(self.head_quat_xyzw),
        )

    def get_arm_pose(self, side: ArmSide) -> tuple[np.ndarray, np.ndarray]:
        if side not in VALID_ARM_SIDES:
            raise ValueError(f"Invalid arm side: {side!r}")
        return (np.array(self.left_pos, copy=True), np.array(self.left_quat_xyzw, copy=True)) if side == "left" else (np.array(self.right_pos, copy=True), np.array(self.right_quat_xyzw, copy=True))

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
    """不可变安全围栏配置（契约 C1，含三道实测物理熔断默认值）。"""
    mode: ExecutionMode = ExecutionMode.DRY_RUN
    active_arms: tuple[ArmSide, ...] = ("right",)
    max_step_m: float = 0.015
    max_rot_deg: float = 5.0
    max_gripper_step_01: float = 0.15
    ws_min_m: tuple[float, float, float] = (0.15, -0.60, 0.45)
    ws_max_m: tuple[float, float, float] = (0.70, 0.60, 1.30)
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
    min_bimanual_tip_sep_m: float = 0.025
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

    def __post_init__(self) -> None:
        s = lambda k, v: object.__setattr__(self, k, v)
        def _pos(val: object, name: str, hi: float | None = None, strict_hi: bool = False) -> float:
            x = as_finite_float(val, name)
            if x <= 0.0 or (hi is not None and (x >= hi if strict_hi else x > hi)):
                raise ValueError(f"{name}={x} out of range (hi={hi}).")
            return x
        s("mode", self.mode if isinstance(self.mode, ExecutionMode) else ExecutionMode(str(self.mode).strip().lower()))
        arms = tuple(self.active_arms)
        if not arms or any(a not in VALID_ARM_SIDES for a in arms) or len(set(arms)) != len(arms):
            raise ValueError(f"Invalid active_arms: {self.active_arms!r}")
        s("active_arms", arms)
        for bk in ("base_test_allow_gripper_motion", "install_signal_handlers", "enable_runtime_kinematic_fuses"):
            _as_strict_bool(getattr(self, bk), bk)
        ms = _pos(self.max_step_m, "max_step_m", FACTORY_EEF_MAX_STEP_M, True)
        mr = _pos(self.max_rot_deg, "max_rot_deg", HARD_MAX_ROT_DEG)
        s("max_step_m", ms); s("max_rot_deg", mr)
        s("max_gripper_step_01", _pos(self.max_gripper_step_01, "max_gripper_step_01", 1.0))
        ws_min, ws_max = as_finite_vec(self.ws_min_m, 3, "ws_min_m"), as_finite_vec(self.ws_max_m, 3, "ws_max_m")
        clr = as_finite_float(self.table_clearance_m, "table_clearance_m")
        if clr < 0.0:
            raise ValueError("table_clearance_m must be >= 0")
        s("table_clearance_m", clr)
        ftm = as_finite_float(self.fingertip_table_margin_m, "fingertip_table_margin_m")
        if ftm < 0.0 or ftm > 0.05:
            raise ValueError(f"fingertip_table_margin_m={ftm} out of [0, 0.05]")
        s("fingertip_table_margin_m", ftm)
        mbs = as_finite_float(self.min_bimanual_tip_sep_m, "min_bimanual_tip_sep_m")
        if mbs < 0.0 or mbs > 0.25:
            raise ValueError(f"min_bimanual_tip_sep_m={mbs} out of [0, 0.25]")
        s("min_bimanual_tip_sep_m", mbs)
        if self.table_height_m is not None:
            th = as_finite_float(self.table_height_m, "table_height_m")
            s("table_height_m", th)
            ws_min[2] = max(ws_min[2], th + clr)
        for i in range(3):
            if ws_min[i] < FACTORY_EEF_WS_MIN_M[i] - 1e-12 or ws_max[i] > FACTORY_EEF_WS_MAX_M[i] + 1e-12 or not (ws_min[i] < ws_max[i]):
                raise ValueError(f"Workspace axis {i} [{ws_min[i]}, {ws_max[i]}] violates factory bounds.")
        s("ws_min_m", tuple(float(x) for x in ws_min)); s("ws_max_m", tuple(float(x) for x in ws_max))
        oa = _pos(self.obs_max_age_s, "obs_max_age_s")
        s("command_timeout_s", _pos(self.command_timeout_s, "command_timeout_s")); s("obs_max_age_s", oa)
        aa = max(3.0, 3.0 * oa) if self.anchor_max_age_s is None else _pos(self.anchor_max_age_s, "anchor_max_age_s")
        if aa < oa:
            raise ValueError("anchor_max_age_s must be >= obs_max_age_s")
        s("anchor_max_age_s", aa); s("max_sync_skew_s", _pos(self.max_sync_skew_s, "max_sync_skew_s"))
        for ik in ("max_consecutive_stale_obs", "max_consecutive_tracking_stall"):
            if _as_strict_int(getattr(self, ik), ik) < 1:
                raise ValueError(f"{ik} must be >= 1")
            s(ik, int(getattr(self, ik)))
        wt = ms if self.ws_entry_tol_m is None else as_finite_float(self.ws_entry_tol_m, "ws_entry_tol_m")
        if not (0.0 <= wt < FACTORY_EEF_MAX_STEP_M):
            raise ValueError(f"ws_entry_tol_m={wt} out of [0, {FACTORY_EEF_MAX_STEP_M}).")
        s("ws_entry_tol_m", wt)
        for k, default, hi, strict in (
            ("max_anchor_drift_m", min(0.015, ms), ms, False),
            ("max_anchor_rot_drift_deg", min(5.0, mr), mr, False),
            ("max_feedback_rot_jump_deg", None, 180.0, False),
            ("confirm_max_drift_m", min(0.005, 0.5 * ms), None, False),
            ("confirm_max_rot_drift_deg", min(1.0, 0.5 * mr), None, False),
            ("max_test_scale_m", None, min(HARD_MAX_TEST_SCALE_M, ms), False),
            ("max_test_rot_deg", min(2.0, mr), mr, False),
            ("base_test_session_max_drift_m", None, FACTORY_EEF_MAX_STEP_M, True),
            ("base_test_session_max_rot_deg", mr, HARD_MAX_ROT_DEG, False),
            ("base_test_gripper_max_delta_01", None, 1.0, False),
            ("min_vel_dt_s", None, None, False),
            ("max_measured_eef_vel_mps", None, None, False),
            ("max_measured_eef_rot_vel_dps", None, None, False),
            ("max_measured_joint_step_deg", None, None, False),
            ("max_measured_joint_vel_dps", None, None, False),
        ):
            raw_v = getattr(self, k)
            s(k, default if (raw_v is None and default is not None) else _pos(raw_v, k, hi, strict))
        for k in ("vel_pos_deadzone_m", "vel_rot_deadzone_deg", "joint_deadzone_deg"):
            v = as_finite_float(getattr(self, k), k)
            if v < 0.0:
                raise ValueError(f"{k} must be >= 0")
            s(k, v)
        sp = min(0.012, 0.8 * ms) if self.tracking_stall_pos_err_m is None else _pos(self.tracking_stall_pos_err_m, "tracking_stall_pos_err_m")
        sr = min(4.0, 0.8 * mr) if self.tracking_stall_rot_err_deg is None else _pos(self.tracking_stall_rot_err_deg, "tracking_stall_rot_err_deg")
        s("tracking_stall_pos_err_m", sp); s("tracking_stall_rot_err_deg", sr)
        s("tracking_stall_min_progress_m", min(0.001, 0.25 * sp) if self.tracking_stall_min_progress_m is None else _pos(self.tracking_stall_min_progress_m, "tracking_stall_min_progress_m"))
        s("tracking_stall_min_progress_deg", min(0.3, 0.25 * sr) if self.tracking_stall_min_progress_deg is None else _pos(self.tracking_stall_min_progress_deg, "tracking_stall_min_progress_deg"))

    inactive_arms = property(lambda self: tuple(a for a in VALID_ARM_SIDES if a not in self.active_arms))


@dataclass
class ActionChunkInput:
    frame_seq: int
    anchor_obs: RobotObservation
    raw_chunk: np.ndarray
    action_semantics: ActionSemantics = "base_uncalibrated_test"
    test_scale_m: float = 0.01
    test_rot_scale_deg: float | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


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
    clamped = property(lambda self: self.pos_step_clamped or self.rot_step_clamped or self.ws_clamped or self.gripper_step_clamped)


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
    clipped_steps = property(lambda self: self.clamped_steps)
    estopped = property(lambda self: self.estop_active)
    stop_reason = property(lambda self: self.estop_reason if self.estop_reason is not None else self.abort_reason)
    steps = property(lambda self: self.step_results)

    def to_dict(self) -> dict[str, Any]:
        d = {k: _serialize(v) for k, v in self.__dict__.items()}
        d.update({"clipped_steps": self.clamped_steps, "estopped": self.estop_active, "stop_reason": self.stop_reason})
        return d


__all__ = [
    "ActionChunkInput", "ActionSemantics", "ArmBubbleConstraint", "ArmCommandTarget", "ArmSide",
    "ChunkExecutionReport", "DEFAULT_NODE_ID", "ESTOP_MANUAL_RESET_ACK", "ExecutionMode",
    "FACTORY_EEF_MAX_STEP_M", "FACTORY_EEF_WS_MAX_M", "FACTORY_EEF_WS_MIN_M", "HARD_MAX_HZ",
    "HARD_MAX_ROT_DEG", "HARD_MAX_TEST_SCALE_M", "HARD_MIN_HZ", "MAX_FUTURE_SKEW_S",
    "ObservationReadError", "PublishAbortedError", "REQUIRED_EEF_COMMAND_KEYS", "RobotObservation",
    "SafeStepResult", "SafetyConfig", "VALID_ACTION_SEMANTICS", "VALID_ARM_SIDES",
    "rot6d_col_major_to_rotmat", "validate_eef_command_payload", "validate_gripper_command_payload",
]
