"""Stage 5 核心安全围栏内核、三道实测运动熔断、SO(3)/四元数数学原语与契约 C1 数据类型。

核心真机物理防线：
1. 急停锁存状态机（手动 / SIGINT·SIGTERM 无锁信号 / 看门狗超时 / 显式人工复位清零历史）；
2. Fail-Closed 数值与时序校验（拒 NaN/Inf/bool/零范数四元数/陈旧观测/同步偏斜）；
3. 嵌套工作空间安全盒（严守原厂包络 + 桌面高度保护）+ 起始越界拒收；
4. 等比例平移 + 无奇异 SLERP 旋转限幅 + P2-01 双重约束（实时 obs 与 prev_cmd）+ 同半球四元数符号保护；
5. 非活动臂锚点锁死（漂移超限急停）+ 4 字段 AutoLife EEF 下发强制校验 + 夹爪 4 点标定限速；
6. 三道实测物理熔断：末端线/角超速熔断、7 轴关节甩肘熔断（度制）、闭环连续追踪误差/堵转熔断。
零 torch / 零 lerobot / 零 rclpy 依赖。
"""

from __future__ import annotations

import contextlib
import math
import signal
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Iterator, Literal, Mapping, Sequence

import numpy as np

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
# Fail-Closed 数值校验与 SO(3) / 四元数数学原语
# ---------------------------------------------------------------------------

def _as_strict_bool(value: object, name: str) -> bool:
    if type(value) is not bool:
        raise TypeError(f"{name} must be bool, got {type(value).__name__}: {value!r}")
    return value

def _as_finite_float(value: object, name: str) -> float:
    if isinstance(value, (bool, np.bool_, np.timedelta64, np.datetime64, complex, np.complexfloating, str, bytes)) or value is np.ma.masked:
        raise ValueError(f"{name} must be finite real, got {type(value).__name__}: {value!r}")
    try:
        out = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must be finite real, got {type(value).__name__}: {value!r}") from exc
    if not math.isfinite(out):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return out

def _as_strict_int(value: object, name: str) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise TypeError(f"{name} must be int, got {type(value).__name__}: {value!r}")
    return int(value)

def _as_finite_vec(value: object, length: int, name: str) -> np.ndarray:
    if isinstance(value, np.ma.MaskedArray):
        raise ValueError(f"{name} must not be a MaskedArray.")
    if not isinstance(value, np.ndarray):
        if not isinstance(value, (list, tuple)) or len(value) != length:
            raise ValueError(f"{name} must be 1D numeric len {length}.")
        return np.array([_as_finite_float(x, f"{name}[{i}]") for i, x in enumerate(value)], dtype=np.float64)
    if value.dtype.kind not in ("i", "u", "f") or value.dtype == np.bool_ or value.ndim != 1 or value.shape[0] != length:
        raise ValueError(f"{name} must be 1D numeric len {length}, got shape={value.shape}, dtype={value.dtype}")
    out = value.astype(np.float64, copy=True)
    if not np.all(np.isfinite(out)):
        raise ValueError(f"{name} contains non-finite values.")
    return out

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

def normalize_quat_xyzw(quat: Sequence[float] | np.ndarray, *, name: str = "quat_xyzw") -> np.ndarray:
    q = _as_finite_vec(quat, 4, name)
    scale = float(np.max(np.abs(q)))
    if scale < 1e-12:
        raise ValueError(f"{name} has near-zero norm: {q.tolist()}")
    qs = q / scale
    n = float(np.linalg.norm(qs))
    if not math.isfinite(n) or n < 1e-12:
        raise ValueError(f"{name} has invalid norm.")
    return (qs / n).astype(np.float64)

def align_quat_hemisphere(q_ref: np.ndarray, q_target: np.ndarray) -> tuple[np.ndarray, bool]:
    qr, qt = normalize_quat_xyzw(q_ref, name="q_ref"), normalize_quat_xyzw(q_target, name="q_target")
    return ((-qt).astype(np.float64), True) if float(np.dot(qr, qt)) < 0.0 else (qt, False)

def quat_geodesic_angle_rad(q1: np.ndarray, q2: np.ndarray) -> float:
    a, b = normalize_quat_xyzw(q1, name="q1"), normalize_quat_xyzw(q2, name="q2")
    if float(np.dot(a, b)) < 0.0:
        b = -b
    return float(4.0 * math.atan2(float(np.linalg.norm(a - b)), float(np.linalg.norm(a + b))))

def quat_geodesic_angle_deg(q1: np.ndarray, q2: np.ndarray) -> float:
    return math.degrees(quat_geodesic_angle_rad(q1, q2))

def quat_slerp_xyzw(q1: np.ndarray, q2: np.ndarray, t: float) -> np.ndarray:
    alpha = _as_finite_float(t, "t")
    if not (0.0 <= alpha <= 1.0):
        raise ValueError(f"SLERP t must be in [0, 1], got {alpha}")
    a = normalize_quat_xyzw(q1, name="q1")
    b, _ = align_quat_hemisphere(a, q2)
    dot = max(-1.0, min(1.0, float(np.dot(a, b))))
    if dot > 0.9995:
        return normalize_quat_xyzw((1.0 - alpha) * a + alpha * b, name="slerp_nlerp")
    theta = math.acos(dot)
    sin_t = math.sin(theta)
    if sin_t < 1e-8:
        q_rel = quat_mul_xyzw(b, np.array([-a[0], -a[1], -a[2], a[3]], dtype=np.float64))
        an = float(np.linalg.norm(q_rel[:3]))
        axis = q_rel[:3] / an if an > 1e-12 else np.array([1.0, 0.0, 0.0], dtype=np.float64)
        for c in axis:
            if abs(float(c)) > 1e-12:
                axis = -axis if c < 0.0 else axis
                break
        return align_quat_hemisphere(a, quat_mul_xyzw(rotvec_to_quat_xyzw(axis * (math.pi * alpha)), a))[0]
    return normalize_quat_xyzw((math.sin((1.0 - alpha) * theta) * a + math.sin(alpha * theta) * b) / sin_t, name="slerp")

def quat_mul_xyzw(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    x1, y1, z1, w1 = normalize_quat_xyzw(q1, name="q1")
    x2, y2, z2, w2 = normalize_quat_xyzw(q2, name="q2")
    return normalize_quat_xyzw(np.array([
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2, w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2, w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
    ], dtype=np.float64), name="quat_mul")

def quat_xyzw_to_rotmat(quat_xyzw: Sequence[float] | np.ndarray) -> np.ndarray:
    x, y, z, w = normalize_quat_xyzw(quat_xyzw, name="quat_xyzw")
    return np.array([
        [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
        [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
        [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
    ], dtype=np.float64)

def rotmat_to_quat_xyzw(rotmat: np.ndarray) -> np.ndarray:
    R = np.asarray(rotmat, dtype=np.float64)
    if R.shape != (3, 3) or not np.all(np.isfinite(R)):
        raise ValueError(f"rotmat must be finite (3, 3), got shape={R.shape}")
    tr = float(R[0, 0] + R[1, 1] + R[2, 2])
    if tr > 0.0:
        s = math.sqrt(tr + 1.0) * 2.0
        q = [R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1], 0.25 * s * s]
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2.0
        q = [0.25 * s * s, R[0, 1] + R[1, 0], R[0, 2] + R[2, 0], R[2, 1] - R[1, 2]]
    elif R[1, 1] > R[2, 2]:
        s = math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2.0
        q = [R[0, 1] + R[1, 0], 0.25 * s * s, R[1, 2] + R[2, 1], R[0, 2] - R[2, 0]]
    else:
        s = math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2.0
        q = [R[0, 2] + R[2, 0], R[1, 2] + R[2, 1], 0.25 * s * s, R[1, 0] - R[0, 1]]
    return normalize_quat_xyzw(np.array(q, dtype=np.float64) / s, name="rotmat_quat")

def rotvec_to_quat_xyzw(rotvec: Sequence[float] | np.ndarray) -> np.ndarray:
    rv = _as_finite_vec(rotvec, 3, "rotvec")
    ang = float(np.linalg.norm(rv))
    if ang < 1e-12:
        return np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
    axis, s = rv / ang, math.sin(0.5 * ang)
    return normalize_quat_xyzw(np.array([axis[0] * s, axis[1] * s, axis[2] * s, math.cos(0.5 * ang)], dtype=np.float64))

def rot6d_col_major_to_rotmat(rot6d: Sequence[float] | np.ndarray) -> np.ndarray:
    v = _as_finite_vec(rot6d, 6, "rot6d")
    a1, a2 = v[0:3], v[3:6]
    n1, n2_raw = float(np.linalg.norm(a1)), float(np.linalg.norm(a2))
    if n1 < 1e-8 or n2_raw < 1e-8:
        raise ValueError("rot6d column has near-zero norm.")
    b1 = a1 / n1
    u2 = a2 - float(np.dot(b1, a2)) * b1
    n2 = float(np.linalg.norm(u2))
    if n2 < 1e-6 * n2_raw:
        raise ValueError("rot6d columns are collinear (singular Gram-Schmidt).")
    b2 = u2 / n2
    return np.column_stack((b1, b2, np.cross(b1, b2))).astype(np.float64)

# ---------------------------------------------------------------------------
# AutoLife 310 下发负载校验与序列化辅助
# ---------------------------------------------------------------------------

def validate_eef_command_payload(payload: Mapping[str, Any]) -> dict[str, list[float]]:
    if not isinstance(payload, Mapping) or set(payload.keys()) != set(REQUIRED_EEF_COMMAND_KEYS):
        raise ValueError(f"EEF payload keys must equal {REQUIRED_EEF_COMMAND_KEYS}.")
    return {
        "pos_left_in_robot": _as_finite_vec(payload["pos_left_in_robot"], 3, "pos_left_in_robot").tolist(),
        "quat_left_in_robot": normalize_quat_xyzw(payload["quat_left_in_robot"], name="quat_left_in_robot").tolist(),
        "pos_right_in_robot": _as_finite_vec(payload["pos_right_in_robot"], 3, "pos_right_in_robot").tolist(),
        "quat_right_in_robot": normalize_quat_xyzw(payload["quat_right_in_robot"], name="quat_right_in_robot").tolist(),
    }

def validate_gripper_command_payload(payload: Mapping[str, Any], *, gripper_mapper: GripperMapper = DEFAULT_GRIPPER_MAPPER) -> dict[str, list[float]]:
    if not isinstance(payload, Mapping) or not payload:
        raise ValueError("Gripper command payload must be a non-empty mapping.")
    out: dict[str, list[float]] = {}
    for key, raw in payload.items():
        if key not in _ALLOWED_GRIPPER_KEYS:
            raise ValueError(f"Invalid gripper key {key!r}; expected subset of {_ALLOWED_GRIPPER_KEYS}")
        deg = float(_as_finite_vec(raw, 1, key)[0])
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
            x = _as_finite_float(val, name)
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
        ws_min, ws_max = _as_finite_vec(self.ws_min_m, 3, "ws_min_m"), _as_finite_vec(self.ws_max_m, 3, "ws_max_m")
        clr = _as_finite_float(self.table_clearance_m, "table_clearance_m")
        if clr < 0.0:
            raise ValueError("table_clearance_m must be >= 0")
        s("table_clearance_m", clr)
        ftm = _as_finite_float(self.fingertip_table_margin_m, "fingertip_table_margin_m")
        if ftm < 0.0 or ftm > 0.05:
            raise ValueError(f"fingertip_table_margin_m={ftm} out of [0, 0.05]")
        s("fingertip_table_margin_m", ftm)
        mbs = _as_finite_float(self.min_bimanual_tip_sep_m, "min_bimanual_tip_sep_m")
        if mbs < 0.0 or mbs > 0.25:
            raise ValueError(f"min_bimanual_tip_sep_m={mbs} out of [0, 0.25]")
        s("min_bimanual_tip_sep_m", mbs)
        if self.table_height_m is not None:
            th = _as_finite_float(self.table_height_m, "table_height_m")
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
        wt = ms if self.ws_entry_tol_m is None else _as_finite_float(self.ws_entry_tol_m, "ws_entry_tol_m")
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
            v = _as_finite_float(getattr(self, k), k)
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

# ---------------------------------------------------------------------------
# 进程级无锁信号调度器与多重凸集交集限幅
# ---------------------------------------------------------------------------

class _ProcessSignalDispatcher:
    def __init__(self) -> None:
        self._lock, self._guards, self._prev, self._ours, self._installed = threading.RLock(), (), {}, {}, False
    def _is_main(self) -> bool:
        return threading.current_thread() is threading.main_thread()
    def install_from_main_thread(self) -> bool:
        with self._lock:
            return self._ensure_locked() if self._is_main() else False
    def restore_if_empty_from_main_thread(self) -> bool:
        with self._lock:
            if self._is_main() and not self._guards:
                self._restore_locked()
                return True
            return False
    def _ensure_locked(self) -> bool:
        if self._installed or not self._is_main():
            return self._installed
        try:
            for sig in (signal.SIGINT, signal.SIGTERM):
                prev = signal.getsignal(sig)
                h = self._make_handler(prev)
                self._prev[sig], self._ours[sig] = prev, h
                signal.signal(sig, h)
            self._installed = True
            return True
        except (ValueError, OSError):
            self._restore_locked()
            return False
    def _restore_locked(self) -> None:
        if (not self._installed and not self._ours) or not self._is_main():
            return
        self._installed = False
        for sig, prev in list(self._prev.items()):
            try:
                if signal.getsignal(sig) is self._ours.get(sig):
                    signal.signal(sig, prev)
                self._ours.pop(sig, None)
                self._prev.pop(sig, None)
            except (ValueError, OSError):
                pass
    def register(self, guard: SafetyGuard, *, fail_on_install_error: bool = False) -> None:
        with self._lock:
            if self._is_main() and not self._ensure_locked() and fail_on_install_error:
                raise RuntimeError("Failed to install SIGINT/SIGTERM handlers on main thread.")
            if guard not in self._guards:
                self._guards = self._guards + (guard,)
    def unregister(self, guard: SafetyGuard) -> None:
        with self._lock:
            self._guards = tuple(g for g in self._guards if g is not guard)
            if not self._guards and self._is_main():
                self._restore_locked()
    def _make_handler(self, prev: Any) -> Callable[[int, Any], None]:
        def _handler(signum: int, frame: Any) -> None:
            name = signal.Signals(signum).name if signum in signal.Signals._value2member_map_ else str(signum)
            guards = self._guards
            for g in guards:
                g.request_estop_from_signal(f"OS signal {name} ({signum})")
            if not guards:
                if prev is signal.SIG_DFL:
                    signal.signal(signum, signal.SIG_DFL)
                    signal.raise_signal(signum)
                elif prev is signal.default_int_handler:
                    raise KeyboardInterrupt
                elif callable(prev):
                    prev(signum, frame)
            elif signum == signal.SIGINT and prev is signal.default_int_handler:
                raise KeyboardInterrupt
        return _handler
_SIGNAL_DISPATCHER = _ProcessSignalDispatcher()
install_process_signal_handlers = _SIGNAL_DISPATCHER.install_from_main_thread
restore_process_signal_handlers = _SIGNAL_DISPATCHER.restore_if_empty_from_main_thread

def _project_ball(pt: np.ndarray, center: np.ndarray, radius: float) -> np.ndarray:
    d = pt - center
    n = float(np.linalg.norm(d))
    return pt if (n <= radius or n == 0.0) else center + d * (radius / n)

def _clamp_pos_constraints(
    des: np.ndarray, cur: np.ndarray, max_step: float, ws_min: np.ndarray, ws_max: np.ndarray,
    *, prev: np.ndarray | None = None, bubble: ArmBubbleConstraint | None = None,
) -> tuple[np.ndarray, bool, bool]:
    r = min(max_step, FACTORY_EEF_MAX_STEP_M - 1e-9)
    p = _project_ball(des.copy(), cur, r)
    step_c, p_box = float(np.linalg.norm(p - des)) > 1e-12, np.clip(p, ws_min, ws_max)
    ws_c = float(np.linalg.norm(p_box - p)) > 1e-12
    def _ok(pt: np.ndarray) -> bool:
        return (
            not (np.any(pt < ws_min - 1e-11) or np.any(pt > ws_max + 1e-11))
            and float(np.linalg.norm(pt - cur)) <= r + 1e-11
            and (prev is None or float(np.linalg.norm(pt - prev)) <= r + 1e-11)
            and (bubble is None or float(np.linalg.norm(pt - bubble.anchor_pos)) <= bubble.max_pos_radius_m + 1e-11)
        )
    if _ok(p_box):
        return p_box, step_c, ws_c
    proj = des.copy()
    for _ in range(64):
        proj = _project_ball(proj, cur, r)
        if prev is not None:
            proj = _project_ball(proj, prev, r)
        if bubble is not None:
            proj = _project_ball(proj, bubble.anchor_pos, bubble.max_pos_radius_m)
        proj = np.clip(proj, ws_min, ws_max)
        if _ok(proj):
            return proj, step_c or float(np.linalg.norm(proj - des)) > 1e-12, ws_c or bool(np.any(des < ws_min) or np.any(des > ws_max))
    raise ValueError("No feasible position inside workspace/step/prev_cmd/session-bubble intersection.")

def _clamp_rot_constraints(
    des: np.ndarray, cur: np.ndarray, max_rot: float,
    *, prev: np.ndarray | None = None, bubble: ArmBubbleConstraint | None = None,
) -> tuple[np.ndarray, bool, float, float]:
    qc, qd = normalize_quat_xyzw(cur, name="cur_quat"), normalize_quat_xyzw(des, name="des_quat")
    raw_deg = quat_geodesic_angle_deg(qc, qd)
    def _ok(q: np.ndarray) -> bool:
        return (
            quat_geodesic_angle_deg(qc, q) <= max_rot + 1e-9
            and (prev is None or quat_geodesic_angle_deg(prev, q) <= max_rot + 1e-9)
            and (bubble is None or quat_geodesic_angle_deg(bubble.anchor_quat_xyzw, q) <= bubble.max_rot_deg + 1e-9)
        )
    if _ok(qd):
        return qd, False, raw_deg, raw_deg
    q_cand = quat_slerp_xyzw(qc, qd, max_rot / raw_deg) if (raw_deg > max_rot and raw_deg > 1e-12) else qd
    if _ok(q_cand):
        return q_cand, True, raw_deg, quat_geodesic_angle_deg(qc, q_cand)
    base_q = next((a for a in (prev, qc, None if bubble is None else bubble.anchor_quat_xyzw) if a is not None and _ok(a)), None)
    if base_q is None and prev is not None:
        mid = quat_slerp_xyzw(qc, prev, 0.5)
        base_q = mid if _ok(mid) else None
    if base_q is None:
        raise ValueError("No feasible orientation inside current/prev_cmd/session rotation limits.")
    lo, hi = 0.0, 1.0
    for _ in range(40):
        m = 0.5 * (lo + hi)
        if _ok(quat_slerp_xyzw(base_q, qd, m)):
            lo = m
        else:
            hi = m
    q_out = quat_slerp_xyzw(base_q, qd, lo)
    return q_out, True, raw_deg, quat_geodesic_angle_deg(qc, q_out)

# ---------------------------------------------------------------------------
# SafetyGuard 核心安全围栏 + 三道实测运动熔断 + 只读视图
# ---------------------------------------------------------------------------

class ReadOnlyGuardView:
    _ALLOWED = frozenset(("config", "is_estopped", "estop_reason", "estop_history", "epoch", "reset_epoch", "is_closed", "tracking_stall_counts", "get_locked_inactive_anchor"))
    def __init__(self, guard: SafetyGuard) -> None:
        self._g = guard
    def __getattr__(self, name: str) -> Any:
        if name in self._ALLOWED:
            return getattr(self._g, name)
        raise AttributeError(f"ReadOnlyGuardView has no attribute {name!r}")

class SafetyGuard:
    """AutoLife 310 真机四重硬性安全围栏 + 三道反馈式实测物理熔断内核。"""
    def __init__(
        self, config: SafetyConfig, *, gripper_mapper: GripperMapper | None = None,
        monotonic_ns_fn: Callable[[], int] | None = None, wall_ns_fn: Callable[[], int] | None = None,
        on_estop: Callable[[str], None] | None = None,
    ) -> None:
        if not isinstance(config, SafetyConfig):
            raise TypeError(f"config must be SafetyConfig, got {type(config).__name__}")
        self._config, self._gripper_mapper = config, gripper_mapper or DEFAULT_GRIPPER_MAPPER
        self._mono_fn, self._wall_fn, self._on_estop = monotonic_ns_fn or time.monotonic_ns, wall_ns_fn or time.time_ns, on_estop
        self._lock, self._publish_lock = threading.RLock(), threading.RLock()
        self._estopped, self._estop_reason, self._estop_history = False, None, []
        self._pending_signals: deque[str] = deque()
        self._epoch = self._reset_epoch = self._stale_cnt = 0
        self._closed = self._wd_armed = False
        self._wd_last_ns: int | None = None
        self._wd_stop, self._wd_thread = threading.Event(), None
        self._reset_history_locked()
        if config.install_signal_handlers:
            _SIGNAL_DISPATCHER.register(self, fail_on_install_error=(config.mode != ExecutionMode.DRY_RUN))
    def _reset_history_locked(self) -> None:
        self._inactive_anchors: dict[ArmSide, tuple[np.ndarray, np.ndarray, float]] = {}
        self._last_pos: dict[ArmSide, np.ndarray] = {}
        self._last_quat: dict[ArmSide, np.ndarray] = {}
        self._last_grip: dict[ArmSide, float] = {}
        self._last_step_p: dict[ArmSide, float] = {}
        self._last_step_r: dict[ArmSide, float] = {}
        self._session_anchors: dict[ArmSide, tuple[np.ndarray, np.ndarray, float]] = {}
        self._eef_hist: dict[ArmSide, deque[tuple[float, np.ndarray, np.ndarray]]] = {"left": deque(maxlen=256), "right": deque(maxlen=256)}
        self._jnt_hist: dict[ArmSide, deque[tuple[float, np.ndarray]]] = {"left": deque(maxlen=256), "right": deque(maxlen=256)}
        self._stall_cnt: dict[ArmSide, int] = {"left": 0, "right": 0}
        self._stall_orig_p: dict[ArmSide, np.ndarray | None] = {"left": None, "right": None}
        self._stall_orig_q: dict[ArmSide, np.ndarray | None] = {"left": None, "right": None}
    def _synced_get(self, attr: str) -> Any:
        with self._lock:
            self._sync_signal_locked()
            val = getattr(self, attr)
            return tuple(val) if isinstance(val, list) else val
    config = property(lambda self: self._config)
    gripper_mapper = property(lambda self: self._gripper_mapper)
    reset_epoch = property(lambda self: self._reset_epoch)
    is_closed = property(lambda self: self._closed)
    epoch = property(lambda self: self._synced_get("_epoch"))
    estop_reason = property(lambda self: self._synced_get("_estop_reason"))
    estop_history = property(lambda self: self._synced_get("_estop_history"))
    tracking_stall_counts = property(lambda self: dict(self._stall_cnt))
    @property
    def is_estopped(self) -> bool:
        if self._pending_signals:
            return True
        with self._lock:
            return self._estopped
    def get_locked_inactive_anchor(self, side: ArmSide) -> tuple[np.ndarray, np.ndarray, float] | None:
        with self._lock:
            e = self._inactive_anchors.get(side)
            return None if e is None else (e[0].copy(), e[1].copy(), float(e[2]))
    def request_estop_from_signal(self, reason: str) -> None:
        self._pending_signals.append(str(reason).strip() if reason else "OS signal E-Stop requested")
    def _latch_locked(self, reason: str) -> str | None:
        msg = str(reason).strip() or "E-Stop triggered"
        first = not self._estopped
        self._estopped, self._wd_armed = True, False
        self._epoch += 1
        if first or self._estop_reason is None:
            self._estop_reason = msg
        self._estop_history.append(msg)
        return self._estop_reason if first else None
    def _sync_signal_locked(self) -> str | None:
        notify: str | None = None
        while self._pending_signals:
            sig_notify = self._latch_locked(self._pending_signals.popleft())
            if notify is None:
                notify = sig_notify
        return notify
    def _notify(self, reason: str | None) -> None:
        if reason is not None and self._on_estop is not None:
            try:
                self._on_estop(reason)
            except Exception:
                pass
    def trigger_estop(self, reason: str) -> None:
        with self._lock:
            notify = self._sync_signal_locked() or self._latch_locked(reason)
        with self._publish_lock:
            pass
        self._notify(notify)
    def reset_estop(self, *, operator_ack: str, reason: str = "") -> None:
        if operator_ack != ESTOP_MANUAL_RESET_ACK:
            raise ValueError(f"Refusing to reset E-Stop without operator_ack={ESTOP_MANUAL_RESET_ACK!r}.")
        with self._publish_lock:
            with self._lock:
                if self._closed:
                    raise RuntimeError("Cannot reset E-Stop on a closed SafetyGuard.")
                self._sync_signal_locked()
                self._estopped, self._estop_reason = False, None
                self._wd_armed, self._wd_last_ns, self._stale_cnt = False, None, 0
                self._epoch += 1; self._reset_epoch += 1
                if reason:
                    self._estop_history.append(f"RESET: {reason}")
                self._reset_history_locked()
    def close(self) -> None:
        with self._lock:
            if not self._closed:
                self._closed, self._wd_armed = True, False
                self._epoch += 1; self._reset_epoch += 1
        with self._publish_lock:
            pass
        self.stop_watchdog_thread()
        _SIGNAL_DISPATCHER.unregister(self)
    def arm_watchdog(self, *, start_thread: bool = False) -> bool:
        notify: str | None = None
        armed = False
        with self._lock:
            now_ns = int(self._mono_fn())
            if self._wd_armed and self._wd_last_ns is not None:
                # Preserve existing deadline when already armed; only pet_watchdog() after a real publish extends it.
                ok, notify = self._check_wd_locked(now_ns)
                armed = ok
            else:
                notify = self._sync_signal_locked()
                if not self._estopped and not self._closed:
                    self._wd_armed, self._wd_last_ns = True, now_ns
                    armed = True
        self._notify(notify)
        if armed and start_thread:
            self.start_watchdog_thread()
        return armed
    def disarm_watchdog(self) -> None:
        with self._lock:
            self._wd_armed, self._wd_last_ns = False, None
    def _check_wd_locked(self, now_ns: int) -> tuple[bool, str | None]:
        notify = self._sync_signal_locked()
        if self._estopped or self._closed:
            return False, notify
        if self._wd_armed and self._wd_last_ns is not None:
            dt = (now_ns - self._wd_last_ns) / 1e9
            if dt > self._config.command_timeout_s:
                return False, notify or self._latch_locked(f"Watchdog timeout: {dt:.3f}s > {self._config.command_timeout_s:.3f}s")
        return True, notify
    def pet_watchdog(self, *, expected_epoch: int | None = None) -> bool:
        with self._lock:
            now_ns = int(self._mono_fn())
            ok, notify = self._check_wd_locked(now_ns)
            if ok and (expected_epoch is None or self._epoch == expected_epoch):
                self._wd_armed, self._wd_last_ns = True, now_ns
            else:
                ok = False
        self._notify(notify)
        return ok
    def check_watchdog(self) -> bool:
        with self._lock:
            ok, notify = self._check_wd_locked(int(self._mono_fn()))
        self._notify(notify)
        return ok
    def start_watchdog_thread(self, *, poll_interval_s: float = 0.02) -> None:
        with self._lock:
            if self._closed or (self._wd_thread is not None and self._wd_thread.is_alive()):
                return
            self._wd_stop.clear()
            iv = max(0.005, min(poll_interval_s, 0.25 * self._config.command_timeout_s))
            def _loop() -> None:
                while not self._wd_stop.wait(timeout=iv):
                    if self._closed:
                        return
                    self.check_watchdog()
            self._wd_thread = threading.Thread(target=_loop, name="stage5-watchdog", daemon=True)
            self._wd_thread.start()
    def stop_watchdog_thread(self) -> None:
        self._wd_stop.set()
        with self._lock:
            t, self._wd_thread = self._wd_thread, None
        if t is not None and t.is_alive() and t is not threading.current_thread():
            t.join(timeout=1.0)
    def assert_publish_allowed(
        self,
        expected_epoch: int,
        *,
        check_watchdog: bool = False,
        obs_deadline_mono_ns: int | None = None,
    ) -> None:
        """Re-check E-Stop latch, signal queue, epoch, watchdog, and deadline between ROS publications."""
        notify: str | None = None
        err: str | None = None
        with self._lock:
            notify = self._sync_signal_locked()
            if self._closed or self._estopped or self._epoch != expected_epoch:
                err = f"Publish blocked (closed={self._closed}, estop={self._estop_reason}, epoch={self._epoch}!={expected_epoch})."
            else:
                now_ns = int(self._mono_fn())
                if check_watchdog:
                    if not self._wd_armed or self._wd_last_ns is None:
                        err = "Watchdog not armed in CLOSED_LOOP_SAFE."
                    else:
                        ok, n2 = self._check_wd_locked(now_ns)
                        notify = notify or n2
                        if not ok:
                            err = f"E-Stop latched: {self._estop_reason}"
                if err is None and obs_deadline_mono_ns is not None and now_ns > obs_deadline_mono_ns:
                    err = f"Observation expired before publish ({(now_ns - obs_deadline_mono_ns)/1e9:.3f}s over)."
        self._notify(notify)
        if err is not None:
            raise PublishAbortedError(err)

    @contextlib.contextmanager
    def publish_slot(self, expected_epoch: int, *, check_watchdog: bool = False, obs_deadline_mono_ns: int | None = None) -> Iterator[None]:
        with self._publish_lock:
            self.assert_publish_allowed(expected_epoch, check_watchdog=check_watchdog, obs_deadline_mono_ns=obs_deadline_mono_ns)
            yield
    def validate_observation(
        self, obs: RobotObservation, *, check_freshness: bool = True, track_live_staleness: bool = False, max_age_s_override: float | None = None
    ) -> RobotObservation:
        if not isinstance(obs, RobotObservation):
            raise ValueError(f"obs must be RobotObservation, got {type(obs).__name__}")
        ts_ns = _as_strict_int(obs.ts_ns, "obs.ts_ns")
        lp, lq = _as_finite_vec(obs.left_pos, 3, "obs.left_pos"), normalize_quat_xyzw(obs.left_quat_xyzw, name="obs.left_quat_xyzw")
        rp, rq = _as_finite_vec(obs.right_pos, 3, "obs.right_pos"), normalize_quat_xyzw(obs.right_quat_xyzw, name="obs.right_quat_xyzw")
        lg, rg = _as_finite_float(obs.left_gripper_01, "obs.left_gripper_01"), _as_finite_float(obs.right_gripper_01, "obs.right_gripper_01")
        if not (0.0 <= lg <= 1.0 and 0.0 <= rg <= 1.0):
            raise ValueError(f"Gripper obs out of [0, 1]: left={lg}, right={rg}")
        nk = None if obs.neck_deg is None else _as_finite_vec(obs.neck_deg, 3, "obs.neck_deg")
        la = None if obs.left_arm_deg is None else _as_finite_vec(obs.left_arm_deg, 7, "obs.left_arm_deg")
        ra = None if obs.right_arm_deg is None else _as_finite_vec(obs.right_arm_deg, 7, "obs.right_arm_deg")
        lw = None if obs.leg_waist_deg is None else _as_finite_vec(obs.leg_waist_deg, 4, "obs.leg_waist_deg")
        hp = None if obs.head_pos is None else _as_finite_vec(obs.head_pos, 3, "obs.head_pos")
        hq = None if obs.head_quat_xyzw is None else normalize_quat_xyzw(obs.head_quat_xyzw, name="obs.head_quat_xyzw")
        if check_freshness:
            lim = self._config.obs_max_age_s if max_age_s_override is None else max_age_s_override
            stale: str | None = None
            if obs.recv_monotonic_ns is not None and (int(self._mono_fn()) - int(obs.recv_monotonic_ns)) / 1e9 > lim:
                stale = f"Observation monotonic age > {lim:.3f}s"
            elif (int(self._wall_fn()) - ts_ns) / 1e9 > lim:
                stale = f"Observation wall age > {lim:.3f}s"
            elif obs.source_eef_ts_s is not None and obs.source_joints_ts_s is not None and abs(obs.source_eef_ts_s - obs.source_joints_ts_s) > self._config.max_sync_skew_s:
                stale = f"Observation sync skew > {self._config.max_sync_skew_s:.3f}s"
            if stale is not None:
                if track_live_staleness:
                    self.record_live_read_failure(stale)
                raise ValueError(stale)
            if track_live_staleness:
                with self._lock:
                    self._stale_cnt = 0
        return RobotObservation(
            ts_ns, lp, lq, rp, rq, lg, rg, nk, la, ra,
            obs.recv_monotonic_ns, obs.source_eef_ts_s, obs.source_joints_ts_s,
            lw, hp, hq,
        )
    def record_live_read_failure(self, detail: str) -> int:
        notify: str | None = None
        with self._lock:
            self._stale_cnt += 1
            cnt = self._stale_cnt
            if cnt >= self._config.max_consecutive_stale_obs and not self._estopped:
                notify = self._latch_locked(f"Consecutive stale/failed observations ({cnt}): {detail}")
        self._notify(notify)
        return cnt
    def lock_inactive_anchors(self, obs: RobotObservation, *, force: bool = False) -> None:
        with self._lock:
            for side in self._config.inactive_arms:
                if force or side not in self._inactive_anchors:
                    p, q = obs.get_arm_pose(side)
                    self._inactive_anchors[side] = (p.copy(), q.copy(), obs.get_gripper_01(side))
    def get_session_base_anchors(self, seed_obs: RobotObservation) -> dict[ArmSide, tuple[np.ndarray, np.ndarray, float]]:
        with self._lock:
            return {
                s: ((self._session_anchors[s][0].copy(), self._session_anchors[s][1].copy(), self._session_anchors[s][2])
                    if s in self._session_anchors else (*seed_obs.get_arm_pose(s), seed_obs.get_gripper_01(s)))
                for s in self._config.active_arms
            }
    def get_last_cmd_poses(self) -> dict[ArmSide, tuple[np.ndarray, np.ndarray]]:
        with self._lock:
            return {s: (self._last_pos[s].copy(), self._last_quat[s].copy()) for s in self._last_pos if s in self._last_quat}
    def check_inactive_drift(self, obs: RobotObservation) -> str | None:
        notify, err = None, None
        with self._lock:
            if self._estopped:
                return self._estop_reason
            for side in self._config.inactive_arms:
                if side not in self._inactive_anchors:
                    continue
                ap, aq, _ = self._inactive_anchors[side]
                cp, cq = obs.get_arm_pose(side)
                dp, dr = float(np.linalg.norm(cp - ap)), quat_geodesic_angle_deg(aq, cq)
                if dp > float(self._config.max_anchor_drift_m) + 1e-12:
                    err = f"Inactive {side!r} arm drifted {dp:.4f}m > {self._config.max_anchor_drift_m:.4f}m"
                elif dr > float(self._config.max_anchor_rot_drift_deg) + 1e-9:
                    err = f"Inactive {side!r} arm rotated {dr:.2f}deg > {self._config.max_anchor_rot_drift_deg:.2f}deg"
                if err is not None:
                    notify = self._latch_locked(err); break
        self._notify(notify)
        return err
    def check_runtime_kinematic_fuses(self, obs: RobotObservation, *, check_tracking_stall: bool = False) -> str | None:
        """三道实测物理熔断：1) 末端线/角超速；2) 7 轴关节甩肘（度制）；3) 闭环连续追踪误差/堵转。"""
        if not self._config.enable_runtime_kinematic_fuses:
            return None
        notify, trip, cfg = None, None, self._config
        t_s = float(obs.source_eef_ts_s) if obs.source_eef_ts_s is not None else (obs.recv_monotonic_ns / 1e9 if obs.recv_monotonic_ns is not None else obs.ts_ns / 1e9)
        tj_s = float(obs.source_joints_ts_s) if obs.source_joints_ts_s is not None else t_s
        with self._lock:
            if self._estopped:
                return self._estop_reason
            # 1) 末端线/角超速与跳变熔断（含时间戳未推进时的位移/旋转突变拦截）
            for side in VALID_ARM_SIDES:
                pos, quat = obs.get_arm_pose(side)
                hist = self._eef_hist[side]
                if hist:
                    last_t, last_p, last_q = hist[-1]
                    step_dp = float(np.linalg.norm(pos - last_p))
                    step_dr = quat_geodesic_angle_deg(last_q, quat)
                    if step_dr > cfg.max_feedback_rot_jump_deg + 1e-9:
                        trip = f"Feedback Rotation Jump E-Stop ({side}): {step_dr:.1f}deg > {cfg.max_feedback_rot_jump_deg:.1f}deg"
                        break
                    if t_s <= last_t and step_dp > max(cfg.vel_pos_deadzone_m, 3.0 * cfg.max_step_m):
                        trip = f"Feedback Position Jump E-Stop ({side} at frozen ts): {step_dp:.4f}m"
                        break
                for pt, pp, pq in hist:
                    if t_s <= pt:
                        continue
                    dt = max(t_s - pt, cfg.min_vel_dt_s)
                    lv = max(0.0, float(np.linalg.norm(pos - pp)) - cfg.vel_pos_deadzone_m) / dt
                    rv = max(0.0, quat_geodesic_angle_deg(pq, quat) - cfg.vel_rot_deadzone_deg) / dt
                    if lv > cfg.max_measured_eef_vel_mps:
                        trip = f"Overspeed E-Stop ({side} linear): {lv:.3f}m/s > {cfg.max_measured_eef_vel_mps:.3f}m/s"; break
                    if rv > cfg.max_measured_eef_rot_vel_dps:
                        trip = f"Overspeed E-Stop ({side} angular): {rv:.1f}deg/s > {cfg.max_measured_eef_rot_vel_dps:.1f}deg/s"; break
                if trip is not None:
                    break
                if not hist or t_s > hist[-1][0]:
                    hist.append((t_s, pos.copy(), quat.copy()))
            # 2) 7 轴关节甩肘熔断（度制）
            if trip is None:
                for side in cfg.active_arms:
                    jd = obs.get_arm_joints_deg(side)
                    if jd is None:
                        continue
                    jh = self._jnt_hist[side]
                    if jh:
                        jump = float(np.max(np.abs(jd - jh[-1][1])))
                        if jump > cfg.max_measured_joint_step_deg:
                            trip = f"Joint Whip E-Stop ({side}): jump {jump:.2f}deg > {cfg.max_measured_joint_step_deg:.2f}deg"; break
                        for ptj, pj in jh:
                            if tj_s <= ptj:
                                continue
                            jv = max(0.0, float(np.max(np.abs(jd - pj))) - cfg.joint_deadzone_deg) / max(tj_s - ptj, cfg.min_vel_dt_s)
                            if jv > cfg.max_measured_joint_vel_dps:
                                trip = f"Joint Whip E-Stop ({side}): vel {jv:.1f}deg/s > {cfg.max_measured_joint_vel_dps:.1f}deg/s"; break
                        if trip is not None:
                            break
                    if not jh or tj_s > jh[-1][0]:
                        jh.append((tj_s, jd.copy()))
            # 3) 闭环连续追踪误差/堵转熔断（兼顾追踪滞后稳态推进与顶撞卡死/微抖动拦截）
            if trip is None and check_tracking_stall:
                csp, csr = float(cfg.tracking_stall_pos_err_m), float(cfg.tracking_stall_rot_err_deg)
                mp, mr = float(cfg.tracking_stall_min_progress_m), float(cfg.tracking_stall_min_progress_deg)
                for side in cfg.active_arms:
                    if side not in self._last_pos or side not in self._last_quat:
                        continue
                    cp, cq = obs.get_arm_pose(side)
                    ep, er = float(np.linalg.norm(self._last_pos[side] - cp)), quat_geodesic_angle_deg(self._last_quat[side], cq)
                    cdp, cdr = self._last_step_p.get(side, cfg.max_step_m), self._last_step_r.get(side, cfg.max_rot_deg)
                    plim = min(csp, 0.8 * cdp) if (cdp >= 0.009 and csp <= 0.015) else csp
                    rlim = min(csr, 0.8 * cdr) if (cdr >= 3.0 and csr <= 5.0) else csr
                    if ep > plim or er > rlim:
                        sp_prog, sr_prog = cdp - ep, cdr - er
                        op, oq = self._stall_orig_p[side], self._stall_orig_q[side]
                        if op is None or oq is None:
                            ok_p, ok_r = (ep <= plim or sp_prog >= mp), (er <= rlim or sr_prog >= mr)
                        else:
                            np_prog = float(np.linalg.norm(self._last_pos[side] - op)) - ep
                            nr_prog = quat_geodesic_angle_deg(self._last_quat[side], oq) - er
                            ok_p = ep <= plim or (sp_prog >= mp and np_prog >= mp)
                            ok_r = er <= rlim or (sr_prog >= mr and nr_prog >= mr)
                        if ok_p and ok_r:
                            self._stall_cnt[side], self._stall_orig_p[side], self._stall_orig_q[side] = 0, None, None
                        else:
                            if op is None:
                                self._stall_orig_p[side], self._stall_orig_q[side] = cp.copy(), cq.copy()
                            self._stall_cnt[side] += 1
                            if self._stall_cnt[side] >= cfg.max_consecutive_tracking_stall:
                                trip = f"Tracking Stall E-Stop ({side}): {self._stall_cnt[side]} non-converging steps (err={ep:.4f}m, {er:.2f}deg)"; break
                    else:
                        self._stall_cnt[side], self._stall_orig_p[side], self._stall_orig_q[side] = 0, None, None
            if trip is not None:
                notify = self._latch_locked(trip)
        self._notify(notify)
        return trip
    def evaluate_step(
        self, current_obs: RobotObservation, desired_targets: Mapping[ArmSide, tuple[np.ndarray, np.ndarray, float | None]],
        *, step_index: int = 0, check_freshness: bool = True, check_watchdog: bool = False,
        commit_state: bool = False, expected_epoch: int | None = None, bubble_constraints: Mapping[ArmSide, ArmBubbleConstraint] | None = None,
        tip_transforms: Mapping[ArmSide, np.ndarray] | None = None,
    ) -> SafeStepResult:
        cfg = self._config
        rej = lambda msg, estop=False: SafeStepResult(
            False, False, cfg.mode, int(step_index), False, estop or self.is_estopped, msg, None, None, None, None, int(self._mono_fn())
        )
        if check_watchdog and not self.check_watchdog():
            return rej(f"Watchdog E-Stop active: {self.estop_reason}", True)
        if self.is_estopped:
            return rej(f"E-Stop latched: {self.estop_reason}", True)
        if self.is_closed:
            return rej("SafetyGuard is closed.")
        try:
            obs = self.validate_observation(current_obs, check_freshness=check_freshness)
        except Exception as exc:
            return rej(f"Invalid observation: {exc}")
        self.lock_inactive_anchors(obs, force=False)
        drift_err = self.check_inactive_drift(obs)
        if drift_err is not None:
            return rej(drift_err, True)
        ws_min, ws_max, ws_tol = np.asarray(cfg.ws_min_m), np.asarray(cfg.ws_max_m), float(cfg.ws_entry_tol_m)
        with self._lock:
            if self._estopped:
                return rej(f"E-Stop latched: {self._estop_reason}", True)
            if expected_epoch is not None and self._epoch != expected_epoch:
                return rej("Execution epoch invalidated.")
            pp, pq, pg = {s: v.copy() for s, v in self._last_pos.items()}, {s: v.copy() for s, v in self._last_quat.items()}, dict(self._last_grip)
            inact = {s: (p.copy(), q.copy(), g) for s, (p, q, g) in self._inactive_anchors.items()}
        arm_res: dict[ArmSide, ArmCommandTarget] = {}
        grip_payload: dict[str, list[float]] = {}
        for side in VALID_ARM_SIDES:
            cp, cq, cg = *obs.get_arm_pose(side), obs.get_gripper_01(side)
            if side not in cfg.active_arms:
                ap, aq, ag = inact[side]
                aq_al, fl = align_quat_hemisphere(pq.get(side, cq), aq)
                dr = quat_geodesic_angle_deg(cq, aq_al)
                arm_res[side] = ArmCommandTarget(side, False, ap.copy(), aq_al, ag, self._gripper_mapper.gripper_01_to_motor_deg(ag, clamp=True), ap - cp, ap - cp, dr, dr, False, False, False, fl, False)
                continue
            if float(np.linalg.norm(cp - np.clip(cp, ws_min, ws_max))) > ws_tol + 1e-12:
                return rej(f"Active {side!r} arm starts outside workspace beyond tol={ws_tol:.4f}m; jog into safe box first.")
            if side not in desired_targets:
                return rej(f"Missing desired target for active {side!r} arm.")
            rp, rq, rg = desired_targets[side]
            try:
                des_p, des_q = _as_finite_vec(rp, 3, f"{side}.pos"), normalize_quat_xyzw(rq, name=f"{side}.quat")
                bub = None if bubble_constraints is None else bubble_constraints.get(side)
                tp, pos_c, ws_c = _clamp_pos_constraints(des_p, cp, cfg.max_step_m, ws_min, ws_max, prev=pp.get(side), bubble=bub)
                tq, rot_c, raw_r, clm_r = _clamp_rot_constraints(des_q, cq, cfg.max_rot_deg, prev=pq.get(side), bubble=bub)
            except Exception as exc:
                return rej(str(exc))
            tq, fl = align_quat_hemisphere(pq.get(side, cq), tq)
            if rg is not None:
                try:
                    gr = self._gripper_mapper.clamp_step(cg, rg, cfg.max_gripper_step_01, prev_cmd_01=pg.get(side), allowed_bounds_01=None if bub is None else bub.gripper_bounds_01)
                except ValueError as exc:
                    return rej(f"Gripper clamp failed for {side!r}: {exc}")
                tg, tg_deg, g_c = gr.clamped_target_01, gr.target_motor_deg, gr.clamped
                grip_payload[f"{side}_gripper_target_joints_position"] = [tg_deg]
            else:
                tg, tg_deg, g_c = cg, self._gripper_mapper.gripper_01_to_motor_deg(cg, clamp=True), False
            arm_res[side] = ArmCommandTarget(side, True, tp, tq, tg, tg_deg, des_p - cp, tp - cp, raw_r, clm_r, pos_c, rot_c, ws_c, fl, g_c)
        # Fingertip & distal-tip tabletop clearance + active-vs-active/inactive bimanual collision guard
        tip_pos: dict[ArmSide, np.ndarray] = {}
        for side in VALID_ARM_SIDES:
            arm_t = arm_res[side]
            T_re = None if tip_transforms is None else tip_transforms.get(side)
            if T_re is not None:
                R_arm = quat_xyzw_to_rotmat(arm_t.target_quat_xyzw)
                t_re = np.asarray(T_re, dtype=np.float64)[:3, 3]
                tip_pos[side] = arm_t.target_pos + (R_arm @ t_re)
                # Also check distal fingertip edge (+13mm beyond pad_bbox_center along +X_wrist)
                distal_pos = arm_t.target_pos + (R_arm @ (t_re + np.array([0.013, 0.0, 0.0])))
                if side in cfg.active_arms and cfg.table_height_m is not None:
                    tip_floor = float(cfg.table_height_m) - float(cfg.fingertip_table_margin_m)
                    min_z = min(float(tip_pos[side][2]), float(distal_pos[2]))
                    if min_z < tip_floor - 1e-9:
                        return rej(
                            f"Active {side!r} fingertip Z={min_z:.4f}m violates table_height_m={cfg.table_height_m:.4f}m"
                        )
            else:
                tip_pos[side] = arm_t.target_pos
        if cfg.min_bimanual_tip_sep_m > 0.0:
            # Check endpoints AND midpoint along step interpolation (covers active-vs-active and active-vs-inactive)
            lp0, _ = obs.get_arm_pose("left")
            rp0, _ = obs.get_arm_pose("right")
            lp1, rp1 = arm_res["left"].target_pos, arm_res["right"].target_pos
            wrist_sep = min(
                float(np.linalg.norm(lp1 - rp1)),
                float(np.linalg.norm(0.5 * (lp0 + lp1) - 0.5 * (rp0 + rp1))),
            )
            tip_sep = float(np.linalg.norm(tip_pos["left"] - tip_pos["right"]))
            if wrist_sep < cfg.min_bimanual_tip_sep_m - 1e-9:
                return rej(
                    f"Bimanual wrist collision risk: separation {wrist_sep:.4f}m < min_bimanual_tip_sep_m={cfg.min_bimanual_tip_sep_m:.4f}m"
                )
            if tip_sep < cfg.min_bimanual_tip_sep_m - 1e-9:
                return rej(
                    f"Bimanual fingertip collision risk: separation {tip_sep:.4f}m < min_bimanual_tip_sep_m={cfg.min_bimanual_tip_sep_m:.4f}m"
                )
        eef_p = validate_eef_command_payload({
            "pos_left_in_robot": arm_res["left"].target_pos, "quat_left_in_robot": arm_res["left"].target_quat_xyzw,
            "pos_right_in_robot": arm_res["right"].target_pos, "quat_right_in_robot": arm_res["right"].target_quat_xyzw,
        })
        vg = validate_gripper_command_payload(grip_payload, gripper_mapper=self._gripper_mapper) if grip_payload else None
        res = SafeStepResult(True, False, cfg.mode, int(step_index), arm_res["left"].clamped or arm_res["right"].clamped, False, None, arm_res["left"], arm_res["right"], eef_p, vg, int(self._mono_fn()))
        return rej("Epoch invalidated before commit.") if (commit_state and not self.commit_step(res, expected_epoch=expected_epoch)) else res
    def commit_step(
        self, step_result: SafeStepResult, *, expected_epoch: int | None = None,
        session_anchors: Mapping[ArmSide, tuple[np.ndarray, np.ndarray, float]] | None = None, eef_only: bool = False,
    ) -> bool:
        with self._lock:
            self._sync_signal_locked()
            if self._closed or (not eef_only and (self._estopped or (expected_epoch is not None and self._epoch != expected_epoch))):
                return False
            for side, ar in (("left", step_result.left), ("right", step_result.right)):
                if ar is not None:
                    self._last_pos[side], self._last_quat[side] = ar.target_pos.copy(), ar.target_quat_xyzw.copy()
                    self._last_step_p[side], self._last_step_r[side] = float(np.linalg.norm(ar.clamped_delta_pos)), float(ar.clamped_rot_deg)
                    if not eef_only:
                        self._last_grip[side] = float(ar.target_gripper_01)
            if session_anchors is not None:
                for side, (p, q, g) in session_anchors.items():
                    if side not in self._session_anchors:
                        self._session_anchors[side] = (p.copy(), q.copy(), float(g))
            return True

__all__ = [
    "ActionChunkInput", "ActionSemantics", "ArmBubbleConstraint", "ArmCommandTarget", "ArmSide",
    "ChunkExecutionReport", "DEFAULT_NODE_ID", "ESTOP_MANUAL_RESET_ACK", "ExecutionMode",
    "FACTORY_EEF_MAX_STEP_M", "FACTORY_EEF_WS_MAX_M", "FACTORY_EEF_WS_MIN_M", "HARD_MAX_HZ",
    "HARD_MAX_ROT_DEG", "HARD_MAX_TEST_SCALE_M", "HARD_MIN_HZ", "ObservationReadError",
    "PublishAbortedError", "REQUIRED_EEF_COMMAND_KEYS", "ReadOnlyGuardView", "RobotObservation",
    "SafeStepResult", "SafetyConfig", "SafetyGuard", "VALID_ACTION_SEMANTICS", "VALID_ARM_SIDES",
    "align_quat_hemisphere", "install_process_signal_handlers", "normalize_quat_xyzw",
    "quat_geodesic_angle_deg", "quat_geodesic_angle_rad", "quat_mul_xyzw", "quat_slerp_xyzw",
    "quat_xyzw_to_rotmat", "restore_process_signal_handlers", "rot6d_col_major_to_rotmat",
    "rotmat_to_quat_xyzw", "rotvec_to_quat_xyzw", "validate_eef_command_payload", "validate_gripper_command_payload",
]
