"""AutoLife 310 ROS 2 收发桥接与离线 Mock 后端（Stage 5）。

特性：
- 零顶层 ``rclpy`` / ``std_msgs`` 依赖，仅在 ``Ros2RobotBackend.connect()`` 时按需延迟导入；
- ``allow_publish=False``（``DRY_RUN``）绝不创建也不调用任何运动/夹爪 ROS 2 publisher；
- 支持双格式 EEF JSON（嵌套 ``left_eef_pose`` 与平铺 ``pos_left_in_robot``）、度制 7 轴关节与 ``-46.763°`` 颈部俯仰；
- 提供确定性离线 ``MockRobotBackend``（``read_only`` 隔离、跟踪滞后、四元数反号与噪声注入）。
"""

from __future__ import annotations

import json
import os
import re
import threading
import time
from dataclasses import dataclass
from typing import Any, Callable, Mapping, Protocol, runtime_checkable

import numpy as np

from .gripper_mapper import DEFAULT_GRIPPER_MAPPER, GripperMapper
from .safety_guard import (
    DEFAULT_NODE_ID, MAX_FUTURE_SKEW_S, ObservationReadError, RobotObservation, VALID_ARM_SIDES,
    _as_finite_float, _as_finite_vec, _as_strict_bool, normalize_quat_xyzw, quat_slerp_xyzw,
    validate_eef_command_payload, validate_gripper_command_payload,
)
_NODE_ID_RE = re.compile(r"^[A-Za-z0-9_]+$")

def resolve_node_id(node_id: str | None = None, *, env: Mapping[str, str] | None = None) -> str:
    if node_id is not None:
        if not isinstance(node_id, str) or not _NODE_ID_RE.match(node_id.strip()):
            raise ValueError(f"Invalid node_id {node_id!r}: must match ^[A-Za-z0-9_]+$.")
        return node_id.strip()
    environ = os.environ if env is None else env
    if explicit := environ.get("AUTOLIFE_NODE_ID", "").strip():
        if not _NODE_ID_RE.match(explicit):
            raise ValueError(f"Invalid AUTOLIFE_NODE_ID {explicit!r}.")
        return explicit
    if robot_id := environ.get("ROBOT_ID", "").strip():
        cand = f"{environ.get('ROS_DOMAIN_ID', '0').strip() or '0'}_{robot_id}"
        if not _NODE_ID_RE.match(cand):
            raise ValueError(f"Invalid ROS_DOMAIN_ID/ROBOT_ID: {cand!r}.")
        return cand
    return DEFAULT_NODE_ID

def build_topic_names(node_id: str = DEFAULT_NODE_ID) -> dict[str, str]:
    nid = resolve_node_id(node_id)
    return {
        "eef_current": f"/topic_arm_current_robot_eef_pose_{nid}",
        "joints_status": f"/topic_arm_whole_body_and_gripper_current_joints_status_{nid}",
        "eef_move": f"/topic_arm_move_eef_pose_in_robot_frame_{nid}",
        "gripper_target": f"/topic_arm_gripper_target_joints_position_{nid}",
    }

def _parse_ts(payload: Mapping[str, Any], name: str) -> float | None:
    raw = payload.get("timestamp")
    if raw is None:
        return None
    ts = _as_finite_float(raw, name)
    if ts <= 0.0:
        raise ValueError(f"{name} must be > 0, got {ts}")
    return ts

def parse_eef_pose_payload(payload: Mapping[str, Any]) -> dict[str, Any]:
    if not isinstance(payload, Mapping):
        raise ValueError(f"EEF payload must be JSON object, got {type(payload).__name__}.")
    out: dict[str, Any] = {}
    for side in VALID_ARM_SIDES:
        nested = payload.get(f"{side}_eef_pose")
        if nested is not None:
            if not isinstance(nested, Mapping) or "position" not in nested or "rotation" not in nested:
                raise ValueError(f"{side}_eef_pose missing 'position' or 'rotation'.")
            p, q = _as_finite_vec(nested["position"], 3, f"{side}.pos"), normalize_quat_xyzw(nested["rotation"], name=f"{side}.rot")
        elif f"pos_{side}_in_robot" in payload and f"quat_{side}_in_robot" in payload:
            p, q = _as_finite_vec(payload[f"pos_{side}_in_robot"], 3, f"pos_{side}"), normalize_quat_xyzw(payload[f"quat_{side}_in_robot"], name=f"quat_{side}")
        else:
            raise ValueError(f"EEF payload missing {side!r} arm pose.")
        out[f"{side}_pos"], out[f"{side}_quat_xyzw"] = p, q
    head_nested = payload.get("head_pose")
    if isinstance(head_nested, Mapping) and "position" in head_nested and "rotation" in head_nested:
        out["head_pos"] = _as_finite_vec(head_nested["position"], 3, "head.pos")
        out["head_quat_xyzw"] = normalize_quat_xyzw(head_nested["rotation"], name="head.rot")
    else:
        out["head_pos"], out["head_quat_xyzw"] = None, None
    out["source_eef_ts_s"] = _parse_ts(payload, "eef.timestamp")
    return out

def parse_joints_status_payload(
    payload: Mapping[str, Any], *, gripper_mapper: GripperMapper = DEFAULT_GRIPPER_MAPPER, encoder_overshoot_tol_deg: float = 5.0
) -> dict[str, Any]:
    if not isinstance(payload, Mapping):
        raise ValueError(f"Joints payload must be JSON object, got {type(payload).__name__}.")
    def _grp(name: str, n: int, req: bool) -> np.ndarray | None:
        g = payload.get(name)
        if g is None:
            if req:
                raise ValueError(f"Missing required group {name!r}.")
            return None
        if not isinstance(g, Mapping) or "position" not in g:
            raise ValueError(f"Malformed group {name!r}.")
        comm_lost = g.get("communication_lost")
        if comm_lost is not None:
            if isinstance(comm_lost, (bool, np.bool_)):
                if bool(comm_lost):
                    raise ValueError(f"Robot joint group {name!r} reports communication_lost=True.")
            elif isinstance(comm_lost, (list, tuple)):
                if any(bool(flag) for flag in comm_lost):
                    raise ValueError(f"Robot joint group {name!r} reports communication_lost=True.")
            else:
                raise ValueError(f"Malformed {name}.communication_lost type: {type(comm_lost).__name__}")
        return _as_finite_vec(g["position"], n, f"{name}.position")
    lg_d, rg_d = float(_grp("left_gripper_state", 1, True)[0]), float(_grp("right_gripper_state", 1, True)[0])  # type: ignore[index]
    return {
        "left_gripper_deg": lg_d, "right_gripper_deg": rg_d,
        "left_gripper_01": gripper_mapper.motor_deg_to_gripper_01(lg_d, encoder_overshoot_tol_deg=encoder_overshoot_tol_deg),
        "right_gripper_01": gripper_mapper.motor_deg_to_gripper_01(rg_d, encoder_overshoot_tol_deg=encoder_overshoot_tol_deg),
        "neck_deg": _grp("neck_joint_state", 3, False),
        "left_arm_deg": _grp("left_arm_joint_state", 7, False),
        "right_arm_deg": _grp("right_arm_joint_state", 7, False),
        "leg_waist_deg": _grp("leg_waist_joint_state", 4, False),
        "joint_units": "deg", "source_joints_ts_s": _parse_ts(payload, "joints.timestamp"),
    }

def combine_feedback_to_observation(
    eef_payload: Mapping[str, Any], joints_payload: Mapping[str, Any], *, gripper_mapper: GripperMapper = DEFAULT_GRIPPER_MAPPER,
    recv_monotonic_ns: int | None = None, wall_ns: int | None = None, encoder_overshoot_tol_deg: float = 5.0,
) -> RobotObservation:
    eef = parse_eef_pose_payload(eef_payload)
    jnt = parse_joints_status_payload(joints_payload, gripper_mapper=gripper_mapper, encoder_overshoot_tol_deg=encoder_overshoot_tol_deg)
    se, sj = eef["source_eef_ts_s"], jnt["source_joints_ts_s"]
    ts_ns = int(wall_ns) if wall_ns is not None else (int(round(min(se, sj) * 1e9)) if (se is not None and sj is not None) else (int(round((se or sj) * 1e9)) if (se or sj) is not None else time.time_ns()))
    return RobotObservation(
        ts_ns, eef["left_pos"], eef["left_quat_xyzw"], eef["right_pos"], eef["right_quat_xyzw"],
        jnt["left_gripper_01"], jnt["right_gripper_01"], jnt["neck_deg"], jnt["left_arm_deg"], jnt["right_arm_deg"],
        recv_monotonic_ns, se, sj, jnt["leg_waist_deg"], eef["head_pos"], eef["head_quat_xyzw"],
    )
@runtime_checkable
class RobotBackend(Protocol):
    @property
    def is_read_only(self) -> bool: ...
    def read_observation(self, timeout_s: float = 1.0) -> RobotObservation: ...
    def publish_eef_pose(self, payload: Mapping[str, Any]) -> None: ...
    def publish_gripper(self, payload: Mapping[str, Any]) -> None: ...
    def close(self) -> None: ...

class ReadOnlyBackendView:
    def __init__(self, backend: RobotBackend) -> None:
        self._b = backend
    is_read_only = property(lambda self: bool(self._b.is_read_only))
    is_mock = property(lambda self: isinstance(self._b, MockRobotBackend))
    node_id = property(lambda self: getattr(self._b, "node_id", None))
    has_publishers = property(lambda self: bool(getattr(self._b, "has_publishers", False)))
    topics = property(lambda self: None if getattr(self._b, "topics", None) is None else dict(getattr(self._b, "topics")))
    published_eef_commands = property(lambda self: list(getattr(self._b, "published_eef_commands", [])))
    published_gripper_commands = property(lambda self: list(getattr(self._b, "published_gripper_commands", [])))

def make_default_safe_observation(*, ts_ns: int | None = None, recv_monotonic_ns: int | None = None) -> RobotObservation:
    q = np.array([-0.70710678, 0.0, 0.0, 0.70710678], dtype=np.float64)
    return RobotObservation(
        time.time_ns() if ts_ns is None else int(ts_ns),
        np.array([0.32, 0.25, 0.85]), q.copy(), np.array([0.32, -0.25, 0.85]), q.copy(),
        0.80, 0.80, np.array([0.0, -35.0, 0.0]), np.zeros(7), np.zeros(7),
        time.monotonic_ns() if recv_monotonic_ns is None else int(recv_monotonic_ns),
    )

class MockRobotBackend:
    """确定性离线 Mock 机器人后端（零 ROS 2 依赖）。"""
    def __init__(
        self, initial_obs: RobotObservation | None = None, *, read_only: bool = False, tracking_alpha: float = 1.0,
        gripper_mapper: GripperMapper = DEFAULT_GRIPPER_MAPPER, wall_ns_fn: Callable[[], int] | None = None,
        monotonic_ns_fn: Callable[[], int] | None = None, inject_feedback_quat_flip: bool = False,
        feedback_noise_std_m: float = 0.0, rng_seed: int = 0,
    ) -> None:
        _as_strict_bool(read_only, "read_only"); _as_strict_bool(inject_feedback_quat_flip, "inject_feedback_quat_flip")
        alpha, noise = _as_finite_float(tracking_alpha, "tracking_alpha"), _as_finite_float(feedback_noise_std_m, "feedback_noise_std_m")
        if not (0.0 < alpha <= 1.0) or noise < 0.0:
            raise ValueError(f"Invalid MockRobotBackend params: alpha={alpha}, noise={noise}")
        self._read_only, self._alpha, self._gripper_mapper = read_only, alpha, gripper_mapper
        self._wall_fn, self._mono_fn = wall_ns_fn or time.time_ns, monotonic_ns_fn or time.monotonic_ns
        self._flip, self._noise, self._rng = inject_feedback_quat_flip, noise, np.random.default_rng(rng_seed)
        self._lock = threading.RLock()
        self._obs = make_default_safe_observation(ts_ns=self._wall_fn(), recv_monotonic_ns=self._mono_fn()) if initial_obs is None else initial_obs.copy()
        self._read_count, self._stale_s, self._closed = 0, None, False
        self._fail_read = self._fail_eef = self._fail_grip = None
        self._pub_eef: list[dict[str, list[float]]] = []
        self._pub_grip: list[dict[str, list[float]]] = []
    gripper_mapper = property(lambda self: self._gripper_mapper)
    is_read_only = property(lambda self: self._read_only)
    read_count = property(lambda self: self._read_count)
    published_eef_commands = property(lambda self: [dict(c) for c in self._pub_eef])
    published_gripper_commands = property(lambda self: [dict(c) for c in self._pub_grip])
    def set_state(self, obs: RobotObservation) -> None:
        with self._lock:
            self._obs = obs.copy()
    def set_stale_age(self, age_s: float | None) -> None:
        with self._lock:
            self._stale_s = None if age_s is None else _as_finite_float(age_s, "age_s")
    def inject_read_error(self, exc: Exception | None) -> None:
        with self._lock:
            self._fail_read = exc
    def inject_publish_error(self, *, eef_exc: Exception | None = None, gripper_exc: Exception | None = None) -> None:
        with self._lock:
            self._fail_eef, self._fail_grip = eef_exc, gripper_exc
    def read_observation(self, timeout_s: float = 1.0) -> RobotObservation:
        _ = timeout_s
        with self._lock:
            if self._closed:
                raise ObservationReadError("MockRobotBackend is closed.", kind="closed")
            if self._fail_read is not None:
                exc, self._fail_read = self._fail_read, None; raise exc
            self._read_count += 1
            out = self._obs.copy()
            age_ns = int(round(self._stale_s * 1e9)) if self._stale_s is not None else 0
            out.ts_ns, out.recv_monotonic_ns = int(self._wall_fn()) - age_ns, int(self._mono_fn()) - age_ns
            if out.source_eef_ts_s is not None:
                out.source_eef_ts_s = out.ts_ns / 1e9
            if out.source_joints_ts_s is not None:
                out.source_joints_ts_s = out.ts_ns / 1e9
            if self._noise > 0.0:
                out.left_pos = out.left_pos + self._rng.normal(0.0, self._noise, size=3)
                out.right_pos = out.right_pos + self._rng.normal(0.0, self._noise, size=3)
            if self._flip and (self._read_count % 2 == 0):
                out.left_quat_xyzw, out.right_quat_xyzw = -out.left_quat_xyzw, -out.right_quat_xyzw
            return out
    def publish_eef_pose(self, payload: Mapping[str, Any]) -> None:
        if self._read_only:
            raise PermissionError("MockRobotBackend is read_only (DRY_RUN); publish_eef_pose is forbidden.")
        valid = validate_eef_command_payload(payload)
        with self._lock:
            if self._closed:
                raise RuntimeError("MockRobotBackend is closed.")
            if self._fail_eef is not None:
                exc, self._fail_eef = self._fail_eef, None; raise exc
            self._pub_eef.append(valid)
            a = self._alpha
            for s in VALID_ARM_SIDES:
                setattr(self._obs, f"{s}_pos", (1.0 - a) * getattr(self._obs, f"{s}_pos") + a * np.asarray(valid[f"pos_{s}_in_robot"]))
                setattr(self._obs, f"{s}_quat_xyzw", quat_slerp_xyzw(getattr(self._obs, f"{s}_quat_xyzw"), np.asarray(valid[f"quat_{s}_in_robot"]), a))
    def publish_gripper(self, payload: Mapping[str, Any]) -> None:
        if self._read_only:
            raise PermissionError("MockRobotBackend is read_only (DRY_RUN); publish_gripper is forbidden.")
        valid = validate_gripper_command_payload(payload, gripper_mapper=self._gripper_mapper)
        with self._lock:
            if self._closed:
                raise RuntimeError("MockRobotBackend is closed.")
            if self._fail_grip is not None:
                exc, self._fail_grip = self._fail_grip, None; raise exc
            self._pub_grip.append(valid)
            a = self._alpha
            for s in VALID_ARM_SIDES:
                k = f"{s}_gripper_target_joints_position"
                if k in valid:
                    g = self._gripper_mapper.motor_deg_to_gripper_01(valid[k][0])
                    setattr(self._obs, f"{s}_gripper_01", (1.0 - a) * getattr(self._obs, f"{s}_gripper_01") + a * g)
    def close(self) -> None:
        with self._lock:
            self._closed = True

@dataclass(frozen=True)
class _TopicSnapshot:
    payload: dict[str, Any]
    recv_mono_ns: int
    source_ts_s: float | None
    seq: int

class Ros2RobotBackend:
    """AutoLife 310 ROS 2 收发后端（延迟导入 rclpy；``allow_publish=False`` 严禁创建 publisher）。"""
    def __init__(
        self, *, node_id: str | None = None, allow_publish: bool = False, gripper_mapper: GripperMapper = DEFAULT_GRIPPER_MAPPER,
        max_sync_skew_s: float = 0.2, obs_max_age_s: float = 1.0, require_source_timestamps: bool | None = None,
        auto_connect: bool = False, node_name: str = "stage5_safe_motion_bridge",
    ) -> None:
        _as_strict_bool(allow_publish, "allow_publish")
        self._node_id, self._topics = resolve_node_id(node_id), build_topic_names(resolve_node_id(node_id))
        self._allow_publish, self._gripper_mapper = allow_publish, gripper_mapper
        self._max_skew, self._max_age = _as_finite_float(max_sync_skew_s, "max_sync_skew_s"), _as_finite_float(obs_max_age_s, "obs_max_age_s")
        self._req_src_ts = allow_publish if require_source_timestamps is None else _as_strict_bool(require_source_timestamps, "require_source_timestamps")
        self._node_name, self._lock = node_name, threading.RLock()
        self._rclpy = self._str_cls = self._ctx = self._exec = self._node = self._pub_eef = self._pub_grip = None
        self._owns_ctx = self._connected = self._closed = False
        self._seq = self._c_eef = self._c_jnt = 0
        self._min_mono_minus_src_s: float | None = None
        self._last_eef_src_ts: float | None = None
        self._last_jnt_src_ts: float | None = None
        self._c_eef_src_ts: float | None = None
        self._c_jnt_src_ts: float | None = None
        self._latest_eef: _TopicSnapshot | None = None
        self._latest_jnt: _TopicSnapshot | None = None
        self._eef_err = self._jnt_err = None
        if auto_connect:
            self.connect()
    node_id = property(lambda self: self._node_id)
    topics = property(lambda self: dict(self._topics))
    is_read_only = property(lambda self: not self._allow_publish)
    gripper_mapper = property(lambda self: self._gripper_mapper)
    require_source_timestamps = property(lambda self: self._req_src_ts)
    has_publishers = property(lambda self: (self._pub_eef is not None) or (self._pub_grip is not None))
    def connect(self) -> None:
        with self._lock:
            if self._connected or self._closed:
                return
            # Preload Conda OpenSSL before rclpy binds system libcrypto.so.3 on Ubuntu 24.04.
            import sys
            if "rclpy" not in sys.modules:
                try:
                    import ssl  # noqa: F401
                except ImportError:
                    pass
            import rclpy  # type: ignore[import-not-found]
            from std_msgs.msg import String  # type: ignore[import-not-found]
            self._rclpy, self._str_cls = rclpy, String
            try:
                ctx_cls, exec_cls = getattr(rclpy, "Context", None), getattr(getattr(rclpy, "executors", None), "SingleThreadedExecutor", None)
                if ctx_cls is not None and exec_cls is not None:
                    self._ctx = ctx_cls(); self._ctx.init(); self._owns_ctx = True
                    self._node = rclpy.create_node(self._node_name, context=self._ctx)
                    self._exec = exec_cls(context=self._ctx); self._exec.add_node(self._node)
                else:
                    if not rclpy.ok():
                        rclpy.init()
                    self._node = rclpy.create_node(self._node_name)
                self._node.create_subscription(String, self._topics["eef_current"], lambda m: self._on_msg(m, True), 10)
                self._node.create_subscription(String, self._topics["joints_status"], lambda m: self._on_msg(m, False), 10)
                if self._allow_publish:
                    self._pub_eef = self._node.create_publisher(String, self._topics["eef_move"], 10)
                    self._pub_grip = self._node.create_publisher(String, self._topics["gripper_target"], 10)
                    # Wait briefly for CycloneDDS publisher-subscriber discovery so the first command is not dropped.
                    get_sc = getattr(self._pub_eef, "get_subscription_count", None)
                    if callable(get_sc):
                        t_end = time.monotonic() + 1.0
                        while time.monotonic() < t_end and int(get_sc()) < 1:
                            self._spin_once(0.02)
                self._connected = True
            except Exception:
                self.close(); raise
    def _on_msg(self, msg: Any, is_eef: bool) -> None:
        mono_ns, wall_s = time.monotonic_ns(), time.time()
        try:
            raw = json.loads(msg.data)
            parsed = parse_eef_pose_payload(raw) if is_eef else parse_joints_status_payload(raw, gripper_mapper=self._gripper_mapper)
            src_ts = parsed["source_eef_ts_s" if is_eef else "source_joints_ts_s"]
            if src_ts is not None and abs(src_ts - wall_s) > 60.0:
                raise ValueError(f"Abnormal clock offset vs wall clock: {src_ts - wall_s:.3f}s")
        except Exception as exc:
            with self._lock:
                if is_eef:
                    self._latest_eef, self._eef_err = None, str(exc)
                else:
                    self._latest_jnt, self._jnt_err = None, str(exc)
            return
        with self._lock:
            if src_ts is not None:
                prev_src = self._last_eef_src_ts if is_eef else self._last_jnt_src_ts
                if prev_src is not None and src_ts < prev_src - 1e-9:
                    err_msg = f"Regressing source timestamp ({src_ts:.6f} < {prev_src:.6f})"
                    if is_eef:
                        self._latest_eef, self._eef_err = None, err_msg
                    else:
                        self._latest_jnt, self._jnt_err = None, err_msg
                    return
                if prev_src is not None and self._req_src_ts and src_ts <= prev_src + 1e-12:
                    err_msg = f"Repeated non-advancing source timestamp ({src_ts:.6f})"
                    if is_eef:
                        self._latest_eef, self._eef_err = None, err_msg
                    else:
                        self._latest_jnt, self._jnt_err = None, err_msg
                    return
                mono_s = mono_ns / 1e9
                offset_s = mono_s - src_ts
                if self._min_mono_minus_src_s is None:
                    self._min_mono_minus_src_s = offset_s
                elif (self._min_mono_minus_src_s - offset_s) > max(self._max_age * 0.5, 0.25):
                    # Bound forward source-time jumps relative to elapsed monotonic time
                    err_msg = f"Future timestamp jump {(self._min_mono_minus_src_s - offset_s):.3f}s"
                    if is_eef:
                        self._latest_eef, self._eef_err = None, err_msg
                    else:
                        self._latest_jnt, self._jnt_err = None, err_msg
                    return
                elif offset_s < self._min_mono_minus_src_s:
                    # Only absorb tiny jitter (<= 20ms) into baseline offset; never let successive jumps drift unbounded
                    if (self._min_mono_minus_src_s - offset_s) <= 0.02:
                        self._min_mono_minus_src_s = offset_s
                if is_eef:
                    self._last_eef_src_ts = src_ts
                else:
                    self._last_jnt_src_ts = src_ts
            self._seq += 1
            snap = _TopicSnapshot(raw, mono_ns, src_ts, self._seq)
            if is_eef:
                self._latest_eef, self._eef_err = snap, None
            else:
                self._latest_jnt, self._jnt_err = snap, None
    def _spin_once(self, timeout_s: float) -> None:
        if self._exec is not None:
            self._exec.spin_once(timeout_sec=timeout_s)
        elif self._rclpy is not None and self._node is not None:
            self._rclpy.spin_once(self._node, timeout_sec=timeout_s)
    def source_time_for_mono_ns(self, mono_ns: int) -> float | None:
        """Translate a host monotonic timestamp into the calibrated ROS source clock domain."""
        with self._lock:
            if self._min_mono_minus_src_s is None:
                return None
            return (mono_ns / 1e9) - self._min_mono_minus_src_s
    def reset_buffers(self) -> None:
        with self._lock:
            self._latest_eef = self._latest_jnt = self._eef_err = self._jnt_err = None
            self._last_eef_src_ts = self._last_jnt_src_ts = None
            self._c_eef_src_ts = self._c_jnt_src_ts = None
            self._c_eef = self._c_jnt = self._seq
    def read_observation(self, timeout_s: float = 1.0, *, min_recv_mono_ns: int | None = None, min_source_ts_s: float | None = None) -> RobotObservation:
        if not self._connected:
            raise ObservationReadError("Ros2RobotBackend is not connected.", kind="not_connected")
        deadline = time.monotonic() + max(0.0, _as_finite_float(timeout_s, "timeout_s"))
        while True:
            self._spin_once(min(0.02, max(0.0, deadline - time.monotonic())))
            for _ in range(32):
                b = self._seq
                self._spin_once(0.0)
                if self._seq == b:
                    break
            with self._lock:
                eef, jnt, err = self._latest_eef, self._latest_jnt, self._eef_err or self._jnt_err
                if eef and jnt and eef.seq > self._c_eef and jnt.seq > self._c_jnt:
                    min_r = min(eef.recv_mono_ns, jnt.recv_mono_ns)
                    if min_recv_mono_ns is None or min_r > min_recv_mono_ns:
                        if self._req_src_ts and (eef.source_ts_s is None or jnt.source_ts_s is None):
                            raise ObservationReadError("Writable ROS mode requires source timestamps.", kind="missing_timestamp")
                        src_ok = True
                        if eef.source_ts_s is not None and jnt.source_ts_s is not None:
                            if abs(eef.source_ts_s - jnt.source_ts_s) > self._max_skew:
                                raise ObservationReadError("EEF/joints sync skew exceeded.", kind="sync_skew")
                            min_s = min(eef.source_ts_s, jnt.source_ts_s)
                            now_mono_s = time.monotonic_ns() / 1e9
                            base_off = self._min_mono_minus_src_s if self._min_mono_minus_src_s is not None else (now_mono_s - min_s)
                            est_src_age_s = (now_mono_s - min_s) - base_off
                            if min_source_ts_s is not None and min_s <= min_source_ts_s:
                                src_ok = False
                            elif self._req_src_ts and (
                                (self._c_eef_src_ts is not None and eef.source_ts_s <= self._c_eef_src_ts + 1e-12)
                                or (self._c_jnt_src_ts is not None and jnt.source_ts_s <= self._c_jnt_src_ts + 1e-12)
                            ):
                                src_ok = False
                            elif est_src_age_s > self._max_age:
                                raise ObservationReadError("ROS observation source age exceeded.", kind="stale")
                        elif min_source_ts_s is not None:
                            src_ok = False
                        if src_ok:
                            now_mono_ns = time.monotonic_ns()
                            if (now_mono_ns - min_r) / 1e9 > self._max_age:
                                raise ObservationReadError("ROS observation recv age exceeded.", kind="stale")
                            self._c_eef, self._c_jnt = eef.seq, jnt.seq
                            if eef.source_ts_s is not None:
                                self._c_eef_src_ts = eef.source_ts_s
                            if jnt.source_ts_s is not None:
                                self._c_jnt_src_ts = jnt.source_ts_s
                            host_wall_ns = time.time_ns() - max(0, now_mono_ns - min_r)
                            return combine_feedback_to_observation(
                                eef.payload, jnt.payload, gripper_mapper=self._gripper_mapper,
                                recv_monotonic_ns=min_r, wall_ns=host_wall_ns,
                            )
            if time.monotonic() >= deadline:
                raise ObservationReadError(f"ROS read failed: {err or 'timeout waiting for fresh EEF+joints'}", kind="parse_error" if err else "timeout")
    def publish_eef_pose(self, payload: Mapping[str, Any]) -> None:
        if not self._allow_publish or self._pub_eef is None:
            raise PermissionError("Ros2RobotBackend is read-only (DRY_RUN); EEF publish is forbidden.")
        msg = self._str_cls(); msg.data = json.dumps(validate_eef_command_payload(payload), allow_nan=False)
        self._pub_eef.publish(msg)
    def publish_gripper(self, payload: Mapping[str, Any]) -> None:
        if not self._allow_publish or self._pub_grip is None:
            raise PermissionError("Ros2RobotBackend is read-only (DRY_RUN); gripper publish is forbidden.")
        msg = self._str_cls(); msg.data = json.dumps(validate_gripper_command_payload(payload, gripper_mapper=self._gripper_mapper), allow_nan=False)
        self._pub_grip.publish(msg)
    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed, self._connected, self._pub_eef, self._pub_grip = True, False, None, None
            for fn in (
                lambda: self._exec.remove_node(self._node) if (self._exec and self._node) else None,
                lambda: self._exec.shutdown() if self._exec else None,
                lambda: self._node.destroy_node() if self._node else None,
                lambda: (self._ctx.try_shutdown() if hasattr(self._ctx, "try_shutdown") else self._ctx.shutdown()) if (self._owns_ctx and self._ctx) else None,
            ):
                try:
                    fn()
                except Exception:
                    pass
            self._exec = self._node = self._ctx = None

__all__ = [
    "MockRobotBackend", "ReadOnlyBackendView", "RobotBackend", "Ros2RobotBackend",
    "build_topic_names", "combine_feedback_to_observation", "make_default_safe_observation",
    "parse_eef_pose_payload", "parse_joints_status_payload", "resolve_node_id",
]
