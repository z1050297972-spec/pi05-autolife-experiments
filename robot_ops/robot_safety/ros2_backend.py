"""AutoLife 310 ROS 2 协议后端接口与真机收发实现（``rclpy`` 仅在 ``connect()`` 运行期延迟导入）。"""

from __future__ import annotations

from dataclasses import dataclass
import json
import threading
import time
from typing import Any, Callable, Mapping, Protocol, runtime_checkable

from gripper_mapping import (
    AutolifeGripperRangeMapper,
    DEFAULT_AUTOLIFE_GRIPPER_MAPPER,
    UnifiedGripperMapper,
)
from se3_math.validators import as_finite_float, as_strict_bool

from robot_safety.payload_validators import (
    resolve_autolife_gripper_mapper,
    validate_eef_command_payload,
    validate_gripper_command_payload,
)
from robot_safety.ros2_parsers import (
    _observation_from_parsed,
    build_topic_names,
    combine_feedback_to_observation,
    make_default_safe_observation,
    parse_eef_pose_payload,
    parse_joints_status_payload,
    resolve_node_id,
)
from robot_safety.safety_types import ObservationReadError, RobotObservation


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

    @property
    def is_read_only(self) -> bool:
        return bool(self._b.is_read_only)

    @property
    def is_mock(self) -> bool:
        return bool(getattr(self._b, "is_mock", False))

    @property
    def node_id(self) -> str | None:
        return getattr(self._b, "node_id", None)

    @property
    def has_publishers(self) -> bool:
        return bool(getattr(self._b, "has_publishers", False))

    @property
    def topics(self) -> dict[str, str] | None:
        t = getattr(self._b, "topics", None)
        return None if t is None else dict(t)

    @property
    def published_eef_commands(self) -> list[dict[str, list[float]]]:
        return list(getattr(self._b, "published_eef_commands", []))

    @property
    def published_gripper_commands(self) -> list[dict[str, list[float]]]:
        return list(getattr(self._b, "published_gripper_commands", []))


@dataclass(frozen=True)
class _TopicSnapshot:
    parsed: dict[str, Any]
    recv_mono_ns: int
    source_ts_s: float | None
    seq: int


class Ros2RobotBackend:
    """AutoLife 310 ROS 2 收发后端；``allow_publish=False`` 时严禁创建任何运动 publisher。"""

    feedback_depth = 10

    def __init__(
        self,
        *,
        node_id: str | None = None,
        allow_publish: bool = False,
        gripper_mapper: AutolifeGripperRangeMapper
        | UnifiedGripperMapper
        | None = DEFAULT_AUTOLIFE_GRIPPER_MAPPER,
        max_sync_skew_s: float = 0.2,
        obs_max_age_s: float = 1.0,
        require_source_timestamps: bool | None = None,
        auto_connect: bool = False,
        node_name: str = "robot_safety_motion_bridge",
    ) -> None:
        as_strict_bool(allow_publish, "allow_publish")
        self._node_id = resolve_node_id(node_id)
        self._topics = build_topic_names(self._node_id)
        self._allow_publish = allow_publish
        self._gripper_mapper: AutolifeGripperRangeMapper = resolve_autolife_gripper_mapper(gripper_mapper)
        self._max_skew = as_finite_float(max_sync_skew_s, "max_sync_skew_s")
        self._max_age = as_finite_float(obs_max_age_s, "obs_max_age_s")
        self._req_src_ts = (
            allow_publish
            if require_source_timestamps is None
            else as_strict_bool(require_source_timestamps, "require_source_timestamps")
        )
        self._node_name = node_name
        self._lock = threading.RLock()
        self._rclpy: Any = None
        self._str_cls: Any = None
        self._ctx: Any = None
        self._exec: Any = None
        self._node: Any = None
        self._pub_eef: Any = None
        self._pub_grip: Any = None
        self._owns_ctx = False
        self._connected = False
        self._closed = False
        self._seq = 0
        self._c_eef = 0
        self._c_jnt = 0
        self._min_mono_minus_src_s: float | None = None
        self._last_eef_src_ts: float | None = None
        self._last_jnt_src_ts: float | None = None
        self._c_eef_src_ts: float | None = None
        self._c_jnt_src_ts: float | None = None
        self._latest_eef: _TopicSnapshot | None = None
        self._latest_jnt: _TopicSnapshot | None = None
        self._eef_err: str | None = None
        self._jnt_err: str | None = None
        if auto_connect:
            self.connect()

    @property
    def is_mock(self) -> bool:
        return False

    @property
    def node_id(self) -> str:
        return self._node_id

    @property
    def topics(self) -> dict[str, str]:
        return dict(self._topics)

    @property
    def is_read_only(self) -> bool:
        return not self._allow_publish

    @property
    def gripper_mapper(self) -> AutolifeGripperRangeMapper:
        return self._gripper_mapper

    @property
    def require_source_timestamps(self) -> bool:
        return self._req_src_ts

    @property
    def has_publishers(self) -> bool:
        return (self._pub_eef is not None) or (self._pub_grip is not None)

    def connect(self) -> None:
        with self._lock:
            if self._connected or self._closed:
                return
            import sys

            if "rclpy" not in sys.modules:
                try:
                    # 预加载 ssl 规避部分机载环境中 rclpy C 扩展的 OpenSSL 初始化顺序冲突
                    import ssl  # noqa: F401
                except ImportError:
                    pass
            import rclpy  # type: ignore[import-not-found]
            from std_msgs.msg import String  # type: ignore[import-not-found]

            self._rclpy, self._str_cls = rclpy, String
            try:
                ctx_cls = getattr(rclpy, "Context", None)
                exec_cls = getattr(getattr(rclpy, "executors", None), "SingleThreadedExecutor", None)
                if ctx_cls is not None and exec_cls is not None:
                    self._ctx = ctx_cls()
                    self._ctx.init()
                    self._owns_ctx = True
                    self._node = rclpy.create_node(self._node_name, context=self._ctx)
                    self._exec = exec_cls(context=self._ctx)
                    self._exec.add_node(self._node)
                else:
                    if not rclpy.ok():
                        rclpy.init()
                    self._node = rclpy.create_node(self._node_name)
                self._node.create_subscription(
                    String, self._topics["eef_current"], lambda m: self._on_msg(m, True), self.feedback_depth
                )
                self._node.create_subscription(
                    String, self._topics["joints_status"], lambda m: self._on_msg(m, False), self.feedback_depth
                )
                if self._allow_publish:
                    self._pub_eef = self._node.create_publisher(String, self._topics["eef_move"], 10)
                    self._pub_grip = self._node.create_publisher(String, self._topics["gripper_target"], 10)
                    get_sc = getattr(self._pub_eef, "get_subscription_count", None)
                    if callable(get_sc):
                        t_end = time.monotonic() + 1.0
                        while time.monotonic() < t_end and int(get_sc()) < 1:
                            self._spin_once(0.02)
                self._connected = True
            except Exception:
                self.close()
                raise

    def _set_err_locked(self, is_eef: bool, err_msg: str) -> None:
        if is_eef:
            self._latest_eef, self._eef_err = None, err_msg
        else:
            self._latest_jnt, self._jnt_err = None, err_msg

    def _on_msg(self, msg: Any, is_eef: bool) -> None:
        mono_ns, wall_s = time.monotonic_ns(), time.time()
        try:
            raw = json.loads(msg.data)
            parsed = (
                parse_eef_pose_payload(raw)
                if is_eef
                else parse_joints_status_payload(raw, gripper_mapper=self._gripper_mapper)
            )
            src_ts = parsed["source_eef_ts_s" if is_eef else "source_joints_ts_s"]
            if src_ts is not None and abs(src_ts - wall_s) > 60.0:
                raise ValueError(f"Abnormal clock offset vs wall clock: {src_ts - wall_s:.3f}s")
        except Exception as exc:
            with self._lock:
                self._set_err_locked(is_eef, str(exc))
            return
        with self._lock:
            if src_ts is not None:
                prev_src = self._last_eef_src_ts if is_eef else self._last_jnt_src_ts
                if prev_src is not None and src_ts < prev_src - 1e-9:
                    self._set_err_locked(
                        is_eef, f"Regressing source timestamp ({src_ts:.6f} < {prev_src:.6f})"
                    )
                    return
                if prev_src is not None and self._req_src_ts and src_ts <= prev_src + 1e-12:
                    self._set_err_locked(
                        is_eef, f"Repeated non-advancing source timestamp ({src_ts:.6f})"
                    )
                    return
                offset_s = (mono_ns / 1e9) - src_ts
                if self._min_mono_minus_src_s is None:
                    self._min_mono_minus_src_s = offset_s
                elif (self._min_mono_minus_src_s - offset_s) > max(self._max_age * 0.5, 0.25):
                    self._set_err_locked(
                        is_eef, f"Future timestamp jump {(self._min_mono_minus_src_s - offset_s):.3f}s"
                    )
                    return
                elif offset_s < self._min_mono_minus_src_s and (self._min_mono_minus_src_s - offset_s) <= 0.02:
                    self._min_mono_minus_src_s = offset_s
                if is_eef:
                    self._last_eef_src_ts = src_ts
                else:
                    self._last_jnt_src_ts = src_ts
            self._seq += 1
            snap = _TopicSnapshot(parsed, mono_ns, src_ts, self._seq)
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
        with self._lock:
            return (
                None
                if self._min_mono_minus_src_s is None
                else (mono_ns / 1e9) - self._min_mono_minus_src_s
            )

    def reset_buffers(self) -> None:
        with self._lock:
            self._latest_eef = self._latest_jnt = None
            self._eef_err = self._jnt_err = None
            self._last_eef_src_ts = self._last_jnt_src_ts = None
            self._c_eef_src_ts = self._c_jnt_src_ts = None
            self._c_eef = self._c_jnt = self._seq

    def read_observation(
        self,
        timeout_s: float = 1.0,
        *,
        min_recv_mono_ns: int | None = None,
        min_source_ts_s: float | None = None,
    ) -> RobotObservation:
        if not self._connected:
            raise ObservationReadError("Ros2RobotBackend is not connected.", kind="not_connected")
        deadline = time.monotonic() + max(0.0, as_finite_float(timeout_s, "timeout_s"))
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
                            raise ObservationReadError(
                                "Writable ROS mode requires source timestamps.",
                                kind="missing_timestamp",
                            )
                        src_ok = True
                        if eef.source_ts_s is not None and jnt.source_ts_s is not None:
                            if abs(eef.source_ts_s - jnt.source_ts_s) > self._max_skew:
                                raise ObservationReadError(
                                    "EEF/joints sync skew exceeded.",
                                    kind="sync_skew",
                                )
                            min_s = min(eef.source_ts_s, jnt.source_ts_s)
                            now_mono_s = time.monotonic_ns() / 1e9
                            base_off = (
                                self._min_mono_minus_src_s
                                if self._min_mono_minus_src_s is not None
                                else (now_mono_s - min_s)
                            )
                            if min_source_ts_s is not None and min_s <= min_source_ts_s:
                                src_ok = False
                            elif self._req_src_ts and (
                                (self._c_eef_src_ts is not None and eef.source_ts_s <= self._c_eef_src_ts + 1e-12)
                                or (self._c_jnt_src_ts is not None and jnt.source_ts_s <= self._c_jnt_src_ts + 1e-12)
                            ):
                                src_ok = False
                            elif ((now_mono_s - min_s) - base_off) > self._max_age:
                                raise ObservationReadError(
                                    "ROS observation source age exceeded.",
                                    kind="stale",
                                )
                        elif min_source_ts_s is not None:
                            src_ok = False
                        if src_ok:
                            now_mono_ns = time.monotonic_ns()
                            if (now_mono_ns - min_r) / 1e9 > self._max_age:
                                raise ObservationReadError(
                                    "ROS observation recv age exceeded.",
                                    kind="stale",
                                )
                            self._c_eef, self._c_jnt = eef.seq, jnt.seq
                            if eef.source_ts_s is not None:
                                self._c_eef_src_ts = eef.source_ts_s
                            if jnt.source_ts_s is not None:
                                self._c_jnt_src_ts = jnt.source_ts_s
                            return _observation_from_parsed(
                                eef.parsed,
                                jnt.parsed,
                                recv_monotonic_ns=min_r,
                                wall_ns=time.time_ns() - max(0, now_mono_ns - min_r),
                            )
            if time.monotonic() >= deadline:
                raise ObservationReadError(
                    f"ROS read failed: {err or 'timeout waiting for fresh EEF+joints'}",
                    kind="parse_error" if err else "timeout",
                )

    def _publish_string(self, publisher: Any, data: str, before_publish: Callable[[], None] | None) -> None:
        msg = self._str_cls()
        msg.data = data
        if before_publish is not None:
            before_publish()
        publisher.publish(msg)

    def publish_eef_pose(
        self, payload: Mapping[str, Any], *, before_publish: Callable[[], None] | None = None
    ) -> None:
        if not self._allow_publish or self._pub_eef is None:
            raise PermissionError(
                "Ros2RobotBackend is read-only (DRY_RUN); EEF publish is forbidden."
            )
        data = json.dumps(validate_eef_command_payload(payload), allow_nan=False)
        self._publish_string(self._pub_eef, data, before_publish)

    def publish_gripper(
        self, payload: Mapping[str, Any], *, before_publish: Callable[[], None] | None = None
    ) -> None:
        if not self._allow_publish or self._pub_grip is None:
            raise PermissionError(
                "Ros2RobotBackend is read-only (DRY_RUN); gripper publish is forbidden."
            )
        data = json.dumps(
            validate_gripper_command_payload(payload, gripper_mapper=self._gripper_mapper),
            allow_nan=False,
        )
        self._publish_string(self._pub_grip, data, before_publish)

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed, self._connected = True, False
            self._pub_eef = self._pub_grip = None
            for fn in (
                lambda: self._exec.remove_node(self._node) if (self._exec and self._node) else None,
                lambda: self._exec.shutdown() if self._exec else None,
                lambda: self._node.destroy_node() if self._node else None,
                lambda: (
                    self._ctx.try_shutdown()
                    if hasattr(self._ctx, "try_shutdown")
                    else self._ctx.shutdown()
                )
                if (self._owns_ctx and self._ctx)
                else None,
            ):
                try:
                    fn()
                except Exception:
                    pass
            self._exec = self._node = self._ctx = None


__all__ = [
    "ReadOnlyBackendView",
    "RobotBackend",
    "Ros2RobotBackend",
    "build_topic_names",
    "combine_feedback_to_observation",
    "make_default_safe_observation",
    "parse_eef_pose_payload",
    "parse_joints_status_payload",
    "resolve_node_id",
]
