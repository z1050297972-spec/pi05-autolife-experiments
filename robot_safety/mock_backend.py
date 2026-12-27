"""确定性离线 Mock 机器人后端（零 ROS 2 依赖）。"""

from __future__ import annotations

import threading
import time
from typing import Any, Callable, Mapping

import numpy as np

from embodiment_specs import VALID_ARM_SIDES
from gripper_mapping import (
    AutolifeGripperRangeMapper,
    DEFAULT_AUTOLIFE_GRIPPER_MAPPER,
    UnifiedGripperMapper,
)
from se3_math.quaternion import quat_slerp_xyzw
from se3_math.validators import as_finite_float, as_strict_bool

from robot_safety.payload_validators import (
    resolve_autolife_gripper_mapper,
    validate_eef_command_payload,
    validate_gripper_command_payload,
)
from robot_safety.ros2_parsers import make_default_safe_observation
from robot_safety.safety_types import ObservationReadError, RobotObservation


class MockRobotBackend:
    """支持 ``read_only`` 隔离、跟踪滞后 ``tracking_alpha``、四元数翻号、噪声与一次性故障注入的仿真后端。"""

    def __init__(
        self,
        initial_obs: RobotObservation | None = None,
        *,
        read_only: bool = False,
        tracking_alpha: float = 1.0,
        gripper_mapper: AutolifeGripperRangeMapper
        | UnifiedGripperMapper
        | None = DEFAULT_AUTOLIFE_GRIPPER_MAPPER,
        wall_ns_fn: Callable[[], int] | None = None,
        monotonic_ns_fn: Callable[[], int] | None = None,
        inject_feedback_quat_flip: bool = False,
        feedback_noise_std_m: float = 0.0,
        rng_seed: int = 0,
    ) -> None:
        as_strict_bool(read_only, "read_only")
        as_strict_bool(inject_feedback_quat_flip, "inject_feedback_quat_flip")
        alpha = as_finite_float(tracking_alpha, "tracking_alpha")
        noise = as_finite_float(feedback_noise_std_m, "feedback_noise_std_m")
        if not (0.0 < alpha <= 1.0) or noise < 0.0:
            raise ValueError(f"Invalid MockRobotBackend params: alpha={alpha}, noise={noise}")
        self._read_only = read_only
        self._alpha = alpha
        self._gripper_mapper: AutolifeGripperRangeMapper = resolve_autolife_gripper_mapper(gripper_mapper)
        self._wall_fn = wall_ns_fn or time.time_ns
        self._mono_fn = monotonic_ns_fn or time.monotonic_ns
        self._flip = inject_feedback_quat_flip
        self._noise = noise
        self._rng = np.random.default_rng(rng_seed)
        self._lock = threading.RLock()
        self._obs = (
            make_default_safe_observation(
                ts_ns=self._wall_fn(),
                recv_monotonic_ns=self._mono_fn(),
            )
            if initial_obs is None
            else initial_obs.copy()
        )
        self._read_count = 0
        self._stale_s: float | None = None
        self._closed = False
        self._fail_read: Exception | None = None
        self._fail_eef: Exception | None = None
        self._fail_grip: Exception | None = None
        self._pub_eef: list[dict[str, list[float]]] = []
        self._pub_grip: list[dict[str, list[float]]] = []

    @property
    def is_mock(self) -> bool:
        return True

    @property
    def gripper_mapper(self) -> AutolifeGripperRangeMapper:
        return self._gripper_mapper

    @property
    def is_read_only(self) -> bool:
        return self._read_only

    @property
    def read_count(self) -> int:
        return self._read_count

    @property
    def published_eef_commands(self) -> list[dict[str, list[float]]]:
        return [dict(c) for c in self._pub_eef]

    @property
    def published_gripper_commands(self) -> list[dict[str, list[float]]]:
        return [dict(c) for c in self._pub_grip]

    def set_state(self, obs: RobotObservation) -> None:
        with self._lock:
            self._obs = obs.copy()

    def set_stale_age(self, age_s: float | None) -> None:
        with self._lock:
            self._stale_s = None if age_s is None else as_finite_float(age_s, "age_s")

    def inject_read_error(self, exc: Exception | None) -> None:
        with self._lock:
            self._fail_read = exc

    def inject_publish_error(
        self,
        *,
        eef_exc: Exception | None = None,
        gripper_exc: Exception | None = None,
    ) -> None:
        with self._lock:
            self._fail_eef, self._fail_grip = eef_exc, gripper_exc

    def read_observation(self, timeout_s: float = 1.0) -> RobotObservation:
        _ = timeout_s
        with self._lock:
            if self._closed:
                raise ObservationReadError("MockRobotBackend is closed.", kind="closed")
            if self._fail_read is not None:
                exc, self._fail_read = self._fail_read, None
                raise exc
            self._read_count += 1
            out = self._obs.copy()
            age_ns = int(round(self._stale_s * 1e9)) if self._stale_s is not None else 0
            out.ts_ns = int(self._wall_fn()) - age_ns
            out.recv_monotonic_ns = int(self._mono_fn()) - age_ns
            if out.source_eef_ts_s is not None:
                out.source_eef_ts_s = out.ts_ns / 1e9
            if out.source_joints_ts_s is not None:
                out.source_joints_ts_s = out.ts_ns / 1e9
            if self._noise > 0.0:
                out.left_pos = out.left_pos + self._rng.normal(0.0, self._noise, size=3)
                out.right_pos = out.right_pos + self._rng.normal(0.0, self._noise, size=3)
            if self._flip and (self._read_count % 2 == 0):
                out.left_quat_xyzw = -out.left_quat_xyzw
                out.right_quat_xyzw = -out.right_quat_xyzw
            return out

    def publish_eef_pose(self, payload: Mapping[str, Any]) -> None:
        if self._read_only:
            raise PermissionError(
                "MockRobotBackend is read_only (DRY_RUN); publish_eef_pose is forbidden."
            )
        valid = validate_eef_command_payload(payload)
        with self._lock:
            if self._closed:
                raise RuntimeError("MockRobotBackend is closed.")
            if self._fail_eef is not None:
                exc, self._fail_eef = self._fail_eef, None
                raise exc
            self._pub_eef.append(valid)
            a = self._alpha
            for s in VALID_ARM_SIDES:
                setattr(
                    self._obs,
                    f"{s}_pos",
                    (1.0 - a) * getattr(self._obs, f"{s}_pos")
                    + a * np.asarray(valid[f"pos_{s}_in_robot"]),
                )
                setattr(
                    self._obs,
                    f"{s}_quat_xyzw",
                    quat_slerp_xyzw(
                        getattr(self._obs, f"{s}_quat_xyzw"),
                        np.asarray(valid[f"quat_{s}_in_robot"]),
                        a,
                    ),
                )

    def publish_gripper(self, payload: Mapping[str, Any]) -> None:
        if self._read_only:
            raise PermissionError(
                "MockRobotBackend is read_only (DRY_RUN); publish_gripper is forbidden."
            )
        valid = validate_gripper_command_payload(payload, gripper_mapper=self._gripper_mapper)
        with self._lock:
            if self._closed:
                raise RuntimeError("MockRobotBackend is closed.")
            if self._fail_grip is not None:
                exc, self._fail_grip = self._fail_grip, None
                raise exc
            self._pub_grip.append(valid)
            a = self._alpha
            for s in VALID_ARM_SIDES:
                k = f"{s}_gripper_target_joints_position"
                if k in valid:
                    g = self._gripper_mapper.motor_deg_to_01(valid[k][0])
                    setattr(
                        self._obs,
                        f"{s}_gripper_01",
                        (1.0 - a) * getattr(self._obs, f"{s}_gripper_01") + a * g,
                    )

    def close(self) -> None:
        with self._lock:
            self._closed = True


__all__ = ["MockRobotBackend"]
