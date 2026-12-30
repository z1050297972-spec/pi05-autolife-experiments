"""AutoLife 310 三级门禁安全运动执行器 ``SafeMotionExecutor``。"""

from __future__ import annotations

from dataclasses import replace
import threading
import time
from typing import Any, Callable, Mapping

import numpy as np

from embodiment_specs import ArmSide, VALID_ARM_SIDES
from gripper_mapping import AutolifeGripperRangeMapper, UnifiedGripperMapper
from policy_contract import EXPECTED_ACTION_SEMANTICS
from se3_math.quaternion import quat_geodesic_angle_deg, quat_mul_xyzw
from se3_math.validators import (
    as_finite_float,
    as_finite_int,
    as_finite_vec,
    as_positive_int,
    as_real_numeric_array,
)

from robot_safety.action_adapters import (
    ActionAdapter,
    CanonicalEStar20DAdapter,
    _apply_coupled_diagnostics,
    create_default_adapters,
    format_step_confirm_prompt,
)
from robot_safety.mock_backend import MockRobotBackend
from robot_safety.payload_validators import resolve_autolife_gripper_mapper
from robot_safety.ros2_backend import ReadOnlyBackendView, RobotBackend, Ros2RobotBackend
from robot_safety.safety_guard import ReadOnlyGuardView, SafetyGuard
from robot_safety.substeps import plan_substeps
from robot_safety.safety_types import (
    ActionChunkInput,
    ActionSemantics,
    ArmBubbleConstraint,
    ChunkExecutionReport,
    ExecutionMode,
    HARD_MAX_HZ,
    HARD_MIN_HZ,
    ObservationReadError,
    PublishAbortedError,
    RobotObservation,
    SafeStepResult,
    SafetyConfig,
    VALID_ACTION_SEMANTICS,
)

_MIN_HARD_PERIOD_NS: int = int(round((1.0 / HARD_MAX_HZ) * 1e9))


class SafeMotionExecutor:
    """封装实时观测校验、三级执行门禁、人工确认复核与双阶段原子发布的安全运动执行器。"""

    def __init__(
        self,
        config: SafetyConfig,
        backend: RobotBackend | None = None,
        *,
        adapters: Mapping[ActionSemantics, ActionAdapter] | None = None,
        gripper_mapper: AutolifeGripperRangeMapper | UnifiedGripperMapper | None = None,
        confirm_fn: Callable[[str], bool] | None = None,
        monotonic_ns_fn: Callable[[], int] | None = None,
        wall_ns_fn: Callable[[], int] | None = None,
        sleep_fn: Callable[[float], None] | None = None,
    ) -> None:
        if not isinstance(config, SafetyConfig):
            raise TypeError(f"config must be SafetyConfig, got {type(config).__name__}")
        if isinstance(backend, Ros2RobotBackend):
            if config.mode == ExecutionMode.DRY_RUN and not backend.is_read_only:
                raise ValueError("DRY_RUN forbids writable Ros2RobotBackend.")
            if monotonic_ns_fn or wall_ns_fn or sleep_fn:
                raise ValueError("Custom clock/sleep overrides forbidden with Ros2RobotBackend.")

        bgm_raw = None if backend is None else getattr(backend, "gripper_mapper", None)
        bgm = None if bgm_raw is None else resolve_autolife_gripper_mapper(bgm_raw)
        gm_arg = None if gripper_mapper is None else resolve_autolife_gripper_mapper(gripper_mapper)
        if bgm is not None and gm_arg is not None and gm_arg.knots_deg_m != bgm.knots_deg_m:
            raise ValueError("Gripper calibration knots mismatch between executor and backend.")
        gm = bgm if bgm is not None else resolve_autolife_gripper_mapper(gm_arg)

        self._config = config
        self._gripper_mapper: AutolifeGripperRangeMapper = gm
        adps = create_default_adapters()
        for sem, adp in (adapters or {}).items():
            self._validate_adapter(sem, adp)
            adps[sem] = adp

        self._confirm_fn = confirm_fn
        self._adapters = adps
        self._dynamic_e_bound = False
        self._mono_fn = monotonic_ns_fn or time.monotonic_ns
        self._wall_fn = wall_ns_fn or time.time_ns
        self._sleep_fn = sleep_fn or time.sleep
        self._txn_lock = threading.RLock()
        self._next_step_ns: int | None = None
        self._last_pub_ns: int | None = None
        self._closed = False

        if backend is None:
            self._backend: RobotBackend = MockRobotBackend(
                read_only=(config.mode == ExecutionMode.DRY_RUN),
                gripper_mapper=gm,
                wall_ns_fn=self._wall_fn,
                monotonic_ns_fn=self._mono_fn,
            )
            self._owns_backend = True
        else:
            self._backend = backend
            self._owns_backend = False

        self._guard = SafetyGuard(
            config,
            gripper_mapper=gm,
            monotonic_ns_fn=self._mono_fn,
            wall_ns_fn=self._wall_fn,
        )
        self._guard_view = ReadOnlyGuardView(self._guard)
        self._backend_view = ReadOnlyBackendView(self._backend)

    def _validate_adapter(self, sem: Any, adp: Any) -> None:
        if (
            sem not in VALID_ACTION_SEMANTICS
            or not isinstance(adp, ActionAdapter)
            or getattr(adp, "semantics", None) != sem
        ):
            raise ValueError(f"Invalid adapter {adp!r} for semantics {sem!r}.")
        if self._config.dynamic_e and sem == EXPECTED_ACTION_SEMANTICS:
            if not isinstance(adp, CanonicalEStar20DAdapter):
                raise ValueError("Dynamic E requires CanonicalEStar20DAdapter.")
            if adp.gripper_mapper.knots_deg_m != self._gripper_mapper.knots_deg_m:
                raise ValueError("Gripper calibration knots mismatch between executor and dynamic E adapter.")

    @classmethod
    def from_mock(
        cls,
        config: SafetyConfig | None = None,
        *,
        initial_obs: RobotObservation | None = None,
        tracking_alpha: float = 1.0,
        gripper_mapper: AutolifeGripperRangeMapper | UnifiedGripperMapper | None = None,
        confirm_fn: Callable[[str], bool] | None = None,
        adapters: Mapping[ActionSemantics, ActionAdapter] | None = None,
    ) -> SafeMotionExecutor:
        cfg = config or SafetyConfig()
        gm = resolve_autolife_gripper_mapper(gripper_mapper)
        b = MockRobotBackend(
            initial_obs=initial_obs,
            read_only=(cfg.mode == ExecutionMode.DRY_RUN),
            tracking_alpha=tracking_alpha,
            gripper_mapper=gm,
        )
        ex = cls(cfg, backend=b, adapters=adapters, gripper_mapper=gm, confirm_fn=confirm_fn)
        ex._owns_backend = True
        return ex

    @classmethod
    def from_ros2(
        cls,
        config: SafetyConfig,
        *,
        node_id: str | None = None,
        gripper_mapper: AutolifeGripperRangeMapper | UnifiedGripperMapper | None = None,
        confirm_fn: Callable[[str], bool] | None = None,
        adapters: Mapping[ActionSemantics, ActionAdapter] | None = None,
    ) -> SafeMotionExecutor:
        allow_pub = config.mode != ExecutionMode.DRY_RUN
        gm = resolve_autolife_gripper_mapper(gripper_mapper)
        b = Ros2RobotBackend(
            node_id=node_id,
            allow_publish=allow_pub,
            gripper_mapper=gm,
            max_sync_skew_s=config.max_sync_skew_s,
            obs_max_age_s=config.obs_max_age_s,
            require_source_timestamps=allow_pub,
        )
        try:
            b.connect()
            ex = cls(config, backend=b, adapters=adapters, gripper_mapper=gm, confirm_fn=confirm_fn)
            ex._owns_backend = True
            return ex
        except BaseException:
            b.close()
            raise

    @property
    def config(self) -> SafetyConfig:
        return self._config

    @property
    def gripper_mapper(self) -> AutolifeGripperRangeMapper:
        return self._gripper_mapper

    def _canonical_tool_transforms(self) -> dict[ArmSide, np.ndarray]:
        tools = self._collect_tip_transforms()
        if tools is None or set(tools) != set(VALID_ARM_SIDES):
            raise ValueError("Both calibrated tool transforms are required.")
        return tools

    def bind_dynamic_e_transforms(self) -> dict[ArmSide, np.ndarray]:
        """首帧取样时固定本次会话外参，避免在途动作和 RTC 前缀跨标定执行。"""
        with self._txn_lock:
            if not self._config.dynamic_e:
                raise ValueError("Dynamic E is disabled.")
            tools = self._canonical_tool_transforms()
            self._dynamic_e_bound = True
            return tools

    @property
    def gripper_command_bounds_m(self) -> tuple[float, float]:
        gm = self._gripper_mapper
        lo, hi = gm.command_bounds_01
        return gm.gripper_01_to_opening_m(lo), gm.gripper_01_to_opening_m(hi)

    @property
    def guard(self) -> ReadOnlyGuardView:
        return self._guard_view

    @property
    def backend(self) -> ReadOnlyBackendView:
        return self._backend_view

    @property
    def is_estopped(self) -> bool:
        return self._guard.is_estopped

    @property
    def estop_reason(self) -> str | None:
        return self._guard.estop_reason

    def trigger_estop(self, reason: str) -> None:
        self._guard.trigger_estop(reason)

    def request_estop_from_signal(self, reason: str) -> None:
        self._guard.request_estop_from_signal(reason)

    def reset_estop(self, *, operator_ack: str, reason: str = "") -> None:
        self._guard.reset_estop(operator_ack=operator_ack, reason=reason)
        self._next_step_ns = None
        if isinstance(self._backend, Ros2RobotBackend):
            self._backend.reset_buffers()

    def register_adapter(self, semantics: ActionSemantics, adapter: ActionAdapter) -> None:
        with self._txn_lock:
            if self._dynamic_e_bound and semantics == EXPECTED_ACTION_SEMANTICS:
                raise RuntimeError("Dynamic E calibration is already bound to the inference session.")
            self._validate_adapter(semantics, adapter)
            self._adapters[semantics] = adapter

    def _action_adapter(self, semantics: ActionSemantics) -> ActionAdapter:
        if self._config.dynamic_e and semantics != EXPECTED_ACTION_SEMANTICS:
            raise ValueError(f"Dynamic E requires {EXPECTED_ACTION_SEMANTICS}.")
        if semantics not in self._adapters:
            raise ValueError(f"Unsupported action_semantics: {semantics!r}")
        return self._adapters[semantics]

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._guard.close()
        if self._owns_backend:
            self._backend.close()

    def __enter__(self) -> SafeMotionExecutor:
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

    def _read_live_obs(
        self,
        timeout_s: float = 1.0,
        *,
        min_recv_mono_ns: int | None = None,
        min_source_ts_s: float | None = None,
        check_stall: bool = False,
    ) -> RobotObservation:
        try:
            if isinstance(self._backend, Ros2RobotBackend):
                raw = self._backend.read_observation(
                    timeout_s=timeout_s,
                    min_recv_mono_ns=min_recv_mono_ns,
                    min_source_ts_s=min_source_ts_s,
                )
            else:
                raw = self._backend.read_observation(timeout_s=timeout_s)
        except Exception as exc:
            self._guard.record_live_read_failure(str(exc))
            raise ObservationReadError(f"Failed to read observation: {exc}", kind="read_error") from exc
        obs = self._guard.validate_observation(raw, check_freshness=True, track_live_staleness=True)
        if self._config.mode != ExecutionMode.DRY_RUN and not self._guard.is_estopped:
            if self._config.enable_runtime_kinematic_fuses:
                for side in self._config.active_arms:
                    if obs.get_arm_joints_deg(side) is None:
                        self._guard.record_live_read_failure(f"Missing 7-DOF joints for {side!r}")
                        raise ObservationReadError(
                            f"Missing 7-DOF joints for active {side!r} arm.",
                            kind="missing_joints",
                        )
            self._guard.lock_inactive_anchors(obs, force=False)
            for err in (
                self._guard.check_inactive_drift(obs),
                self._guard.check_runtime_kinematic_fuses(obs, check_tracking_stall=check_stall),
            ):
                if err is not None:
                    raise RuntimeError(f"E-Stop latched: {err}")
        return obs

    def read_observation(self, timeout_s: float = 1.0) -> RobotObservation:
        return self._read_live_obs(timeout_s=timeout_s, check_stall=False).copy()

    def _default_cli_confirm(self, prompt: str) -> bool:
        print(prompt, flush=True)
        try:
            ans = input("Execute step? [Enter/y=yes, n=abort, q/e=E-STOP]: ").strip().lower()
        except (KeyboardInterrupt, EOFError):
            self._guard.trigger_estop("Operator interrupted STEP_CONFIRM")
            return False
        if ans in ("q", "quit", "e", "estop"):
            self._guard.trigger_estop(f"Operator E-Stop ({ans!r})")
            return False
        return ans in ("", "y", "yes")

    def _sleep_until(self, duration_s: float, epoch: int) -> bool:
        if duration_s <= 0.0:
            return not self._guard.is_estopped and self._guard.epoch == epoch
        tgt = int(self._mono_fn()) + int(round(duration_s * 1e9))
        while True:
            if self._guard.is_estopped or self._guard.epoch != epoch or self._closed:
                return False
            if self._config.mode == ExecutionMode.CLOSED_LOOP_SAFE and not self._guard.check_watchdog():
                return False
            rem = (tgt - int(self._mono_fn())) / 1e9
            if rem <= 0.0:
                return True
            self._sleep_fn(min(rem, 0.02))

    def _build_targets(
        self,
        obs: RobotObservation,
        *,
        target_poses: Any,
        delta_poses: Any,
        target_grippers_01: Any,
        raw_action: Any,
        action_semantics: Any,
        anchor_obs: Any,
        test_scale_m: float,
        test_rot_scale_deg: float | None,
        step_index: int,
        hz: float | None,
        adaptive_substeps: bool,
    ) -> tuple[dict[ArmSide, tuple[np.ndarray, np.ndarray, float | None]], Any, Any, Any]:
        if sum(x is not None for x in (target_poses, delta_poses, raw_action)) != 1:
            raise ValueError("Specify exactly one of target_poses, delta_poses, or raw_action.")
        if target_poses is not None or delta_poses is not None:
            src = target_poses if target_poses is not None else delta_poses
            desired: dict[ArmSide, tuple[np.ndarray, np.ndarray, float | None]] = {}
            for s in self._config.active_arms:
                if s not in src:
                    raise ValueError(f"Missing pose for active {s!r} arm.")
                v0, v1 = src[s][0], src[s][1]
                g = None if target_grippers_01 is None else target_grippers_01.get(s)
                if target_poses is not None:
                    desired[s] = (np.asarray(v0, dtype=np.float64), np.asarray(v1, dtype=np.float64), g)
                else:
                    cp, cq = obs.get_arm_pose(s)
                    desired[s] = (cp + as_finite_vec(v0, 3, "delta_pos"), quat_mul_xyzw(v1, cq), g)
            return desired, None, None, None

        adp = self._action_adapter(action_semantics)
        anc_ro = (obs if anchor_obs is None else anchor_obs).copy(read_only=True)
        cur_ro = obs.copy(read_only=True)
        diags = bubbles = sess_anc = None
        if isinstance(adp, CanonicalEStar20DAdapter):
            raw_des, diags = adp.decode_step_with_diagnostics(
                raw_action,
                anchor_obs=anc_ro,
                current_obs=cur_ro,
                active_arms=self._config.active_arms,
                config=self._config,
                prev_cmd_poses=self._guard.get_last_cmd_poses(),
                prev_cmd_grippers=self._guard.get_last_cmd_grippers(),
                adaptive_substeps=adaptive_substeps,
                hz=hz,
            )
            # 20D 表示标定开度。先确定可达目标，再由安全层检查变化率和上一拍指令。
            raw_des = {
                side: (p, q, None if g is None else self._gripper_mapper.command_target_01(g))
                for side, (p, q, g) in raw_des.items()
            }
        else:
            raw_des = adp.decode_step(
                raw_action,
                anchor_obs=anc_ro,
                current_obs=cur_ro,
                active_arms=self._config.active_arms,
                config=self._config,
                test_scale_m=test_scale_m,
                test_rot_scale_deg=test_rot_scale_deg,
                step_index=step_index,
            )
        if action_semantics == "base_uncalibrated_test":
            sess_anc = self._guard.get_session_base_anchors(
                obs if self._config.mode != ExecutionMode.DRY_RUN else anc_ro
            )
            dg = self._config.base_test_gripper_max_delta_01
            assert self._config.base_test_session_max_rot_deg is not None
            bubbles = {
                s: ArmBubbleConstraint(
                    sp,
                    sq,
                    min(self._config.base_test_session_max_drift_m, max(test_scale_m, 1e-6)),
                    float(self._config.base_test_session_max_rot_deg),
                    (max(0.0, sg - dg), min(1.0, sg + dg))
                    if self._config.base_test_allow_gripper_motion
                    else (sg, sg),
                )
                for s, (sp, sq, sg) in sess_anc.items()
            }
        return {s: (p, q, g) for s, (p, q, g) in raw_des.items()}, diags, bubbles, sess_anc

    def _collect_tip_transforms(self, *, pad_centers: bool = False) -> dict[ArmSide, np.ndarray] | None:
        canon_adp = self._adapters.get(EXPECTED_ACTION_SEMANTICS)  # type: ignore[arg-type]
        if not isinstance(canon_adp, CanonicalEStar20DAdapter):
            return None
        tips: dict[ArmSide, np.ndarray] = {}
        for side in VALID_ARM_SIDES:
            try:
                tips[side] = (canon_adp.get_T_robot_from_pad_center(side) if pad_centers
                              else canon_adp.get_T_robot_from_e_star(side))
            except NotImplementedError:
                pass
        return tips or None

    def validate_and_step(
        self,
        current_obs: RobotObservation,
        *,
        target_poses: Mapping[ArmSide, tuple[np.ndarray, np.ndarray]] | None = None,
        delta_poses: Mapping[ArmSide, tuple[np.ndarray, np.ndarray]] | None = None,
        target_grippers_01: Mapping[ArmSide, float] | None = None,
        raw_action: np.ndarray | None = None,
        action_semantics: ActionSemantics | None = None,
        anchor_obs: RobotObservation | None = None,
        test_scale_m: float = 0.01,
        test_rot_scale_deg: float | None = None,
        step_index: int = 0,
        confirm_fn: Callable[[str], bool] | None = None,
        obs_timeout_s: float = 1.0,
        publish_permit: Callable[[RobotObservation], bool] | None = None,
        command_deadline_mono_ns: int | None = None,
        feedback_deadline_mono_ns: int | None = None,
    ) -> SafeStepResult:
        entry_epoch = self._guard.epoch
        with self._txn_lock:
            return self._step_locked(
                current_obs,
                entry_epoch,
                target_poses,
                delta_poses,
                target_grippers_01,
                raw_action,
                action_semantics,
                anchor_obs,
                test_scale_m,
                test_rot_scale_deg,
                step_index,
                confirm_fn,
                obs_timeout_s,
                True,
                publish_permit=publish_permit,
                command_deadline_mono_ns=command_deadline_mono_ns,
                feedback_deadline_mono_ns=feedback_deadline_mono_ns,
            )

    def _step_locked(
        self,
        current_obs: RobotObservation,
        entry_epoch: int,
        target_poses: Any,
        delta_poses: Any,
        target_grippers_01: Any,
        raw_action: Any,
        action_semantics: Any,
        anchor_obs: Any,
        test_scale_m: float,
        test_rot_scale_deg: float | None,
        step_index: int,
        confirm_fn: Any,
        obs_timeout_s: float,
        arm_wd: bool,
        *,
        publish_permit: Callable[[RobotObservation], bool] | None = None,
        command_deadline_mono_ns: int | None = None,
        feedback_deadline_mono_ns: int | None = None,
        hz: float | None = None,
        adaptive_substeps: bool = False,
        step_data: dict[str, Any] | None = None,
    ) -> SafeStepResult:
        cfg = self._config
        rej = lambda msg, estop=False, retry=False: SafeStepResult(
            False,
            False,
            cfg.mode,
            int(step_index),
            False,
            estop or self._guard.is_estopped,
            msg,
            None,
            None,
            None,
            None,
            int(self._mono_fn()),
            retryable=retry,
        )
        if self._closed or self._guard.is_estopped or self._guard.epoch != entry_epoch:
            return rej(
                f"E-Stop latched: {self._guard.estop_reason}"
                if self._guard.is_estopped
                else "Executor closed or epoch changed.",
                self._guard.is_estopped,
            )

        if cfg.mode == ExecutionMode.DRY_RUN:
            try:
                obs = self._guard.validate_observation(current_obs, check_freshness=True)
            except Exception as exc:
                return rej(f"Invalid observation: {exc}")
        else:
            if cfg.mode == ExecutionMode.CLOSED_LOOP_SAFE and arm_wd:
                if not self._guard.check_watchdog() or not self._guard.arm_watchdog(start_thread=True):
                    return rej(f"Watchdog E-Stop active: {self._guard.estop_reason}", True)
            try:
                min_recv = min_source = None
                if publish_permit is not None and isinstance(self._backend, Ros2RobotBackend):
                    # UMI 许可已返回。原厂双路时间戳使用机载 Unix 时钟，接收时间使用单调时钟。
                    min_recv = int(self._mono_fn())
                    min_source = int(self._wall_fn()) / 1e9
                    if feedback_deadline_mono_ns is not None:
                        feedback_dl = as_finite_int(feedback_deadline_mono_ns, "feedback_deadline_mono_ns", min_val=1)
                        if min_recv >= feedback_dl:
                            return rej("Post-permit feedback timeout.")
                        obs_timeout_s = min(obs_timeout_s, (feedback_dl - min_recv) / 1e9)
                    if command_deadline_mono_ns is not None:
                        remaining = (command_deadline_mono_ns - min_recv) / 1e9
                        if remaining <= 0:
                            return rej("Command expired before post-permit feedback.")
                        obs_timeout_s = min(obs_timeout_s, remaining)
                obs = self._read_live_obs(
                    timeout_s=obs_timeout_s,
                    min_recv_mono_ns=min_recv,
                    min_source_ts_s=min_source,
                    check_stall=(cfg.mode == ExecutionMode.CLOSED_LOOP_SAFE),
                )
                if min_recv is not None and self._mono_fn() - min_recv > obs_timeout_s * 1e9:
                    return rej("Post-permit feedback timeout.")
            except Exception as exc:
                return rej(str(exc), self._guard.is_estopped, not self._guard.is_estopped)

        if anchor_obs is not None:
            try:
                self._guard.validate_observation(
                    anchor_obs,
                    check_freshness=True,
                    max_age_s_override=cfg.anchor_max_age_s,
                )
            except Exception as exc:
                return rej(f"Invalid/expired anchor_obs: {exc}")
            if step_index == 0 and cfg.mode != ExecutionMode.DRY_RUN:
                assert cfg.confirm_max_drift_m is not None
                assert cfg.confirm_max_rot_drift_deg is not None
                max_pd = max(float(cfg.confirm_max_drift_m), cfg.feedback_step_m)
                assert cfg.max_anchor_rot_drift_deg is not None
                max_rd = max(float(cfg.confirm_max_rot_drift_deg), cfg.max_anchor_rot_drift_deg)
                for s_arm in cfg.active_arms:
                    ap0, aq0 = anchor_obs.get_arm_pose(s_arm)
                    lp0, lq0 = obs.get_arm_pose(s_arm)
                    dp0 = float(np.linalg.norm(lp0 - ap0))
                    dr0 = quat_geodesic_angle_deg(aq0, lq0)
                    if dp0 > max_pd + 1e-12 or dr0 > max_rd + 1e-9:
                        return rej(
                            f"Active {s_arm!r} arm drifted from anchor_obs before step 0 "
                            f"(dp={dp0*1000:.1f}mm>{max_pd*1000:.1f}mm or "
                            f"dr={dr0:.2f}deg>{max_rd:.2f}deg)",
                            False,
                            True,
                        )

        tip_transforms = self._collect_tip_transforms(pad_centers=cfg.dynamic_e)

        def _eval(ref_obs: RobotObservation) -> tuple[SafeStepResult, Any]:
            if step_data is not None:
                # 人工确认后重新求值时，以最后一次实际用于判定的观测为准。
                step_data.clear()
                step_data["observation"] = ref_obs
            des, diags, bub, sanc = self._build_targets(
                ref_obs,
                target_poses=target_poses,
                delta_poses=delta_poses,
                target_grippers_01=target_grippers_01,
                raw_action=raw_action,
                action_semantics=action_semantics,
                anchor_obs=anchor_obs,
                test_scale_m=test_scale_m,
                test_rot_scale_deg=test_rot_scale_deg,
                step_index=step_index,
                hz=hz,
                adaptive_substeps=adaptive_substeps,
            )
            if step_data is not None:
                step_data["diagnostics"] = diags
                step_data["targets"] = {
                    side: {"pos": pos, "quat_xyzw": quat, "gripper_01": gap}
                    for side, (pos, quat, gap) in des.items()
                }
            r = self._guard.evaluate_step(
                ref_obs,
                des,
                step_index=step_index,
                check_freshness=False,
                check_watchdog=(cfg.mode == ExecutionMode.CLOSED_LOOP_SAFE),
                expected_epoch=entry_epoch,
                bubble_constraints=bub,
                tip_transforms=tip_transforms,
                hz=hz if action_semantics == EXPECTED_ACTION_SEMANTICS else None,
                adaptive_substeps=adaptive_substeps,
            )
            return _apply_coupled_diagnostics(r, ref_obs, diags, cfg), sanc

        try:
            eval_res, sess_anc = _eval(obs)
        except Exception as exc:
            return rej(str(exc))

        if cfg.mode == ExecutionMode.DRY_RUN:
            if eval_res.accepted:
                self._guard.commit_step(eval_res, expected_epoch=entry_epoch, session_anchors=sess_anc)
            return eval_res
        if not eval_res.accepted:
            return eval_res

        if cfg.mode == ExecutionMode.STEP_CONFIRM:
            prompt = format_step_confirm_prompt(eval_res, cfg.active_arms)
            cb = confirm_fn or self._confirm_fn
            if cb is not None:
                try:
                    approved = cb(prompt)
                except BaseException as exc:
                    self._guard.trigger_estop(f"confirm_fn failed: {exc}")
                    return rej(f"confirm_fn failed: {exc}", True)
                if type(approved) is not bool:
                    self._guard.trigger_estop("confirm_fn must return bool")
                    return rej("confirm_fn returned non-bool.", True)
            else:
                approved = self._default_cli_confirm(prompt)
            if not approved:
                return rej(
                    f"E-Stop latched: {self._guard.estop_reason}"
                    if self._guard.is_estopped
                    else "Operator declined step.",
                    self._guard.is_estopped,
                )

            c_mono = int(self._mono_fn())
            min_src_ts: float | None = None
            if isinstance(self._backend, Ros2RobotBackend):
                cands = [
                    v
                    for v in (
                        obs.source_eef_ts_s,
                        obs.source_joints_ts_s,
                        self._backend.source_time_for_mono_ns(c_mono),
                    )
                    if v is not None
                ]
                min_src_ts = max(cands) if cands else None
            try:
                obs_after = self._read_live_obs(
                    timeout_s=obs_timeout_s,
                    min_recv_mono_ns=c_mono,
                    min_source_ts_s=min_src_ts,
                )
            except Exception as exc:
                return rej(f"Post-confirm read failed: {exc}", self._guard.is_estopped, True)

            assert cfg.confirm_max_drift_m is not None
            assert cfg.confirm_max_rot_drift_deg is not None
            for s in VALID_ARM_SIDES:
                p0, q0 = obs.get_arm_pose(s)
                p1, q1 = obs_after.get_arm_pose(s)
                if (
                    float(np.linalg.norm(p1 - p0)) > float(cfg.confirm_max_drift_m) + 1e-12
                    or quat_geodesic_angle_deg(q0, q1) > float(cfg.confirm_max_rot_drift_deg) + 1e-9
                    or abs(obs_after.get_gripper_01(s) - obs.get_gripper_01(s)) > 0.05 + 1e-9
                ):
                    return rej(f"Robot {s} arm/gripper drifted during STEP_CONFIRM.", False, True)
            obs = obs_after
            if anchor_obs is not None:
                try:
                    self._guard.validate_observation(
                        anchor_obs,
                        check_freshness=True,
                        max_age_s_override=cfg.anchor_max_age_s,
                    )
                except Exception as exc:
                    return rej(f"Anchor expired during STEP_CONFIRM: {exc}", False, True)
            try:
                eval_res, sess_anc = _eval(obs)
            except Exception as exc:
                return rej(f"Post-confirm re-evaluation failed: {exc}")
            if not eval_res.accepted:
                return eval_res

        if self._last_pub_ns is not None:
            rem_s = (self._last_pub_ns + _MIN_HARD_PERIOD_NS - int(self._mono_fn())) / 1e9
            if rem_s > 0.0 and not self._sleep_until(rem_s, entry_epoch):
                return rej("Aborted enforcing 100Hz minimum interval.", self._guard.is_estopped)

        obs_dl = (
            None
            if obs.recv_monotonic_ns is None
            else int(obs.recv_monotonic_ns) + int(round(cfg.obs_max_age_s * 1e9))
        )
        if anchor_obs is not None and anchor_obs.recv_monotonic_ns is not None:
            assert cfg.anchor_max_age_s is not None
            anc_dl = int(anchor_obs.recv_monotonic_ns) + int(round(float(cfg.anchor_max_age_s) * 1e9))
            obs_dl = anc_dl if obs_dl is None else min(obs_dl, anc_dl)

        if command_deadline_mono_ns is not None:
            cmd_dl = as_finite_int(command_deadline_mono_ns, "command_deadline_mono_ns", min_val=1)
            obs_dl = cmd_dl if obs_dl is None else min(obs_dl, cmd_dl)
        if publish_permit is not None:
            # 在读反馈、限幅和节流等待后复核使能，等待应答时不占发布锁。
            try:
                if publish_permit(obs.copy(read_only=True)) is not True:
                    return rej("Motion permit withdrawn.")
            except BaseException:
                self._guard.trigger_estop("Motion permit check failed")
                raise

        def check_publish() -> None:
            self._guard.assert_publish_allowed(
                entry_epoch,
                check_watchdog=(cfg.mode == ExecutionMode.CLOSED_LOOP_SAFE),
                obs_deadline_mono_ns=obs_dl,
            )

        # ROS 消息构造与原厂互锁也占用本帧预算，在实际 publish 前再过同一道门禁。
        ros_checks = {}
        if command_deadline_mono_ns is not None and isinstance(self._backend, Ros2RobotBackend):
            ros_checks["before_publish"] = check_publish
        eef_pub = grip_pub = False
        try:
            with self._guard.publish_slot(
                entry_epoch,
                check_watchdog=(cfg.mode == ExecutionMode.CLOSED_LOOP_SAFE),
                obs_deadline_mono_ns=obs_dl,
            ):
                assert eval_res.eef_payload is not None
                self._backend.publish_eef_pose(eval_res.eef_payload, **ros_checks)
                eef_pub = True
                self._last_pub_ns = int(self._mono_fn())
                if eval_res.gripper_payload is not None:
                    check_publish()
                    self._backend.publish_gripper(eval_res.gripper_payload, **ros_checks)
                    grip_pub = True
                    self._last_pub_ns = int(self._mono_fn())
        except PublishAbortedError as exc:
            if eef_pub:
                self._guard.commit_step(eval_res, eef_only=True, session_anchors=sess_anc)
                if eval_res.gripper_payload is not None and not self._guard.is_estopped:
                    self._guard.trigger_estop(f"Partial publish aborted before gripper: {exc}")
                return replace(
                    eval_res,
                    accepted=False,
                    published=False,
                    eef_published=True,
                    gripper_published=False,
                    partial_publish=(eval_res.gripper_payload is not None),
                    estop_triggered=self._guard.is_estopped,
                    rejection_reason=str(exc),
                    ts_ns=int(self._mono_fn()),
                )
            return rej(str(exc), self._guard.is_estopped)
        except BaseException as exc:
            if eef_pub:
                self._guard.commit_step(eval_res, eef_only=True, session_anchors=sess_anc)
            self._guard.trigger_estop(f"Backend publish failure (eef={eef_pub}, grip={grip_pub}): {exc}")
            return replace(
                eval_res,
                accepted=False,
                published=False,
                eef_published=eef_pub,
                gripper_published=grip_pub,
                partial_publish=(eef_pub and not grip_pub and eval_res.gripper_payload is not None),
                estop_triggered=True,
                rejection_reason=f"Backend publish failure: {exc}",
                ts_ns=int(self._mono_fn()),
            )

        self._guard.commit_step(eval_res, expected_epoch=entry_epoch, session_anchors=sess_anc)
        if cfg.mode == ExecutionMode.CLOSED_LOOP_SAFE:
            self._guard.pet_watchdog(expected_epoch=entry_epoch)
        return replace(
            eval_res,
            accepted=True,
            published=True,
            eef_published=eef_pub,
            gripper_published=grip_pub,
            ts_ns=int(self._mono_fn()),
        )

    def plan_substeps(
        self, chunk: ActionChunkInput, *, k_exec: int, hz: float,
        prefix_end: np.ndarray | None = None,
    ) -> tuple[ActionChunkInput, tuple[int, ...]]:
        return plan_substeps(chunk, k_exec=k_exec, hz=hz, config=self._config,
                             tools=self._canonical_tool_transforms(), mapper=self._gripper_mapper, prefix_end=prefix_end,
                             last_grippers=self._guard.get_last_cmd_grippers())

    def execute_chunk(
        self,
        chunk_input: ActionChunkInput,
        k_exec: int = 10,
        hz: float = 10.0,
        *,
        confirm_fn: Callable[[str], bool] | None = None,
        pace_in_dry_run: bool = False,
        before_step: Callable[[int], None] | None = None,
        after_step: Callable[[SafeStepResult, dict[str, Any]], None] | None = None,
        obs_timeout_s: float | None = None,
    ) -> ChunkExecutionReport:
        t0_ns, entry_epoch, cfg = int(self._mono_fn()), self._guard.epoch, self._config
        with self._txn_lock:

            def _rep(
                rl: list[SafeStepResult],
                req: int,
                ab: bool,
                reason: str | None,
                crej: bool = False,
                retry: bool = False,
            ) -> ChunkExecutionReport:
                return ChunkExecutionReport(
                    int(getattr(chunk_input, "frame_seq", 0)),
                    cfg.mode,
                    getattr(chunk_input, "action_semantics", "base_uncalibrated_test"),
                    req,
                    sum(r.accepted for r in rl),
                    sum(r.published for r in rl),
                    sum(r.clamped and (r.accepted or r.eef_published) for r in rl),
                    sum(not r.accepted for r in rl) + (1 if crej and not rl else 0),
                    ab,
                    reason,
                    self._guard.is_estopped,
                    self._guard.estop_reason,
                    tuple(rl),
                    max(0.0, (int(self._mono_fn()) - t0_ns) / 1e9),
                    sum(r.eef_published for r in rl),
                    sum(r.gripper_published for r in rl),
                    sum(r.partial_publish for r in rl),
                    crej,
                    retry,
                )

            if not isinstance(chunk_input, ActionChunkInput):
                raise TypeError(
                    f"chunk_input must be ActionChunkInput, got {type(chunk_input).__name__}"
                )
            k_req = as_positive_int(k_exec, "k_exec")
            hz_val = as_finite_float(hz, "hz")
            if not (HARD_MIN_HZ <= hz_val <= HARD_MAX_HZ):
                raise ValueError(
                    f"Invalid hz={hz_val} (allowed [{HARD_MIN_HZ}, {HARD_MAX_HZ}])."
                )
            read_to = (
                min(1.0, cfg.obs_max_age_s)
                if obs_timeout_s is None
                else as_finite_float(obs_timeout_s, "obs_timeout_s")
            )
            if read_to <= 0.0:
                raise ValueError(f"obs_timeout_s must be > 0, got {read_to}")
            if self._guard.is_estopped or self._guard.epoch != entry_epoch:
                return _rep(
                    [],
                    k_req,
                    True,
                    f"E-Stop latched: {self._guard.estop_reason}"
                    if self._guard.is_estopped
                    else "Epoch changed.",
                    True,
                )
            try:
                raw_chunk = as_real_numeric_array(
                    chunk_input.raw_chunk,
                    "raw_chunk",
                    ndim=2,
                    dtype=np.float64,
                    copy=True,
                )
                if raw_chunk.shape[0] < 1:
                    raise ValueError("Empty raw_chunk.")
                self._action_adapter(chunk_input.action_semantics).validate_action_schema(
                    raw_chunk.shape[1],
                    active_arms=cfg.active_arms,
                    config=cfg,
                    test_scale_m=chunk_input.test_scale_m,
                    test_rot_scale_deg=chunk_input.test_rot_scale_deg,
                )
            except Exception as exc:
                return _rep([], k_req, True, str(exc), True, False)

            req_steps = min(k_req, int(raw_chunk.shape[0]))
            try:
                max_age = cfg.anchor_max_age_s
                if chunk_input.adaptive_substeps:
                    # 已知末拍会超出锚点有效期时，在首拍前拒绝，逐拍检查仍保留。
                    assert max_age is not None
                    max_age -= (req_steps - 1) / hz_val
                    if self._next_step_ns is not None and (cfg.mode == ExecutionMode.CLOSED_LOOP_SAFE or pace_in_dry_run):
                        max_age -= max(0, self._next_step_ns - int(self._mono_fn())) / 1e9
                    if max_age <= 0:
                        raise ValueError("Substeps exceed the anchor time budget.")
                anchor = self._guard.validate_observation(
                    chunk_input.anchor_obs,
                    check_freshness=True,
                    max_age_s_override=max_age,
                )
            except Exception as exc:
                return _rep([], req_steps, True, f"Invalid/stale anchor_obs: {exc}", True, True)

            period_s = 1.0 / hz_val
            period_ns = int(round(period_s * 1e9))
            if cfg.mode == ExecutionMode.CLOSED_LOOP_SAFE:
                if period_s >= cfg.command_timeout_s:
                    return _rep(
                        [],
                        req_steps,
                        True,
                        f"Step period {period_s:.3f}s >= command_timeout_s={cfg.command_timeout_s:.3f}s",
                        True,
                    )
                if not self._guard.arm_watchdog(start_thread=True):
                    return _rep(
                        [],
                        req_steps,
                        True,
                        f"Watchdog E-Stop latched: {self._guard.estop_reason}",
                        True,
                    )

            results: list[SafeStepResult] = []
            v_obs = anchor.copy()
            if cfg.mode == ExecutionMode.DRY_RUN and chunk_input.adaptive_substeps:
                # 影子模式没有实机开合反馈，仅延续模拟开度，保留拍照锚点原值。
                last_grip = self._guard.get_last_cmd_grippers()
                v_obs.left_gripper_01 = last_grip.get("left", v_obs.left_gripper_01)
                v_obs.right_gripper_01 = last_grip.get("right", v_obs.right_gripper_01)
            aborted = False
            reason: str | None = None
            for idx in range(req_steps):
                if self._guard.is_estopped or self._guard.epoch != entry_epoch:
                    aborted = True
                    reason = (
                        f"E-Stop latched: {self._guard.estop_reason}"
                        if self._guard.is_estopped
                        else "Epoch changed."
                    )
                    break
                if (
                    cfg.mode == ExecutionMode.CLOSED_LOOP_SAFE or pace_in_dry_run
                ) and self._next_step_ns is not None:
                    if not self._sleep_until(
                        (self._next_step_ns - int(self._mono_fn())) / 1e9, entry_epoch
                    ):
                        aborted = True
                        reason = self._guard.estop_reason or "Interrupted during pacing sleep."
                        break
                if before_step is not None:
                    try:
                        before_step(idx)
                    except Exception as exc:
                        reason = f"Pre-step observation failed: {exc}"
                        self._guard.trigger_estop(reason)
                        return _rep(results, req_steps, True, reason)
                step_data = {} if after_step is not None else None
                res = self._step_locked(
                    v_obs,
                    entry_epoch,
                    None,
                    None,
                    None,
                    raw_chunk[idx],
                    chunk_input.action_semantics,
                    anchor,
                    chunk_input.test_scale_m,
                    chunk_input.test_rot_scale_deg,
                    idx,
                    confirm_fn,
                    read_to,
                    False,
                    hz=hz_val,
                    adaptive_substeps=chunk_input.adaptive_substeps,
                    step_data=step_data,
                )
                results.append(res)
                if after_step is not None and step_data is not None:
                    after_step(res, step_data)
                if not res.accepted:
                    aborted, reason = True, res.rejection_reason
                    break
                if cfg.mode == ExecutionMode.DRY_RUN and res.left is not None and res.right is not None:
                    v_obs.left_pos = res.left.target_pos.copy()
                    v_obs.left_quat_xyzw = res.left.target_quat_xyzw.copy()
                    v_obs.left_gripper_01 = res.left.target_gripper_01
                    v_obs.right_pos = res.right.target_pos.copy()
                    v_obs.right_quat_xyzw = res.right.target_quat_xyzw.copy()
                    v_obs.right_gripper_01 = res.right.target_gripper_01
                    v_obs.ts_ns = int(self._wall_fn())
                    v_obs.recv_monotonic_ns = int(self._mono_fn())
                if cfg.mode == ExecutionMode.CLOSED_LOOP_SAFE or pace_in_dry_run:
                    self._next_step_ns = int(self._mono_fn()) + period_ns
                elif cfg.mode == ExecutionMode.STEP_CONFIRM and idx + 1 < req_steps and period_s > 0.0:
                    if not self._sleep_until(period_s, entry_epoch):
                        aborted = True
                        reason = (
                            self._guard.estop_reason
                            or "Interrupted during STEP_CONFIRM settle sleep."
                        )
                        break
            return _rep(results, req_steps, aborted, reason)


__all__ = ["SafeMotionExecutor"]
