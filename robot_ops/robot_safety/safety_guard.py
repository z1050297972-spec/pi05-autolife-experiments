"""运行时安全围栏状态机 ``SafetyGuard`` 与只读代理视图 ``ReadOnlyGuardView``。"""

from __future__ import annotations

from collections import deque
import contextlib
import threading
import time
from typing import Any, Callable, Iterator, Mapping

import numpy as np

from embodiment_specs import ArmSide, VALID_ARM_SIDES
from gripper_mapping import AutolifeGripperRangeMapper, UnifiedGripperMapper
from se3_math.quaternion import align_quat_hemisphere, normalize_quat_xyzw, quat_geodesic_angle_deg
from se3_math.validators import as_finite_vec

from robot_safety.estop_signals import _SIGNAL_DISPATCHER
from robot_safety.kinematic_fuses import KinematicFuseMonitor
from robot_safety.payload_validators import (
    resolve_autolife_gripper_mapper,
    validate_eef_command_payload,
    validate_gripper_command_payload,
    validate_observation_numerics,
)
from robot_safety.safety_types import (
    ALLOWED_GRIPPER_COMMAND_KEYS,
    ArmBubbleConstraint,
    ArmCommandTarget,
    ESTOP_MANUAL_RESET_ACK,
    ExecutionMode,
    PublishAbortedError,
    RobotObservation,
    SafeStepResult,
    SafetyConfig,
)
from robot_safety.workspace_clamp import (
    check_fingertip_and_bimanual_clearance,
    clamp_pos_constraints,
    clamp_rot_constraints,
)


_GRIPPER_KEYS = dict(zip(VALID_ARM_SIDES, ALLOWED_GRIPPER_COMMAND_KEYS, strict=True))


class ReadOnlyGuardView:
    """向外暴露 ``SafetyGuard`` 只读状态快照，屏蔽内部互斥锁与急停复位写入口。"""

    _ALLOWED = frozenset(
        (
            "config",
            "is_estopped",
            "estop_reason",
            "estop_history",
            "epoch",
            "reset_epoch",
            "is_closed",
            "tracking_stall_counts",
            "get_locked_inactive_anchor",
        )
    )

    def __init__(self, guard: SafetyGuard) -> None:
        self._g = guard

    def __getattr__(self, name: str) -> Any:
        if name in self._ALLOWED:
            return getattr(self._g, name)
        raise AttributeError(f"ReadOnlyGuardView has no attribute {name!r}")


class SafetyGuard:
    """AutoLife 310 四重硬性安全围栏 + 三道实测运动学物理熔断状态机。"""

    def __init__(
        self,
        config: SafetyConfig,
        *,
        gripper_mapper: AutolifeGripperRangeMapper | UnifiedGripperMapper | None = None,
        monotonic_ns_fn: Callable[[], int] | None = None,
        wall_ns_fn: Callable[[], int] | None = None,
        on_estop: Callable[[str], None] | None = None,
    ) -> None:
        if not isinstance(config, SafetyConfig):
            raise TypeError(f"config must be SafetyConfig, got {type(config).__name__}")
        self._config = config
        self._gripper_mapper: AutolifeGripperRangeMapper = resolve_autolife_gripper_mapper(gripper_mapper)
        self._mono_fn = monotonic_ns_fn or time.monotonic_ns
        self._wall_fn = wall_ns_fn or time.time_ns
        self._on_estop = on_estop
        # 锁序约定：嵌套获取时始终 _publish_lock -> _lock；trigger_estop/close 先释放 _lock 再以 _publish_lock 充当退出屏障，避免 AB-BA 死锁
        self._lock = threading.RLock()
        self._publish_lock = threading.RLock()
        self._estopped = False
        self._estop_reason: str | None = None
        self._estop_history: list[str] = []
        self._pending_signals: deque[str] = deque()
        self._epoch = 0
        self._reset_epoch = 0
        self._stale_cnt = 0
        self._closed = False
        self._wd_armed = False
        self._wd_last_ns: int | None = None
        self._wd_stop = threading.Event()
        self._wd_thread: threading.Thread | None = None
        self._fuses = KinematicFuseMonitor()
        self._reset_history_locked()
        if config.install_signal_handlers:
            _SIGNAL_DISPATCHER.register(
                self,
                fail_on_install_error=(config.mode != ExecutionMode.DRY_RUN),
            )

    def _reset_history_locked(self) -> None:
        self._inactive_anchors: dict[ArmSide, tuple[np.ndarray, np.ndarray, float]] = {}
        self._last_pos: dict[ArmSide, np.ndarray] = {}
        self._last_quat: dict[ArmSide, np.ndarray] = {}
        self._last_grip: dict[ArmSide, float] = {}
        self._last_step_p: dict[ArmSide, float] = {}
        self._last_step_r: dict[ArmSide, float] = {}
        self._session_anchors: dict[ArmSide, tuple[np.ndarray, np.ndarray, float]] = {}
        self._fuses.reset()

    def _synced_get(self, attr: str) -> Any:
        with self._lock:
            self._sync_signal_locked()
            val = getattr(self, attr)
            return tuple(val) if isinstance(val, list) else val

    @property
    def config(self) -> SafetyConfig:
        return self._config

    @property
    def gripper_mapper(self) -> AutolifeGripperRangeMapper:
        return self._gripper_mapper

    @property
    def reset_epoch(self) -> int:
        return self._reset_epoch

    @property
    def is_closed(self) -> bool:
        return self._closed

    @property
    def epoch(self) -> int:
        return int(self._synced_get("_epoch"))

    @property
    def estop_reason(self) -> str | None:
        return self._synced_get("_estop_reason")

    @property
    def estop_history(self) -> tuple[str, ...]:
        return self._synced_get("_estop_history")

    @property
    def tracking_stall_counts(self) -> dict[ArmSide, int]:
        return self._fuses.stall_counts

    @property
    def is_estopped(self) -> bool:
        if self._pending_signals:
            return True
        with self._lock:
            return self._estopped

    def get_locked_inactive_anchor(
        self, side: ArmSide
    ) -> tuple[np.ndarray, np.ndarray, float] | None:
        with self._lock:
            entry = self._inactive_anchors.get(side)
            return None if entry is None else (entry[0].copy(), entry[1].copy(), float(entry[2]))

    def request_estop_from_signal(self, reason: str) -> None:
        # CPython deque.append 原语无锁且信号可重入安全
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
            raise ValueError(
                f"Refusing to reset E-Stop without operator_ack={ESTOP_MANUAL_RESET_ACK!r}."
            )
        with self._publish_lock:
            with self._lock:
                if self._closed:
                    raise RuntimeError("Cannot reset E-Stop on a closed SafetyGuard.")
                self._sync_signal_locked()
                self._estopped, self._estop_reason = False, None
                self._wd_armed, self._wd_last_ns, self._stale_cnt = False, None, 0
                self._epoch += 1
                self._reset_epoch += 1
                if reason:
                    self._estop_history.append(f"RESET: {reason}")
                self._reset_history_locked()

    def close(self) -> None:
        with self._lock:
            if not self._closed:
                self._closed, self._wd_armed = True, False
                self._epoch += 1
                self._reset_epoch += 1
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
                armed, notify = self._check_wd_locked(now_ns)
            else:
                notify = self._sync_signal_locked()
                if not self._estopped and not self._closed:
                    self._wd_armed, self._wd_last_ns, armed = True, now_ns, True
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
                return False, notify or self._latch_locked(
                    f"Watchdog timeout: {dt:.3f}s > {self._config.command_timeout_s:.3f}s"
                )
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

            self._wd_thread = threading.Thread(
                target=_loop,
                name="robot-safety-watchdog",
                daemon=True,
            )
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
        notify: str | None = None
        err: str | None = None
        with self._lock:
            notify = self._sync_signal_locked()
            if self._closed or self._estopped or self._epoch != expected_epoch:
                err = (
                    f"Publish blocked (closed={self._closed}, estop={self._estop_reason}, "
                    f"epoch={self._epoch}!={expected_epoch})."
                )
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
                    err = (
                        f"Observation expired before publish "
                        f"({(now_ns - obs_deadline_mono_ns) / 1e9:.3f}s over)."
                    )
        self._notify(notify)
        if err is not None:
            raise PublishAbortedError(err)

    @contextlib.contextmanager
    def publish_slot(
        self,
        expected_epoch: int,
        *,
        check_watchdog: bool = False,
        obs_deadline_mono_ns: int | None = None,
    ) -> Iterator[None]:
        with self._publish_lock:
            self.assert_publish_allowed(
                expected_epoch,
                check_watchdog=check_watchdog,
                obs_deadline_mono_ns=obs_deadline_mono_ns,
            )
            yield

    def validate_observation(
        self,
        obs: RobotObservation,
        *,
        check_freshness: bool = True,
        track_live_staleness: bool = False,
        max_age_s_override: float | None = None,
    ) -> RobotObservation:
        valid = validate_observation_numerics(obs)
        if check_freshness:
            lim = self._config.obs_max_age_s if max_age_s_override is None else max_age_s_override
            stale: str | None = None
            if (
                valid.recv_monotonic_ns is not None
                and (int(self._mono_fn()) - int(valid.recv_monotonic_ns)) / 1e9 > lim
            ):
                stale = f"Observation monotonic age > {lim:.3f}s"
            elif (int(self._wall_fn()) - valid.ts_ns) / 1e9 > lim:
                stale = f"Observation wall age > {lim:.3f}s"
            elif (
                valid.source_eef_ts_s is not None
                and valid.source_joints_ts_s is not None
                and abs(valid.source_eef_ts_s - valid.source_joints_ts_s) > self._config.max_sync_skew_s
            ):
                stale = f"Observation sync skew > {self._config.max_sync_skew_s:.3f}s"
            if stale is not None:
                if track_live_staleness:
                    self.record_live_read_failure(stale)
                raise ValueError(stale)
            if track_live_staleness:
                with self._lock:
                    self._stale_cnt = 0
        return valid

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

    def get_session_base_anchors(
        self, seed_obs: RobotObservation
    ) -> dict[ArmSide, tuple[np.ndarray, np.ndarray, float]]:
        with self._lock:
            return {
                s: (
                    (
                        self._session_anchors[s][0].copy(),
                        self._session_anchors[s][1].copy(),
                        self._session_anchors[s][2],
                    )
                    if s in self._session_anchors
                    else (*seed_obs.get_arm_pose(s), seed_obs.get_gripper_01(s))
                )
                for s in self._config.active_arms
            }

    def get_last_cmd_poses(self) -> dict[ArmSide, tuple[np.ndarray, np.ndarray]]:
        with self._lock:
            return {
                s: (self._last_pos[s].copy(), self._last_quat[s].copy())
                for s in self._last_pos
                if s in self._last_quat
            }

    def get_last_cmd_grippers(self) -> dict[ArmSide, float]:
        with self._lock:
            return dict(self._last_grip)

    def check_inactive_drift(self, obs: RobotObservation) -> str | None:
        notify: str | None = None
        err: str | None = None
        with self._lock:
            if self._estopped:
                return self._estop_reason
            assert self._config.max_anchor_drift_m is not None
            assert self._config.max_anchor_rot_drift_deg is not None
            for side in self._config.inactive_arms:
                if side not in self._inactive_anchors:
                    continue
                ap, aq, _ = self._inactive_anchors[side]
                cp, cq = obs.get_arm_pose(side)
                dp = float(np.linalg.norm(cp - ap))
                dr = quat_geodesic_angle_deg(aq, cq)
                if dp > float(self._config.max_anchor_drift_m) + 1e-12:
                    err = f"Inactive {side!r} arm drifted {dp:.4f}m > {self._config.max_anchor_drift_m:.4f}m"
                elif dr > float(self._config.max_anchor_rot_drift_deg) + 1e-9:
                    err = (
                        f"Inactive {side!r} arm rotated {dr:.2f}deg > "
                        f"{self._config.max_anchor_rot_drift_deg:.2f}deg"
                    )
                if err is not None:
                    notify = self._latch_locked(err)
                    break
        self._notify(notify)
        return err

    def check_runtime_kinematic_fuses(
        self,
        obs: RobotObservation,
        *,
        check_tracking_stall: bool = False,
    ) -> str | None:
        if not self._config.enable_runtime_kinematic_fuses:
            return None
        notify: str | None = None
        with self._lock:
            if self._estopped:
                return self._estop_reason
            trip = self._fuses.check(
                obs,
                self._config,
                last_pos=self._last_pos,
                last_quat=self._last_quat,
                last_step_p=self._last_step_p,
                last_step_r=self._last_step_r,
                check_tracking_stall=check_tracking_stall,
            )
            if trip is not None:
                notify = self._latch_locked(trip)
        self._notify(notify)
        return trip

    def evaluate_step(
        self,
        current_obs: RobotObservation,
        desired_targets: Mapping[ArmSide, tuple[np.ndarray, np.ndarray, float | None]],
        *,
        step_index: int = 0,
        check_freshness: bool = True,
        check_watchdog: bool = False,
        commit_state: bool = False,
        expected_epoch: int | None = None,
        bubble_constraints: Mapping[ArmSide, ArmBubbleConstraint] | None = None,
        tip_transforms: Mapping[ArmSide, np.ndarray] | None = None,
        hz: float | None = None,
        adaptive_substeps: bool = False,
    ) -> SafeStepResult:
        cfg = self._config
        rej = lambda msg, estop=False: SafeStepResult(
            False,
            False,
            cfg.mode,
            int(step_index),
            False,
            estop or self.is_estopped,
            msg,
            None,
            None,
            None,
            None,
            int(self._mono_fn()),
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

        assert cfg.ws_entry_tol_m is not None
        ws_min = np.asarray(cfg.ws_min_m)
        ws_max = np.asarray(cfg.ws_max_m)
        ws_tol = float(cfg.ws_entry_tol_m)
        with self._lock:
            if self._estopped:
                return rej(f"E-Stop latched: {self._estop_reason}", True)
            if expected_epoch is not None and self._epoch != expected_epoch:
                return rej("Execution epoch invalidated.")
            pp = {s: v.copy() for s, v in self._last_pos.items()}
            pq = {s: v.copy() for s, v in self._last_quat.items()}
            pg = dict(self._last_grip)
            inact = {s: (p.copy(), q.copy(), g) for s, (p, q, g) in self._inactive_anchors.items()}

        arm_res: dict[ArmSide, ArmCommandTarget] = {}
        grip_payload: dict[str, list[float]] = {}
        for side in VALID_ARM_SIDES:
            cp, cq = obs.get_arm_pose(side)
            cg = obs.get_gripper_01(side)
            if side not in cfg.active_arms:
                ap, aq, ag = inact[side]
                aq_al, fl = align_quat_hemisphere(pq.get(side, cq), aq)
                dr = quat_geodesic_angle_deg(cq, aq_al)
                arm_res[side] = ArmCommandTarget(
                    side,
                    False,
                    ap.copy(),
                    aq_al,
                    ag,
                    self._gripper_mapper.gripper_01_to_motor_deg(ag, clip=True),
                    ap - cp,
                    ap - cp,
                    dr,
                    dr,
                    False,
                    False,
                    False,
                    fl,
                    False,
                )
                continue
            if float(np.linalg.norm(cp - np.clip(cp, ws_min, ws_max))) > ws_tol + 1e-12:
                return rej(
                    f"Active {side!r} arm starts outside workspace beyond tol={ws_tol:.4f}m; "
                    f"jog into safe box first."
                )
            if side not in desired_targets:
                return rej(f"Missing desired target for active {side!r} arm.")
            rp, rq, rg = desired_targets[side]
            try:
                des_p = as_finite_vec(rp, 3, f"{side}.pos")
                des_q = normalize_quat_xyzw(rq, name=f"{side}.quat")
                bub = None if bubble_constraints is None else bubble_constraints.get(side)
                tp, pos_c, ws_c = clamp_pos_constraints(
                    des_p, cp, cfg.max_step_m, ws_min, ws_max, prev=pp.get(side), bubble=bub
                )
                tq, rot_c, raw_r, clm_r = clamp_rot_constraints(
                    des_q, cq, cfg.rotation_step_deg(hz), prev=pq.get(side), bubble=bub
                )
            except Exception as exc:
                return rej(str(exc))
            tq, fl = align_quat_hemisphere(pq.get(side, cq), tq)
            if rg is not None:
                try:
                    gr = cfg.clamp_gripper_step(
                        self._gripper_mapper, cg, rg, prev_cmd_01=pg.get(side),
                        hz=hz, adaptive_substeps=adaptive_substeps,
                        allowed_bounds_01=None if bub is None else bub.gripper_bounds_01,
                    )
                except ValueError as exc:
                    return rej(f"Gripper clamp failed for {side!r}: {exc}")
                tg, tg_deg, g_c = gr.clamped_target_01, gr.target_motor_deg, gr.clamped
                grip_payload[_GRIPPER_KEYS[side]] = [tg_deg]
            else:
                tg = cg
                tg_deg = self._gripper_mapper.gripper_01_to_motor_deg(cg, clip=True)
                g_c = False
            arm_res[side] = ArmCommandTarget(
                side,
                True,
                tp,
                tq,
                tg,
                tg_deg,
                des_p - cp,
                tp - cp,
                raw_r,
                clm_r,
                pos_c,
                rot_c,
                ws_c,
                fl,
                g_c,
            )

        try:
            clearance_err = check_fingertip_and_bimanual_clearance(
                obs, arm_res, cfg, tip_transforms=tip_transforms,
                mapper=self._gripper_mapper, prev_grippers=pg,
                prev_poses={s: (pp[s], pq[s]) for s in pp} if cfg.dynamic_e else None,
            )
        except ValueError as exc:
            return rej(f"Fingertip clearance failed: {exc}")
        if clearance_err is not None:
            return rej(clearance_err)
        eef_p = validate_eef_command_payload(
            {
                "pos_left_in_robot": arm_res["left"].target_pos,
                "quat_left_in_robot": arm_res["left"].target_quat_xyzw,
                "pos_right_in_robot": arm_res["right"].target_pos,
                "quat_right_in_robot": arm_res["right"].target_quat_xyzw,
            }
        )
        vg = (
            validate_gripper_command_payload(grip_payload, gripper_mapper=self._gripper_mapper)
            if grip_payload
            else None
        )
        res = SafeStepResult(
            True,
            False,
            cfg.mode,
            int(step_index),
            arm_res["left"].clamped or arm_res["right"].clamped,
            False,
            None,
            arm_res["left"],
            arm_res["right"],
            eef_p,
            vg,
            int(self._mono_fn()),
        )
        if commit_state and not self.commit_step(res, expected_epoch=expected_epoch):
            return rej("Epoch invalidated before commit.")
        return res

    def commit_step(
        self,
        step_result: SafeStepResult,
        *,
        expected_epoch: int | None = None,
        session_anchors: Mapping[ArmSide, tuple[np.ndarray, np.ndarray, float]] | None = None,
        eef_only: bool = False,
    ) -> bool:
        with self._lock:
            self._sync_signal_locked()
            if self._closed or (
                not eef_only
                and (self._estopped or (expected_epoch is not None and self._epoch != expected_epoch))
            ):
                return False
            for side, ar in (("left", step_result.left), ("right", step_result.right)):
                if ar is not None:
                    self._last_pos[cast_side := side] = ar.target_pos.copy()  # type: ignore[index]
                    self._last_quat[cast_side] = ar.target_quat_xyzw.copy()  # type: ignore[index]
                    self._last_step_p[cast_side] = float(np.linalg.norm(ar.clamped_delta_pos))  # type: ignore[index]
                    self._last_step_r[cast_side] = float(ar.clamped_rot_deg)  # type: ignore[index]
                    if (
                        not eef_only
                        and step_result.gripper_payload is not None
                        and _GRIPPER_KEYS[side] in step_result.gripper_payload
                    ):
                        self._last_grip[cast_side] = float(ar.target_gripper_01)  # type: ignore[index]
            if session_anchors is not None:
                for side, (p, q, g) in session_anchors.items():
                    if side not in self._session_anchors:
                        self._session_anchors[side] = (p.copy(), q.copy(), float(g))
            return True


__all__ = ["ReadOnlyGuardView", "SafetyGuard"]
