"""以按下使能键时的双端实测指尖位姿为参考，逐帧跟随 UMI。"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from embodiment_specs import (
    VALID_ARM_SIDES,
    ArmSide,
    apply_canonical_delta_to_autolife_wrist,
    pika_pose_to_canonical,
)
from gripper_mapping import build_gripper_mapper
from policy_contract import EXPECTED_ACTION_SEMANTICS
from relative_pose import compute_local_delta_se3
from robot_posture import RobotPostureConfig, load_posture_config
from robot_posture.ar_overlay import resolve_head_link_pose_from_obs
from robot_posture.ros2_prepare_cli import (
    check_live_head_static,
    preflight_validate_targets,
)
from robot_safety import (
    CanonicalEStar20DAdapter,
    ExecutionMode,
    RobotBackend,
    RobotObservation,
    SafeMotionExecutor,
    SafeStepResult,
    SafetyConfig,
)
from se3_math import (
    as_finite_int,
    as_strict_bool,
    pose_to_se3,
    pose_to_se3_strict,
    rotmat_to_quat_xyzw,
    se3_error,
)

MAX_INPUT_AGE_NS = 150_000_000
MAX_INPUT_SKEW_NS = 60_000_000
STEADY_NS = 500_000_000
OBS_TIMEOUT_S = 0.12
GRIP_PICKUP_M = 0.004


def sensor_stamps(hands: dict) -> dict[str, int]:
    return {
        f"{s}.{key}": as_finite_int(hands[s][key], f"{s}.{key}", min_val=1)
        for s in VALID_ARM_SIDES
        for key in ("pose_ns", "grip_ns")
    }


@dataclass(frozen=True)
class UmiTick:
    state: str
    observation: RobotObservation
    step: SafeStepResult | None = None
    gripping: tuple[ArmSide, ...] = ()
    ready: bool = False


class UmiSession:
    def __init__(
        self,
        backend: RobotBackend,
        cfg: RobotPostureConfig | None = None,
        *,
        live: bool = False,
        motor_windows: dict[ArmSide, tuple[float, float]] | None = None,
    ):
        cfg = cfg or load_posture_config()
        self.posture = cfg
        kin = cfg.autolife_kinematics
        initial = cfg.initial_posture_solver
        self.backend = backend
        self.live = as_strict_bool(live, "live")
        if self.live == backend.is_read_only:
            raise ValueError("UMI mode and backend write permissions disagree")
        self.mapper = build_gripper_mapper(cfg)
        self._limits = {}
        if motor_windows is not None:
            for side in VALID_ARM_SIDES:
                low, high = motor_windows[side]
                limits = (
                    self.mapper.autolife.motor_deg_to_opening_m(high),
                    self.mapper.autolife.motor_deg_to_opening_m(low),
                )
                if limits[0] >= limits[1]:
                    raise ValueError(f"Invalid {side} gripper limits")
                self._limits[side] = limits
        self.config = SafetyConfig(
            mode=ExecutionMode.CLOSED_LOOP_SAFE if live else ExecutionMode.DRY_RUN,
            active_arms=VALID_ARM_SIDES,
            ws_min_m=tuple(kin.ws_min_m),
            ws_max_m=tuple(kin.ws_max_m),
            table_height_m=initial.table_height_m - kin.real_ground_z_offset_m,
            min_bimanual_tip_sep_m=kin.min_bimanual_tip_sep_m,
            ws_entry_tol_m=0.0,
            max_step_m=0.008,
            max_test_scale_m=0.008,
            max_rot_deg=2.0,
            max_gripper_step_01=0.06,
            # 20 Hz 下给 350 ms 伺服延迟留 3 拍余量，误差阈值须低于限幅后的单步。
            max_consecutive_tracking_stall=10,
            obs_max_age_s=0.15,
            max_sync_skew_s=0.06,
            command_timeout_s=0.2,
        )
        self.tools = {s: cfg.T_wrist_from_e_star(s) for s in VALID_ARM_SIDES}
        self.adapter = CanonicalEStar20DAdapter(
            T_left_robot_from_e_star=self.tools["left"],
            T_right_robot_from_e_star=self.tools["right"],
            gripper_mapper=self.mapper,
        )
        self._clutch = 0
        self._head: np.ndarray | None = None
        self._last_press = -1
        self._stopped = False
        self._frame: str | None = None
        self._stamps: dict[str, int] = {}
        self._previous: dict[ArmSide, np.ndarray] = {}
        self._rest: dict[ArmSide, np.ndarray] = {}
        self._since_ns = self._last_idle_ns = self._count = 0
        self._gripping: set[ArmSide] = set()
        self._anchor: dict[ArmSide, tuple[np.ndarray, np.ndarray]] = {}
        self._executor: SafeMotionExecutor | None = None

    def __enter__(self):
        return self

    def __exit__(self, *_: object) -> None:
        self._stopped = True
        self.release()

    def release(self) -> None:
        if self._executor is not None:
            self._executor.close()
            self._executor = None
        self._anchor.clear()
        self._head = None
        self._previous.clear()
        self._rest.clear()
        self._gripping.clear()
        self._clutch = 0

    def check_pose(self, obs: RobotObservation) -> None:
        preflight_validate_targets({s: obs.get_arm_pose(s) for s in VALID_ARM_SIDES}, self.config, self.tools)

    def _steady(self, poses: dict[ArmSide, np.ndarray], stamp: int) -> bool:
        if stamp - self._last_idle_ns > MAX_INPUT_AGE_NS:
            self._rest.clear()
        for s, origin in self._rest.items():
            drift = se3_error(origin, poses[s])
            if drift["pos_err_mm"] > 12.0 or drift["rot_err_deg"] > 5.0:
                self._rest = {}
                break
        if not self._rest:
            self._rest, self._since_ns, self._count = poses, stamp, 0
        self._last_idle_ns = stamp
        self._count += 1
        return self._count >= 8 and stamp - self._since_ns >= STEADY_NS

    def tick(
        self,
        hands: dict,
        *,
        clutch: int,
        sampled_ns: int | None = None,
        permit: Callable[[], bool] | None = None,
        requested_ns: int | None = None,
        post_permit_check: Callable[[], None] | None = None,
    ) -> UmiTick:
        if self._stopped:
            raise RuntimeError("UMI session stopped")
        try:
            start = time.monotonic_ns()
            if requested_ns is not None:
                start = as_finite_int(requested_ns, "requested_ns", min_val=1, max_val=start)
            return self._tick(
                hands, clutch, time.time_ns() if sampled_ns is None else sampled_ns, permit, start, post_permit_check
            )
        except BaseException:
            self._stopped = True
            self.release()
            raise

    def _tick(
        self, hands: dict, clutch: int, sampled_ns: int, permit: Callable[[], bool] | None, start: int,
        post_permit_check: Callable[[], None] | None,
    ) -> UmiTick:
        if self._executor is not None and self._executor.is_estopped:
            raise RuntimeError(self._executor.estop_reason)
        clutch = as_finite_int(clutch, "clutch", min_val=0)
        if self._clutch and clutch != self._clutch:
            self.release()
        sampled_ns = as_finite_int(sampled_ns, "sampled_ns", min_val=1)
        stamps = sensor_stamps(hands)
        for channel, t in stamps.items():
            if not -5_000_000 <= sampled_ns - t <= MAX_INPUT_AGE_NS:
                raise ValueError(f"UMI {channel} 数据龄异常 {(sampled_ns - t) / 1e6:.1f} ms")
            if t <= self._stamps.get(channel, 0):
                raise ValueError(f"UMI {channel} 时间戳重复或回退")
            if self._clutch and t - self._stamps[channel] > MAX_INPUT_AGE_NS:
                raise ValueError(f"UMI {channel} sensor gap")
        oldest = min(stamps.values())
        deadline = start + MAX_INPUT_AGE_NS - max(0, sampled_ns - oldest)
        if max(stamps.values()) - oldest > MAX_INPUT_SKEW_NS:
            raise ValueError(f"UMI {min(stamps, key=stamps.get)} 与最新数据不同步")
        self._stamps = stamps
        self._frame = self._frame or hands["left"]["frame"]
        if (
            not isinstance(self._frame, str)
            or not self._frame
            or any(hands[s]["frame"] != self._frame for s in VALID_ARM_SIDES)
        ):
            raise ValueError("UMI tracking frame changed")
        poses, openings = {}, {}
        for s in VALID_ARM_SIDES:
            poses[s] = pika_pose_to_canonical(pose_to_se3_strict(hands[s]["pos"], hands[s]["quat"]), s)
            openings[s] = self.mapper.pika_opening_m_to_autolife_opening_m(hands[s]["opening_m"])
            if s in self._previous:
                jump = se3_error(self._previous[s], poses[s])
                if jump["pos_err_m"] > 0.06 or jump["rot_err_deg"] > 20.0:
                    raise ValueError(f"UMI {s} tracking jump")
        if not clutch:
            self._last_press = max(0, self._last_press)
            ready = self._steady(poses, oldest)
            return UmiTick("idle", self.backend.read_observation(timeout_s=OBS_TIMEOUT_S), ready=ready)
        if self._last_press < 0:
            raise ValueError("UMI must first release the enable key")
        self._previous = poses
        if self._executor is None:
            if not self.backend.is_mock and not self._steady(poses, oldest):
                raise ValueError("UMI not steady, release and hold both hands still for 0.5s")
            if clutch <= self._last_press:
                raise ValueError("UMI replayed clutch")
            self._last_press = clutch
            self._executor = SafeMotionExecutor(
                self.config,
                self.backend,
                gripper_mapper=self.mapper,
                adapters={EXPECTED_ACTION_SEMANTICS: self.adapter},
            )
        obs = self._executor.read_observation(timeout_s=OBS_TIMEOUT_S)
        if not self._clutch:
            self.check_pose(obs)
            if (
                obs.head_pos is not None
                or obs.leg_waist_deg is not None
                or not self._executor.backend.is_mock
            ):
                self._head, _ = resolve_head_link_pose_from_obs(obs, self.posture)
            self._anchor = {s: (poses[s], pose_to_se3(*obs.get_arm_pose(s))) for s in VALID_ARM_SIDES}
            self._clutch = clutch
            return UmiTick("anchored", obs)

        def pickup_matches(side: ArmSide, command_01: float, current: RobotObservation) -> bool:
            # 电机限幅不能掩盖手柄与反馈的开度差，也不能让接管首拍跳变。
            gap = self.mapper.autolife_c1_01_to_opening_m
            measured = gap(current.get_gripper_01(side))
            return max(abs(openings[side] - measured), abs(gap(command_01) - measured)) <= GRIP_PICKUP_M

        targets, grippers = {}, {}
        for side, (hand, wrist) in self._anchor.items():
            delta = compute_local_delta_se3(hand, poses[side])
            goal = apply_canonical_delta_to_autolife_wrist(wrist, delta, side, T_robot_E=self.tools[side])
            targets[side] = (goal[:3, 3], rotmat_to_quat_xyzw(goal[:3, :3]))
            opening = openings[side]
            if side in self._limits:
                opening = float(np.clip(opening, *self._limits[side]))
            command = self.mapper.opening_m_to_autolife_c1_01(opening)
            if side in self._gripping or pickup_matches(side, command, obs):
                grippers[side] = command
        preflight_validate_targets(targets, self.config, self.tools)

        def check_feedback(current: RobotObservation) -> bool:
            if self._head is not None:
                drift = check_live_head_static(current, self.posture, self._head)
                if drift:
                    raise RuntimeError(drift)
            for s, target in targets.items():
                lag = se3_error(pose_to_se3(*target), pose_to_se3(*current.get_arm_pose(s)))
                if lag["pos_err_m"] > 0.08 or lag["rot_err_deg"] > 25.0:
                    raise ValueError(f"UMI {s} tracking lag too large")
                if s in grippers and s not in self._gripping and not pickup_matches(s, grippers[s], current):
                    raise RuntimeError(f"UMI {s} gripper moved during pickup")
            return True

        check_feedback(obs)
        # 许可往返期间状态可能改变。让闭环执行器在收到回执后重读反馈并复核。
        feedback_deadline = None
        if self.live:
            if permit is None:
                raise RuntimeError("Missing live UMI permit")
            if not as_strict_bool(permit(), "permit"):
                if self._executor.is_estopped:
                    raise RuntimeError(self._executor.estop_reason)
                self.release()
                return UmiTick("idle", obs)
            feedback_deadline = time.monotonic_ns() + int(OBS_TIMEOUT_S * 1e9)
            if post_permit_check is not None:
                post_permit_check()
                if time.monotonic_ns() >= feedback_deadline:
                    raise TimeoutError("Post-permit feedback timeout.")

        step = self._executor.validate_and_step(
            obs,
            target_poses=targets,
            target_grippers_01=grippers,
            obs_timeout_s=OBS_TIMEOUT_S,
            publish_permit=check_feedback,
            command_deadline_mono_ns=deadline,
            feedback_deadline_mono_ns=feedback_deadline,
        )
        if not step.accepted:
            raise RuntimeError(step.rejection_reason)
        self._gripping.update(grippers)
        return UmiTick("tracking", obs, step, tuple(grippers))
