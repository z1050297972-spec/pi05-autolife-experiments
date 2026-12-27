"""沿用统一起手回放实验的限步与闭环语义，仅实例化离线 URDF 后端。"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from embodiment_specs import VALID_ARM_SIDES
from policy_contract import EXPECTED_ACTION_SEMANTICS, unpack_bimanual_action_20d
from robot_posture.e_star_subdivider import subdivide_bimanual_e_star_delta
from robot_posture.rollout_init_pose import DEFAULT_INIT_POSE_JSON, load_rollout_init_pose_json
from robot_safety import (
    ActionChunkInput, CanonicalEStar20DAdapter, ExecutionMode, SafeMotionExecutor, SafetyConfig,
)
from verification.e2e_sim import AutolifeUrdfSimBackend, VirtualClock, make_autolife_arm_ik
from verification.e2e_sim.dataset_episode_loader import DEFAULT_CHUNK_SIZE, DEFAULT_K_EXEC
from verification.e2e_sim.upstream_gates import build_chunk_anchored_window
from verification.mesh_audit.scene import CollisionScene


@dataclass
class ReplayTrace:
    frames: list[dict]
    source_frames: np.ndarray
    clamped_steps: int
    stop_reason: str | None
    max_ik_pos_mm: float
    max_ik_rot_deg: float
    min_joint_margin_deg: float
    max_speed_ratio: float
    joint_jump: bool

    @property
    def complete(self) -> bool:
        return self.stop_reason is None and len(self.frames) == len(self.source_frames)

    @property
    def faithful(self) -> bool:
        # 后端也会提交未收敛的 IK 帧。使用闭环验收的关节余量和残差标准。
        return (self.complete and not self.clamped_steps and not self.joint_jump
                and self.max_ik_pos_mm < .5 and self.max_ik_rot_deg < .1
                and self.min_joint_margin_deg > .5 and self.max_speed_ratio <= 1.0)


class FixedStartReplay:
    def __init__(self, scene: CollisionScene, init_path: Path = DEFAULT_INIT_POSE_JSON):
        self.scene = scene
        self.init = load_rollout_init_pose_json(init_path, gripper_mapper=scene.mapper)
        cfg = scene.cfg
        model = cfg.autolife_kinematics
        self.hz = cfg.initial_posture_solver.ros2.hz
        self.ik = make_autolife_arm_ik(
            model.model_urdf_path, neck_deg=self.init["neck_deg"], base_body_joints_deg=self.init["leg_waist_deg"],
            arm_rest_deg=self.init["arm_rest_deg"],
        )
        self.q0 = {s: np.radians(self.init["arm_rest_deg"][s]) for s in VALID_ARM_SIDES}
        self.wr0 = {s: self.ik.fk(s, self.q0[s]) for s in VALID_ARM_SIDES}
        self.tools = {s: cfg.T_wrist_from_e_star(s) for s in VALID_ARM_SIDES}
        self.safety = SafetyConfig(
            mode=ExecutionMode.CLOSED_LOOP_SAFE, active_arms=VALID_ARM_SIDES, install_signal_handlers=False,
            enable_runtime_kinematic_fuses=True, ws_min_m=tuple(model.ws_min_m), ws_max_m=tuple(model.ws_max_m),
            table_height_m=scene.table_origin[2], min_bimanual_tip_sep_m=model.min_bimanual_tip_sep_m,
            ws_entry_tol_m=0.,
        )
        # 保持与统一起手实验一致，按标定曲线最陡的一段预留 5% 夹爪速度余量。
        gap_caps = []
        for side in VALID_ARM_SIDES:
            dg, da = np.diff(scene.gripper.gap_to_master_rad_curve(side).knots, axis=0).T
            gap_caps.append(.95 * self.ik.gripper_velocity_limit_rad_s(side) / self.hz / np.max(np.abs(da / dg)))
        self.limits = dict(max_wrist_substep_m=.006, max_rot_substep_deg=1.6,
                           max_gripper_substep_m=float(min(gap_caps)), max_open_m=scene.mapper.max_open_m)

    def _substeps(self, actions: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        mapper = self.scene.mapper
        gaps = [mapper.gripper_01_to_opening_m(self.init["initial_gripper_01"][s]) for s in VALID_ARM_SIDES]
        wrists = self.wr0
        source = [0.]
        steps = []
        for k, row in enumerate(actions[:-1]):
            pair = unpack_bimanual_action_20d(row)
            targets = [mapper.clamp_opening_m(pair[s][1], clip=True) for s in VALID_ARM_SIDES]
            sub = subdivide_bimanual_e_star_delta(
                wrists["left"], wrists["right"], *gaps,
                T_wrist_from_e_star_left=self.tools["left"], T_wrist_from_e_star_right=self.tools["right"],
                dT_e_star_left=pair["left"][0], dT_e_star_right=pair["right"][0],
                g_left_target=targets[0], g_right_target=targets[1], **self.limits,
            )
            steps.extend(sub.step_deltas_20d)
            source.extend(k + sub.alphas)
            wrists = {s: sub.wrist_targets_se3[s][-1] for s in VALID_ARM_SIDES}
            gaps = targets
        steps.append(actions[-1])  # 分块接口需要末帧占位，不执行该行。
        return np.stack(steps), np.asarray(source)

    def run(self, actions: np.ndarray, *, chunk_size: int = DEFAULT_CHUNK_SIZE,
            k_exec: int = DEFAULT_K_EXEC) -> ReplayTrace:
        if len(actions) < 2 or not 1 <= k_exec <= chunk_size:
            raise ValueError("Expected a non-empty trajectory and valid execution window")
        steps, source = self._substeps(actions)
        clock = VirtualClock()
        backend = AutolifeUrdfSimBackend(
            self.ik, self.scene.gripper, initial_q_rad=self.q0, initial_T_wrist=self.init["measured_T_wrist"],
            initial_gripper_01=self.init["initial_gripper_01"], neck_deg=self.init["neck_deg"],
            clock=clock, gripper_mapper=self.scene.mapper,
        )
        adapter = CanonicalEStar20DAdapter(
            T_left_robot_from_e_star=self.tools["left"], T_right_robot_from_e_star=self.tools["right"],
            couple_step_limits=True, gripper_mapper=self.scene.mapper,
        )
        clamped = 0
        stop = None
        with SafeMotionExecutor(
            self.safety, backend=backend, adapters={EXPECTED_ACTION_SEMANTICS: adapter},
            gripper_mapper=self.scene.mapper, monotonic_ns_fn=clock.monotonic_ns,
            wall_ns_fn=clock.wall_ns_now, sleep_fn=clock.sleep,
        ) as executor:
            for seq, k in enumerate(range(0, len(steps) - 1, k_exec)):
                chunk, remaining = build_chunk_anchored_window(steps, k, chunk_size)
                clock.sleep(1 / self.hz)
                try:
                    obs = executor.read_observation(timeout_s=1.)
                    report = executor.execute_chunk(
                        ActionChunkInput(seq, obs, chunk, action_semantics=EXPECTED_ACTION_SEMANTICS),
                        k_exec=min(remaining, k_exec), hz=self.hz,
                    )
                except RuntimeError as exc:
                    stop = str(exc)
                    break
                clamped += report.clamped_steps
                if report.aborted or report.estop_active or report.rejected_steps or report.partial_publish_steps:
                    stop = report.stop_reason or next((s.rejection_reason for s in report.step_results
                                                       if s.rejection_reason), "execution interrupted")
                    break
        frames = backend.frame_states
        if len(backend.published_gripper_commands) != len(frames) - 1:
            stop = stop or "partial gripper command"
        ratios = [0.]
        for side in VALID_ARM_SIDES:
            dq = np.array([f[side]["joint_step_rad"] for f in frames])
            dg = np.diff(np.radians([f[side]["urdf_gripper_deg"] for f in frames]))
            ratios.extend([np.max(dq * self.hz / self.ik.arm_velocity_limits_rad_s(side)),
                           np.max(abs(dg), initial=0.) * self.hz / self.ik.gripper_velocity_limit_rad_s(side)])
        arms = [f[side] for f in frames for side in VALID_ARM_SIDES]
        return ReplayTrace(
            frames, source, clamped, stop,
            max(a["pos_err_mm"] for a in arms), max(a["rot_err_deg"] for a in arms),
            min(a["min_limit_margin_deg"] for a in arms), float(max(ratios)),
            any(a["max_joint_step_deg"] >= self.safety.max_measured_joint_step_deg for a in arms),
        )
