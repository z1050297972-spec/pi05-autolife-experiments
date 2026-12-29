"""从同一复位快照展开局部块动作，始终使用虚拟时钟和 URDF 机器人。"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from embodiment_specs import (
    VALID_ARM_SIDES,
    autolife_wrist_to_canonical,
    get_autolife_T_robot_from_e_star,
)
from gripper_mapping import DEFAULT_AUTOLIFE_GRIPPER_MAPPER
from inference.configs.loader import DEFAULT_ROBOT_CONFIG_PATH, load_config_mapping
from policy_contract import (
    EXPECTED_ACTION_SEMANTICS,
    rollout_action_chunk_on_autolife,
    unpack_bimanual_action_20d,
)
from robot_posture.config_loader import load_arm_jerk_limits_deg_s3
from robot_posture.rollout_init_pose import (
    DEFAULT_INIT_POSE_JSON,
    load_rollout_init_pose_json,
)
from robot_safety import (
    ActionChunkInput,
    CanonicalEStar20DAdapter,
    ExecutionMode,
    SafeMotionExecutor,
    SafetyConfig,
)
from se3_math import as_finite_float, as_strict_bool

from verification.e2e_sim import (
    AutolifeUrdfSimBackend,
    VirtualClock,
    make_autolife_arm_ik,
    make_autolife_gripper_kinematics,
)
from verification.e2e_sim.upstream_gates import verify_init_pose_fk


@dataclass
class Simulation:
    frames: list[dict[str, Any]]
    source_ticks: list[int]
    clamped_steps: int
    stop_reason: str | None
    plan_stop_reason: str | None
    planned: dict[str, np.ndarray]
    actual: dict[str, np.ndarray]
    arm_speed_ratio: dict[str, float]
    gripper_speed_ratio: dict[str, float]
    max_joint_jerk_ratio: float | None
    max_step_m: float
    max_rot_deg: float
    max_gripper_step_01: float
    wrist_clamped_steps: int
    gripper_clamped_steps: int


def simulate(
    chunks: Sequence[np.ndarray],
    *,
    init_pose_json: Path = DEFAULT_INIT_POSE_JSON,
    hz: float,
    adaptive_substeps: bool = False,
) -> Simulation:
    """每块相对当前双腕执行一次。仅通过模拟后端的反馈推进机器人。"""
    hz = as_finite_float(hz, "hz", min_val=0.5, max_val=100.0)
    as_strict_bool(adaptive_substeps, "adaptive_substeps")
    initial = load_rollout_init_pose_json(init_pose_json)
    # 旧快照记录标定上限，新快照记录控制器可达的全开值。
    full_open = DEFAULT_AUTOLIFE_GRIPPER_MAPPER.command_target_01(1.0)
    if any(initial["initial_gripper_01"][s] not in (1.0, full_open) for s in VALID_ARM_SIDES):
        raise ValueError("回放起手快照必须双爪全开。")
    solver = make_autolife_arm_ik(
        neck_deg=initial["neck_deg"], base_body_joints_deg=initial["leg_waist_deg"],
        arm_rest_deg=initial["arm_rest_deg"],
    )
    pos, rot, head_pos, head_rot = verify_init_pose_fk(solver, initial)
    if max(pos, head_pos) >= 0.1 or max(rot, head_rot) >= 0.05:
        raise ValueError("起手快照与当前 URDF 正运动学不匹配。")
    q = {s: np.radians(initial["arm_rest_deg"][s]) for s in VALID_ARM_SIDES}
    clock = VirtualClock()
    backend = AutolifeUrdfSimBackend(
        solver, make_autolife_gripper_kinematics(),
        initial_T_wrist={s: solver.fk(s, q[s]) for s in VALID_ARM_SIDES},
        initial_gripper_01=initial["initial_gripper_01"], initial_q_rad=q,
        neck_deg=initial["neck_deg"], clock=clock,
    )
    adapter = CanonicalEStar20DAdapter(
        T_left_robot_from_e_star=get_autolife_T_robot_from_e_star("left"),
        T_right_robot_from_e_star=get_autolife_T_robot_from_e_star("right"),
    )
    limits = load_config_mapping(DEFAULT_ROBOT_CONFIG_PATH)["safety"]
    config = SafetyConfig(
        mode=ExecutionMode.CLOSED_LOOP_SAFE, active_arms=VALID_ARM_SIDES,
        install_signal_handlers=False, enable_runtime_kinematic_fuses=True,
        **{k: limits[k] for k in ("max_step_m", "max_rot_deg", "max_gripper_step_01", "ws_min_m", "ws_max_m",
                                   "command_timeout_s", "anchor_max_age_s", "table_height_m", "tracking_stall_pos_err_m",
                                   "tracking_stall_rot_err_deg", "max_consecutive_tracking_stall")},
    )
    clamped = wrist_clamped = gripper_clamped = 0
    source_ticks = [0]
    reason = None
    with SafeMotionExecutor(
        config, backend=backend, adapters={EXPECTED_ACTION_SEMANTICS: adapter},
        monotonic_ns_fn=clock.monotonic_ns, wall_ns_fn=clock.wall_ns_now, sleep_fn=clock.sleep,
    ) as executor:
        anchor = executor.read_observation()
        for seq, chunk in enumerate(chunks):
            request = ActionChunkInput(
                frame_seq=seq, anchor_obs=anchor,
                raw_chunk=chunk, action_semantics=EXPECTED_ACTION_SEMANTICS,
            )
            ticks = range(len(chunk) + 1)
            if adaptive_substeps:
                try:
                    request, ticks = executor.plan_substeps(request, k_exec=len(chunk), hz=hz)
                except (ValueError, OverflowError, RuntimeError) as exc:
                    reason = f"子步规划失败，块 {seq}：{exc}"
                    break
            report = executor.execute_chunk(request, k_exec=ticks[-1], hz=hz)
            start = source_ticks[-1]
            source_ticks.extend(start + t for t in ticks[1:] if t <= report.published_steps)
            clamped += report.clamped_steps
            for step in report.step_results:
                if step.clamped and (step.accepted or step.eef_published):
                    arms = (step.left, step.right)
                    wrist_clamped += any(a.pos_step_clamped or a.rot_step_clamped or a.ws_clamped for a in arms)
                    gripper_clamped += any(a.gripper_step_clamped for a in arms)
            if report.aborted or report.estop_active or report.published_steps != ticks[-1]:
                reason = report.stop_reason or "仿真未完整执行本块"
                break
            # 最后一步的超速同样要读取反馈才会触发保护。
            clock.sleep(1.0 / hz)
            try:
                anchor = executor.read_observation()
            except RuntimeError:
                if not executor.is_estopped:
                    raise
                reason = executor.estop_reason or "反馈触发急停"
                break
    frames = backend.frame_states
    actual, arm_speed, grip_speed = {}, {}, {}
    jerk_ratio = None
    if len(frames) >= 4:
        joints = np.degrees([[frame[s]["q_rad"] for s in VALID_ARM_SIDES] for frame in frames])
        jerk = np.diff(joints, n=3, axis=0) * hz**3
        jerk_ratio = float(np.max(np.abs(jerk) / load_arm_jerk_limits_deg_s3()))
    for s in VALID_ARM_SIDES:
        actual[s] = np.stack([autolife_wrist_to_canonical(frames[t][s]["T_wrist"], s) for t in source_ticks])
        velocity = np.stack([frame[s]["joint_step_rad"] for frame in frames]) * hz
        arm_speed[s] = float(np.max(velocity / solver.arm_velocity_limits_rad_s(s)))
        angles = np.radians([frame[s]["urdf_gripper_deg"] for frame in frames])
        grip_speed[s] = float(np.max(np.abs(np.diff(angles)), initial=0.) * hz / solver.gripper_velocity_limit_rad_s(s))

    # 目标曲线不施加 IK 和限幅，保护停止后只保留录制动作的目标，不补造反馈。
    wrists = {s: frames[0][s]["T_wrist"] for s in VALID_ARM_SIDES}
    planned = {s: [actual[s][0]] for s in VALID_ARM_SIDES}
    plan_reason = None
    for chunk in chunks:
        try:
            result = rollout_action_chunk_on_autolife(wrists["left"], wrists["right"], chunk)
        except ValueError:
            if not reason:
                raise
            for idx, row in enumerate(chunk):
                try:
                    unpack_bimanual_action_20d(row, clip_gripper=True)
                except ValueError as exc:
                    plan_reason = f"第 {len(planned['left']) + idx} 步无法展开：{exc}"
                    break
            else:
                raise
            if idx == 0:
                break
            result = rollout_action_chunk_on_autolife(wrists["left"], wrists["right"], chunk[:idx])
        for s in VALID_ARM_SIDES:
            planned[s].extend(result[s]["T_B_E"][1:])
            wrists[s] = result[s]["T_B_robot"][-1]
        if plan_reason:
            break
    return Simulation(frames, source_ticks, clamped, reason, plan_reason, {s: np.stack(p) for s, p in planned.items()},
                      actual, arm_speed, grip_speed, jerk_ratio, config.max_step_m, config.rotation_step_deg(hz),
                      config.max_gripper_step_01, wrist_clamped, gripper_clamped)
