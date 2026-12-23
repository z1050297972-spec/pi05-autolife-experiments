"""余弦缓动前置过渡（preroll）、``SafeMotionExecutor`` 闭环步进执行与隔帧反号压力测试。"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from relative_pose.chunk_composition import compose_step_deltas_to_chunk_anchored
from relative_pose.local_action_delta import compute_local_delta_se3, pack_bimanual_action_20d
from relative_pose.camera_relative_state import encode_robot_observation_state_20d, unpack_state_20d
from relative_pose.canonical_frame import autolife_wrist_to_canonical
from rigid_body.arm_ik_7dof import Autolife7DofArmIK
from rigid_body.gripper_four_bar import AutolifeGripperKinematics
from rigid_body.urdf_loader import load_urdf_kinematics
from robot_safety import (
    ActionChunkInput,
    ArmSide,
    CanonicalEStar20DAdapter,
    DEFAULT_GRIPPER_MAPPER,
    ObservationReadError,
    SafeMotionExecutor,
    SafetyConfig,
    VALID_ARM_SIDES,
)
from se3_math.axis_angle import axis_angle_to_rotmat, rotmat_to_rotvec
from se3_math.se3_transform import invert_se3, make_se3
from verification.e2e_sim.curve_builder import verify_quat_stream_continuity
from verification.e2e_sim.sim_clock import VirtualClock, req_strict_int, se3_error_tuple
from verification.e2e_sim.upstream_gates import build_chunk_anchored_window
from verification.e2e_sim.urdf_sim_backend import AutolifeUrdfSimBackend

__all__ = [
    "build_preroll_step_deltas",
    "run_closed_loop_execution",
    "run_quat_flip_stress_test",
]


def build_preroll_step_deltas(
    T_E_start: Mapping[ArmSide, np.ndarray],
    g_start: Mapping[ArmSide, float],
    T_E_target: Mapping[ArmSide, np.ndarray],
    g_target: Mapping[ArmSide, float],
    n_steps: int,
) -> tuple[np.ndarray, dict[ArmSide, list[np.ndarray]], dict[ArmSide, list[float]]]:
    """构造从真机初始双臂位姿平滑过渡到任务起手位姿的余弦缓动 20D canonical E* 局部步进增量。"""
    ns = req_strict_int(n_steps, "preroll_steps", min_val=0, max_val=200)
    T_seq: dict[ArmSide, list[np.ndarray]] = {s: [T_E_start[s].copy()] for s in VALID_ARM_SIDES}
    g_seq: dict[ArmSide, list[float]] = {s: [float(g_start[s])] for s in VALID_ARM_SIDES}
    if ns == 0:
        return np.zeros((0, 20), dtype=np.float64), T_seq, g_seq

    prep_steps = np.zeros((ns, 20), dtype=np.float64)
    rel_rv: dict[ArmSide, np.ndarray] = {}
    rel_ang: dict[ArmSide, float] = {}
    for s in VALID_ARM_SIDES:
        rv = rotmat_to_rotvec(T_E_start[s][:3, :3].T @ T_E_target[s][:3, :3])
        rel_rv[s] = rv
        rel_ang[s] = float(np.linalg.norm(rv))

    for k in range(1, ns + 1):
        u = float(k) / float(ns)
        alpha = 0.5 * (1.0 - math.cos(math.pi * u))
        dT: dict[ArmSide, np.ndarray] = {}
        g_cur: dict[ArmSide, float] = {}
        for s in VALID_ARM_SIDES:
            p_k = (1.0 - alpha) * T_E_start[s][:3, 3] + alpha * T_E_target[s][:3, 3]
            ang = rel_ang[s]
            if ang > 1e-12:
                R_k = T_E_start[s][:3, :3] @ axis_angle_to_rotmat(rel_rv[s] / ang, alpha * ang)
            else:
                R_k = T_E_start[s][:3, :3].copy()
            T_k = make_se3(R_k, p_k)
            dT[s] = compute_local_delta_se3(T_seq[s][-1], T_k)
            T_seq[s].append(T_k)
            gv = (1.0 - alpha) * float(g_start[s]) + alpha * float(g_target[s])
            g_cur[s] = gv
            g_seq[s].append(gv)
        prep_steps[k - 1] = pack_bimanual_action_20d(dT["left"], g_cur["left"], dT["right"], g_cur["right"])
    return prep_steps, T_seq, g_seq


def run_closed_loop_execution(
    *,
    urdf_path: Path,
    ik_solver: Autolife7DofArmIK,
    gripper_kin: AutolifeGripperKinematics,
    adapter: CanonicalEStar20DAdapter,
    cfg_s5: SafetyConfig,
    valid_ref: str,
    nk: np.ndarray,
    merged_extra_deg: Mapping[str, float],
    T_C_B_indep: np.ndarray,
    states: np.ndarray,
    T_B_E_ref: Mapping[ArmSide, list[np.ndarray]],
    T_B_W_ref: Mapping[ArmSide, list[np.ndarray]],
    g_ref: Mapping[ArmSide, list[float]],
    chunks_composed: Sequence[tuple[int, int, np.ndarray]],
    n_prep: int,
    init_pose_data: Mapping[str, Any] | None,
    hz_val: float,
) -> tuple[
    AutolifeUrdfSimBackend,
    VirtualClock,
    dict[ArmSide, list[np.ndarray]],
    dict[ArmSide, list[float]],
    dict[str, Any],
]:
    """执行 Phase 1（实机初姿平滑前置过渡）+ Phase 2（``SafeMotionExecutor`` 闭环 chunks 与每边界重编码核验）。"""
    clock = VirtualClock()
    kin_urdf = load_urdf_kinematics(urdf_path)
    prep_steps_20d: np.ndarray | None = None
    if n_prep > 0:
        assert init_pose_data is not None
        init_q_rad: dict[ArmSide, np.ndarray] = {
            s: np.radians(init_pose_data["arm_rest_deg"][s]) for s in VALID_ARM_SIDES
        }
        init_T_wrist_start: dict[ArmSide, np.ndarray] = {s: ik_solver.fk(s, init_q_rad[s]) for s in VALID_ARM_SIDES}
        init_T_E_start: dict[ArmSide, np.ndarray] = {
            s: autolife_wrist_to_canonical(init_T_wrist_start[s], s, reference=valid_ref) for s in VALID_ARM_SIDES
        }
        init_g_start: dict[ArmSide, float] = dict(init_pose_data["initial_gripper_01"])
        prep_steps_20d, prep_T_E_ref, prep_g_ref = build_preroll_step_deltas(
            init_T_E_start,
            init_g_start,
            {s: T_B_E_ref[s][0] for s in VALID_ARM_SIDES},
            {s: g_ref[s][0] for s in VALID_ARM_SIDES},
            n_prep,
        )
        backend = AutolifeUrdfSimBackend(
            ik_solver,
            gripper_kin,
            initial_T_wrist=init_T_wrist_start,
            initial_gripper_01=init_g_start,
            initial_q_rad=init_q_rad,
            neck_deg=nk,
            clock=clock,
            gripper_mapper=DEFAULT_GRIPPER_MAPPER,
            read_only=False,
            inject_feedback_quat_flip=False,
        )
        full_T_E_ref: dict[ArmSide, list[np.ndarray]] = {
            s: prep_T_E_ref[s][:-1] + T_B_E_ref[s] for s in VALID_ARM_SIDES
        }
        full_g_ref: dict[ArmSide, list[float]] = {s: prep_g_ref[s][:-1] + g_ref[s] for s in VALID_ARM_SIDES}
    else:
        backend = AutolifeUrdfSimBackend(
            ik_solver,
            gripper_kin,
            initial_T_wrist={"left": T_B_W_ref["left"][0], "right": T_B_W_ref["right"][0]},
            initial_gripper_01={"left": g_ref["left"][0], "right": g_ref["right"][0]},
            neck_deg=nk,
            clock=clock,
            gripper_mapper=DEFAULT_GRIPPER_MAPPER,
            read_only=False,
            inject_feedback_quat_flip=False,
        )
        full_T_E_ref = dict(T_B_E_ref)
        full_g_ref = dict(g_ref)

    stats: dict[str, Any] = {
        "chunk_boundary_inter_pos_mm": [],
        "chunk_boundary_inter_rot_deg": [],
        "chunk_boundary_cam_pos_mm": [],
        "chunk_boundary_cam_rot_deg": [],
        "chunk_boundary_grip_errs": [],
        "total_executed": 0,
        "total_published": 0,
        "total_clamped": 0,
        "total_rejected": 0,
        "total_partial": 0,
        "aborted_chunks": 0,
        "estop_seen": False,
        "estop_reason": None,
        "preroll_published": 0,
        "preroll_clamped": 0,
        "preroll_aborted": False,
    }

    with SafeMotionExecutor(
        cfg_s5,
        backend=backend,
        adapters={"canonical_e_star_20d": adapter},
        gripper_mapper=DEFAULT_GRIPPER_MAPPER,
        monotonic_ns_fn=clock.monotonic_ns,
        wall_ns_fn=clock.wall_ns_now,
        sleep_fn=clock.sleep,
    ) as executor:
        next_frame_seq = 0
        if n_prep > 0 and prep_steps_20d is not None:
            for p_idx in range(n_prep):
                if p_idx > 0:
                    clock.sleep(1.0 / hz_val)
                try:
                    prep_obs = executor.read_observation(timeout_s=1.0)
                    prep_anchored = compose_step_deltas_to_chunk_anchored(
                        prep_steps_20d[p_idx : p_idx + 1], clip_gripper=False
                    )
                    prep_rep = executor.execute_chunk(
                        ActionChunkInput(
                            frame_seq=next_frame_seq,
                            anchor_obs=prep_obs,
                            raw_chunk=prep_anchored,
                            action_semantics="canonical_e_star_20d",
                        ),
                        k_exec=1,
                        hz=hz_val,
                    )
                    next_frame_seq += 1
                    stats["total_executed"] += prep_rep.executed_steps
                    stats["total_published"] += prep_rep.published_steps
                    stats["total_clamped"] += prep_rep.clamped_steps
                    stats["total_rejected"] += prep_rep.rejected_steps
                    stats["total_partial"] += prep_rep.partial_publish_steps
                    stats["preroll_published"] += prep_rep.published_steps
                    stats["preroll_clamped"] += prep_rep.clamped_steps
                    if (
                        prep_rep.aborted
                        or prep_rep.estop_active
                        or prep_rep.clamped_steps > 0
                        or prep_rep.rejected_steps > 0
                        or prep_rep.partial_publish_steps > 0
                    ):
                        stats["preroll_aborted"] = True
                        if prep_rep.aborted:
                            stats["aborted_chunks"] += 1
                        if prep_rep.estop_active:
                            stats["estop_seen"] = True
                            stats["estop_reason"] = prep_rep.estop_reason
                        break
                except (RuntimeError, ObservationReadError) as exc:
                    stats["preroll_aborted"] = True
                    stats["aborted_chunks"] += 1
                    stats["estop_seen"] = bool(executor.is_estopped)
                    stats["estop_reason"] = executor.estop_reason or str(exc)
                    break

        for chunk_idx, (t0, k_req, raw_chunk) in enumerate(chunks_composed):
            if stats["preroll_aborted"]:
                break
            if chunk_idx > 0 or n_prep > 0:
                clock.sleep(1.0 / hz_val)
            try:
                live_obs = executor.read_observation(timeout_s=1.0)
            except (RuntimeError, ObservationReadError) as exc:
                stats["aborted_chunks"] += 1
                stats["estop_seen"] = bool(executor.is_estopped)
                stats["estop_reason"] = executor.estop_reason or str(exc)
                break

            reencoded_st = encode_robot_observation_state_20d(
                live_obs,
                mode="umi_ego",
                kin=kin_urdf,
                neck_deg_fallback=nk,
                extra_joints_deg=dict(merged_extra_deg) or None,
                reference=valid_ref,
            )
            unp_re = unpack_state_20d(reencoded_st)
            H_live = invert_se3(unp_re["left"][0]) @ unp_re["right"][0]
            unp_pq = unpack_state_20d(states[t0])
            H_pq = invert_se3(unp_pq["left"][0]) @ unp_pq["right"][0]
            pe_h, re_h = se3_error_tuple(H_pq, H_live)
            stats["chunk_boundary_inter_pos_mm"].append(pe_h)
            stats["chunk_boundary_inter_rot_deg"].append(re_h)
            for side in VALID_ARM_SIDES:
                pe_c, re_c = se3_error_tuple(T_C_B_indep @ T_B_E_ref[side][t0], unp_re[side][0])
                stats["chunk_boundary_cam_pos_mm"].append(pe_c)
                stats["chunk_boundary_cam_rot_deg"].append(re_c)
            stats["chunk_boundary_grip_errs"].append(
                max(abs(unp_re["left"][1] - unp_pq["left"][1]), abs(unp_re["right"][1] - unp_pq["right"][1]))
            )

            rep = executor.execute_chunk(
                ActionChunkInput(
                    frame_seq=next_frame_seq,
                    anchor_obs=live_obs,
                    raw_chunk=raw_chunk,
                    action_semantics="canonical_e_star_20d",
                ),
                k_exec=k_req,
                hz=hz_val,
            )
            next_frame_seq += 1
            stats["total_executed"] += rep.executed_steps
            stats["total_published"] += rep.published_steps
            stats["total_clamped"] += rep.clamped_steps
            stats["total_rejected"] += rep.rejected_steps
            stats["total_partial"] += rep.partial_publish_steps
            if rep.aborted:
                stats["aborted_chunks"] += 1
            if rep.estop_active:
                stats["estop_seen"] = True
                stats["estop_reason"] = rep.estop_reason
            if rep.aborted or rep.estop_active:
                break

    return backend, clock, full_T_E_ref, full_g_ref, stats


def run_quat_flip_stress_test(
    *,
    ik_solver: Autolife7DofArmIK,
    gripper_kin: AutolifeGripperKinematics,
    adapter: CanonicalEStar20DAdapter,
    cfg_s5: SafetyConfig,
    T_B_W_ref: Mapping[ArmSide, Sequence[np.ndarray]],
    g_ref: Mapping[ArmSide, Sequence[float]],
    actions: np.ndarray,
    nk: np.ndarray,
    cs: int,
    ke: int,
    hz_val: float,
) -> tuple[bool, dict[str, Any]]:
    """独立压力测试：注入反馈四元数隔帧反号，核验 ``SafeMotionExecutor`` 依然输出零符号翻转。"""
    n_trans = actions.shape[0] - 1
    flip_clock = VirtualClock()
    flip_backend = AutolifeUrdfSimBackend(
        ik_solver,
        gripper_kin,
        initial_T_wrist={"left": T_B_W_ref["left"][0], "right": T_B_W_ref["right"][0]},
        initial_gripper_01={"left": g_ref["left"][0], "right": g_ref["right"][0]},
        neck_deg=nk,
        clock=flip_clock,
        gripper_mapper=DEFAULT_GRIPPER_MAPPER,
        read_only=False,
        inject_feedback_quat_flip=True,
    )
    flip_k = min(ke, n_trans)
    flip_chunk, _ = build_chunk_anchored_window(actions, 0, cs)
    with SafeMotionExecutor(
        cfg_s5,
        backend=flip_backend,
        adapters={"canonical_e_star_20d": adapter},
        gripper_mapper=DEFAULT_GRIPPER_MAPPER,
        monotonic_ns_fn=flip_clock.monotonic_ns,
        wall_ns_fn=flip_clock.wall_ns_now,
        sleep_fn=flip_clock.sleep,
    ) as flip_ex:
        try:
            flip_obs0 = flip_ex.read_observation()
            flip_rep = flip_ex.execute_chunk(
                ActionChunkInput(0, flip_obs0, flip_chunk, "canonical_e_star_20d"),
                k_exec=flip_k,
                hz=hz_val,
            )
            flip_aborted = flip_rep.aborted or flip_rep.estop_active
            flip_pub_steps = flip_rep.published_steps
        except (RuntimeError, ObservationReadError):
            flip_aborted = True
            flip_pub_steps = 0
    flip_cont = verify_quat_stream_continuity(flip_backend.published_eef_commands, expected_commands=flip_k)
    ok = (
        not flip_aborted
        and flip_pub_steps == flip_k
        and len(flip_backend.published_eef_commands) == flip_k
        and flip_cont["status"] == "PASS"
    )
    return ok, {
        "status": "PASS" if ok else "FAIL",
        "steps_tested": flip_k,
        "published_steps": flip_pub_steps,
        "continuity": flip_cont,
    }
