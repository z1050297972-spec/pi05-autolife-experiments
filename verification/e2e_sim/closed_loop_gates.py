"""前置过渡、闭环追踪、URDF 速度限位与工作空间门禁评估，产出 Stage 4 & Stage 5 量化验收报告。"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from relative_pose.camera_relative_state import encode_robot_observation_state_20d, unpack_state_20d
from relative_pose.canonical_frame import autolife_wrist_to_canonical
from rigid_body.arm_ik_7dof import Autolife7DofArmIK
from rigid_body.urdf_loader import load_urdf_kinematics
from robot_safety import (
    ArmSide,
    DEFAULT_GRIPPER_MAPPER,
    REQUIRED_EEF_COMMAND_KEYS,
    RobotObservation,
    SafetyConfig,
    VALID_ARM_SIDES,
)
from se3_math.se3_transform import invert_se3
from verification.e2e_sim.curve_builder import verify_quat_stream_continuity
from verification.e2e_sim.sim_clock import se3_error_tuple

__all__ = [
    "evaluate_closed_loop_reports",
    "evaluate_preroll_gate",
]


def evaluate_preroll_gate(
    *,
    n_prep: int,
    init_pose_data: Mapping[str, Any] | None,
    frame_states: Sequence[Mapping[str, Any]],
    T_B_E_ref: Mapping[ArmSide, Sequence[np.ndarray]],
    g_ref: Mapping[ArmSide, Sequence[float]],
    valid_ref: str,
    preroll_aborted: bool,
    preroll_published: int,
    preroll_clamped: int,
) -> tuple[bool, dict[str, Any]]:
    """校验前置过渡段起点（100% 实机关节一致）与终点（精确到达 ep0 起手位）。"""
    if n_prep <= 0 or init_pose_data is None:
        return True, {
            "enabled": False,
            "status": "SKIPPED",
            "preroll_steps": 0,
        }

    f0_arm_err_deg = max(
        float(np.max(np.abs(np.degrees(frame_states[0][s]["q_rad"]) - init_pose_data["arm_rest_deg"][s])))
        for s in VALID_ARM_SIDES
    )
    f0_grip_err = max(
        abs(float(frame_states[0][s]["gripper_01"]) - float(init_pose_data["initial_gripper_01"][s]))
        for s in VALID_ARM_SIDES
    )
    if len(frame_states) > n_prep:
        arr_fs = frame_states[n_prep]
        arr_pos_errs, arr_rot_errs, arr_g_errs = [], [], []
        for s in VALID_ARM_SIDES:
            T_e_arr = autolife_wrist_to_canonical(arr_fs[s]["T_wrist"], s, reference=valid_ref)
            pe_a, re_a = se3_error_tuple(T_B_E_ref[s][0], T_e_arr)
            arr_pos_errs.append(pe_a)
            arr_rot_errs.append(re_a)
            arr_g_errs.append(abs(float(arr_fs[s]["gripper_01"]) - g_ref[s][0]))
        arr_pos_mm = max(arr_pos_errs)
        arr_rot_deg = max(arr_rot_errs)
        arr_grip_err = max(arr_g_errs)
    else:
        arr_pos_mm = float("inf")
        arr_rot_deg = float("inf")
        arr_grip_err = float("inf")

    preroll_ok = (
        not preroll_aborted
        and preroll_published == n_prep
        and preroll_clamped == 0
        and f0_arm_err_deg < 1e-5
        and f0_grip_err < 1e-6
        and arr_pos_mm < 0.1
        and arr_rot_deg < 0.05
        and arr_grip_err < 1e-4
    )
    return preroll_ok, {
        "enabled": True,
        "status": "PASS" if preroll_ok else "FAIL",
        "preroll_steps": n_prep,
        "published_steps": preroll_published,
        "clamped_steps": preroll_clamped,
        "frame0_arm_joint_max_err_deg": round(f0_arm_err_deg, 6),
        "frame0_gripper_max_err": round(f0_grip_err, 6),
        "arrival_at_ep0_max_pos_err_mm": round(arr_pos_mm, 6) if math.isfinite(arr_pos_mm) else None,
        "arrival_at_ep0_max_rot_err_deg": round(arr_rot_deg, 6) if math.isfinite(arr_rot_deg) else None,
        "arrival_at_ep0_max_grip_err": round(arr_grip_err, 6) if math.isfinite(arr_grip_err) else None,
    }


def evaluate_closed_loop_reports(
    *,
    urdf_path: Path,
    ik_solver: Autolife7DofArmIK,
    cfg_s5: SafetyConfig,
    valid_ref: str,
    hz_val: float,
    nk: np.ndarray,
    shift_m: np.ndarray,
    merged_extra_deg: Mapping[str, float],
    init_pose_data: Mapping[str, Any] | None,
    init_pose_fk_errs: tuple[float | None, float | None, float | None, float | None],
    t_bc_parity_max: float,
    T_C_B_indep: np.ndarray,
    st0_unshifted_max_diff: float,
    fk_parity_max_m: float,
    n_prep: int,
    n_frames: int,
    n_chunks: int,
    states: np.ndarray,
    T_B_E_ref: Mapping[ArmSide, Sequence[np.ndarray]],
    g_ref: Mapping[ArmSide, Sequence[float]],
    full_T_E_ref: Mapping[ArmSide, Sequence[np.ndarray]],
    full_g_ref: Mapping[ArmSide, Sequence[float]],
    frame_states: Sequence[Mapping[str, Any]],
    pub_eef: Sequence[Mapping[str, Any]],
    pub_grip: Sequence[Mapping[str, Any]],
    exec_stats: Mapping[str, Any],
    flip_stress_ok: bool,
    flip_stress_report: Mapping[str, Any],
    wall_ns_now: int,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """汇总全序列闭环追踪误差、URDF 速度限位、工作空间盒与终帧重编码，产出 Stage 4 & 5 报告。"""
    n_trans = n_frames - 1
    n_total_frames = n_prep + n_frames
    n_total_trans = n_prep + n_trans

    e2e_tip_pos_err_mm: dict[ArmSide, list[float]] = {"left": [], "right": []}
    e2e_tip_rot_err_deg: dict[ArmSide, list[float]] = {"left": [], "right": []}
    e2e_grip_err: dict[ArmSide, list[float]] = {"left": [], "right": []}
    ik_pos_err_mm: dict[ArmSide, list[float]] = {"left": [], "right": []}
    ik_rot_err_deg: dict[ArmSide, list[float]] = {"left": [], "right": []}
    ik_max_dq_deg: dict[ArmSide, list[float]] = {"left": [], "right": []}
    ik_min_margin_deg: dict[ArmSide, list[float]] = {"left": [], "right": []}
    wrist_xyz_all: dict[ArmSide, list[np.ndarray]] = {"left": [], "right": []}
    motor_deg_all: dict[ArmSide, list[float]] = {"left": [], "right": []}
    urdf_grip_deg_all: dict[ArmSide, list[float]] = {"left": [], "right": []}
    arm_vel_ratio_max: dict[ArmSide, float] = {"left": 0.0, "right": 0.0}
    arm_vel_exceed_count: dict[ArmSide, int] = {"left": 0, "right": 0}
    grip_vel_max_rad_s: dict[ArmSide, float] = {"left": 0.0, "right": 0.0}
    grip_vel_exceed_count: dict[ArmSide, int] = {"left": 0, "right": 0}
    ws_min = np.asarray(cfg_s5.ws_min_m, dtype=np.float64)
    ws_max = np.asarray(cfg_s5.ws_max_m, dtype=np.float64)

    for idx_f, fs in enumerate(frame_states):
        if idx_f >= n_total_frames:
            break
        for side in VALID_ARM_SIDES:
            sd = fs[side]
            T_w = sd["T_wrist"]
            T_e_ach = autolife_wrist_to_canonical(T_w, side, reference=valid_ref)
            pe, re = se3_error_tuple(full_T_E_ref[side][idx_f], T_e_ach)
            e2e_tip_pos_err_mm[side].append(pe)
            e2e_tip_rot_err_deg[side].append(re)
            e2e_grip_err[side].append(abs(float(sd["gripper_01"]) - full_g_ref[side][idx_f]))
            ik_pos_err_mm[side].append(float(sd["pos_err_mm"]))
            ik_rot_err_deg[side].append(float(sd["rot_err_deg"]))
            ik_max_dq_deg[side].append(float(sd["max_joint_step_deg"]))
            ik_min_margin_deg[side].append(float(sd["min_limit_margin_deg"]))
            wrist_xyz_all[side].append(T_w[:3, 3].copy())
            motor_deg_all[side].append(float(sd["motor_deg"]))
            urdf_grip_deg_all[side].append(float(sd["urdf_gripper_deg"]))

            if idx_f > 0:
                arm_vels = np.asarray(sd["joint_step_rad"], dtype=np.float64) * hz_val
                arm_lims = ik_solver.arm_velocity_limits_rad_s(side)
                arm_vel_ratio_max[side] = max(arm_vel_ratio_max[side], float(np.max(arm_vels / arm_lims)))
                if np.any(arm_vels > arm_lims + 1e-9):
                    arm_vel_exceed_count[side] += 1

                prev_g_deg = float(frame_states[idx_f - 1][side]["urdf_gripper_deg"])
                g_vel_rad_s = abs(math.radians(float(sd["urdf_gripper_deg"]) - prev_g_deg)) * hz_val
                grip_vel_max_rad_s[side] = max(grip_vel_max_rad_s[side], g_vel_rad_s)
                if g_vel_rad_s > ik_solver.gripper_velocity_limit_rad_s(side) + 1e-9:
                    grip_vel_exceed_count[side] += 1

    preroll_ok, preroll_report = evaluate_preroll_gate(
        n_prep=n_prep,
        init_pose_data=init_pose_data,
        frame_states=frame_states,
        T_B_E_ref=T_B_E_ref,
        g_ref=g_ref,
        valid_ref=valid_ref,
        preroll_aborted=bool(exec_stats["preroll_aborted"]),
        preroll_published=int(exec_stats["preroll_published"]),
        preroll_clamped=int(exec_stats["preroll_clamped"]),
    )

    backend_cmd_counts_ok = (
        len(pub_eef) == n_total_trans and len(pub_grip) == n_total_trans and len(frame_states) == n_total_frames
    )
    backend_grip_cmd_max_err = 0.0
    if backend_cmd_counts_ok:
        for k in range(n_total_trans):
            for side in VALID_ARM_SIDES:
                gk = f"{side}_gripper_target_joints_position"
                if gk not in pub_grip[k]:
                    backend_cmd_counts_ok = False
                    break
                g_cmd_01 = DEFAULT_GRIPPER_MAPPER.motor_deg_to_gripper_01(float(pub_grip[k][gk][0]))
                backend_grip_cmd_max_err = max(backend_grip_cmd_max_err, abs(g_cmd_01 - full_g_ref[side][k + 1]))

    quat_cont = verify_quat_stream_continuity(pub_eef, expected_commands=n_total_trans)
    payload_keys_ok = (len(pub_eef) == n_total_trans) and all(
        set(c.keys()) == set(REQUIRED_EEF_COMMAND_KEYS) for c in pub_eef
    )

    ws_stats: dict[str, Any] = {}
    ws_all_ok = len(frame_states) == n_total_frames
    for side in VALID_ARM_SIDES:
        arr = np.vstack(wrist_xyz_all[side]) if wrist_xyz_all[side] else np.zeros((0, 3), dtype=np.float64)
        in_box = (
            np.all((arr >= ws_min - 1e-9) & (arr <= ws_max + 1e-9), axis=1)
            if len(arr) > 0
            else np.array([], dtype=bool)
        )
        in_cnt = int(np.sum(in_box))
        frac = float(in_cnt / len(arr)) if len(arr) > 0 else 0.0
        ws_all_ok = ws_all_ok and (len(arr) == n_total_frames and in_cnt == len(arr))
        ws_stats[side] = {
            "x_m": [round(float(arr[:, 0].min()), 4), round(float(arr[:, 0].max()), 4)] if len(arr) else [0.0, 0.0],
            "y_m": [round(float(arr[:, 1].min()), 4), round(float(arr[:, 1].max()), 4)] if len(arr) else [0.0, 0.0],
            "z_m": [round(float(arr[:, 2].min()), 4), round(float(arr[:, 2].max()), 4)] if len(arr) else [0.0, 0.0],
            "within_stage5_default_ws_count": in_cnt,
            "total_frames": int(len(arr)),
            "within_stage5_default_ws_fraction": round(frac, 6),
        }

    chunk_boundary_inter_pos_mm = list(exec_stats["chunk_boundary_inter_pos_mm"])
    chunk_boundary_inter_rot_deg = list(exec_stats["chunk_boundary_inter_rot_deg"])
    chunk_boundary_cam_pos_mm = list(exec_stats["chunk_boundary_cam_pos_mm"])
    chunk_boundary_cam_rot_deg = list(exec_stats["chunk_boundary_cam_rot_deg"])
    chunk_boundary_grip_errs = list(exec_stats["chunk_boundary_grip_errs"])
    aborted_chunks = int(exec_stats["aborted_chunks"])
    estop_seen = bool(exec_stats["estop_seen"])
    full_frames_ok = len(frame_states) == n_total_frames

    final_frame_verified = False
    if full_frames_ok and aborted_chunks == 0 and not estop_seen:
        kin_end = load_urdf_kinematics(urdf_path)
        fs_end = frame_states[-1]
        obs_end = RobotObservation(
            ts_ns=wall_ns_now,
            left_pos=fs_end["left"]["T_wrist"][:3, 3].copy(),
            left_quat_xyzw=fs_end["left"]["quat_xyzw"].copy(),
            right_pos=fs_end["right"]["T_wrist"][:3, 3].copy(),
            right_quat_xyzw=fs_end["right"]["quat_xyzw"].copy(),
            left_gripper_01=float(fs_end["left"]["gripper_01"]),
            right_gripper_01=float(fs_end["right"]["gripper_01"]),
            neck_deg=nk.copy(),
        )
        re_end = encode_robot_observation_state_20d(
            obs_end,
            mode="umi_ego",
            kin=kin_end,
            neck_deg_fallback=nk,
            extra_joints_deg=dict(merged_extra_deg) or None,
            reference=valid_ref,
        )
        unp_end = unpack_state_20d(re_end)
        unp_pq_end = unpack_state_20d(states[-1])
        pe_he, re_he = se3_error_tuple(
            invert_se3(unp_pq_end["left"][0]) @ unp_pq_end["right"][0],
            invert_se3(unp_end["left"][0]) @ unp_end["right"][0],
        )
        chunk_boundary_inter_pos_mm.append(pe_he)
        chunk_boundary_inter_rot_deg.append(re_he)
        for side in VALID_ARM_SIDES:
            pe_ce, re_ce = se3_error_tuple(T_C_B_indep @ T_B_E_ref[side][-1], unp_end[side][0])
            chunk_boundary_cam_pos_mm.append(pe_ce)
            chunk_boundary_cam_rot_deg.append(re_ce)
        chunk_boundary_grip_errs.append(
            max(abs(unp_end["left"][1] - unp_pq_end["left"][1]), abs(unp_end["right"][1] - unp_pq_end["right"][1]))
        )
        final_frame_verified = True

    all_boundaries_checked = (
        len(chunk_boundary_inter_pos_mm) == n_chunks + 1
        and final_frame_verified
        and full_frames_ok
        and ws_all_ok
    )
    s4_cam_pos = max(chunk_boundary_cam_pos_mm) if chunk_boundary_cam_pos_mm else float("inf")
    s4_cam_rot = max(chunk_boundary_cam_rot_deg) if chunk_boundary_cam_rot_deg else float("inf")
    s4_inter_pos = max(chunk_boundary_inter_pos_mm) if chunk_boundary_inter_pos_mm else float("inf")
    s4_inter_rot = max(chunk_boundary_inter_rot_deg) if chunk_boundary_inter_rot_deg else float("inf")
    s4_grip_err = max(chunk_boundary_grip_errs) if chunk_boundary_grip_errs else float("inf")

    init_pose_fk_err_mm, init_pose_fk_rot_err_deg, init_pose_head_fk_err_mm, init_pose_head_fk_rot_err_deg = (
        init_pose_fk_errs
    )
    init_pose_ok = init_pose_fk_err_mm is None or (
        init_pose_fk_err_mm < 0.1
        and init_pose_fk_rot_err_deg is not None
        and init_pose_fk_rot_err_deg < 0.05
        and init_pose_head_fk_err_mm is not None
        and init_pose_head_fk_err_mm < 0.1
        and init_pose_head_fk_rot_err_deg is not None
        and init_pose_head_fk_rot_err_deg < 0.05
    )
    s4_ok = (
        init_pose_ok
        and preroll_ok
        and t_bc_parity_max < 1e-12
        and st0_unshifted_max_diff < 1e-5
        and all_boundaries_checked
        and s4_inter_pos < 0.5
        and s4_inter_rot < 0.05
        and s4_cam_pos < 0.5
        and s4_cam_rot < 0.05
        and s4_grip_err < 1e-4
    )
    stage_4_report: dict[str, Any] = {
        "status": "PASS" if s4_ok else "FAIL",
        "init_pose_json": None if init_pose_data is None else init_pose_data["path"],
        "init_pose_live_fk_max_err_mm": None if init_pose_fk_err_mm is None else round(init_pose_fk_err_mm, 6),
        "init_pose_live_fk_max_rot_err_deg": (
            None if init_pose_fk_rot_err_deg is None else round(init_pose_fk_rot_err_deg, 6)
        ),
        "init_pose_live_head_fk_max_err_mm": (
            None if init_pose_head_fk_err_mm is None else round(init_pose_head_fk_err_mm, 6)
        ),
        "init_pose_live_head_fk_max_rot_err_deg": (
            None if init_pose_head_fk_rot_err_deg is None else round(init_pose_head_fk_rot_err_deg, 6)
        ),
        "preroll_from_init_pose": preroll_report,
        "extra_body_joints_deg": {k: round(float(v), 3) for k, v in merged_extra_deg.items()},
        "neck_deg": [round(float(x), 3) for x in nk],
        "start_ready_offset_m": [round(float(x), 4) for x in shift_m],
        "independent_head_cam_fk_parity_max_abs": t_bc_parity_max,
        "unshifted_frame0_roundtrip_max_abs_diff": st0_unshifted_max_diff,
        "chunk_boundaries_expected": n_chunks + 1,
        "chunk_boundaries_verified": len(chunk_boundary_inter_pos_mm),
        "final_frame_verified": final_frame_verified,
        "closed_loop_camera_frame_max_pos_err_mm": round(s4_cam_pos, 6) if math.isfinite(s4_cam_pos) else None,
        "closed_loop_camera_frame_max_rot_err_deg": round(s4_cam_rot, 6) if math.isfinite(s4_cam_rot) else None,
        "closed_loop_inter_arm_max_pos_err_mm": round(s4_inter_pos, 6) if math.isfinite(s4_inter_pos) else None,
        "closed_loop_inter_arm_max_rot_err_deg": round(s4_inter_rot, 6) if math.isfinite(s4_inter_rot) else None,
        "closed_loop_gripper_max_abs_diff": round(s4_grip_err, 6) if math.isfinite(s4_grip_err) else None,
        "wrist_workspace_bounds": ws_stats,
    }

    urdf_vel_ok = (
        arm_vel_exceed_count["left"] == 0
        and arm_vel_exceed_count["right"] == 0
        and grip_vel_exceed_count["left"] == 0
        and grip_vel_exceed_count["right"] == 0
    )
    ik_ok = (
        full_frames_ok
        and fk_parity_max_m < 1e-12
        and urdf_vel_ok
        and max(max(ik_pos_err_mm["left"]), max(ik_pos_err_mm["right"])) < 0.5
        and max(max(ik_rot_err_deg["left"]), max(ik_rot_err_deg["right"])) < 0.1
        and max(max(ik_max_dq_deg["left"]), max(ik_max_dq_deg["right"])) < cfg_s5.max_measured_joint_step_deg
        and min(min(ik_min_margin_deg["left"]), min(ik_min_margin_deg["right"])) > 0.5
    )
    e2e_track_ok = (
        full_frames_ok
        and max(max(e2e_tip_pos_err_mm["left"]), max(e2e_tip_pos_err_mm["right"])) < 0.5
        and max(max(e2e_tip_rot_err_deg["left"]), max(e2e_tip_rot_err_deg["right"])) < 0.1
        and max(max(e2e_grip_err["left"]), max(e2e_grip_err["right"])) < 1e-4
    )
    s5_ok = (
        preroll_ok
        and int(exec_stats["total_executed"]) == n_total_trans
        and int(exec_stats["total_published"]) == n_total_trans
        and backend_cmd_counts_ok
        and backend_grip_cmd_max_err < 1e-4
        and int(exec_stats["total_rejected"]) == 0
        and int(exec_stats["total_clamped"]) == 0
        and int(exec_stats["total_partial"]) == 0
        and aborted_chunks == 0
        and not estop_seen
        and payload_keys_ok
        and quat_cont["status"] == "PASS"
        and flip_stress_ok
        and ws_all_ok
        and ik_ok
        and e2e_track_ok
    )
    stage_5_report: dict[str, Any] = {
        "status": "PASS" if s5_ok else "FAIL",
        "execution_mode": cfg_s5.mode.value,
        "active_arms": list(cfg_s5.active_arms),
        "control_hz": hz_val,
        "safety_config_default_ws_min_m": list(cfg_s5.ws_min_m),
        "safety_config_default_ws_max_m": list(cfg_s5.ws_max_m),
        "runtime_kinematic_fuses_enabled": bool(cfg_s5.enable_runtime_kinematic_fuses),
        "preroll_steps": n_prep,
        "task_transitions": n_trans,
        "requested_transitions": n_total_trans,
        "executed_steps": int(exec_stats["total_executed"]),
        "published_steps": int(exec_stats["total_published"]),
        "backend_eef_commands_recorded": len(pub_eef),
        "backend_gripper_commands_recorded": len(pub_grip),
        "backend_gripper_cmd_max_err_01": round(backend_grip_cmd_max_err, 6),
        "clamped_steps": int(exec_stats["total_clamped"]),
        "rejected_steps": int(exec_stats["total_rejected"]),
        "partial_publish_steps": int(exec_stats["total_partial"]),
        "aborted_chunks": aborted_chunks,
        "estop_triggered": estop_seen,
        "estop_reason": exec_stats["estop_reason"],
        "eef_payload_4keys_all_valid": payload_keys_ok,
        "quaternion_continuity": quat_cont,
        "quat_feedback_flip_stress_test": dict(flip_stress_report),
        "ik_7dof_kinematics": {
            "status": "PASS" if ik_ok else "FAIL",
            "fk_parity_vs_stage21_max_abs_m": fk_parity_max_m,
            "urdf_velocity_limits_ok": urdf_vel_ok,
            **{
                side: {
                    "max_pos_err_mm": round(max(ik_pos_err_mm[side]), 6),
                    "max_rot_err_deg": round(max(ik_rot_err_deg[side]), 6),
                    "max_joint_step_deg": round(max(ik_max_dq_deg[side]), 4),
                    "min_limit_margin_deg": round(min(ik_min_margin_deg[side]), 3),
                    "arm_vel_max_limit_ratio": round(arm_vel_ratio_max[side], 4),
                    "arm_vel_exceed_count": arm_vel_exceed_count[side],
                    "gripper_vel_max_rad_s": round(grip_vel_max_rad_s[side], 4),
                    "gripper_vel_limit_rad_s": round(ik_solver.gripper_velocity_limit_rad_s(side), 4),
                    "gripper_vel_exceed_count": grip_vel_exceed_count[side],
                }
                for side in VALID_ARM_SIDES
            },
        },
        "closed_loop_e_star_tracking": {
            "status": "PASS" if e2e_track_ok else "FAIL",
            "left_max_pos_err_mm": round(max(e2e_tip_pos_err_mm["left"]), 6),
            "left_max_rot_err_deg": round(max(e2e_tip_rot_err_deg["left"]), 6),
            "right_max_pos_err_mm": round(max(e2e_tip_pos_err_mm["right"]), 6),
            "right_max_rot_err_deg": round(max(e2e_tip_rot_err_deg["right"]), 6),
            "max_gripper_abs_diff": round(max(max(e2e_grip_err["left"]), max(e2e_grip_err["right"])), 6),
        },
        "gripper_motor_range_deg": {
            "left": [round(min(motor_deg_all["left"]), 2), round(max(motor_deg_all["left"]), 2)],
            "right": [round(min(motor_deg_all["right"]), 2), round(max(motor_deg_all["right"]), 2)],
        },
        "gripper_urdf_master_range_deg": {
            "left": [round(min(urdf_grip_deg_all["left"]), 2), round(max(urdf_grip_deg_all["left"]), 2)],
            "right": [round(min(urdf_grip_deg_all["right"]), 2), round(max(urdf_grip_deg_all["right"]), 2)],
        },
    }

    trace_metrics = {
        "ws_min_m": ws_min,
        "ws_max_m": ws_max,
        "ik_pos_err_mm": ik_pos_err_mm,
        "ik_max_dq_deg": ik_max_dq_deg,
        "motor_deg_all": motor_deg_all,
        "urdf_grip_deg_all": urdf_grip_deg_all,
        "quat_continuity": quat_cont,
    }
    return stage_4_report, stage_5_report, trace_metrics
