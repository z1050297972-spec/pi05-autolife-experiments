"""前置门禁核验（原始同步、URDF SE(3) 与 4 连杆夹爪）、跨源身份绑定、块锚定窗口合成与实机初姿 FK 核验。"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

import numpy as np

from data_pipeline.raw_sync import FilterConfig, align_and_filter_episode
from relative_pose.chunk_composition import compose_step_deltas_to_chunk_anchored
from relative_pose.local_action_delta import (
    compute_local_delta_se3,
    pack_bimanual_action_20d,
    unpack_bimanual_action_20d,
)
from relative_pose.camera_relative_state import unpack_state_20d
from relative_pose.canonical_frame import (
    R_AUTOLIFE_FROM_CANONICAL,
    canonical_to_autolife_wrist,
    get_autolife_canonical_transform,
)
from rigid_body.arm_ik_7dof import Autolife7DofArmIK
from rigid_body.gripper_four_bar import AutolifeGripperKinematics, compute_autolife_translation_offsets
from robot_safety import ArmSide, DEFAULT_GRIPPER_MAPPER, VALID_ARM_SIDES
from se3_math.se3_transform import invert_se3
from verification.e2e_sim import dataset_episode_loader
from verification.e2e_sim.dataset_episode_loader import DEFAULT_PIKA_MAX_OPEN_MM
from verification.e2e_sim.sim_clock import se3_error_tuple

__all__ = [
    "build_chunk_anchored_window",
    "resolve_source_identity",
    "verify_init_pose_fk",
    "verify_stage_1",
    "verify_stage_2",
    "verify_stage_3",
]


def build_chunk_anchored_window(actions: np.ndarray, t0: int, chunk_size: int) -> tuple[np.ndarray, int]:
    """从单步增量序列切片并按 SE(3) 连乘构造长度 ``chunk_size`` 的块锚定增量窗口。"""
    n_trans = actions.shape[0] - 1
    rem = max(0, n_trans - t0)
    if rem == 0:
        raise ValueError(f"No transitions remaining at t0={t0} for N={actions.shape[0]}.")
    take = min(chunk_size, rem)
    step_win = actions[t0 : t0 + take].copy()
    if take < chunk_size:
        hold_row = pack_bimanual_action_20d(np.eye(4), float(step_win[-1, 9]), np.eye(4), float(step_win[-1, 19]))
        step_win = np.vstack([step_win, np.repeat(hold_row[None, :], chunk_size - take, axis=0)])
    return compose_step_deltas_to_chunk_anchored(step_win, clip_gripper=False), rem


def verify_stage_1(raw_episode_dir: Path | str | None, syn_nf: int) -> dict[str, Any]:
    """Stage 1：原始数据多模态同步与连续分段核验。"""
    if raw_episode_dir is None:
        return {
            "status": "PASS",
            "mode": "offline_synthetic",
            "episode_dir": "offline_synthetic",
            "verdict": "SYNTHETIC_PASS",
            "total_ref_frames": syn_nf,
            "kept_frames": syn_nf,
            "kept_ratio": 1.0,
            "n_kept_segments": 1,
            "verdict_reasons": ["Explicit offline synthetic opt-in"],
        }
    raw_p = Path(raw_episode_dir).resolve()
    s1_plan = align_and_filter_episode(raw_p, FilterConfig(mode="umi_ego"))
    s1_ok = s1_plan.verdict in ("PASS", "KEEP", "WARN") and s1_plan.kept_frames > 0 and s1_plan.kept_ratio >= 0.80
    return {
        "status": "PASS" if s1_ok else "FAIL",
        "mode": "umi_ego",
        "episode_dir": str(raw_p),
        "verdict": s1_plan.verdict,
        "total_ref_frames": int(s1_plan.total_ref_frames),
        "kept_frames": int(s1_plan.kept_frames),
        "kept_ratio": round(float(s1_plan.kept_ratio), 4),
        "n_kept_segments": len(s1_plan.kept_segments),
        "verdict_reasons": list(s1_plan.verdict_reasons),
    }


def verify_stage_2(
    urdf_path: Path, valid_ref: str
) -> tuple[dict[str, Any], dict[ArmSide, np.ndarray], AutolifeGripperKinematics]:
    """Stage 2：AutoLife 310 URDF 精确 SE(3) 偏置与 4 连杆夹爪 361 点单调标定。"""
    s22_offsets = compute_autolife_translation_offsets(urdf_path, default_reference=valid_ref)
    T_re: dict[ArmSide, np.ndarray] = {}
    s2_max_t_diff_m = 0.0
    for side in VALID_ARM_SIDES:
        T_s23 = get_autolife_canonical_transform(side, reference=valid_ref)
        t_s22 = np.asarray(
            s22_offsets["arms"][side]["references"][valid_ref]["t_robot_from_canonical_m"], dtype=np.float64
        )
        s2_max_t_diff_m = max(s2_max_t_diff_m, float(np.linalg.norm(T_s23[:3, 3] - t_s22)))
        T_re[side] = T_s23

    gripper_kin = AutolifeGripperKinematics(s22_offsets, gripper_mapper=DEFAULT_GRIPPER_MAPPER)
    grip_mono: dict[str, Any] = {s: gripper_kin.verify_full_361_monotonicity(s) for s in VALID_ARM_SIDES}
    grip_dir_ok = all(grip_mono[s]["status"] == "PASS" for s in VALID_ARM_SIDES)

    R_re = R_AUTOLIFE_FROM_CANONICAL
    r_ortho_err = float(np.max(np.abs(R_re.T @ R_re - np.eye(3))))
    r_det = float(np.linalg.det(R_re))
    s2_ok = s2_max_t_diff_m < 1e-6 and r_ortho_err < 1e-12 and abs(r_det - 1.0) < 1e-12 and grip_dir_ok
    report = {
        "status": "PASS" if s2_ok else "FAIL",
        "reference": valid_ref,
        "urdf_path": str(urdf_path),
        "T_robot_from_e_star_t_mm": {
            s: [round(float(x * 1000.0), 3) for x in T_re[s][:3, 3]] for s in VALID_ARM_SIDES
        },
        "s22_vs_s23_max_t_diff_m": s2_max_t_diff_m,
        "R_robot_from_e_star_ortho_err": r_ortho_err,
        "R_robot_from_e_star_det": r_det,
        "gripper_4bar_direction_ok": grip_dir_ok,
        "gripper_4bar_361pt_check": grip_mono,
    }
    return report, T_re, gripper_kin


def resolve_source_identity(
    *,
    ep_data: Mapping[str, Any],
    raw_episode_dir: Path | str | None,
    lerobot_dataset_dir: Path | str | None,
    pika_exporter_path: Path | str,
    ep_idx: int,
) -> tuple[bool, dict[str, Any], dict[str, Any]]:
    """跨源身份绑定核验（杜绝跨 episode 错配及共模平移绕过）。"""
    states: np.ndarray = ep_data["states"]
    actions: np.ndarray = ep_data["actions"]
    n_frames = int(ep_data["n_frames"])

    if raw_episode_dir is not None and lerobot_dataset_dir is not None:
        he_raw = ep_data["deploy_meta"].get("handeye_yaml")
        if not isinstance(he_raw, str) or not Path(he_raw).is_file():
            raise FileNotFoundError(f"handeye_yaml from deploy_meta not found: {he_raw!r}")
        raw_aligned = dataset_episode_loader.load_raw_episode_aligned_to_exporter(
            Path(raw_episode_dir), handeye_yaml=Path(he_raw), exporter_path=Path(pika_exporter_path)
        )
        n_raw_seg = int(raw_aligned["n_frames"])
        if n_raw_seg != n_frames:
            return False, {
                "status": "FAIL",
                "reason": f"Frame count mismatch: raw_episode={n_raw_seg} vs lerobot ep{ep_idx}={n_frames}",
                "raw_frames": n_raw_seg,
                "lerobot_frames": n_frames,
            }, raw_aligned
        st_diff = float(np.max(np.abs(raw_aligned["recomputed_states_f32"] - states)))
        act_diff = float(np.max(np.abs(raw_aligned["recomputed_actions_f32"] - actions)))
        ok = st_diff < 1e-6 and act_diff < 1e-6
        return ok, {
            "status": "PASS" if ok else "FAIL",
            "raw_frames": n_raw_seg,
            "lerobot_frames": n_frames,
            "state_vs_raw_max_abs_diff": round(st_diff, 8),
            "action_vs_raw_max_abs_diff": round(act_diff, 8),
        }, raw_aligned

    if "raw_aligned" in ep_data:
        return (
            True,
            {"status": "PASS", "mode": "offline_synthetic", "raw_frames": n_frames, "lerobot_frames": n_frames},
            ep_data["raw_aligned"],
        )

    raw_fallback = {
        "n_frames": n_frames,
        "T_W_pika_left": [unpack_state_20d(st)["left"][0] for st in states],
        "T_W_pika_right": [unpack_state_20d(st)["right"][0] for st in states],
        "raw_gripper_mm_left": states[:, 9] * DEFAULT_PIKA_MAX_OPEN_MM,
        "raw_gripper_mm_right": states[:, 19] * DEFAULT_PIKA_MAX_OPEN_MM,
    }
    return (
        True,
        {"status": "PASS", "mode": "synthetic_fallback", "raw_frames": n_frames, "lerobot_frames": n_frames},
        raw_fallback,
    )


def verify_init_pose_fk(
    ik_solver: Autolife7DofArmIK,
    init_pose_data: Mapping[str, Any] | None,
) -> tuple[float | None, float | None, float | None, float | None]:
    """始终以当前生效 ``ik_solver`` 核验实机腕/头 FK，绝不隐藏关节覆盖偏差。"""
    if init_pose_data is None:
        return None, None, None, None
    pos_errs: list[float] = []
    rot_errs: list[float] = []
    for side in VALID_ARM_SIDES:
        T_fk_i = ik_solver.fk(side, np.radians(init_pose_data["arm_rest_deg"][side]))
        for meas_key in ("measured_T_wrist", "raw_T_wrist"):
            pe_i, re_i = se3_error_tuple(init_pose_data[meas_key][side], T_fk_i)
            pos_errs.append(pe_i)
            rot_errs.append(re_i)
    T_head_fk = ik_solver.compute_independent_head_link_pose()
    head_pos_mm, head_rot_deg = se3_error_tuple(init_pose_data["measured_T_head"], T_head_fk)
    return max(pos_errs), max(rot_errs), head_pos_mm, head_rot_deg


def verify_stage_3(
    *,
    ep_data: Mapping[str, Any],
    raw_aligned: Mapping[str, Any],
    source_identity_ok: bool,
    source_identity_info: Mapping[str, Any],
    mapped_0: Mapping[str, Any],
    shift_m: np.ndarray,
    valid_ref: str,
    ep_idx: int,
    cs: int,
    ke: int,
) -> tuple[
    dict[str, Any],
    dict[ArmSide, list[np.ndarray]],
    dict[ArmSide, list[np.ndarray]],
    dict[ArmSide, list[float]],
    list[tuple[int, int, np.ndarray]],
]:
    """Stage 3：构造解析参考轨迹、核验夹爪与单臂增量一致性、合成 chunk_anchored 窗口并验证连乘闭合。"""
    states: np.ndarray = ep_data["states"]
    actions: np.ndarray = ep_data["actions"]
    n_frames = int(ep_data["n_frames"])
    n_trans = n_frames - 1

    T_B_E_ref: dict[ArmSide, list[np.ndarray]] = {"left": [], "right": []}
    T_B_W_ref: dict[ArmSide, list[np.ndarray]] = {"left": [], "right": []}
    g_ref: dict[ArmSide, list[float]] = {"left": [], "right": []}
    for side in VALID_ARM_SIDES:
        T_e = mapped_0[side]["T_B_E_mapped"].copy()
        T_e[:3, 3] = T_e[:3, 3] + shift_m
        T_B_E_ref[side].append(T_e.copy())
        T_B_W_ref[side].append(canonical_to_autolife_wrist(T_e, side, reference=valid_ref))
        g_ref[side].append(float(mapped_0[side]["gripper_01"]))

    action_vs_state_grip_max_diff = 0.0
    per_arm_raw_action_max_pos_mm = 0.0
    per_arm_raw_action_max_rot_deg = 0.0
    for t in range(n_trans):
        ua = unpack_bimanual_action_20d(actions[t])
        us_next = unpack_state_20d(states[t + 1])
        for side in VALID_ARM_SIDES:
            T_e_next = T_B_E_ref[side][-1] @ ua[side][0]
            T_B_E_ref[side].append(T_e_next)
            T_B_W_ref[side].append(canonical_to_autolife_wrist(T_e_next, side, reference=valid_ref))
            g_act = float(ua[side][1])
            g_ref[side].append(g_act)
            action_vs_state_grip_max_diff = max(action_vs_state_grip_max_diff, abs(g_act - float(us_next[side][1])))
            if t + 1 < int(raw_aligned["n_frames"]):
                dT_raw_true = compute_local_delta_se3(
                    raw_aligned[f"T_W_pika_{side}"][t],
                    raw_aligned[f"T_W_pika_{side}"][t + 1],
                )
                pe_a, re_a = se3_error_tuple(dT_raw_true, ua[side][0])
                per_arm_raw_action_max_pos_mm = max(per_arm_raw_action_max_pos_mm, pe_a)
                per_arm_raw_action_max_rot_deg = max(per_arm_raw_action_max_rot_deg, re_a)

    # 校验终端静止保持行 actions[-1]（必须为单位变换且夹爪匹配 states[-1]）
    ua_end = unpack_bimanual_action_20d(actions[-1])
    us_end = unpack_state_20d(states[-1])
    term_pos_mm = 0.0
    term_rot_deg = 0.0
    for side in VALID_ARM_SIDES:
        pe_e, re_e = se3_error_tuple(np.eye(4, dtype=np.float64), ua_end[side][0])
        term_pos_mm = max(term_pos_mm, pe_e)
        term_rot_deg = max(term_rot_deg, re_e)
        action_vs_state_grip_max_diff = max(
            action_vs_state_grip_max_diff, abs(float(ua_end[side][1]) - float(us_end[side][1]))
        )

    # 合成 chunk_anchored 窗口并验证连乘闭合
    chunks_composed: list[tuple[int, int, np.ndarray]] = []
    s3_max_comp_pos_mm = 0.0
    s3_max_comp_rot_deg = 0.0
    for t0 in range(0, n_trans, ke):
        raw_chunk, rem = build_chunk_anchored_window(actions, t0, cs)
        k_req = min(ke, rem)
        chunks_composed.append((t0, k_req, raw_chunk))
        for k in range(k_req):
            uc = unpack_bimanual_action_20d(raw_chunk[k])
            for side in VALID_ARM_SIDES:
                T_pred = T_B_E_ref[side][t0] @ uc[side][0]
                pe, re = se3_error_tuple(T_B_E_ref[side][t0 + k + 1], T_pred)
                s3_max_comp_pos_mm = max(s3_max_comp_pos_mm, pe)
                s3_max_comp_rot_deg = max(s3_max_comp_rot_deg, re)

    s3_inter_pos_mm = 0.0
    s3_inter_rot_deg = 0.0
    for t in range(n_frames):
        us = unpack_state_20d(states[t])
        H_state = invert_se3(us["left"][0]) @ us["right"][0]
        H_roll = invert_se3(T_B_E_ref["left"][t]) @ T_B_E_ref["right"][t]
        pe, re = se3_error_tuple(H_state, H_roll)
        s3_inter_pos_mm = max(s3_inter_pos_mm, pe)
        s3_inter_rot_deg = max(s3_inter_rot_deg, re)

    s3_ok = (
        source_identity_ok
        and len(ep_data["manifest_mismatches"]) == 0
        and action_vs_state_grip_max_diff < 1e-6
        and term_pos_mm < 1e-2
        and term_rot_deg < 1e-2
        and per_arm_raw_action_max_pos_mm < 0.05
        and per_arm_raw_action_max_rot_deg < 0.01
        and s3_max_comp_pos_mm < 1e-3
        and s3_max_comp_rot_deg < 1e-3
        and s3_inter_pos_mm < 0.05
        and s3_inter_rot_deg < 0.01
    )
    report: dict[str, Any] = {
        "status": "PASS" if s3_ok else "FAIL",
        "dataset_dir": ep_data["dataset_dir"],
        "episode_index": ep_idx,
        "n_frames": n_frames,
        "n_transitions": n_trans,
        "chunk_size": cs,
        "k_exec": ke,
        "n_chunks": len(chunks_composed),
        "manifest_mismatches": list(ep_data["manifest_mismatches"]),
        "source_identity_verification": dict(source_identity_info),
        "action_vs_state_gripper_max_abs_diff": round(action_vs_state_grip_max_diff, 6),
        "terminal_hold_pos_err_mm": round(term_pos_mm, 6),
        "terminal_hold_rot_err_deg": round(term_rot_deg, 6),
        "per_arm_raw_action_max_pos_err_mm": round(per_arm_raw_action_max_pos_mm, 6),
        "per_arm_raw_action_max_rot_err_deg": round(per_arm_raw_action_max_rot_deg, 6),
        "chunk_composition_max_pos_err_mm": round(s3_max_comp_pos_mm, 6),
        "chunk_composition_max_rot_err_deg": round(s3_max_comp_rot_deg, 6),
        "inter_arm_closure_vs_parquet_max_pos_mm": round(s3_inter_pos_mm, 6),
        "inter_arm_closure_vs_parquet_max_rot_deg": round(s3_inter_rot_deg, 6),
    }
    return report, T_B_E_ref, T_B_W_ref, g_ref, chunks_composed
