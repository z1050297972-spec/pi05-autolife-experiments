"""Stage 3 门禁 4 & 总控：LeRobot Parquet 动作存储、导出器对齐与 ``robot_safety`` 桥接验收。"""

from __future__ import annotations

import importlib.util
import json
import math
from pathlib import Path
import sys
from typing import Any

import numpy as np

from relative_pose import (
    ACTION_20D_NAMES,
    apply_action_20d_to_autolife_wrists,
    compose_step_deltas_to_chunk_anchored,
    encode_chunk_anchored_actions_20d,
    get_autolife_canonical_transform,
    rollout_action_chunk_on_autolife,
    unpack_bimanual_action_20d,
    validate_gripper_ref,
)
from rigid_body.urdf_loader import load_urdf_kinematics
from se3_math import (
    invert_se3,
    make_validated_se3 as make_se3,
    pose9d_col_major_to_se3,
    quat_xyzw_to_rotmat_euclidean as quat_xyzw_to_rotmat,
    rpy_to_rotmat,
    se3_error,
    strict_rotmat_to_quat_xyzw as rotmat_to_quat_xyzw,
)
from verification.external_isolation import DEFAULT_ROBOT_SAFETY_PATH, load_safety_submodule
from verification.paths import PIKA_EXPORTER, URDF_PATH
from verification.stage_audits.action_parquet_checks import (
    check_action_manifest,
    is_exact_int,
    load_lerobot_parquet_episodes as _load_lerobot_parquet_episodes,
    verify_chunk_action_stats,
)
from verification.stage_audits.action_roundtrip_audit import (
    _load_raw_episode_aligned_poses,
    verify_base_frame_invariance,
    verify_roundtrip_and_noise_stress,
)

DEFAULT_RAW_EPISODE = Path("/home/shawn/pika_datasets/bottle_transfer_3camera_1/episode3")
DEFAULT_LEROBOT_DATASET = Path("/home/shawn/pika_datasets/bottle_transfer_3camera_1_lerobot_pi05")
DEFAULT_PIKA_EXPORTER = PIKA_EXPORTER


def verify_lerobot_dataset_and_cross_contracts(
    dataset_dir: Path,
    *,
    reference: str = "pad_bbox_center",
    robot_safety_path: Path | None = DEFAULT_ROBOT_SAFETY_PATH,
    pika_exporter_path: Path | None = DEFAULT_PIKA_EXPORTER,
) -> dict[str, Any]:
    """门禁 4：核验 20D LeRobot Parquet 数据集、双清单元数据、chunk 统计量与双端代码契约一致。"""
    ds = Path(dataset_dir).resolve()
    if not ds.is_dir():
        raise FileNotFoundError(f"LeRobot dataset directory not found: {ds}")
    info, deploy_meta, chunk_stats, stats_meta, schema_ok, chunk_size, manifest_mismatches = check_action_manifest(
        json.loads((ds / "meta" / "info.json").read_text(encoding="utf-8")),
        json.loads((ds / "meta" / "autolife_deploy_meta.json").read_text(encoding="utf-8")),
        json.loads((ds / "meta" / "pi05_chunk_anchored_stats.json").read_text(encoding="utf-8")),
    )

    episodes = _load_lerobot_parquet_episodes(ds)
    if not episodes:
        raise ValueError(f"No episodes found in Parquet dataset {ds}.")
    total_frames = sum(ep["n_frames"] for ep in episodes)
    for label, val, exp in (
        ("info.json total_episodes", info.get("total_episodes"), len(episodes)),
        ("info.json total_frames", info.get("total_frames"), total_frames),
        ("pi05_chunk_anchored_stats._meta.num_segments", stats_meta.get("num_segments"), len(episodes)),
        ("pi05_chunk_anchored_stats._meta.num_state_frames", stats_meta.get("num_state_frames"), total_frames),
    ):
        if not is_exact_int(val, exp):
            manifest_mismatches.append(f"{label}={val!r} != {exp}")

    manifest_ok = not manifest_mismatches
    all_composed: list[np.ndarray] = []
    ep_summaries: list[dict[str, Any]] = []
    parquet_ok = manifest_ok

    for ep in episodes:
        acts, states = ep["actions"], ep["states"]
        L = acts.shape[0]
        finite_ok = bool(np.all(np.isfinite(acts)) and np.all(np.isfinite(states)))
        g_l, g_r, sg_l, sg_r = acts[:, 9], acts[:, 19], states[:, 9], states[:, 19]
        grip_ok = bool(
            np.all((g_l >= 0.0) & (g_l <= 1.0) & (g_r >= 0.0) & (g_r <= 1.0))
            and np.all((sg_l >= 0.0) & (sg_l <= 1.0) & (sg_r >= 0.0) & (sg_r <= 1.0))
        )
        next_idx = np.minimum(np.arange(L, dtype=np.int64) + 1, L - 1)
        max_grip_state_err = float(max(np.max(np.abs(g_l - sg_l[next_idx])), np.max(np.abs(g_r - sg_r[next_idx]))))
        grip_state_aligned_ok = max_grip_state_err < 1e-5

        T_st_l = [pose9d_col_major_to_se3(states[t, 0:9]) for t in range(L)]
        T_st_r = [pose9d_col_major_to_se3(states[t, 10:19]) for t in range(L)]
        H_series = [invert_se3(T_st_l[t]) @ T_st_r[t] for t in range(L)]
        max_inter_arm_pos_m = 0.0
        max_inter_arm_rot_deg = 0.0
        for t in range(L):
            tn = int(next_idx[t])
            dT_l = pose9d_col_major_to_se3(acts[t, 0:9])
            dT_r = pose9d_col_major_to_se3(acts[t, 10:19])
            err_h = se3_error(invert_se3(dT_l) @ H_series[t] @ dT_r, H_series[tn])
            max_inter_arm_pos_m = max(max_inter_arm_pos_m, err_h["pos_err_m"])
            max_inter_arm_rot_deg = max(max_inter_arm_rot_deg, err_h["rot_err_deg"])
        inter_arm_closure_ok = max_inter_arm_pos_m < 1e-4 and max_inter_arm_rot_deg < 1e-2

        last_u = unpack_bimanual_action_20d(acts[-1])
        last_l_err = se3_error(last_u["left"][0], np.eye(4))
        last_r_err = se3_error(last_u["right"][0], np.eye(4))
        last_id_ok = (
            max(last_l_err["pos_err_m"], last_r_err["pos_err_m"]) < 1e-6
            and max(last_l_err["rot_err_deg"], last_r_err["rot_err_deg"]) < 1e-4
        )

        for t0 in range(L):
            idxs = [min(t0 + k, L - 1) for k in range(chunk_size)]
            all_composed.append(compose_step_deltas_to_chunk_anchored(acts[idxs]).astype(np.float32))

        t_chk = min(L // 3, max(0, L - chunk_size))
        win = acts[[min(t_chk + k, L - 1) for k in range(chunk_size)]]
        comp_win = compose_step_deltas_to_chunk_anchored(win)
        ro_step = rollout_action_chunk_on_autolife(
            np.eye(4), np.eye(4), win, representation="step_delta", reference=reference
        )
        ro_chunk = rollout_action_chunk_on_autolife(
            np.eye(4), np.eye(4), comp_win, representation="chunk_anchored", reference=reference
        )
        max_sc_pos = max_sc_rot = max_sc_grip = 0.0
        for side in ("left", "right"):
            for k in range(1, len(ro_step[side]["T_B_E"])):
                e = se3_error(ro_step[side]["T_B_E"][k], ro_chunk[side]["T_B_E"][k])
                max_sc_pos = max(max_sc_pos, e["pos_err_m"])
                max_sc_rot = max(max_sc_rot, e["rot_err_deg"])
            for g_s, g_c in zip(ro_step[side]["gripper_01"], ro_chunk[side]["gripper_01"]):
                max_sc_grip = max(max_sc_grip, abs(g_s - g_c))

        ep_ok = (
            finite_ok
            and grip_ok
            and grip_state_aligned_ok
            and inter_arm_closure_ok
            and last_id_ok
            and max_sc_pos < 1e-12
            and max_sc_rot < 1e-10
            and max_sc_grip < 1e-12
        )
        parquet_ok = parquet_ok and ep_ok
        ep_summaries.append(
            {
                "episode_index": ep["episode_index"],
                "n_frames": L,
                "status": "PASS" if ep_ok else "FAIL",
                "left_grip_range_01": [round(float(g_l.min()), 4), round(float(g_l.max()), 4)],
                "right_grip_range_01": [round(float(g_r.min()), 4), round(float(g_r.max()), 4)],
                "action_vs_next_state_gripper_max_err": max_grip_state_err,
                "inter_arm_closure_max_pos_err_m": max_inter_arm_pos_m,
                "inter_arm_closure_max_rot_err_deg": max_inter_arm_rot_deg,
                "final_frame_identity_pos_err_m": max(last_l_err["pos_err_m"], last_r_err["pos_err_m"]),
                "final_frame_identity_rot_err_deg": max(last_l_err["rot_err_deg"], last_r_err["rot_err_deg"]),
                "step_vs_chunk_rollout_max_pos_err_m": max_sc_pos,
                "step_vs_chunk_rollout_max_rot_err_deg": max_sc_rot,
                "step_vs_chunk_rollout_max_grip_err": max_sc_grip,
            }
        )

    flat_chunks = np.vstack(all_composed).astype(np.float64)
    stats_ok, stat_diffs, stats_mismatches = verify_chunk_action_stats(flat_chunks, chunk_stats, stats_meta)

    ep0_acts = episodes[0]["actions"]
    L0 = ep0_acts.shape[0]

    exporter_check: dict[str, Any] = {"status": "SKIPPED"}
    if pika_exporter_path is not None:
        exp_path = Path(pika_exporter_path).resolve()
        if not exp_path.is_file():
            raise FileNotFoundError(f"Pika exporter script not found: {exp_path}")
        mod_name = "_pika_exporter_chk"
        spec = importlib.util.spec_from_file_location(mod_name, str(exp_path))
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        sys.modules[mod_name] = mod
        try:
            spec.loader.exec_module(mod)
            t_exp = min(100, max(0, L0 - chunk_size))
            sample_win = ep0_acts[[min(t_exp + k, L0 - 1) for k in range(chunk_size)]]
            ours = compose_step_deltas_to_chunk_anchored(sample_win)
            theirs = np.asarray(mod.compose_step_deltas_to_chunk_anchored(sample_win), dtype=np.float64)
        finally:
            sys.modules.pop(mod_name, None)
        max_abs = float(np.max(np.abs(ours - theirs)))
        exp_ok = max_abs < 1e-6
        exporter_check = {
            "status": "PASS" if exp_ok else "FAIL",
            "exporter_path": str(exp_path),
            "anchor_index": t_exp,
            "chunk_steps": chunk_size,
            "max_abs_diff_vs_stage3": max_abs,
        }
        parquet_ok = parquet_ok and exp_ok

    safety_check: dict[str, Any] = {"status": "SKIPPED"}
    if robot_safety_path is not None:
        s_path = Path(robot_safety_path).resolve()
        with load_safety_submodule(s_path, None) as (safety_mod, resolved_mod_file):
            T_re_l = get_autolife_canonical_transform("left", reference=reference)
            T_re_r = get_autolife_canonical_transform("right", reference=reference)
            adapter = safety_mod.CanonicalEStar20DAdapter(
                T_left_robot_from_e_star=T_re_l,
                T_right_robot_from_e_star=T_re_r,
            )
            kin = load_urdf_kinematics(URDF_PATH)
            q_reach = {"Joint_Left_Elbow": 90.0, "Joint_Right_Elbow": -90.0}
            T_wl0 = kin.fk("Link_Left_Wrist_Lower_to_Gripper", q_reach, base_link="Link_Zero_Point")
            T_wr0 = kin.fk("Link_Right_Wrist_Lower_to_Gripper", q_reach, base_link="Link_Zero_Point")
            obs = safety_mod.RobotObservation(
                ts_ns=1_000_000_000,
                left_pos=T_wl0[:3, 3].copy(),
                left_quat_xyzw=rotmat_to_quat_xyzw(T_wl0[:3, :3]),
                right_pos=T_wr0[:3, 3].copy(),
                right_quat_xyzw=rotmat_to_quat_xyzw(T_wr0[:3, :3]),
                left_gripper_01=0.5,
                right_gripper_01=0.5,
            )
            cfg = safety_mod.SafetyConfig(active_arms=("left", "right"))
            t_s5 = min(120, max(0, L0 - chunk_size))
            sample_chunk = compose_step_deltas_to_chunk_anchored(
                ep0_acts[[min(t_s5 + k, L0 - 1) for k in range(chunk_size)]]
            )
            probe_k = min(24, chunk_size - 1)
            raw_act = sample_chunk[probe_k]
            s5_targets, s5_diags = adapter.decode_step_with_diagnostics(
                raw_act, anchor_obs=obs, current_obs=obs, active_arms=("left", "right"), config=cfg,
            )
            s3_targets = apply_action_20d_to_autolife_wrists(T_wl0, T_wr0, raw_act, reference=reference)
            max_p = max_r = max_g = 0.0
            for side in ("left", "right"):
                T_s5 = make_se3(quat_xyzw_to_rotmat(s5_diags[side].raw_target_quat_xyzw), s5_diags[side].raw_target_pos)
                e = se3_error(T_s5, s3_targets[side]["T_B_robot_cmd"])
                max_p = max(max_p, e["pos_err_m"])
                max_r = max(max_r, e["rot_err_deg"])
                max_g = max(max_g, abs(float(s5_targets[side][2]) - s3_targets[side]["gripper_01"]))
        s5_ok = max_p < 1e-12 and max_r < 1e-10 and max_g < 1e-12
        safety_check = {
            "status": "PASS" if s5_ok else "FAIL",
            "safety_interface_path": str(s_path),
            "resolved_module_file": str(resolved_mod_file),
            "anchor_index": t_s5,
            "probe_step_index": probe_k,
            "wrist_pos_diff_m": max_p,
            "wrist_rot_diff_deg": max_r,
            "gripper_diff": max_g,
        }
        parquet_ok = parquet_ok and s5_ok

    overall_ok = parquet_ok and stats_ok and manifest_ok
    return {
        "status": "PASS" if overall_ok else "FAIL",
        "dataset_dir": str(ds),
        "action_schema_matches_20d": schema_ok,
        "manifest_contract_passed": manifest_ok,
        "manifest_mismatches": manifest_mismatches,
        "deploy_meta_action_semantics": deploy_meta.get("action_semantics"),
        "deploy_meta_chunk_representation": deploy_meta.get("action_chunk_representation"),
        "deploy_meta_parquet_storage": deploy_meta.get("parquet_action_storage"),
        "deploy_meta_rotation_6d_order": deploy_meta.get("rotation_6d_order"),
        "stats_meta_chunk_representation": stats_meta.get("action_chunk_representation"),
        "stats_meta_rotation_6d_order": stats_meta.get("rotation_6d_order"),
        "chunk_size": chunk_size,
        "num_episodes": len(episodes),
        "total_chunk_samples_verified": int(flat_chunks.shape[0]),
        "chunk_stats_max_abs_diffs": stat_diffs,
        "chunk_stats_mismatches": stats_mismatches,
        "chunk_stats_recompute_passed": stats_ok,
        "episodes": ep_summaries,
        "pika_exporter_parity": exporter_check,
        "stage5_safety_adapter_parity": safety_check,
    }


def verify_stage_3_action_alignment(
    *,
    urdf_path: Path = URDF_PATH,
    reference: str = "pad_bbox_center",
    raw_episode_dir: Path | None = DEFAULT_RAW_EPISODE,
    lerobot_dataset_dir: Path | None = DEFAULT_LEROBOT_DATASET,
    chunk_size: int = 50,
    allow_offline_synthetic: bool = False,
) -> dict[str, Any]:
    """执行 Stage 3 全套闭环验收（无噪声往返 + 加噪 Gram-Schmidt + 跨底座不变性 + 跨端契约核验）。"""
    urdf_path = Path(urdf_path).resolve()
    valid_ref = validate_gripper_ref(reference)

    if raw_episode_dir is not None:
        raw_path = Path(raw_episode_dir).resolve()
        if not raw_path.is_dir():
            raise FileNotFoundError(f"Raw episode directory not found: {raw_path}")
        raw = _load_raw_episode_aligned_poses(raw_path)
        T_W_El, T_W_Er, g_l, g_r = raw["T_W_El"], raw["T_W_Er"], raw["g_l_01"], raw["g_r_01"]
        traj_source = str(raw["episode_dir"])
    else:
        if not allow_offline_synthetic:
            raise ValueError(
                "raw_episode_dir is None; pass allow_offline_synthetic=True to explicitly opt into synthetic fallback."
            )
        L = 120
        ts = np.linspace(0.0, 4.0, L)
        T_W_El, T_W_Er, g_l, g_r = [], [], [], []
        for t in ts:
            Rl = rpy_to_rotmat(0.3 * math.sin(t), 0.25 * math.cos(t), 0.6 * t)
            Rr = rpy_to_rotmat(-0.25 * math.cos(t), 0.3 * math.sin(t), -0.5 * t)
            T_W_El.append(make_se3(Rl, [0.2 + 0.1 * math.sin(t), 0.15 + 0.08 * math.cos(t), 0.1 + 0.05 * math.sin(2 * t)]))
            T_W_Er.append(make_se3(Rr, [0.2 + 0.09 * math.cos(t), -0.15 + 0.08 * math.sin(t), 0.12 + 0.04 * math.cos(2 * t)]))
            g_l.append(0.5 + 0.4 * math.sin(t))
            g_r.append(0.5 - 0.4 * math.cos(t))
        traj_source = "synthetic_bimanual_120f"

    rt_report = verify_roundtrip_and_noise_stress(T_W_El, g_l, T_W_Er, g_r, chunk_size=chunk_size)
    t0_inv = min(len(T_W_El) // 4, max(0, len(T_W_El) - chunk_size - 1))
    sample_chunk = encode_chunk_anchored_actions_20d(
        T_W_El, g_l, T_W_Er, g_r, start_idx=t0_inv, chunk_size=chunk_size
    )
    inv_report = verify_base_frame_invariance(sample_chunk, urdf_path=urdf_path, reference=valid_ref)

    if lerobot_dataset_dir is not None:
        ds_path = Path(lerobot_dataset_dir).resolve()
        if not ds_path.is_dir():
            raise FileNotFoundError(f"LeRobot dataset directory not found: {ds_path}")
        ds_report = verify_lerobot_dataset_and_cross_contracts(ds_path, reference=valid_ref)
    else:
        if not allow_offline_synthetic:
            raise ValueError(
                "lerobot_dataset_dir is None; pass allow_offline_synthetic=True to explicitly skip dataset verification."
            )
        ds_report = {"status": "SKIPPED", "reason": "offline_synthetic_opt_in"}

    all_ok = (
        rt_report["status"] == "PASS"
        and inv_report["status"] == "PASS"
        and (ds_report["status"] == "PASS" or (allow_offline_synthetic and ds_report["status"] == "SKIPPED"))
    )
    return {
        "stage": "3",
        "overall_status": "PASS" if all_ok else "FAIL",
        "offline_synthetic_mode": bool(
            allow_offline_synthetic and (raw_episode_dir is None or lerobot_dataset_dir is None)
        ),
        "reference": valid_ref,
        "urdf_path": str(urdf_path),
        "trajectory_source": traj_source,
        "action_schema": list(ACTION_20D_NAMES),
        "roundtrip_and_noise": rt_report,
        "base_frame_invariance": inv_report,
        "lerobot_dataset_and_contracts": ds_report,
    }


__all__ = [
    "DEFAULT_LEROBOT_DATASET",
    "DEFAULT_PIKA_EXPORTER",
    "DEFAULT_RAW_EPISODE",
    "DEFAULT_ROBOT_SAFETY_PATH",
    "_load_lerobot_parquet_episodes",
    "verify_lerobot_dataset_and_cross_contracts",
    "verify_stage_3_action_alignment",
]
