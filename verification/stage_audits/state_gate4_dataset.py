"""Stage 4 Gate 4 与全流程门禁总编排：导出器双模式对齐与四大门禁总汇总。"""

from __future__ import annotations

import importlib.util
import json
import math
from pathlib import Path
import sys
from typing import Any

import numpy as np

from relative_pose import (
    DEFAULT_PIKA_MAX_OPEN_M,
    EXPECTED_CAMERA_FEATURE_MAP_BY_MODE,
    EXPECTED_EMPTY_CAMERAS_BY_MODE,
    EXPECTED_STATE_FORMAT_BY_MODE,
    HEAD_CAM_KEY,
    HEAD_RAW_CHANNEL,
    LEFT_WRIST_CAM_KEY,
    RIGHT_WRIST_CAM_KEY,
    STATE_20D_NAMES,
    StateMode,
    encode_pika_state_20d,
    normalize_gripper_01,
    unpack_state_20d,
    validate_gripper_ref,
)
from rigid_body.pika_extrinsics import load_ego_extrinsics_se3
from se3_math import invert_se3, se3_error
from verification.external_isolation import DEFAULT_ROBOT_SAFETY_PATH
from verification.paths import (
    HANDEYE_YAML,
    LIVE_SNAPSHOT_EEF_JSON,
    LIVE_SNAPSHOT_JOINTS_JSON,
    PIKA_EXPORTER,
    URDF_PATH,
)
from verification.stage_audits.action_dataset_audit import (
    DEFAULT_LEROBOT_DATASET,
    DEFAULT_RAW_EPISODE,
)
from verification.stage_audits.state_gate1_invariance import (
    verify_frame_invariance_and_roundtrip,
)
from verification.stage_audits.state_gate2_head_fk import (
    verify_autolife_head_camera_and_live_snapshot,
)
from verification.stage_audits.state_gate3_reprojection import (
    _verify_synthetic_episode_reprojection_and_chest_mapping,
    verify_real_episode_reprojection_and_chest_mapping,
)
from verification.stage_audits.state_parquet_checks import (
    check_state_manifest_metadata,
    evaluate_episodes_and_umi_slice,
    is_exact_int,
    load_lerobot_parquet_episodes_strict as _load_lerobot_parquet_episodes_strict,
    verify_state_stats_recompute,
)
from verification.stage_audits.state_sequence_loader import (
    _build_synthetic_pika_sequence,
    _load_raw_episode_with_head,
)


def _verify_pika_exporter_parity(
    *,
    pika_exporter_path: Path,
    episodes: list[dict[str, Any]],
    mode: StateMode,
    raw_episode_dir: Path | None,
    handeye_yaml: Path | None,
) -> tuple[bool, dict[str, Any]]:
    exp_path = Path(pika_exporter_path).resolve()
    mod_name = "_pika_exporter_s4_chk"
    spec = importlib.util.spec_from_file_location(mod_name, str(exp_path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    try:
        spec.loader.exec_module(mod)
        parquet_ep0_diff: float | None = None
        parquet_ep0_mismatch_reason: str | None = None
        ep0_ok = True
        world_vs_cam_umi_max_pos_m = 0.0
        world_vs_cam_umi_max_rot_deg = 0.0

        if raw_episode_dir is not None:
            ep_dir = Path(raw_episode_dir).resolve()
            plan_mode = "umi_ego" if (mode == "umi_ego" or handeye_yaml is not None) else "umi"
            seg = mod.align_trim_and_segment_episode(
                ep_dir, mod.Stage1Config(mode=plan_mode), mod.DoubleClickTrimConfig()
            )["kept_segments"][0]
            T_pl = [mod.load_pose_json_se3(ep_dir / "localization/pose/pika_l" / fn) for fn in seg.matched_files["localization/pose/pika_l"]]
            T_pr = [mod.load_pose_json_se3(ep_dir / "localization/pose/pika_r" / fn) for fn in seg.matched_files["localization/pose/pika_r"]]
            gl_m = [mod.load_gripper_json_distance_m(ep_dir / "gripper/encoder/pika_l" / fn) for fn in seg.matched_files["gripper/encoder/pika_l"]]
            gr_m = [mod.load_gripper_json_distance_m(ep_dir / "gripper/encoder/pika_r" / fn) for fn in seg.matched_files["gripper/encoder/pika_r"]]
            if plan_mode == "umi_ego" and handeye_yaml is not None:
                T_hC_use: np.ndarray | None = load_ego_extrinsics_se3(handeye_yaml)
                T_ph: list[np.ndarray] | None = [
                    mod.load_pose_json_se3(ep_dir / "localization/pose/pika_h" / fn) for fn in seg.matched_files["localization/pose/pika_h"]
                ]
            else:
                T_hC_use, T_ph = None, None
        else:
            syn = _build_synthetic_pika_sequence(n_frames=40)
            T_hC_use, T_pl, T_pr, T_ph = syn["T_head_C"], syn["T_W_El"], syn["T_W_Er"], syn["T_W_head"]
            gl_m = [g * DEFAULT_PIKA_MAX_OPEN_M for g in syn["g_l_01"]]
            gr_m = [g * DEFAULT_PIKA_MAX_OPEN_M for g in syn["g_r_01"]]

        exp_st_umi, _, _ = mod.compute_pi05_segment_state_action(T_pl, T_pr, gl_m, gr_m, mode="umi")
        ours_umi = np.vstack([
            encode_pika_state_20d(T_pl[t], normalize_gripper_01(gl_m[t]), T_pr[t], normalize_gripper_01(gr_m[t]), mode="umi")
            for t in range(len(T_pl))
        ]).astype(np.float32)

        if T_ph is not None and T_hC_use is not None:
            exp_st_ego: np.ndarray | None = mod.compute_pi05_segment_state_action(
                T_pl, T_pr, gl_m, gr_m, mode="umi_ego", T_W_head=T_ph, T_head_from_C=T_hC_use
            )[0]
            ours_ego = np.vstack([
                encode_pika_state_20d(
                    T_pl[t], normalize_gripper_01(gl_m[t]), T_pr[t], normalize_gripper_01(gr_m[t]),
                    mode="umi_ego", T_W_head=T_ph[t], T_head_C=T_hC_use,
                )
                for t in range(len(T_pl))
            ]).astype(np.float32)
            ego_max_diff: float | None = float(np.max(np.abs(ours_ego.astype(np.float64) - exp_st_ego.astype(np.float64))))
            for t in range(len(T_pl)):
                u_ego_t, u_umi_t = unpack_state_20d(exp_st_ego[t]), unpack_state_20d(exp_st_umi[t])
                eh = se3_error(u_umi_t["right"][0], invert_se3(u_ego_t["left"][0]) @ u_ego_t["right"][0])
                world_vs_cam_umi_max_pos_m = max(world_vs_cam_umi_max_pos_m, eh["pos_err_m"])
                world_vs_cam_umi_max_rot_deg = max(world_vs_cam_umi_max_rot_deg, eh["rot_err_deg"])
        else:
            exp_st_ego, ego_max_diff = None, None

        if raw_episode_dir is not None:
            exp_target = exp_st_ego if mode == "umi_ego" else exp_st_umi
            assert exp_target is not None
            ep0_matches = [ep for ep in episodes if ep["episode_index"] == 0]
            if not ep0_matches:
                ep0_ok, parquet_ep0_mismatch_reason = False, "Missing episode_index == 0 in Parquet dataset"
            elif ep0_matches[0]["n_frames"] != len(exp_target):
                ep0_ok = False
                parquet_ep0_mismatch_reason = (
                    f"Frame count mismatch: Parquet ep0 has {ep0_matches[0]['n_frames']} frames "
                    f"vs exporter {len(exp_target)} frames (mode={mode})"
                )
            else:
                raw_diff = float(np.max(np.abs(ep0_matches[0]["states"] - exp_target.astype(np.float64))))
                if not math.isfinite(raw_diff):
                    ep0_ok, parquet_ep0_mismatch_reason = False, "Parquet ep0 contains non-finite values (NaN/Inf)"
                else:
                    parquet_ep0_diff = raw_diff
                    ep0_ok = raw_diff < 1e-6
                    if not ep0_ok:
                        parquet_ep0_mismatch_reason = f"Parquet ep0 vs exporter ({mode}) max abs diff {raw_diff:.3e} >= 1e-6"

        umi_deploy_meta = mod.build_autolife_deploy_meta(
            mode="umi", fps=30, chunk_size=50, handeye_yaml=None,
            pika_left_offset_m=(0.0, 0.0, 0.0), pika_right_offset_m=(0.0, 0.0, 0.0),
            pika_offset_calibrated=False, max_open_m=DEFAULT_PIKA_MAX_OPEN_M,
            camera_feature_map=EXPECTED_CAMERA_FEATURE_MAP_BY_MODE["umi"],
        )
        umi_meta_ok = (
            umi_deploy_meta.get("expected_state_format") == EXPECTED_STATE_FORMAT_BY_MODE["umi"]
            and umi_deploy_meta.get("mode") == "umi"
            and HEAD_RAW_CHANNEL not in umi_deploy_meta.get("camera_feature_map", {})
        )
    finally:
        sys.modules.pop(mod_name, None)

    umi_max_diff = float(np.max(np.abs(ours_umi.astype(np.float64) - exp_st_umi.astype(np.float64))))
    exp_ok = (
        (ego_max_diff is None or ego_max_diff < 1e-6)
        and umi_max_diff < 1e-6
        and world_vs_cam_umi_max_pos_m < 1e-6
        and world_vs_cam_umi_max_rot_deg < 1e-4
        and ep0_ok
        and umi_meta_ok
    )
    return exp_ok, {
        "status": "PASS" if exp_ok else "FAIL",
        "exporter_path": str(exp_path),
        "frames_checked": len(T_pl),
        "umi_ego_max_abs_diff_f32": ego_max_diff,
        "umi_max_abs_diff_f32": umi_max_diff,
        "world_vs_camera_umi_inter_hand_max_pos_err_m": world_vs_cam_umi_max_pos_m,
        "world_vs_camera_umi_inter_hand_max_rot_err_deg": world_vs_cam_umi_max_rot_deg,
        "parquet_ep0_vs_recomputed_max_abs_diff": parquet_ep0_diff,
        "parquet_ep0_mismatch_reason": parquet_ep0_mismatch_reason,
        "umi_deploy_meta_expected_state_format": umi_deploy_meta.get("expected_state_format"),
        "umi_deploy_meta_contract_ok": umi_meta_ok,
    }


def verify_lerobot_state_and_umi_ablation(
    dataset_dir: Path,
    *,
    raw_episode_dir: Path | None = None,
    handeye_yaml: Path | None = None,
    pika_exporter_path: Path | None = PIKA_EXPORTER,
) -> dict[str, Any]:
    """门禁 4：核验 20D LeRobot Parquet ``observation.state``、dtype/列宽、统计量重算、纯 UMI 消融与导出器对齐。"""
    ds = Path(dataset_dir).resolve()
    if not ds.is_dir():
        raise FileNotFoundError(f"LeRobot dataset directory not found: {ds}")
    if raw_episode_dir is not None and not Path(raw_episode_dir).resolve().is_dir():
        raise FileNotFoundError(f"Raw episode directory not found: {Path(raw_episode_dir).resolve()}")
    if handeye_yaml is not None and not Path(handeye_yaml).resolve().is_file():
        raise FileNotFoundError(f"Hand-eye extrinsics YAML not found: {Path(handeye_yaml).resolve()}")
    if pika_exporter_path is not None and not Path(pika_exporter_path).resolve().is_file():
        raise FileNotFoundError(f"Pika exporter script not found: {Path(pika_exporter_path).resolve()}")

    info, deploy_meta, chunk_stats, features, mode, state_schema_ok, state_dtype, action_dtype, manifest_mismatches = (
        check_state_manifest_metadata(
            json.loads((ds / "meta" / "info.json").read_text(encoding="utf-8")),
            json.loads((ds / "meta" / "autolife_deploy_meta.json").read_text(encoding="utf-8")),
            json.loads((ds / "meta" / "pi05_chunk_anchored_stats.json").read_text(encoding="utf-8")),
            raw_episode_dir=raw_episode_dir,
            handeye_yaml=handeye_yaml,
        )
    )
    stats_meta = chunk_stats.get("_meta") if isinstance(chunk_stats.get("_meta"), dict) else {}

    pq_loaded = _load_lerobot_parquet_episodes_strict(ds)
    manifest_mismatches.extend(pq_loaded["schema_mismatches"])
    arrow_to_info = {"float": "float32", "halffloat": "float16", "double": "float64"}
    actual_state_dtypes = [arrow_to_info.get(dt, dt) for dt in pq_loaded["state_arrow_dtypes"]]
    actual_action_dtypes = [arrow_to_info.get(dt, dt) for dt in pq_loaded["action_arrow_dtypes"]]
    for col_name, decl_dt, actual_dts in (
        ("observation.state", state_dtype, actual_state_dtypes),
        ("action", action_dtype, actual_action_dtypes),
    ):
        if decl_dt in ("float32", "float64") and actual_dts and actual_dts != [decl_dt]:
            manifest_mismatches.append(f"Parquet {col_name} dtype {actual_dts} != info.json declared dtype {decl_dt!r}")

    episodes = pq_loaded["episodes"]
    if not episodes:
        return {
            "status": "FAIL",
            "dataset_dir": str(ds),
            "mode": mode,
            "expected_state_format": deploy_meta.get("expected_state_format"),
            "state_schema_matches_20d": False,
            "manifest_contract_passed": False,
            "manifest_mismatches": manifest_mismatches or ["No valid 20D episodes in Parquet dataset"],
            "num_episodes": 0,
            "total_frames": 0,
            "state_stats_recompute_passed": False,
            "state_stats_max_abs_diffs": {},
            "state_stats_mismatches": ["Parquet schema invalid; stats check skipped"],
            "episodes": [],
            "pure_umi_ablation_slice": {"status": "FAIL"},
            "pika_exporter_parity": {"status": "SKIPPED"},
        }

    total_frames = sum(ep["n_frames"] for ep in episodes)
    ep_ids = [int(ep["episode_index"]) for ep in episodes]
    if ep_ids != list(range(len(episodes))):
        manifest_mismatches.append(f"Parquet episode_index values {ep_ids} must be contiguous 0..{len(episodes) - 1}")
    if not np.array_equal(pq_loaded["all_global_indices"], np.arange(total_frames, dtype=np.int64)):
        manifest_mismatches.append(f"Parquet global index column must be contiguous 0..{total_frames - 1}")
    for label, actual_val, exp_val in (
        ("info.json total_episodes", info.get("total_episodes"), len(episodes)),
        ("info.json total_frames", info.get("total_frames"), total_frames),
        ("pi05_chunk_anchored_stats._meta.num_segments", stats_meta.get("num_segments"), len(episodes)),
        ("pi05_chunk_anchored_stats._meta.num_state_frames", stats_meta.get("num_state_frames"), total_frames),
    ):
        if not is_exact_int(actual_val, exp_val):
            manifest_mismatches.append(f"{label}={actual_val!r} != {exp_val}")

    manifest_ok = not manifest_mismatches
    stats_ok, stat_diffs, stats_mismatches = verify_state_stats_recompute(episodes, total_frames, chunk_stats)
    parquet_ok, ep_summaries, umi_errs = evaluate_episodes_and_umi_slice(episodes, mode)

    cam_keys_present = sorted(k for k in features if k.startswith("observation.images."))
    cam_keys_after_strip = [k for k in cam_keys_present if k != HEAD_CAM_KEY]
    umi_empty_cameras = 3 - len(cam_keys_after_strip)
    umi_slice_ok = (
        cam_keys_after_strip == [LEFT_WRIST_CAM_KEY, RIGHT_WRIST_CAM_KEY]
        and umi_empty_cameras == EXPECTED_EMPTY_CAMERAS_BY_MODE["umi"]
        and umi_errs["left_identity_max_pos_err_m"] < 1e-14
        and umi_errs["left_identity_max_rot_err_deg"] < 1e-12
        and umi_errs["inter_hand_max_pos_err_m"] < 1e-14
        and umi_errs["inter_hand_max_rot_err_deg"] < 1e-12
        and umi_errs["gripper_max_diff"] == 0.0
    )

    exporter_check: dict[str, Any] = {"status": "SKIPPED"}
    if pika_exporter_path is not None:
        exp_ok, exporter_check = _verify_pika_exporter_parity(
            pika_exporter_path=pika_exporter_path,
            episodes=episodes,
            mode=mode,
            raw_episode_dir=raw_episode_dir,
            handeye_yaml=handeye_yaml,
        )
        parquet_ok = parquet_ok and exp_ok

    return {
        "status": "PASS" if (manifest_ok and stats_ok and parquet_ok and umi_slice_ok) else "FAIL",
        "dataset_dir": str(ds),
        "mode": mode,
        "expected_state_format": deploy_meta.get("expected_state_format"),
        "state_schema_matches_20d": state_schema_ok,
        "parquet_state_dtypes": actual_state_dtypes,
        "parquet_action_dtypes": actual_action_dtypes,
        "manifest_contract_passed": manifest_ok,
        "manifest_mismatches": manifest_mismatches,
        "num_episodes": len(episodes),
        "total_frames": total_frames,
        "state_stats_recompute_passed": stats_ok,
        "state_stats_max_abs_diffs": stat_diffs,
        "state_stats_mismatches": stats_mismatches,
        "episodes": ep_summaries,
        "pure_umi_ablation_slice": {
            "status": "PASS" if umi_slice_ok else "FAIL",
            "expected_state_format": EXPECTED_STATE_FORMAT_BY_MODE["umi"],
            "camera_keys_before_strip": cam_keys_present,
            "camera_keys_after_strip": cam_keys_after_strip,
            "empty_cameras": umi_empty_cameras,
            **umi_errs,
        },
        "pika_exporter_parity": exporter_check,
    }


def verify_stage_4_state_alignment(
    *,
    urdf_path: Path = URDF_PATH,
    reference: str = "pad_bbox_center",
    handeye_yaml: Path | None = HANDEYE_YAML,
    raw_episode_dir: Path | None = DEFAULT_RAW_EPISODE,
    lerobot_dataset_dir: Path | None = DEFAULT_LEROBOT_DATASET,
    live_joints_json: Path | None = LIVE_SNAPSHOT_JOINTS_JSON,
    live_eef_json: Path | None = LIVE_SNAPSHOT_EEF_JSON,
    pika_exporter_path: Path | None = PIKA_EXPORTER,
    robot_safety_path: Path | None = DEFAULT_ROBOT_SAFETY_PATH,
    out_contact_sheet: Path | None = None,
    allow_offline_synthetic: bool = False,
    raw_data: dict[str, Any] | None = None,
    visual_signoff_status_override: str | None = None,
    visual_signoff_note: str | None = None,
) -> dict[str, Any]:
    """执行 Stage 4 全部四大门禁验收（严格路径 fail-fast；离线合成仅在显式启用时触发）。"""
    up = Path(urdf_path).resolve()
    if not up.is_file():
        raise FileNotFoundError(f"AutoLife URDF not found: {up}")
    valid_ref = validate_gripper_ref(reference)

    for label, path_val, is_dir in (
        ("handeye_yaml", handeye_yaml, False),
        ("raw_episode_dir", raw_episode_dir, True),
        ("lerobot_dataset_dir", lerobot_dataset_dir, True),
        ("live_joints_json", live_joints_json, False),
        ("live_eef_json", live_eef_json, False),
        ("pika_exporter_path", pika_exporter_path, False),
        ("robot_safety_path", robot_safety_path, False),
    ):
        if path_val is not None:
            p = Path(path_val).resolve()
            if (is_dir and not p.is_dir()) or (not is_dir and not p.is_file()):
                raise FileNotFoundError(f"{label} not found: {p}")

    offline_any = any(x is None for x in (handeye_yaml, raw_episode_dir, lerobot_dataset_dir))
    if offline_any and not allow_offline_synthetic:
        raise ValueError(
            "handeye_yaml, raw_episode_dir, and lerobot_dataset_dir must be provided unless allow_offline_synthetic=True."
        )
    if (raw_episode_dir is None) != (handeye_yaml is None):
        raise ValueError("raw_episode_dir and handeye_yaml must both be set or both be None.")

    gate2 = verify_autolife_head_camera_and_live_snapshot(
        urdf_path=up,
        reference=valid_ref,
        live_joints_json=live_joints_json,
        live_eef_json=live_eef_json,
        robot_safety_path=robot_safety_path,
    )

    if raw_episode_dir is not None and handeye_yaml is not None:
        raw_loaded = raw_data if raw_data is not None else _load_raw_episode_with_head(raw_episode_dir)
        T_hC = load_ego_extrinsics_se3(handeye_yaml)
        mid = raw_loaded["n_frames"] // 2
        gate1 = verify_frame_invariance_and_roundtrip(
            raw_loaded["T_W_head"][mid], T_hC,
            raw_loaded["T_W_El"][mid], raw_loaded["g_l_01"][mid],
            raw_loaded["T_W_Er"][mid], raw_loaded["g_r_01"][mid],
            urdf_path=up, reference=valid_ref,
        )
        gate3 = verify_real_episode_reprojection_and_chest_mapping(
            raw_episode_dir, handeye_yaml,
            urdf_path=up, reference=valid_ref, live_joints_json=live_joints_json,
            out_contact_sheet=out_contact_sheet, raw_data=raw_loaded,
            visual_signoff_status_override=visual_signoff_status_override,
            visual_signoff_note=visual_signoff_note,
        )
    else:
        syn = _build_synthetic_pika_sequence(n_frames=120)
        mid = syn["n_frames"] // 2
        gate1 = verify_frame_invariance_and_roundtrip(
            syn["T_W_head"][mid], syn["T_head_C"],
            syn["T_W_El"][mid], syn["g_l_01"][mid],
            syn["T_W_Er"][mid], syn["g_r_01"][mid],
            urdf_path=up, reference=valid_ref,
        )
        gate3 = _verify_synthetic_episode_reprojection_and_chest_mapping(syn, urdf_path=up, valid_ref=valid_ref)

    gate4 = (
        verify_lerobot_state_and_umi_ablation(
            lerobot_dataset_dir,
            raw_episode_dir=raw_episode_dir,
            handeye_yaml=handeye_yaml,
            pika_exporter_path=pika_exporter_path,
        )
        if lerobot_dataset_dir is not None
        else {"status": "SKIPPED", "reason": "offline_synthetic_opt_in"}
    )

    all_ok = (
        gate1["status"] == "PASS"
        and gate2["status"] == "PASS"
        and gate3["status"] == "PASS"
        and (gate4["status"] == "PASS" or (allow_offline_synthetic and gate4["status"] == "SKIPPED"))
    )
    return {
        "stage": "4",
        "overall_status": "PASS" if all_ok else "FAIL",
        "visual_reprojection_signoff_status": gate3.get("visual_reprojection_signoff_status"),
        "offline_synthetic_mode": bool(allow_offline_synthetic and offline_any),
        "reference": valid_ref,
        "urdf_path": str(up),
        "state_schema": list(STATE_20D_NAMES),
        "gate_1_frame_invariance_and_roundtrip": gate1,
        "gate_2_autolife_head_camera_and_live_snapshot": gate2,
        "gate_3_reprojection_and_chest_mapping": gate3,
        "gate_4_lerobot_state_and_umi_ablation": gate4,
    }


__all__ = [
    "_load_lerobot_parquet_episodes_strict",
    "verify_lerobot_state_and_umi_ablation",
    "verify_stage_4_state_alignment",
]
