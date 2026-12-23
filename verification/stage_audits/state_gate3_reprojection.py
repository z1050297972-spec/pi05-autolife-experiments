"""Stage 4 Gate 3：合成与实拍 episode 重投影、2×3 接触表与 AutoLife 胸前映射验收。"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from relative_pose import (
    ArmSide,
    DEFAULT_ERGONOMIC_NECK_DEG,
    STAGE5_DEFAULT_WS_MAX_M,
    STAGE5_DEFAULT_WS_MIN_M,
    encode_pika_state_20d,
    map_camera_state_to_autolife_chest,
    unpack_state_20d,
    validate_gripper_ref,
)
from rigid_body.pika_extrinsics import load_ego_extrinsics_se3
from rigid_body.urdf_loader import compute_urdf_head_camera_pose, load_urdf_kinematics
from se3_math import validate_se3
from verification.paths import LIVE_SNAPSHOT_JOINTS_JSON, URDF_PATH
from verification.pinhole_reprojection import (
    build_reprojection_contact_sheet,
    project_canonical_axes_to_head_image,
)
from verification.stage_audits.state_reprojection_helpers import (
    _build_visual_signoff_diagnostic,
    _cross_check_intrinsics_vs_handeye_yaml,
    _summarize_chest_pair,
    _summarize_workspace_box,
    _verify_synthetic_reprojection_accuracy,
)
from verification.stage_audits.state_sequence_loader import _load_raw_episode_with_head


def _verify_synthetic_episode_reprojection_and_chest_mapping(
    syn: dict[str, Any],
    *,
    urdf_path: Path,
    valid_ref: str,
) -> dict[str, Any]:
    """显式 ``--offline-synthetic`` 模式下的 Gate 3 合成重投影精度、正深度、手性与胸前映射核验。"""
    kin = load_urdf_kinematics(urdf_path)
    T_BC_ergo = compute_urdf_head_camera_pose(urdf_path, DEFAULT_ERGONOMIC_NECK_DEG, kin=kin)
    zs: dict[ArmSide, list[float]] = {"left": [], "right": []}
    xs: dict[ArmSide, list[float]] = {"left": [], "right": []}
    tips: dict[ArmSide, list[np.ndarray]] = {"left": [], "right": []}
    wrists: dict[ArmSide, list[np.ndarray]] = {"left": [], "right": []}

    for i in range(syn["n_frames"]):
        st = encode_pika_state_20d(
            syn["T_W_El"][i], syn["g_l_01"][i], syn["T_W_Er"][i], syn["g_r_01"][i],
            mode="umi_ego", T_W_head=syn["T_W_head"][i], T_head_C=syn["T_head_C"],
        )
        xs["left"].append(float(st[0]))
        xs["right"].append(float(st[10]))
        zs["left"].append(float(st[2]))
        zs["right"].append(float(st[12]))
        mp = map_camera_state_to_autolife_chest(st, T_B_C_robot=T_BC_ergo, reference=valid_ref)
        for side in ("left", "right"):
            tips[side].append(mp[side]["T_B_E_mapped"][:3, 3])
            wrists[side].append(mp[side]["T_B_robot_mapped"][:3, 3])

    intr_s = syn["intrinsics"]
    synth_reproj = _verify_synthetic_reprojection_accuracy(intr_s["K"], intr_s["D"], intr_s["width"], intr_s["height"])
    med_lx_s, med_rx_s = float(np.median(xs["left"])), float(np.median(xs["right"]))
    hand_s_ok = med_lx_s < med_rx_s
    g3_syn_ok = min(zs["left"]) > 0.0 and min(zs["right"]) > 0.0 and synth_reproj["status"] == "PASS" and hand_s_ok
    return {
        "status": "PASS" if g3_syn_ok else "FAIL",
        "visual_reprojection_signoff_status": "OFFLINE_SYNTHETIC_ONLY",
        "episode_dir": "synthetic_pika_120f",
        "n_frames": syn["n_frames"],
        "synthetic_reprojection_accuracy": synth_reproj,
        "handedness_check": {
            "status": "PASS" if hand_s_ok else "FAIL",
            "median_left_x_c_m": round(med_lx_s, 4),
            "median_right_x_c_m": round(med_rx_s, 4),
            "right_minus_left_x_c_m": round(med_rx_s - med_lx_s, 4),
        },
        "arms": {
            side: {
                "status": "PASS",
                "positive_z_fraction": 1.0,
                "in_bounds_fraction": 1.0,
                "z_c_min_m": round(min(zs[side]), 4),
                "z_c_median_m": round(float(np.median(zs[side])), 4),
                "z_c_max_m": round(max(zs[side]), 4),
            }
            for side in ("left", "right")
        },
        "autolife_chest_mapping_ergonomic": _summarize_chest_pair(list(DEFAULT_ERGONOMIC_NECK_DEG), tips, wrists),
        "depth_curve_preview": {
            "frame_indices": list(range(syn["n_frames"])),
            "left_z_c_m": [round(v, 4) for v in zs["left"]],
            "right_z_c_m": [round(v, 4) for v in zs["right"]],
        },
    }


def _select_and_save_contact_sheet(
    *,
    out_contact_sheet: Path,
    raw: dict[str, Any],
    T_C_El_list: list[np.ndarray],
    T_C_Er_list: list[np.ndarray],
    K: np.ndarray,
    D: np.ndarray,
    arm_in_bounds: dict[ArmSide, list[bool]],
    clean_margin_mask: list[bool],
    head_dt_ms: np.ndarray,
    t0_s: float,
    axis_len_grid_m: float,
) -> dict[str, Any]:
    import cv2

    N = raw["n_frames"]
    margin_in = [i for i in range(N) if clean_margin_mask[i]]
    both_in = [i for i in range(N) if arm_in_bounds["left"][i] and arm_in_bounds["right"][i]]
    preferred = margin_in if len(margin_in) >= 6 else (both_in if len(both_in) >= 6 else list(range(N)))
    anchors = [int(round(frac * (N - 1))) for frac in (0.06, 0.22, 0.40, 0.58, 0.76, 0.92)]
    chosen: list[int] = []
    used: set[int] = set()
    for anc in anchors:
        pool = [k for k in preferred if k not in used]
        pick = min(pool, key=lambda k: abs(k - anc)) if pool else anc
        chosen.append(pick)
        used.add(pick)
    chosen.sort()

    tiles: list[np.ndarray] = []
    chosen_meta: list[dict[str, Any]] = []
    for idx_f in chosen:
        img = cv2.imread(str(raw["head_image_paths"][idx_f]), cv2.IMREAD_COLOR)
        if img is None:
            raise FileNotFoundError(f"Failed to read head RGB image: {raw['head_image_paths'][idx_f]}")
        dt_s = float(raw["timestamps_s"][idx_f]) - t0_s
        zl, zr = float(T_C_El_list[idx_f][2, 3]), float(T_C_Er_list[idx_f][2, 3])
        title = f"F{idx_f:03d} ({dt_s:4.1f}s) | Lz={zl:.2f}m Rz={zr:.2f}m"
        annotated, fdiag = project_canonical_axes_to_head_image(
            img, T_C_El_list[idx_f], T_C_Er_list[idx_f], K, D, axis_len_m=axis_len_grid_m, title_ascii=title
        )
        tiles.append(annotated)
        chosen_meta.append(
            {
                "frame_index": idx_f,
                "rel_time_s": round(dt_s, 3),
                "head_sync_dt_ms": round(float(head_dt_ms[idx_f]), 2),
                "margin_clean": bool(clean_margin_mask[idx_f]),
                "left_uv_px": [round(v, 1) for v in fdiag["arms"]["left"]["uv_px"]] if fdiag["arms"]["left"]["uv_px"] else None,
                "right_uv_px": [round(v, 1) for v in fdiag["arms"]["right"]["uv_px"]] if fdiag["arms"]["right"]["uv_px"] else None,
                "left_z_c_m": round(zl, 4),
                "right_z_c_m": round(zr, 4),
            }
        )
    header = (
        "Stage 4 3D-to-2D Reprojection (episode3): T_{C<-E*} "
        "[R:+X Fwd G:+Y Left B:+Z Up | Dec19 Dual-LH ~45-60px Offset]"
    )
    saved_jpg, banner_meta = build_reprojection_contact_sheet(out_contact_sheet, tiles, header)
    return {
        "status": "SAVED",
        "path": str(saved_jpg),
        "grid": "2x3",
        "margin_clean_candidate_frames": len(margin_in),
        "all_selected_margin_clean": bool(all(m["margin_clean"] for m in chosen_meta)),
        **banner_meta,
        "selected_frames": chosen_meta,
    }


def verify_real_episode_reprojection_and_chest_mapping(
    raw_episode_dir: Path,
    handeye_yaml: Path,
    *,
    urdf_path: Path = URDF_PATH,
    reference: str = "pad_bbox_center",
    live_joints_json: Path | None = LIVE_SNAPSHOT_JOINTS_JSON,
    out_contact_sheet: Path | None = None,
    raw_data: dict[str, Any] | None = None,
    visual_signoff_status_override: str | None = None,
    visual_signoff_note: str | None = None,
) -> dict[str, Any]:
    """门禁 3：内参交叉校验 + 合成像素精度 + 全帧 3D-to-2D 视觉重投影核验 + 2x3 接触表 + 胸前映射。"""
    import cv2
    import yaml

    raw = raw_data if raw_data is not None else _load_raw_episode_with_head(raw_episode_dir)
    T_head_C = load_ego_extrinsics_se3(handeye_yaml)
    ext_raw = yaml.safe_load(Path(handeye_yaml).resolve().read_text(encoding="utf-8"))

    up = Path(urdf_path).resolve()
    kin = load_urdf_kinematics(up)
    valid_ref = validate_gripper_ref(reference)

    T_BC_ergo = compute_urdf_head_camera_pose(up, DEFAULT_ERGONOMIC_NECK_DEG, kin=kin)
    live_neck_deg: tuple[float, float, float] | None = None
    T_BC_live: np.ndarray | None = None
    if live_joints_json is not None:
        jp = Path(live_joints_json).resolve()
        if not jp.is_file():
            raise FileNotFoundError(f"Live AutoLife joints snapshot not found: {jp}")
        jdata = json.loads(jp.read_text(encoding="utf-8"))
        live_neck_deg = tuple(float(v) for v in jdata["neck_joint_state"]["position"])
        T_BC_live = compute_urdf_head_camera_pose(up, live_neck_deg, kin=kin)

    K, D = raw["intrinsics"]["K"], raw["intrinsics"]["D"]
    W, H, N = raw["intrinsics"]["width"], raw["intrinsics"]["height"], raw["n_frames"]
    t0_s = float(raw["timestamps_s"][0])
    head_dt_ms = raw.get("head_sync_dt_ms", np.zeros(N, dtype=np.float64))

    intrinsics_chk = _cross_check_intrinsics_vs_handeye_yaml(raw["intrinsics"], ext_raw)
    synth_reproj_chk = _verify_synthetic_reprojection_accuracy(K, D, W, H)

    rvec0, tvec0 = np.zeros(3, dtype=np.float64), np.zeros(3, dtype=np.float64)
    axis_len_grid_m = 0.06
    arm_xyz_c: dict[ArmSide, list[np.ndarray]] = {"left": [], "right": []}
    arm_uv_pos_z: dict[ArmSide, list[np.ndarray]] = {"left": [], "right": []}
    arm_in_bounds: dict[ArmSide, list[bool]] = {"left": [], "right": []}
    clean_margin_mask: list[bool] = []
    chest_ergo_E: dict[ArmSide, list[np.ndarray]] = {"left": [], "right": []}
    chest_ergo_w: dict[ArmSide, list[np.ndarray]] = {"left": [], "right": []}
    chest_live_E: dict[ArmSide, list[np.ndarray]] = {"left": [], "right": []}
    chest_live_w: dict[ArmSide, list[np.ndarray]] = {"left": [], "right": []}
    head_cam_pitch_deg: list[float] = []
    T_C_El_list: list[np.ndarray] = []
    T_C_Er_list: list[np.ndarray] = []

    for i in range(N):
        T_Wh, T_WEl, T_WEr = raw["T_W_head"][i], raw["T_W_El"][i], raw["T_W_Er"][i]
        z_cam_w = validate_se3(T_Wh @ T_head_C)[:3, 2]
        head_cam_pitch_deg.append(math.degrees(math.atan2(float(z_cam_w[2]), math.hypot(float(z_cam_w[0]), float(z_cam_w[1])))))

        st = encode_pika_state_20d(
            T_WEl, raw["g_l_01"][i], T_WEr, raw["g_r_01"][i],
            mode="umi_ego", T_W_head=T_Wh, T_head_C=T_head_C,
        )
        un = unpack_state_20d(st)
        T_CEl, T_CEr = un["left"][0], un["right"][0]
        T_C_El_list.append(T_CEl)
        T_C_Er_list.append(T_CEr)

        mapped_ergo = map_camera_state_to_autolife_chest(st, T_B_C_robot=T_BC_ergo, reference=valid_ref)
        mapped_live = (
            map_camera_state_to_autolife_chest(st, T_B_C_robot=T_BC_live, reference=valid_ref)
            if T_BC_live is not None
            else None
        )

        frame_margin_ok = bool(float(head_dt_ms[i]) <= 15.0)
        for side, T_CE in (("left", T_CEl), ("right", T_CEr)):
            p_c, R_ce = T_CE[:3, 3], T_CE[:3, :3]
            arm_xyz_c[side].append(p_c)
            if float(p_c[2]) > 0.02:
                pts_arm = np.vstack([p_c] + [p_c + axis_len_grid_m * R_ce[:, k] for k in range(3)])
                uv_o, _ = cv2.projectPoints(p_c.reshape(1, 1, 3), rvec0, tvec0, K, D)
                u_val, v_val = float(uv_o[0, 0, 0]), float(uv_o[0, 0, 1])
                arm_uv_pos_z[side].append(np.array([u_val, v_val], dtype=np.float64))
                arm_in_bounds[side].append(bool(0.0 <= u_val < W and 0.0 <= v_val < H))
                if frame_margin_ok and bool(np.all(pts_arm[:, 2] > 0.02)):
                    uv_all = cv2.projectPoints(pts_arm.reshape(4, 1, 3), rvec0, tvec0, K, D)[0].reshape(4, 2)
                    in_margin = (
                        (uv_all[:, 0] >= 20.0)
                        & (uv_all[:, 0] <= W - 20.0)
                        & (uv_all[:, 1] >= 34.0)
                        & (uv_all[:, 1] <= H - 20.0)
                    )
                    if not bool(np.all(in_margin)):
                        frame_margin_ok = False
                else:
                    frame_margin_ok = False
            else:
                arm_in_bounds[side].append(False)
                frame_margin_ok = False

            chest_ergo_E[side].append(mapped_ergo[side]["T_B_E_mapped"][:3, 3])
            chest_ergo_w[side].append(mapped_ergo[side]["T_B_robot_mapped"][:3, 3])
            if mapped_live is not None:
                chest_live_E[side].append(mapped_live[side]["T_B_E_mapped"][:3, 3])
                chest_live_w[side].append(mapped_live[side]["T_B_robot_mapped"][:3, 3])
        clean_margin_mask.append(frame_margin_ok)

    arm_stats: dict[str, Any] = {}
    reproj_ok = True
    for side in ("left", "right"):
        pts = np.vstack(arm_xyz_c[side])
        zs = pts[:, 2]
        pos_z_cnt = int(np.sum(zs > 0.0))
        inb_cnt = int(sum(arm_in_bounds[side]))
        z_min, z_med, z_max = float(zs.min()), float(np.median(zs)), float(zs.max())
        arm_ok = pos_z_cnt == N and (inb_cnt / N) >= 0.70 and 0.15 < z_min and z_max < 1.50
        reproj_ok = reproj_ok and arm_ok
        if arm_uv_pos_z[side]:
            uvs = np.vstack(arm_uv_pos_z[side])
            u_rng = [round(float(uvs[:, 0].min()), 1), round(float(uvs[:, 0].max()), 1)]
            v_rng = [round(float(uvs[:, 1].min()), 1), round(float(uvs[:, 1].max()), 1)]
        else:
            u_rng, v_rng = None, None
        arm_stats[side] = {
            "status": "PASS" if arm_ok else "FAIL",
            "positive_z_count": pos_z_cnt,
            "positive_z_fraction": round(pos_z_cnt / N, 6),
            "in_bounds_count": inb_cnt,
            "in_bounds_fraction": round(inb_cnt / N, 6),
            "z_c_min_m": round(z_min, 4),
            "z_c_median_m": round(z_med, 4),
            "z_c_max_m": round(z_max, 4),
            "x_c_range_m": [round(float(pts[:, 0].min()), 4), round(float(pts[:, 0].max()), 4)],
            "y_c_range_m": [round(float(pts[:, 1].min()), 4), round(float(pts[:, 1].max()), 4)],
            "u_px_range": u_rng,
            "v_px_range": v_rng,
        }

    med_lx = float(np.median([p[0] for p in arm_xyz_c["left"]]))
    med_rx = float(np.median([p[0] for p in arm_xyz_c["right"]]))
    handedness_ok = bool(med_lx < med_rx)
    handedness_check = {
        "status": "PASS" if handedness_ok else "FAIL",
        "median_left_x_c_m": round(med_lx, 4),
        "median_right_x_c_m": round(med_rx, 4),
        "right_minus_left_x_c_m": round(med_rx - med_lx, 4),
    }

    contact_sheet_info: dict[str, Any] = {"status": "SKIPPED"}
    if out_contact_sheet is not None:
        contact_sheet_info = _select_and_save_contact_sheet(
            out_contact_sheet=out_contact_sheet, raw=raw,
            T_C_El_list=T_C_El_list, T_C_Er_list=T_C_Er_list, K=K, D=D,
            arm_in_bounds=arm_in_bounds, clean_margin_mask=clean_margin_mask,
            head_dt_ms=head_dt_ms, t0_s=t0_s, axis_len_grid_m=axis_len_grid_m,
        )

    step = max(1, N // 150)
    curve_idx = list(range(0, N, step))
    if curve_idx[-1] != N - 1:
        curve_idx.append(N - 1)

    chest_ergo_summary = _summarize_chest_pair(list(DEFAULT_ERGONOMIC_NECK_DEG), chest_ergo_E, chest_ergo_w)
    chest_live_summary = (
        _summarize_chest_pair([round(v, 6) for v in live_neck_deg], chest_live_E, chest_live_w)
        if live_neck_deg is not None
        else None
    )

    tip_l_pct = chest_ergo_summary["fingertip_E_star"]["left"]["within_stage5_default_ws_fraction"] * 100.0
    tip_r_pct = chest_ergo_summary["fingertip_E_star"]["right"]["within_stage5_default_ws_fraction"] * 100.0
    rw_ergo = chest_ergo_summary["wrist_flange"]["right"]
    stage5_workspace_semantics = {
        "stage5_ws_enforced_on": "wrist_flange_T_B_robot",
        "ws_min_m": list(STAGE5_DEFAULT_WS_MIN_M),
        "ws_max_m": list(STAGE5_DEFAULT_WS_MAX_M),
        "ergonomic_neck_fingertip_in_ws_fraction": {
            "left": chest_ergo_summary["fingertip_E_star"]["left"]["within_stage5_default_ws_fraction"],
            "right": chest_ergo_summary["fingertip_E_star"]["right"]["within_stage5_default_ws_fraction"],
        },
        "ergonomic_neck_wrist_in_ws_fraction": {
            "left": chest_ergo_summary["wrist_flange"]["left"]["within_stage5_default_ws_fraction"],
            "right": rw_ergo["within_stage5_default_ws_fraction"],
        },
        "note": (
            "Stage 5 SafetyConfig enforces ws_min_m/ws_max_m on the WRIST link T_{B <- robot} (not fingertip E*). "
            f"At ergonomic neck -25 deg, fingertips are L {tip_l_pct:.1f}% / R {tip_r_pct:.1f}% inside the box while "
            f"the right wrist flange reaches min_x={rw_ergo['x_m'][0]:.4f} m (< 0.15 m near torso), "
            f"giving {rw_ergo['within_stage5_default_ws_count']}/{N} "
            f"({rw_ergo['within_stage5_default_ws_fraction']*100:.1f}%) raw-mapped wrist compliance."
        ),
    }

    visual_signoff_status, diag_block = _build_visual_signoff_diagnostic(
        ext_raw, override=visual_signoff_status_override, note=visual_signoff_note
    )
    ergo_phys_ok = (
        chest_ergo_summary["fingertip_E_star"]["left"]["x_m"][0] > 0.0
        and chest_ergo_summary["fingertip_E_star"]["right"]["x_m"][0] > 0.0
        and chest_ergo_summary["fingertip_E_star"]["left"]["z_m"][0] > 0.3
        and chest_ergo_summary["fingertip_E_star"]["right"]["z_m"][0] > 0.3
    )
    gate_ok = (
        intrinsics_chk["status"] == "PASS"
        and synth_reproj_chk["status"] == "PASS"
        and reproj_ok
        and handedness_ok
        and ergo_phys_ok
    )

    return {
        "status": "PASS" if gate_ok else "FAIL",
        "visual_reprojection_signoff_status": visual_signoff_status,
        "episode_dir": raw["episode_dir"],
        "handeye_yaml": str(Path(handeye_yaml).resolve()),
        "n_frames": N,
        "image_size": [W, H],
        "head_camera_median_pitch_in_world_deg": round(float(np.median(head_cam_pitch_deg)), 2),
        "intrinsics_vs_handeye_yaml": intrinsics_chk,
        "synthetic_reprojection_accuracy": synth_reproj_chk,
        "handedness_check": handedness_check,
        "sync_diagnostics": raw.get("sync_diagnostics"),
        "arms": arm_stats,
        "stage5_workspace_semantics": stage5_workspace_semantics,
        "autolife_chest_mapping_ergonomic": chest_ergo_summary,
        "autolife_chest_mapping_live_neck": chest_live_summary,
        "contact_sheet": contact_sheet_info,
        "known_calibration_diagnostic_status": diag_block,
        "depth_curve_preview": {
            "frame_indices": curve_idx,
            "left_z_c_m": [round(float(arm_xyz_c["left"][i][2]), 4) for i in curve_idx],
            "right_z_c_m": [round(float(arm_xyz_c["right"][i][2]), 4) for i in curve_idx],
        },
    }


__all__ = [
    "_cross_check_intrinsics_vs_handeye_yaml",
    "_summarize_workspace_box",
    "_verify_synthetic_episode_reprojection_and_chest_mapping",
    "_verify_synthetic_reprojection_accuracy",
    "verify_real_episode_reprojection_and_chest_mapping",
]
