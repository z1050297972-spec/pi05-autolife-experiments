"""Stage 3 门禁 1–3：原始轨迹对齐加载、无噪声往返、加噪 Gram-Schmidt 漂移与跨底座不变性验收。"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from data_pipeline.raw_sync import nearest_indices, parse_timestamp_ns
from relative_pose import (
    DEFAULT_PIKA_MAX_OPEN_M,
    apply_action_20d_to_autolife_wrists,
    autolife_wrist_to_canonical,
    compose_step_deltas_to_chunk_anchored,
    compute_local_delta_se3,
    decompose_chunk_anchored_to_step_deltas,
    encode_chunk_anchored_actions_20d,
    encode_trajectory_step_actions_20d,
    normalize_gripper_01,
    pack_bimanual_action_20d,
    pika_pose_to_canonical,
    rollout_action_chunk_on_autolife,
    unpack_bimanual_action_20d,
)
from rigid_body.pika_extrinsics import get_pika_canonical_transform
from rigid_body.urdf_loader import load_urdf_kinematics
from se3_math import (
    delta_se3_from_axis_angle,
    make_validated_se3 as make_se3,
    reject_booleans,
    rpy_to_rotmat,
    se3_error,
    so3_orthogonality_metrics,
    validate_se3,
)
from verification.paths import URDF_PATH
from verification.stage_audits.se3_arc_audit import _load_pose_json_se3


def _load_raw_episode_aligned_poses(
    episode_dir: Path,
    *,
    T_pika_l_E: np.ndarray | None = None,
    T_pika_r_E: np.ndarray | None = None,
    max_open_m: float = DEFAULT_PIKA_MAX_OPEN_M,
) -> dict[str, Any]:
    """按头摄 30Hz 纳秒时间轴读取原始录制目录的双手位姿（转入 ``E*``）与夹爪开度。"""
    ep_dir = Path(episode_dir).resolve()

    def _load_ts_files(rel: str, ext: str) -> list[tuple[int, Path]]:
        items: list[tuple[int, Path]] = []
        for p in sorted((ep_dir / rel).glob(f"*{ext}")):
            try:
                items.append((parse_timestamp_ns(p.stem), p))
            except ValueError:
                continue
        items.sort(key=lambda item: item[0])
        return items

    ref_cam = _load_ts_files("camera/color/pikaDepthCamera_h", ".jpg")
    if len(ref_cam) < 10:
        ref_cam = _load_ts_files("camera/color/pikaDepthCamera_l", ".jpg")
    pl = _load_ts_files("localization/pose/pika_l", ".json")
    pr = _load_ts_files("localization/pose/pika_r", ".json")
    gl = _load_ts_files("gripper/encoder/pika_l", ".json")
    gr = _load_ts_files("gripper/encoder/pika_r", ".json")
    if min(len(ref_cam), len(pl), len(pr), len(gl), len(gr)) < 10:
        raise ValueError(f"Incomplete raw episode channels in {ep_dir}.")

    def _nearest_paths(stream: list[tuple[int, Path]], ref_ns: np.ndarray) -> list[Path]:
        st_ns = np.array([x[0] for x in stream], dtype=np.int64)
        pick = nearest_indices(ref_ns, st_ns)
        return [stream[int(i)][1] for i in pick]

    ref_ns = np.array([x[0] for x in ref_cam], dtype=np.int64)
    pl_paths = _nearest_paths(pl, ref_ns)
    pr_paths = _nearest_paths(pr, ref_ns)
    gl_paths = _nearest_paths(gl, ref_ns)
    gr_paths = _nearest_paths(gr, ref_ns)

    T_pl_E = get_pika_canonical_transform("left") if T_pika_l_E is None else validate_se3(T_pika_l_E)
    T_pr_E = get_pika_canonical_transform("right") if T_pika_r_E is None else validate_se3(T_pika_r_E)

    T_W_El = [pika_pose_to_canonical(_load_pose_json_se3(p), "left", T_pika_E=T_pl_E) for p in pl_paths]
    T_W_Er = [pika_pose_to_canonical(_load_pose_json_se3(p), "right", T_pika_E=T_pr_E) for p in pr_paths]
    grip_l = [
        normalize_gripper_01(json.loads(p.read_text(encoding="utf-8"))["distance"], max_open_m=max_open_m)
        for p in gl_paths
    ]
    grip_r = [
        normalize_gripper_01(json.loads(p.read_text(encoding="utf-8"))["distance"], max_open_m=max_open_m)
        for p in gr_paths
    ]
    return {
        "episode_dir": str(ep_dir),
        "n_frames": len(ref_cam),
        "T_W_El": T_W_El,
        "T_W_Er": T_W_Er,
        "g_l_01": grip_l,
        "g_r_01": grip_r,
    }


def verify_roundtrip_and_noise_stress(
    T_W_El: list[np.ndarray],
    g_l_01: list[float],
    T_W_Er: list[np.ndarray],
    g_r_01: list[float],
    *,
    chunk_size: int = 50,
    noise_pos_std_m: float = 0.0015,
    noise_rot6d_std: float = 0.02,
    noise_grip_std: float = 0.02,
    seed: int = 20260303,
) -> dict[str, Any]:
    """门禁 1 & 2：无噪声闭环往返（<1e-6 m / <1e-5°）+ 加噪预测 Gram-Schmidt 正交化与 50 步漂移对比。"""
    L = len(T_W_El)
    step_actions = encode_trajectory_step_actions_20d(T_W_El, g_l_01, T_W_Er, g_r_01)

    clean_max_pos_err_m = 0.0
    clean_max_rot_err_deg = 0.0
    clean_max_grip_err = 0.0
    for side, T_gt, g_gt in (("left", T_W_El, g_l_01), ("right", T_W_Er, g_r_01)):
        T_rec = T_gt[0].copy()
        for t in range(L - 1):
            unpacked = unpack_bimanual_action_20d(step_actions[t])
            dT, g_rec = unpacked[side]
            T_rec = validate_se3(T_rec @ dT)
            err = se3_error(T_rec, T_gt[t + 1])
            clean_max_pos_err_m = max(clean_max_pos_err_m, err["pos_err_m"])
            clean_max_rot_err_deg = max(clean_max_rot_err_deg, err["rot_err_deg"])
            clean_max_grip_err = max(clean_max_grip_err, abs(g_rec - g_gt[t + 1]))
        last_u = unpack_bimanual_action_20d(step_actions[-1])
        last_dT, last_g = last_u[side]
        last_err = se3_error(last_dT, np.eye(4))
        clean_max_pos_err_m = max(clean_max_pos_err_m, last_err["pos_err_m"])
        clean_max_rot_err_deg = max(clean_max_rot_err_deg, last_err["rot_err_deg"])
        clean_max_grip_err = max(clean_max_grip_err, abs(last_g - g_gt[-1]))

    test_starts = sorted({0, max(0, L // 3), max(0, L - 20), max(0, L - 1)})
    chunk_bijection_max_pos_m = 0.0
    chunk_bijection_max_rot_deg = 0.0
    chunk_bijection_max_grip_err = 0.0
    compose_max_20d_abs = 0.0
    decomp_max_pos_m = 0.0
    decomp_max_rot_deg = 0.0
    decomp_max_grip_err = 0.0
    decomp_max_20d_abs = 0.0
    for t0 in test_starts:
        idxs = [min(t0 + k, L - 1) for k in range(chunk_size)]
        step_window = step_actions[idxs]
        composed = compose_step_deltas_to_chunk_anchored(step_window)
        direct = encode_chunk_anchored_actions_20d(
            T_W_El, g_l_01, T_W_Er, g_r_01, start_idx=t0, chunk_size=chunk_size
        )
        decomposed = decompose_chunk_anchored_to_step_deltas(composed)
        compose_max_20d_abs = max(compose_max_20d_abs, float(np.max(np.abs(composed - direct))))
        decomp_max_20d_abs = max(decomp_max_20d_abs, float(np.max(np.abs(decomposed - step_window))))
        for k in range(chunk_size):
            u_c = unpack_bimanual_action_20d(composed[k])
            u_d = unpack_bimanual_action_20d(direct[k])
            u_s0 = unpack_bimanual_action_20d(step_window[k])
            u_s1 = unpack_bimanual_action_20d(decomposed[k])
            for side in ("left", "right"):
                ec = se3_error(u_c[side][0], u_d[side][0])
                es = se3_error(u_s1[side][0], u_s0[side][0])
                chunk_bijection_max_pos_m = max(chunk_bijection_max_pos_m, ec["pos_err_m"])
                chunk_bijection_max_rot_deg = max(chunk_bijection_max_rot_deg, ec["rot_err_deg"])
                chunk_bijection_max_grip_err = max(chunk_bijection_max_grip_err, abs(u_c[side][1] - u_d[side][1]))
                decomp_max_pos_m = max(decomp_max_pos_m, es["pos_err_m"])
                decomp_max_rot_deg = max(decomp_max_rot_deg, es["rot_err_deg"])
                decomp_max_grip_err = max(decomp_max_grip_err, abs(u_s1[side][1] - u_s0[side][1]))

    rng = np.random.default_rng(seed)
    t_mid = min(max(0, L // 4), max(0, L - chunk_size - 1))
    mid_idxs = [min(t_mid + k, L - 1) for k in range(chunk_size)]
    clean_step_win = step_actions[mid_idxs]
    clean_chunk_win = encode_chunk_anchored_actions_20d(
        T_W_El, g_l_01, T_W_Er, g_r_01, start_idx=t_mid, chunk_size=chunk_size
    )

    def _add_noise(mat: np.ndarray) -> np.ndarray:
        noisy = mat.copy()
        for off in (0, 10):
            noisy[:, off : off + 3] += rng.normal(0.0, noise_pos_std_m, size=(mat.shape[0], 3))
            noisy[:, off + 3 : off + 9] += rng.normal(0.0, noise_rot6d_std, size=(mat.shape[0], 6))
            noisy[:, off + 9] += rng.normal(0.0, noise_grip_std, size=(mat.shape[0],))
        return noisy

    noisy_chunk = _add_noise(clean_chunk_win)
    noisy_step = _add_noise(clean_step_win)

    max_orth_err = 0.0
    max_det_err = 0.0
    chunk_curve_mm: list[float] = []
    step_curve_mm: list[float] = []
    chunk_rot_curve_deg: list[float] = []
    step_rot_curve_deg: list[float] = []

    T_step_cur_l = T_W_El[t_mid].copy()
    T_step_cur_r = T_W_Er[t_mid].copy()
    for k in range(chunk_size):
        u_nc = unpack_bimanual_action_20d(noisy_chunk[k], clip_gripper=True)
        u_ns = unpack_bimanual_action_20d(noisy_step[k], clip_gripper=True)
        for u in (u_nc, u_ns):
            for side in ("left", "right"):
                m = so3_orthogonality_metrics(u[side][0][:3, :3])
                max_orth_err = max(max_orth_err, m["orthogonality_fro_err"])
                max_det_err = max(max_det_err, m["det_err"])

        tk = min(t_mid + k + 1, L - 1)
        T_c_l = T_W_El[t_mid] @ u_nc["left"][0]
        T_c_r = T_W_Er[t_mid] @ u_nc["right"][0]
        T_step_cur_l = T_step_cur_l @ u_ns["left"][0]
        T_step_cur_r = T_step_cur_r @ u_ns["right"][0]

        ec_l = se3_error(T_c_l, T_W_El[tk])
        ec_r = se3_error(T_c_r, T_W_Er[tk])
        es_l = se3_error(T_step_cur_l, T_W_El[tk])
        es_r = se3_error(T_step_cur_r, T_W_Er[tk])
        chunk_curve_mm.append(round(0.5 * (ec_l["pos_err_mm"] + ec_r["pos_err_mm"]), 3))
        step_curve_mm.append(round(0.5 * (es_l["pos_err_mm"] + es_r["pos_err_mm"]), 3))
        chunk_rot_curve_deg.append(round(0.5 * (ec_l["rot_err_deg"] + ec_r["rot_err_deg"]), 3))
        step_rot_curve_deg.append(round(0.5 * (es_l["rot_err_deg"] + es_r["rot_err_deg"]), 3))

    clean_ok = clean_max_pos_err_m < 1e-6 and clean_max_rot_err_deg < 1e-5 and clean_max_grip_err < 1e-12
    bijection_ok = (
        chunk_bijection_max_pos_m < 1e-6
        and chunk_bijection_max_rot_deg < 1e-5
        and chunk_bijection_max_grip_err < 1e-12
        and compose_max_20d_abs < 1e-6
        and decomp_max_pos_m < 1e-6
        and decomp_max_rot_deg < 1e-5
        and decomp_max_grip_err < 1e-12
        and decomp_max_20d_abs < 1e-6
    )
    gram_schmidt_ok = max_orth_err < 1e-13 and max_det_err < 1e-13

    return {
        "status": "PASS" if (clean_ok and bijection_ok and gram_schmidt_ok) else "FAIL",
        "n_frames": L,
        "chunk_size": chunk_size,
        "clean_full_trajectory_roundtrip": {
            "max_pos_err_m": clean_max_pos_err_m,
            "max_rot_err_deg": clean_max_rot_err_deg,
            "max_grip_err": clean_max_grip_err,
            "passed_1e6m_1e5deg_gate": clean_ok,
        },
        "scheme_a_step_chunk_bijection": {
            "tested_start_indices": test_starts,
            "compose_vs_direct_max_pos_err_m": chunk_bijection_max_pos_m,
            "compose_vs_direct_max_rot_err_deg": chunk_bijection_max_rot_deg,
            "compose_vs_direct_max_grip_err": chunk_bijection_max_grip_err,
            "compose_vs_direct_max_20d_abs": compose_max_20d_abs,
            "decompose_roundtrip_max_pos_err_m": decomp_max_pos_m,
            "decompose_roundtrip_max_rot_err_deg": decomp_max_rot_deg,
            "decompose_roundtrip_max_grip_err": decomp_max_grip_err,
            "decompose_roundtrip_max_20d_abs": decomp_max_20d_abs,
            "passed": bijection_ok,
        },
        "noisy_prediction_gram_schmidt": {
            "noise_pos_std_mm": noise_pos_std_m * 1000.0,
            "noise_rot6d_std": noise_rot6d_std,
            "noise_grip_std": noise_grip_std,
            "max_so3_orthogonality_fro_err": max_orth_err,
            "max_so3_det_err": max_det_err,
            "passed_so3_constraints": gram_schmidt_ok,
            "chunk_anchored_end_pos_err_mm": chunk_curve_mm[-1],
            "step_chained_end_pos_err_mm": step_curve_mm[-1],
            "chunk_anchored_max_pos_err_mm": max(chunk_curve_mm),
            "step_chained_max_pos_err_mm": max(step_curve_mm),
            "chunk_anchored_end_rot_err_deg": chunk_rot_curve_deg[-1],
            "step_chained_end_rot_err_deg": step_rot_curve_deg[-1],
            "drift_reduction_factor": round(step_curve_mm[-1] / max(chunk_curve_mm[-1], 1e-6), 2),
            "chunk_anchored_curve_mm": chunk_curve_mm,
            "step_chained_curve_mm": step_curve_mm,
        },
    }


def verify_base_frame_invariance(
    sample_chunk_20d: np.ndarray,
    *,
    urdf_path: Path = URDF_PATH,
    reference: str = "pad_bbox_center",
) -> dict[str, Any]:
    """门禁 3：跨底座朝向不变性测试（6 种任意 3D 底座旋转+平移下，局部 ``E*`` 物理运动 100% 一致）。"""
    kin = load_urdf_kinematics(Path(urdf_path).resolve())
    q_reach = {"Joint_Left_Elbow": 90.0, "Joint_Right_Elbow": -90.0}
    T_B0_wl = kin.fk("Link_Left_Wrist_Lower_to_Gripper", q_reach, base_link="Link_Zero_Point")
    T_B0_wr = kin.fk("Link_Right_Wrist_Lower_to_Gripper", q_reach, base_link="Link_Zero_Point")

    probes_l = [
        ("forward_+50mm", delta_se3_from_axis_angle((0, 0, 1), 0.0, (0.050, 0.0, 0.0)), 0.35),
        ("left_+30mm", delta_se3_from_axis_angle((0, 0, 1), 0.0, (0.0, 0.030, 0.0)), 0.40),
        ("up_+20mm", delta_se3_from_axis_angle((0, 0, 1), 0.0, (0.0, 0.0, 0.020)), 0.45),
        ("yaw_left_+45deg", delta_se3_from_axis_angle((0, 0, 1), 45.0, (0.0, 0.0, 0.0)), 0.50),
        ("pitch_-30deg", delta_se3_from_axis_angle((0, 1, 0), -30.0, (0.0, 0.0, 0.0)), 0.55),
        ("roll_+60deg", delta_se3_from_axis_angle((1, 0, 0), 60.0, (0.0, 0.0, 0.0)), 0.60),
    ]
    probes_r = [
        ("forward_+35mm", delta_se3_from_axis_angle((0, 0, 1), 0.0, (0.035, 0.0, 0.0)), 0.85),
        ("right_-25mm", delta_se3_from_axis_angle((0, 0, 1), 0.0, (0.0, -0.025, 0.0)), 0.80),
        ("down_-15mm", delta_se3_from_axis_angle((0, 0, 1), 0.0, (0.0, 0.0, -0.015)), 0.75),
        ("yaw_right_-35deg", delta_se3_from_axis_angle((0, 0, 1), -35.0, (0.0, 0.0, 0.0)), 0.70),
        ("pitch_+25deg", delta_se3_from_axis_angle((0, 1, 0), 25.0, (0.0, 0.0, 0.0)), 0.65),
        ("roll_-50deg", delta_se3_from_axis_angle((1, 0, 0), -50.0, (0.0, 0.0, 0.0)), 0.25),
    ]
    probe_actions = np.vstack(
        [pack_bimanual_action_20d(dT_l, gl, dT_r, gr) for (_, dT_l, gl), (_, dT_r, gr) in zip(probes_l, probes_r)]
    )

    base_configs = [
        ("identity_0deg", make_se3(np.eye(3), [0.0, 0.0, 0.0])),
        ("yaw_-90deg_+shift", make_se3(rpy_to_rotmat(0.0, 0.0, math.radians(-90.0)), [1.2, -0.8, 0.35])),
        ("yaw_+180deg_+shift", make_se3(rpy_to_rotmat(0.0, 0.0, math.radians(180.0)), [-2.1, 0.9, -0.25])),
        ("pitch_+35deg", make_se3(rpy_to_rotmat(0.0, math.radians(35.0), 0.0), [0.4, 1.5, 0.6])),
        ("roll_-45deg", make_se3(rpy_to_rotmat(math.radians(-45.0), 0.0, 0.0), [-0.7, -1.3, 0.8])),
        (
            "arbitrary_3d_rpy_37_-52_141",
            make_se3(
                rpy_to_rotmat(math.radians(37.0), math.radians(-52.0), math.radians(141.0)),
                [2.7, -1.8, 0.9],
            ),
        ),
    ]

    reject_booleans(sample_chunk_20d, "sample_chunk_20d")
    chunk_arr = np.asarray(sample_chunk_20d, dtype=np.float64)
    if chunk_arr.ndim != 2 or chunk_arr.shape[0] < 1 or chunk_arr.shape[1] != 20:
        raise ValueError(f"Expected sample_chunk_20d shape (K>=1, 20), got {chunk_arr.shape}.")
    expected_chunk = [unpack_bimanual_action_20d(chunk_arr[k], clip_gripper=True) for k in range(chunk_arr.shape[0])]

    case_reports: list[dict[str, Any]] = []
    all_ok = True
    for name, T_room_B in base_configs:
        T_wl = validate_se3(T_room_B @ T_B0_wl)
        T_wr = validate_se3(T_room_B @ T_B0_wr)
        T_El0 = autolife_wrist_to_canonical(T_wl, "left", reference=reference)
        T_Er0 = autolife_wrist_to_canonical(T_wr, "right", reference=reference)

        probe_max_pos_m = 0.0
        probe_max_rot_deg = 0.0
        probe_max_grip_err = 0.0
        for p_idx in range(len(probes_l)):
            res_p = apply_action_20d_to_autolife_wrists(T_wl, T_wr, probe_actions[p_idx], reference=reference)
            probe_gt = {
                "left": (T_El0, probes_l[p_idx][1], probes_l[p_idx][2]),
                "right": (T_Er0, probes_r[p_idx][1], probes_r[p_idx][2]),
            }
            for side, (T_E0, dT_gt, g_gt) in probe_gt.items():
                T_E_from_wrist = autolife_wrist_to_canonical(res_p[side]["T_B_robot_cmd"], side, reference=reference)
                dT_actual = compute_local_delta_se3(T_E0, T_E_from_wrist)
                err = se3_error(dT_actual, dT_gt)
                err_self = se3_error(res_p[side]["T_B_E_cmd"], T_E_from_wrist)
                probe_max_pos_m = max(probe_max_pos_m, err["pos_err_m"], err_self["pos_err_m"])
                probe_max_rot_deg = max(probe_max_rot_deg, err["rot_err_deg"], err_self["rot_err_deg"])
                probe_max_grip_err = max(probe_max_grip_err, abs(res_p[side]["gripper_01"] - g_gt))

        ro = rollout_action_chunk_on_autolife(
            T_wl, T_wr, chunk_arr, representation="chunk_anchored", reference=reference
        )
        chunk_max_pos_m = 0.0
        chunk_max_rot_deg = 0.0
        chunk_max_grip_err = 0.0
        anchors_by_side = {"left": (T_wl, T_El0), "right": (T_wr, T_Er0)}
        for side, (T_w_anchor, T_E0_anchor) in anchors_by_side.items():
            err_w0 = se3_error(ro[side]["T_B_robot"][0], T_w_anchor)
            err_e0 = se3_error(ro[side]["T_B_E"][0], T_E0_anchor)
            chunk_max_pos_m = max(chunk_max_pos_m, err_w0["pos_err_m"], err_e0["pos_err_m"])
            chunk_max_rot_deg = max(chunk_max_rot_deg, err_w0["rot_err_deg"], err_e0["rot_err_deg"])
            for k in range(chunk_arr.shape[0]):
                T_Ek = autolife_wrist_to_canonical(ro[side]["T_B_robot"][k + 1], side, reference=reference)
                dT_act = compute_local_delta_se3(T_E0_anchor, T_Ek)
                dT_exp, g_exp = expected_chunk[k][side]
                err = se3_error(dT_act, dT_exp)
                err_self = se3_error(ro[side]["T_B_E"][k + 1], T_Ek)
                chunk_max_pos_m = max(chunk_max_pos_m, err["pos_err_m"], err_self["pos_err_m"])
                chunk_max_rot_deg = max(chunk_max_rot_deg, err["rot_err_deg"], err_self["rot_err_deg"])
                chunk_max_grip_err = max(chunk_max_grip_err, abs(ro[side]["gripper_01"][k] - g_exp))

        ok = (
            max(probe_max_pos_m, chunk_max_pos_m) < 1e-12
            and max(probe_max_rot_deg, chunk_max_rot_deg) < 1e-10
            and max(probe_max_grip_err, chunk_max_grip_err) < 1e-12
        )
        all_ok = all_ok and ok
        case_reports.append(
            {
                "base_pose": name,
                "status": "PASS" if ok else "FAIL",
                "probe_6dir_max_pos_err_m": probe_max_pos_m,
                "probe_6dir_max_rot_err_deg": probe_max_rot_deg,
                "probe_6dir_max_grip_err": probe_max_grip_err,
                "real_chunk_max_pos_err_m": chunk_max_pos_m,
                "real_chunk_max_rot_err_deg": chunk_max_rot_deg,
                "real_chunk_max_grip_err": chunk_max_grip_err,
            }
        )

    return {
        "status": "PASS" if all_ok else "FAIL",
        "num_base_poses": len(case_reports),
        "chunk_steps": int(chunk_arr.shape[0]),
        "cases": case_reports,
    }


__all__ = [
    "_load_raw_episode_aligned_poses",
    "verify_base_frame_invariance",
    "verify_roundtrip_and_noise_stress",
]
