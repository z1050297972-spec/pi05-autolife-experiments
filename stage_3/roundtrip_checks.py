"""Stage 3 门禁 1–3：原始轨迹加载、无噪声往返与加噪抗漂移验证、跨底座参考系不变性验证。"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from common.action import compose_step_deltas_to_chunk_anchored
from common.geometry import reject_booleans, so3_orthogonality_metrics
from stage_2 import orientation as s21
from stage_2 import se3_alignment as s23
from stage_3.encoding import (
    DEFAULT_PIKA_MAX_OPEN_M,
    apply_action_20d_to_autolife_wrists,
    compute_local_delta_se3,
    decompose_chunk_anchored_to_step_deltas,
    encode_chunk_anchored_actions_20d,
    encode_trajectory_step_actions_20d,
    normalize_gripper_01,
    pack_bimanual_action_20d,
    rollout_action_chunk_on_autolife,
    unpack_bimanual_action_20d,
)


def _load_raw_episode_aligned_poses(
    episode_dir: Path,
    *,
    T_pika_l_E: np.ndarray | None = None,
    T_pika_r_E: np.ndarray | None = None,
    max_open_m: float = DEFAULT_PIKA_MAX_OPEN_M,
) -> dict[str, Any]:
    """按头摄 30Hz 时间轴读取原始录制目录的双手位姿（转入 E*）与夹爪开度。"""
    ep_dir = Path(episode_dir).resolve()

    def _load_ts_files(rel: str, ext: str) -> list[tuple[float, Path]]:
        items: list[tuple[float, Path]] = []
        for p in sorted((ep_dir / rel).glob(f"*{ext}")):
            try:
                items.append((float(p.stem), p))
            except ValueError:
                continue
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

    def _nearest_paths(stream: list[tuple[float, Path]], ref_ts: np.ndarray) -> list[Path]:
        st = np.array([x[0] for x in stream], dtype=np.float64)
        idx = np.searchsorted(st, ref_ts)
        idx_l = np.clip(idx - 1, 0, len(st) - 1)
        idx_r = np.clip(idx, 0, len(st) - 1)
        pick = np.where(np.abs(st[idx_r] - ref_ts) < np.abs(st[idx_l] - ref_ts), idx_r, idx_l)
        return [stream[int(i)][1] for i in pick]

    ref_ts = np.array([x[0] for x in ref_cam], dtype=np.float64)
    pl_paths = _nearest_paths(pl, ref_ts)
    pr_paths = _nearest_paths(pr, ref_ts)
    gl_paths = _nearest_paths(gl, ref_ts)
    gr_paths = _nearest_paths(gr, ref_ts)

    T_pl_E = s23.get_pika_canonical_transform("left") if T_pika_l_E is None else s23.validate_se3(T_pika_l_E)
    T_pr_E = s23.get_pika_canonical_transform("right") if T_pika_r_E is None else s23.validate_se3(T_pika_r_E)

    T_W_El = [s23.pika_pose_to_canonical(s23._load_pose_json_se3(p), "left", T_pika_E=T_pl_E) for p in pl_paths]
    T_W_Er = [s23.pika_pose_to_canonical(s23._load_pose_json_se3(p), "right", T_pika_E=T_pr_E) for p in pr_paths]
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
    """门禁 1 & 2：无噪声闭环往返（<1e-6 m / <1e-5°）+ 加噪模型预测 Gram-Schmidt 正交化与 50 步漂移对比。"""
    L = len(T_W_El)
    step_actions = encode_trajectory_step_actions_20d(T_W_El, g_l_01, T_W_Er, g_r_01)

    # 1. 全轨迹无噪声单步积分往返误差（float64，含末帧 I_4 + g_{L-1} 原地保持校验）
    clean_max_pos_err_m = 0.0
    clean_max_rot_err_deg = 0.0
    clean_max_grip_err = 0.0
    for side, T_gt, g_gt in (("left", T_W_El, g_l_01), ("right", T_W_Er, g_r_01)):
        T_rec = T_gt[0].copy()
        for t in range(L - 1):
            unpacked = unpack_bimanual_action_20d(step_actions[t])
            dT, g_rec = unpacked[side]
            T_rec = s23.validate_se3(T_rec @ dT)
            err = s23.se3_error(T_rec, T_gt[t + 1])
            clean_max_pos_err_m = max(clean_max_pos_err_m, err["pos_err_m"])
            clean_max_rot_err_deg = max(clean_max_rot_err_deg, err["rot_err_deg"])
            clean_max_grip_err = max(clean_max_grip_err, abs(g_rec - g_gt[t + 1]))
        last_u = unpack_bimanual_action_20d(step_actions[-1])
        last_dT, last_g = last_u[side]
        last_err = s23.se3_error(last_dT, np.eye(4))
        clean_max_pos_err_m = max(clean_max_pos_err_m, last_err["pos_err_m"])
        clean_max_rot_err_deg = max(clean_max_rot_err_deg, last_err["rot_err_deg"])
        clean_max_grip_err = max(clean_max_grip_err, abs(last_g - g_gt[-1]))

    # 2. 方案 A 双表示互转精确性（全 20 通道：左右 SE(3) + 绝对夹爪，含中段与末尾补帧窗口）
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
        # 模拟 LeRobot 尾部 repeat-last-frame 读取 K 步单步动作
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
                ec = s23.se3_error(u_c[side][0], u_d[side][0])
                es = s23.se3_error(u_s1[side][0], u_s0[side][0])
                chunk_bijection_max_pos_m = max(chunk_bijection_max_pos_m, ec["pos_err_m"])
                chunk_bijection_max_rot_deg = max(chunk_bijection_max_rot_deg, ec["rot_err_deg"])
                chunk_bijection_max_grip_err = max(chunk_bijection_max_grip_err, abs(u_c[side][1] - u_d[side][1]))
                decomp_max_pos_m = max(decomp_max_pos_m, es["pos_err_m"])
                decomp_max_rot_deg = max(decomp_max_rot_deg, es["rot_err_deg"])
                decomp_max_grip_err = max(decomp_max_grip_err, abs(u_s1[side][1] - u_s0[side][1]))

    # 3. 加噪模拟模型预测 -> Gram-Schmidt 正交化 + 对比 chunk-anchored vs step-chained 漂移（短轨迹自动尾部补帧）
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
        # chunk-anchored 还原（相对锚点 t_mid，不累积误差）
        T_c_l = T_W_El[t_mid] @ u_nc["left"][0]
        T_c_r = T_W_Er[t_mid] @ u_nc["right"][0]
        # step-chained 还原（逐帧连乘，噪声随步数累积）
        T_step_cur_l = T_step_cur_l @ u_ns["left"][0]
        T_step_cur_r = T_step_cur_r @ u_ns["right"][0]

        ec_l = s23.se3_error(T_c_l, T_W_El[tk])
        ec_r = s23.se3_error(T_c_r, T_W_Er[tk])
        es_l = s23.se3_error(T_step_cur_l, T_W_El[tk])
        es_r = s23.se3_error(T_step_cur_r, T_W_Er[tk])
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
    urdf_path: Path = s23.DEFAULT_URDF,
    reference: str = "pad_bbox_center",
) -> dict[str, Any]:
    """门禁 3：跨底座朝向不变性测试（6 种任意 3D 底座旋转+平移下，局部 E* 物理运动 100% 一致）。"""
    kin = s21.load_urdf_kinematics(Path(urdf_path).resolve())
    q_reach = {"Joint_Left_Elbow": 90.0, "Joint_Right_Elbow": -90.0}
    T_B0_wl = kin.fk("Link_Left_Wrist_Lower_to_Gripper", q_reach, base_link="Link_Zero_Point")
    T_B0_wr = kin.fk("Link_Right_Wrist_Lower_to_Gripper", q_reach, base_link="Link_Zero_Point")

    # 1. 构造 6 组左右臂非对称局部物理方向探针（确保左右臂互换或夹爪错位立即被检出）
    probes_l = [
        ("forward_+50mm", s23.delta_se3_from_axis_angle((0, 0, 1), 0.0, (0.050, 0.0, 0.0)), 0.35),
        ("left_+30mm", s23.delta_se3_from_axis_angle((0, 0, 1), 0.0, (0.0, 0.030, 0.0)), 0.40),
        ("up_+20mm", s23.delta_se3_from_axis_angle((0, 0, 1), 0.0, (0.0, 0.0, 0.020)), 0.45),
        ("yaw_left_+45deg", s23.delta_se3_from_axis_angle((0, 0, 1), 45.0, (0.0, 0.0, 0.0)), 0.50),
        ("pitch_-30deg", s23.delta_se3_from_axis_angle((0, 1, 0), -30.0, (0.0, 0.0, 0.0)), 0.55),
        ("roll_+60deg", s23.delta_se3_from_axis_angle((1, 0, 0), 60.0, (0.0, 0.0, 0.0)), 0.60),
    ]
    probes_r = [
        ("forward_+35mm", s23.delta_se3_from_axis_angle((0, 0, 1), 0.0, (0.035, 0.0, 0.0)), 0.85),
        ("right_-25mm", s23.delta_se3_from_axis_angle((0, 0, 1), 0.0, (0.0, -0.025, 0.0)), 0.80),
        ("down_-15mm", s23.delta_se3_from_axis_angle((0, 0, 1), 0.0, (0.0, 0.0, -0.015)), 0.75),
        ("yaw_right_-35deg", s23.delta_se3_from_axis_angle((0, 0, 1), -35.0, (0.0, 0.0, 0.0)), 0.70),
        ("pitch_+25deg", s23.delta_se3_from_axis_angle((0, 1, 0), 25.0, (0.0, 0.0, 0.0)), 0.65),
        ("roll_-50deg", s23.delta_se3_from_axis_angle((1, 0, 0), -50.0, (0.0, 0.0, 0.0)), 0.25),
    ]
    probe_actions = np.vstack(
        [pack_bimanual_action_20d(dT_l, gl, dT_r, gr) for (_, dT_l, gl), (_, dT_r, gr) in zip(probes_l, probes_r)]
    )

    # 2. 6 种底座变换 T_{W_room <- B_robot}（含 -90° 偏航、+180° 反向、大俯仰/滚转与任意 3D 位姿）
    base_configs = [
        ("identity_0deg", s23.make_se3(np.eye(3), [0.0, 0.0, 0.0])),
        ("yaw_-90deg_+shift", s23.make_se3(s21.rpy_to_rotmat(0.0, 0.0, math.radians(-90.0)), [1.2, -0.8, 0.35])),
        ("yaw_+180deg_+shift", s23.make_se3(s21.rpy_to_rotmat(0.0, 0.0, math.radians(180.0)), [-2.1, 0.9, -0.25])),
        ("pitch_+35deg", s23.make_se3(s21.rpy_to_rotmat(0.0, math.radians(35.0), 0.0), [0.4, 1.5, 0.6])),
        ("roll_-45deg", s23.make_se3(s21.rpy_to_rotmat(math.radians(-45.0), 0.0, 0.0), [-0.7, -1.3, 0.8])),
        (
            "arbitrary_3d_rpy_37_-52_141",
            s23.make_se3(
                s21.rpy_to_rotmat(math.radians(37.0), math.radians(-52.0), math.radians(141.0)),
                [2.7, -1.8, 0.9],
            ),
        ),
    ]

    # 直接以输入 20D 动作块解包结果作为真值（杜绝 rollout 自对比掩盖左右臂互换等系统误差）
    reject_booleans(sample_chunk_20d, "sample_chunk_20d")
    chunk_arr = np.asarray(sample_chunk_20d, dtype=np.float64)
    if chunk_arr.ndim != 2 or chunk_arr.shape[0] < 1 or chunk_arr.shape[1] != 20:
        raise ValueError(f"Expected sample_chunk_20d shape (K>=1, 20), got {chunk_arr.shape}.")
    expected_chunk = [unpack_bimanual_action_20d(chunk_arr[k], clip_gripper=True) for k in range(chunk_arr.shape[0])]

    case_reports: list[dict[str, Any]] = []
    all_ok = True
    for name, T_room_B in base_configs:
        T_wl = s23.validate_se3(T_room_B @ T_B0_wl)
        T_wr = s23.validate_se3(T_room_B @ T_B0_wr)
        T_El0 = s23.autolife_wrist_to_canonical(T_wl, "left", reference=reference)
        T_Er0 = s23.autolife_wrist_to_canonical(T_wr, "right", reference=reference)

        # 检查 6 组左右非对称物理方向探针：从输出手腕指令独立还原 E* 增量并与输入真值逐臂比对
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
                T_E_from_wrist = s23.autolife_wrist_to_canonical(res_p[side]["T_B_robot_cmd"], side, reference=reference)
                dT_actual = compute_local_delta_se3(T_E0, T_E_from_wrist)
                err = s23.se3_error(dT_actual, dT_gt)
                err_self = s23.se3_error(res_p[side]["T_B_E_cmd"], T_E_from_wrist)
                probe_max_pos_m = max(probe_max_pos_m, err["pos_err_m"], err_self["pos_err_m"])
                probe_max_rot_deg = max(probe_max_rot_deg, err["rot_err_deg"], err_self["rot_err_deg"])
                probe_max_grip_err = max(probe_max_grip_err, abs(res_p[side]["gripper_01"] - g_gt))

        # 检查真实动作块：直接以独立传入的手腕锚点 T_wl/T_wr 为基准，比对起点锚定与每步局部 E* 运动+夹爪
        ro = rollout_action_chunk_on_autolife(
            T_wl, T_wr, chunk_arr, representation="chunk_anchored", reference=reference
        )
        chunk_max_pos_m = 0.0
        chunk_max_rot_deg = 0.0
        chunk_max_grip_err = 0.0
        anchors_by_side = {
            "left": (T_wl, T_El0),
            "right": (T_wr, T_Er0),
        }
        for side, (T_w_anchor, T_E0_anchor) in anchors_by_side.items():
            # 严禁信任 rollout 自报起点：直接校验起点手腕与指尖必须严格等于外部传入的独立锚点
            err_w0 = s23.se3_error(ro[side]["T_B_robot"][0], T_w_anchor)
            err_e0 = s23.se3_error(ro[side]["T_B_E"][0], T_E0_anchor)
            chunk_max_pos_m = max(chunk_max_pos_m, err_w0["pos_err_m"], err_e0["pos_err_m"])
            chunk_max_rot_deg = max(chunk_max_rot_deg, err_w0["rot_err_deg"], err_e0["rot_err_deg"])
            for k in range(chunk_arr.shape[0]):
                T_Ek = s23.autolife_wrist_to_canonical(ro[side]["T_B_robot"][k + 1], side, reference=reference)
                dT_act = compute_local_delta_se3(T_E0_anchor, T_Ek)
                dT_exp, g_exp = expected_chunk[k][side]
                err = s23.se3_error(dT_act, dT_exp)
                err_self = s23.se3_error(ro[side]["T_B_E"][k + 1], T_Ek)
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
