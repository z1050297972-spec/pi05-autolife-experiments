"""Stage 2.2 松灵 Pika < 1 mm 3D 定点旋转标定（Pivot Calibration）求解器、数据加载与仿真基准。"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from common.geometry import (
    axis_angle_to_rotmat,
    quat_xyzw_to_rotmat,
    rpy_to_rotmat,
    validate_rotation_matrix,
)
from stage_2.canonical_frames import R_PIKA_FROM_CANONICAL, _geodesic_angle_deg_unchecked

# 推荐默认 E* 距指尖最前端（distal_tip）沿 -X_E* 后退量（精确匹配 AutoLife 25.00 mm 接触面几何中点）
DEFAULT_PAD_CENTER_SETBACK_M = 0.0125
REFERENCE_SETBACK_M: dict[str, float] = {
    "distal_tip": 0.0,
    "pad_bbox_center": DEFAULT_PAD_CENTER_SETBACK_M,
    "pad_area_centroid": 0.014617,
}

# 松灵 Pika 驱动 three_locator_node 内部写死的标称变换常量
PIKA_DRIVER_ROT_RPY_DEG = (0.0, 70.0, 180.0)
PIKA_DRIVER_TRANS_M = np.array([0.172, 0.0, -0.076], dtype=np.float64)
PIKA_DRIVER_TRANS_M.setflags(write=False)


def _weighted_pivot_solve(
    positions: np.ndarray,
    rotations: np.ndarray,
    weights: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """用精确 3x3 Schur 补正规方程求解加权定点旋转问题 min_{t, c} sum w_i ||p_i + R_i t - c||^2。

    返回 (t_local, p_pivot_world, H_norm, eigvals_desc)。
    """
    w_sum = float(weights.sum())
    if w_sum <= 0.0 or not math.isfinite(w_sum):
        raise ValueError("Total pivot calibration weight must be finite and positive.")
    wn = weights / w_sum  # sum(wn) == 1
    p_bar = np.einsum("i,ij->j", wn, positions)
    R_bar = np.einsum("i,ijk->jk", wn, rotations)
    dR = rotations - R_bar[None, :, :]
    dp = positions - p_bar[None, :]

    # H_norm = sum wn_i * dR_i^T dR_i（3x3 对称半正定，尺度与样本数无关）
    H_norm = np.einsum("i,ija,ijb->ab", wn, dR, dR)
    H_norm = 0.5 * (H_norm + H_norm.T)
    g_norm = -np.einsum("i,ija,ij->a", wn, dR, dp)

    eigvals = np.linalg.eigvalsh(H_norm)[::-1]
    eigvals = np.maximum(eigvals, 0.0)
    if eigvals[2] <= 1e-12:
        # 退化场景：返回最小范数解供诊断，由调用方按 min_excitation_eig 判定 FAIL
        t_local, *_ = np.linalg.lstsq(H_norm, g_norm, rcond=None)
    else:
        t_local = np.linalg.solve(H_norm, g_norm)
    p_pivot = p_bar + R_bar @ t_local
    return t_local, p_pivot, H_norm, eigvals


def _ransac_pivot_seed(
    positions: np.ndarray,
    rotations: np.ndarray,
    *,
    inlier_thresh_m: float = 0.010,
    max_trials: int = 240,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """3 帧确定性 RANSAC 求抗跳变初值（可抵抗高达 ~40% 突发定位跳变）。"""
    n = len(positions)
    # 先抽取姿态有区分度的候选下标，避免开头长时间静止浪费采样
    cand_idx = [0]
    last_R = rotations[0]
    for i in range(1, n):
        # 用 Frobenius 距离快速近似旋转差：||R_i - R_last||_F >= 0.05 约等于 2°
        if float(np.linalg.norm(rotations[i] - last_R)) >= 0.05:
            cand_idx.append(i)
            last_R = rotations[i]
    if len(cand_idx) < 6:
        cand_idx = list(range(n))
    if len(cand_idx) > 400:
        step = max(1, len(cand_idx) // 400)
        cand_idx = cand_idx[::step]
    cand = np.asarray(cand_idx, dtype=np.int64)

    # 用于快速评分的子集（最多 600 帧，均匀抽取）
    eval_stride = max(1, n // 600)
    pos_eval = positions[::eval_stride]
    rot_eval = rotations[::eval_stride]

    rng = np.random.default_rng(seed)
    best_score = (-1, float("inf"))
    best_t, best_c, _, _ = _weighted_pivot_solve(positions, rotations, np.ones(n, dtype=np.float64))

    m = len(cand)
    if m < 3:
        return best_t, best_c

    w3 = np.ones(3, dtype=np.float64)
    for _ in range(max_trials):
        tri = cand[rng.choice(m, size=3, replace=False)]
        t_try, c_try, _, eigs = _weighted_pivot_solve(positions[tri], rotations[tri], w3)
        if eigs[2] < 1e-3:
            continue
        preds = pos_eval + np.einsum("nij,j->ni", rot_eval, t_try)
        errs = np.linalg.norm(preds - c_try[None, :], axis=1)
        inl = errs <= inlier_thresh_m
        cnt = int(inl.sum())
        if cnt < 3:
            continue
        med_err = float(np.median(errs[inl]))
        score = (cnt, -med_err)
        if score > best_score:
            best_score = score
            best_t, best_c = t_try, c_try
    return best_t, best_c


def solve_pivot_calibration(
    positions: np.ndarray,
    rotations: np.ndarray,
    *,
    timestamps: np.ndarray | None = None,
    pivot_point_name: str = "distal_tip",
    tip_to_canonical_setback_m: float = DEFAULT_PAD_CENTER_SETBACK_M,
    R_pika_from_canonical: np.ndarray | None = None,
    min_frames: int = 20,
    min_excitation_eig: float = 0.015,
    max_pass_rms_mm: float = 1.5,
    max_warn_rms_mm: float = 3.0,
    max_pass_p90_mm: float = 2.5,
    max_pass_slip_mm: float = 1.5,
    max_warn_slip_mm: float = 2.5,
    min_pass_inlier_ratio: float = 0.85,
    min_warn_inlier_ratio: float = 0.70,
) -> dict[str, Any]:
    """高精度 3D 定点旋转标定（Pivot Calibration）。

    求解刚体方程 p_i + R_i @ t_{pika <- pivot} = p_pivot^W：
    1. 确定性 3-frame RANSAC 获取抗突发跳变初值 + 硬门控剔除离群跳变帧；
    2. 在内点上执行精确 3x3 Schur 补加权 Huber IRLS，求得全局一致解；
    3. 检验三轴旋转激励特征值（防止单轴退化）、前后半程定点滑移、拆半稳定性与标定前后球面收敛倍数；
    4. 按显式 setback 将实测 pivot 点（如 distal_tip）换算至统一规范 TCP E*（如 pad_bbox_center）。
    """
    pos = np.asarray(positions, dtype=np.float64)
    rot = np.asarray(rotations, dtype=np.float64)
    if pos.ndim != 2 or pos.shape[1] != 3:
        raise ValueError(f"Expected positions shape (N, 3), got {pos.shape}.")
    if rot.ndim != 3 or rot.shape[1:] != (3, 3) or len(rot) != len(pos):
        raise ValueError(f"Expected rotations shape (N, 3, 3) matching positions, got {rot.shape}.")
    n = len(pos)
    if n < min_frames:
        raise ValueError(f"Need at least {min_frames} poses for pivot calibration, got {n}.")
    if not (np.all(np.isfinite(pos)) and np.all(np.isfinite(rot))):
        raise ValueError("Positions and rotations must contain only finite numbers.")
    if not math.isfinite(tip_to_canonical_setback_m):
        raise ValueError("tip_to_canonical_setback_m must be finite.")

    # 向量化快速检验全部旋转矩阵属于 SO(3)
    rtr = np.einsum("nji,njk->nik", rot, rot)
    ortho_err = float(np.max(np.abs(rtr - np.eye(3)[None, :, :])))
    dets = np.linalg.det(rot)
    if ortho_err > 1e-3 or float(np.min(dets)) < 0.99 or float(np.max(dets)) > 1.01:
        raise ValueError(
            f"Input rotations are not valid SO(3) matrices (max ortho_err={ortho_err:.3e}, det range=[{dets.min():.4f}, {dets.max():.4f}])."
        )

    if timestamps is not None:
        ts = np.asarray(timestamps, dtype=np.float64)
        if ts.shape != (n,) or not np.all(np.isfinite(ts)):
            raise ValueError("timestamps must be a finite 1D array of length N.")
        if np.any(np.diff(ts) < 0.0):
            raise ValueError("timestamps must be monotonically non-decreasing.")
        duration_s: float | None = float(ts[-1] - ts[0])
    else:
        duration_s = None

    R_pe = R_PIKA_FROM_CANONICAL if R_pika_from_canonical is None else validate_rotation_matrix(R_pika_from_canonical)

    # Step 1: RANSAC 初值 + 离群硬门控（剔除 Lighthouse 瞬时大跳变）
    t_seed, c_seed = _ransac_pivot_seed(pos, rot)
    seed_errs = np.linalg.norm(pos + np.einsum("nij,j->ni", rot, t_seed) - c_seed[None, :], axis=1)
    seed_mad = float(1.4826 * np.median(seed_errs))
    hard_gate_m = max(6.0 * seed_mad, 0.015)
    inlier_mask = seed_errs <= hard_gate_m
    if int(inlier_mask.sum()) < max(min_frames // 2, 6):
        # 若全部帧均散乱（例如根本没做定点旋转），退回全帧以便诚实暴露大残差并判 FAIL
        inlier_mask = np.ones(n, dtype=bool)

    pos_in = pos[inlier_mask]
    rot_in = rot[inlier_mask]
    m_in = len(pos_in)

    # Step 2: 在内点上执行精确 3x3 Schur 补加权 Huber IRLS
    w = np.ones(m_in, dtype=np.float64)
    t_hat, c_hat, H_norm, eigvals = _weighted_pivot_solve(pos_in, rot_in, w)
    for _ in range(25):
        preds = pos_in + np.einsum("nij,j->ni", rot_in, t_hat)
        r = np.linalg.norm(preds - c_hat[None, :], axis=1)
        mad = float(1.4826 * np.median(r))
        delta = max(2.0 * mad, 0.001)  # 至少 1 mm Huber 拐点，避免零噪数据时除零
        w_new = np.where(r <= delta, 1.0, delta / np.maximum(r, 1e-12))
        t_next, c_next, H_norm, eigvals = _weighted_pivot_solve(pos_in, rot_in, w_new)
        step = float(np.linalg.norm(t_next - t_hat))
        t_hat, c_hat, w = t_next, c_next, w_new
        if step < 1e-9:
            break

    # Step 3: 残差统计与标定前（t=0）球面散度对比
    all_pivot_pts = pos + np.einsum("nij,j->ni", rot, t_hat)
    inlier_pts = all_pivot_pts[inlier_mask]
    inlier_errs_m = np.linalg.norm(inlier_pts - c_hat[None, :], axis=1)
    all_errs_m = np.linalg.norm(all_pivot_pts - c_hat[None, :], axis=1)

    rms_mm = float(math.sqrt(float(np.mean(inlier_errs_m**2))) * 1000.0)
    median_mm = float(np.median(inlier_errs_m) * 1000.0)
    p90_mm = float(np.percentile(inlier_errs_m, 90) * 1000.0)
    max_inlier_mm = float(np.max(inlier_errs_m) * 1000.0)
    inlier_ratio = float(m_in / n)

    raw_center = np.mean(pos_in, axis=0)
    raw_errs_m = np.linalg.norm(pos_in - raw_center[None, :], axis=1)
    raw_rms_mm = float(math.sqrt(float(np.mean(raw_errs_m**2))) * 1000.0)
    raw_p90_mm = float(np.percentile(raw_errs_m, 90) * 1000.0)

    # Step 4: 三轴可观测性、条件数与保守不确定度估计
    observable_3axis = bool(eigvals[2] >= min_excitation_eig)
    cond_number = float(math.sqrt(eigvals[0] / eigvals[2])) if eigvals[2] > 1e-12 else float("inf")

    # 3D 旋转覆盖范围（相对首帧与均值方向的最大角）
    rel_ang_deg = np.array(
        [_geodesic_angle_deg_unchecked(rot_in[0], rot_in[i]) for i in range(0, m_in, max(1, m_in // 200))],
        dtype=np.float64,
    )
    max_rot_span_deg = float(np.max(rel_ang_deg)) if len(rel_ang_deg) else 0.0

    # 多窗口时序滑移检测（每窗至少 4 帧、最多 6 窗：20 帧取 5 窗、>=24 帧取 6 窗，兼顾抗噪与拦截往返滑移）
    n_windows = min(6, max(2, m_in // 4))
    win_bounds = np.linspace(0, m_in, n_windows + 1, dtype=int)
    win_centers = np.array(
        [np.median(inlier_pts[win_bounds[k] : win_bounds[k + 1]], axis=0) for k in range(n_windows)],
        dtype=np.float64,
    )
    pair_dists = np.linalg.norm(win_centers[:, None, :] - win_centers[None, :, :], axis=-1)
    pivot_slip_mm = float(np.max(pair_dists) * 1000.0)

    # 偶/奇交错拆半稳定度（检验拟合对采样扰动的敏感度）
    t_even, _, _, e_even = _weighted_pivot_solve(pos_in[0::2], rot_in[0::2], w[0::2])
    t_odd, _, _, e_odd = _weighted_pivot_solve(pos_in[1::2], rot_in[1::2], w[1::2])
    split_even_odd_mm = (
        float(np.linalg.norm(t_even - t_odd) * 1000.0)
        if (e_even[2] >= 1e-6 and e_odd[2] >= 1e-6)
        else None
    )

    # 保守单轴几何敏感度（~ 1 个独立观测周期尺度的误差放大系数：rms * sqrt(diag(H_norm^-1))）
    if eigvals[2] > 1e-12:
        H_inv = np.linalg.inv(H_norm)
        per_axis_sensitivity_mm = (np.sqrt(np.maximum(np.diag(H_inv), 0.0)) * rms_mm).tolist()
    else:
        per_axis_sensitivity_mm = [float("inf"), float("inf"), float("inf")]

    # Step 5: 换算至统一规范 TCP E*（若实测碰触点为 distal_tip，则沿 -X_E* 后退 setback）
    shift_canon = np.array([-tip_to_canonical_setback_m, 0.0, 0.0], dtype=np.float64)
    t_pika_canonical = t_hat + R_pe @ shift_canon
    t_total_from_tracker = PIKA_DRIVER_TRANS_M + t_pika_canonical

    # Step 6: 明确的分级判定（PASS / WARN / FAIL）
    reasons: list[str] = []
    if not observable_3axis:
        reasons.append(f"旋转激励不足以唯一约束三轴（λ_min={eigvals[2]:.4f} < {min_excitation_eig}，请至少绕两个正交轴各摆动 ±20° 以上）")
    if inlier_ratio < min_warn_inlier_ratio:
        reasons.append(f"有效内点占比过低（{inlier_ratio*100:.1f}% < {min_warn_inlier_ratio*100:.0f}%）")
    if rms_mm > max_warn_rms_mm:
        reasons.append(f"定点 3D RMS 残差超限（{rms_mm:.2f} mm > {max_warn_rms_mm:.1f} mm）")
    if pivot_slip_mm > max_warn_slip_mm:
        reasons.append(f"前后半程定点发生明显滑移（{pivot_slip_mm:.2f} mm > {max_warn_slip_mm:.1f} mm）")

    if reasons:
        status = "FAIL"
    elif (
        rms_mm <= max_pass_rms_mm
        and p90_mm <= max_pass_p90_mm
        and pivot_slip_mm <= max_pass_slip_mm
        and inlier_ratio >= min_pass_inlier_ratio
    ):
        status = "PASS"
    else:
        status = "WARN"
        if rms_mm > max_pass_rms_mm:
            reasons.append(f"RMS 残差 {rms_mm:.2f} mm 介于 {max_pass_rms_mm:.1f}~{max_warn_rms_mm:.1f} mm")
        if p90_mm > max_pass_p90_mm:
            reasons.append(f"P90 残差 {p90_mm:.2f} mm > {max_pass_p90_mm:.1f} mm")
        if pivot_slip_mm > max_pass_slip_mm:
            reasons.append(f"前后滑移 {pivot_slip_mm:.2f} mm 介于 {max_pass_slip_mm:.1f}~{max_warn_slip_mm:.1f} mm")
        if inlier_ratio < min_pass_inlier_ratio:
            reasons.append(f"内点占比 {inlier_ratio*100:.1f}% < {min_pass_inlier_ratio*100:.0f}%")

    return {
        "status": status,
        "reasons": reasons,
        "pivot_point_name": pivot_point_name,
        "tip_to_canonical_setback_m": float(tip_to_canonical_setback_m),
        "t_pika_from_pivot_point_m": t_hat.tolist(),
        "t_pika_from_canonical_m": t_pika_canonical.tolist(),
        "t_tracker_total_to_canonical_m": t_total_from_tracker.tolist(),
        "p_pivot_world_m": c_hat.tolist(),
        "frames_total": int(n),
        "frames_inlier": int(m_in),
        "inlier_ratio": round(inlier_ratio, 4),
        "duration_s": None if duration_s is None else round(duration_s, 3),
        "observable_3axis": observable_3axis,
        "excitation_eigvals": [round(float(v), 6) for v in eigvals],
        "condition_number": None if not math.isfinite(cond_number) else round(cond_number, 3),
        "max_rot_span_deg": round(max_rot_span_deg, 2),
        "residuals_mm": {
            "rms": round(rms_mm, 4),
            "median": round(median_mm, 4),
            "p90": round(p90_mm, 4),
            "max_inlier": round(max_inlier_mm, 4),
            "all_frames_p95": round(float(np.percentile(all_errs_m, 95) * 1000.0), 4),
        },
        "raw_driver_origin_scatter_mm": {
            "rms": round(raw_rms_mm, 4),
            "p90": round(raw_p90_mm, 4),
            "reduction_factor": round(raw_rms_mm / max(rms_mm, 1e-6), 2),
        },
        "stability_mm": {
            "chronological_pivot_slip": round(pivot_slip_mm, 4),
            "slip_window_count": int(n_windows),
            "even_odd_split_diff": None if split_even_odd_mm is None else round(split_even_odd_mm, 4),
            "single_sample_axis_sensitivity": [
                None if not math.isfinite(v) else round(float(v), 4) for v in per_axis_sensitivity_mm
            ],
        },
    }


def _parse_numeric_vector(raw: Any, expected_len: int, label: str) -> np.ndarray:
    """严格解析定长有限实数向量，拒绝布尔值、非数字元素与非列表输入。"""
    if not isinstance(raw, (list, tuple)) or len(raw) != expected_len:
        raise ValueError(f"Expected {expected_len}-element numeric list for {label}, got {raw!r}.")
    vals: list[float] = []
    for v in raw:
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            raise ValueError(f"Non-numeric value in {label}: {v!r}.")
        fv = float(v)
        if not math.isfinite(fv):
            raise ValueError(f"Non-finite value in {label}: {v!r}.")
        vals.append(fv)
    return np.asarray(vals, dtype=np.float64)


def load_pika_pose_dir(pose_dir: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """读取松灵 Pika 采集目录 localization/pose/pika_{l,r} 下的全部 JSON 位姿帧（严格拒绝布尔与非有限数）。"""
    pose_dir = Path(pose_dir)
    if not pose_dir.is_dir():
        raise FileNotFoundError(f"Pose directory not found: {pose_dir}")
    files = sorted(pose_dir.glob("[0-9]*.json"), key=lambda p: float(p.stem))
    if not files:
        raise ValueError(f"No timestamped pose JSON files found in {pose_dir}")
    ts_list: list[float] = []
    pos_list: list[np.ndarray] = []
    rot_list: list[np.ndarray] = []
    for p in files:
        d = json.loads(p.read_text(encoding="utf-8"))
        if not isinstance(d, dict):
            raise ValueError(f"Pose JSON is not an object: {p}")
        vals = _parse_numeric_vector([d.get(k) for k in ("x", "y", "z", "roll", "pitch", "yaw")], 6, str(p))
        pos = vals[:3]
        R = rpy_to_rotmat(float(vals[3]), float(vals[4]), float(vals[5]))
        ts_list.append(float(p.stem))
        pos_list.append(pos)
        rot_list.append(R)
    return (
        np.asarray(ts_list, dtype=np.float64),
        np.asarray(pos_list, dtype=np.float64),
        np.asarray(rot_list, dtype=np.float64),
    )


def load_pivot_capture_with_metadata(
    json_path: Path,
    *,
    expected_side: str | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    """读取 stage_2/pivot_calibration.py 保存的离线捕捉 JSON（严格校验布尔/非有限值与 side/pivot_point 元数据）。"""
    data = json.loads(Path(json_path).read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not isinstance(data.get("poses"), list) or not data["poses"]:
        raise ValueError(f"Expected JSON object with non-empty 'poses' list: {json_path}")

    meta_side = data.get("side")
    if meta_side is not None:
        if meta_side not in ("left", "right"):
            raise ValueError(f"Invalid 'side' metadata in {json_path}: {meta_side!r}.")
        if expected_side is not None and meta_side != expected_side:
            raise ValueError(
                f"Capture file {json_path} belongs to side={meta_side!r}, conflicts with requested side={expected_side!r}."
            )

    meta_pivot_point = data.get("pivot_point")
    if meta_pivot_point is not None and meta_pivot_point not in REFERENCE_SETBACK_M:
        raise ValueError(f"Invalid 'pivot_point' metadata in {json_path}: {meta_pivot_point!r}.")

    ts_list: list[float] = []
    pos_list: list[np.ndarray] = []
    rot_list: list[np.ndarray] = []
    for i, item in enumerate(data["poses"]):
        if not isinstance(item, dict):
            raise ValueError(f"Pose entry #{i} is not an object.")
        raw_t = item.get("t", i * 0.004)
        if isinstance(raw_t, bool) or not isinstance(raw_t, (int, float)) or not math.isfinite(float(raw_t)):
            raise ValueError(f"Pose entry #{i} has invalid timestamp: {raw_t!r}.")
        ts_list.append(float(raw_t))
        pos = _parse_numeric_vector(item.get("position"), 3, f"poses[{i}].position")
        if "quat_xyzw" in item:
            q = _parse_numeric_vector(item["quat_xyzw"], 4, f"poses[{i}].quat_xyzw")
            R = quat_xyzw_to_rotmat(q)
        elif "rpy_rad" in item:
            r, p, y = _parse_numeric_vector(item["rpy_rad"], 3, f"poses[{i}].rpy_rad")
            R = rpy_to_rotmat(float(r), float(p), float(y))
        else:
            raise ValueError(f"Pose entry #{i} must provide 'quat_xyzw' or 'rpy_rad'.")
        pos_list.append(pos)
        rot_list.append(R)
    meta = {
        "side": meta_side,
        "pivot_point": meta_pivot_point,
        "topic": data.get("topic"),
    }
    return (
        np.asarray(ts_list, dtype=np.float64),
        np.asarray(pos_list, dtype=np.float64),
        np.asarray(rot_list, dtype=np.float64),
        meta,
    )


def load_pivot_capture_json(json_path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """读取离线定点旋转捕捉 JSON，返回 (timestamps, positions, rotations)。"""
    ts, pos, rot, _ = load_pivot_capture_with_metadata(json_path)
    return ts, pos, rot


def run_synthetic_pivot_benchmark(
    true_residual_m: tuple[float, float, float] = (0.0185, -0.0024, -0.0072),
    *,
    n_frames: int = 360,
    pos_noise_std_m: float = 0.0005,
    rot_noise_std_deg: float = 0.2,
    outlier_fraction: float = 0.05,
    seed: int = 42,
) -> tuple[dict[str, Any], np.ndarray, np.ndarray]:
    """构造带真实噪声与 5% 定位跳变的 3D 定点旋转仿真基准，用于验证求解精度并驱动 Rerun 3D 展示。"""
    rng = np.random.default_rng(seed)
    t_true = np.asarray(true_residual_m, dtype=np.float64)
    p_pivot_true = np.array([0.45, 0.20, 0.85], dtype=np.float64)

    ts = np.linspace(0.0, 12.0, n_frames)
    rotations = np.empty((n_frames, 3, 3), dtype=np.float64)
    positions = np.empty((n_frames, 3), dtype=np.float64)
    for i, tau in enumerate(ts):
        roll = math.radians(32.0 * math.sin(0.9 * tau))
        pitch = math.radians(28.0 * math.cos(0.7 * tau))
        yaw = math.radians(38.0 * math.sin(0.55 * tau + 0.6))
        R_clean = rpy_to_rotmat(roll, pitch, yaw)
        p_clean = p_pivot_true - R_clean @ t_true
        # 加轻微测量噪声
        noise_axis = rng.normal(size=3)
        noise_ang = math.radians(float(rng.normal(0.0, rot_noise_std_deg)))
        R_meas = axis_angle_to_rotmat(noise_axis, noise_ang) @ R_clean
        p_meas = p_clean + rng.normal(0.0, pos_noise_std_m, size=3)
        rotations[i] = R_meas
        positions[i] = p_meas

    # 注入突发 Lighthouse 跳变（5% 帧瞬移 60~120 mm）
    n_out = int(round(n_frames * outlier_fraction))
    if n_out > 0:
        out_idx = rng.choice(n_frames, size=n_out, replace=False)
        for idx in out_idx:
            jump_dir = rng.normal(size=3)
            jump_dir /= np.linalg.norm(jump_dir)
            positions[idx] += jump_dir * float(rng.uniform(0.06, 0.12))

    res = solve_pivot_calibration(
        positions,
        rotations,
        timestamps=ts,
        pivot_point_name="distal_tip",
        tip_to_canonical_setback_m=0.0,
    )
    t_est = np.asarray(res["t_pika_from_pivot_point_m"], dtype=np.float64)
    res["true_residual_m"] = t_true.tolist()
    res["estimation_error_mm"] = round(float(np.linalg.norm(t_est - t_true) * 1000.0), 4)
    return res, positions, rotations
