"""松灵 Pika 球窝 3D 定点旋转（Pivot Calibration）纯数学求解器（RANSAC + 3×3 Schur 补 Huber IRLS）。

本模块严格只承载纯数值求解逻辑，不包含任何文件读写或 ROS 依赖（文件 IO 与仿真数据构造见
``rigid_body.pivot_io``，独立命令行入口见 ``rigid_body.pivot_cli``）。
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from relative_pose.canonical_frame import R_PIKA_FROM_CANONICAL
from rigid_body.pika_extrinsics import (
    DEFAULT_PAD_CENTER_SETBACK_M,
    PIKA_DRIVER_ROT_RPY_DEG,
    PIKA_DRIVER_TRANS_M,
    REFERENCE_SETBACK_M,
)
from se3_math.rotation_matrix import geodesic_angle_deg_unchecked, validate_rotation_matrix
from se3_math.validators import as_finite_float, reject_booleans


def _weighted_pivot_solve(
    positions: np.ndarray,
    rotations: np.ndarray,
    weights: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """用精确 3×3 Schur 补正规方程求解加权定点旋转问题 ``min_{t, c} sum w_i ||p_i + R_i t - c||^2``。

    返回 ``(t_local, p_pivot_world, H_norm, eigvals_desc)``。
    """
    w_sum = float(weights.sum())
    if w_sum <= 0.0 or not math.isfinite(w_sum):
        raise ValueError("Total pivot calibration weight must be finite and positive.")
    wn = weights / w_sum
    p_bar = np.einsum("i,ij->j", wn, positions)
    R_bar = np.einsum("i,ijk->jk", wn, rotations)
    dR = rotations - R_bar[None, :, :]
    dp = positions - p_bar[None, :]

    H_norm = np.einsum("i,ija,ijb->ab", wn, dR, dR)
    H_norm = 0.5 * (H_norm + H_norm.T)
    g_norm = -np.einsum("i,ija,ij->a", wn, dR, dp)

    eigvals = np.maximum(np.linalg.eigvalsh(H_norm)[::-1], 0.0)
    if eigvals[2] <= 1e-12:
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
    cand_idx = [0]
    last_R = rotations[0]
    for i in range(1, n):
        if float(np.linalg.norm(rotations[i] - last_R)) >= 0.05:
            cand_idx.append(i)
            last_R = rotations[i]
    if len(cand_idx) < 6:
        cand_idx = list(range(n))
    if len(cand_idx) > 400:
        cand_idx = cand_idx[:: max(1, len(cand_idx) // 400)]
    cand = np.asarray(cand_idx, dtype=np.int64)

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
        score = (cnt, -float(np.median(errs[inl])))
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

    求解刚体方程 ``p_i + R_i @ t_{pika <- pivot} = p_pivot^W``：
    1. 确定性 3-frame RANSAC 获取抗突发跳变初值 + MAD 硬门控剔除离群跳变帧；
    2. 在内点上执行精确 3×3 Schur 补加权 Huber IRLS，求得全局一致解；
    3. 检验三轴旋转激励特征值、多窗口时序定点滑移、奇偶拆半稳定性与球面收敛倍数；
    4. 按显式 ``tip_to_canonical_setback_m`` 将实测触点换算至统一规范 TCP ``E*``。
    """
    reject_booleans(positions, "positions")
    reject_booleans(rotations, "rotations")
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
    setback_m = as_finite_float(tip_to_canonical_setback_m, "tip_to_canonical_setback_m")

    # 向量化快速检验全部旋转矩阵属于 SO(3)
    rtr = np.einsum("nji,njk->nik", rot, rot)
    ortho_err = float(np.max(np.abs(rtr - np.eye(3)[None, :, :])))
    dets = np.linalg.det(rot)
    if ortho_err > 1e-3 or float(np.min(dets)) < 0.99 or float(np.max(dets)) > 1.01:
        raise ValueError(
            f"Input rotations are not valid SO(3) matrices "
            f"(max ortho_err={ortho_err:.3e}, det range=[{dets.min():.4f}, {dets.max():.4f}])."
        )

    if timestamps is not None:
        reject_booleans(timestamps, "timestamps")
        ts = np.asarray(timestamps, dtype=np.float64)
        if ts.shape != (n,) or not np.all(np.isfinite(ts)):
            raise ValueError("timestamps must be a finite 1D array of length N.")
        if np.any(np.diff(ts) < 0.0):
            raise ValueError("timestamps must be monotonically non-decreasing.")
        duration_s: float | None = float(ts[-1] - ts[0])
    else:
        duration_s = None

    R_pe = R_PIKA_FROM_CANONICAL if R_pika_from_canonical is None else validate_rotation_matrix(R_pika_from_canonical)

    # Step 1: RANSAC 初值 + 离群硬门控
    t_seed, c_seed = _ransac_pivot_seed(pos, rot)
    seed_errs = np.linalg.norm(pos + np.einsum("nij,j->ni", rot, t_seed) - c_seed[None, :], axis=1)
    seed_mad = float(1.4826 * np.median(seed_errs))
    hard_gate_m = max(6.0 * seed_mad, 0.015)
    inlier_mask = seed_errs <= hard_gate_m
    if int(inlier_mask.sum()) < max(min_frames // 2, 6):
        inlier_mask = np.ones(n, dtype=bool)

    pos_in = pos[inlier_mask]
    rot_in = rot[inlier_mask]
    m_in = len(pos_in)

    # Step 2: 精确 3×3 Schur 补加权 Huber IRLS
    w = np.ones(m_in, dtype=np.float64)
    t_hat, c_hat, H_norm, eigvals = _weighted_pivot_solve(pos_in, rot_in, w)
    for _ in range(25):
        preds = pos_in + np.einsum("nij,j->ni", rot_in, t_hat)
        r = np.linalg.norm(preds - c_hat[None, :], axis=1)
        mad = float(1.4826 * np.median(r))
        delta = max(2.0 * mad, 0.001)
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

    # Step 4: 三轴可观测性、条件数与多窗滑移/奇偶拆半稳定性
    observable_3axis = bool(eigvals[2] >= min_excitation_eig)
    cond_number = float(math.sqrt(eigvals[0] / eigvals[2])) if eigvals[2] > 1e-12 else float("inf")

    rel_ang_deg = np.array(
        [geodesic_angle_deg_unchecked(rot_in[0], rot_in[i]) for i in range(0, m_in, max(1, m_in // 200))],
        dtype=np.float64,
    )
    max_rot_span_deg = float(np.max(rel_ang_deg)) if len(rel_ang_deg) else 0.0

    n_windows = min(6, max(2, m_in // 4))
    win_bounds = np.linspace(0, m_in, n_windows + 1, dtype=int)
    win_centers = np.array(
        [np.median(inlier_pts[win_bounds[k] : win_bounds[k + 1]], axis=0) for k in range(n_windows)],
        dtype=np.float64,
    )
    pair_dists = np.linalg.norm(win_centers[:, None, :] - win_centers[None, :, :], axis=-1)
    pivot_slip_mm = float(np.max(pair_dists) * 1000.0)

    t_even, _, _, e_even = _weighted_pivot_solve(pos_in[0::2], rot_in[0::2], w[0::2])
    t_odd, _, _, e_odd = _weighted_pivot_solve(pos_in[1::2], rot_in[1::2], w[1::2])
    split_even_odd_mm = (
        float(np.linalg.norm(t_even - t_odd) * 1000.0)
        if (e_even[2] >= 1e-6 and e_odd[2] >= 1e-6)
        else None
    )

    if eigvals[2] > 1e-12:
        H_inv = np.linalg.inv(H_norm)
        per_axis_sensitivity_mm = (np.sqrt(np.maximum(np.diag(H_inv), 0.0)) * rms_mm).tolist()
    else:
        per_axis_sensitivity_mm = [float("inf"), float("inf"), float("inf")]

    # Step 5: 换算至统一规范 TCP E*
    shift_canon = np.array([-setback_m, 0.0, 0.0], dtype=np.float64)
    t_pika_canonical = t_hat + R_pe @ shift_canon
    t_total_from_tracker = PIKA_DRIVER_TRANS_M + t_pika_canonical

    # Step 6: 分级判定（PASS / WARN / FAIL）
    reasons: list[str] = []
    if not observable_3axis:
        reasons.append(
            f"旋转激励不足以唯一约束三轴（λ_min={eigvals[2]:.4f} < {min_excitation_eig}，请至少绕两个正交轴各摆动 ±20° 以上）"
        )
    if inlier_ratio < min_warn_inlier_ratio:
        reasons.append(f"有效内点占比过低（{inlier_ratio * 100:.1f}% < {min_warn_inlier_ratio * 100:.0f}%）")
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
            reasons.append(f"内点占比 {inlier_ratio * 100:.1f}% < {min_pass_inlier_ratio * 100:.0f}%")

    return {
        "status": status,
        "reasons": reasons,
        "pivot_point_name": pivot_point_name,
        "tip_to_canonical_setback_m": float(setback_m),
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


__all__ = [
    "DEFAULT_PAD_CENTER_SETBACK_M",
    "PIKA_DRIVER_ROT_RPY_DEG",
    "PIKA_DRIVER_TRANS_M",
    "REFERENCE_SETBACK_M",
    "solve_pivot_calibration",
]
