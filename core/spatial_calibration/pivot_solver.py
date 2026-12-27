"""球窝 3D 定点旋转标定（Pivot Calibration）纯数学求解器（RANSAC + 3×3 Schur 补 Huber IRLS）。"""

from __future__ import annotations

import math
from typing import Any, Sequence

import numpy as np

from se3_math import (
    as_finite_float,
    as_finite_int,
    as_finite_vec,
    as_real_numeric_array,
    geodesic_angle_deg_batch,
)


def _weighted_pivot_solve(
    positions: np.ndarray,
    rotations: np.ndarray,
    weights: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """用 3×3 Schur 补正规方程求解 ``min_{t, c} sum w_i ||p_i + R_i t - c||^2``。"""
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
    """3 帧确定性 RANSAC 初值，抵抗突发大幅跟踪跳变。"""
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
    positions: Any,
    rotations: Any,
    *,
    timestamps: Any | None = None,
    setback_m: float = 0.0,
    setback_axis: Sequence[float] | np.ndarray = (-1.0, 0.0, 0.0),
    reference_name: str = "tip",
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
    """求解刚体球窝定点旋转方程 ``p_i + R_i @ t_{body <- pivot} = p_pivot^W`` 并执行可观测性与滑移门禁。

    接触尖端偏移 ``t_{body <- pivot}`` 求得后，沿单位化局部轴 ``setback_axis`` 叠加 ``setback_m``
    生成目标参考点偏移 ``t_{body <- reference}``。
    """
    min_f = as_finite_int(min_frames, "min_frames", min_val=3)
    min_eig = as_finite_float(min_excitation_eig, "min_excitation_eig", min_val=0.0)
    pass_rms = as_finite_float(max_pass_rms_mm, "max_pass_rms_mm", min_val=0.0)
    warn_rms = as_finite_float(max_warn_rms_mm, "max_warn_rms_mm", min_val=pass_rms)
    pass_p90 = as_finite_float(max_pass_p90_mm, "max_pass_p90_mm", min_val=0.0)
    pass_slip = as_finite_float(max_pass_slip_mm, "max_pass_slip_mm", min_val=0.0)
    warn_slip = as_finite_float(max_warn_slip_mm, "max_warn_slip_mm", min_val=pass_slip)
    pass_inl = as_finite_float(min_pass_inlier_ratio, "min_pass_inlier_ratio", min_val=0.0, max_val=1.0)
    warn_inl = as_finite_float(min_warn_inlier_ratio, "min_warn_inlier_ratio", min_val=0.0, max_val=pass_inl)

    sb_m = as_finite_float(setback_m, "setback_m")
    axis_raw = as_finite_vec(setback_axis, 3, "setback_axis")
    axis_norm = float(np.linalg.norm(axis_raw))
    if axis_norm <= 1e-12:
        raise ValueError("setback_axis must have non-zero Euclidean norm.")
    unit_axis = axis_raw / axis_norm

    if not isinstance(reference_name, str) or not reference_name.strip():
        raise ValueError(f"reference_name must be a non-empty string, got {reference_name!r}.")

    pos = as_real_numeric_array(positions, "positions", ndim=2, dtype=np.float64)
    rot = as_real_numeric_array(rotations, "rotations", ndim=3, dtype=np.float64)
    if pos.shape[1] != 3:
        raise ValueError(f"Expected positions shape (N, 3), got {pos.shape}.")
    if rot.shape[1:] != (3, 3) or len(rot) != len(pos):
        raise ValueError(f"Expected rotations shape ({len(pos)}, 3, 3), got {rot.shape}.")
    n = len(pos)
    if n < min_f:
        raise ValueError(f"Need at least {min_f} poses for pivot calibration, got {n}.")

    rtr = np.einsum("nji,njk->nik", rot, rot)
    ortho_err = float(np.max(np.abs(rtr - np.eye(3)[None, :, :])))
    dets = np.linalg.det(rot)
    if ortho_err > 1e-3 or float(np.min(dets)) < 0.99 or float(np.max(dets)) > 1.01:
        raise ValueError(
            f"Input rotations are not valid SO(3) matrices "
            f"(max ortho_err={ortho_err:.3e}, det range=[{dets.min():.4f}, {dets.max():.4f}])."
        )

    if timestamps is not None:
        ts = as_real_numeric_array(timestamps, "timestamps", ndim=1, dtype=np.float64)
        if len(ts) != n:
            raise ValueError(f"timestamps must have length {n}, got {len(ts)}.")
        if np.any(np.diff(ts) < 0.0):
            raise ValueError("timestamps must be monotonically non-decreasing.")
        duration_s: float | None = float(ts[-1] - ts[0])
    else:
        duration_s = None

    t_seed, c_seed = _ransac_pivot_seed(pos, rot)
    seed_errs = np.linalg.norm(pos + np.einsum("nij,j->ni", rot, t_seed) - c_seed[None, :], axis=1)
    seed_mad = float(1.4826 * np.median(seed_errs))
    hard_gate_m = max(6.0 * seed_mad, 0.015)
    inlier_mask = seed_errs <= hard_gate_m
    if int(inlier_mask.sum()) < max(min_f // 2, 6):
        inlier_mask = np.ones(n, dtype=bool)

    pos_in = pos[inlier_mask]
    rot_in = rot[inlier_mask]
    m_in = len(pos_in)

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

    observable_3axis = bool(eigvals[2] >= min_eig)
    cond_number = float(math.sqrt(eigvals[0] / eigvals[2])) if eigvals[2] > 1e-12 else float("inf")

    span_stride = max(1, m_in // 200)
    rel_ang_deg = geodesic_angle_deg_batch(rot_in[0:1], rot_in[::span_stride])
    max_rot_span_deg = float(np.max(rel_ang_deg)) if len(rel_ang_deg) else 0.0

    n_windows = min(6, max(2, m_in // 4))
    win_bounds = np.linspace(0, m_in, n_windows + 1, dtype=int)
    win_centers = np.array(
        [np.median(inlier_pts[win_bounds[k] : win_bounds[k + 1]], axis=0) for k in range(n_windows)],
        dtype=np.float64,
    )
    pair_dists = np.linalg.norm(win_centers[:, None, :] - win_centers[None, :, :], axis=-1)
    pivot_slip_mm = float(np.max(pair_dists) * 1000.0)

    split_even_odd_mm: float | None = None
    if m_in >= 6:
        t_even, _, _, e_even = _weighted_pivot_solve(pos_in[0::2], rot_in[0::2], w[0::2])
        t_odd, _, _, e_odd = _weighted_pivot_solve(pos_in[1::2], rot_in[1::2], w[1::2])
        if e_even[2] >= 1e-6 and e_odd[2] >= 1e-6:
            split_even_odd_mm = float(np.linalg.norm(t_even - t_odd) * 1000.0)

    if eigvals[2] > 1e-12:
        H_inv = np.linalg.inv(H_norm)
        per_axis_sensitivity_mm = (np.sqrt(np.maximum(np.diag(H_inv), 0.0)) * rms_mm).tolist()
    else:
        per_axis_sensitivity_mm = [float("inf"), float("inf"), float("inf")]

    t_reference = t_hat + unit_axis * sb_m

    reasons: list[str] = []
    if not observable_3axis:
        reasons.append(
            f"旋转激励不足以唯一约束三轴（λ_min={eigvals[2]:.4f} < {min_eig}，请至少绕两个正交轴各摆动 ±20° 以上）"
        )
    if inlier_ratio < warn_inl:
        reasons.append(f"有效内点占比过低（{inlier_ratio * 100:.1f}% < {warn_inl * 100:.0f}%）")
    if rms_mm > warn_rms:
        reasons.append(f"定点 3D RMS 残差超限（{rms_mm:.2f} mm > {warn_rms:.1f} mm）")
    if pivot_slip_mm > warn_slip:
        reasons.append(f"前后半程定点发生明显滑移（{pivot_slip_mm:.2f} mm > {warn_slip:.1f} mm）")

    if reasons:
        status = "FAIL"
    elif (
        rms_mm <= pass_rms
        and p90_mm <= pass_p90
        and pivot_slip_mm <= pass_slip
        and inlier_ratio >= pass_inl
    ):
        status = "PASS"
    else:
        status = "WARN"
        if rms_mm > pass_rms:
            reasons.append(f"RMS 残差 {rms_mm:.2f} mm 介于 {pass_rms:.1f}~{warn_rms:.1f} mm")
        if p90_mm > pass_p90:
            reasons.append(f"P90 残差 {p90_mm:.2f} mm > {pass_p90:.1f} mm")
        if pivot_slip_mm > pass_slip:
            reasons.append(f"前后滑移 {pivot_slip_mm:.2f} mm 介于 {pass_slip:.1f}~{warn_slip:.1f} mm")
        if inlier_ratio < pass_inl:
            reasons.append(f"内点占比 {inlier_ratio * 100:.1f}% < {pass_inl * 100:.0f}%")

    return {
        "status": status,
        "reasons": reasons,
        "reference_name": reference_name,
        "setback_m": float(sb_m),
        "setback_axis": unit_axis.tolist(),
        "t_body_from_pivot_m": t_hat.tolist(),
        "t_body_from_reference_m": t_reference.tolist(),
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
        "raw_origin_scatter_mm": {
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
    "solve_pivot_calibration",
]
