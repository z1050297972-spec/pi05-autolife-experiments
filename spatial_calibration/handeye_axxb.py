"""Park-Martin ``AX = XB`` 手眼旋转配对筛选、SVD 正交投影求解与可观测性/残差评估纯数学模块。"""

from __future__ import annotations

import itertools
from typing import Any, Sequence

import numpy as np

from se3_math import (
    R_FLU_FROM_OPTICAL_ZERO,
    as_finite_float,
    as_positive_int,
    as_real_numeric_array,
    geodesic_angle_deg_unchecked,
    project_to_so3,
    rotmat_to_rotvec,
    rotmat_to_rpy_deg,
    validate_rotation_matrix,
)


def octahedral_signed_permutations() -> list[tuple[str, np.ndarray]]:
    """枚举 ``SO(3)`` 全部 24 个右手有符号轴置换矩阵，用于粗轴向顺序与符号唯一性核验。"""
    axes = "XYZ"
    perms: list[tuple[str, np.ndarray]] = []
    for perm in itertools.permutations(range(3)):
        for signs in itertools.product((-1, 1), repeat=3):
            M = np.zeros((3, 3), dtype=np.float64)
            for col_idx, (row_idx, sgn) in enumerate(zip(perm, signs)):
                M[row_idx, col_idx] = float(sgn)
            if float(np.linalg.det(M)) > 0.5:
                name = ",".join(f"{'+' if sgn > 0 else '-'}{axes[row_idx]}" for row_idx, sgn in zip(perm, signs))
                perms.append((name, M))
    return perms


def solve_park_martin_rotation(WA: Any, WB: Any) -> np.ndarray:
    """求解线性最小二乘 ``w_A ≈ X w_B`` 在 ``SO(3)`` 上的最优正交投影 ``X``。"""
    wa = as_real_numeric_array(WA, "WA", ndim=2, dtype=np.float64)
    wb = as_real_numeric_array(WB, "WB", ndim=2, dtype=np.float64)
    if wa.shape[1] != 3 or wa.shape != wb.shape or len(wa) < 2:
        raise ValueError(f"Expected matching (N>=2, 3) rotation vector arrays, got {wa.shape} and {wb.shape}.")
    return project_to_so3(wa.T @ wb)


def select_axxb_rotation_pairs(
    rot_a: Sequence[np.ndarray] | np.ndarray,
    rot_b: Sequence[np.ndarray] | np.ndarray,
    *,
    max_pair_gap: int = 48,
    min_rot_deg: float = 8.0,
    max_rot_deg: float = 50.0,
    max_angle_mismatch_deg: float = 1.5,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """从同步绝对旋转序列 ``(rot_a, rot_b)`` 筛选满足激励幅值与刚体转角不变量的相对旋转对 ``(R_A, R_B)``。"""
    gap = as_positive_int(max_pair_gap, "max_pair_gap")
    min_deg = as_finite_float(min_rot_deg, "min_rot_deg", min_val=0.0)
    max_deg = as_finite_float(max_rot_deg, "max_rot_deg", min_val=min_deg)
    tol_deg = as_finite_float(max_angle_mismatch_deg, "max_angle_mismatch_deg", min_val=0.0)

    raw_a = list(rot_a)
    raw_b = list(rot_b)
    if len(raw_a) != len(raw_b):
        raise ValueError(f"rot_a and rot_b must have equal length, got {len(raw_a)} vs {len(raw_b)}.")
    seq_a = [validate_rotation_matrix(R) for R in raw_a]
    seq_b = [validate_rotation_matrix(R) for R in raw_b]

    I3 = np.eye(3, dtype=np.float64)
    pairs: list[tuple[np.ndarray, np.ndarray]] = []
    n = len(seq_a)
    for i in range(n):
        j_end = min(n, i + gap + 1)
        for j in range(i + 1, j_end):
            R_A = seq_a[i].T @ seq_a[j]
            ang_A = geodesic_angle_deg_unchecked(I3, R_A)
            if ang_A < min_deg or ang_A > max_deg:
                continue
            R_B = seq_b[i].T @ seq_b[j]
            ang_B = geodesic_angle_deg_unchecked(I3, R_B)
            if abs(ang_A - ang_B) > tol_deg:
                continue
            pairs.append((R_A, R_B))
    return pairs


def evaluate_axxb_residuals(
    pairs_AB: Sequence[tuple[np.ndarray, np.ndarray]],
    X: Any,
) -> np.ndarray:
    """计算每对相对旋转 ``(R_A, R_B)`` 在候选外参 ``X`` 下的 ``AX = XB`` 测地残差（度）。"""
    Xm = validate_rotation_matrix(X)
    validated: list[tuple[np.ndarray, np.ndarray]] = []
    for idx, pair in enumerate(pairs_AB):
        if not isinstance(pair, (tuple, list)) or len(pair) != 2:
            raise ValueError(f"pairs_AB[{idx}] must be a 2-tuple (R_A, R_B).")
        validated.append((validate_rotation_matrix(pair[0]), validate_rotation_matrix(pair[1])))
    return np.array([geodesic_angle_deg_unchecked(RA @ Xm, Xm @ RB) for RA, RB in validated], dtype=np.float64)


def solve_axxb_rotation_pairs(
    pairs_AB: Sequence[tuple[np.ndarray, np.ndarray]] | None = None,
    *,
    rot_a: Sequence[np.ndarray] | np.ndarray | None = None,
    rot_b: Sequence[np.ndarray] | np.ndarray | None = None,
    nominal_R_mount_from_optical: np.ndarray = R_FLU_FROM_OPTICAL_ZERO,
    max_nominal_err_deg: float = 5.0,
    max_pair_residual_median_deg: float = 2.5,
    max_pair_residual_p90_deg: float = 5.0,
    max_split_half_deg: float = 4.0,
    min_second_singular_value: float = 0.20,
    min_axis_perm_margin_deg: float = 60.0,
) -> dict[str, Any]:
    """从配对相对旋转求解 ``R_A X = X R_B``，并评估双轴可观测性、拟合残差、拆半稳定性与粗轴向唯一性。"""
    if pairs_AB is not None and (rot_a is not None or rot_b is not None):
        raise ValueError("Specify either pairs_AB or (rot_a, rot_b), not both.")
    if pairs_AB is None:
        if rot_a is None or rot_b is None:
            raise ValueError("Must provide pairs_AB or both rot_a and rot_b.")
        seq_a = list(rot_a)
        seq_b = list(rot_b)
        if len(seq_a) != len(seq_b):
            raise ValueError(f"rot_a and rot_b must have equal length, got {len(seq_a)} vs {len(seq_b)}.")
        raw_pairs: list[tuple[Any, Any]] = list(zip(seq_a, seq_b))
    else:
        raw_pairs = []
        for idx, pair in enumerate(pairs_AB):
            if not isinstance(pair, (tuple, list)) or len(pair) != 2:
                raise ValueError(f"pairs_AB[{idx}] must be a 2-tuple (R_A, R_B).")
            raw_pairs.append((pair[0], pair[1]))

    R_nom = validate_rotation_matrix(nominal_R_mount_from_optical)
    nom_tol = as_finite_float(max_nominal_err_deg, "max_nominal_err_deg", min_val=0.0)
    med_tol = as_finite_float(max_pair_residual_median_deg, "max_pair_residual_median_deg", min_val=0.0)
    p90_tol = as_finite_float(max_pair_residual_p90_deg, "max_pair_residual_p90_deg", min_val=med_tol)
    split_tol = as_finite_float(max_split_half_deg, "max_split_half_deg", min_val=0.0)
    min_sv2 = as_finite_float(min_second_singular_value, "min_second_singular_value", min_val=0.0)
    perm_margin_tol = as_finite_float(min_axis_perm_margin_deg, "min_axis_perm_margin_deg", min_val=0.0)

    if len(raw_pairs) < 4:
        raise ValueError(f"Need at least 4 rotation pairs for AX=XB verification, got {len(raw_pairs)}.")

    validated_pairs = [(validate_rotation_matrix(RA), validate_rotation_matrix(RB)) for RA, RB in raw_pairs]
    WA = np.array([rotmat_to_rotvec(RA, canonicalize_pi_axis=False) for RA, _ in validated_pairs], dtype=np.float64)
    WB = np.array([rotmat_to_rotvec(RB, canonicalize_pi_axis=False) for _, RB in validated_pairs], dtype=np.float64)

    X = solve_park_martin_rotation(WA, WB)
    keep = np.ones(len(validated_pairs), dtype=bool)
    for _ in range(3):
        errs = np.array([geodesic_angle_deg_unchecked(RA @ X, X @ RB) for RA, RB in validated_pairs])
        thr = max(2.5, float(np.median(errs)) * 2.0)
        new_keep = errs < thr
        if int(new_keep.sum()) < 4:
            break
        keep = new_keep
        X = solve_park_martin_rotation(WA[keep], WB[keep])

    WA_in = WA[keep]
    WB_in = WB[keep]
    errs_in = np.array(
        [geodesic_angle_deg_unchecked(RA @ X, X @ RB) for (RA, RB), k in zip(validated_pairs, keep) if k]
    )
    med_res = float(np.median(errs_in))
    p90_res = float(np.percentile(errs_in, 90))
    sv_A = np.linalg.svd(WA_in, compute_uv=False)
    sv_B = np.linalg.svd(WB_in, compute_uv=False)
    observable_2axis = bool(
        len(sv_A) >= 2
        and len(sv_B) >= 2
        and float(sv_A[1]) >= min_sv2
        and float(sv_B[1]) >= min_sv2
    )

    def _eval_split(idx_a: slice, idx_b: slice) -> float | None:
        wa_a, wb_a = WA_in[idx_a], WB_in[idx_a]
        wa_b, wb_b = WA_in[idx_b], WB_in[idx_b]
        if len(wa_a) < 2 or len(wa_b) < 2:
            return None
        sv_Aa = np.linalg.svd(wa_a, compute_uv=False)
        sv_Ba = np.linalg.svd(wb_a, compute_uv=False)
        sv_Ab = np.linalg.svd(wa_b, compute_uv=False)
        sv_Bb = np.linalg.svd(wb_b, compute_uv=False)
        if (
            len(sv_Aa) >= 2
            and len(sv_Ba) >= 2
            and len(sv_Ab) >= 2
            and len(sv_Bb) >= 2
            and min(float(sv_Aa[1]), float(sv_Ba[1]), float(sv_Ab[1]), float(sv_Bb[1])) >= 0.05
        ):
            return geodesic_angle_deg_unchecked(
                solve_park_martin_rotation(wa_a, wb_a),
                solve_park_martin_rotation(wa_b, wb_b),
            )
        return None

    mid_idx = len(WA_in) // 2
    split_even_odd = _eval_split(slice(0, None, 2), slice(1, None, 2))
    split_chrono = _eval_split(slice(0, mid_idx), slice(mid_idx, None))
    evaluated_splits = [d for d in (split_even_odd, split_chrono) if d is not None]
    split_half_diff: float | None = max(evaluated_splits) if evaluated_splits else None

    # 将实测外参 X 右乘 R_nom^T 得到安装座系下相对标称外参的残差旋转，便于 RPY 分解与轴向置换检验。
    R_delta_mount = X @ R_nom.T
    nom_err_deg = geodesic_angle_deg_unchecked(X, R_nom)
    r_err, p_err, y_err = rotmat_to_rpy_deg(R_delta_mount)

    perm_scores = sorted(
        ((geodesic_angle_deg_unchecked(R_delta_mount, M), nm) for nm, M in octahedral_signed_permutations()),
        key=lambda item: item[0],
    )
    best_perm_err, best_perm_name = perm_scores[0]
    second_perm_err, second_perm_name = perm_scores[1]
    margin_deg = second_perm_err - best_perm_err

    fit_quality_ok = (med_res <= med_tol) and (p90_res <= p90_tol)
    stability_ok = (split_half_diff is None) or (split_half_diff <= split_tol)
    axis_unique_ok = (best_perm_name == "+X,+Y,+Z") and (margin_deg >= perm_margin_tol)
    nominal_ok = nom_err_deg <= nom_tol

    reasons: list[str] = []
    if not observable_2axis:
        reasons.append(
            f"旋转激励不足（sv_A[1]={float(sv_A[1]):.3f}, sv_B[1]={float(sv_B[1]):.3f}，需均 >= {min_sv2}）"
        )
    if not fit_quality_ok:
        reasons.append(f"拟合残差超限（median={med_res:.2f}°>{med_tol}° 或 p90={p90_res:.2f}°>{p90_tol}°）")
    if not stability_ok:
        reasons.append(
            f"拆半稳定性超限（even_odd={split_even_odd if split_even_odd is None else round(split_even_odd, 2)}°, "
            f"chronological={split_chrono if split_chrono is None else round(split_chrono, 2)}°, 上限 {split_tol}°）"
        )
    if not axis_unique_ok:
        reasons.append(f"粗轴向置换未唯一命中 +X,+Y,+Z（最优={best_perm_name}, 裕度={margin_deg:.1f}°）")
    if not nominal_ok:
        reasons.append(
            f"实测相对标称矩阵存在 {nom_err_deg:.2f}° 偏差（roll={r_err:+.2f}°, pitch={p_err:+.2f}°, yaw={y_err:+.2f}° > {nom_tol}°）"
        )

    if not reasons:
        status = "PASS"
        note = "独立 AX=XB 旋转激励充分、残差低且稳定，实测与标称外参矩阵吻合。"
    elif not fit_quality_ok or not observable_2axis or not axis_unique_ok:
        status = "FAIL"
        note = "；".join(reasons) + "。"
    else:
        status = "WARN"
        note = "；".join(reasons) + "。粗轴向顺序与符号已以大裕度确认，建议补采慢速多轴旋转片段复测并核对安装公差。"

    return {
        "total_pairs": len(validated_pairs),
        "inlier_pairs": int(keep.sum()),
        "rotation_excitation_singular_values_A": [round(float(v), 3) for v in sv_A],
        "rotation_excitation_singular_values_B": [round(float(v), 3) for v in sv_B],
        "observable_2axis": observable_2axis,
        "pair_residual_median_deg": round(med_res, 2),
        "pair_residual_p90_deg": round(p90_res, 2),
        "fit_quality_ok": fit_quality_ok,
        "split_half_even_odd_deg": round(split_even_odd, 2) if split_even_odd is not None else None,
        "split_half_chronological_deg": round(split_chrono, 2) if split_chrono is not None else None,
        "split_half_diff_deg": round(split_half_diff, 2) if split_half_diff is not None else None,
        "stability_ok": stability_ok,
        "measured_R_mount_from_optical": X.tolist(),
        "nominal_R_mount_from_optical": R_nom.tolist(),
        "measured_vs_nominal_R": R_delta_mount.tolist(),
        "nominal_error_deg": round(nom_err_deg, 2),
        "nominal_error_rpy_deg": [round(r_err, 2), round(p_err, 2), round(y_err, 2)],
        "best_signed_axis_perm": best_perm_name,
        "best_perm_error_deg": round(best_perm_err, 2),
        "second_best_axis_perm": second_perm_name,
        "margin_to_second_perm_deg": round(margin_deg, 2),
        "status": status,
        "reasons": reasons,
        "note": note,
    }


__all__ = [
    "evaluate_axxb_residuals",
    "octahedral_signed_permutations",
    "select_axxb_rotation_pairs",
    "solve_axxb_rotation_pairs",
    "solve_park_martin_rotation",
]
