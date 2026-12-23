"""Park-Martin ``AX = XB`` 手眼旋转配对筛选、SVD 正交投影求解与残差/可观测性评估核心模块。

纯数学实现（零 OpenCV / 零 YAML / 零磁盘 IO 依赖），仅依赖标准库、``numpy``、``se3_math`` 与
``relative_pose.canonical_frame``。
"""

from __future__ import annotations

import itertools
from typing import Any, Sequence

import numpy as np

from relative_pose.canonical_frame import R_PIKA_FROM_CANONICAL
from se3_math.axis_angle import axis_angle_to_rotmat, rotmat_to_rotvec
from se3_math.euler_rpy import rotmat_to_rpy_deg
from se3_math.rotation_matrix import geodesic_angle_deg_unchecked, validate_rotation_matrix
from se3_math.validators import as_finite_float, as_finite_int

# Pika Sense 正面腕部 D405 相机光学系 C_w (+X右, +Y下, +Z前) -> 规范朝向 E* (+X前, +Y左, +Z上)
# 按列排成 R_{E* <- C_w}：+X_c=-Y_E, +Y_c=-Z_E, +Z_c=+X_E
R_CANONICAL_FROM_WRIST_OPTICAL: np.ndarray = np.array(
    [
        [0.0, 0.0, 1.0],
        [-1.0, 0.0, 0.0],
        [0.0, -1.0, 0.0],
    ],
    dtype=np.float64,
)
R_CANONICAL_FROM_WRIST_OPTICAL.setflags(write=False)


def _rotvec_unwrapped(R: np.ndarray) -> np.ndarray:
    """离线标定 Stage 2 约定的 SO(3) 对数映射（180° 分支保持非规范化列选轴约定）。"""
    return rotmat_to_rotvec(R, canonicalize_pi_axis=False)


def octahedral_signed_permutations() -> list[tuple[str, np.ndarray]]:
    """生成 SO(3) 全部 24 个正交轴置换矩阵，用于非循环粗轴向唯一性检验。"""
    axes = "XYZ"
    perms: list[tuple[str, np.ndarray]] = []
    for perm in itertools.permutations(range(3)):
        for signs in itertools.product((-1, 1), repeat=3):
            M = np.zeros((3, 3), dtype=np.float64)
            for col_idx, (row_idx, sgn) in enumerate(zip(perm, signs)):
                M[row_idx, col_idx] = float(sgn)
            if np.linalg.det(M) > 0.5:
                name = ",".join(f"{'+' if sgn > 0 else '-'}{axes[row_idx]}" for row_idx, sgn in zip(perm, signs))
                perms.append((name, M))
    return perms


_octahedral_signed_permutations = octahedral_signed_permutations


def slerp_rotmat(R0: np.ndarray, R1: np.ndarray, alpha: float) -> np.ndarray:
    """在 SO(3) 上沿最短测地线将 ``R0`` 插值到 ``R1``（``alpha`` 为有限实数，通常在 ``[0, 1]``）。"""
    R0_v = validate_rotation_matrix(R0)
    R1_v = validate_rotation_matrix(R1)
    a = as_finite_float(alpha, "alpha")
    rvec = _rotvec_unwrapped(R0_v.T @ R1_v)
    angle = float(np.linalg.norm(rvec))
    if angle < 1e-12:
        return R0_v.copy()
    return R0_v @ axis_angle_to_rotmat(rvec / angle, angle * a)


_slerp_rotmat = slerp_rotmat


def solve_park_martin_rotation(WA: np.ndarray, WB: np.ndarray) -> np.ndarray:
    """求解 Park-Martin 线性最小二乘方程 ``w_A ≈ X w_B`` 的最优正交投影 ``X ∈ SO(3)``。"""
    wa = np.asarray(WA, dtype=np.float64)
    wb = np.asarray(WB, dtype=np.float64)
    if wa.ndim != 2 or wb.ndim != 2 or wa.shape[1] != 3 or wa.shape != wb.shape or len(wa) < 2:
        raise ValueError(f"Expected matching (N>=2, 3) rotation vector arrays, got {wa.shape} and {wb.shape}.")
    if not (np.all(np.isfinite(wa)) and np.all(np.isfinite(wb))):
        raise ValueError("Rotation vector arrays must contain only finite values.")
    U, _, Vt = np.linalg.svd(wb.T @ wa)
    X = Vt.T @ U.T
    if np.linalg.det(X) < 0.0:
        Vt[-1] *= -1.0
        X = Vt.T @ U.T
    return X


_solve_park_martin_X = solve_park_martin_rotation


def select_axxb_rotation_pairs(
    rot_a: Sequence[np.ndarray] | np.ndarray,
    rot_b: Sequence[np.ndarray] | np.ndarray,
    *,
    max_pair_gap: int = 48,
    min_rot_deg: float = 8.0,
    max_rot_deg: float = 50.0,
    max_angle_mismatch_deg: float = 1.5,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """从同步绝对旋转序列 ``(rot_a, rot_b)`` 筛选满足幅值与旋转角一致性的相对旋转对 ``(R_A, R_B)``。"""
    gap = as_finite_int(max_pair_gap, "max_pair_gap")
    min_deg = as_finite_float(min_rot_deg, "min_rot_deg")
    max_deg = as_finite_float(max_rot_deg, "max_rot_deg")
    tol_deg = as_finite_float(max_angle_mismatch_deg, "max_angle_mismatch_deg")
    if gap < 1:
        raise ValueError(f"max_pair_gap must be >= 1, got {gap}.")
    if min_deg < 0.0 or max_deg < min_deg or tol_deg < 0.0:
        raise ValueError(
            f"Invalid rotation filter bounds: min_rot_deg={min_deg}, max_rot_deg={max_deg}, "
            f"max_angle_mismatch_deg={tol_deg}."
        )
    seq_a = [validate_rotation_matrix(R) for R in rot_a]
    seq_b = [validate_rotation_matrix(R) for R in rot_b]
    if len(seq_a) != len(seq_b):
        raise ValueError(f"rot_a and rot_b must have equal length, got {len(seq_a)} vs {len(seq_b)}.")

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
    X: np.ndarray,
) -> np.ndarray:
    """计算每对相对旋转 ``(R_A, R_B)`` 在外参 ``X`` 下的 ``AX = XB`` 测地残差（度）。"""
    Xm = validate_rotation_matrix(X)
    validated = [(validate_rotation_matrix(RA), validate_rotation_matrix(RB)) for RA, RB in pairs_AB]
    return np.array([geodesic_angle_deg_unchecked(RA @ Xm, Xm @ RB) for RA, RB in validated], dtype=np.float64)


def solve_axxb_rotation_pairs(
    pairs_AB: Sequence[tuple[np.ndarray, np.ndarray]] | None = None,
    *,
    rot_a: Sequence[np.ndarray] | np.ndarray | None = None,
    rot_b: Sequence[np.ndarray] | np.ndarray | None = None,
    candidate_R_pika_from_canonical: np.ndarray | None = None,
    R_canonical_from_sensor: np.ndarray | None = None,
    max_candidate_err_deg: float = 5.0,
    max_pair_residual_median_deg: float = 2.5,
    max_pair_residual_p90_deg: float = 5.0,
    max_split_half_deg: float = 4.0,
    min_second_singular_value: float = 0.20,
    min_axis_perm_margin_deg: float = 60.0,
) -> dict[str, Any]:
    """从配对相对旋转 ``(R_A, R_B)`` 求解 ``AX = XB`` 并按可观测性、拟合残差、稳定性与轴唯一性严格判定。

    支持两种输入形式（互斥）：
    - ``pairs_AB``：相对旋转对序列 ``[(R_A, R_B), ...]``；
    - ``rot_a`` 与 ``rot_b``：成对的相对旋转序列，按索引一一配对为 ``(rot_a[k], rot_b[k])``。
    """
    if pairs_AB is not None and (rot_a is not None or rot_b is not None):
        raise ValueError("Specify either pairs_AB or (rot_a, rot_b), not both.")
    if pairs_AB is None:
        if rot_a is None or rot_b is None:
            raise ValueError("Must provide pairs_AB or both rot_a and rot_b.")
        seq_a = list(rot_a)
        seq_b = list(rot_b)
        if len(seq_a) != len(seq_b):
            raise ValueError(f"rot_a and rot_b must have equal length, got {len(seq_a)} vs {len(seq_b)}.")
        raw_pairs: list[tuple[np.ndarray, np.ndarray]] = list(zip(seq_a, seq_b))
    else:
        raw_pairs = list(pairs_AB)

    R_cand = (
        R_PIKA_FROM_CANONICAL.copy()
        if candidate_R_pika_from_canonical is None
        else validate_rotation_matrix(candidate_R_pika_from_canonical)
    )
    R_c_s = (
        R_CANONICAL_FROM_WRIST_OPTICAL
        if R_canonical_from_sensor is None
        else validate_rotation_matrix(R_canonical_from_sensor)
    )
    if len(raw_pairs) < 4:
        raise ValueError(f"Need at least 4 rotation pairs for AX=XB verification, got {len(raw_pairs)}.")

    validated_pairs = [(validate_rotation_matrix(RA), validate_rotation_matrix(RB)) for RA, RB in raw_pairs]
    WA = np.array([_rotvec_unwrapped(RA) for RA, _ in validated_pairs], dtype=np.float64)
    WB = np.array([_rotvec_unwrapped(RB) for _, RB in validated_pairs], dtype=np.float64)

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
        and float(sv_A[1]) >= min_second_singular_value
        and float(sv_B[1]) >= min_second_singular_value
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

    R_pika_from_E_meas = X @ R_c_s.T
    cand_err_deg = geodesic_angle_deg_unchecked(R_pika_from_E_meas, R_cand)
    r_err, p_err, y_err = rotmat_to_rpy_deg(R_cand.T @ R_pika_from_E_meas)

    perm_scores = sorted(
        ((geodesic_angle_deg_unchecked(R_pika_from_E_meas, M), nm) for nm, M in octahedral_signed_permutations()),
        key=lambda item: item[0],
    )
    best_perm_err, best_perm_name = perm_scores[0]
    second_perm_err, second_perm_name = perm_scores[1]
    margin_deg = second_perm_err - best_perm_err

    fit_quality_ok = (med_res <= max_pair_residual_median_deg) and (p90_res <= max_pair_residual_p90_deg)
    stability_ok = (split_half_diff is None) or (split_half_diff <= max_split_half_deg)
    axis_unique_ok = (best_perm_name == "+X,+Y,+Z") and (margin_deg >= min_axis_perm_margin_deg)
    candidate_ok = cand_err_deg <= max_candidate_err_deg

    reasons: list[str] = []
    if not observable_2axis:
        reasons.append(
            f"旋转激励不足（定位器 sv_A[1]={float(sv_A[1]):.3f}, 相机 sv_B[1]={float(sv_B[1]):.3f}，需均 >= {min_second_singular_value}）"
        )
    if not fit_quality_ok:
        reasons.append(
            f"拟合残差超限（median={med_res:.2f}°>{max_pair_residual_median_deg}° 或 p90={p90_res:.2f}°>{max_pair_residual_p90_deg}°）"
        )
    if not stability_ok:
        reasons.append(
            f"拆半稳定性超限（even_odd={split_even_odd if split_even_odd is None else round(split_even_odd, 2)}°, "
            f"chronological={split_chrono if split_chrono is None else round(split_chrono, 2)}°, 上限 {max_split_half_deg}°）"
        )
    if not axis_unique_ok:
        reasons.append(f"粗轴向置换未唯一命中 +X,+Y,+Z（最优={best_perm_name}, 裕度={margin_deg:.1f}°）")
    if not candidate_ok:
        reasons.append(
            f"实测相对候选矩阵存在 {cand_err_deg:.2f}° 偏差（roll={r_err:+.2f}°, pitch={p_err:+.2f}°, yaw={y_err:+.2f}° > {max_candidate_err_deg}°）"
        )

    if not reasons:
        status = "PASS"
        note = "独立 AX=XB 旋转激励充分、残差低且稳定，实测与候选矩阵吻合。"
    elif not fit_quality_ok or not observable_2axis or not axis_unique_ok:
        status = "FAIL"
        note = "；".join(reasons) + "。"
    else:
        status = "WARN"
        note = (
            "；".join(reasons)
            + "。粗轴向顺序与符号已以大裕度确认，建议补采一段慢速多轴旋转片段复测并核对物理安装公差。"
        )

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
        "measured_R_pika_from_wrist_optical": X.tolist(),
        "measured_R_pika_from_canonical": R_pika_from_E_meas.tolist(),
        "candidate_error_deg": round(cand_err_deg, 2),
        "candidate_error_rpy_deg": [round(r_err, 2), round(p_err, 2), round(y_err, 2)],
        "best_signed_axis_perm": best_perm_name,
        "best_perm_error_deg": round(best_perm_err, 2),
        "second_best_axis_perm": second_perm_name,
        "margin_to_second_perm_deg": round(margin_deg, 2),
        "status": status,
        "reasons": reasons,
        "note": note,
    }


__all__ = [
    "R_CANONICAL_FROM_WRIST_OPTICAL",
    "_octahedral_signed_permutations",
    "_slerp_rotmat",
    "_solve_park_martin_X",
    "evaluate_axxb_residuals",
    "octahedral_signed_permutations",
    "select_axxb_rotation_pairs",
    "slerp_rotmat",
    "solve_axxb_rotation_pairs",
    "solve_park_martin_rotation",
]
