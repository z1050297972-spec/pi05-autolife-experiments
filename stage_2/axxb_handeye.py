"""Stage 2.1 松灵 Pika 非循环手眼 AX=XB 旋转验证、静态单轴窗口诊断与上游不确定性汇总。"""

from __future__ import annotations

import itertools
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from common.geometry import axis_angle_to_rotmat, rotmat_to_rotvec, rpy_to_rotmat, validate_rotation_matrix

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


def _octahedral_signed_permutations() -> list[tuple[str, np.ndarray]]:
    """生成 SO(3) 全部 24 个正交轴置换矩阵，用于非循环轴向唯一性检验。"""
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


# ---------------------------------------------------------------------------
# Stage 1 计划匹配 + 上游不确定性显式汇总
# ---------------------------------------------------------------------------


def _select_episode_from_plan(plan: dict[str, Any], episode_dir: Path) -> dict[str, Any]:
    """按解析后的绝对路径精确匹配 Stage 1 筛选计划中的对应 episode（不做 basename 模糊回退）。"""
    episodes = plan.get("episodes")
    if not isinstance(episodes, list) or not episodes:
        raise ValueError("Filter plan contains no 'episodes' entries.")
    target_resolved = episode_dir.resolve()
    exact = [ep for ep in episodes if Path(ep["episode_dir"]).resolve() == target_resolved]
    if len(exact) != 1:
        avail = [ep.get("episode_dir") for ep in episodes]
        raise ValueError(f"Episode {target_resolved} not uniquely matched by resolved path in filter plan; available={avail}.")
    ep_rep = exact[0]
    seg_files = ep_rep.get("segment_matched_files")
    if not isinstance(seg_files, list) or not seg_files or sum(len(s.get("localization/pose/pika_l", [])) for s in seg_files) == 0:
        raise ValueError(f"Episode {target_resolved} has no retained segments in filter plan.")
    return ep_rep


def collect_upstream_uncertainty_warnings(
    episode_dir: Path,
    filter_plan_path: Path,
    extrinsics_yaml: Path | None = None,
) -> dict[str, Any]:
    """显式汇总 Stage 1 保留片段内残留跳变与头盔手眼标定误差，避免下游报告掩盖或夸大上游不确定性。"""
    plan = json.loads(Path(filter_plan_path).read_text(encoding="utf-8"))
    ep_rep = _select_episode_from_plan(plan, Path(episode_dir))
    kept_segments = ep_rep.get("kept_segments", [])
    pose_jump_breaks = ep_rep.get("pose_jump_breaks", [])

    def _inside_kept(frame_from: int, frame_to: int) -> bool:
        return any(int(seg["start"]) <= frame_from and frame_to < int(seg["end"]) for seg in kept_segments)

    raw_counts = {pr["channel"]: len(pr.get("jump_events", [])) for pr in ep_rep.get("pose_reports", [])}
    retained_residual_counts = {
        ch: sum(
            1
            for b in pose_jump_breaks
            if b.get("channel") == ch
            and not b.get("applied_split", False)
            and _inside_kept(int(b["frame_from"]), int(b["frame_to"]))
        )
        for ch in raw_counts
    }
    warnings_out: dict[str, Any] = {
        "stage1_verdict": ep_rep.get("verdict"),
        "stage1_verdict_reasons": list(ep_rep.get("verdict_reasons", [])),
        "stage1_raw_pose_jump_counts": raw_counts,
        "stage1_retained_residual_jump_counts": retained_residual_counts,
        "note_on_pika_axxb_independence": (
            "腕部 D405 RGB-D 的 AX=XB 独立朝向验证仅使用本手腕相机与本手定位器，"
            "完全不依赖 pika_h 头盔定位器与 ego_extrinsics.yaml，不受上述头部跳变与标定误差影响；"
            "但头部 RGB 画面 2D 投影可视化会叠加这些上游误差。"
        ),
    }
    if extrinsics_yaml is not None and Path(extrinsics_yaml).exists():
        import yaml

        ext = yaml.safe_load(Path(extrinsics_yaml).read_text(encoding="utf-8"))
        metrics = ext.get("T_tracker_to_camera_h_color_optical", {}).get("metrics", {})
        warnings_out["handeye_extrinsics_path"] = str(Path(extrinsics_yaml).resolve())
        warnings_out["handeye_quality_summary"] = ext.get("quality_summary")
        warnings_out["handeye_reproj_rmse_px"] = metrics.get("reproj_rmse_px")
        warnings_out["handeye_inlier_reproj_rmse_px"] = metrics.get("inlier_reproj_rmse_px")
        warnings_out["handeye_loocv_reproj_rmse_px"] = metrics.get("loocv_reproj_rmse_px")
    return warnings_out


def _load_pose_json(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """读取松灵单帧位姿 JSON，校验位置与旋转有限性，返回 (p_world[3], R_world_pika[3,3])。"""
    d = json.loads(path.read_text(encoding="utf-8"))
    p = np.array([float(d["x"]), float(d["y"]), float(d["z"])], dtype=np.float64)
    if not np.all(np.isfinite(p)):
        raise ValueError(f"Non-finite pose position in {path}: {p!r}.")
    R = rpy_to_rotmat(float(d["roll"]), float(d["pitch"]), float(d["yaw"]))
    return p, R


# ---------------------------------------------------------------------------
# Pika 非循环独立物理朝向验证：腕部 D405 RGB-D 手眼 AX = XB
# ---------------------------------------------------------------------------


def _slerp_rotmat(R0: np.ndarray, R1: np.ndarray, alpha: float) -> np.ndarray:
    """在 SO(3) 上沿最短测地线将 R0 插值到 R1（alpha in [0, 1]）。"""
    rvec = rotmat_to_rotvec(R0.T @ R1)
    angle = float(np.linalg.norm(rvec))
    if angle < 1e-12:
        return R0.copy()
    return R0 @ axis_angle_to_rotmat(rvec / angle, angle * alpha)


def _solve_park_martin_X(WA: np.ndarray, WB: np.ndarray) -> np.ndarray:
    """求解 Park-Martin 方程 WA ≈ WB @ X^T（即 w_A = X w_B）的最优 SO(3) 矩阵 X。"""
    U, _, Vt = np.linalg.svd(WB.T @ WA)
    X = Vt.T @ U.T
    if np.linalg.det(X) < 0.0:
        Vt[-1] *= -1.0
        X = Vt.T @ U.T
    return X


def solve_axxb_rotation_pairs(
    pairs_AB: list[tuple[np.ndarray, np.ndarray]],
    *,
    candidate_R_pika_from_canonical: np.ndarray | None = None,
    max_candidate_err_deg: float = 5.0,
    max_pair_residual_median_deg: float = 2.5,
    max_pair_residual_p90_deg: float = 5.0,
    max_split_half_deg: float = 4.0,
    min_second_singular_value: float = 0.20,
    min_axis_perm_margin_deg: float = 60.0,
) -> dict[str, Any]:
    """从配对相对旋转 (R_A, R_B) 求解 AX = XB 并按可观测性、拟合残差、稳定性与轴唯一性严格判定。

    Park-Martin 可观测性定理：至少 2 根非平行旋转轴（即奇异值 sv[1] >= min_second_singular_value）
    即可唯一确定 X ∈ SO(3)，无需过度要求 3 轴全激励。
    """
    from stage_2 import orientation as s21

    R_cand = (
        s21.R_PIKA_FROM_CANONICAL.copy()
        if candidate_R_pika_from_canonical is None
        else validate_rotation_matrix(candidate_R_pika_from_canonical)
    )
    if len(pairs_AB) < 4:
        raise ValueError(f"Need at least 4 rotation pairs for AX=XB verification, got {len(pairs_AB)}.")

    validated_pairs = [(validate_rotation_matrix(RA), validate_rotation_matrix(RB)) for RA, RB in pairs_AB]
    WA = np.array([rotmat_to_rotvec(RA) for RA, _ in validated_pairs], dtype=np.float64)
    WB = np.array([rotmat_to_rotvec(RB) for _, RB in validated_pairs], dtype=np.float64)

    X = _solve_park_martin_X(WA, WB)
    keep = np.ones(len(validated_pairs), dtype=bool)
    for _ in range(3):
        errs = np.array([s21._geodesic_angle_deg_unchecked(RA @ X, X @ RB) for RA, RB in validated_pairs])
        thr = max(2.5, float(np.median(errs)) * 2.0)
        new_keep = errs < thr
        if int(new_keep.sum()) < 4:
            break
        keep = new_keep
        X = _solve_park_martin_X(WA[keep], WB[keep])

    WA_in = WA[keep]
    WB_in = WB[keep]
    errs_in = np.array([s21._geodesic_angle_deg_unchecked(RA @ X, X @ RB) for (RA, RB), k in zip(validated_pairs, keep) if k])
    med_res = float(np.median(errs_in))
    p90_res = float(np.percentile(errs_in, 90))
    sv_A = np.linalg.svd(WA_in, compute_uv=False)
    sv_B = np.linalg.svd(WB_in, compute_uv=False)
    # 双向 Park-Martin 可观测性：定位器与相机两路旋转流都必须具备 >= 2 根非平行轴激励
    observable_2axis = bool(
        len(sv_A) >= 2
        and len(sv_B) >= 2
        and float(sv_A[1]) >= min_second_singular_value
        and float(sv_B[1]) >= min_second_singular_value
    )

    # 稳定性检验：同时评估「奇偶拆半」与「前后时序拆半」两个划分（不早停，防止掩盖时序漂移）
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
            return s21._geodesic_angle_deg_unchecked(
                _solve_park_martin_X(wa_a, wb_a),
                _solve_park_martin_X(wa_b, wb_b),
            )
        return None

    mid_idx = len(WA_in) // 2
    split_even_odd = _eval_split(slice(0, None, 2), slice(1, None, 2))
    split_chrono = _eval_split(slice(0, mid_idx), slice(mid_idx, None))
    evaluated_splits = [d for d in (split_even_odd, split_chrono) if d is not None]
    split_half_diff: float | None = max(evaluated_splits) if evaluated_splits else None

    R_pika_from_E_meas = X @ R_CANONICAL_FROM_WRIST_OPTICAL.T
    cand_err_deg = s21._geodesic_angle_deg_unchecked(R_pika_from_E_meas, R_cand)
    r_err, p_err, y_err = s21.rotmat_to_rpy_deg(R_cand.T @ R_pika_from_E_meas)

    perm_scores = sorted(
        ((s21._geodesic_angle_deg_unchecked(R_pika_from_E_meas, M), nm) for nm, M in _octahedral_signed_permutations()),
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
        reasons.append(f"拟合残差超限（median={med_res:.2f}°>{max_pair_residual_median_deg}° 或 p90={p90_res:.2f}°>{max_pair_residual_p90_deg}°）")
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


def verify_pika_wrist_handeye_axxb(
    episode_dir: Path,
    filter_plan_path: Path,
    *,
    candidate_R_pika_from_canonical: np.ndarray | None = None,
    frame_stride: int = 3,
    max_pair_gap: int = 48,
    min_rot_deg: float = 8.0,
    max_rot_deg: float = 50.0,
    depth_min_m: float = 0.30,
    depth_max_m: float = 1.50,
    max_candidate_err_deg: float = 5.0,
    max_pair_residual_median_deg: float = 2.5,
    max_pair_residual_p90_deg: float = 5.0,
    max_split_half_deg: float = 4.0,
    min_second_singular_value: float = 0.20,
) -> dict[str, Any]:
    """非循环物理朝向验证：去畸变腕部 D405 PnP-RANSAC + 250 Hz 原始定位器 SLERP 对齐 + Park-Martin AX=XB。

    关键精度保障：
    1) 对每只手腕相机自身的 RGB 时间戳，在原始 250 Hz pika_{l,r} 位姿流上做 SO(3) SLERP 测地插值
       （对齐文件时间戳，不能据此保证设备采样时延小于 0.5 ms）；
    2) 使用每颗 D405 相机 config.json 的精确内参 K 与畸变系数 D 做 cv2.undistortPoints 去畸变与
       solvePnPRansac + 迭代 LM 精修，避免深度噪声放大；
    3) 完全不依赖 pika_h 头盔定位器与 ego_extrinsics.yaml，并假设 D405 光学系与 Pika 夹爪正前/左/上对齐。
    """
    import cv2
    from stage_2 import orientation as s21

    R_cand = (
        s21.R_PIKA_FROM_CANONICAL.copy()
        if candidate_R_pika_from_canonical is None
        else validate_rotation_matrix(candidate_R_pika_from_canonical)
    )
    if frame_stride < 1 or max_pair_gap < frame_stride:
        raise ValueError(f"Invalid sampling params: frame_stride={frame_stride}, max_pair_gap={max_pair_gap}.")

    episode_dir = Path(episode_dir).resolve()
    plan = json.loads(Path(filter_plan_path).read_text(encoding="utf-8"))
    ep_rep = _select_episode_from_plan(plan, episode_dir)
    seg_files: list[dict[str, list[str]]] = ep_rep["segment_matched_files"]

    orb = cv2.ORB_create(2000)
    bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)

    arms_out: dict[str, Any] = {}
    for side, pose_ch, cam_name in (
        ("left", "localization/pose/pika_l", "pikaDepthCamera_l"),
        ("right", "localization/pose/pika_r", "pikaDepthCamera_r"),
    ):
        cfg = json.loads((episode_dir / "camera/color" / cam_name / "config.json").read_text(encoding="utf-8"))
        K = np.array(cfg["K"], dtype=np.float64).reshape(3, 3)
        D = np.array(cfg["D"], dtype=np.float64)
        d_dir = episode_dir / "camera/depth" / cam_name
        d_files = sorted(f.name for f in d_dir.iterdir() if f.suffix == ".png")
        d_ts = np.array([float(f[:-4]) for f in d_files], dtype=np.float64)

        p_dir = episode_dir / pose_ch
        p_files = sorted(f.name for f in p_dir.iterdir() if f.suffix == ".json" and f.name != "config.json")
        p_ts = np.array([float(f[:-5]) for f in p_files], dtype=np.float64)
        pose_cache: dict[int, np.ndarray] = {}

        def _interp_pose(t_query: float) -> np.ndarray | None:
            pos_i = int(np.searchsorted(p_ts, t_query))
            if pos_i <= 0 or pos_i >= len(p_ts):
                return None
            i0, i1 = pos_i - 1, pos_i
            dt = float(p_ts[i1] - p_ts[i0])
            if dt <= 0.0 or dt > 0.020:
                return None
            for k in (i0, i1):
                if k not in pose_cache:
                    _, pose_cache[k] = _load_pose_json(p_dir / p_files[k])
            return _slerp_rotmat(pose_cache[i0], pose_cache[i1], (t_query - float(p_ts[i0])) / dt)

        pairs_AB: list[tuple[np.ndarray, np.ndarray]] = []
        for seg in seg_files:
            c_names = seg[f"camera/color/{cam_name}"]
            cache: dict[int, tuple[Any, np.ndarray, np.ndarray, np.ndarray]] = {}
            for idx in range(0, len(c_names), frame_stride):
                t_c = float(c_names[idx][:-4])
                R_wp = _interp_pose(t_c)
                if R_wp is None:
                    continue
                dk = int(np.argmin(np.abs(d_ts - t_c)))
                if abs(float(d_ts[dk]) - t_c) > 0.025:
                    continue
                im = cv2.imread(str(episode_dir / "camera/color" / cam_name / c_names[idx]), cv2.IMREAD_GRAYSCALE)
                dp = cv2.imread(str(d_dir / d_files[dk]), cv2.IMREAD_UNCHANGED)
                if im is None or dp is None:
                    continue
                mask = np.full_like(im, 255, dtype=np.uint8)
                mask[int(im.shape[0] * 0.72) :, :] = 0
                kp, des = orb.detectAndCompute(im, mask)
                if des is not None and len(kp) >= 30:
                    cache[idx] = (kp, des, dp, R_wp)

            valid_idxs = sorted(cache.keys())
            for a_i, i in enumerate(valid_idxs):
                kp1, des1, dp1, R1 = cache[i]
                for j in valid_idxs[a_i + 1 :]:
                    if j - i > max_pair_gap:
                        break
                    kp2, des2, _, R2 = cache[j]
                    R_A = R1.T @ R2
                    ang_A = s21._geodesic_angle_deg_unchecked(np.eye(3), R_A)
                    if ang_A < min_rot_deg or ang_A > max_rot_deg:
                        continue
                    matches = bf.match(des1, des2)
                    uv1: list[list[float]] = []
                    uv2: list[list[float]] = []
                    z1s: list[float] = []
                    h_d, w_d = dp1.shape[:2]
                    for m in matches:
                        u1, v1 = kp1[m.queryIdx].pt
                        u2, v2 = kp2[m.trainIdx].pt
                        iv1, iu1 = int(round(v1)), int(round(u1))
                        if not (0 <= iv1 < h_d and 0 <= iu1 < w_d):
                            continue
                        z1 = float(dp1[iv1, iu1]) * 0.001
                        if depth_min_m < z1 < depth_max_m:
                            uv1.append([u1, v1])
                            uv2.append([u2, v2])
                            z1s.append(z1)
                    if len(uv1) < 30:
                        continue
                    xy1 = cv2.undistortPoints(np.asarray(uv1, dtype=np.float64).reshape(-1, 1, 2), K, D).reshape(-1, 2)
                    z1a = np.asarray(z1s, dtype=np.float64)
                    obj_pts1 = np.column_stack([xy1[:, 0] * z1a, xy1[:, 1] * z1a, z1a])
                    img_pts2 = np.asarray(uv2, dtype=np.float64)
                    ok, rvec, tvec, inl = cv2.solvePnPRansac(
                        obj_pts1,
                        img_pts2,
                        K,
                        D,
                        iterationsCount=200,
                        reprojectionError=2.5,
                        confidence=0.995,
                        flags=cv2.SOLVEPNP_EPNP,
                    )
                    if not ok or inl is None or len(inl) < 25:
                        continue
                    ok2, rvec, tvec = cv2.solvePnP(
                        obj_pts1[inl[:, 0]],
                        img_pts2[inl[:, 0]],
                        K,
                        D,
                        rvec,
                        tvec,
                        useExtrinsicGuess=True,
                        flags=cv2.SOLVEPNP_ITERATIVE,
                    )
                    if not ok2:
                        continue
                    R21, _ = cv2.Rodrigues(rvec)
                    R_B = R21.T
                    ang_B = s21._geodesic_angle_deg_unchecked(np.eye(3), R_B)
                    if abs(ang_A - ang_B) > 1.5:
                        continue
                    pairs_AB.append((R_A, R_B))

        arm_res = solve_axxb_rotation_pairs(
            pairs_AB,
            candidate_R_pika_from_canonical=R_cand,
            max_candidate_err_deg=max_candidate_err_deg,
            max_pair_residual_median_deg=max_pair_residual_median_deg,
            max_pair_residual_p90_deg=max_pair_residual_p90_deg,
            max_split_half_deg=max_split_half_deg,
            min_second_singular_value=min_second_singular_value,
        )
        arm_res["wrist_camera"] = cam_name
        arms_out[side] = arm_res

    return {
        "method": (
            "Independent Wrist D405 Undistorted PnP-RANSAC + 250Hz SLERP Pose Alignment + "
            "Park-Martin AX=XB (zero head-tracker dependency; assumes D405 optical axes align with Pika housing)"
        ),
        "episode_dir": str(episode_dir),
        "frame_stride": frame_stride,
        "candidate_R_pika_from_canonical": R_cand.tolist(),
        "max_candidate_err_deg": max_candidate_err_deg,
        "arms": arms_out,
    }


# ---------------------------------------------------------------------------
# 补充运动学一致性诊断：Pika 样本单轴运动窗口扫描
# ---------------------------------------------------------------------------


def verify_pika_static_axes(
    episode_dir: Path,
    filter_plan_path: Path,
    *,
    window_step: int = 15,
    min_disp_m: float = 0.05,
    max_rot_drift_deg: float = 25.0,
) -> dict[str, Any]:
    """在 Stage 1 干净分段中扫描单轴主导运动窗口（作为 AX=XB 之外的补充运动学核查）。

    窗口语义：window_step = j - i = 15（跨越 15 个采样间隔 / 16 个连续帧，30 Hz 下约 0.5 s）。
    注意：本诊断仅展示样本中各规范轴向的主导平移区间与对应 RGB 首尾画面，
    不单独作为 R_{pika <- E*} 的唯一物理证明（独立证明由 verify_pika_wrist_handeye_axxb 提供）。
    """
    from stage_2 import orientation as s21

    if window_step < 1:
        raise ValueError(f"window_step must be >= 1, got {window_step}.")
    if not (math.isfinite(min_disp_m) and min_disp_m > 0.0):
        raise ValueError(f"min_disp_m must be finite and > 0, got {min_disp_m}.")
    if not (math.isfinite(max_rot_drift_deg) and max_rot_drift_deg >= 0.0):
        raise ValueError(f"max_rot_drift_deg must be finite and >= 0, got {max_rot_drift_deg}.")

    episode_dir = Path(episode_dir).resolve()
    plan = json.loads(Path(filter_plan_path).read_text(encoding="utf-8"))
    ep_rep = _select_episode_from_plan(plan, episode_dir)
    seg_files: list[dict[str, list[str]]] = ep_rep["segment_matched_files"]
    kept_ranges: list[dict[str, Any]] = ep_rep["kept_segments"]

    axis_specs = [
        ("+X", 0, +1.0, "夹爪正前方"),
        ("-X", 0, -1.0, "夹爪正后方"),
        ("+Y", 1, +1.0, "夹爪正左方"),
        ("-Y", 1, -1.0, "夹爪正右方"),
        ("+Z", 2, +1.0, "夹爪正上方"),
        ("-Z", 2, -1.0, "夹爪正下方"),
    ]

    report: dict[str, Any] = {
        "role": "Supplementary kinematic motion-window diagnostic (use verify_pika_wrist_handeye_axxb for non-circular proof)",
        "episode_dir": str(episode_dir),
        "filter_plan_path": str(Path(filter_plan_path).resolve()),
        "window_step_intervals": window_step,
        "window_sample_count": window_step + 1,
        "min_disp_m": min_disp_m,
        "max_rot_drift_deg": max_rot_drift_deg,
        "R_pika_from_canonical": s21.R_PIKA_FROM_CANONICAL.tolist(),
        "arms": {},
    }

    for side, ch_pose, ch_wrist_cam in (
        ("left", "localization/pose/pika_l", "camera/color/pikaDepthCamera_l"),
        ("right", "localization/pose/pika_r", "camera/color/pikaDepthCamera_r"),
    ):
        R_pe = s21.get_pika_canonical_rotation(side)
        best_raw: dict[str, tuple[float, dict[str, Any]] | None] = {a[0]: None for a in axis_specs}
        all_z_dots: list[float] = []

        for seg_idx, seg in enumerate(seg_files):
            pose_names = seg[ch_pose]
            head_names = seg.get("camera/color/pikaDepthCamera_h", [])
            wrist_names = seg[ch_wrist_cam]
            n = len(pose_names)
            ps = np.empty((n, 3), dtype=np.float64)
            Rs_E = np.empty((n, 3, 3), dtype=np.float64)
            for i, fn in enumerate(pose_names):
                p, R_raw = _load_pose_json(episode_dir / ch_pose / fn)
                ps[i] = p
                Rs_E[i] = R_raw @ R_pe
            all_z_dots.extend(Rs_E[:, 2, 2].tolist())

            for i in range(0, n - window_step):
                j = i + window_step
                dp_w = ps[j] - ps[i]
                dist = float(np.linalg.norm(dp_w))
                if dist < min_disp_m:
                    continue
                mid = (i + j) // 2
                # 使用无重复校验的高速测地夹角（输入矩阵在读取阶段已一次性构造/校验完毕）
                end_to_end_drift = s21._geodesic_angle_deg_unchecked(Rs_E[i], Rs_E[j])
                if end_to_end_drift > max_rot_drift_deg:
                    continue
                max_mid_drift = max(s21._geodesic_angle_deg_unchecked(Rs_E[k], Rs_E[mid]) for k in range(i, j + 1))
                if max_mid_drift > max_rot_drift_deg:
                    continue
                dp_E = Rs_E[mid].T @ dp_w
                for ax_name, ax_idx, sgn, desc in axis_specs:
                    cos_val = float(sgn * dp_E[ax_idx] / dist)
                    cur = best_raw[ax_name]
                    # 严格比较未四舍五入的原始浮点余弦值，仅在序列化时统一取整
                    if cur is None or cos_val > cur[0]:
                        best_raw[ax_name] = (
                            cos_val,
                            {
                                "axis": ax_name,
                                "meaning": desc,
                                "segment_index": seg_idx,
                                "local_start": i,
                                "local_end": j,
                                "ref_start": int(kept_ranges[seg_idx]["start"]) + i,
                                "ref_end": int(kept_ranges[seg_idx]["start"]) + j,
                                "distance_cm": round(dist * 100.0, 2),
                                "disp_in_canonical_cm": [round(float(v) * 100.0, 2) for v in dp_E],
                                "cosine": round(cos_val, 4),
                                "angle_to_axis_deg": round(math.degrees(math.acos(max(-1.0, min(1.0, cos_val)))), 2),
                                "rot_drift_deg": round(end_to_end_drift, 2),
                                "max_mid_rot_drift_deg": round(max_mid_drift, 2),
                                "head_rgb_start": head_names[i] if head_names else None,
                                "head_rgb_end": head_names[j] if head_names else None,
                                "wrist_rgb_start": wrist_names[i],
                                "wrist_rgb_end": wrist_names[j],
                            },
                        )

        z_arr = np.asarray(all_z_dots, dtype=np.float64)
        z_med = float(np.median(z_arr))
        report["arms"][side] = {
            "pose_channel": ch_pose,
            "total_clean_frames": int(len(z_arr)),
            "median_local_Z_dot_world_Z": round(z_med, 4),
            "median_tilt_from_vertical_deg": round(math.degrees(math.acos(max(-1.0, min(1.0, z_med)))), 2),
            "best_motion_windows": {ax: (entry[1] if entry is not None else None) for ax, entry in best_raw.items()},
        }

    return report
