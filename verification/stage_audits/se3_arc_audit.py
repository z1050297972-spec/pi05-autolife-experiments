"""Stage 2.3 指尖原地圆弧 ``SE(3)`` 闭环验收、群同态律与跨本体轨迹等价性核验。

底层 ``SE(3)`` 原语、规范指尖系外参与相似变换全部复用 ``se3_math``、``relative_pose.canonical_frame``、
``rigid_body.pika_extrinsics`` 与 ``rigid_body.gripper_four_bar``。
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from relative_pose.canonical_frame import (
    apply_canonical_delta_se3,
    apply_canonical_delta_to_autolife_wrist,
    autolife_wrist_to_canonical,
    canonical_pose_to_pika,
    canonical_to_autolife_wrist,
    get_autolife_canonical_transform,
    get_pika_canonical_rotation,
    pika_pose_to_canonical,
)
from relative_pose.contract_20d import (
    ArmSide,
    GripperRef,
    VALID_GRIPPER_REFS,
    validate_gripper_ref,
    validate_side,
)
from rigid_body.autolife_extrinsics import AUTOLIFE_CANONICAL_TRANSLATION_M
from rigid_body.gripper_four_bar import compute_autolife_translation_offsets
from rigid_body.pika_extrinsics import (
    get_pika_canonical_transform,
    load_pika_pivot_translation,
)
from rigid_body.urdf_loader import load_urdf_kinematics
from se3_math import (
    as_finite_float,
    as_finite_vec,
    delta_se3_from_axis_angle,
    invert_se3,
    make_validated_se3 as make_se3,
    reject_booleans,
    rpy_to_rotmat,
    se3_error,
    validate_se3,
)
from verification.paths import URDF_PATH

DEFAULT_URDF = URDF_PATH
DEFAULT_SAMPLE_EPISODE = Path("/home/shawn/pika_datasets/bottle_transfer_3camera_1/episode3")


def _load_pose_json_se3(path: Path) -> np.ndarray:
    """读取松灵单帧位姿 JSON 并返回严格校验的 4×4 齐次矩阵 ``T_{W <- pika}``。"""
    d = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(d, dict):
        raise ValueError(f"Pose JSON {path} must be an object.")
    R_wp = rpy_to_rotmat(
        as_finite_float(d["roll"], "roll"),
        as_finite_float(d["pitch"], "pitch"),
        as_finite_float(d["yaw"], "yaw"),
    )
    t_wp = np.array(
        [
            as_finite_float(d["x"], "x"),
            as_finite_float(d["y"], "y"),
            as_finite_float(d["z"], "z"),
        ],
        dtype=np.float64,
    )
    return make_se3(R_wp, t_wp)


def verify_in_place_fingertip_rotation(
    T_B_robot_init: Any,
    side: str,
    *,
    axis_E: tuple[float, float, float] = (0.0, 0.0, 1.0),
    angle_deg: float = 90.0,
    n_steps: int = 90,
    reference: str = "pad_bbox_center",
    T_robot_E: Any | None = None,
    pos_tol_m: float = 1e-6,
    rot_tol_deg: float = 1e-6,
) -> dict[str, Any]:
    """对「指尖原地绕 ``axis_E`` 旋转 ``angle_deg``」做逐度圆弧轨迹与三组消融定量验证。"""
    valid_side = validate_side(side)
    if isinstance(n_steps, bool) or not isinstance(n_steps, int) or n_steps < 1:
        raise ValueError(f"n_steps must be a positive integer, got {n_steps!r}.")
    T_br0 = validate_se3(T_B_robot_init)
    T_re_true = (
        get_autolife_canonical_transform(valid_side, reference=reference)
        if T_robot_E is None
        else validate_se3(T_robot_E)
    )
    ax = as_finite_vec(axis_E, 3, "axis_E")
    ax_norm = float(np.linalg.norm(ax))
    if ax_norm < 1e-12:
        raise ValueError("axis_E must be non-zero.")
    ax_unit = ax / ax_norm
    total_deg = as_finite_float(angle_deg, "angle_deg")

    T_be0 = autolife_wrist_to_canonical(T_br0, valid_side, T_robot_E=T_re_true)
    p_e0 = T_be0[:3, 3]
    p_w0 = T_br0[:3, 3]
    u_B = T_be0[:3, :3] @ ax_unit

    t_in_E = T_re_true[:3, :3].T @ T_re_true[:3, 3]
    r_expected_m = float(np.linalg.norm(t_in_E - float(np.dot(t_in_E, ax_unit)) * ax_unit))
    axial_0 = float(np.dot(p_w0 - p_e0, u_B))

    T_re_naive = np.eye(4, dtype=np.float64)
    T_re_rot_only = make_se3(T_re_true[:3, :3], np.zeros(3, dtype=np.float64))
    T_re_no_ecc = make_se3(T_re_true[:3, :3], np.array([T_re_true[0, 3], 0.0, 0.0], dtype=np.float64))

    max_tip_pos_err_m = 0.0
    max_tip_rot_err_deg = 0.0
    max_radius_err_m = 0.0
    max_axial_drift_m = 0.0
    max_chord_err_m = 0.0

    angles = np.linspace(0.0, total_deg, n_steps + 1)
    for theta in angles:
        dT = delta_se3_from_axis_angle(ax_unit, float(theta))
        T_br_cmd = apply_canonical_delta_se3(T_br0, dT, T_re_true)
        T_be_actual = validate_se3(T_br_cmd @ T_re_true)
        T_be_expected = validate_se3(T_be0 @ dT)

        err = se3_error(T_be_actual, T_be_expected)
        max_tip_pos_err_m = max(max_tip_pos_err_m, err["pos_err_m"])
        max_tip_rot_err_deg = max(max_tip_rot_err_deg, err["rot_err_deg"])

        rel_w = T_br_cmd[:3, 3] - p_e0
        axial = float(np.dot(rel_w, u_B))
        radial = float(np.linalg.norm(rel_w - axial * u_B))
        chord = float(np.linalg.norm(T_br_cmd[:3, 3] - p_w0))
        chord_expected = 2.0 * r_expected_m * abs(math.sin(math.radians(float(theta)) / 2.0))

        max_radius_err_m = max(max_radius_err_m, abs(radial - r_expected_m))
        max_axial_drift_m = max(max_axial_drift_m, abs(axial - axial_0))
        max_chord_err_m = max(max_chord_err_m, abs(chord - chord_expected))

    dT_end = delta_se3_from_axis_angle(ax_unit, total_deg)
    T_be_target = validate_se3(T_be0 @ dT_end)
    T_br_aligned = apply_canonical_delta_se3(T_br0, dT_end, T_re_true)
    wrist_disp_m = float(np.linalg.norm(T_br_aligned[:3, 3] - p_w0))
    wrist_disp_expected_m = 2.0 * r_expected_m * abs(math.sin(math.radians(total_deg) / 2.0))

    def _eval_ablation(T_re_assumed: np.ndarray) -> dict[str, float]:
        T_br_bad = apply_canonical_delta_se3(T_br0, dT_end, T_re_assumed)
        T_be_phys = validate_se3(T_br_bad @ T_re_true)
        e = se3_error(T_be_phys, T_be_target)
        return {
            "fingertip_pos_err_mm": round(e["pos_err_mm"], 3),
            "fingertip_pos_err_m": e["pos_err_m"],
            "fingertip_rot_err_deg": round(e["rot_err_deg"], 4),
            "wrist_disp_mm": round(float(np.linalg.norm(T_br_bad[:3, 3] - p_w0)) * 1000.0, 3),
        }

    passed = (
        max_tip_pos_err_m < pos_tol_m
        and max_tip_rot_err_deg < rot_tol_deg
        and max_radius_err_m < 1e-10
        and max_axial_drift_m < 1e-10
        and max_chord_err_m < 1e-10
    )

    return {
        "side": valid_side,
        "axis_E": ax_unit.tolist(),
        "angle_deg": total_deg,
        "n_steps": n_steps,
        "status": "PASS" if passed else "FAIL",
        "max_fingertip_pos_err_m": max_tip_pos_err_m,
        "max_fingertip_pos_err_mm": max_tip_pos_err_m * 1000.0,
        "max_fingertip_rot_err_deg": max_tip_rot_err_deg,
        "wrist_arc_radius_mm": round(r_expected_m * 1000.0, 4),
        "max_wrist_arc_radius_err_m": max_radius_err_m,
        "max_wrist_axial_drift_m": max_axial_drift_m,
        "wrist_end_chord_mm": round(wrist_disp_m * 1000.0, 4),
        "wrist_end_chord_expected_mm": round(wrist_disp_expected_m * 1000.0, 4),
        "max_wrist_chord_err_m": max_chord_err_m,
        "ablations_at_end_angle": {
            "full_stage_2_3_aligned": _eval_ablation(T_re_true),
            "naive_unaligned_I4": _eval_ablation(T_re_naive),
            "rotation_only_no_translation": _eval_ablation(T_re_rot_only),
            "forward_x_only_no_lateral_eccentricity": _eval_ablation(T_re_no_ecc),
        },
    }


def verify_stage_2_3_alignment(
    *,
    urdf_path: Path = DEFAULT_URDF,
    reference: str = "pad_bbox_center",
    pika_pivot_left_json: Path | None = None,
    pika_pivot_right_json: Path | None = None,
    sample_episode_dir: Path | None = DEFAULT_SAMPLE_EPISODE,
) -> dict[str, Any]:
    """执行 Stage 2.3 全套数值与运动学闭环验收，生成可审计报告。"""
    urdf_path = Path(urdf_path).resolve()
    valid_ref = validate_gripper_ref(reference)

    s22_auto = compute_autolife_translation_offsets(urdf_path)
    const_max_diff_m = 0.0
    for side in ("left", "right"):
        for ref_name in VALID_GRIPPER_REFS:
            t_live = np.asarray(
                s22_auto["arms"][side]["references"][ref_name]["t_robot_from_canonical_m"],
                dtype=np.float64,
            )
            t_const = np.asarray(AUTOLIFE_CANONICAL_TRANSLATION_M[side][ref_name], dtype=np.float64)
            const_max_diff_m = max(const_max_diff_m, float(np.linalg.norm(t_live - t_const)))

    kin = load_urdf_kinematics(urdf_path)
    q_reach = {"Joint_Left_Elbow": 90.0, "Joint_Right_Elbow": -90.0}
    R_rand = rpy_to_rotmat(0.41, -0.63, 1.27)
    T_general = make_se3(R_rand, [0.55, -0.22, 1.08])

    arm_reports: dict[str, Any] = {}
    all_checks_ok = bool(s22_auto["onboard_sha256_all_matched"]) and (const_max_diff_m < 1e-9)

    for side in ("left", "right"):
        cap = side.capitalize()
        wrist_link = f"Link_{cap}_Wrist_Lower_to_Gripper"
        T_re = get_autolife_canonical_transform(side, reference=valid_ref)
        T_B_w_reach = kin.fk(wrist_link, q_reach, base_link="Link_Zero_Point")
        T_B_w_zero = kin.fk(wrist_link, base_link="Link_Zero_Point")

        yaw_reach = verify_in_place_fingertip_rotation(
            T_B_w_reach, side, axis_E=(0.0, 0.0, 1.0), angle_deg=90.0, n_steps=90, reference=valid_ref
        )
        pitch_reach = verify_in_place_fingertip_rotation(
            T_B_w_reach, side, axis_E=(0.0, 1.0, 0.0), angle_deg=90.0, n_steps=30, reference=valid_ref
        )
        roll_reach = verify_in_place_fingertip_rotation(
            T_B_w_reach, side, axis_E=(1.0, 0.0, 0.0), angle_deg=90.0, n_steps=30, reference=valid_ref
        )
        yaw_zero = verify_in_place_fingertip_rotation(
            T_B_w_zero, side, axis_E=(0.0, 0.0, 1.0), angle_deg=90.0, n_steps=30, reference=valid_ref
        )
        yaw_general = verify_in_place_fingertip_rotation(
            T_general, side, axis_E=(0.0, 0.0, 1.0), angle_deg=90.0, n_steps=30, reference=valid_ref
        )

        dT_1 = delta_se3_from_axis_angle((0.3, -0.5, 0.8), 37.5, (0.045, -0.028, 0.019))
        dT_2 = delta_se3_from_axis_angle((-0.7, 0.2, 0.6), -52.0, (-0.015, 0.032, -0.024))
        T_step1 = apply_canonical_delta_to_autolife_wrist(T_B_w_reach, dT_1, side, reference=valid_ref)
        T_step12 = apply_canonical_delta_to_autolife_wrist(T_step1, dT_2, side, reference=valid_ref)
        T_direct = apply_canonical_delta_to_autolife_wrist(
            T_B_w_reach, validate_se3(dT_1 @ dT_2), side, reference=valid_ref
        )
        comp_err = se3_error(T_step12, T_direct)

        T_roundtrip = apply_canonical_delta_to_autolife_wrist(T_step1, invert_se3(dT_1), side, reference=valid_ref)
        inv_err = se3_error(T_roundtrip, T_B_w_reach)

        T_be_cmd = autolife_wrist_to_canonical(T_step1, side, reference=valid_ref)
        T_be_exp = validate_se3(autolife_wrist_to_canonical(T_B_w_reach, side, reference=valid_ref) @ dT_1)
        gen_6dof_err = se3_error(T_be_cmd, T_be_exp)

        pika_json = pika_pivot_left_json if side == "left" else pika_pivot_right_json
        if pika_json is not None:
            t_pika, pika_meta = load_pika_pivot_translation(pika_json, side, reference=valid_ref)
            T_pe = make_se3(get_pika_canonical_rotation(side), t_pika)
        else:
            T_pe = get_pika_canonical_transform(side, reference=valid_ref)
            pika_meta = {
                "source": "nominal_zero_pending_pivot",
                "status": "PENDING_PIVOT_CAPTURE",
                "reference": valid_ref,
                "note": "驱动已内置 (+172, 0, -76) mm；实机 Pivot 采集完成后传入 --pika-pivot-{left,right} 无缝热替换。",
            }

        sub_ok = (
            all(c["status"] == "PASS" for c in (yaw_reach, pitch_reach, roll_reach, yaw_zero, yaw_general))
            and comp_err["pos_err_m"] < 1e-12
            and comp_err["rot_err_deg"] < 1e-10
            and inv_err["pos_err_m"] < 1e-12
            and inv_err["rot_err_deg"] < 1e-10
            and gen_6dof_err["pos_err_m"] < 1e-12
            and gen_6dof_err["rot_err_deg"] < 1e-10
        )
        all_checks_ok = all_checks_ok and sub_ok

        arm_reports[side] = {
            "status": "PASS" if sub_ok else "FAIL",
            "wrist_link": wrist_link,
            "T_robot_from_canonical": T_re.tolist(),
            "T_pika_from_canonical": T_pe.tolist(),
            "pika_translation_meta": pika_meta,
            "in_place_90deg_yaw_reach": yaw_reach,
            "in_place_90deg_pitch_reach": pitch_reach,
            "in_place_90deg_roll_reach": roll_reach,
            "in_place_90deg_yaw_q_zero": yaw_zero,
            "in_place_90deg_yaw_arbitrary_3d_base": yaw_general,
            "group_laws": {
                "general_6dof_tcp_pos_err_m": gen_6dof_err["pos_err_m"],
                "general_6dof_tcp_rot_err_deg": gen_6dof_err["rot_err_deg"],
                "composition_pos_err_m": comp_err["pos_err_m"],
                "composition_rot_err_deg": comp_err["rot_err_deg"],
                "inverse_roundtrip_pos_err_m": inv_err["pos_err_m"],
                "inverse_roundtrip_rot_err_deg": inv_err["rot_err_deg"],
            },
        }

    cross_embodiment: dict[str, Any] = {"status": "SKIPPED"}
    if sample_episode_dir is not None and Path(sample_episode_dir).is_dir():
        ep_dir = Path(sample_episode_dir).resolve()
        side_results: dict[str, Any] = {}
        cross_ok = True
        for side, pkey in (("left", "pika_l"), ("right", "pika_r")):
            pose_files = sorted((ep_dir / "localization" / "pose" / pkey).glob("*.json"))
            if len(pose_files) < 20:
                cross_ok = False
                side_results[side] = {"status": "FAIL", "reason": "insufficient_pose_files"}
                continue
            sample_indices = np.linspace(0, len(pose_files) - 1, 11, dtype=int)
            max_pos_active = 0.0
            max_rot_active = 0.0
            max_pos_syn = 0.0
            max_rot_syn = 0.0
            T_pe_active = np.asarray(arm_reports[side]["T_pika_from_canonical"], dtype=np.float64)
            T_pe_syn = get_pika_canonical_transform(
                side, reference=valid_ref, t_override_m=[0.020, -0.015, 0.010]
            )
            wrist_link = f"Link_{side.capitalize()}_Wrist_Lower_to_Gripper"
            T_br_start = kin.fk(wrist_link, q_reach, base_link="Link_Zero_Point")

            for idx_a, idx_b in zip(sample_indices[:-1], sample_indices[1:]):
                T_wp_a = _load_pose_json_se3(pose_files[int(idx_a)])
                T_wp_b = _load_pose_json_se3(pose_files[int(idx_b)])
                for T_pe_use, is_syn in ((T_pe_active, False), (T_pe_syn, True)):
                    T_we_a = pika_pose_to_canonical(T_wp_a, side, T_pika_E=T_pe_use)
                    T_we_b = pika_pose_to_canonical(T_wp_b, side, T_pika_E=T_pe_use)
                    dT_E = validate_se3(invert_se3(T_we_a) @ T_we_b)
                    T_br_cmd = apply_canonical_delta_to_autolife_wrist(T_br_start, dT_E, side, reference=valid_ref)
                    T_be_0 = autolife_wrist_to_canonical(T_br_start, side, reference=valid_ref)
                    T_be_1 = autolife_wrist_to_canonical(T_br_cmd, side, reference=valid_ref)
                    dT_auto_actual = validate_se3(invert_se3(T_be_0) @ T_be_1)
                    err = se3_error(dT_auto_actual, dT_E)
                    if is_syn:
                        max_pos_syn = max(max_pos_syn, err["pos_err_m"])
                        max_rot_syn = max(max_rot_syn, err["rot_err_deg"])
                    else:
                        max_pos_active = max(max_pos_active, err["pos_err_m"])
                        max_rot_active = max(max_rot_active, err["rot_err_deg"])

            s_ok = max(max_pos_active, max_pos_syn) < 1e-12 and max(max_rot_active, max_rot_syn) < 1e-10
            cross_ok = cross_ok and s_ok
            side_results[side] = {
                "status": "PASS" if s_ok else "FAIL",
                "n_transitions": len(sample_indices) - 1,
                "active_pika_source": arm_reports[side]["pika_translation_meta"]["source"],
                "active_t_pika_from_canonical_m": T_pe_active[:3, 3].tolist(),
                "active_t_pika_max_pos_err_m": max_pos_active,
                "active_t_pika_max_rot_err_deg": max_rot_active,
                "nonzero_t_pika_20_-15_10mm_max_pos_err_m": max_pos_syn,
                "nonzero_t_pika_20_-15_10mm_max_rot_err_deg": max_rot_syn,
            }
        all_checks_ok = all_checks_ok and cross_ok
        cross_embodiment = {
            "status": "PASS" if cross_ok else "FAIL",
            "episode_dir": str(ep_dir),
            "arms": side_results,
        }

    return {
        "stage": "2.3",
        "overall_status": "PASS" if all_checks_ok else "FAIL",
        "reference": valid_ref,
        "urdf_path": str(urdf_path),
        "onboard_sha256_all_matched": bool(s22_auto["onboard_sha256_all_matched"]),
        "constant_vs_live_urdf_max_diff_m": const_max_diff_m,
        "fixed_tcp_opening_note": {
            "neutral_reference": valid_ref,
            "autolife_4bar_retraction_at_45mm_mm": s22_auto["arms"]["right"]["mid_45mm_x_retraction_vs_closed_mm"],
            "autolife_4bar_retraction_at_90mm_mm": s22_auto["arms"]["right"]["open_90mm_state"]["x_retraction_vs_closed_mm"],
            "pika_linear_rail_retraction_mm": 0.0,
        },
        "arms": arm_reports,
        "cross_embodiment_real_trajectory": cross_embodiment,
    }


__all__ = [
    "AUTOLIFE_CANONICAL_TRANSLATION_M",
    "ArmSide",
    "DEFAULT_SAMPLE_EPISODE",
    "DEFAULT_URDF",
    "GripperRef",
    "VALID_GRIPPER_REFS",
    "_load_pose_json_se3",
    "apply_canonical_delta_se3",
    "apply_canonical_delta_to_autolife_wrist",
    "autolife_wrist_to_canonical",
    "canonical_pose_to_pika",
    "canonical_to_autolife_wrist",
    "delta_se3_from_axis_angle",
    "get_autolife_canonical_transform",
    "get_pika_canonical_transform",
    "invert_se3",
    "load_pika_pivot_translation",
    "make_se3",
    "pika_pose_to_canonical",
    "reject_booleans",
    "se3_error",
    "validate_gripper_ref",
    "validate_se3",
    "verify_in_place_fingertip_rotation",
    "verify_stage_2_3_alignment",
]
