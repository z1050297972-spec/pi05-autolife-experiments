#!/usr/bin/env python3
"""Stage 2.3: 规范指尖系 E* 组装、SE(3) 相似变换与绕指尖原地旋转闭环验证。

本模块将 Stage 2.1（末端三轴朝向旋转对齐 R）与 Stage 2.2（末端刚体杠杆臂平移对齐 t）
正式组装为松灵 Pika 与 AutoLife 310 双端 4x4 齐次外参矩阵 T_{pika <- E*} / T_{robot <- E*}，
并实现推理侧「进 E* -> 叠局部增量 Delta_T -> 退回手腕系」的 SE(3) 相似变换：

    T_{B <- robot}^{cmd} = T_{B <- robot}(t) @ T_{robot <- E*} @ Delta_T @ inv(T_{robot <- E*})

核心符号约定（与数据处理方法.md 及 Stage 2.1/2.2 严格一致）：
- T_{A <- B} 表示坐标系 B 在参考系 A 下的 4x4 齐次变换矩阵，满足链式消元：
      T_{A <- B} @ T_{B <- C} = T_{A <- C}
- 规范夹爪系 E*（Canonical TCP，右手定则）：
      原点：两指闭合时的中性接触面中心（pad_bbox_center，距指尖最前端 12.50 mm）
      +X（红）：夹爪正前方；+Y（绿）：沿两指开合连线向左；+Z（蓝）：夹爪正上方
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
from typing import Any

import numpy as np

if __package__ in (None, ""):  # 以脚本直接运行时，将实验根目录加入导入路径
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from common.autolife import AUTOLIFE_CANONICAL_TRANSLATION_M
from common.contract import VALID_GRIPPER_REFS, GripperRef
from common.geometry import reject_booleans
from common.paths import artifacts_dir
from stage_2 import orientation as s21
from stage_2 import translation as s22
from stage_2.se3_transforms import (
    ArmSide,
    _parse_finite_scalar,
    _parse_vec3,
    apply_canonical_delta_se3,
    apply_canonical_delta_to_autolife_wrist,
    autolife_wrist_to_canonical,
    canonical_pose_to_pika,
    canonical_to_autolife_wrist,
    delta_se3_from_axis_angle,
    get_autolife_canonical_transform,
    get_pika_canonical_transform,
    invert_se3,
    load_pika_pivot_translation,
    make_se3,
    pika_pose_to_canonical,
    se3_error,
    validate_gripper_ref,
    validate_se3,
)
from stage_2.se3_viz import (
    _build_closed_gripper_mesh_in_wrist,
    generate_stage_2_3_arc_svg,
    generate_stage_2_3_rerun,
)

ARTIFACTS_DIR = artifacts_dir("stage_2")
DEFAULT_URDF = s22.DEFAULT_URDF
DEFAULT_STAGE_2_3_DIR = Path(__file__).resolve().parent
DEFAULT_SAMPLE_EPISODE = Path("/home/shawn/pika_datasets/bottle_transfer_3camera_1/episode3")


# ---------------------------------------------------------------------------
# 绕指尖旋转数值验证 + 消融对照 + 群结构/跨本体验证
# ---------------------------------------------------------------------------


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
    """对「指尖原地绕 axis_E 旋转 angle_deg」做逐度圆弧轨迹与三组消融定量验证。

    验收标准（数据处理方法.md Stage 2）：
      - 完整 SE(3) 对齐后：目标指尖位置误差 < 1e-6 m（且旋转轴/角度精确吻合），
        同时目标手腕严格沿半径 r_perp = ||(I - u u^T) t_in_E|| 的圆弧平滑移动；
      - 消融对照：完整展示 (1) 完全不对齐 I_4、(2) 仅旋转不加平移 t=0、
        (3) 仅前向平移漏掉 -30.35 mm 侧偏 时指尖被甩偏的真实物理误差。
    """
    valid_side = s21.validate_side(side)
    if isinstance(n_steps, bool) or not isinstance(n_steps, int) or n_steps < 1:
        raise ValueError(f"n_steps must be a positive integer, got {n_steps!r}.")
    T_br0 = validate_se3(T_B_robot_init)
    T_re_true = (
        get_autolife_canonical_transform(valid_side, reference=reference)
        if T_robot_E is None
        else validate_se3(T_robot_E)
    )
    ax = _parse_vec3(axis_E, "axis_E")
    ax_norm = float(np.linalg.norm(ax))
    if ax_norm < 1e-12:
        raise ValueError("axis_E must be non-zero.")
    ax_unit = ax / ax_norm
    total_deg = _parse_finite_scalar(angle_deg, "angle_deg")

    T_be0 = autolife_wrist_to_canonical(T_br0, valid_side, T_robot_E=T_re_true)
    p_e0 = T_be0[:3, 3]
    p_w0 = T_br0[:3, 3]
    u_B = T_be0[:3, :3] @ ax_unit  # 旋转轴在基座系 B 下的单位方向

    # 解析圆弧半径：杠杆臂在 E* 下的向量 t_in_E = R_re^T @ t_re，在垂直旋转轴平面上的投影长度
    t_in_E = T_re_true[:3, :3].T @ T_re_true[:3, 3]
    r_expected_m = float(np.linalg.norm(t_in_E - float(np.dot(t_in_E, ax_unit)) * ax_unit))
    axial_0 = float(np.dot(p_w0 - p_e0, u_B))

    # 消融基准所使用的“错误”外参矩阵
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

        # 检查手腕是否严格走在绕指尖轴线的平面圆弧上
        rel_w = T_br_cmd[:3, 3] - p_e0
        axial = float(np.dot(rel_w, u_B))
        radial = float(np.linalg.norm(rel_w - axial * u_B))
        chord = float(np.linalg.norm(T_br_cmd[:3, 3] - p_w0))
        chord_expected = 2.0 * r_expected_m * abs(math.sin(math.radians(float(theta)) / 2.0))

        max_radius_err_m = max(max_radius_err_m, abs(radial - r_expected_m))
        max_axial_drift_m = max(max_axial_drift_m, abs(axial - axial_0))
        max_chord_err_m = max(max_chord_err_m, abs(chord - chord_expected))

    # 终点角度 total_deg 的完整结果与三组消融真值误差（均用真实物理 T_re_true 求真实指尖落点）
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


def _load_pose_json_se3(path: Path) -> np.ndarray:
    d = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(d, dict):
        raise ValueError(f"Pose JSON {path} must be an object.")
    R_wp = s21.rpy_to_rotmat(
        _parse_finite_scalar(d["roll"], "roll"),
        _parse_finite_scalar(d["pitch"], "pitch"),
        _parse_finite_scalar(d["yaw"], "yaw"),
    )
    t_wp = np.array(
        [
            _parse_finite_scalar(d["x"], "x"),
            _parse_finite_scalar(d["y"], "y"),
            _parse_finite_scalar(d["z"], "z"),
        ],
        dtype=np.float64,
    )
    return make_se3(R_wp, t_wp)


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

    # 1. 与 Stage 2.2 URDF+STL 实时重算做 < 1e-9 m 常量一致性校验 + 实机 SHA-256 核验
    s22_auto = s22.compute_autolife_translation_offsets(urdf_path)
    const_max_diff_m = 0.0
    for side in ("left", "right"):
        for ref_name in VALID_GRIPPER_REFS:
            t_live = np.asarray(
                s22_auto["arms"][side]["references"][ref_name]["t_robot_from_canonical_m"],
                dtype=np.float64,
            )
            t_const = np.asarray(AUTOLIFE_CANONICAL_TRANSLATION_M[side][ref_name], dtype=np.float64)
            const_max_diff_m = max(const_max_diff_m, float(np.linalg.norm(t_live - t_const)))

    kin = s21.load_urdf_kinematics(urdf_path)
    q_reach = {"Joint_Left_Elbow": 90.0, "Joint_Right_Elbow": -90.0}
    R_rand = s21.rpy_to_rotmat(0.41, -0.63, 1.27)
    T_general = make_se3(R_rand, [0.55, -0.22, 1.08])

    # 2. 双臂多姿态、三正交轴 90° 原地绕指尖旋转测试（< 1e-6 m 门禁）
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

        # 3. 一般 6DoF 局部增量 + 群复合律 + 可逆往返律校验
        dT_1 = delta_se3_from_axis_angle((0.3, -0.5, 0.8), 37.5, (0.045, -0.028, 0.019))
        dT_2 = delta_se3_from_axis_angle((-0.7, 0.2, 0.6), -52.0, (-0.015, 0.032, -0.024))
        T_step1 = apply_canonical_delta_to_autolife_wrist(T_B_w_reach, dT_1, side, reference=valid_ref)
        T_step12 = apply_canonical_delta_to_autolife_wrist(T_step1, dT_2, side, reference=valid_ref)
        T_direct = apply_canonical_delta_to_autolife_wrist(
            T_B_w_reach, validate_se3(dT_1 @ dT_2), side, reference=valid_ref
        )
        comp_err = se3_error(T_step12, T_direct)

        T_roundtrip = apply_canonical_delta_to_autolife_wrist(
            T_step1, invert_se3(dT_1), side, reference=valid_ref
        )
        inv_err = se3_error(T_roundtrip, T_B_w_reach)

        T_be_cmd = autolife_wrist_to_canonical(T_step1, side, reference=valid_ref)
        T_be_exp = validate_se3(autolife_wrist_to_canonical(T_B_w_reach, side, reference=valid_ref) @ dT_1)
        gen_6dof_err = se3_error(T_be_cmd, T_be_exp)

        # Pika 侧组装状态（支持接入实机 Pivot 标定 JSON，强制校验与 reference 一致；未标定时标称零平移并明示状态）
        pika_json = pika_pivot_left_json if side == "left" else pika_pivot_right_json
        if pika_json is not None:
            t_pika, pika_meta = load_pika_pivot_translation(pika_json, side, reference=valid_ref)
            T_pe = make_se3(s21.get_pika_canonical_rotation(side), t_pika)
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

    # 4. 真实 Pika 轨迹片段 -> E* 增量 -> AutoLife 相似变换跨本体等价性验证（可选样本）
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
            # 使用该手实际解析出的 T_{pika<-E*}（已含外部传入的 Pivot 标定，若未传则为标称零）并额外叠加非零合成杠杆臂做双验证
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
                    T_br_cmd = apply_canonical_delta_to_autolife_wrist(
                        T_br_start, dT_E, side, reference=valid_ref
                    )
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


def main() -> int:
    parser = argparse.ArgumentParser(description="Stage 2.3: SE(3) canonical TCP alignment & 90-deg arc verification")
    parser.add_argument("--urdf", type=Path, default=DEFAULT_URDF)
    parser.add_argument("--reference", choices=VALID_GRIPPER_REFS, default="pad_bbox_center")
    parser.add_argument("--pika-pivot-left", type=Path, default=None)
    parser.add_argument("--pika-pivot-right", type=Path, default=None)
    parser.add_argument("--sample-episode", type=Path, default=DEFAULT_SAMPLE_EPISODE)
    parser.add_argument("--out-report", type=Path, default=ARTIFACTS_DIR / "stage_2_3_report.json")
    parser.add_argument("--out-rrd", type=Path, default=ARTIFACTS_DIR / "stage_2_3_verify.rrd")
    parser.add_argument("--out-svg", type=Path, default=ARTIFACTS_DIR / "images" / "stage_2_3_se3_arc_proof.svg")
    parser.add_argument("--skip-rerun", action="store_true")
    args = parser.parse_args()

    ep_dir = args.sample_episode if (args.sample_episode and args.sample_episode.is_dir()) else None
    report = verify_stage_2_3_alignment(
        urdf_path=args.urdf,
        reference=args.reference,
        pika_pivot_left_json=args.pika_pivot_left,
        pika_pivot_right_json=args.pika_pivot_right,
        sample_episode_dir=ep_dir,
    )

    if not args.skip_rerun:
        rrd_info = generate_stage_2_3_rerun(args.out_rrd, urdf_path=args.urdf, reference=args.reference)
        report["rerun_artifact"] = rrd_info

    svg_path = generate_stage_2_3_arc_svg(args.out_svg, report, urdf_path=args.urdf, reference=args.reference)
    report["arc_diagram_svg"] = str(svg_path)

    args.out_report.parent.mkdir(parents=True, exist_ok=True)
    args.out_report.write_text(
        json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )

    print(f"[Stage 2.3] overall_status={report['overall_status']} | ref={report['reference']}")
    print(f"  const_vs_live_urdf_max_diff = {report['constant_vs_live_urdf_max_diff_m']:.3e} m")
    for side in ("left", "right"):
        yr = report["arms"][side]["in_place_90deg_yaw_reach"]
        ab = yr["ablations_at_end_angle"]
        print(
            f"  [{side:5s}] 90deg yaw tip_err={yr['max_fingertip_pos_err_m']:.3e} m "
            f"| wrist_arc_R={yr['wrist_arc_radius_mm']:.2f} mm, chord={yr['wrist_end_chord_mm']:.2f} mm "
            f"| ablations: naive={ab['naive_unaligned_I4']['fingertip_pos_err_mm']:.1f}mm/{ab['naive_unaligned_I4']['fingertip_rot_err_deg']:.1f}deg, "
            f"rot_only={ab['rotation_only_no_translation']['fingertip_pos_err_mm']:.1f}mm, "
            f"no_ecc={ab['forward_x_only_no_lateral_eccentricity']['fingertip_pos_err_mm']:.1f}mm"
        )
    if "rerun_artifact" in report:
        print(f"  RRD saved: {report['rerun_artifact']['rrd_path']} ({report['rerun_artifact']['size_mb']} MB)")
    print(f"  Report saved: {args.out_report}")
    return 0 if report["overall_status"] == "PASS" else 1


__all__ = [
    "ARTIFACTS_DIR",
    "AUTOLIFE_CANONICAL_TRANSLATION_M",
    "ArmSide",
    "DEFAULT_SAMPLE_EPISODE",
    "DEFAULT_STAGE_2_3_DIR",
    "DEFAULT_URDF",
    "GripperRef",
    "VALID_GRIPPER_REFS",
    "apply_canonical_delta_se3",
    "apply_canonical_delta_to_autolife_wrist",
    "artifacts_dir",
    "autolife_wrist_to_canonical",
    "canonical_pose_to_pika",
    "canonical_to_autolife_wrist",
    "delta_se3_from_axis_angle",
    "generate_stage_2_3_arc_svg",
    "generate_stage_2_3_rerun",
    "get_autolife_canonical_transform",
    "get_pika_canonical_transform",
    "invert_se3",
    "load_pika_pivot_translation",
    "main",
    "make_se3",
    "pika_pose_to_canonical",
    "reject_booleans",
    "s21",
    "s22",
    "se3_error",
    "validate_gripper_ref",
    "validate_se3",
    "verify_in_place_fingertip_rotation",
    "verify_stage_2_3_alignment",
]

if __name__ == "__main__":
    raise SystemExit(main())
