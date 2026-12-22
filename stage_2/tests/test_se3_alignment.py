#!/usr/bin/env python3
"""Stage 2.3 单元测试：SE(3) 原语、双端外参契约、绕指尖原地旋转 (<1e-6 m) 与消融对照。"""

from __future__ import annotations

import json
import math
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
import pytest

STAGE_2_DIR = Path(__file__).resolve().parents[1]

from stage_2 import orientation as s21
from stage_2 import translation as s22
from stage_2 import se3_alignment as s23
from stage_2.gripper_geometry import _eval_autolife_gripper_at_angle
from stage_2.se3_viz import _build_closed_gripper_mesh_in_wrist


def test_se3_primitives_and_boundary_rejections() -> None:
    R = s21.rpy_to_rotmat(0.3, -0.5, 1.1)
    t = np.array([0.12, -0.34, 0.56])
    T = s23.make_se3(R, t)
    T_inv = s23.invert_se3(T)
    assert np.allclose(T @ T_inv, np.eye(4), atol=1e-14)
    assert np.allclose(T_inv @ T, np.eye(4), atol=1e-14)
    err = s23.se3_error(T, T)
    assert err["pos_err_m"] == 0.0 and err["rot_err_deg"] == 0.0

    # 拒绝布尔、NaN/Inf、反射矩阵、错误底行
    with pytest.raises(ValueError):
        s23.make_se3(np.eye(3), [True, 0.0, 0.0])
    with pytest.raises(ValueError):
        s23.make_se3(np.eye(3, dtype=bool), [0.0, 0.0, 0.0])
    with pytest.raises(ValueError):
        s23.make_se3(np.eye(3), [float("nan"), 0.0, 0.0])
    with pytest.raises(ValueError):
        s23.make_se3(np.diag([1.0, 1.0, -1.0]), [0.0, 0.0, 0.0])
    bad_bottom = T.copy()
    bad_bottom[3, 0] = 0.01
    with pytest.raises(ValueError):
        s23.validate_se3(bad_bottom)
    with pytest.raises(ValueError):
        s23.validate_se3(np.eye(4, dtype=bool))
    with pytest.raises(ValueError):
        s23.delta_se3_from_axis_angle([0.0, 0.0, 1.0], float("inf"))
    with pytest.raises(ValueError):
        s23.delta_se3_from_axis_angle([0.0, 0.0, 1.0], True)  # type: ignore[arg-type]


def test_autolife_constants_match_live_urdf_subnanometer() -> None:
    live = s22.compute_autolife_translation_offsets(s23.DEFAULT_URDF)
    assert live["onboard_sha256_all_matched"] is True
    for side in ("left", "right"):
        for ref in s23.VALID_GRIPPER_REFS:
            T_const = s23.get_autolife_canonical_transform(side, reference=ref)
            t_live = np.asarray(live["arms"][side]["references"][ref]["t_robot_from_canonical_m"])
            assert np.linalg.norm(T_const[:3, 3] - t_live) < 1e-9
            assert np.allclose(T_const[:3, :3], s21.R_AUTOLIFE_FROM_CANONICAL, atol=1e-15)

    with pytest.raises(ValueError):
        s23.get_autolife_canonical_transform("middle")
    with pytest.raises(ValueError):
        s23.get_autolife_canonical_transform("left", reference="unknown_ref")


def test_in_place_90deg_rotation_and_ablations_all_axes_and_poses() -> None:
    kin = s21.load_urdf_kinematics(s23.DEFAULT_URDF)
    q_reach = {"Joint_Left_Elbow": 90.0, "Joint_Right_Elbow": -90.0}
    T_arb = s23.make_se3(s21.rpy_to_rotmat(-0.7, 0.45, 2.1), [0.38, -0.19, 1.15])

    for side in ("left", "right"):
        wrist_link = f"Link_{side.capitalize()}_Wrist_Lower_to_Gripper"
        T_reach = kin.fk(wrist_link, q_reach, base_link="Link_Zero_Point")
        T_zero = kin.fk(wrist_link, base_link="Link_Zero_Point")

        # Z(+90°) 绕指尖原地偏航：完整对齐 < 1e-6 m，且三组消融精确吻合解析误差
        for T_start in (T_reach, T_zero, T_arb):
            res_z = s23.verify_in_place_fingertip_rotation(
                T_start, side, axis_E=(0.0, 0.0, 1.0), angle_deg=90.0, n_steps=45
            )
            assert res_z["status"] == "PASS"
            assert res_z["max_fingertip_pos_err_m"] < 1e-6
            assert res_z["max_fingertip_rot_err_deg"] < 1e-9
            assert res_z["max_wrist_arc_radius_err_m"] < 1e-12
            assert res_z["max_wrist_axial_drift_m"] < 1e-12
            assert res_z["max_wrist_chord_err_m"] < 1e-12
            assert math.isclose(res_z["wrist_arc_radius_mm"], 231.08, abs_tol=0.05)
            assert math.isclose(res_z["wrist_end_chord_mm"], 326.79, abs_tol=0.05)

            ab = res_z["ablations_at_end_angle"]
            assert ab["full_stage_2_3_aligned"]["fingertip_pos_err_m"] < 1e-12
            # 不做 Rx(+90°) 对齐时绕 +Z_wrist 实为绕 +Y_E* 俯仰 90°；SO(3) 中两正交轴 90° 旋转的测地夹角恒为 arccos(-1/2)=120°
            assert math.isclose(ab["naive_unaligned_I4"]["fingertip_rot_err_deg"], 120.0, abs_tol=1e-4)
            assert math.isclose(ab["naive_unaligned_I4"]["fingertip_pos_err_mm"], 323.97, abs_tol=0.05)
            assert math.isclose(ab["rotation_only_no_translation"]["fingertip_pos_err_mm"], 326.79, abs_tol=0.05)
            assert math.isclose(ab["rotation_only_no_translation"]["fingertip_rot_err_deg"], 0.0, abs_tol=1e-6)
            assert math.isclose(
                ab["forward_x_only_no_lateral_eccentricity"]["fingertip_pos_err_mm"], 42.92, abs_tol=0.05
            )

        # Y(+90°) 俯仰与 X(+90°) 滚转同样 < 1e-6 m
        for axis in ((0.0, 1.0, 0.0), (1.0, 0.0, 0.0)):
            res_ax = s23.verify_in_place_fingertip_rotation(
                T_reach, side, axis_E=axis, angle_deg=90.0, n_steps=18
            )
            assert res_ax["status"] == "PASS"
            assert res_ax["max_fingertip_pos_err_m"] < 1e-6
            assert res_ax["max_wrist_arc_radius_err_m"] < 1e-12

    # n_steps 边界拒绝
    with pytest.raises(ValueError):
        s23.verify_in_place_fingertip_rotation(T_arb, "left", n_steps=0)
    with pytest.raises(ValueError):
        s23.verify_in_place_fingertip_rotation(T_arb, "left", n_steps=True)  # type: ignore[arg-type]


def test_group_laws_and_cross_embodiment_invariance() -> None:
    T_B_robot = s23.make_se3(s21.rpy_to_rotmat(0.6, -0.3, -1.4), [0.42, 0.15, 0.98])
    T_W_pika_0 = s23.make_se3(s21.rpy_to_rotmat(-0.2, 0.5, 0.9), [0.1, 0.2, 0.3])
    T_pe = s23.get_pika_canonical_transform("right", t_override_m=[0.018, -0.012, 0.007])

    dT_1 = s23.delta_se3_from_axis_angle((0.4, -0.6, 0.7), 41.0, (0.03, -0.02, 0.015))
    dT_2 = s23.delta_se3_from_axis_angle((-0.2, 0.8, 0.5), -63.0, (-0.01, 0.025, -0.02))

    # Pika 往返可逆
    T_W_E0 = s23.pika_pose_to_canonical(T_W_pika_0, "right", T_pika_E=T_pe)
    assert s23.se3_error(s23.canonical_pose_to_pika(T_W_E0, "right", T_pika_E=T_pe), T_W_pika_0)["pos_err_m"] < 1e-14

    # AutoLife 往返可逆 + 群复合律
    T_B_E0 = s23.autolife_wrist_to_canonical(T_B_robot, "right")
    assert s23.se3_error(s23.canonical_to_autolife_wrist(T_B_E0, "right"), T_B_robot)["pos_err_m"] < 1e-14

    T1 = s23.apply_canonical_delta_to_autolife_wrist(T_B_robot, dT_1, "right")
    T12 = s23.apply_canonical_delta_to_autolife_wrist(T1, dT_2, "right")
    T_direct = s23.apply_canonical_delta_to_autolife_wrist(T_B_robot, dT_1 @ dT_2, "right")
    assert s23.se3_error(T12, T_direct)["pos_err_m"] < 1e-13
    assert s23.se3_error(T12, T_direct)["rot_err_deg"] < 1e-11

    # 跨本体等价：Pika 在任意 W 中走 dT_1 -> AutoLife 在任意 B 中执行 -> AutoLife E* 增量与 dT_1 完全等价
    T_W_E1 = T_W_E0 @ dT_1
    T_W_pika_1 = s23.canonical_pose_to_pika(T_W_E1, "right", T_pika_E=T_pe)
    dT_from_pika = s23.invert_se3(s23.pika_pose_to_canonical(T_W_pika_0, "right", T_pika_E=T_pe)) @ (
        s23.pika_pose_to_canonical(T_W_pika_1, "right", T_pika_E=T_pe)
    )
    T_B_robot_cmd = s23.apply_canonical_delta_to_autolife_wrist(T_B_robot, dT_from_pika, "right")
    dT_auto = s23.invert_se3(T_B_E0) @ s23.autolife_wrist_to_canonical(T_B_robot_cmd, "right")
    err = s23.se3_error(dT_auto, dT_1)
    assert err["pos_err_m"] < 1e-13 and err["rot_err_deg"] < 1e-11


def test_pika_pivot_json_loader_contract(tmp_path: Path) -> None:
    # 1. pivot_calibration.py 真实单手产出 schema（distal_tip 触点 -> pad_bbox_center 需回退 +12.5 mm）
    good_left = tmp_path / "left_pass.json"
    good_left.write_text(
        json.dumps(
            {
                "side": "left",
                "status": "PASS",
                "pivot_point_name": "distal_tip",
                "tip_to_canonical_setback_m": 0.0125,
                "t_pika_from_pivot_point_m": [0.0275, -0.004, 0.002],
                "t_pika_from_canonical_m": [0.015, -0.004, 0.002],
                "residuals_mm": {"rms": 0.42},
            }
        ),
        encoding="utf-8",
    )
    T_pe = s23.get_pika_canonical_transform("left", reference="pad_bbox_center", pivot_calibration_json=good_left)
    assert np.allclose(T_pe[:3, 3], [0.015, -0.004, 0.002], atol=1e-15)
    assert np.allclose(T_pe[:3, :3], np.eye(3), atol=1e-15)

    # 参考点错配必须拒绝（按 pad_bbox_center 标定的文件不能静默给 distal_tip 或 pad_area_centroid 用）
    with pytest.raises(ValueError, match="reference mismatch"):
        s23.get_pika_canonical_transform("left", reference="distal_tip", pivot_calibration_json=good_left)
    with pytest.raises(ValueError, match="reference mismatch"):
        s23.get_pika_canonical_transform("left", reference="pad_area_centroid", pivot_calibration_json=good_left)

    # 左右手串用必须拒绝
    with pytest.raises(ValueError, match="side="):
        s23.get_pika_canonical_transform("right", pivot_calibration_json=good_left)

    # 同时传 pivot_calibration_json 与 t_override_m 必须拒绝
    with pytest.raises(ValueError):
        s23.get_pika_canonical_transform("left", pivot_calibration_json=good_left, t_override_m=[0.0, 0.0, 0.0])

    # FAIL / WARN(默认) / PENDING / 缺基准字段 / 布尔坐标必须拒绝
    for bad_name, payload in [
        (
            "fail.json",
            {
                "side": "left",
                "status": "FAIL",
                "pivot_point_name": "distal_tip",
                "tip_to_canonical_setback_m": 0.0125,
                "t_pika_from_canonical_m": [0.0, 0.0, 0.0],
            },
        ),
        (
            "warn.json",
            {
                "side": "left",
                "status": "WARN",
                "pivot_point_name": "distal_tip",
                "tip_to_canonical_setback_m": 0.0125,
                "t_pika_from_canonical_m": [0.0, 0.0, 0.0],
            },
        ),
        (
            "missing_ref.json",
            {"side": "left", "status": "PASS", "t_pika_from_canonical_m": [0.0, 0.0, 0.0]},
        ),
        (
            "bool.json",
            {
                "side": "left",
                "status": "PASS",
                "pivot_point_name": "distal_tip",
                "tip_to_canonical_setback_m": 0.0125,
                "t_pika_from_canonical_m": [False, 0.0, 0.0],
            },
        ),
        (
            "pending_combined.json",
            {"pika_pivot_calibration": {"left": {"status": "PENDING_PIVOT_CAPTURE"}}},
        ),
    ]:
        p = tmp_path / bad_name
        p.write_text(json.dumps(payload), encoding="utf-8")
        with pytest.raises(ValueError):
            s23.get_pika_canonical_transform("left", pivot_calibration_json=p)

    # 显式 allow_warn=True 允许读取 WARN
    T_warn = s23.get_pika_canonical_transform("left", pivot_calibration_json=tmp_path / "warn.json", allow_warn=True)
    assert np.allclose(T_warn, np.eye(4))

    # 2. 真实 translation.py 汇总报告 schema（pika_pivot_calibration[side]）
    combined_pass = tmp_path / "stage_2_2_report_pass.json"
    combined_pass.write_text(
        json.dumps(
            {
                "stage": "2.2",
                "pika_pivot_calibration": {
                    "left": {"status": "PENDING_PIVOT_CAPTURE"},
                    "right": {
                        "status": "PASS",
                        "pivot_point_name": "pad_bbox_center",
                        "tip_to_canonical_setback_m": 0.0,
                        "t_pika_from_canonical_m": [-0.01, 0.005, 0.003],
                        "residuals_mm": {"rms": 0.55},
                    },
                },
            }
        ),
        encoding="utf-8",
    )
    T_comb = s23.get_pika_canonical_transform("right", reference="pad_bbox_center", pivot_calibration_json=combined_pass)
    assert np.allclose(T_comb[:3, 3], [-0.01, 0.005, 0.003])
    # 同一份 pad_bbox_center 报告给 distal_tip 必须被拒（setback 0 vs -12.5 mm）
    with pytest.raises(ValueError, match="reference mismatch"):
        s23.get_pika_canonical_transform("right", reference="distal_tip", pivot_calibration_json=combined_pass)

    # 3. 传入真实 Pivot 标定文件到 verify_stage_2_3_alignment 时，跨本体轨迹验证必须真正使用该标定值
    if s23.DEFAULT_SAMPLE_EPISODE.is_dir():
        rep = s23.verify_stage_2_3_alignment(
            urdf_path=s23.DEFAULT_URDF,
            reference="pad_bbox_center",
            pika_pivot_left_json=good_left,
            pika_pivot_right_json=combined_pass,
            sample_episode_dir=s23.DEFAULT_SAMPLE_EPISODE,
        )
        assert rep["overall_status"] == "PASS"
        cross_l = rep["cross_embodiment_real_trajectory"]["arms"]["left"]
        cross_r = rep["cross_embodiment_real_trajectory"]["arms"]["right"]
        assert cross_l["active_pika_source"] == "pivot_calibration_json"
        assert np.allclose(cross_l["active_t_pika_from_canonical_m"], [0.015, -0.004, 0.002])
        assert cross_r["active_pika_source"] == "pivot_calibration_json"
        assert np.allclose(cross_r["active_t_pika_from_canonical_m"], [-0.01, 0.005, 0.003])


def test_closed_gripper_mesh_matches_canonical_pad_center() -> None:
    """回归防线：确保 Rerun 闭合夹爪网格驱动主关节 Joint_{Side}_Gripper（含 mimic=-1），两指真正贴合于 E*。"""
    kin = s21.load_urdf_kinematics(s23.DEFAULT_URDF)
    s22_auto = s22.compute_autolife_translation_offsets(s23.DEFAULT_URDF)
    mesh_dir = (s23.DEFAULT_URDF.parent / "../meshes/robot_v2_2").resolve()

    for side in ("left", "right"):
        cap = side.capitalize()
        wrist_link = f"Link_{cap}_Wrist_Lower_to_Gripper"
        q_closed_deg = float(s22_auto["arms"][side]["closed_state"]["q_deg"])
        lf_tris = s22.read_binary_stl_triangles(mesh_dir / f"Link_{cap}_Gripper_Left_Finger.STL")
        rf_tris = s22.read_binary_stl_triangles(mesh_dir / f"Link_{cap}_Gripper_Right_Finger.STL")
        eval_res = _eval_autolife_gripper_at_angle(kin, side, q_closed_deg, lf_tris, rf_tris)
        assert abs(eval_res["gap_m"]) < 5e-5

        # 直接校验 _build_closed_gripper_mesh_in_wrist 合并顶点中左/右指切片是否严格匹配主关节 FK（防止回退到子关节驱动）
        verts, faces = _build_closed_gripper_mesh_in_wrist(kin, mesh_dir, side, q_closed_deg)
        assert verts.shape[0] > 100 and faces.shape[0] > 100
        q_map = {f"Joint_{cap}_Gripper": q_closed_deg}
        n_wrist = s22.read_binary_stl_triangles(mesh_dir / f"{wrist_link}.STL").shape[0] * 3
        n_base = s22.read_binary_stl_triangles(mesh_dir / f"Link_{cap}_Gripper.STL").shape[0] * 3
        n_lf = lf_tris.shape[0] * 3
        n_rf = rf_tris.shape[0] * 3
        mesh_lf = verts[n_wrist + n_base : n_wrist + n_base + n_lf]
        mesh_rf = verts[n_wrist + n_base + n_lf : n_wrist + n_base + n_lf + n_rf]

        T_lf = kin.fk(f"Link_{cap}_Gripper_Left_Finger", q_map, base_link=wrist_link)
        T_rf = kin.fk(f"Link_{cap}_Gripper_Right_Finger", q_map, base_link=wrist_link)
        exp_lf = (T_lf[:3, :3] @ lf_tris.reshape(-1, 3).T).T + T_lf[:3, 3]
        exp_rf = (T_rf[:3, :3] @ rf_tris.reshape(-1, 3).T).T + T_rf[:3, 3]
        assert float(np.max(np.linalg.norm(mesh_lf - exp_lf, axis=1))) < 1e-5
        assert float(np.max(np.linalg.norm(mesh_rf - exp_rf, axis=1))) < 1e-5

        # 用合并网格自身的两指内侧接触面验证：间隙 < 0.05 mm 且中点与 E* 误差 < 0.05 mm
        R_re = s21.R_AUTOLIFE_FROM_CANONICAL
        lf_c = (R_re.T @ mesh_lf.T).T
        rf_c = (R_re.T @ mesh_rf.T).T
        x_tip = float(max(lf_c[:, 0].max(), rf_c[:, 0].max()))
        lf_front = lf_c[lf_c[:, 0] >= x_tip - 0.027]
        rf_front = rf_c[rf_c[:, 0] >= x_tip - 0.027]
        y_l_inner = float(lf_front[:, 1].min())
        y_r_inner = float(rf_front[:, 1].max())
        assert abs(y_l_inner - y_r_inner) < 5e-5
        t_canon_exp = R_re.T @ np.asarray(s23.AUTOLIFE_CANONICAL_TRANSLATION_M[side]["pad_bbox_center"])
        assert abs(0.5 * (y_l_inner + y_r_inner) - float(t_canon_exp[1])) < 5e-5


def test_verify_stage_2_3_and_svg(tmp_path: Path) -> None:
    report = s23.verify_stage_2_3_alignment(urdf_path=s23.DEFAULT_URDF, sample_episode_dir=None)
    assert report["overall_status"] == "PASS"
    assert report["constant_vs_live_urdf_max_diff_m"] < 1e-9
    # 严格 JSON 无 NaN/Inf
    dumped = json.dumps(report, allow_nan=False)
    assert len(dumped) > 500

    for ref in s23.VALID_GRIPPER_REFS:
        rep_ref = (
            report
            if ref == "pad_bbox_center"
            else s23.verify_stage_2_3_alignment(urdf_path=s23.DEFAULT_URDF, reference=ref, sample_episode_dir=None)
        )
        svg_path = s23.generate_stage_2_3_arc_svg(tmp_path / f"arc_{ref}.svg", rep_ref, urdf_path=s23.DEFAULT_URDF, reference=ref)
        assert svg_path.is_file()
        root = ET.fromstring(svg_path.read_text(encoding="utf-8"))
        assert root.tag.endswith("svg")
        svg_w = float(root.attrib["width"])
        svg_h = float(root.attrib["height"])

        # 收集所有轨迹点（polyline）与文字估算包围盒，校验既不越界也不与曲线或其他文字重叠
        poly_pts: list[tuple[float, float]] = []
        for elem in root.iter():
            if elem.tag.endswith("polyline") and "points" in elem.attrib:
                for tok in elem.attrib["points"].split():
                    px, py = tok.split(",")
                    poly_pts.append((float(px), float(py)))

        text_boxes: list[tuple[float, float, float, float, str]] = []
        for elem in root.iter():
            if elem.tag.endswith("text") and "x" in elem.attrib and "y" in elem.attrib:
                tx = float(elem.attrib["x"])
                ty = float(elem.attrib["y"])
                fs = float(elem.attrib.get("font-size", "12"))
                txt = elem.text or ""
                # CJK 字符按 ~1.0*fs、ASCII 按 ~0.58*fs 估算文字宽度，避免低估导致漏检
                est_w = sum(fs if ord(ch) > 127 else 0.58 * fs for ch in txt)
                x0, y0, x1, y1 = tx, ty - fs, tx + est_w, ty + 3.0
                assert x0 >= 0.0 and x1 <= svg_w and y0 >= 0.0 and y1 <= svg_h, f"Clipped SVG label ({ref}): {txt!r}"
                text_boxes.append((x0, y0, x1, y1, txt))

        for i in range(len(text_boxes)):
            ax0, ay0, ax1, ay1, at = text_boxes[i]
            for j in range(i + 1, len(text_boxes)):
                bx0, by0, bx1, by1, bt = text_boxes[j]
                overlap = (ax0 < bx1) and (ax1 > bx0) and (ay0 < by1) and (ay1 > by0)
                assert not overlap, f"Overlapping SVG labels ({ref}): {at!r} vs {bt!r}"
            # 跳过顶部主副标题（y < 70），其余标注文字不得与任何轨迹折线相交
            if ay0 >= 70.0:
                for px, py in poly_pts:
                    hit = (ax0 - 2.0 <= px <= ax1 + 2.0) and (ay0 - 2.0 <= py <= ay1 + 2.0)
                    assert not hit, f"SVG label intersects trajectory ({ref}): {at!r} @ ({px:.1f},{py:.1f})"


def test_generate_stage_2_3_rerun_when_installed(tmp_path: Path) -> None:
    pytest.importorskip("rerun")
    rrd_info = s23.generate_stage_2_3_rerun(tmp_path / "mini.rrd", urdf_path=s23.DEFAULT_URDF, n_steps=6)
    assert Path(rrd_info["rrd_path"]).is_file()
    assert rrd_info["frames"] == 7
    assert rrd_info["size_mb"] > 0.1
