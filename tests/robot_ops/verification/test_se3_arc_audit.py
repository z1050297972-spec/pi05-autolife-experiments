#!/usr/bin/env python3
"""Stage 2.3 单元测试：SE(3) 原语、双端外参契约、绕指尖原地旋转 (<1e-6 m) 与消融对照。"""

from __future__ import annotations  # 启用延迟求值类型注解

import json  # 构造与校验 JSON 标定报告及无 NaN 序列化
import math  # 使用浮点近似比较 math.isclose
from pathlib import Path  # 处理测试临时目录与文件路径
import xml.etree.ElementTree as ET  # 解析生成的 SVG XML 树以做布局检查

import numpy as np  # 进行矩阵、向量与范数数值计算
import pytest  # 引入测试断言、异常捕获与可选依赖跳过

from verification.stage_audits import orientation_cli as s21, se3_arc_cli as s23, translation_cli as s22
from verification.stage_audits.se3_arc_viz import _build_closed_gripper_mesh_in_wrist
from verification.stage_audits.translation_audit import eval_autolife_gripper_at_angle


def test_se3_primitives_and_boundary_rejections() -> None:  # 验证 SE(3) 基础原语代数性质与非法输入拒绝
    R = s21.rpy_to_rotmat(0.3, -0.5, 1.1)  # 构造一般三维旋转矩阵（rad）
    t = np.array([0.12, -0.34, 0.56])  # 构造非零三维平移向量（m）
    T = s23.make_se3(R, t)  # 组装 4x4 齐次变换矩阵 T ∈ SE(3)
    T_inv = s23.invert_se3(T)  # 计算 SE(3) 闭式逆矩阵
    assert np.allclose(T @ T_inv, np.eye(4), atol=1e-14)  # 断言右乘逆矩阵为单位阵（误差 ≤1e-14）
    assert np.allclose(T_inv @ T, np.eye(4), atol=1e-14)  # 断言左乘逆矩阵为单位阵（误差 ≤1e-14）
    err = s23.se3_error(T, T)  # 计算矩阵相对自身的位姿误差
    assert err["pos_err_m"] == 0.0 and err["rot_err_deg"] == 0.0  # 断言自误差位置与角度严格为零

    with pytest.raises(ValueError):  # 预期平移含布尔元素时报错
        s23.make_se3(np.eye(3), [True, 0.0, 0.0])  # 传入布尔值平移分量（防止 True 隐式转为 1.0）
    with pytest.raises(ValueError):  # 预期旋转矩阵为布尔 dtype 时报错
        s23.make_se3(np.eye(3, dtype=bool), [0.0, 0.0, 0.0])  # 传入布尔型 3x3 旋转矩阵
    with pytest.raises(ValueError):  # 预期平移含 NaN 时报错
        s23.make_se3(np.eye(3), [float("nan"), 0.0, 0.0])  # 传入 NaN 平移分量
    with pytest.raises(ValueError):  # 预期反射矩阵（det=-1）时报错
        s23.make_se3(np.diag([1.0, 1.0, -1.0]), [0.0, 0.0, 0.0])  # 传入非恰当旋转矩阵（含镜像翻转）
    bad_bottom = T.copy()  # 复制合法齐次矩阵以构造畸变底行
    bad_bottom[3, 0] = 0.01  # 破坏齐次底行 [0, 0, 0, 1] 约束
    with pytest.raises(ValueError):  # 预期非仿射底行被拦截
        s23.validate_se3(bad_bottom)  # 校验底行被篡改的 4x4 矩阵
    with pytest.raises(ValueError):  # 预期布尔型 4x4 矩阵被拦截
        s23.validate_se3(np.eye(4, dtype=bool))  # 校验布尔 dtype 的 4x4 矩阵
    with pytest.raises(ValueError):  # 预期无穷大旋转角被拦截
        s23.delta_se3_from_axis_angle([0.0, 0.0, 1.0], float("inf"))  # 传入 inf 旋转角
    with pytest.raises(ValueError):  # 预期布尔型旋转角被拦截
        # 传入布尔值 True 作为旋转角（保留 type: ignore）
        s23.delta_se3_from_axis_angle([0.0, 0.0, 1.0], True)  # type: ignore[arg-type]


def test_autolife_constants_match_live_urdf_subnanometer() -> None:
    live = s22.compute_autolife_translation_offsets(s23.DEFAULT_URDF)
    assert live["sha256_all_matched"] is True
    for side in ("left", "right"):
        for ref in s23.VALID_GRIPPER_REFS:
            T_const = s23.get_autolife_canonical_transform(side, reference=ref)
            t_live = np.asarray(live["arms"][side]["references"][ref]["t_wrist_from_tool_m"])
            assert np.linalg.norm(T_const[:3, 3] - t_live) < 1e-9
            assert np.allclose(T_const[:3, :3], s21.R_AUTOLIFE_FROM_CANONICAL, atol=1e-15)

    with pytest.raises(ValueError):  # 预期非法手臂侧名抛异常
        s23.get_autolife_canonical_transform("middle")  # 传入未定义的侧名 "middle"
    with pytest.raises(ValueError):  # 预期非法参考点名称抛异常
        s23.get_autolife_canonical_transform("left", reference="unknown_ref")  # 传入未登记的参考点名称


def test_in_place_90deg_rotation_and_ablations_all_axes_and_poses() -> None:  # 验证任意位姿与三轴绕指尖 90° 原地旋转及消融对照
    kin = s21.load_urdf_kinematics(s23.DEFAULT_URDF)  # 加载默认 AutoLife URDF 运动学模型
    q_reach = {"Joint_Left_Elbow": 90.0, "Joint_Right_Elbow": -90.0}  # 构造双臂平伸前探关节角（deg）
    T_arb = s23.make_se3(s21.rpy_to_rotmat(-0.7, 0.45, 2.1), [0.38, -0.19, 1.15])  # 构造任意非特殊腕部位姿（m、rad）

    for side in ("left", "right"):  # 分别校验左臂与右臂
        wrist_link = f"Link_{side.capitalize()}_Wrist_Lower_to_Gripper"  # 拼接腕部法兰连杆名
        T_reach = kin.fk(wrist_link, q_reach, base_link="Link_Zero_Point")  # 正解平伸姿态腕部相对基座变换
        T_zero = kin.fk(wrist_link, base_link="Link_Zero_Point")  # 正解零位姿态腕部相对基座变换

        for T_start in (T_reach, T_zero, T_arb):  # 在平伸、零位与任意位姿下逐一验证
            # 执行绕规范系 Z 轴 90° 原地旋转（分 45 步，每步 2°）
            res_z = s23.verify_in_place_fingertip_rotation(
                T_start, side, axis_E=(0.0, 0.0, 1.0), angle_deg=90.0, n_steps=45  # 传入起点位姿、臂侧、Z 轴与插值步数
            )
            assert res_z["status"] == "PASS"  # 断言整条旋转轨迹审计通过
            assert res_z["max_fingertip_pos_err_m"] < 1e-6  # 断言指尖最大位置漂移小于 1 μm（1e-6 m）
            assert res_z["max_fingertip_rot_err_deg"] < 1e-9  # 断言指尖最大姿态误差小于 1e-9 deg
            assert res_z["max_wrist_arc_radius_err_m"] < 1e-12  # 断言腕部圆弧半径误差小于 1e-12 m
            assert res_z["max_wrist_axial_drift_m"] < 1e-12  # 断言腕部沿旋转轴漂移小于 1e-12 m
            assert res_z["max_wrist_chord_err_m"] < 1e-12  # 断言腕部弦长理论误差小于 1e-12 m
            assert math.isclose(res_z["wrist_arc_radius_mm"], 231.08, abs_tol=0.05)  # 断言腕部回转半径约 231.08 mm
            assert math.isclose(res_z["wrist_end_chord_mm"], 326.79, abs_tol=0.05)  # 断言 90° 终点腕部弦长约 326.79 mm

            ab = res_z["ablations_at_end_angle"]  # 取出终点角度处的各消融对照结果
            assert ab["full_stage_2_3_aligned"]["fingertip_pos_err_m"] < 1e-12  # 完整对齐方案指尖位置误差 <1e-12 m
            assert math.isclose(ab["naive_unaligned_I4"]["fingertip_rot_err_deg"], 120.0, abs_tol=1e-4)  # 未对齐单位阵消融旋转误差约 120°
            assert math.isclose(ab["naive_unaligned_I4"]["fingertip_pos_err_mm"], 323.97, abs_tol=0.05)  # 未对齐单位阵消融位置误差约 323.97 mm
            assert math.isclose(ab["rotation_only_no_translation"]["fingertip_pos_err_mm"], 326.79, abs_tol=0.05)  # 仅对齐旋转不补偿平移时误差等于弦长 326.79 mm
            assert math.isclose(ab["rotation_only_no_translation"]["fingertip_rot_err_deg"], 0.0, abs_tol=1e-6)  # 仅对齐旋转消融下指尖角度误差应趋近 0°
            # 仅补偿前向 X 偏置忽略横向偏心时，指尖位置误差应约 42.92 mm
            assert math.isclose(
                ab["forward_x_only_no_lateral_eccentricity"]["fingertip_pos_err_mm"], 42.92, abs_tol=0.05  # 允许 ±0.05 mm 浮点/URDF 容差
            )

        for axis in ((0.0, 1.0, 0.0), (1.0, 0.0, 0.0)):  # 补充验证绕规范系 Y 轴与 X 轴原地旋转
            # 执行绕指定轴 90° 原地旋转（分 18 步，每步 5°）
            res_ax = s23.verify_in_place_fingertip_rotation(
                T_reach, side, axis_E=axis, angle_deg=90.0, n_steps=18  # 以平伸姿态为起点检验 18 步弧线轨迹
            )
            assert res_ax["status"] == "PASS"  # 断言 Y/X 轴旋转同样通过
            assert res_ax["max_fingertip_pos_err_m"] < 1e-6  # 断言指尖位置漂移 <1e-6 m
            assert res_ax["max_wrist_arc_radius_err_m"] < 1e-12  # 断言腕部圆弧半径保持误差 <1e-12 m

    with pytest.raises(ValueError):  # 预期步数为 0 时被拒绝
        s23.verify_in_place_fingertip_rotation(T_arb, "left", n_steps=0)  # 传入非法步数 n_steps=0
    with pytest.raises(ValueError):  # 预期布尔步数被拒绝
        # 传入布尔值 True 作为 n_steps（保留 type: ignore）
        s23.verify_in_place_fingertip_rotation(T_arb, "left", n_steps=True)  # type: ignore[arg-type]


def test_group_laws_and_cross_embodiment_invariance() -> None:  # 验证 SE(3) 群律同态性与跨本体增量不变性
    T_B_robot = s23.make_se3(s21.rpy_to_rotmat(0.6, -0.3, -1.4), [0.42, 0.15, 0.98])  # 构造 AutoLife 腕部初始位姿（B 系）
    T_W_pika_0 = s23.make_se3(s21.rpy_to_rotmat(-0.2, 0.5, 0.9), [0.1, 0.2, 0.3])  # 构造 Pika 初始位姿（W 系）
    T_pe = s23.get_pika_canonical_transform("right", t_override_m=[0.018, -0.012, 0.007])  # 构造带自定义偏置的 Pika→规范系变换（m）

    dT_1 = s23.delta_se3_from_axis_angle((0.4, -0.6, 0.7), 41.0, (0.03, -0.02, 0.015))  # 构造第 1 步规范系增量（deg、m）
    dT_2 = s23.delta_se3_from_axis_angle((-0.2, 0.8, 0.5), -63.0, (-0.01, 0.025, -0.02))  # 构造第 2 步规范系增量（deg、m）

    T_W_E0 = s23.pika_pose_to_canonical(T_W_pika_0, "right", T_pika_E=T_pe)  # 将 Pika 初始位姿变换到规范末端系 E0
    assert s23.se3_error(s23.canonical_pose_to_pika(T_W_E0, "right", T_pika_E=T_pe), T_W_pika_0)["pos_err_m"] < 1e-14  # 断言 Pika 往返误差 <1e-14 m

    T_B_E0 = s23.autolife_wrist_to_canonical(T_B_robot, "right")  # 将 AutoLife 腕部位姿变换到规范末端系 E0
    assert s23.se3_error(s23.canonical_to_autolife_wrist(T_B_E0, "right"), T_B_robot)["pos_err_m"] < 1e-14  # 断言 AutoLife 往返误差 <1e-14 m

    T1 = s23.apply_canonical_delta_to_autolife_wrist(T_B_robot, dT_1, "right")  # 对腕部先施加规范系增量 dT_1
    T12 = s23.apply_canonical_delta_to_autolife_wrist(T1, dT_2, "right")  # 在中间腕部位姿上继续施加 dT_2
    T_direct = s23.apply_canonical_delta_to_autolife_wrist(T_B_robot, dT_1 @ dT_2, "right")  # 直接施加复合增量 dT_1 @ dT_2
    assert s23.se3_error(T12, T_direct)["pos_err_m"] < 1e-13  # 断言分步与一步复合位置误差 <1e-13 m
    assert s23.se3_error(T12, T_direct)["rot_err_deg"] < 1e-11  # 断言分步与一步复合旋转误差 <1e-11 deg

    T_W_E1 = T_W_E0 @ dT_1  # 在 Pika 侧规范系右乘增量 dT_1 得到目标位姿
    T_W_pika_1 = s23.canonical_pose_to_pika(T_W_E1, "right", T_pika_E=T_pe)  # 映回 Pika 原始位姿表示
    # 从 Pika 前后帧重新反推规范系相对增量
    dT_from_pika = s23.invert_se3(s23.pika_pose_to_canonical(T_W_pika_0, "right", T_pika_E=T_pe)) @ (
        s23.pika_pose_to_canonical(T_W_pika_1, "right", T_pika_E=T_pe)  # 右乘目标帧规范系位姿
    )
    T_B_robot_cmd = s23.apply_canonical_delta_to_autolife_wrist(T_B_robot, dT_from_pika, "right")  # 将 Pika 增量作用到 AutoLife 腕部
    dT_auto = s23.invert_se3(T_B_E0) @ s23.autolife_wrist_to_canonical(T_B_robot_cmd, "right")  # 反推 AutoLife 规范系实际产生的增量
    err = s23.se3_error(dT_auto, dT_1)  # 比较机器人实际增量与原始目标增量 dT_1
    assert err["pos_err_m"] < 1e-13 and err["rot_err_deg"] < 1e-11  # 断言跨本体传递位置误差 <1e-13 m、角度误差 <1e-11 deg


def test_pika_pivot_json_loader_contract(tmp_path: Path) -> None:
    good_left = tmp_path / "left_pass.json"
    good_left.write_text(
        json.dumps(
            {
                "side": "left",
                "status": "PASS",
                "reference_name": "pad_bbox_center",
                "pivot_point_name": "distal_tip",
                "setback_m": 0.0125,
                "t_body_from_pivot_m": [0.0275, -0.004, 0.002],
                "t_body_from_reference_m": [0.015, -0.004, 0.002],
                "residuals_mm": {"rms": 0.42},
            }
        ),
        encoding="utf-8",
    )
    T_pe = s23.get_pika_canonical_transform("left", reference="pad_bbox_center", pivot_calibration_json=good_left)
    assert np.allclose(T_pe[:3, 3], [0.015, -0.004, 0.002], atol=1e-15)
    assert np.allclose(T_pe[:3, :3], np.eye(3), atol=1e-15)

    with pytest.raises(ValueError, match="reference mismatch"):
        s23.get_pika_canonical_transform("left", reference="distal_tip", pivot_calibration_json=good_left)
    with pytest.raises(ValueError, match="reference mismatch"):
        s23.get_pika_canonical_transform("left", reference="pad_area_centroid", pivot_calibration_json=good_left)

    with pytest.raises(ValueError, match="side"):
        s23.get_pika_canonical_transform("right", pivot_calibration_json=good_left)

    with pytest.raises(ValueError):
        s23.get_pika_canonical_transform("left", pivot_calibration_json=good_left, t_override_m=[0.0, 0.0, 0.0])

    for bad_name, payload in [
        (
            "fail.json",
            {
                "side": "left",
                "status": "FAIL",
                "reference_name": "pad_bbox_center",
                "setback_m": 0.0125,
                "t_body_from_reference_m": [0.0, 0.0, 0.0],
            },
        ),
        (
            "warn.json",
            {
                "side": "left",
                "status": "WARN",
                "reference_name": "pad_bbox_center",
                "setback_m": 0.0125,
                "t_body_from_reference_m": [0.0, 0.0, 0.0],
            },
        ),
        (
            "missing_ref.json",
            {"side": "left", "status": "PASS", "t_body_from_reference_m": [0.0, 0.0, 0.0]},
        ),
        (
            "bool.json",
            {
                "side": "left",
                "status": "PASS",
                "reference_name": "pad_bbox_center",
                "setback_m": 0.0125,
                "t_body_from_reference_m": [False, 0.0, 0.0],
            },
        ),
        (
            "pending_combined.json",
            {"pivot_calibration": {"left": {"status": "PENDING_PIVOT_CAPTURE"}}},
        ),
    ]:
        p = tmp_path / bad_name
        p.write_text(json.dumps(payload), encoding="utf-8")
        with pytest.raises(ValueError):
            s23.get_pika_canonical_transform("left", pivot_calibration_json=p)

    T_warn = s23.get_pika_canonical_transform("left", pivot_calibration_json=tmp_path / "warn.json", allow_warn=True)
    assert np.allclose(T_warn, np.eye(4))

    combined_pass = tmp_path / "stage_2_2_report_pass.json"
    combined_pass.write_text(
        json.dumps(
            {
                "stage": "2.2",
                "pivot_calibration": {
                    "left": {"status": "PENDING_PIVOT_CAPTURE"},
                    "right": {
                        "status": "PASS",
                        "reference_name": "pad_bbox_center",
                        "setback_m": 0.0,
                        "t_body_from_reference_m": [-0.01, 0.005, 0.003],
                        "residuals_mm": {"rms": 0.55},
                    },
                },
            }
        ),
        encoding="utf-8",
    )
    T_comb = s23.get_pika_canonical_transform("right", reference="pad_bbox_center", pivot_calibration_json=combined_pass)  # 从组合报告提取右臂变换
    assert np.allclose(T_comb[:3, 3], [-0.01, 0.005, 0.003])  # 断言右臂平移与组合报告一致
    with pytest.raises(ValueError, match="reference mismatch"):  # 预期参考点不匹配被拒收
        s23.get_pika_canonical_transform("right", reference="distal_tip", pivot_calibration_json=combined_pass)  # 组合报告亦须校验参考点一致

    if s23.DEFAULT_SAMPLE_EPISODE.is_dir():  # 仅当本机存在真实样本 episode 时运行联调校验
        # 使用双臂标定 JSON 驱动完整 Stage 2.3 对齐验证
        rep = s23.verify_stage_2_3_alignment(
            urdf_path=s23.DEFAULT_URDF,  # 默认 URDF 路径
            reference="pad_bbox_center",  # 对齐参考点为指垫包络中心
            pika_pivot_left_json=good_left,  # 传入左臂单文件标定
            pika_pivot_right_json=combined_pass,  # 传入右臂组合报告标定
            sample_episode_dir=s23.DEFAULT_SAMPLE_EPISODE,  # 传入真实样本 episode 目录
        )
        assert rep["overall_status"] == "PASS"  # 断言联合报告总状态通过
        cross_l = rep["cross_embodiment_real_trajectory"]["arms"]["left"]  # 读取左臂跨本体轨迹结果
        cross_r = rep["cross_embodiment_real_trajectory"]["arms"]["right"]  # 读取右臂跨本体轨迹结果
        assert cross_l["active_pika_source"] == "pivot_calibration_json"  # 断言左臂生效外参来源为标定 JSON
        assert np.allclose(cross_l["active_t_pika_from_canonical_m"], [0.015, -0.004, 0.002])  # 断言左臂生效偏置一致
        assert cross_r["active_pika_source"] == "pivot_calibration_json"  # 断言右臂生效外参来源为标定 JSON
        assert np.allclose(cross_r["active_t_pika_from_canonical_m"], [-0.01, 0.005, 0.003])  # 断言右臂生效偏置一致


def test_closed_gripper_mesh_matches_canonical_pad_center() -> None:  # 验证闭合夹爪渲染网格与规范指垫中心几何一致
    """回归防线：确保 Rerun 闭合夹爪网格驱动主关节 Joint_{Side}_Gripper（含 mimic=-1），两指真正贴合于 E*。"""
    kin = s21.load_urdf_kinematics(s23.DEFAULT_URDF)  # 加载默认 AutoLife URDF 运动学
    s22_auto = s22.compute_autolife_translation_offsets(s23.DEFAULT_URDF)  # 计算双臂闭合角与参考点偏移
    mesh_dir = (s23.DEFAULT_URDF.parent / "../meshes/robot_v2_2").resolve()  # 解析 STL 网格目录绝对路径

    for side in ("left", "right"):  # 分别核查左右臂闭合夹爪网格
        cap = side.capitalize()  # 首字母大写以匹配 URDF 命名规范
        wrist_link = f"Link_{cap}_Wrist_Lower_to_Gripper"  # 构造腕部基准连杆名
        q_closed_deg = float(s22_auto["arms"][side]["closed_state"]["q_deg"])  # 读取夹爪闭合主关节角（deg）
        lf_tris = s22.read_binary_stl_triangles(mesh_dir / f"Link_{cap}_Gripper_Left_Finger.STL")  # 读取左指二进制 STL 三角面
        rf_tris = s22.read_binary_stl_triangles(mesh_dir / f"Link_{cap}_Gripper_Right_Finger.STL")  # 读取右指二进制 STL 三角面
        eval_res = eval_autolife_gripper_at_angle(kin, side, q_closed_deg, lf_tris, rf_tris)
        assert abs(eval_res["gap_m"]) < 5e-5  # 断言闭合间隙绝对值小于 0.05 mm（5e-5 m）

        verts, faces = _build_closed_gripper_mesh_in_wrist(kin, mesh_dir, side, q_closed_deg)  # 构建腕部系闭合夹爪合并网格
        assert verts.shape[0] > 100 and faces.shape[0] > 100  # 断言合并网格包含合理数量的顶点与面片
        q_map = {f"Joint_{cap}_Gripper": q_closed_deg}  # 构造仅驱动主关节的关节角字典（触发 mimic=-1）
        n_wrist = s22.read_binary_stl_triangles(mesh_dir / f"{wrist_link}.STL").shape[0] * 3  # 计算腕部网格顶点数
        n_base = s22.read_binary_stl_triangles(mesh_dir / f"Link_{cap}_Gripper.STL").shape[0] * 3  # 计算夹爪底座顶点数
        n_lf = lf_tris.shape[0] * 3  # 计算左指网格顶点数
        n_rf = rf_tris.shape[0] * 3  # 计算右指网格顶点数
        mesh_lf = verts[n_wrist + n_base : n_wrist + n_base + n_lf]  # 切片提取合并网格中的左指顶点
        mesh_rf = verts[n_wrist + n_base + n_lf : n_wrist + n_base + n_lf + n_rf]  # 切片提取合并网格中的右指顶点

        T_lf = kin.fk(f"Link_{cap}_Gripper_Left_Finger", q_map, base_link=wrist_link)  # 正解左指相对腕部的齐次位姿
        T_rf = kin.fk(f"Link_{cap}_Gripper_Right_Finger", q_map, base_link=wrist_link)  # 正解右指相对腕部的齐次位姿
        exp_lf = (T_lf[:3, :3] @ lf_tris.reshape(-1, 3).T).T + T_lf[:3, 3]  # 独立将左指局部顶点变换到腕部系
        exp_rf = (T_rf[:3, :3] @ rf_tris.reshape(-1, 3).T).T + T_rf[:3, 3]  # 独立将右指局部顶点变换到腕部系
        assert float(np.max(np.linalg.norm(mesh_lf - exp_lf, axis=1))) < 1e-5  # 断言左指顶点最大偏差 <0.01 mm
        assert float(np.max(np.linalg.norm(mesh_rf - exp_rf, axis=1))) < 1e-5  # 断言右指顶点最大偏差 <0.01 mm

        R_re = s21.R_AUTOLIFE_FROM_CANONICAL  # 读取机器人相对规范系的旋转矩阵
        lf_c = (R_re.T @ mesh_lf.T).T  # 将左指顶点旋入规范系方向
        rf_c = (R_re.T @ mesh_rf.T).T  # 将右指顶点旋入规范系方向
        x_tip = float(max(lf_c[:, 0].max(), rf_c[:, 0].max()))  # 找到两指前伸 X 方向最远指尖位置（m）
        lf_front = lf_c[lf_c[:, 0] >= x_tip - 0.027]  # 截取指尖往后 27 mm 范围的左指垫区域
        rf_front = rf_c[rf_c[:, 0] >= x_tip - 0.027]  # 截取指尖往后 27 mm 范围的右指垫区域
        y_l_inner = float(lf_front[:, 1].min())  # 取左指内侧接触面的最小 Y 坐标（m）
        y_r_inner = float(rf_front[:, 1].max())  # 取右指内侧接触面的最大 Y 坐标（m）
        assert abs(y_l_inner - y_r_inner) < 5e-5  # 断言两指内面贴合误差小于 0.05 mm
        t_canon_exp = R_re.T @ np.asarray(s23.AUTOLIFE_CANONICAL_TRANSLATION_M[side]["pad_bbox_center"])  # 将固化规范偏置转到规范系轴向
        assert abs(0.5 * (y_l_inner + y_r_inner) - float(t_canon_exp[1])) < 5e-5  # 断言闭合接触中面 Y 值与 E* 对齐误差 <0.05 mm


def test_verify_stage_2_3_and_svg(tmp_path: Path) -> None:  # 验证 Stage 2.3 总报告与各参考点 SVG 标注布局无裁切重叠
    report = s23.verify_stage_2_3_alignment(urdf_path=s23.DEFAULT_URDF, sample_episode_dir=None)  # 在无样本集模式下运行对齐报告
    assert report["overall_status"] == "PASS"  # 断言整体对齐验证通过
    assert report["constant_vs_live_urdf_max_diff_m"] < 1e-9  # 断言常量与实时 URDF 最大差异 <1 nm
    dumped = json.dumps(report, allow_nan=False)  # 强制拒绝 NaN/Inf 进行严格 JSON 序列化
    assert len(dumped) > 500  # 断言报告内容完整非空

    for ref in s23.VALID_GRIPPER_REFS:  # 遍历全部夹爪参考点逐一生成并检查 SVG
        # 复用已生成的 pad_bbox_center 报告，其余参考点重新生成
        rep_ref = (
            report  # 默认参考点直接复用主报告
            if ref == "pad_bbox_center"  # 判断是否为默认参考点
            else s23.verify_stage_2_3_alignment(urdf_path=s23.DEFAULT_URDF, reference=ref, sample_episode_dir=None)  # 其余参考点重新执行验证
        )
        svg_path = s23.generate_stage_2_3_arc_svg(tmp_path / f"arc_{ref}.svg", rep_ref, urdf_path=s23.DEFAULT_URDF, reference=ref)  # 生成圆弧示意图 SVG
        assert svg_path.is_file()  # 断言 SVG 文件已落盘
        root = ET.fromstring(svg_path.read_text(encoding="utf-8"))  # 解析 SVG XML 根节点
        assert root.tag.endswith("svg")  # 断言根标签为 svg（兼容命名空间前缀）
        svg_w = float(root.attrib["width"])  # 读取画布总宽度（px）
        svg_h = float(root.attrib["height"])  # 读取画布总高度（px）

        poly_pts: list[tuple[float, float]] = []  # 收集全部折线轨迹采样点坐标
        for elem in root.iter():  # 遍历 XML 中所有节点
            if elem.tag.endswith("polyline") and "points" in elem.attrib:  # 筛选带坐标序列的 polyline 轨迹元素
                for tok in elem.attrib["points"].split():  # 拆解空格分隔的点对字符串
                    px, py = tok.split(",")  # 解析单点 X/Y 坐标文本
                    poly_pts.append((float(px), float(py)))  # 存入浮点坐标列表

        text_boxes: list[tuple[float, float, float, float, str]] = []  # 收集文本标签估算包围盒与内容
        for elem in root.iter():  # 再次遍历寻找所有 text 标签
            if elem.tag.endswith("text") and "x" in elem.attrib and "y" in elem.attrib:  # 筛选带定位坐标的文本节点
                tx = float(elem.attrib["x"])  # 读取文本基线起始 X（px）
                ty = float(elem.attrib["y"])  # 读取文本基线 Y（px）
                fs = float(elem.attrib.get("font-size", "12"))  # 读取字号，缺失时回退 12 px
                txt = elem.text or ""  # 读取文本内容，空节点转为空串
                est_w = sum(fs if ord(ch) > 127 else 0.58 * fs for ch in txt)  # 按中文全宽、ASCII 0.58 倍宽估算渲染宽度
                x0, y0, x1, y1 = tx, ty - fs, tx + est_w, ty + 3.0  # 估算文本外接矩形（含下伸余量 3 px）
                assert x0 >= 0.0 and x1 <= svg_w and y0 >= 0.0 and y1 <= svg_h, f"Clipped SVG label ({ref}): {txt!r}"  # 断言标签未被画布裁切
                text_boxes.append((x0, y0, x1, y1, txt))  # 记录合法包围盒供碰撞检测

        for i in range(len(text_boxes)):  # 外层枚举每条文本标签
            ax0, ay0, ax1, ay1, at = text_boxes[i]  # 解包标签 A 包围盒与文字
            for j in range(i + 1, len(text_boxes)):  # 内层与后续标签两两检查
                bx0, by0, bx1, by1, bt = text_boxes[j]  # 解包标签 B 包围盒与文字
                overlap = (ax0 < bx1) and (ax1 > bx0) and (ay0 < by1) and (ay1 > by0)  # 判断两个轴对齐矩形是否相交
                assert not overlap, f"Overlapping SVG labels ({ref}): {at!r} vs {bt!r}"  # 断言任意两条标签无重叠
            if ay0 >= 70.0:  # 跳过顶部标题区（y<70），仅检查绘图区标签与轨迹干涉
                for px, py in poly_pts:  # 遍历全部折线采样点
                    hit = (ax0 - 2.0 <= px <= ax1 + 2.0) and (ay0 - 2.0 <= py <= ay1 + 2.0)  # 以 2 px 外扩框判定轨迹点是否落入文字区
                    assert not hit, f"SVG label intersects trajectory ({ref}): {at!r} @ ({px:.1f},{py:.1f})"  # 断言标签不遮挡轨迹折线


def test_generate_stage_2_3_rerun_when_installed(tmp_path: Path) -> None:  # 可选验证安装 rerun 时能正常生成 .rrd 文件
    pytest.importorskip("rerun")  # 若未安装 rerun 可选依赖则跳过本测试
    rrd_info = s23.generate_stage_2_3_rerun(tmp_path / "mini.rrd", urdf_path=s23.DEFAULT_URDF, n_steps=6)  # 生成 6 步最小化回放文件
    assert Path(rrd_info["rrd_path"]).is_file()  # 断言输出 .rrd 文件已创建
    assert rrd_info["frames"] == 7  # 断言总帧数为起始帧加 6 步共 7 帧
    assert rrd_info["size_mb"] > 0.1  # 断言生成文件体积大于 0.1 MB（非空壳）
