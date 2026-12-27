#!/usr/bin/env python3
"""Stage 4 自动化单元测试与变异回归测试（纯 NumPy 用例兼容系统 pytest，Parquet/Rerun 用例在 lerobot 环境全量执行）。"""

from __future__ import annotations  # 启用延迟类型注解求值

import json  # 读写 JSON 报告、真机快照与数据集元数据
import math  # 角度与弧度转换等数学函数
from pathlib import Path  # 跨平台路径对象与文件操作
import shutil  # 复制隔离测试所需的源码目录树
import sys  # 访问并校验 sys.modules / sys.path / sys.meta_path 隔离状态
from types import SimpleNamespace  # 构造轻量级模拟观测对象
import xml.etree.ElementTree as ET  # 解析生成的 SVG 证明图 XML 结构

import numpy as np  # 数值矩阵与位姿数组运算
import pytest  # 单元测试框架与断言/fixture 工具

from policy_contract import (
    EXPECTED_ACTION_CHUNK_REPRESENTATION,
    EXPECTED_ACTION_SEMANTICS,
    EXPECTED_CHUNK_STATS_SCHEMA,
    EXPECTED_PARQUET_ACTION_STORAGE,
    EXPECTED_ROTATION_6D_ORDER,
)
from robot_safety import ros2_parsers as rs_bridge
from se3_math import so3_orthogonality_metrics
from verification.paths import EXP_ROOT  # 实验仓库根目录路径
from verification.stage_audits import (  # 导入各阶段审计与 Stage 4 内部子模块
    action_delta_cli as s3,  # Stage 3 动作增量编码 CLI 模块
    orientation_cli as s21,  # Stage 2.1 朝向/URDF 运动学与测地角模块
    se3_arc_cli as s23,  # Stage 2.3 SE(3) 构造与合法性校验模块
    state_camera_cli as s4,  # Stage 4 状态与相机审计主入口 CLI 模块
    state_gate1_invariance as s4_g1,  # Stage 4 门禁 1：坐标系不变性与胸前映射模块
    state_gate2_head_fk as s4_g2,  # Stage 4 门禁 2：头部相机外参 FK 核验模块
    state_reprojection_helpers as s4_rh,  # Stage 4 3D-2D 重投影辅助验证模块
    state_sequence_loader as s4_seq,  # Stage 4 序列加载与合成 Pika 轨迹生成模块
)


# ---------------------------------------------------------------------------
# 1. AutoLife 前额相机光学系 R_LINK_FROM_OPTICAL 与真机快照零截断验证
# ---------------------------------------------------------------------------


def test_autolife_head_camera_optical_axes_and_live_snapshot(  # 测试前额相机光学轴定义与真机快照零截断校验
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch  # 临时目录与猴子补丁 fixture
) -> None:  # 无返回值，通过断言验证
    R_z90 = s21.rpy_to_rotmat(0.0, 0.0, math.radians(90.0))  # 构造绕 Z 轴旋转 +90 度的基准旋转矩阵
    assert s21.geodesic_angle_deg(s4.R_LINK_FROM_OPTICAL, R_z90) < 1e-12  # 验证光学系到连杆系旋转精确等于 R_z(+90°)
    orth = so3_orthogonality_metrics(s4.R_LINK_FROM_OPTICAL)  # 计算旋转矩阵的正交性与行列式误差
    assert orth["orthogonality_fro_err"] < 1e-14  # 断言 Frobenius 正交误差小于 1e-14
    assert orth["det_err"] < 1e-14  # 断言行列式偏离 +1 的误差小于 1e-14

    res = s4.verify_autolife_head_camera_and_live_snapshot()  # 执行 Gate 2 头部相机与默认真机快照核验
    assert res["status"] == "PASS"  # 断言 Gate 2 整体通过
    assert res["q_zero"]["dot_x_c_with_base_right"] > 0.9999  # 零位时相机 X 轴与基座右方向点积接近 +1
    assert res["q_zero"]["dot_y_c_with_base_down"] > 0.92  # 零位时相机 Y 轴与基座下方向对齐（俯仰约 -22°）
    assert res["q_zero"]["dot_z_c_with_base_forward"] > 0.92  # 零位时相机光轴 Z 与基座前方向对齐
    assert abs(res["q_zero"]["optical_axis_pitch_deg"] - (-22.0)) < 0.2  # 零位光轴俯仰角应约为 -22.0°（±0.2°）
    assert abs(res["ergonomic_tabletop_neck_minus25deg"]["optical_axis_pitch_deg"] - (-47.0)) < 0.2  # 颈俯仰 -25° 时光轴应约为 -47.0°（桌面作业角）

    live = res["live_snapshot"]
    assert live["status"] == "PASS"
    assert live["neck_pitch_exceeds_urdf_minus45_limit"] is False
    assert abs(live["neck_deg"][1] - (-26.304826)) < 1e-4
    assert live["neck_only_vs_full_leg_waist_pos_diff_mm"] > 100.0
    assert live["head_link_fk_vs_live_eef_pos_err_m"] < 1e-12
    assert live["head_link_fk_vs_live_eef_rot_err_deg"] < 1e-10
    assert live["live_cam_vs_head_pose_pos_err_m"] < 1e-12
    assert live["live_cam_vs_head_pose_rot_err_deg"] < 1e-10
    assert live["live_cam_neck_only_vs_fk_pos_err_m"] < 1e-14
    assert live["both_hands_positive_z_c"] is True
    assert live["left_hand_left_of_optical_axis"] is True
    assert live["right_hand_right_of_optical_axis"] is True
    assert live["stage5_robot_observation_compat"]["status"] == "PASS"
    assert live["stage5_robot_observation_compat"]["mismatches"] == []

    # 负向变异 1：将 R_LINK_FROM_OPTICAL 篡改为错误旋转 R_z(-90 deg) 或 I_3，必须立刻判 FAIL
    orig_R = s4_g2.R_LINK_FROM_OPTICAL
    for wrong_R in (s21.rpy_to_rotmat(0.0, 0.0, math.radians(-90.0)), np.eye(3, dtype=np.float64)):
        monkeypatch.setattr(s4_g2, "R_LINK_FROM_OPTICAL", wrong_R)
        bad_res = s4.verify_autolife_head_camera_and_live_snapshot()
        assert bad_res["status"] == "FAIL"
        assert bad_res["q_zero"]["status"] == "FAIL"
    monkeypatch.setattr(s4_g2, "R_LINK_FROM_OPTICAL", orig_R)

    # 构造物理自洽的超 URDF -45 deg 下限快照（-46.762921 deg），验证零截断 FK 与负向变异 2
    kin_over = s21.load_urdf_kinematics(s4.DEFAULT_URDF)
    joints_over = json.loads(s4.DEFAULT_LIVE_JOINTS_JSON.read_text(encoding="utf-8"))
    eef_over = json.loads(s4.DEFAULT_LIVE_EEF_JSON.read_text(encoding="utf-8"))
    joints_over["neck_joint_state"]["position"][1] = -46.762921
    q_over = s21.parse_autolife_joints_status(joints_over)
    T_head_over = kin_over.fk("Link_Neck_Yaw_to_Head", q_over, base_link=s4.DEFAULT_BASE_LINK)
    eef_over["head_pose"]["position"] = T_head_over[:3, 3].tolist()
    eef_over["head_pose"]["rotation"] = s21.rotmat_to_quat_xyzw(T_head_over[:3, :3]).tolist()
    jp_over = tmp_path / "live_joints_minus46_76.json"
    ep_over = tmp_path / "live_eef_minus46_76.json"
    jp_over.write_text(json.dumps(joints_over), encoding="utf-8")
    ep_over.write_text(json.dumps(eef_over), encoding="utf-8")

    res_over = s4.verify_autolife_head_camera_and_live_snapshot(live_joints_json=jp_over, live_eef_json=ep_over)
    assert res_over["status"] == "PASS"
    assert res_over["live_snapshot"]["neck_pitch_exceeds_urdf_minus45_limit"] is True
    assert res_over["live_snapshot"]["unclamped_vs_minus45_clamped_rot_diff_deg"] > 1.5

    # 负向变异 2：篡改 compute_urdf_head_camera_pose 把 -46.763 deg 替换成 -55 deg，独立 head_pose 核验必须判 FAIL
    orig_cam_fn = s4_g2.compute_urdf_head_camera_pose

    def _buggy_minus55_cam(urdf_path=s4.DEFAULT_URDF, neck_deg=(0.0, 0.0, 0.0), **kw):
        nk = list(neck_deg)
        if nk[1] < -45.0:
            nk[1] = -55.0
        return orig_cam_fn(urdf_path, tuple(nk), **kw)

    monkeypatch.setattr(s4_g2, "compute_urdf_head_camera_pose", _buggy_minus55_cam)
    bad_fk = s4.verify_autolife_head_camera_and_live_snapshot(live_joints_json=jp_over, live_eef_json=ep_over)
    assert bad_fk["status"] == "FAIL"
    assert bad_fk["live_snapshot"]["status"] == "FAIL"
    assert bad_fk["live_snapshot"]["live_cam_vs_head_pose_rot_err_deg"] > 5.0
    monkeypatch.setattr(s4_g2, "compute_urdf_head_camera_pose", orig_cam_fn)

    # 负向变异 3：篡改 robot_safety.ros2_bridge（返回 -25 deg 颈角或 0.0 左夹爪），Gate 2 必须立刻判 FAIL
    orig_combine = rs_bridge.combine_feedback_to_observation  # 备份原始 ROS2 反馈合并函数

    def _buggy_neck_bridge(eef_p, jnt_p, **kw):  # 故障桩：覆盖颈部俯仰角为 -25°
        obs = orig_combine(eef_p, jnt_p, **kw)  # 先正常构造观测对象
        obs.neck_deg = np.array([0.0, -25.0, 0.0], dtype=np.float64)  # 篡改颈角为假值 -25°
        return obs  # 返回被篡改的观测对象

    monkeypatch.setattr(rs_bridge, "combine_feedback_to_observation", _buggy_neck_bridge)  # 注入颈角篡改桩
    bad_b1 = s4.verify_autolife_head_camera_and_live_snapshot()  # 运行 Gate 2 核验
    assert bad_b1["status"] == "FAIL"  # 颈角不一致必须导致整体 FAIL
    assert bad_b1["live_snapshot"]["stage5_robot_observation_compat"]["status"] == "FAIL"  # Stage 5 兼容子项必须判 FAIL

    def _buggy_grip_bridge(eef_p, jnt_p, **kw):  # 故障桩：将左夹爪开合度清零
        obs = orig_combine(eef_p, jnt_p, **kw)  # 先正常构造观测对象
        obs.left_gripper_01 = 0.0  # 篡改左夹爪归一化开合度为 0.0
        return obs  # 返回被篡改的观测对象

    monkeypatch.setattr(rs_bridge, "combine_feedback_to_observation", _buggy_grip_bridge)  # 注入夹爪篡改桩
    bad_b2 = s4.verify_autolife_head_camera_and_live_snapshot()  # 运行 Gate 2 核验
    assert bad_b2["status"] == "FAIL"  # 夹爪不一致必须导致整体 FAIL
    assert bad_b2["live_snapshot"]["stage5_robot_observation_compat"]["status"] == "FAIL"  # Stage 5 兼容子项必须判 FAIL
    monkeypatch.setattr(rs_bridge, "combine_feedback_to_observation", orig_combine)  # 恢复原始 ROS2 桥接函数

    # P2-2 回归：物理自洽的 -45.0005 deg 真机快照必须平稳通过 Gate 2
    joints_base = json.loads(s4.DEFAULT_LIVE_JOINTS_JSON.read_text(encoding="utf-8"))  # 读取默认真机关节快照 JSON
    eef_base = json.loads(s4.DEFAULT_LIVE_EEF_JSON.read_text(encoding="utf-8"))  # 读取默认真机末端位姿快照 JSON
    joints_base["neck_joint_state"]["position"][1] = -45.0005  # 将颈俯仰设置为刚好越限 0.0005° 的边界值
    q_edge = s21.parse_autolife_joints_status(joints_base)  # 解析修改后的关节角字典
    kin = s21.load_urdf_kinematics(s4.DEFAULT_URDF)  # 加载 AutoLife 机器人 URDF 运动学模型
    T_head_edge = kin.fk("Link_Neck_Yaw_to_Head", q_edge, base_link=s4.DEFAULT_BASE_LINK)  # 计算边界颈角下的头部连杆正运动学变换
    eef_base["head_pose"]["position"] = T_head_edge[:3, 3].tolist()  # 同步更新 head_pose 平移分量以保持物理自洽
    eef_base["head_pose"]["rotation"] = s21.rotmat_to_quat_xyzw(T_head_edge[:3, :3]).tolist()  # 同步更新 head_pose 四元数（xyzw 顺序）
    jp_edge = tmp_path / "live_joints_minus45_0005.json"  # 临时边界关节 JSON 路径
    ep_edge = tmp_path / "live_eef_minus45_0005.json"  # 临时边界末端 JSON 路径
    jp_edge.write_text(json.dumps(joints_base), encoding="utf-8")  # 写入边界关节 JSON 文件
    ep_edge.write_text(json.dumps(eef_base), encoding="utf-8")  # 写入边界末端 JSON 文件
    res_edge = s4.verify_autolife_head_camera_and_live_snapshot(  # 用物理自洽的边界快照执行 Gate 2 核验
        live_joints_json=jp_edge, live_eef_json=ep_edge  # 传入临时生成的边界快照文件
    )
    assert res_edge["status"] == "PASS"  # 边界越限但自洽的快照应整体通过
    assert res_edge["live_snapshot"]["status"] == "PASS"  # 真机快照子核验应通过
    assert res_edge["live_snapshot"]["neck_pitch_exceeds_urdf_minus45_limit"] is True  # 仍应正确标记超出 -45° 标称限位


# ---------------------------------------------------------------------------
# 2. 手眼外参 YAML 与相机内参 JSON 严格校验
# ---------------------------------------------------------------------------


def test_load_ego_extrinsics_and_intrinsics_rejections(tmp_path: Path) -> None:  # 测试手眼外参 YAML 与内参 JSON 的合法加载及异常拒绝
    if s4.DEFAULT_HANDEYE_YAML.is_file():  # 若仓库存在默认手眼标定 YAML 则验证其 SE(3) 合法性
        T = s4.load_ego_extrinsics_se3(s4.DEFAULT_HANDEYE_YAML)  # 加载 Tracker 到前额相机光学系的 4x4 外参矩阵
        assert T.shape == (4, 4)  # 确认矩阵形状为 4×4
        s23.validate_se3(T)  # 严格校验其属于合法 SE(3) 群元素

    with pytest.raises(FileNotFoundError):  # 缺失 YAML 文件必须抛出 FileNotFoundError
        s4.load_ego_extrinsics_se3(tmp_path / "missing.yaml")  # 传入不存在的手眼外参路径

    bad_yaml_contents = [  # 收集多种非法手眼外参 YAML 样本以验证严格拒绝
        # 非映射结构（纯字符串）
        "just_a_string\n",
        # 缺少目标外参主键
        "other_key: {}\n",
        # 缺少 matrix_4x4 字段
        "T_tracker_to_camera_h_color_optical:\n  translation_xyz_m: [0, 0, 0]\n",
        # 行列式为 -1（反射矩阵而非 SO(3) 旋转）
        (
            "T_tracker_to_camera_h_color_optical:\n"
            "  matrix_4x4:\n"
            "    - [-1.0, 0.0, 0.0, 0.0]\n"
            "    - [0.0, 1.0, 0.0, 0.0]\n"
            "    - [0.0, 0.0, 1.0, 0.0]\n"
            "    - [0.0, 0.0, 0.0, 1.0]\n"
        ),
        # 矩阵元素包含布尔值 true（严禁当作 1.0）
        (
            "T_tracker_to_camera_h_color_optical:\n"
            "  matrix_4x4:\n"
            "    - [true, 0.0, 0.0, 0.0]\n"
            "    - [0.0, 1.0, 0.0, 0.0]\n"
            "    - [0.0, 0.0, 1.0, 0.0]\n"
            "    - [0.0, 0.0, 0.0, 1.0]\n"
        ),
        # translation_xyz_m 与 matrix_4x4 第四列平移量不一致
        (
            "T_tracker_to_camera_h_color_optical:\n"
            "  translation_xyz_m: [0.5, 0.0, 0.0]\n"
            "  matrix_4x4:\n"
            "    - [1.0, 0.0, 0.0, 0.0]\n"
            "    - [0.0, 1.0, 0.0, 0.0]\n"
            "    - [0.0, 0.0, 1.0, 0.0]\n"
            "    - [0.0, 0.0, 0.0, 1.0]\n"
        ),
    ]
    for i, text in enumerate(bad_yaml_contents):  # 逐一写入并校验每个非法 YAML 样本
        p = tmp_path / f"bad_{i}.yaml"  # 构造临时 YAML 文件路径
        p.write_text(text, encoding="utf-8")  # 写入非法 YAML 内容
        with pytest.raises(ValueError):  # 非法外参内容必须抛出 ValueError
            s4.load_ego_extrinsics_se3(p)  # 触发外参解析与校验

    with pytest.raises(FileNotFoundError):  # 缺失相机内参 JSON 必须抛出 FileNotFoundError
        s4.load_camera_intrinsics(tmp_path / "missing_cam.json")  # 传入不存在的内参文件路径
    bad_cam = tmp_path / "bad_cam.json"  # 临时非法内参 JSON 路径
    bad_cam.write_text(  # 写入焦距 fx=0 的退化相机内参
        # K[0,0]=0 表示水平焦距无效，应被内参校验拒绝
        json.dumps({"K": [0, 0, 320, 0, 400, 240, 0, 0, 1], "D": [0, 0, 0, 0, 0], "width": 640, "height": 480}),
        encoding="utf-8",  # 使用 UTF-8 编码写入
    )
    with pytest.raises(ValueError):  # 非法相机内参必须抛出 ValueError
        s4.load_camera_intrinsics(bad_cam)  # 触发内参解析与合法性校验


# ---------------------------------------------------------------------------
# 3. 20D State 编码、6 姿态不变性、胸前映射往返与负向变异测试
# ---------------------------------------------------------------------------


def test_state_20d_invariance_chest_roundtrip_and_mutations(monkeypatch: pytest.MonkeyPatch) -> None:  # 测试 20D 状态编码、坐标系不变性、胸前映射往返与变异拦截
    syn = s4_seq._build_synthetic_pika_sequence(n_frames=20)  # 生成 20 帧合成 Pika 双臂与头部轨迹
    T_Wh = syn["T_W_head"][10]  # 选取第 10 帧世界系到头部 Tracker 位姿 T_W_head
    T_hC = syn["T_head_C"]  # 获取头部 Tracker 到相机光学系外参 T_head_C
    T_WEl = syn["T_W_El"][10]  # 选取第 10 帧世界系到左夹爪尖端位姿 T_W_El
    T_WEr = syn["T_W_Er"][10]  # 选取第 10 帧世界系到右夹爪尖端位姿 T_W_Er
    gl, gr = syn["g_l_01"][10], syn["g_r_01"][10]  # 提取第 10 帧左右夹爪归一化开合度（范围 [0, 1]）

    g1 = s4.verify_frame_invariance_and_roundtrip(T_Wh, T_hC, T_WEl, gl, T_WEr, gr)  # 执行 Gate 1 刚体坐标系变换不变性与往返检验
    assert g1["status"] == "PASS"  # 断言 Gate 1 整体通过
    assert g1["num_world_base_transforms"] == 6  # 确认已覆盖 6 组世界/基座刚体变换测试用例
    assert g1["state_roundtrip"]["max_pos_err_m"] < 1e-14  # 状态编码解码往返位置误差小于 1e-14 m
    assert g1["state_roundtrip"]["max_rot_err_deg"] < 1e-12  # 状态编码解码往返旋转误差小于 1e-12°
    assert g1["chest_mapping_roundtrip"]["max_pos_err_m"] < 1e-14  # 胸前映射往返位置误差小于 1e-14 m
    assert g1["chest_mapping_roundtrip"]["max_rot_err_deg"] < 1e-12  # 胸前映射往返旋转误差小于 1e-12°
    assert g1["umi_ego_vs_umi_inter_hand_consistency"]["inter_hand_pos_err_m"] < 1e-14  # umi_ego 与纯 umi 双手相对位置一致性误差小于 1e-14 m
    for c in g1["cases"]:  # 逐一校验全部 6 组刚体变换子用例
        assert c["status"] == "PASS"  # 每个不变性子用例必须通过
        assert c["max_pos_err_m"] < 1e-13  # 变换前后位置偏差小于 1e-13 m
        assert c["max_rot_err_deg"] < 1e-11  # 变换前后旋转偏差小于 1e-11°
        assert c["max_grip_err"] == 0.0  # 夹爪标量应完全不变（误差为 0）

    with pytest.raises(ValueError):  # 非法编码模式必须抛出 ValueError
        s4.encode_pika_state_20d(T_WEl, gl, T_WEr, gr, mode="invalid_mode")  # 传入未知 mode 字符串
    with pytest.raises(ValueError):  # umi_ego 模式下缺失头部 Tracker 位姿必须拒绝
        s4.encode_pika_state_20d(T_WEl, gl, T_WEr, gr, mode="umi_ego", T_W_head=None, T_head_C=T_hC)  # 故意传入 T_W_head=None
    with pytest.raises(ValueError):  # 夹爪超出 [0, 1] 且未开启裁剪时必须拒绝
        s4.encode_pika_state_20d(T_WEl, 1.2, T_WEr, gr, mode="umi")  # 传入越界左夹爪值 1.2
    with pytest.raises(ValueError):  # 布尔值不得隐式转换为浮点夹爪开合度
        # 故意传入 True 作为左夹爪，验证类型检查拦截
        s4.encode_pika_state_20d(T_WEl, True, T_WEr, gr, mode="umi")  # type: ignore[arg-type]
    clipped = s4.encode_pika_state_20d(T_WEl, 1.2, T_WEr, -0.3, mode="umi", clip_gripper=True)  # 开启 clip_gripper 将越界夹爪裁剪到 [0, max_open_m]
    assert clipped[9] == pytest.approx(s4.DEFAULT_PIKA_MAX_OPEN_M) and clipped[19] == 0.0  # 验证左夹爪截为 0.0967 m、右夹爪截为 0.0 m

    T_BC = s4.compute_urdf_head_camera_pose(s4.DEFAULT_URDF, s4.DEFAULT_ERGONOMIC_NECK_DEG)  # 计算人体工学桌面颈角下的机器人相机位姿 T_B_C
    with pytest.raises(ValueError):  # AutoLife 编码在 umi_ego 模式下缺少相机外参/颈角必须拒绝
        s4.encode_autolife_state_20d(np.eye(4), 0.045, np.eye(4), 0.045, mode="umi_ego")  # 既未传 T_B_C_robot 也未传 neck_deg
    with pytest.raises(ValueError):  # 同时传入 T_B_C_robot 与 neck_deg 存在歧义时必须拒绝
        s4.encode_autolife_state_20d(  # 触发互斥参数校验
            np.eye(4), 0.045, np.eye(4), 0.045, mode="umi_ego", T_B_C_robot=T_BC, neck_deg=(0.0, -25.0, 0.0)  # 同时提供两种头部相机位姿来源
        )
    with pytest.raises(ValueError):  # AutoLife 编码同样必须拒绝 bool 类型夹爪
        # 故意传入 False 作为左夹爪，验证严格类型校验
        s4.encode_autolife_state_20d(np.eye(4), False, np.eye(4), 0.045, mode="umi")  # type: ignore[arg-type]

    bad_bool_obs = SimpleNamespace(  # 构造左夹爪为 bool 类型的非法模拟观测对象
        left_pos=np.zeros(3),  # 左末端位置设为原点
        left_quat_xyzw=np.array([0.0, 0.0, 0.0, 1.0]),  # 左末端单位四元数（xyzw）
        right_pos=np.array([0.0, -0.2, 0.0]),  # 右末端位置置于基座右侧 -0.2 m
        right_quat_xyzw=np.array([0.0, 0.0, 0.0, 1.0]),  # 右末端单位四元数（xyzw）
        left_gripper_01=True,  # 注入非法布尔值作为左夹爪开合度
        right_gripper_01=0.5,  # 右夹爪开合度取合法值 0.5
        neck_deg=np.array([0.0, -25.0, 0.0]),  # 颈部关节角度（俯仰 -25°）
    )
    with pytest.raises(ValueError):  # 观测编码入口必须拒绝 bool 夹爪
        s4.encode_robot_observation_state_20d(bad_bool_obs, mode="umi_ego")  # 调用观测状态 20D 编码函数

    orig_map = s4_g1.map_camera_state_to_autolife_chest  # 备份原始相机系状态到胸前系映射函数

    def _buggy_swapped_arms_map(  # 故障桩：将映射结果的左右臂字典整体对调
        state_20d: object, *, T_B_C_robot: object, reference: str = "pad_bbox_center", clip_gripper: bool = False  # 保持与原函数一致的关键字参数签名
    ):
        out = orig_map(state_20d, T_B_C_robot=T_B_C_robot, reference=reference, clip_gripper=clip_gripper)  # 先执行正常映射
        return {"left": out["right"], "right": out["left"]}  # 恶意互换 left 与 right 输出

    monkeypatch.setattr(s4_g1, "map_camera_state_to_autolife_chest", _buggy_swapped_arms_map)  # 注入左右臂互换桩
    g1_swap = s4.verify_frame_invariance_and_roundtrip(T_Wh, T_hC, T_WEl, gl, T_WEr, gr)  # 运行 Gate 1 检验
    assert g1_swap["status"] == "FAIL"  # 互换左右臂必须触发整体 FAIL
    assert g1_swap["chest_mapping_roundtrip"]["max_pos_err_m"] > 0.05  # 往返位置误差应显著超过 5 cm
    monkeypatch.setattr(s4_g1, "map_camera_state_to_autolife_chest", orig_map)  # 恢复原映射函数

    def _buggy_swapped_tip_only_map(  # 故障桩：仅对调映射后的夹爪尖端位姿 T_B_E_mapped
        state_20d: object, *, T_B_C_robot: object, reference: str = "pad_bbox_center", clip_gripper: bool = False  # 保持与原函数一致的签名
    ):
        out = orig_map(state_20d, T_B_C_robot=T_B_C_robot, reference=reference, clip_gripper=clip_gripper)  # 先执行正常映射
        out["left"]["T_B_E_mapped"], out["right"]["T_B_E_mapped"] = (  # 仅互换左右臂的尖端映射矩阵 T_B_E_mapped
            out["right"]["T_B_E_mapped"],  # 右臂尖端赋给左臂
            out["left"]["T_B_E_mapped"],  # 左臂尖端赋给右臂
        )
        return out  # 返回局部被污染的映射字典

    monkeypatch.setattr(s4_g1, "map_camera_state_to_autolife_chest", _buggy_swapped_tip_only_map)  # 注入仅尖端互换桩
    g1_tip_swap = s4.verify_frame_invariance_and_roundtrip(T_Wh, T_hC, T_WEl, gl, T_WEr, gr)  # 运行 Gate 1 检验
    assert g1_tip_swap["status"] == "FAIL"  # 必须被尖端一致性检查判 FAIL
    assert g1_tip_swap["chest_mapping_roundtrip"]["mapped_tip_consistency_pos_err_m"] > 0.05  # 尖端一致性位置误差应大于 5 cm
    monkeypatch.setattr(s4_g1, "map_camera_state_to_autolife_chest", orig_map)  # 恢复原映射函数


# ---------------------------------------------------------------------------
# 4. 3D-to-2D 视觉重投影测试（含深度反号负向变异与纯 ASCII 标题门禁）
# ---------------------------------------------------------------------------


def test_project_canonical_axes_pinhole_accuracy_negative_z_and_ascii_guard() -> None:  # 测试针孔重投影像素精度、负深度剔除与 ASCII 标题门禁
    cv2 = pytest.importorskip("cv2")  # 若未安装 OpenCV 则跳过本测试
    assert cv2 is not None  # 断言 cv2 模块加载非空

    img = np.zeros((480, 640, 3), dtype=np.uint8)  # 创建 640×480 三通道全黑测试画布
    K = np.array([[400.0, 0.0, 320.0], [0.0, 400.0, 240.0], [0.0, 0.0, 1.0]], dtype=np.float64)  # 构造 fx=fy=400, cx=320, cy=240 的标准内参矩阵
    D = np.zeros(5, dtype=np.float64)  # 构造零畸变系数向量

    T_l = s23.make_se3(np.eye(3), [-0.10, 0.05, 0.50])  # 左末端位于相机系 (-0.10, 0.05, 0.50) m
    T_r = s23.make_se3(np.eye(3), [0.15, -0.05, 0.50])  # 右末端位于相机系 (0.15, -0.05, 0.50) m
    annotated, diag = s4.project_canonical_axes_to_head_image(  # 将规范坐标轴投影并绘制到测试图像
        img, T_l, T_r, K, D, axis_len_m=0.05, title_ascii="Frame 0 | Lz=0.50m Rz=0.50m"  # 轴长 5 cm 并传入合法纯 ASCII 标题
    )
    assert annotated.shape == img.shape  # 绘制后图像尺寸应与输入完全一致
    assert diag["arms"]["left"]["positive_z"] is True  # 左末端深度 Z=0.50 m 为正
    assert diag["arms"]["left"]["in_bounds"] is True  # 左末端投影点落在 640×480 图像内
    assert diag["arms"]["left"]["uv_px"] == pytest.approx([240.0, 280.0], abs=1e-6)  # 理论像素 u=320+400*(-0.10/0.50)=240, v=240+400*(0.05/0.50)=280
    assert diag["arms"]["right"]["uv_px"] == pytest.approx([440.0, 200.0], abs=1e-6)  # 理论像素 u=320+400*(0.15/0.50)=440, v=240+400*(-0.05/0.50)=200
    assert int(np.sum(annotated)) > 0  # 确认画布上确实绘制了非零像素

    T_neg = s23.make_se3(np.eye(3), [-0.10, 0.05, -0.50])  # 构造相机后方负深度位姿 Z=-0.50 m
    _, diag_neg = s4.project_canonical_axes_to_head_image(img, T_neg, T_r, K, D)  # 执行重投影并获取诊断结果
    assert diag_neg["arms"]["left"]["positive_z"] is False  # 左末端必须标记为非正深度
    assert diag_neg["arms"]["left"]["in_bounds"] is False  # 负深度点不得视为画内有效点
    assert diag_neg["arms"]["left"]["uv_px"] is None  # 负深度点应清空像素坐标为 None

    R_z_back = s21.rpy_to_rotmat(0.0, math.radians(180.0), 0.0)  # 绕 Y 轴翻 180° 使局部 Z 轴朝向相机后方
    T_near = s23.make_se3(R_z_back, [0.0, 0.0, 0.04])  # 原点距相机仅 +4 cm，但轴长 10 cm 会穿过 Z=0 平面
    canvas_near, diag_near = s4.project_canonical_axes_to_head_image(img, T_near, T_r, K, D, axis_len_m=0.10)  # 以 0.10 m 轴长测试近平面裁剪保护
    assert diag_near["arms"]["left"]["positive_z"] is True  # 原点自身仍在相机前方（Z=0.04 m > 0）
    assert diag_near["arms"]["left"]["in_bounds"] is True  # 原点投影落在光心 (320, 240) 画内
    assert diag_near["arms"]["left"]["all_axes_positive_z"] is False  # 轴端点越过相机后方时须标记为 False
    assert int(np.sum(canvas_near[235:246, 315:326])) > 0  # 光心邻域仍应绘制出原点标记与有效轴段

    with pytest.raises(ValueError):  # OpenCV putText 不支持中文字符，非 ASCII 标题必须拒绝
        s4.project_canonical_axes_to_head_image(img, T_l, T_r, K, D, title_ascii="头部重投影 45°")  # 传入含中文和度数符号的标题

    syn_acc = s4_rh._verify_synthetic_reprojection_accuracy(K, D, 640, 480)  # 运行解析针孔与畸变 cv2 重投影一致性校验
    assert syn_acc["status"] == "PASS"  # 合成重投影精度自检必须通过
    assert syn_acc["analytic_zero_dist_max_err_px"] < 1e-9  # 零畸变下解析公式与投影最大误差小于 1e-9 px
    assert syn_acc["distorted_cv2_max_err_px"] < 1e-9  # 有畸变下与 cv2.projectPoints 最大误差小于 1e-9 px


# ---------------------------------------------------------------------------
# 5. 严格路径门禁、外部隔离加载（P1-02）、显式 --offline-synthetic 与 SVG 校验
# ---------------------------------------------------------------------------


def test_strict_paths_offline_opt_in_and_svg_clearance(tmp_path: Path) -> None:  # 测试严格路径缺失报错、外部隔离加载、离线模式与 SVG 排版防重叠
    with pytest.raises(FileNotFoundError):  # 不存在的原始 episode 目录必须直接报错
        s4.verify_stage_4_state_alignment(  # 调用 Stage 4 总入口校验缺失 raw_episode_dir
            raw_episode_dir=tmp_path / "missing_ep",  # 指向不存在的原始录制目录
            handeye_yaml=None,  # 忽略手眼外参文件
            lerobot_dataset_dir=None,  # 忽略 LeRobot 数据集目录
            allow_offline_synthetic=True,  # 允许离线合成模式以免误触另一条报错路径
        )
    with pytest.raises(FileNotFoundError):  # 不存在的手眼标定 YAML 必须直接报错
        s4.verify_stage_4_state_alignment(  # 调用 Stage 4 总入口校验缺失 handeye_yaml
            raw_episode_dir=None,  # 忽略原始录制目录
            handeye_yaml=tmp_path / "missing_hy.yaml",  # 指向不存在的手眼外参 YAML
            lerobot_dataset_dir=None,  # 忽略 LeRobot 数据集目录
            allow_offline_synthetic=True,  # 开启离线合成模式以隔离路径检查
        )
    with pytest.raises(FileNotFoundError):  # 不存在的 LeRobot 数据集目录必须直接报错
        s4.verify_stage_4_state_alignment(  # 调用 Stage 4 总入口校验缺失 lerobot_dataset_dir
            raw_episode_dir=None,  # 忽略原始录制目录
            handeye_yaml=None,  # 忽略手眼外参文件
            lerobot_dataset_dir=tmp_path / "missing_ds",  # 指向不存在的数据集目录
            allow_offline_synthetic=True,  # 开启离线合成模式以隔离路径检查
        )
    with pytest.raises(FileNotFoundError):  # 不存在的 URDF 模型文件必须直接报错
        s4.verify_stage_4_state_alignment(  # 调用 Stage 4 总入口校验缺失 urdf_path
            urdf_path=tmp_path / "missing.urdf",  # 指向不存在的 URDF 文件
            raw_episode_dir=None,  # 忽略原始录制目录
            handeye_yaml=None,  # 忽略手眼外参文件
            lerobot_dataset_dir=None,  # 忽略 LeRobot 数据集目录
            allow_offline_synthetic=True,  # 开启离线合成模式以隔离路径检查
        )
    with pytest.raises(FileNotFoundError):  # 不存在的 Pika 导出脚本路径必须直接报错
        s4.verify_stage_4_state_alignment(  # 调用 Stage 4 总入口校验缺失 pika_exporter_path
            raw_episode_dir=None,  # 忽略原始录制目录
            handeye_yaml=None,  # 忽略手眼外参文件
            lerobot_dataset_dir=None,  # 忽略 LeRobot 数据集目录
            pika_exporter_path=tmp_path / "missing_exporter.py",  # 指向不存在的导出脚本
            allow_offline_synthetic=True,  # 开启离线合成模式以隔离路径检查
        )
    with pytest.raises(FileNotFoundError):  # 不存在的 robot_safety 脚本路径必须直接报错
        s4.verify_stage_4_state_alignment(  # 调用 Stage 4 总入口校验缺失 robot_safety_path
            raw_episode_dir=None,  # 忽略原始录制目录
            handeye_yaml=None,  # 忽略手眼外参文件
            lerobot_dataset_dir=None,  # 忽略 LeRobot 数据集目录
            robot_safety_path=tmp_path / "missing_safety.py",  # 指向不存在的安全模块文件
            allow_offline_synthetic=True,  # 开启离线合成模式以隔离路径检查
        )

    # P1-02 回归：传入非安全包文件（如 README.md）必须抛 ValueError；外部副本须隔离 se3_math/ 与 robot_safety/
    with pytest.raises(ValueError, match="Invalid robot safety path"):  # Gate 2 必须拒绝非法 robot_safety_path
        s4.verify_autolife_head_camera_and_live_snapshot(  # 测试 Gate 2 入口的非法路径拦截
            live_joints_json=s4.DEFAULT_LIVE_JOINTS_JSON if s4.DEFAULT_LIVE_JOINTS_JSON.is_file() else None,  # 仅在默认关节快照存在时传入
            live_eef_json=s4.DEFAULT_LIVE_EEF_JSON if s4.DEFAULT_LIVE_EEF_JSON.is_file() else None,  # 仅在默认末端快照存在时传入
            robot_safety_path=EXP_ROOT / "README.md",  # 故意传入非 Python 安全包文件 README.md
        )
    with pytest.raises(ValueError, match="Invalid robot safety path"):  # 总入口同样必须拒绝非法 robot_safety_path
        s4.verify_stage_4_state_alignment(  # 测试 Stage 4 总入口的非法路径拦截
            raw_episode_dir=None,  # 忽略原始录制目录
            handeye_yaml=None,  # 忽略手眼外参文件
            lerobot_dataset_dir=None,  # 忽略 LeRobot 数据集目录
            live_joints_json=None,  # 忽略真机关节快照
            live_eef_json=None,  # 忽略真机末端快照
            robot_safety_path=EXP_ROOT / "README.md",  # 故意传入 README.md
            allow_offline_synthetic=True,  # 允许离线合成模式以专注验证安全路径检查
        )
    if s4.DEFAULT_LIVE_JOINTS_JSON.is_file() and s4.DEFAULT_LIVE_EEF_JSON.is_file():
        orig_rs_mod = sys.modules.get("robot_safety")
        orig_se3_mod = sys.modules.get("se3_math")
        orig_sys_path = list(sys.path)
        safety_dep_pkgs = (
            "se3_math",
            "rigid_body",
            "relative_pose",
            "embodiment_specs",
            "device_connect",
            "gripper_mapping",
            "policy_contract",
            "robot_safety",
        )

        ext_full_root = tmp_path / "ext_s4_repo_full"
        for pkg in safety_dep_pkgs:
            shutil.copytree(
                EXP_ROOT / pkg,
                ext_full_root / pkg,
                ignore=shutil.ignore_patterns("__pycache__", "tests"),
            )
        g2_ext = s4.verify_autolife_head_camera_and_live_snapshot(
            live_joints_json=s4.DEFAULT_LIVE_JOINTS_JSON,
            live_eef_json=s4.DEFAULT_LIVE_EEF_JSON,
            robot_safety_path=ext_full_root / "robot_safety" / "safe_executor.py",
        )
        assert g2_ext["status"] == "PASS"
        assert g2_ext["live_snapshot"]["stage5_robot_observation_compat"]["resolved_module_file"] == str(
            (ext_full_root / "robot_safety" / "ros2_parsers.py").resolve()
        )
        assert sys.modules.get("robot_safety") is orig_rs_mod
        assert sys.modules.get("se3_math") is orig_se3_mod
        assert sys.path == orig_sys_path

        ext_no_se3 = tmp_path / "ext_s4_repo_no_se3"
        for pkg in safety_dep_pkgs:
            if pkg != "se3_math":
                shutil.copytree(
                    EXP_ROOT / pkg,
                    ext_no_se3 / pkg,
                    ignore=shutil.ignore_patterns("__pycache__", "tests"),
                )
        with pytest.raises(ModuleNotFoundError, match="se3_math"):
            s4.verify_autolife_head_camera_and_live_snapshot(
                live_joints_json=s4.DEFAULT_LIVE_JOINTS_JSON,
                live_eef_json=s4.DEFAULT_LIVE_EEF_JSON,
                robot_safety_path=ext_no_se3 / "robot_safety" / "safe_executor.py",
            )
        assert sys.modules.get("robot_safety") is orig_rs_mod
        assert sys.modules.get("se3_math") is orig_se3_mod
        assert sys.path == orig_sys_path

        ext_bad_se3 = tmp_path / "ext_s4_repo_bad_se3"
        (ext_bad_se3 / "se3_math").mkdir(parents=True)
        (ext_bad_se3 / "se3_math" / "__init__.py").write_text("", encoding="utf-8")
        (ext_bad_se3 / "se3_math" / "quaternion.py").write_text("# incompatible stub\n", encoding="utf-8")
        (ext_bad_se3 / "se3_math" / "piecewise_linear.py").write_text("# incompatible stub\n", encoding="utf-8")
        for pkg in safety_dep_pkgs:
            if pkg != "se3_math":
                shutil.copytree(
                    EXP_ROOT / pkg,
                    ext_bad_se3 / pkg,
                    ignore=shutil.ignore_patterns("__pycache__", "tests"),
                )
        with pytest.raises(ImportError):
            s4.verify_autolife_head_camera_and_live_snapshot(
                live_joints_json=s4.DEFAULT_LIVE_JOINTS_JSON,
                live_eef_json=s4.DEFAULT_LIVE_EEF_JSON,
                robot_safety_path=ext_bad_se3 / "robot_safety" / "safe_executor.py",
            )
        assert sys.modules.get("robot_safety") is orig_rs_mod
        assert sys.modules.get("se3_math") is orig_se3_mod
        assert sys.path == orig_sys_path

    with pytest.raises(ValueError):  # 未显式允许离线合成模式且全为空输入时必须拒绝
        s4.verify_stage_4_state_alignment(  # 调用 Stage 4 总入口测试默认非离线保护
            raw_episode_dir=None,  # 未传原始录制目录
            handeye_yaml=None,  # 未传手眼标定 YAML
            lerobot_dataset_dir=None,  # 未传 LeRobot 数据集目录
        )

    with pytest.raises(FileNotFoundError):  # CLI 传入不存在的 --raw-episode 必须抛出 FileNotFoundError
        s4.main(["--raw-episode", str(tmp_path / "no_ep"), "--skip-rerun", "--out-report", str(tmp_path / "r.json")])  # 触发 CLI 原始目录存在性检查
    with pytest.raises(FileNotFoundError):  # CLI 传入不存在的 --lerobot-dataset 必须抛出 FileNotFoundError
        s4.main(["--lerobot-dataset", str(tmp_path / "no_ds"), "--skip-rerun", "--out-report", str(tmp_path / "r.json")])  # 触发 CLI 数据集目录存在性检查

    rep = s4.verify_stage_4_state_alignment(  # 显式开启离线合成模式运行 Stage 4 完整核验
        raw_episode_dir=None,  # 不读取真实原始 episode
        handeye_yaml=None,  # 不读取真实手眼标定文件
        lerobot_dataset_dir=None,  # 不读取真实数据集
        live_joints_json=None,  # 不读取真实关节快照
        live_eef_json=None,  # 不读取真实末端快照
        allow_offline_synthetic=True,  # 显式授权使用离线合成轨迹
    )
    assert rep["overall_status"] == "PASS"  # 离线合成模式报告应整体通过
    assert rep["offline_synthetic_mode"] is True  # 报告必须显式标记为离线合成模式
    json.dumps(rep, allow_nan=False)  # 确保报告可严格序列化为不含 NaN/Inf 的 JSON

    rc = s4.main(  # 运行 CLI 离线合成全流程并生成 JSON 报告与 SVG 证明图
        [
            "--offline-synthetic",  # 显式启用离线合成模式
            "--skip-rerun",  # 跳过 Rerun .rrd 生成以加速单测
            "--out-report",  # 指定输出 JSON 报告路径参数名
            str(tmp_path / "offline_s4_report.json"),  # 临时 JSON 报告路径
            "--out-svg",  # 指定输出 SVG 证明图路径参数名
            str(tmp_path / "offline_s4_proof.svg"),  # 临时 SVG 证明图路径
        ]
    )
    assert rc == 0  # CLI 正常退出码应为 0
    cli_rep = json.loads((tmp_path / "offline_s4_report.json").read_text(encoding="utf-8"))  # 读取 CLI 生成的 JSON 报告
    assert cli_rep["offline_synthetic_mode"] is True  # 校验 CLI 报告记录了离线合成标志

    svg_path = tmp_path / "offline_s4_proof.svg"  # 定位 CLI 生成的 SVG 文件
    assert svg_path.is_file()  # 确认 SVG 文件已生成
    svg_text = svg_path.read_text(encoding="utf-8")  # 读取 SVG XML 文本
    assert "100% S5 WS" not in svg_text  # 禁止硬编码虚假的 "100% S5 WS" 文案
    root = ET.fromstring(svg_text)  # 解析 SVG 根元素
    assert root.tag.endswith("svg")  # 确认根节点为 <svg> 标签
    svg_w = float(root.attrib["width"])  # 读取 SVG 画布宽度（px）
    svg_h = float(root.attrib["height"])  # 读取 SVG 画布高度（px）

    dyn_rep = json.loads(json.dumps(cli_rep))  # 深拷贝报告以构造动态工作空间覆盖率样本
    # 将左指尖覆盖率设为 0.85 验证 SVG 动态渲染百分比
    dyn_rep["gate_3_reprojection_and_chest_mapping"]["autolife_chest_mapping_ergonomic"]["fingertip_E_star"]["left"]["within_stage5_default_ws_fraction"] = 0.85
    # 将右指尖覆盖率设为 0.62 验证 SVG 动态渲染百分比
    dyn_rep["gate_3_reprojection_and_chest_mapping"]["autolife_chest_mapping_ergonomic"]["fingertip_E_star"]["right"]["within_stage5_default_ws_fraction"] = 0.62
    dyn_svg_text = s4.generate_stage_4_proof_svg(tmp_path / "dyn_proof.svg", dyn_rep).read_text(encoding="utf-8")  # 重新生成 SVG 并读取文本
    assert "(85.0%/62.0%)" in dyn_svg_text  # SVG 必须准确渲染动态覆盖率 (85.0%/62.0%)
    assert "100% in box" not in dyn_svg_text  # SVG 不得残留硬编码的 "100% in box" 字样

    bad_rep = json.loads(json.dumps(cli_rep))  # 深拷贝报告以构造失败态 SVG 测试样本
    bad_rep["gate_1_frame_invariance_and_roundtrip"]["cases"][0]["max_pos_err_m"] = 0.25  # 注入 0.25 m 大位置误差模拟门禁失败
    bad_svg_path = s4.generate_stage_4_proof_svg(tmp_path / "bad_proof.svg", bad_rep)  # 生成失败态 SVG
    bad_svg_text = bad_svg_path.read_text(encoding="utf-8")  # 读取失败态 SVG 文本
    assert "#ef4444" in bad_svg_text  # 失败态 SVG 必须包含红色告警色 #ef4444
    bad_root = ET.fromstring(bad_svg_text)  # 解析失败态 SVG XML 树
    for elem in bad_root.iter():  # 遍历所有 SVG 元素检查文本右边界溢出
        if elem.tag.endswith("text") and "x" in elem.attrib:  # 仅检查带 x 坐标的 <text> 节点
            tx = float(elem.attrib["x"])  # 文本起始横坐标 x
            fs = float(elem.attrib.get("font-size", "12"))  # 字号大小（默认 12 px）
            txt = elem.text or ""  # 文本内容（空则取空串）
            est_w = sum(fs if ord(ch) > 127 else 0.58 * fs for ch in txt)  # 按中文全宽、ASCII 0.58 倍估算文本宽度
            assert tx + est_w <= float(bad_root.attrib["width"]), f"Overflow in failure SVG: {txt!r}"  # 断言失败态文本不超出画布右边界

    poly_pts: list[tuple[float, float]] = []  # 收集所有折线顶点坐标以检查文字压线
    for elem in root.iter():  # 遍历正常态 SVG 元素
        if elem.tag.endswith("polyline") and "points" in elem.attrib:  # 查找带 points 属性的 <polyline> 节点
            for tok in elem.attrib["points"].split():  # 按空格拆分各顶点 "x,y"
                px, py = tok.split(",")  # 解析单个顶点横纵坐标
                poly_pts.append((float(px), float(py)))  # 存入折线顶点列表

    text_boxes: list[tuple[float, float, float, float, str]] = []  # 收集所有文本标签的近似包围盒
    for elem in root.iter():  # 遍历正常态 SVG 元素检查裁剪并记录包围盒
        if elem.tag.endswith("text") and "x" in elem.attrib and "y" in elem.attrib:  # 仅检查带 x/y 定位的文本节点
            tx = float(elem.attrib["x"])  # 文本起始 x 坐标
            ty = float(elem.attrib["y"])  # 文本基线 y 坐标
            fs = float(elem.attrib.get("font-size", "12"))  # 文本字号（默认 12 px）
            txt = elem.text or ""  # 提取文本内容
            est_w = sum(fs if ord(ch) > 127 else 0.58 * fs for ch in txt)  # 估算文本渲染宽度
            x0, y0, x1, y1 = tx, ty - fs, tx + est_w, ty + 3.0  # 计算文本包围盒 [x0, y0, x1, y1]（底部留 3 px 下伸余量）
            assert x0 >= 0.0 and x1 <= svg_w and y0 >= 0.0 and y1 <= svg_h, f"Clipped SVG label: {txt!r}"  # 断言标签完全位于画布矩形内
            text_boxes.append((x0, y0, x1, y1, txt))  # 记录包围盒供两两碰撞检测

    for i in range(len(text_boxes)):  # 遍历每条文本包围盒
        ax0, ay0, ax1, ay1, at = text_boxes[i]  # 解包第 i 个标签矩形与文本
        for j in range(i + 1, len(text_boxes)):  # 与其后的每个标签做重叠检测
            bx0, by0, bx1, by1, bt = text_boxes[j]  # 解包第 j 个标签矩形与文本
            assert not ((ax0 < bx1) and (ax1 > bx0) and (ay0 < by1) and (ay1 > by0)), (  # 断言两个文本包围盒不发生相交
                f"Overlapping SVG labels: {at!r} vs {bt!r}"  # 报告冲突标签内容
            )
        if ay0 >= 70.0:  # 仅对顶部标题栏以下的绘图区标签做曲线穿透检查
            for px, py in poly_pts:  # 遍历所有折线顶点
                assert not ((ax0 - 2.0 <= px <= ax1 + 2.0) and (ay0 - 2.0 <= py <= ay1 + 2.0)), (  # 断言折线点未落入标签 2 px 安全边距内
                    f"SVG label intersects curve: {at!r} @ ({px:.1f},{py:.1f})"  # 报告发生压线的标签与坐标
                )


# ---------------------------------------------------------------------------
# 6. 合成 Parquet 数据集测试（umi_ego / pure umi 合法与全套变异拦截）
# ---------------------------------------------------------------------------


def _write_synthetic_stage4_dataset(  # 构造用于单元测试的合成 Stage 4 LeRobot v3.0 数据集目录
    ds_dir: Path,  # 目标数据集根目录
    *,  # 以下均强制使用关键字参数
    mode: str = "umi_ego",  # 状态编码模式：umi_ego 或 umi
    ep_len: int = 30,  # 单个合成 episode 的帧数
    info_overrides: dict[str, object] | None = None,  # 覆盖 info.json 顶层字段
    state_feat_overrides: dict[str, object] | None = None,  # 覆盖 observation.state 特征描述
    action_feat_overrides: dict[str, object] | None = None,  # 覆盖 action 特征描述
    extra_features: dict[str, object] | None = None,  # 向 info.json["features"] 注入额外特征
    deploy_meta_overrides: dict[str, object] | None = None,  # 覆盖 autolife_deploy_meta.json 字段
    stats_meta_overrides: dict[str, object] | None = None,  # 覆盖统计文件 _meta 字段
    state_stats_overrides: dict[str, object] | None = None,  # 覆盖 observation.state 统计量字段
    mutate_states: object | None = None,  # 可选状态数组变异回调函数
    mutate_actions: object | None = None,  # 可选动作数组变异回调函数
    action_dim_override: int | None = None,  # 可选覆盖写入 Parquet 的动作列宽度
    episode_indices_override: list[int] | None = None,  # 可选覆盖 episode_index 列内容
    global_indices_override: list[int] | None = None,  # 可选覆盖全局 index 列内容
) -> Path:  # 返回生成的数据集根目录路径
    import pyarrow as pa  # 延迟导入 PyArrow 构造定长列表列
    import pyarrow.parquet as pq  # 延迟导入 Parquet 写入器

    syn = s4_seq._build_synthetic_pika_sequence(n_frames=max(ep_len, 2))  # 至少生成 2 帧以便计算一步相对动作增量
    states = np.empty((ep_len, 20), dtype=np.float32)  # 预分配 float32 类型的 20D 状态矩阵
    for t in range(ep_len):  # 逐帧编码 Pika 20D 状态向量
        st = s4.encode_pika_state_20d(  # 将第 t 帧双臂位姿与夹爪编码为规范 20D 状态
            syn["T_W_El"][t],  # 第 t 帧世界系左尖端位姿
            syn["g_l_01"][t],  # 第 t 帧左夹爪归一化开合度
            syn["T_W_Er"][t],  # 第 t 帧世界系右尖端位姿
            syn["g_r_01"][t],  # 第 t 帧右夹爪归一化开合度
            mode=mode,  # 编码模式（umi_ego 相对头部相机 / umi 双手相对左爪）
            T_W_head=syn["T_W_head"][t] if mode == "umi_ego" else None,  # umi_ego 模式下传入头部 Tracker 位姿
            T_head_C=syn["T_head_C"] if mode == "umi_ego" else None,  # umi_ego 模式下传入头部相机外参
        )
        states[t] = st.astype(np.float32)  # 转为 float32 写入数据集状态缓存
    if ep_len >= 2:  # 帧数 >= 2 时按真实 Stage 3 公式计算步间增量动作
        actions = s3.encode_trajectory_step_actions_20d(  # 计算整条轨迹的 20D 增量动作
            syn["T_W_El"][:ep_len], syn["g_l_01"][:ep_len], syn["T_W_Er"][:ep_len], syn["g_r_01"][:ep_len]  # 截取前 ep_len 帧位姿与夹爪序列
        ).astype(np.float32)  # 转为 float32 以匹配 Parquet 列类型
    else:  # 单帧 episode 时构造单位旋转恒等动作用于验证长度边界拒绝
        actions = np.zeros((1, 20), dtype=np.float32)  # 初始化单行全零 20D 动作
        actions[0, 3:9] = [1, 0, 0, 0, 1, 0]  # 左臂 6D 旋转设为单位阵前两列 [1,0,0, 0,1,0]
        actions[0, 9] = states[0, 9]  # 左夹爪动作对齐当前左夹爪状态
        actions[0, 13:19] = [1, 0, 0, 0, 1, 0]  # 右臂 6D 旋转设为单位阵前两列
        actions[0, 19] = states[0, 19]  # 右夹爪动作对齐当前右夹爪状态

    if callable(mutate_states):  # 若传入状态变异回调则对副本施加篡改
        states = mutate_states(states.copy())  # 执行状态数组变异
    if callable(mutate_actions):  # 若传入动作变异回调则对副本施加篡改
        actions = mutate_actions(actions.copy())  # 执行动作数组变异

    act_width = int(action_dim_override) if action_dim_override is not None else 20  # 计算待写入 Parquet 的动作列维度（默认 20）
    if act_width != 20:  # 若需要测试非法动作维度（如 19 或 21）
        if act_width < 20:  # 维度不足时截断右侧列
            actions_write = actions[:, :act_width]  # 截取前 act_width 列
        else:  # 维度超出时在右侧补零列
            actions_write = np.hstack([actions, np.zeros((ep_len, act_width - 20), dtype=np.float32)])  # 拼接全零扩展列
    else:  # 正常 20 维直接写出
        actions_write = actions  # 复用原动作矩阵

    ep_col = list(episode_indices_override) if episode_indices_override is not None else ([0] * ep_len)  # 构造 episode_index 列（默认全 0）
    idx_col = list(global_indices_override) if global_indices_override is not None else list(range(ep_len))  # 构造全局帧索引列（默认 0..ep_len-1）
    n_unique_eps = len(set(ep_col))  # 统计唯一 episode 数量

    states_f64 = states.astype(np.float64)  # 升为 float64 计算高精度参考统计量
    (ds_dir / "data" / "chunk-000").mkdir(parents=True, exist_ok=True)  # 创建 Parquet 数据分块目录
    (ds_dir / "meta").mkdir(parents=True, exist_ok=True)  # 创建元数据目录
    tbl = pa.table(  # 组装 LeRobot v3.0 标准四列表格
        {
            "observation.state": pa.array([row.tolist() for row in states], type=pa.list_(pa.float32(), 20)),  # 20D float32 定长状态列
            "action": pa.array([row.tolist() for row in actions_write], type=pa.list_(pa.float32(), act_width)),  # act_width 维 float32 定长动作列
            "episode_index": pa.array(ep_col, type=pa.int64()),  # int64 episode 编号列
            "index": pa.array(idx_col, type=pa.int64()),  # int64 全局递增帧索引列
        }
    )
    pq.write_table(tbl, ds_dir / "data" / "chunk-000" / "file-000.parquet")  # 写出分块 Parquet 文件

    state_feat: dict[str, object] = {  # 构造 info.json 中的 observation.state 特征定义
        "dtype": "float32",  # 特征数据类型 float32
        "shape": [20],  # 特征张量形状 [20]
        "names": list(s4.STATE_20D_NAMES),  # 20 个状态分量的规范名称列表
    }
    if state_feat_overrides:  # 如需变异测试则覆写状态特征字段
        state_feat.update(state_feat_overrides)  # 合并覆盖字典
    action_feat: dict[str, object] = {  # 构造 info.json 中的 action 特征定义
        "dtype": "float32",  # 动作数据类型 float32
        "shape": [20],  # 动作张量形状 [20]
        "names": list(s4.ACTION_20D_NAMES),  # 20 个动作分量的规范名称列表
    }
    if action_feat_overrides:  # 如需变异测试则覆写动作特征字段
        action_feat.update(action_feat_overrides)  # 合并覆盖字典

    cam_map = dict(s4.EXPECTED_CAMERA_FEATURE_MAP_BY_MODE["umi_ego" if mode == "umi_ego" else "umi"])  # 按模式读取期望的相机特征映射表
    features: dict[str, object] = {  # 初始化 info.json 特征字典
        "observation.state": state_feat,  # 写入状态特征描述
        "action": action_feat,  # 写入动作特征描述
    }
    for feat_key in cam_map.values():  # 为每个预期相机键注册视频特征占位描述
        features[feat_key] = {"dtype": "video", "shape": [3, 480, 640], "names": ["channels", "height", "width"]}  # CHW 格式 640×480 视频特征
    if extra_features:  # 若测试需要注入额外或置空特征
        features.update(extra_features)  # 合并额外特征到特征字典

    info: dict[str, object] = {  # 构造 info.json 顶层元数据
        "codebase_version": "v3.0",  # LeRobot 数据集格式版本
        "fps": 30,  # 采集帧率 30 Hz
        "total_episodes": n_unique_eps,  # 总 episode 数
        "total_frames": ep_len,  # 总帧数
        "features": features,  # 特征 Schema 映射
    }
    if info_overrides:  # 如需变异测试则覆写 info.json 顶层字段
        info.update(info_overrides)  # 合并覆盖字典

    deploy_meta: dict[str, object] = {  # 构造部署契约文件 autolife_deploy_meta.json
        "schema_version": "1.0",  # 部署元数据 schema 版本
        "action_semantics": EXPECTED_ACTION_SEMANTICS,  # 动作物理语义契约
        "action_chunk_representation": EXPECTED_ACTION_CHUNK_REPRESENTATION,  # 动作分块表示契约
        "parquet_action_storage": EXPECTED_PARQUET_ACTION_STORAGE,  # Parquet 动作存储约定
        "expected_state_format": s4.EXPECTED_STATE_FORMAT_BY_MODE["umi_ego" if mode == "umi_ego" else "umi"],  # 按模式匹配的期望状态格式名
        "mode": mode,  # 记录数据模式（umi_ego 或 umi）
        "state_dim": 20,  # 状态维度固定为 20
        "action_dim": 20,  # 动作维度固定为 20
        "rotation_6d_order": EXPECTED_ROTATION_6D_ORDER,  # 6D 旋转列优先/行优先约定
        "chunk_size": 50,  # 动作分块长度 50 步
        "gripper_unit": "m",  # 1:1 物理米夹爪单位契约
        "camera_feature_map": cam_map,  # 相机逻辑名到特征键映射
    }
    if deploy_meta_overrides:  # 如需变异测试则覆写部署契约字段
        deploy_meta.update(deploy_meta_overrides)  # 合并覆盖字典

    stats_meta: dict[str, object] = {  # 构造统计文件 _meta 头部契约
        "schema": EXPECTED_CHUNK_STATS_SCHEMA,  # 分块锚定统计 schema 标识
        "chunk_size": 50,  # 统计对应动作分块长度
        "action_chunk_representation": EXPECTED_ACTION_CHUNK_REPRESENTATION,  # 统计对应动作表示
        "state_dim": 20,  # 状态维度 20
        "action_dim": 20,  # 动作维度 20
        "rotation_6d_order": EXPECTED_ROTATION_6D_ORDER,  # 6D 旋转排列约定
        "num_segments": n_unique_eps,  # 统计覆盖的片段/episode 数量
        "num_state_frames": ep_len,  # 统计覆盖的状态总帧数
        "num_chunk_action_samples": ep_len * 50,  # 动作分块展开后的总样本数
    }
    if stats_meta_overrides:  # 如需变异测试则覆写统计 _meta 字段
        stats_meta.update(stats_meta_overrides)  # 合并覆盖字典

    state_stats: dict[str, object] = {  # 按 float64 计算精确的 observation.state 分量统计量
        "min": np.min(states_f64, axis=0).tolist(),  # 每维最小值
        "max": np.max(states_f64, axis=0).tolist(),  # 每维最大值
        "mean": np.mean(states_f64, axis=0).tolist(),  # 每维均值
        "std": np.std(states_f64, axis=0).tolist(),  # 每维总体标准差
        "count": [ep_len],  # 参与统计的帧数列表
        "q01": np.quantile(states_f64, 0.01, axis=0).tolist(),  # 每维 1% 分位数
        "q99": np.quantile(states_f64, 0.99, axis=0).tolist(),  # 每维 99% 分位数
    }
    if state_stats_overrides:  # 如需变异测试则覆写状态统计量
        state_stats.update(state_stats_overrides)  # 合并覆盖字典

    chunk_stats = {  # 组装完整的分块锚定统计 JSON 对象
        "observation.state": state_stats,  # 写入状态特征统计量
        "_meta": stats_meta,  # 写入统计元信息
    }
    (ds_dir / "meta" / "info.json").write_text(json.dumps(info), encoding="utf-8")  # 写出 info.json
    (ds_dir / "meta" / "autolife_deploy_meta.json").write_text(json.dumps(deploy_meta), encoding="utf-8")  # 写出 autolife_deploy_meta.json
    (ds_dir / "meta" / "pi05_chunk_anchored_stats.json").write_text(json.dumps(chunk_stats), encoding="utf-8")  # 写出 pi05_chunk_anchored_stats.json
    return ds_dir  # 返回构建完成的数据集路径


def test_three_camera_inter_hand_uses_the_state_format_not_camera_count(tmp_path: Path) -> None:
    pytest.importorskip("pyarrow")
    from policy_contract import CANONICAL_INTER_HAND_STATE_FORMAT, transform_state_umi_ego_to_umi

    defaults = {"expected_state_format": CANONICAL_INTER_HAND_STATE_FORMAT}
    ds = _write_synthetic_stage4_dataset(
        tmp_path / "inter_hand", mode="umi_ego", deploy_meta_overrides=defaults,
        mutate_states=transform_state_umi_ego_to_umi,
    )
    report = s4.verify_lerobot_state_and_umi_ablation(ds)
    assert report["status"] == "PASS", report
    assert report["mode"] == "umi_ego"
    assert report["episodes"][0]["umi_left_identity_max_pos_err_m"] < 1e-6
    assert report["episodes"][0]["positive_z_all_frames"] is None
    bad = _write_synthetic_stage4_dataset(tmp_path / "mislabeled", mode="umi_ego", deploy_meta_overrides=defaults)
    assert s4.verify_lerobot_state_and_umi_ablation(bad)["status"] == "FAIL"


def test_synthetic_parquet_umi_ego_umi_and_mutations(tmp_path: Path) -> None:  # 测试合成 Parquet 数据集在合法与全套变异下的 Gate 4 判定
    pytest.importorskip("pyarrow")  # 未安装 PyArrow 时跳过本测试
    import pyarrow as pa  # 导入 PyArrow 构造变异表格
    import pyarrow.parquet as pq  # 导入 Parquet 读写模块

    ds_ego = _write_synthetic_stage4_dataset(tmp_path / "valid_ego", mode="umi_ego", ep_len=30)  # 生成 30 帧合法 umi_ego 数据集
    res_ego = s4.verify_lerobot_state_and_umi_ablation(ds_ego)  # 运行 Gate 4 核验
    assert res_ego["status"] == "PASS", f"Valid umi_ego failed: {res_ego}"  # 合法 umi_ego 数据集必须通过
    assert res_ego["pure_umi_ablation_slice"]["empty_cameras"] == 1  # 纯 UMI 消融切片应置空 1 个头部相机
    assert res_ego["pika_exporter_parity"]["status"] == "PASS"  # 与 Pika 导出器对齐核验应通过

    ds_umi = _write_synthetic_stage4_dataset(tmp_path / "valid_umi", mode="umi", ep_len=30)  # 生成 30 帧合法纯 umi 数据集
    res_umi = s4.verify_lerobot_state_and_umi_ablation(ds_umi)  # 运行 Gate 4 核验
    assert res_umi["status"] == "PASS", f"Valid pure umi failed: {res_umi}"  # 合法纯 umi 数据集必须通过
    assert res_umi["expected_state_format"] == "canonical_inter_hand_e_star_20d"  # 确认纯 umi 状态格式名匹配
    assert res_umi["pure_umi_ablation_slice"]["empty_cameras"] == 1  # 确认消融切片空相机计数为 1
    assert res_umi["episodes"][0]["umi_left_identity_max_pos_err_m"] < 1e-6  # 纯 umi 下左爪相对自身位置恒等于原点（误差 < 1e-6 m）

    bad_manifest_cases: list[tuple[str, str, dict[str, object]]] = [  # 枚举 17 类清单与 Schema 契约变异测试用例
        ("bad_state_fmt", "umi_ego", {"deploy_meta_overrides": {"expected_state_format": "raw_world_20d"}}),  # 错误状态格式标识
        ("bad_gripper_unit", "umi_ego", {"deploy_meta_overrides": {"gripper_unit": "normalized_01"}}),  # 旧版归一化夹爪单位被拒
        ("bad_mode", "umi_ego", {"deploy_meta_overrides": {"mode": "unknown_mode"}}),  # 非法数据模式名
        ("bad_deploy_state_dim", "umi_ego", {"deploy_meta_overrides": {"state_dim": 19}}),  # 部署元数据状态维度错为 19
        ("bad_deploy_rot6d_order", "umi_ego", {"deploy_meta_overrides": {"rotation_6d_order": "row_major"}}),  # 6D 旋转顺序错为行优先
        ("bad_state_dtype", "umi_ego", {"state_feat_overrides": {"dtype": "int64"}}),  # 状态特征数据类型错为 int64
        ("float64_over_float32_pq", "umi_ego", {"state_feat_overrides": {"dtype": "float64"}}),  # 元数据声称 float64 但 Parquet 实存 float32
        ("bad_total_frames", "umi_ego", {"info_overrides": {"total_frames": 999}}),  # info.json 总帧数与实际行数不符
        ("null_state_names", "umi_ego", {"state_feat_overrides": {"names": None}}),  # 状态特征分量名称列表缺失为 null
        ("null_action_names", "umi_ego", {"action_feat_overrides": {"names": None}}),  # 动作特征分量名称列表缺失为 null
        ("bad_cam_map", "umi_ego", {"deploy_meta_overrides": {"camera_feature_map": {"x": "y"}}}),  # 相机映射表与预期不符
        ("null_cam_desc", "umi_ego", {"extra_features": {"observation.images.base_0_rgb": None}}),  # 头部相机特征描述被置空
        ("action_dim_19", "umi_ego", {"action_dim_override": 19}),  # Parquet 动作列宽度截短为 19
        ("action_dim_21", "umi_ego", {"action_dim_override": 21}),  # Parquet 动作列宽度扩为 21
        ("shifted_episode_ids", "umi_ego", {"episode_indices_override": [1] * 8 + [2] * 8 + [3] * 8}),  # episode_index 未从 0 开始编号
        ("all_zero_global_index", "umi_ego", {"global_indices_override": [0] * 24}),  # 全局 index 未严格递增而全为 0
        (  # 纯 umi 模式不应泄露头部相机特征 base_0_rgb
            "umi_with_head_cam_leak",  # 用例标签：纯 UMI 泄露头部相机
            "umi",  # 纯 UMI 模式
            {"extra_features": {"observation.images.base_0_rgb": {"dtype": "video", "shape": [3, 480, 640]}}},  # 非法注入头部相机特征
        ),
    ]
    for tag, m, kwargs in bad_manifest_cases:  # 逐一构造并运行每个清单契约变异用例
        # 将参数字典解包传入合成数据集构造函数（忽略动态 kwargs 类型推断告警）
        ds_bad = _write_synthetic_stage4_dataset(tmp_path / tag, mode=m, ep_len=24, **kwargs)  # type: ignore[arg-type]
        res_bad = s4.verify_lerobot_state_and_umi_ablation(ds_bad, pika_exporter_path=None)  # 执行 Gate 4 清单契约检验
        assert res_bad["status"] == "FAIL", f"Manifest mutation {tag} unexpectedly passed!"  # 任意变异必须触发整体 FAIL
        assert res_bad["manifest_contract_passed"] is False  # 清单契约标志必须为 False
        assert len(res_bad["manifest_mismatches"]) >= 1  # 至少记录一条具体不匹配原因
        json.dumps(res_bad, allow_nan=False)  # 失败报告仍须可序列化为合法无 NaN JSON

    ds_len1 = _write_synthetic_stage4_dataset(tmp_path / "len1_ep", mode="umi_ego", ep_len=1)  # 构造仅 1 帧的退化 episode
    res_len1 = s4.verify_lerobot_state_and_umi_ablation(ds_len1, pika_exporter_path=None)  # 校验单帧 episode 应触发 FAIL
    assert res_len1["status"] == "FAIL"  # 数据集整体判定必须为 FAIL
    assert res_len1["episodes"][0]["status"] == "FAIL"  # 第 0 条单帧 episode 判定必须为 FAIL
    json.dumps(res_len1, allow_nan=False)  # 确保单帧失败报告无 NaN/Inf

    with pytest.raises(FileNotFoundError):  # 指定不存在的原始 episode 目录必须报错
        s4.verify_lerobot_state_and_umi_ablation(ds_ego, raw_episode_dir=tmp_path / "missing_raw_ep")  # 传入缺失 raw_episode_dir
    with pytest.raises(FileNotFoundError):  # 指定不存在的手眼标定 YAML 必须报错
        s4.verify_lerobot_state_and_umi_ablation(ds_ego, handeye_yaml=tmp_path / "missing_hy.yaml")  # 传入缺失 handeye_yaml

    for float_tag, ep_add, idx_add in (("float_ep_idx", 0.5, 0.0), ("float_global_idx", 0.0, 0.5)):  # 分别将 episode_index 或 index 篡改为 float64
        ds_flt = _write_synthetic_stage4_dataset(tmp_path / float_tag, mode="umi_ego", ep_len=24)  # 生成基础合法数据集
        pf_flt = ds_flt / "data" / "chunk-000" / "file-000.parquet"  # 定位 Parquet 文件路径
        t_orig = pq.read_table(pf_flt)  # 读取原表数据
        cols = {name: t_orig[name] for name in t_orig.column_names}  # 浅拷贝原表各列引用
        if ep_add:  # 将 episode_index 列替换为带 +0.5 小数偏移的 float64 列
            cols["episode_index"] = pa.array([float(v) + ep_add for v in t_orig["episode_index"].to_pylist()], type=pa.float64())
        if idx_add:  # 将全局 index 列替换为带 +0.5 小数偏移的 float64 列
            cols["index"] = pa.array([float(v) + idx_add for v in t_orig["index"].to_pylist()], type=pa.float64())
        pq.write_table(pa.table(cols), pf_flt)  # 用被污染的浮点索引列覆盖原 Parquet
        res_flt = s4.verify_lerobot_state_and_umi_ablation(ds_flt, pika_exporter_path=None)  # 执行 Gate 4 核验
        assert res_flt["status"] == "FAIL", f"{float_tag} unexpectedly passed!"  # 浮点索引列必须判 FAIL
        assert res_flt["manifest_contract_passed"] is False  # 清单契约检查标志必须为 False
        json.dumps(res_flt, allow_nan=False)  # 校验失败报告严格 JSON 合法性

    def _make_3ep_order_ds(tag: str, ep_seq: list[int]) -> Path:  # 构造 3-episode 顺序异常或交错的 Parquet 数据集
        ds_base = _write_synthetic_stage4_dataset(tmp_path / tag, mode="umi_ego", ep_len=12)  # 先生成 12 帧基础数据集
        pf = ds_base / "data" / "chunk-000" / "file-000.parquet"  # 定位数据分块文件
        t1 = pq.read_table(pf)  # 读取单 episode 的状态与动作
        s_one = t1["observation.state"].to_pylist()  # 提取 12 帧状态列表
        a_one = t1["action"].to_pylist()  # 提取 12 帧动作列表
        if len(ep_seq) == 3:  # 若为 3 段整块乱序（如 [0, 2, 1]）
            s_all = s_one * 3  # 重复拼接 3 份状态序列（共 36 帧）
            a_all = a_one * 3  # 重复拼接 3 份动作序列（共 36 帧）
            e_all = [ep_seq[0]] * 12 + [ep_seq[1]] * 12 + [ep_seq[2]] * 12  # 按指定乱序分配连续的 episode_index
        else:  # 否则构造 episode 1 与 episode 2 逐帧交错的非法布局
            s_all = s_one + s_one + s_one  # 拼接 3 份状态序列（共 36 帧）
            a_all = a_one + a_one + a_one  # 拼接 3 份动作序列（共 36 帧）
            e_all = [0] * 12 + [1 if i % 2 == 0 else 2 for i in range(24)]  # 后 24 帧交替写入 episode 1 与 2
        n_tot = len(s_all)  # 总帧数应为 36
        pq.write_table(  # 重写含乱序/交错 episode_index 的 Parquet 文件
            pa.table(  # 组装表格对象
                {
                    "observation.state": pa.array(s_all, type=pa.list_(pa.float32(), 20)),  # 36 行 20D 状态列
                    "action": pa.array(a_all, type=pa.list_(pa.float32(), 20)),  # 36 行 20D 动作列
                    "episode_index": pa.array(e_all, type=pa.int64()),  # 乱序或交错的 episode 编号列
                    "index": pa.array(list(range(n_tot)), type=pa.int64()),  # 保持递增的全局帧索引 0..35
                }
            ),
            pf,  # 覆盖写入原 Parquet 路径
        )
        info_p = ds_base / "meta" / "info.json"  # 定位 info.json 元数据文件
        info_j = json.loads(info_p.read_text(encoding="utf-8"))  # 读取 info.json 内容
        info_j["total_episodes"] = 3  # 更新总 episode 数为 3 以避免触发计数不符
        info_j["total_frames"] = n_tot  # 更新总帧数为 36
        info_p.write_text(json.dumps(info_j), encoding="utf-8")  # 写回更新后的 info.json
        st_p = ds_base / "meta" / "pi05_chunk_anchored_stats.json"  # 定位统计文件
        st_j = json.loads(st_p.read_text(encoding="utf-8"))  # 读取统计文件 JSON
        st_j["observation.state"]["count"] = [n_tot]  # 同步更新统计帧数 count 为 36
        st_j["_meta"]["num_segments"] = 3  # 同步更新统计片段数为 3
        st_j["_meta"]["num_state_frames"] = n_tot  # 同步更新状态帧数为 36
        st_p.write_text(json.dumps(st_j), encoding="utf-8")  # 写回统计文件
        return ds_base  # 返回构造完成的乱序数据集目录

    for ord_tag, ep_seq in (("swapped_ep_0_2_1", [0, 2, 1]), ("interleaved_ep_1_2", [0, 1, 2, 1])):  # 测试块级乱序与帧级交错两种情形
        ds_ord = _make_3ep_order_ds(ord_tag, ep_seq)  # 构造对应乱序数据集
        res_ord = s4.verify_lerobot_state_and_umi_ablation(ds_ord, pika_exporter_path=None)  # 执行 Gate 4 核验
        assert res_ord["status"] == "FAIL", f"{ord_tag} unexpectedly passed!"  # 乱序布局必须判定 FAIL
        assert res_ord["manifest_contract_passed"] is False  # 清单契约检查必须为 False
        assert any("contiguous runs" in m for m in res_ord["manifest_mismatches"])  # 错误消息须指出 episode 未按连续递增段存储
        json.dumps(res_ord, allow_nan=False)  # 报告须无 NaN/Inf

    bad_stats_cases: list[tuple[str, dict[str, object]]] = [  # 枚举 7 类状态统计量篡改用例
        ("nan_std", {"state_stats_overrides": {"std": [float("nan")] + [0.01] * 19}}),  # 标准差首维注入 NaN
        ("short_mean_19", {"state_stats_overrides": {"mean": [0.0] * 19}}),  # 均值向量长度错为 19
        ("bad_count", {"state_stats_overrides": {"count": [1234]}}),  # count 与实际 24 帧不符
        ("perturbed_mean", {"state_stats_overrides": {"mean": [0.9] * 20}}),  # 均值被整体篡改偏移
        ("perturbed_q01", {"state_stats_overrides": {"q01": [0.9] * 20}}),  # 1% 分位数被篡改
        ("perturbed_q99", {"state_stats_overrides": {"q99": [-0.9] * 20}}),  # 99% 分位数被篡改
        ("bool_in_min", {"state_stats_overrides": {"min": [True] + [0.0] * 19}}),  # min 数组混入布尔值 True
    ]
    for tag, kwargs in bad_stats_cases:  # 逐一执行统计量变异回归测试
        # 解包统计覆盖参数构造变异数据集（忽略动态 kwargs 类型推断）
        ds_bs = _write_synthetic_stage4_dataset(tmp_path / tag, mode="umi_ego", ep_len=24, **kwargs)  # type: ignore[arg-type]
        res_bs = s4.verify_lerobot_state_and_umi_ablation(ds_bs, pika_exporter_path=None)  # 触发统计量重算对比
        assert res_bs["status"] == "FAIL", f"Stats mutation {tag} unexpectedly passed!"  # 任意统计篡改必须触发 FAIL
        assert res_bs["state_stats_recompute_passed"] is False  # 统计重算一致性标志必须为 False
        assert len(res_bs["state_stats_mismatches"]) >= 1  # 必须给出至少一条不匹配原因
        json.dumps(res_bs, allow_nan=False)  # 确保报告可安全序列化为 JSON

    ds_umi_bool_stat = _write_synthetic_stage4_dataset(tmp_path / "umi_bool_zero_min", mode="umi", ep_len=24)  # 纯 umi 下左爪 X 最小值为精确 0.0
    st_path = ds_umi_bool_stat / "meta" / "pi05_chunk_anchored_stats.json"  # 定位统计文件路径
    st_json = json.loads(st_path.read_text(encoding="utf-8"))  # 读取统计 JSON
    assert st_json["observation.state"]["min"][0] == 0.0  # 确认第 0 维最小值原本为浮点 0.0
    st_json["observation.state"]["min"][0] = False  # 将 0.0 替换为 False 测试 Python 中 False == 0.0 的漏洞防护
    st_path.write_text(json.dumps(st_json), encoding="utf-8")  # 写回被污染的统计 JSON
    res_bool_stat = s4.verify_lerobot_state_and_umi_ablation(ds_umi_bool_stat, pika_exporter_path=None)  # 运行核验
    assert res_bool_stat["status"] == "FAIL"  # 必须拒绝 bool False 冒充 0.0
    assert res_bool_stat["state_stats_recompute_passed"] is False  # 统计重算标志必须为 False
    assert any("bool" in msg.lower() for msg in res_bool_stat["state_stats_mismatches"])  # 错误信息须明确指出 bool 类型非法
    json.dumps(res_bool_stat, allow_nan=False)  # 报告无 NaN/Inf

    def _shift_both_z_negative(st: np.ndarray) -> np.ndarray:  # 变异函数：将双臂 Z 坐标同时下移 1 m 至相机后方
        st[:, 2] -= 1.0  # 左臂位置 Z 减去 1.0 m
        st[:, 12] -= 1.0  # 右臂位置 Z 减去 1.0 m
        return st  # 返回变异后状态数组

    ds_negz = _write_synthetic_stage4_dataset(  # 构造双手均为负深度的 umi_ego 数据集
        tmp_path / "neg_z", mode="umi_ego", ep_len=24, mutate_states=_shift_both_z_negative  # 注入负深度变异
    )
    res_negz = s4.verify_lerobot_state_and_umi_ablation(ds_negz, pika_exporter_path=None)  # 运行 Gate 4 核验
    assert res_negz["status"] == "FAIL"  # 负深度必须判 FAIL
    assert res_negz["episodes"][0]["positive_z_all_frames"] is False  # 全帧正深度标志应为 False
    assert res_negz["episodes"][0]["handedness_ok"] is True  # 平移 Z 不改变左右手 X 顺序，手性仍为 True
    assert res_negz["episodes"][0]["inter_hand_closure_max_pos_err_m"] < 1e-4  # 刚性共同平移保持双手相对位置闭合不变
    json.dumps(res_negz, allow_nan=False)  # 报告无 NaN/Inf

    def _scale_rot6d_col0(st: np.ndarray) -> np.ndarray:  # 变异函数：将左臂 6D 旋转第一列长度放大 2 倍
        st[:, 3:6] *= 2.0  # 破坏第一列单位范数约束（索引 3..5）
        return st  # 返回变异后状态数组

    ds_bad_norm = _write_synthetic_stage4_dataset(  # 构造 6D 旋转列范数非法的数据集
        tmp_path / "rot6d_double_col0", mode="umi_ego", ep_len=24, mutate_states=_scale_rot6d_col0  # 注入列范数变异
    )
    res_bad_norm = s4.verify_lerobot_state_and_umi_ablation(ds_bad_norm, pika_exporter_path=None)  # 运行 Gate 4 核验
    assert res_bad_norm["status"] == "FAIL"  # 列范数异常必须判 FAIL
    assert res_bad_norm["episodes"][0]["max_rot6d_col_norm_err"] > 0.5  # 范数误差应约为 1.0（> 0.5）
    assert res_bad_norm["episodes"][0]["inter_hand_closure_max_pos_err_m"] < 1e-4  # Gram-Schmidt 正交化仍可恢复原方向使闭合误差极小
    json.dumps(res_bad_norm, allow_nan=False)  # 报告无 NaN/Inf

    def _oob_gripper(st: np.ndarray) -> np.ndarray:  # 变异函数：将第 3 帧左夹爪开合度设为越界值 1.35
        st[3, 9] = 1.35  # 破坏归一化夹爪 [0, 1] 边界约束
        return st  # 返回变异后状态数组

    ds_oob_g = _write_synthetic_stage4_dataset(tmp_path / "oob_grip", mode="umi_ego", ep_len=24, mutate_states=_oob_gripper)  # 生成夹爪越界数据集
    res_oob_g = s4.verify_lerobot_state_and_umi_ablation(ds_oob_g, pika_exporter_path=None)  # 运行 Gate 4 核验
    assert res_oob_g["status"] == "FAIL"  # 夹爪越界必须判 FAIL
    assert res_oob_g["episodes"][0]["gripper_in_01_all_frames"] is False  # 全帧夹爪在 [0, 1] 内标志应为 False
    json.dumps(res_oob_g, allow_nan=False)  # 报告无 NaN/Inf

    def _swap_state_grip(st: np.ndarray) -> np.ndarray:  # 变异函数：交换第 4 帧与第 16 帧的左夹爪状态
        st[4, 9], st[16, 9] = st[16, 9], st[4, 9]  # 破坏 state[t] 夹爪与 action[t-1] 夹爪的时间对齐
        return st  # 返回变异后状态数组

    ds_sg = _write_synthetic_stage4_dataset(tmp_path / "swap_state_grip", mode="umi_ego", ep_len=24, mutate_states=_swap_state_grip)  # 生成夹爪错帧数据集
    res_sg = s4.verify_lerobot_state_and_umi_ablation(ds_sg, pika_exporter_path=None)  # 运行 Gate 4 核验
    assert res_sg["status"] == "FAIL"  # 夹爪动作/状态错位必须判 FAIL
    assert res_sg["episodes"][0]["gripper_action_aligned_ok"] is False  # 夹爪对齐标志应为 False
    assert res_sg["episodes"][0]["action_vs_next_state_gripper_max_err"] > 0.005  # 动作与下一帧状态夹爪误差应超过 5 mm
    json.dumps(res_sg, allow_nan=False)  # 报告无 NaN/Inf

    def _swap_lr_10(arr: np.ndarray) -> np.ndarray:  # 变异函数：将状态或动作的左右臂 10D 半段整体对调
        arr[:, 0:10], arr[:, 10:20] = arr[:, 10:20].copy(), arr[:, 0:10].copy()  # 交换 [0:10] 左臂与 [10:20] 右臂
        return arr  # 返回对调后的数组

    ds_lr_swap = _write_synthetic_stage4_dataset(  # 同时对调状态与动作的左右臂构造手性翻转样本
        tmp_path / "lr_swap_handedness",  # 临时数据集目录名
        mode="umi_ego",  # 相机坐标系模式下可检出左右手颠倒
        ep_len=24,  # 24 帧长度
        mutate_states=_swap_lr_10,  # 对状态施加左右臂对调
        mutate_actions=_swap_lr_10,  # 对动作施加左右臂对调
    )
    res_lr_swap = s4.verify_lerobot_state_and_umi_ablation(ds_lr_swap, pika_exporter_path=None)  # 运行 Gate 4 核验
    assert res_lr_swap["status"] == "FAIL"  # 左右手颠倒必须判 FAIL
    assert res_lr_swap["episodes"][0]["handedness_ok"] is False  # 手性检查标志必须为 False
    json.dumps(res_lr_swap, allow_nan=False)  # 报告无 NaN/Inf

    def _corrupt_umi_inter_hand(st: np.ndarray) -> np.ndarray:  # 变异函数：篡改纯 umi 第 8 帧右手相对 X 位移 +8 cm
        st[8, 10] += 0.08  # 破坏双手相对位姿与动作序列间的闭合一致性
        return st  # 返回变异后状态数组

    ds_umi_bad_h = _write_synthetic_stage4_dataset(  # 构造纯 umi 双手闭合破坏样本
        tmp_path / "umi_bad_inter_hand", mode="umi", ep_len=24, mutate_states=_corrupt_umi_inter_hand  # 注入 8 cm 偏移
    )
    res_umi_bad_h = s4.verify_lerobot_state_and_umi_ablation(ds_umi_bad_h, pika_exporter_path=None)  # 运行 Gate 4 核验
    assert res_umi_bad_h["status"] == "FAIL"  # 双手闭合被破坏必须判 FAIL
    assert res_umi_bad_h["episodes"][0]["inter_hand_closure_max_pos_err_m"] > 0.05  # 闭合误差应大于 5 cm
    json.dumps(res_umi_bad_h, allow_nan=False)  # 报告无 NaN/Inf

    def _corrupt_umi_left_id_preserve_H(st: np.ndarray) -> np.ndarray:  # 变异函数：双手 X 同步平移 +2 cm 以保持相对位移却破坏左爪恒等原点
        st[:, 0] += 0.02  # 左臂 X 偏离 0（违背纯 umi 左爪系原点约束）
        st[:, 10] += 0.02  # 右臂 X 同步加 0.02 m 使双手相对差看似不变
        return st  # 返回变异后状态数组

    ds_umi_bad_l = _write_synthetic_stage4_dataset(  # 构造仅破坏纯 umi 左爪恒等原点约束的样本
        tmp_path / "umi_bad_left_id", mode="umi", ep_len=24, mutate_states=_corrupt_umi_left_id_preserve_H  # 注入平移偏移
    )
    res_umi_bad_l = s4.verify_lerobot_state_and_umi_ablation(ds_umi_bad_l, pika_exporter_path=None)  # 运行 Gate 4 核验
    assert res_umi_bad_l["status"] == "FAIL"  # 违反左爪恒等性必须判 FAIL
    assert res_umi_bad_l["episodes"][0]["umi_left_identity_max_pos_err_m"] > 0.01  # 左爪恒等位置误差应约为 0.02 m（> 0.01 m）
    assert res_umi_bad_l["episodes"][0]["inter_hand_closure_max_pos_err_m"] < 1e-4  # 确认双手闭合误差仍极小（验证独立检测生效）
    json.dumps(res_umi_bad_l, allow_nan=False)  # 报告无 NaN/Inf


# ---------------------------------------------------------------------------
# 7. 真实 episode3、真实 LeRobot 数据集、内参/外参变异与 Rerun .rrd 测试
# ---------------------------------------------------------------------------


def test_real_lerobot_dataset_exporter_parity_and_episode3_reprojection(tmp_path: Path) -> None:  # 测试真实数据集与导出器对齐、episode3 重投影及变异拦截
    pytest.importorskip("pyarrow")  # 未安装 PyArrow 时跳过本测试
    yaml = pytest.importorskip("yaml")  # 未安装 PyYAML 时跳过本测试
    if not (s4.DEFAULT_LEROBOT_DATASET.is_dir() and s4.DEFAULT_RAW_EPISODE.is_dir() and s4.DEFAULT_HANDEYE_YAML.is_file()):  # 检查真实数据与外参文件是否齐全
        pytest.skip("Real episode3 / handeye / exported LeRobot dataset not present")  # 缺少真实资产时跳过而非误报失败

    raw_once = s4._load_raw_episode_with_head(s4.DEFAULT_RAW_EPISODE)  # 一次性加载真实 episode3 双臂及头部原始序列以复用
    g3 = s4.verify_real_episode_reprojection_and_chest_mapping(  # 执行 Gate 3 真实重投影与胸前映射核验
        s4.DEFAULT_RAW_EPISODE,  # 真实原始录制目录
        s4.DEFAULT_HANDEYE_YAML,  # 真实手眼标定外参 YAML
        out_contact_sheet=tmp_path / "reproj_grid.jpg",  # 输出重投影拼图至临时目录
        raw_data=raw_once,  # 复用已加载的原始序列避免重复读盘
    )
    assert g3["status"] == "PASS"  # Gate 3 应整体通过
    assert g3["visual_reprojection_signoff_status"] == "PENDING_DUAL_LH_RECAL"  # 视觉重投影人工签核仍待双基站重标定
    assert g3["intrinsics_vs_handeye_yaml"]["status"] == "PASS"  # 录制内参须与标定 YAML 中的 d405_intrinsics 一致
    assert g3["synthetic_reprojection_accuracy"]["status"] == "PASS"  # 合成重投影精度自检须通过
    assert g3["handedness_check"]["status"] == "PASS"  # 左右手在相机系中的手性顺序须正确
    assert g3["arms"]["left"]["positive_z_fraction"] == 1.0  # 左手全帧须位于相机前方（Z > 0）
    assert g3["arms"]["right"]["positive_z_fraction"] == 1.0  # 右手全帧须位于相机前方（Z > 0）
    assert g3["stage5_workspace_semantics"]["stage5_ws_enforced_on"] == "wrist_flange_T_B_robot"  # Stage 5 工作空间包络作用于腕部法兰 T_B_robot
    assert g3["autolife_chest_mapping_ergonomic"]["wrist_flange"]["right"]["within_stage5_default_ws_fraction"] < 0.85  # 确认真实腕法兰右臂并非 100% 落入默认包络
    assert Path(g3["contact_sheet"]["path"]).is_file()  # 确认重投影拼图 JPG 文件已生成
    assert g3["contact_sheet"]["banner_fits_without_clip"] is True  # 确认拼图顶部横幅文字未裁剪
    assert g3["contact_sheet"]["all_selected_margin_clean"] is True  # 确认所有抽样帧均满足边距干净要求
    assert g3["known_calibration_diagnostic_status"]["date"] == "2026-12-19"  # 校验已知标定诊断状态日期锚点

    raw_bad_k = dict(raw_once)  # 浅拷贝原始序列用于注入内参偏移变异
    bad_intr = {**raw_once["intrinsics"], "K": raw_once["intrinsics"]["K"].copy()}  # 复制内参矩阵 K 以防污染 raw_once
    bad_intr["K"][1, 2] += 80.0  # 将主点纵坐标 cy 偏移 +80 px 模拟内参失配
    raw_bad_k["intrinsics"] = bad_intr  # 替换变异内参
    g3_bad_k = s4.verify_real_episode_reprojection_and_chest_mapping(  # 使用篡改内参重跑 Gate 3
        s4.DEFAULT_RAW_EPISODE,  # 原始目录路径
        s4.DEFAULT_HANDEYE_YAML,  # 未篡改的手眼标定 YAML
        raw_data=raw_bad_k,  # 传入含错误 cy 的原始数据
    )
    assert g3_bad_k["status"] == "FAIL"  # 内参不一致必须触发 Gate 3 FAIL
    assert g3_bad_k["intrinsics_vs_handeye_yaml"]["status"] == "FAIL"  # 内参对比子检查必须判 FAIL

    ext_payload = yaml.safe_load(s4.DEFAULT_HANDEYE_YAML.read_text(encoding="utf-8"))  # 读取真实手眼外参 YAML 字典
    T_orig = np.asarray(ext_payload["T_tracker_to_camera_h_color_optical"]["matrix_4x4"], dtype=np.float64)  # 提取原始 4×4 外参矩阵
    T_flip = T_orig @ s23.make_se3(s21.rpy_to_rotmat(0.0, 0.0, math.radians(180.0)), (0.0, 0.0, 0.0))  # 绕光轴旋转 180° 翻转图像左右手性
    ext_payload["T_tracker_to_camera_h_color_optical"]["matrix_4x4"] = T_flip.tolist()  # 写回翻转后的 4×4 矩阵
    ext_payload["T_tracker_to_camera_h_color_optical"]["quaternion_xyzw"] = s21.rotmat_to_quat_xyzw(T_flip[:3, :3]).tolist()  # 同步更新四元数以通过 SE(3) 自洽检查
    hy_flip = tmp_path / "flipped_handeye.yaml"  # 临时翻转外参文件路径
    hy_flip.write_text(yaml.safe_dump(ext_payload), encoding="utf-8")  # 写入翻转外参 YAML
    g3_flip = s4.verify_real_episode_reprojection_and_chest_mapping(  # 用翻转外参重跑 Gate 3
        s4.DEFAULT_RAW_EPISODE,  # 原始录制目录
        hy_flip,  # 翻转 180° 的错误手眼 YAML
        raw_data=raw_once,  # 复用真实原始序列
    )
    assert g3_flip["status"] == "FAIL"  # 手性翻转必须触发 Gate 3 FAIL
    assert g3_flip["handedness_check"]["status"] == "FAIL"  # 手性核验子项必须判 FAIL

    ext_no_intr = yaml.safe_load(s4.DEFAULT_HANDEYE_YAML.read_text(encoding="utf-8"))  # 重新加载真实外参 YAML
    ext_no_intr.pop("d405_intrinsics", None)  # 删除 d405_intrinsics 字段模拟缺失内参快照
    hy_no_intr = tmp_path / "no_d405_intrinsics.yaml"  # 临时缺失内参 YAML 路径
    hy_no_intr.write_text(yaml.safe_dump(ext_no_intr), encoding="utf-8")  # 写出缺失内参的 YAML
    g3_no_intr = s4.verify_real_episode_reprojection_and_chest_mapping(  # 用缺失内参 YAML 重跑 Gate 3
        s4.DEFAULT_RAW_EPISODE,  # 原始录制目录
        hy_no_intr,  # 缺失 d405_intrinsics 的 YAML
        raw_data=raw_once,  # 复用真实原始序列
    )
    assert g3_no_intr["status"] == "FAIL"  # 缺失内参快照必须触发 Gate 3 FAIL
    assert g3_no_intr["intrinsics_vs_handeye_yaml"]["status"] == "FAIL"  # 内参对比子项必须判 FAIL

    raw_one_off = dict(raw_once)  # 浅拷贝原始序列用于构造单帧 99.9% 边界样本
    T_hC_real = s4.load_ego_extrinsics_se3(s4.DEFAULT_HANDEYE_YAML)  # 加载真实头部外参矩阵 T_hC
    T_el_one = [T.copy() for T in raw_once["T_W_El"]]  # 深拷贝左手位姿序列列表
    # 将第 176 帧左末端沿相机光轴前推 0.35 m 以触发越界/异常占比测试（精确到 1/728 ≈ 0.1%）
    T_el_one[176][:3, 3] = T_el_one[176][:3, 3] + 0.35 * (raw_once["T_W_head"][176] @ T_hC_real)[:3, 2]
    raw_one_off["T_W_El"] = T_el_one  # 替换左手轨迹列表
    g3_one = s4.verify_real_episode_reprojection_and_chest_mapping(  # 重跑 Gate 3 获取 99.9% 占比文案
        s4.DEFAULT_RAW_EPISODE, s4.DEFAULT_HANDEYE_YAML, raw_data=raw_one_off  # 传入含单帧偏移的序列
    )
    assert "L 99.9%" in g3_one["stage5_workspace_semantics"]["note"]  # 验证说明文本未四舍五入冒充 100%
    rep_one = s4.verify_stage_4_state_alignment(  # 生成离线基础报告模板用于 SVG 渲染测试
        handeye_yaml=None,  # 忽略真实外参
        raw_episode_dir=None,  # 忽略真实 episode
        lerobot_dataset_dir=None,  # 忽略真实数据集
        live_joints_json=None,  # 忽略真实关节快照
        live_eef_json=None,  # 忽略真实末端快照
        allow_offline_synthetic=True,  # 开启离线合成模式
    )
    rep_one["gate_3_reprojection_and_chest_mapping"] = g3_one  # 注入含 L 99.9% 占比的 Gate 3 结果
    svg_one = s4.generate_stage_4_proof_svg(tmp_path / "proof_999.svg", rep_one)  # 生成 SVG 证明图
    svg_one_txt = svg_one.read_text(encoding="utf-8")  # 读取 SVG XML 文本
    assert "(99.9%/100%)" in svg_one_txt  # 断言 SVG 精确显示 "(99.9%/100%)"
    assert "(100%/100%)" not in svg_one_txt  # 禁止误显示为 "(100%/100%)"

    g4 = s4.verify_lerobot_state_and_umi_ablation(  # 对真实导出 LeRobot 数据集运行 Gate 4 全量核验
        s4.DEFAULT_LEROBOT_DATASET,  # 真实 LeRobot 数据集目录
        raw_episode_dir=s4.DEFAULT_RAW_EPISODE,  # 真实 episode3 源目录用于导出一致性对齐
        handeye_yaml=s4.DEFAULT_HANDEYE_YAML,  # 真实手眼外参 YAML
    )
    assert g4["status"] == "PASS"  # 真实数据集必须通过 Gate 4
    assert g4["total_frames"] == 1885  # 确认导出数据集总帧数为 1885
    assert g4["manifest_contract_passed"] is True  # 清单契约核验通过
    assert g4["state_stats_recompute_passed"] is True  # float64 状态统计重算一致
    assert g4["pure_umi_ablation_slice"]["status"] == "PASS"  # 纯 UMI 消融切片核验通过
    assert g4["pure_umi_ablation_slice"]["empty_cameras"] == 1  # 纯 UMI 消融置空 1 个头部相机
    assert g4["pika_exporter_parity"]["status"] == "PASS"  # 与 Pika 导出器对齐核验通过
    assert g4["pika_exporter_parity"]["parquet_ep0_vs_recomputed_max_abs_diff"] < 1e-6  # ep0 与重算最大绝对误差小于 1e-6

    ds_727 = _write_synthetic_stage4_dataset(tmp_path / "trunc_727", mode="umi_ego", ep_len=727)  # 构造比真实 728 帧少 1 帧的截断数据集
    g4_727 = s4.verify_lerobot_state_and_umi_ablation(  # 与真实 728 帧 episode3 对齐检查
        ds_727,  # 727 帧截断数据集
        raw_episode_dir=s4.DEFAULT_RAW_EPISODE,  # 真实 728 帧 episode3
        handeye_yaml=s4.DEFAULT_HANDEYE_YAML,  # 真实手眼标定 YAML
    )
    assert g4_727["status"] == "FAIL"  # 帧数截断必须判 FAIL
    assert g4_727["pika_exporter_parity"]["status"] == "FAIL"  # 导出对齐子项必须判 FAIL
    assert "727" in str(g4_727["pika_exporter_parity"]["parquet_ep0_mismatch_reason"])  # 失败原因须包含实际帧数 727

    def _inject_nan_grip(st: np.ndarray) -> np.ndarray:  # 变异函数：在第 10 帧左夹爪位置注入 NaN
        st[10, 9] = np.nan  # 破坏有限数值约束
        return st  # 返回含 NaN 的状态数组

    ds_nan_728 = _write_synthetic_stage4_dataset(  # 构造同长度 728 帧但含 NaN 的数据集
        tmp_path / "nan_728", mode="umi_ego", ep_len=728, mutate_states=_inject_nan_grip  # 注入 NaN 变异
    )
    g4_nan_728 = s4.verify_lerobot_state_and_umi_ablation(  # 与真实 episode3 对齐检查
        ds_nan_728,  # 含 NaN 的 728 帧数据集
        raw_episode_dir=s4.DEFAULT_RAW_EPISODE,  # 真实 episode3
        handeye_yaml=s4.DEFAULT_HANDEYE_YAML,  # 真实手眼标定 YAML
    )
    assert g4_nan_728["status"] == "FAIL"  # 含 NaN 必须判 FAIL
    assert g4_nan_728["pika_exporter_parity"]["status"] == "FAIL"  # 导出对齐子项必须判 FAIL
    assert g4_nan_728["pika_exporter_parity"]["parquet_ep0_vs_recomputed_max_abs_diff"] is None  # NaN 误差必须报告为 None 而非非法 JSON NaN
    json.dumps(g4_nan_728, allow_nan=False)  # 严格校验报告不含 NaN/Inf

    ds_umi_728 = _write_synthetic_stage4_dataset(tmp_path / "unrelated_umi_728", mode="umi", ep_len=728)  # 构造同长度但与 episode3 无关的纯 umi 数据集
    g4_umi_728 = s4.verify_lerobot_state_and_umi_ablation(  # 与真实 episode3 做纯 umi 模式对齐检查
        ds_umi_728,  # 无关合成纯 umi 数据集
        raw_episode_dir=s4.DEFAULT_RAW_EPISODE,  # 真实 episode3
    )
    assert g4_umi_728["status"] == "FAIL"  # 轨迹内容不匹配必须判 FAIL
    assert g4_umi_728["pika_exporter_parity"]["status"] == "FAIL"  # 导出对齐子项必须判 FAIL
    assert g4_umi_728["pika_exporter_parity"]["parquet_ep0_vs_recomputed_max_abs_diff"] > 1e-3  # 最大绝对误差应显著大于 1e-3


def test_generate_stage_4_rerun_when_installed(tmp_path: Path) -> None:  # 当安装 Rerun 与 OpenCV 时测试 .rrd 可视化产物生成
    pytest.importorskip("rerun")  # 未安装 rerun-sdk 时跳过
    pytest.importorskip("cv2")  # 未安装 OpenCV 时跳过
    if not (s4.DEFAULT_RAW_EPISODE.is_dir() and s4.DEFAULT_HANDEYE_YAML.is_file()):  # 检查真实 episode3 与手眼外参是否存在
        pytest.skip("Real episode3 / handeye YAML not present")  # 缺少真实文件时跳过
    info = s4.generate_stage_4_rerun(  # 生成抽帧后的精简 Rerun .rrd 日志文件
        tmp_path / "mini_s4.rrd",  # 临时输出 .rrd 路径
        raw_episode_dir=s4.DEFAULT_RAW_EPISODE,  # 真实 episode3 目录
        handeye_yaml=s4.DEFAULT_HANDEYE_YAML,  # 真实手眼外参 YAML
        stride=60,  # 每 60 帧采样 1 帧以缩短测试耗时
        include_video=False,  # 关闭视频写入保持单测轻量
    )
    assert Path(info["rrd_path"]).is_file()  # 确认 .rrd 文件成功落盘
    assert info["logged_frames"] >= 10  # 728/60 抽样后至少应记录 10 帧


def test_p1_2_external_isolation_blocks_lazy_import_from_third_party_sys_path(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """P1-2: external safety package lacking an isolated package must NOT borrow it from another sys.path dir during yield."""
    import robot_safety as orig_rs_mod
    import se3_math as orig_se3_mod
    import virtual_camera as orig_vc_mod

    ext_a = tmp_path / "ext_a_no_virtual_camera"
    for pkg in (
        "se3_math",
        "rigid_body",
        "relative_pose",
        "embodiment_specs",
        "device_connect",
        "gripper_mapping",
        "policy_contract",
        "robot_safety",
    ):
        shutil.copytree(
            EXP_ROOT / pkg,
            ext_a / pkg,
            ignore=shutil.ignore_patterns("__pycache__", "tests"),
        )
    parsers_py = ext_a / "robot_safety" / "ros2_parsers.py"
    parsers_src = parsers_py.read_text(encoding="utf-8")
    target_line = "    eef = parse_eef_pose_payload(eef_payload)\n"
    assert target_line in parsers_src
    parsers_py.write_text(
        parsers_src.replace(
            target_line,
            "    import virtual_camera  # noqa: F401\n" + target_line,
            1,
        ),
        encoding="utf-8",
    )

    ext_b = tmp_path / "ext_b_has_virtual_camera"
    shutil.copytree(
        EXP_ROOT / "virtual_camera",
        ext_b / "virtual_camera",
        ignore=shutil.ignore_patterns("__pycache__", "tests"),
    )

    monkeypatch.syspath_prepend(str(ext_b))
    orig_sys_path = list(sys.path)
    orig_meta_path = list(sys.meta_path)

    with pytest.raises(ModuleNotFoundError, match="virtual_camera"):
        s4.verify_autolife_head_camera_and_live_snapshot(
            live_joints_json=s4.DEFAULT_LIVE_JOINTS_JSON,
            live_eef_json=s4.DEFAULT_LIVE_EEF_JSON,
            robot_safety_path=ext_a / "robot_safety" / "safe_executor.py",
        )

    assert sys.modules.get("robot_safety") is orig_rs_mod
    assert sys.modules.get("se3_math") is orig_se3_mod
    assert sys.modules.get("virtual_camera") is orig_vc_mod
    assert sys.path == orig_sys_path
    assert sys.meta_path == orig_meta_path
