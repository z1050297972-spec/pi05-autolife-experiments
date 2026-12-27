#!/usr/bin/env python3
"""Stage 4 自动化单元测试与变异回归测试（纯 NumPy 用例兼容系统 pytest，Parquet/Rerun 用例在 lerobot 环境全量执行）。"""

from __future__ import annotations  # 启用延迟类型注解求值

import json  # 读写 JSON 报告、真机快照与数据集元数据
import math  # 角度与弧度转换等数学函数
from pathlib import Path  # 跨平台路径对象与文件操作
import shutil  # 复制隔离测试所需的源码目录树
import sys  # 访问并校验 sys.modules / sys.path / sys.meta_path 隔离状态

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
import policy_contract as pc
from verification.e2e_sim.dataset_episode_loader import build_synthetic_e2e_episode
from verification.paths import EXP_ROOT, HANDEYE_YAML, LIVE_SNAPSHOT_JOINTS_JSON, LIVE_SNAPSHOT_EEF_JSON, URDF_PATH
from virtual_camera import load_camera_intrinsics, load_ego_extrinsics_se3
from verification.stage_audits import (  # 导入各阶段审计与 Stage 4 内部子模块
    orientation_cli as s21,  # Stage 2.1 朝向/URDF 运动学与测地角模块
    se3_arc_cli as s23,  # Stage 2.3 SE(3) 构造与合法性校验模块
    state_cli as s4,
    head_calibration_audit as s4_g2,  # Stage 4 门禁 2：头部相机外参 FK 核验模块
)


# ---------------------------------------------------------------------------
# 1. AutoLife 前额相机光学系 R_LINK_FROM_OPTICAL 与真机快照零截断验证
# ---------------------------------------------------------------------------


def test_autolife_head_camera_optical_axes_and_live_snapshot(  # 测试前额相机光学轴定义与真机快照零截断校验
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch  # 临时目录与猴子补丁 fixture
) -> None:  # 无返回值，通过断言验证
    R_z90 = s21.rpy_to_rotmat(0.0, 0.0, math.radians(90.0))  # 构造绕 Z 轴旋转 +90 度的基准旋转矩阵
    assert s21.geodesic_angle_deg(s4_g2.R_LINK_FROM_OPTICAL, R_z90) < 1e-12  # 验证光学系到连杆系旋转精确等于 R_z(+90°)
    orth = so3_orthogonality_metrics(s4_g2.R_LINK_FROM_OPTICAL)  # 计算旋转矩阵的正交性与行列式误差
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
    assert live["both_wrists_positive_depth"] is True
    assert live["left_wrist_left_of_optical_axis"] is True
    assert live["right_wrist_right_of_optical_axis"] is True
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
    kin_over = s21.load_urdf_kinematics(URDF_PATH)
    joints_over = json.loads(LIVE_SNAPSHOT_JOINTS_JSON.read_text(encoding="utf-8"))
    eef_over = json.loads(LIVE_SNAPSHOT_EEF_JSON.read_text(encoding="utf-8"))
    joints_over["neck_joint_state"]["position"][1] = -46.762921
    q_over = s21.parse_autolife_joints_status(joints_over)
    T_head_over = kin_over.fk("Link_Neck_Yaw_to_Head", q_over, base_link=s4_g2.DEFAULT_BASE_LINK)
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

    def _buggy_minus55_cam(urdf_path=URDF_PATH, neck_deg=(0.0, 0.0, 0.0), **kw):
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
    joints_base = json.loads(LIVE_SNAPSHOT_JOINTS_JSON.read_text(encoding="utf-8"))  # 读取默认真机关节快照 JSON
    eef_base = json.loads(LIVE_SNAPSHOT_EEF_JSON.read_text(encoding="utf-8"))  # 读取默认真机末端位姿快照 JSON
    joints_base["neck_joint_state"]["position"][1] = -45.0005  # 将颈俯仰设置为刚好越限 0.0005° 的边界值
    q_edge = s21.parse_autolife_joints_status(joints_base)  # 解析修改后的关节角字典
    kin = s21.load_urdf_kinematics(URDF_PATH)  # 加载 AutoLife 机器人 URDF 运动学模型
    T_head_edge = kin.fk("Link_Neck_Yaw_to_Head", q_edge, base_link=s4_g2.DEFAULT_BASE_LINK)  # 计算边界颈角下的头部连杆正运动学变换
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
    if HANDEYE_YAML.is_file():  # 若仓库存在默认手眼标定 YAML 则验证其 SE(3) 合法性
        T = load_ego_extrinsics_se3(HANDEYE_YAML)  # 加载 Tracker 到前额相机光学系的 4x4 外参矩阵
        assert T.shape == (4, 4)  # 确认矩阵形状为 4×4
        s23.validate_se3(T)  # 严格校验其属于合法 SE(3) 群元素

    with pytest.raises(FileNotFoundError):  # 缺失 YAML 文件必须抛出 FileNotFoundError
        load_ego_extrinsics_se3(tmp_path / "missing.yaml")  # 传入不存在的手眼外参路径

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
            load_ego_extrinsics_se3(p)  # 触发外参解析与校验

    with pytest.raises(FileNotFoundError):  # 缺失相机内参 JSON 必须抛出 FileNotFoundError
        load_camera_intrinsics(tmp_path / "missing_cam.json")  # 传入不存在的内参文件路径
    bad_cam = tmp_path / "bad_cam.json"  # 临时非法内参 JSON 路径
    bad_cam.write_text(  # 写入焦距 fx=0 的退化相机内参
        # K[0,0]=0 表示水平焦距无效，应被内参校验拒绝
        json.dumps({"K": [0, 0, 320, 0, 400, 240, 0, 0, 1], "D": [0, 0, 0, 0, 0], "width": 640, "height": 480}),
        encoding="utf-8",  # 使用 UTF-8 编码写入
    )
    with pytest.raises(ValueError):  # 非法相机内参必须抛出 ValueError
        load_camera_intrinsics(bad_cam)  # 触发内参解析与合法性校验


def test_strict_paths_offline_opt_in_and_report(tmp_path: Path) -> None:  # 测试严格路径缺失报错、外部隔离加载与离线模式
    with pytest.raises(FileNotFoundError):  # 不存在的原始 episode 目录必须直接报错
        s4.verify_stage_4_state_alignment(  # 调用 Stage 4 总入口校验缺失 raw_episode_dir
            raw_episode_dir=tmp_path / "missing_ep",  # 指向不存在的原始录制目录
            lerobot_dataset_dir=None,  # 忽略 LeRobot 数据集目录
            allow_offline_synthetic=True,  # 允许离线合成模式以免误触另一条报错路径
        )
    with pytest.raises(FileNotFoundError):  # 不存在的 LeRobot 数据集目录必须直接报错
        s4.verify_stage_4_state_alignment(  # 调用 Stage 4 总入口校验缺失 lerobot_dataset_dir
            raw_episode_dir=None,  # 忽略原始录制目录
            lerobot_dataset_dir=tmp_path / "missing_ds",  # 指向不存在的数据集目录
            allow_offline_synthetic=True,  # 开启离线合成模式以隔离路径检查
        )
    with pytest.raises(FileNotFoundError):  # 不存在的 URDF 模型文件必须直接报错
        s4.verify_stage_4_state_alignment(  # 调用 Stage 4 总入口校验缺失 urdf_path
            urdf_path=tmp_path / "missing.urdf",  # 指向不存在的 URDF 文件
            raw_episode_dir=None,  # 忽略原始录制目录
            lerobot_dataset_dir=None,  # 忽略 LeRobot 数据集目录
            allow_offline_synthetic=True,  # 开启离线合成模式以隔离路径检查
        )
    with pytest.raises(FileNotFoundError):  # 不存在的 Pika 导出脚本路径必须直接报错
        s4.verify_stage_4_state_alignment(  # 调用 Stage 4 总入口校验缺失 pika_exporter_path
            raw_episode_dir=None,  # 忽略原始录制目录
            lerobot_dataset_dir=None,  # 忽略 LeRobot 数据集目录
            pika_exporter_path=tmp_path / "missing_exporter.py",  # 指向不存在的导出脚本
            allow_offline_synthetic=True,  # 开启离线合成模式以隔离路径检查
        )
    with pytest.raises(FileNotFoundError):  # 不存在的 robot_safety 脚本路径必须直接报错
        s4.verify_stage_4_state_alignment(  # 调用 Stage 4 总入口校验缺失 robot_safety_path
            raw_episode_dir=None,  # 忽略原始录制目录
            lerobot_dataset_dir=None,  # 忽略 LeRobot 数据集目录
            robot_safety_path=tmp_path / "missing_safety.py",  # 指向不存在的安全模块文件
            allow_offline_synthetic=True,  # 开启离线合成模式以隔离路径检查
        )

    # P1-02 回归：传入非安全包文件（如 README.md）必须抛 ValueError；外部副本须隔离 se3_math/ 与 robot_safety/
    with pytest.raises(ValueError, match="Invalid robot safety path"):  # Gate 2 必须拒绝非法 robot_safety_path
        s4.verify_autolife_head_camera_and_live_snapshot(  # 测试 Gate 2 入口的非法路径拦截
            live_joints_json=LIVE_SNAPSHOT_JOINTS_JSON if LIVE_SNAPSHOT_JOINTS_JSON.is_file() else None,  # 仅在默认关节快照存在时传入
            live_eef_json=LIVE_SNAPSHOT_EEF_JSON if LIVE_SNAPSHOT_EEF_JSON.is_file() else None,  # 仅在默认末端快照存在时传入
            robot_safety_path=EXP_ROOT / "README.md",  # 故意传入非 Python 安全包文件 README.md
        )
    with pytest.raises(ValueError, match="Invalid robot safety path"):  # 总入口同样必须拒绝非法 robot_safety_path
        s4.verify_stage_4_state_alignment(  # 测试 Stage 4 总入口的非法路径拦截
            raw_episode_dir=None,  # 忽略原始录制目录
            lerobot_dataset_dir=None,  # 忽略 LeRobot 数据集目录
            live_joints_json=None,  # 忽略真机关节快照
            live_eef_json=None,  # 忽略真机末端快照
            robot_safety_path=EXP_ROOT / "README.md",  # 故意传入 README.md
            allow_offline_synthetic=True,  # 允许离线合成模式以专注验证安全路径检查
        )
    if LIVE_SNAPSHOT_JOINTS_JSON.is_file() and LIVE_SNAPSHOT_EEF_JSON.is_file():
        orig_rs_mod = sys.modules.get("robot_safety")
        orig_se3_mod = sys.modules.get("se3_math")
        orig_sys_path = list(sys.path)
        safety_dep_pkgs = (
            ("core/se3_math", "se3_math"),
            ("core/rigid_body", "rigid_body"),
            ("core/relative_pose", "relative_pose"),
            ("embodiment/embodiment_specs", "embodiment_specs"),
            ("embodiment/device_connect", "device_connect"),
            ("embodiment/gripper_mapping", "gripper_mapping"),
            ("policy/policy_contract", "policy_contract"),
            ("robot_ops/robot_safety", "robot_safety"),
        )

        ext_full_root = tmp_path / "ext_s4_repo_full"
        for src_rel, pkg in safety_dep_pkgs:
            shutil.copytree(
                EXP_ROOT / src_rel,
                ext_full_root / pkg,
                ignore=shutil.ignore_patterns("__pycache__", "tests"),
            )
        g2_ext = s4.verify_autolife_head_camera_and_live_snapshot(
            live_joints_json=LIVE_SNAPSHOT_JOINTS_JSON,
            live_eef_json=LIVE_SNAPSHOT_EEF_JSON,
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
        for src_rel, pkg in safety_dep_pkgs:
            if pkg != "se3_math":
                shutil.copytree(
                    EXP_ROOT / src_rel,
                    ext_no_se3 / pkg,
                    ignore=shutil.ignore_patterns("__pycache__", "tests"),
                )
        with pytest.raises(ModuleNotFoundError, match="se3_math"):
            s4.verify_autolife_head_camera_and_live_snapshot(
                live_joints_json=LIVE_SNAPSHOT_JOINTS_JSON,
                live_eef_json=LIVE_SNAPSHOT_EEF_JSON,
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
        for src_rel, pkg in safety_dep_pkgs:
            if pkg != "se3_math":
                shutil.copytree(
                    EXP_ROOT / src_rel,
                    ext_bad_se3 / pkg,
                    ignore=shutil.ignore_patterns("__pycache__", "tests"),
                )
        with pytest.raises(ImportError):
            s4.verify_autolife_head_camera_and_live_snapshot(
                live_joints_json=LIVE_SNAPSHOT_JOINTS_JSON,
                live_eef_json=LIVE_SNAPSHOT_EEF_JSON,
                robot_safety_path=ext_bad_se3 / "robot_safety" / "safe_executor.py",
            )
        assert sys.modules.get("robot_safety") is orig_rs_mod
        assert sys.modules.get("se3_math") is orig_se3_mod
        assert sys.path == orig_sys_path

    with pytest.raises(ValueError):  # 未显式允许离线合成模式且全为空输入时必须拒绝
        s4.verify_stage_4_state_alignment(  # 调用 Stage 4 总入口测试默认非离线保护
            raw_episode_dir=None,  # 未传原始录制目录
            lerobot_dataset_dir=None,  # 未传 LeRobot 数据集目录
        )

    with pytest.raises(FileNotFoundError):  # CLI 传入不存在的 --raw-episode 必须抛出 FileNotFoundError
        s4.main(["--raw-episode", str(tmp_path / "no_ep"), "--out-report", str(tmp_path / "r.json")])  # 触发 CLI 原始目录存在性检查
    with pytest.raises(FileNotFoundError):  # CLI 传入不存在的 --lerobot-dataset 必须抛出 FileNotFoundError
        s4.main(["--lerobot-dataset", str(tmp_path / "no_ds"), "--out-report", str(tmp_path / "r.json")])  # 触发 CLI 数据集目录存在性检查

    rep = s4.verify_stage_4_state_alignment(  # 显式开启离线合成模式运行 Stage 4 完整核验
        raw_episode_dir=None,  # 不读取真实原始 episode
        lerobot_dataset_dir=None,  # 不读取真实数据集
        live_joints_json=None,  # 不读取真实关节快照
        live_eef_json=None,  # 不读取真实末端快照
        allow_offline_synthetic=True,  # 显式授权使用离线合成轨迹
    )
    assert rep["overall_status"] == "PASS"  # 离线合成模式报告应整体通过
    assert rep["offline_synthetic_mode"] is True  # 报告必须显式标记为离线合成模式
    json.dumps(rep, allow_nan=False)  # 确保报告可严格序列化为不含 NaN/Inf 的 JSON

    rc = s4.main(  # 运行 CLI 离线合成全流程并生成 JSON 报告
        [
            "--offline-synthetic",  # 显式启用离线合成模式
            "--out-report",  # 指定输出 JSON 报告路径参数名
            str(tmp_path / "offline_s4_report.json"),  # 临时 JSON 报告路径
        ]
    )
    assert rc == 0  # CLI 正常退出码应为 0
    cli_rep = json.loads((tmp_path / "offline_s4_report.json").read_text(encoding="utf-8"))  # 读取 CLI 生成的 JSON 报告
    assert cli_rep["offline_synthetic_mode"] is True  # 校验 CLI 报告记录了离线合成标志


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

    from tests.table_fixture import synthetic_table_calibration, write_synthetic_table_report

    calibration = synthetic_table_calibration()
    syn = build_synthetic_e2e_episode(n_frames=max(ep_len, 2))
    states = syn["states"][:ep_len].astype(np.float32)
    actions = syn["actions"][:ep_len].astype(np.float32)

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
            "frame_index": pa.array(range(ep_len), type=pa.int64()),
            "episode_index": pa.array(ep_col, type=pa.int64()),  # int64 episode 编号列
            "index": pa.array(idx_col, type=pa.int64()),  # int64 全局递增帧索引列
        }
    )
    pq.write_table(tbl, ds_dir / "data" / "chunk-000" / "file-000.parquet")  # 写出分块 Parquet 文件

    state_feat: dict[str, object] = {  # 构造 info.json 中的 observation.state 特征定义
        "dtype": "float32",  # 特征数据类型 float32
        "shape": [20],  # 特征张量形状 [20]
        "names": list(pc.STATE_20D_NAMES),  # 20 个状态分量的规范名称列表
    }
    if state_feat_overrides:  # 如需变异测试则覆写状态特征字段
        state_feat.update(state_feat_overrides)  # 合并覆盖字典
    action_feat: dict[str, object] = {  # 构造 info.json 中的 action 特征定义
        "dtype": "float32",  # 动作数据类型 float32
        "shape": [20],  # 动作张量形状 [20]
        "names": list(pc.ACTION_20D_NAMES),  # 20 个动作分量的规范名称列表
    }
    if action_feat_overrides:  # 如需变异测试则覆写动作特征字段
        action_feat.update(action_feat_overrides)  # 合并覆盖字典

    cam_map = dict(pc.EXPECTED_CAMERA_FEATURE_MAP_BY_MODE["umi_ego" if mode == "umi_ego" else "umi"])  # 按模式读取期望的相机特征映射表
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
        "schema_version": "1.0",
        "table_axes": list(pc.TABLE_AXES),
        "table_fingerprint": calibration["fingerprint"],  # 部署元数据 schema 版本
        "action_semantics": EXPECTED_ACTION_SEMANTICS,  # 动作物理语义契约
        "action_chunk_representation": EXPECTED_ACTION_CHUNK_REPRESENTATION,  # 动作分块表示契约
        "parquet_action_storage": EXPECTED_PARQUET_ACTION_STORAGE,  # Parquet 动作存储约定
        "expected_state_format": pc.EXPECTED_STATE_FORMAT_BY_MODE["umi_ego" if mode == "umi_ego" else "umi"],  # 按模式匹配的期望状态格式名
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
        "schema": EXPECTED_CHUNK_STATS_SCHEMA,
        "expected_state_format": pc.CANONICAL_TABLE_STATE_FORMAT,
        "table_fingerprint": calibration["fingerprint"],  # 分块锚定统计 schema 标识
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
    if episode_indices_override is None and global_indices_override is None:
        # 先按干净的示范生成旁表，再独立注入 Parquet 故障。
        original = syn["states"][:ep_len]
        data_path = ds_dir / "data/chunk-000/file-000.parquet"
        clean = tbl.set_column(0, "observation.state", pa.array(original.tolist(), type=pa.list_(pa.float32(), 20)))
        pq.write_table(clean, data_path)
        write_synthetic_table_report(ds_dir, deploy_meta, [original])
        pq.write_table(tbl, data_path)
    return ds_dir


def test_three_camera_table_state_and_metadata(tmp_path: Path) -> None:
    pytest.importorskip("pyarrow")
    ds = _write_synthetic_stage4_dataset(tmp_path / "table", mode="umi_ego")
    report = s4.verify_lerobot_state_and_umi_ablation(ds)
    assert report["status"] == "PASS", report
    assert report["mode"] == "umi_ego"
    assert report["episodes"][0]["table_closure_max_pos_err_m"] < 1e-6
    assert report["table_poses_match"]
    bad = _write_synthetic_stage4_dataset(
        tmp_path / "mislabeled", mode="umi_ego", deploy_meta_overrides={"expected_state_format": "unknown_20d"}
    )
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
    assert res_umi["expected_state_format"] == pc.CANONICAL_TABLE_STATE_FORMAT
    assert res_umi["pure_umi_ablation_slice"]["empty_cameras"] == 1  # 确认消融切片空相机计数为 1
    assert res_umi["episodes"][0]["table_closure_max_pos_err_m"] < 1e-6

    bad_manifest_cases: list[tuple[str, str, dict[str, object]]] = [  # 枚举 17 类清单与 Schema 契约变异测试用例
        ("bad_state_fmt", "umi_ego", {"deploy_meta_overrides": {"expected_state_format": "raw_world_20d"}}),  # 错误状态格式标识
        ("wrong_table_axes", "umi_ego", {"deploy_meta_overrides": {"table_axes": ["left", "into_table", "up"]}}),
        ("wrong_table_stats", "umi", {"stats_meta_overrides": {"table_fingerprint": "1" * 64}}),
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
        s4.verify_lerobot_state_and_umi_ablation(ds_ego, pika_exporter_path=tmp_path / "missing.py")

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

    ds_umi_bool_stat = _write_synthetic_stage4_dataset(tmp_path / "umi_bool_zero_min", mode="umi", ep_len=24)
    st_path = ds_umi_bool_stat / "meta" / "pi05_chunk_anchored_stats.json"  # 定位统计文件路径
    st_json = json.loads(st_path.read_text(encoding="utf-8"))  # 读取统计 JSON
    assert st_json["observation.state"]["min"][5] == 0.0  # 确认此合成轨迹中第 5 维最小值原本为浮点 0.0
    st_json["observation.state"]["min"][5] = False
    st_path.write_text(json.dumps(st_json), encoding="utf-8")  # 写回被污染的统计 JSON
    res_bool_stat = s4.verify_lerobot_state_and_umi_ablation(ds_umi_bool_stat, pika_exporter_path=None)  # 运行核验
    assert res_bool_stat["status"] == "FAIL"  # 必须拒绝 bool False 冒充 0.0
    assert res_bool_stat["state_stats_recompute_passed"] is False  # 统计重算标志必须为 False
    assert any("bool" in msg.lower() for msg in res_bool_stat["state_stats_mismatches"])  # 错误信息须明确指出 bool 类型非法
    json.dumps(res_bool_stat, allow_nan=False)  # 报告无 NaN/Inf

    def _shift_both_z_negative(st: np.ndarray) -> np.ndarray:  # 变异函数：所有帧同时偏移左右位姿，局部增量不变
        st[:, 2] -= 1.0  # 左臂位置 Z 减去 1.0 m
        st[:, 12] -= 1.0  # 右臂位置 Z 减去 1.0 m
        return st  # 返回变异后状态数组

    ds_negz = _write_synthetic_stage4_dataset(  # 构造左爪参考点偏移的三路数据集
        tmp_path / "neg_z", mode="umi_ego", ep_len=24, mutate_states=_shift_both_z_negative  # 注入共同偏移
    )
    res_negz = s4.verify_lerobot_state_and_umi_ablation(ds_negz, pika_exporter_path=None)  # 运行 Gate 4 核验
    assert res_negz["status"] == "FAIL"  # 参考点偏移必须判 FAIL
    assert not res_negz["table_poses_match"]
    assert any("observation.state does not match" in msg for msg in res_negz["manifest_mismatches"])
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
        mode="umi_ego",  # 交换左右手会破坏左爪单位阵
        ep_len=24,  # 24 帧长度
        mutate_states=_swap_lr_10,  # 对状态施加左右臂对调
        mutate_actions=_swap_lr_10,  # 对动作施加左右臂对调
    )
    res_lr_swap = s4.verify_lerobot_state_and_umi_ablation(ds_lr_swap, pika_exporter_path=None)  # 运行 Gate 4 核验
    assert res_lr_swap["status"] == "FAIL"  # 左右手颠倒必须判 FAIL
    assert not res_lr_swap["table_poses_match"]
    assert any("observation.state does not match" in msg for msg in res_lr_swap["manifest_mismatches"])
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

    def _corrupt_table_position_preserve_H(st: np.ndarray) -> np.ndarray:
        st[8, 0] += 0.02
        st[8, 10] += 0.02
        return st  # 返回变异后状态数组

    ds_umi_bad_l = _write_synthetic_stage4_dataset(
        tmp_path / "umi_bad_table", mode="umi", ep_len=24, mutate_states=_corrupt_table_position_preserve_H  # 注入平移偏移
    )
    res_umi_bad_l = s4.verify_lerobot_state_and_umi_ablation(ds_umi_bad_l, pika_exporter_path=None)  # 运行 Gate 4 核验
    assert res_umi_bad_l["status"] == "FAIL"
    assert res_umi_bad_l["episodes"][0]["table_closure_max_pos_err_m"] > 0.01
    assert res_umi_bad_l["episodes"][0]["inter_hand_closure_max_pos_err_m"] < 1e-4  # 确认双手闭合误差仍极小（验证独立检测生效）
    json.dumps(res_umi_bad_l, allow_nan=False)  # 报告无 NaN/Inf
def test_p1_2_external_isolation_blocks_lazy_import_from_third_party_sys_path(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """P1-2: external safety package lacking an isolated package must NOT borrow it from another sys.path dir during yield."""
    import robot_safety as orig_rs_mod
    import se3_math as orig_se3_mod
    import virtual_camera as orig_vc_mod

    ext_a = tmp_path / "ext_a_no_virtual_camera"
    for src_rel, pkg in (
        ("core/se3_math", "se3_math"),
        ("core/rigid_body", "rigid_body"),
        ("core/relative_pose", "relative_pose"),
        ("embodiment/embodiment_specs", "embodiment_specs"),
        ("embodiment/device_connect", "device_connect"),
        ("embodiment/gripper_mapping", "gripper_mapping"),
        ("policy/policy_contract", "policy_contract"),
        ("robot_ops/robot_safety", "robot_safety"),
    ):
        shutil.copytree(
            EXP_ROOT / src_rel,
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
        EXP_ROOT / "embodiment" / "virtual_camera",
        ext_b / "virtual_camera",
        ignore=shutil.ignore_patterns("__pycache__", "tests"),
    )

    monkeypatch.syspath_prepend(str(ext_b))
    orig_sys_path = list(sys.path)
    orig_meta_path = list(sys.meta_path)

    with pytest.raises(ModuleNotFoundError, match="virtual_camera"):
        s4.verify_autolife_head_camera_and_live_snapshot(
            live_joints_json=LIVE_SNAPSHOT_JOINTS_JSON,
            live_eef_json=LIVE_SNAPSHOT_EEF_JSON,
            robot_safety_path=ext_a / "robot_safety" / "safe_executor.py",
        )

    assert sys.modules.get("robot_safety") is orig_rs_mod
    assert sys.modules.get("se3_math") is orig_se3_mod
    assert sys.modules.get("virtual_camera") is orig_vc_mod
    assert sys.path == orig_sys_path
    assert sys.meta_path == orig_meta_path
