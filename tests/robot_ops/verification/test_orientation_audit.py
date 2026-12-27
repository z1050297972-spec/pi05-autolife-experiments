#!/usr/bin/env python3
"""Stage 2.1 末端三轴朝向对齐模块单元测试（含非循环 AX=XB 误差注入与边界契约回归）。"""

from __future__ import annotations  # 启用延迟求值类型注解

import copy  # 深拷贝实测快照用于故障注入
import json  # 读写与解析测试 JSON 夹具和计划文件
import math  # 使用 π 常量与角度弧度换算
from pathlib import Path  # 处理样本目录与临时文件路径
import subprocess  # 调用 flat_pose_check CLI 验证退出码与输出
import sys  # 获取当前 Python 解释器可执行路径

import numpy as np  # 进行旋转矩阵、四元数与数值容差断言
import pytest  # 引入测试异常捕获、跳过标记与 monkeypatch

# 导入 Stage 2.1 测试依赖的共享路径常量
from verification.paths import (
    EXP_ROOT,  # 实验仓库根目录
    HANDEYE_YAML,  # 手眼标定外参 YAML 文件路径
    LIVE_SNAPSHOT_EEF_JSON,  # 实测末端位姿快照 JSON
    LIVE_SNAPSHOT_JOINTS_JSON,  # 实测关节角快照 JSON
    STAGE_1_FILTER_PLAN_JSON,  # Stage 1 过滤与分段计划 JSON
    URDF_PATH,  # AutoLife S2 机器人 URDF 路径
)
# 导入手眼审计、朝向审计及 CLI 兼容门面别名
from verification.stage_audits import handeye_pika_audit, orientation_audit, orientation_cli as s21

EPISODE_DIR = Path("/home/shawn/pika_datasets/test/episode0")  # 本机真实 Pika 样本 episode0 目录
# 若本机缺少真实样本 episode0 目录则跳过对应集成测试
requires_episode = pytest.mark.skipif(not EPISODE_DIR.is_dir(), reason=f"real sample episode missing: {EPISODE_DIR}")
FILTER_PLAN = STAGE_1_FILTER_PLAN_JSON  # 绑定默认 Stage 1 过滤计划常量
EXTRINSICS_YAML = HANDEYE_YAML  # 绑定默认手眼外参 YAML 常量


def test_canonical_rotation_constants_are_proper_so3_and_immutable() -> None:  # 验证规范旋转常量属于 SO(3) 且返回只读副本
    for side in ("left", "right"):  # 分别检查左右双臂
        R_pika = s21.get_pika_canonical_rotation(side)  # 获取 Pika 到规范系旋转常量副本
        R_auto = s21.get_autolife_canonical_rotation(side)  # 获取 AutoLife 到规范系旋转常量副本
        s21.validate_rotation_matrix(R_pika, atol=1e-12)  # 校验 Pika 旋转矩阵满足正交且 det=+1
        s21.validate_rotation_matrix(R_auto, atol=1e-12)  # 校验 AutoLife 旋转矩阵满足正交且 det=+1
        assert np.allclose(R_pika, np.eye(3), atol=1e-12)  # 断言 Pika 规范旋转矩阵为单位阵
        assert np.allclose(R_auto, s21.rpy_to_rotmat(math.pi / 2.0, 0.0, 0.0), atol=1e-12)  # 断言 AutoLife 规范旋转等于绕 X 轴 +90°
        R_auto[0, 0] = 999.0  # 尝试原地篡改返回的数组元素
        assert np.allclose(s21.get_autolife_canonical_rotation(side), s21.R_AUTOLIFE_FROM_CANONICAL)  # 断言模块内部常量未被外部修改污染


def test_quaternion_and_rotmat_roundtrip_including_180deg_branches() -> None:  # 验证四元数与旋转矩阵互转（含 180° 奇异分支）
    s2 = math.sqrt(0.5)  # 计算 √2/2，对应 90° 半角正余弦
    assert np.allclose(s21.quat_xyzw_to_rotmat([s2, 0.0, 0.0, s2]), s21.R_AUTOLIFE_FROM_CANONICAL, atol=1e-12)  # 断言 xyzw 四元数转 Rx(+90°) 正确
    q_rx90 = s21.rotmat_to_quat_xyzw(s21.R_AUTOLIFE_FROM_CANONICAL)  # 将 Rx(+90°) 反解回 xyzw 四元数
    # 断言四元数符合双覆盖等价（±q 表示同一旋转）
    assert np.allclose(q_rx90, [s2, 0.0, 0.0, s2], atol=1e-12) or np.allclose(q_rx90, [-s2, 0.0, 0.0, -s2], atol=1e-12)

    # 覆盖单位阵、三轴 180° 奇异点、Rx(+90°)、一般欧拉角及近 180° 轴角
    test_rots = [
        np.eye(3),  # 恒等旋转矩阵
        s21.rpy_to_rotmat(math.pi, 0.0, 0.0),  # 绕 X 轴 180° 分支
        s21.rpy_to_rotmat(0.0, math.pi, 0.0),  # 绕 Y 轴 180° 分支
        s21.rpy_to_rotmat(0.0, 0.0, math.pi),  # 绕 Z 轴 180° 分支
        s21.R_AUTOLIFE_FROM_CANONICAL,  # AutoLife 规范 Rx(+90°) 旋转
        s21.rpy_to_rotmat(0.37, -1.12, 2.41),  # 一般非对称三维欧拉旋转（rad）
        s21.axis_angle_to_rotmat((1.0, -2.0, 0.5), math.radians(179.99)),  # 贴近 180° 的斜轴旋转边界用例
    ]
    for R in test_rots:  # 逐个测试往返转换精度
        q = s21.rotmat_to_quat_xyzw(R)  # 旋转矩阵转换为 xyzw 四元数
        assert q.shape == (4,)  # 断言输出形状为四维向量
        assert abs(float(np.linalg.norm(q)) - 1.0) < 1e-12  # 断言输出为单位四元数
        R_back = s21.quat_xyzw_to_rotmat(q)  # 四元数转回 3x3 旋转矩阵
        assert s21.geodesic_angle_deg(R, R_back) < 1e-12  # 断言 SO(3) 测地角误差小于 1e-12 deg

    # P1-03 回归：Stage 2 rotmat_to_quat_xyzw 必须保留参数名 R 并拦截非法矩阵（全零/反射/非正交缩放）
    q_kw = s21.rotmat_to_quat_xyzw(R=np.eye(3))  # 校验关键字参数名 R 向后兼容
    assert np.allclose(q_kw, [0.0, 0.0, 0.0, 1.0], atol=1e-12)  # 断言单位阵对应标准四元数 [0, 0, 0, 1]
    # 遍历非法 3x3 矩阵样本
    for bad_R in (
        np.zeros((3, 3), dtype=np.float64),  # 全零退化矩阵
        np.diag([1.0, 1.0, -1.0]),  # 行列式为 -1 的镜像反射矩阵
        np.diag([1.0, 2.0, 3.0]),  # 非正交各向异性缩放矩阵
    ):
        with pytest.raises(ValueError):  # 预期非 SO(3) 矩阵被拒绝
            s21.rotmat_to_quat_xyzw(bad_R)  # 调用转换函数验证合法性拦截

    # P2-01 回归：180° 混合符号旋转轴保持与基线一致的非规范化列选轴插值方向，及四元数精确欧氏范数零阈值边界
    R_pi_mixed = np.array([[-0.6, -0.8, 0.0], [-0.8, 0.6, 0.0], [0.0, 0.0, -1.0]], dtype=np.float64)  # 构造 180° 混合符号对称旋转矩阵
    expected_axis = np.array([-1.0, 2.0, 0.0], dtype=np.float64) / math.sqrt(5.0)  # 基线列选轴规则得到的预期单位旋转轴
    assert np.allclose(orientation_audit._rotmat_to_rotvec(R_pi_mixed), math.pi * expected_axis, atol=1e-12)  # 断言旋转向量方向与 π 倍模长一致
    R_half = handeye_pika_audit.slerp_rotmat(np.eye(3), R_pi_mixed, 0.5)  # 执行单位阵到 180° 混合矩阵的中点球面插值
    R_half_expected = s21.axis_angle_to_rotmat(expected_axis, math.pi / 2.0)  # 计算沿同一选轴旋转 90° 的理论中点
    assert np.allclose(R_half, R_half_expected, atol=1e-12)  # 断言 SLERP 中点与预期分支完全一致
    assert np.allclose(R_half @ R_half, R_pi_mixed, atol=1e-12)  # 断言中点自乘精确还原终点 180° 旋转

    with pytest.raises(ValueError):  # 预期范数等于阈值 1e-12 的四元数被拒收
        s21.quat_xyzw_to_rotmat([1e-12, 0.0, 0.0, 0.0])  # 范数恰好 1e-12 的退化边界四元数
    R_small_ok = s21.quat_xyzw_to_rotmat([6e-13, 6e-13, 6e-13, 6e-13])  # 范数约 1.2e-12（高于阈值）的等分量小四元数
    assert np.allclose(R_small_ok, s21.quat_xyzw_to_rotmat([0.5, 0.5, 0.5, 0.5]), atol=1e-12)  # 断言归一化后等价于单位等分量四元数


def test_canonical_roundtrip_and_similarity_transform_at_arbitrary_poses() -> None:  # 随机位姿验证规范系往返与相似变换
    rng = np.random.default_rng(42)  # 固定随机种子确保测试可复现
    for side in ("left", "right"):  # 分别验证左右臂
        for _ in range(20):  # 每臂采样 20 组随机三维姿态
            R_br = s21.rpy_to_rotmat(*rng.uniform(-math.pi, math.pi, size=3))  # 随机生成基座到腕部的旋转矩阵
            R_be = s21.autolife_rot_to_canonical(R_br, side=side)  # 转换到规范末端系朝向
            assert s21.geodesic_angle_deg(s21.canonical_rot_to_autolife(R_be, side=side), R_br) < 1e-12  # 断言往返测地角误差 <1e-12 deg
            dR = s21.rpy_to_rotmat(*rng.uniform(-math.pi, math.pi, size=3))  # 随机生成规范系局部增量旋转
            R_br_cmd = s21.apply_canonical_delta_rotation(R_br, dR, side=side)  # 将规范系增量施加到机器人腕部朝向
            R_be_cmd = s21.autolife_rot_to_canonical(R_br_cmd, side=side)  # 将新腕部朝向映回规范系
            assert s21.geodesic_angle_deg(R_be_cmd, R_be @ dR) < 1e-12  # 断言相似变换满足右乘同态 R_be @ dR


def test_similarity_transform_physical_meaning_at_forward_reach() -> None:  # 验证平伸姿态下相似变换的物理轴含义
    R_br_reach = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]], dtype=np.float64)  # 构造平伸前探腕部姿态（等于 Rx(-90°)）
    assert s21.geodesic_angle_deg(s21.autolife_rot_to_canonical(R_br_reach, "left"), np.eye(3)) < 1e-12  # 断言平伸态规范朝向对齐单位阵

    dR_yaw_left_90 = s21.axis_angle_to_rotmat((0.0, 0.0, 1.0), math.pi / 2.0)  # 构造绕规范 +Z 轴左偏航 +90° 增量
    R_br_cmd = s21.apply_canonical_delta_rotation(R_br_reach, dR_yaw_left_90, side="left")  # 施加左偏航增量到平伸腕部
    R_be_cmd = s21.autolife_rot_to_canonical(R_br_cmd, side="left")  # 转回规范系读取三轴方向
    assert np.allclose(R_be_cmd[:, 0], [0.0, 1.0, 0.0], atol=1e-12)  # 断言原 +X 轴旋至 +Y 方向
    assert np.allclose(R_be_cmd[:, 1], [-1.0, 0.0, 0.0], atol=1e-12)  # 断言原 +Y 轴旋至 -X 方向
    assert np.allclose(R_be_cmd[:, 2], [0.0, 0.0, 1.0], atol=1e-12)  # 断言 +Z 轴保持不变


def test_invalid_inputs_fail_fast(tmp_path: Path) -> None:  # 验证各类非法参数与畸变计划快速失败
    with pytest.raises(ValueError):  # 预期非法侧名抛 ValueError
        # 传入非法臂侧字符串 "middle"（保留 type: ignore）
        s21.get_autolife_canonical_rotation("middle")  # type: ignore[arg-type]
    with pytest.raises(ValueError):  # 预期反射矩阵被拒
        s21.validate_rotation_matrix(np.diag([1.0, 1.0, -1.0]))  # det=-1 非恰当旋转
    with pytest.raises(ValueError):  # 预期缩放矩阵被拒
        s21.validate_rotation_matrix(2.0 * np.eye(3))  # 列向量模长为 2 非正交
    bad = np.eye(3)  # 复制单位阵准备注入 NaN
    bad[0, 0] = np.nan  # 在 (0,0) 处写入 NaN
    with pytest.raises(ValueError):  # 预期含 NaN 矩阵被拒
        s21.validate_rotation_matrix(bad)  # 校验含非有限值的矩阵
    with pytest.raises(ValueError):  # 预期全零四元数被拒
        s21.quat_xyzw_to_rotmat([0.0, 0.0, 0.0, 0.0])  # 零范数无法归一化
    with pytest.raises(ValueError):  # 预期零旋转轴被拒
        s21.axis_angle_to_rotmat((0.0, 0.0, 0.0), 0.5)  # 零向量无法定义旋转轴
    with pytest.raises(ValueError):  # 预期 NaN 阈值被拒
        s21.verify_pika_static_axes(EPISODE_DIR, FILTER_PLAN, max_rot_drift_deg=float("nan"))  # 传入 NaN 最大旋转漂移阈值

    bad_plan = tmp_path / "mismatched.json"  # 准备路径完全不匹配的过滤计划文件
    # 写入仅含不存在 episode99 的计划 JSON
    bad_plan.write_text(
        json.dumps({"episodes": [{"episode_dir": "/nonexistent/episode99", "segment_matched_files": []}]}),  # 序列化不匹配计划
        encoding="utf-8",  # UTF-8 编码写入
    )
    with pytest.raises(ValueError):  # 预期找不到匹配 episode 报错
        s21.verify_pika_static_axes(EPISODE_DIR, bad_plan)  # 验证 episode_dir 匹配校验

    other_dir_plan = tmp_path / "same_basename.json"  # 准备同名但不同父目录的干扰计划
    # 写入基名相同但路径不同的 episode0 记录
    other_dir_plan.write_text(
        json.dumps(  # 序列化同名异路径计划
            {
                "episodes": [  # episode 列表
                    {"episode_dir": "/other/dataset/episode0", "segment_matched_files": [{"localization/pose/pika_l": ["a.json"]}]}  # 同名不同目录条目
                ]
            }
        ),
        encoding="utf-8",  # UTF-8 编码写入
    )
    with pytest.raises(ValueError):  # 预期禁止仅按目录基名误匹配
        s21.verify_pika_static_axes(EPISODE_DIR, other_dir_plan)  # 验证完整路径严格比对

    empty_seg_plan = tmp_path / "empty_seg.json"  # 准备命中路径但无有效分段的空计划
    # 写入空 segment_matched_files 与空 kept_segments
    empty_seg_plan.write_text(
        json.dumps({"episodes": [{"episode_dir": str(EPISODE_DIR), "segment_matched_files": [], "kept_segments": []}]}),  # 序列化空分段计划
        encoding="utf-8",  # UTF-8 编码写入
    )
    with pytest.raises(ValueError):  # 预期空分段计划无法诊断而报错
        s21.verify_pika_static_axes(EPISODE_DIR, empty_seg_plan)  # 验证空分段拦截


def test_urdf_mimic_joint_propagation() -> None:  # 验证 URDF mimic 耦合关节正向运动学传播
    kin = s21.load_urdf_kinematics(URDF_PATH)  # 解析 AutoLife URDF 运动学树
    T0 = kin.fk("Link_Left_Gripper_Left_Finger", {"Joint_Left_Gripper": 0.0}, base_link="Link_Left_Wrist_Lower_to_Gripper")  # 0° 主关节位姿正解
    T15 = kin.fk("Link_Left_Gripper_Left_Finger", {"Joint_Left_Gripper": 15.0}, base_link="Link_Left_Wrist_Lower_to_Gripper")  # 15° 主关节位姿正解
    dp_mm = float(np.linalg.norm(T15[:3, 3] - T0[:3, 3]) * 1000.0)  # 计算指连杆位移模长并换算为 mm
    drot_deg = s21.geodesic_angle_deg(T0[:3, :3], T15[:3, :3])  # 计算平行夹指纯平动后的姿态变化角（deg）
    assert abs(dp_mm - 14.92) < 0.2  # 断言 15° 开合产生约 14.92 mm 行程
    assert drot_deg < 1e-10  # 断言四连杆平行机构指面姿态保持不变（<1e-10 deg）


def test_real_autolife_urdf_orientation_and_eef_feedback_verifier() -> None:  # 验证真实 URDF 朝向与 EEF 反馈校验器
    res = s21.verify_autolife_urdf_orientation(URDF_PATH)  # 执行 AutoLife URDF 朝向几何审计
    for side in ("left", "right"):  # 检查左右双臂审计指标
        arm = res["arms"][side]  # 取出单臂审计结果
        assert arm["q_reach_canonical_vs_base_I_deg"] < 0.05  # 断言平伸态规范系与基座单位阵偏差 <0.05 deg
        assert arm["geom_derived_vs_Rx90_deg"] < 0.05  # 断言几何推导朝向与 Rx(+90°) 偏差 <0.05 deg
        f_lr = arm["finger_left_minus_right_in_canonical_m"]  # 取出规范系下左指减右指偏移向量（m）
        assert f_lr[1] > 0.070  # 断言左右两指沿规范 +Y 方向张开间距 >70 mm
        assert abs(f_lr[0]) < 1e-3 and abs(f_lr[2]) < 1e-3  # 断言两指在 X/Z 方向对齐误差 <1 mm

    kin = s21.load_urdf_kinematics(URDF_PATH)  # 重新加载 URDF 构造合成反馈快照
    q_reach = {"Joint_Left_Elbow": 90.0, "Joint_Right_Elbow": -90.0}  # 定义双臂平伸前探关节角（deg）
    Tl = kin.fk("Link_Left_Wrist_Lower_to_Gripper", q_reach, base_link="Link_Zero_Point")  # 计算左腕平伸位姿
    Tr = kin.fk("Link_Right_Wrist_Lower_to_Gripper", q_reach, base_link="Link_Zero_Point")  # 计算右腕平伸位姿
    # 组装同步的末端位姿合成快照
    eef_snap = {
        "timestamp": 1000.000,  # 末端快照时间戳（s）
        "left_eef_pose": {"position": Tl[:3, 3].tolist(), "rotation": s21.rotmat_to_quat_xyzw(Tl[:3, :3]).tolist()},  # 左臂末端位置与 xyzw 四元数
        "right_eef_pose": {"position": Tr[:3, 3].tolist(), "rotation": s21.rotmat_to_quat_xyzw(Tr[:3, :3]).tolist()},  # 右臂末端位置与 xyzw 四元数
    }
    # 组装时间差 2 ms 的匹配关节角合成快照
    joints_snap = {
        "timestamp": 1000.002,  # 关节快照时间戳（s）
        "leg_waist_joint_state": {"position": [0.0, 0.0, 0.0, 0.0]},  # 腿腰四关节全零（deg）
        "left_arm_joint_state": {"position": [0.0, 0.0, 0.0, 90.0, 0.0, 0.0, 0.0]},  # 左臂肘关节 90° 平伸
        "right_arm_joint_state": {"position": [0.0, 0.0, 0.0, -90.0, 0.0, 0.0, 0.0]},  # 右臂肘关节 -90° 平伸
    }
    fb = s21.verify_autolife_eef_feedback(eef_snap, urdf_path=URDF_PATH, joints_payload=joints_snap)  # 联合校验 EEF 与关节 FK
    assert fb["overall_status"] == "PASS"  # 断言平伸同步合成样本总体通过
    assert fb["physical_axes_status"] == "UNVERIFIED"  # 断言未做实机运动前物理轴状态维持 UNVERIFIED
    for side in ("left", "right"):  # 核查双臂逐项精度
        assert fb["arms"][side]["flat_reach_ok"]  # 断言处于平伸姿态判定区间
        assert fb["arms"][side]["fk_status"] == "PASS"  # 断言 FK 校验通过
        assert fb["arms"][side]["urdf_fk_rot_err_deg"] < 1e-9  # 断言 FK 旋转残差 <1e-9 deg
        assert fb["arms"][side]["urdf_fk_pos_err_mm"] < 1e-6  # 断言 FK 位置残差 <1e-6 mm

    fb_only = s21.verify_autolife_eef_feedback(eef_snap)  # 仅传入 EEF 不传关节角快照
    assert fb_only["overall_status"] == "ORIENTATION_ONLY_UNVERIFIED_VS_FK"  # 断言总状态明确降级为未经 FK 核对
    assert fb_only["arms"]["left"]["fk_status"] == "UNVERIFIED"  # 断言左臂 FK 状态为未验证

    with pytest.raises(ValueError):  # 预期缺失腿腰/右臂关节组时报错
        # 仅提供左臂关节字段触发 schema 校验异常
        s21.verify_autolife_eef_feedback(
            eef_snap,  # 合法末端快照
            urdf_path=URDF_PATH,  # 合法 URDF 路径
            joints_payload={"left_arm_joint_state": joints_snap["left_arm_joint_state"]},  # 残缺关节载荷
        )
    with pytest.raises(ValueError):  # 预期字符串 "0000" 被拒（不可当长度为 4 的数值列表）
        # 构造 position 为字符串的非法关节载荷
        s21.parse_autolife_joints_status(
            {
                "leg_waist_joint_state": {"position": "0000"},  # 非法字符串型位置字段
                "left_arm_joint_state": joints_snap["left_arm_joint_state"],  # 合法左臂字段
                "right_arm_joint_state": joints_snap["right_arm_joint_state"],  # 合法右臂字段
            }
        )
    with pytest.raises(ValueError):  # 预期 None 关节载荷被拒
        # 传入 None 触发输入类型防御（保留 type: ignore）
        s21.parse_autolife_joints_status(None)  # type: ignore[arg-type]

    # 构造左肘角篡改为 0°（与 EEF 的 90° 冲突）的错误关节快照
    bad_joints = {
        "leg_waist_joint_state": {"position": [0.0, 0.0, 0.0, 0.0]},  # 腿腰四关节零位
        "left_arm_joint_state": {"position": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]},  # 左肘错误设为 0°
        "right_arm_joint_state": {"position": [0.0, 0.0, 0.0, -90.0, 0.0, 0.0, 0.0]},  # 右肘保持正确 -90°
    }
    fb_bad = s21.verify_autolife_eef_feedback(eef_snap, urdf_path=URDF_PATH, joints_payload=bad_joints)  # 执行冲突样本校验
    assert fb_bad["overall_status"] == "FAIL"  # 断言总状态判失败
    assert fb_bad["arms"]["left"]["fk_status"] == "FAIL"  # 断言左臂 FK 判失败
    assert fb_bad["arms"]["left"]["urdf_fk_rot_err_deg"] > 89.0  # 断言左臂捕获到 >89° 的旋转失配


def test_axxb_solver_two_axis_observability_and_noisy_rejection() -> None:  # 验证 AX=XB 双轴可观性、噪声、退化轴与时序漂移拦截
    X_true = s21.R_CANONICAL_FROM_WRIST_OPTICAL  # 选用腕部光学系到规范系的真实旋转作为真值 X
    pairs_2axis = []  # 收集无噪双轴激励旋转对
    for axis in ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0)):  # 在 X/Y 两个正交轴施加激励
        for deg in (15.0, 30.0, 45.0):  # 每轴采集 3 档旋转角（deg）
            RB = s21.axis_angle_to_rotmat(axis, math.radians(deg))  # 构造相机/末端相对旋转 RB
            RA = X_true @ RB @ X_true.T  # 按 AX=XB 精确生成机器人相对旋转 RA
            pairs_2axis.append((RA, RB))  # 追加无噪观测对
    res_2ax = s21.solve_axxb_rotation_pairs(pairs_2axis)
    assert res_2ax["observable_2axis"] and res_2ax["status"] == "PASS"
    assert res_2ax["nominal_error_deg"] < 1e-9
    assert res_2ax["pair_residual_median_deg"] < 1e-9

    rng = np.random.default_rng(7)  # 固定噪声测试随机种子
    noisy_pairs = []  # 收集强噪声三轴旋转对
    for axis in ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)):  # 覆盖三轴激励方向
        for deg in (20.0, 35.0):  # 每轴采集 2 档旋转角
            RB = s21.axis_angle_to_rotmat(axis, math.radians(deg))  # 构造 RB 相对旋转
            noise = s21.axis_angle_to_rotmat(rng.normal(size=3), math.radians(13.0))  # 注入 13° 大随机方向旋转噪声
            RA = noise @ (X_true @ RB @ X_true.T)  # 对 RA 叠加外乘旋转噪声
            noisy_pairs.append((RA, RB))  # 追加高噪观测对
    res_noisy = s21.solve_axxb_rotation_pairs(noisy_pairs)  # 执行求解检验拟合质量门槛
    assert not res_noisy["fit_quality_ok"]  # 断言拟合质量标志为 False
    assert res_noisy["status"] == "FAIL"  # 断言高噪样本被拒判 FAIL

    rng_1d = np.random.default_rng(13)  # 固定单轴抖动场景随机种子
    one_axis_pairs = []  # 收集 A 端仅单轴、B 端带抖动看似双轴的退化样本
    for deg in np.linspace(15.0, 40.0, 100):  # 沿单一斜轴 (0,1,1) 生成 100 组角度
        RA = s21.axis_angle_to_rotmat((0.0, 1.0, 1.0), math.radians(float(deg)))  # RA 严格局限于单轴激励
        RB_exact = X_true.T @ RA @ X_true  # 计算理想对应 RB
        jitter = s21.axis_angle_to_rotmat(rng_1d.normal(size=3), math.radians(2.0))  # 对 RB 注入 2° 各向同性抖动伪造次奇异值
        one_axis_pairs.append((RA, jitter @ RB_exact))  # 追加单轴退化观测对
    res_1d = s21.solve_axxb_rotation_pairs(one_axis_pairs)  # 求解检验双端可观性同时检查
    assert res_1d["rotation_excitation_singular_values_B"][1] >= 0.20  # 确认 B 端次奇异值因抖动被虚高至 ≥0.20
    assert res_1d["rotation_excitation_singular_values_A"][1] < 1e-6  # 确认 A 端真实次奇异值仍接近 0（<1e-6）
    assert not res_1d["observable_2axis"]  # 断言求解器未受 B 端噪声欺骗而判不可观
    assert res_1d["status"] == "FAIL"  # 断言单轴退化样本判 FAIL

    X_shifted = s21.axis_angle_to_rotmat((0.0, 0.0, 1.0), math.radians(10.0)) @ X_true  # 构造后半段漂移 10° 的外参 X'
    drift_pairs = []  # 收集前半段真值、后半段漂移的时序样本
    for X_cur in (X_true, X_shifted):  # 分前后两个时序阶段
        for axis in ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0)):  # 每阶段双轴激励
            for deg in (20.0, 25.0):  # 每轴 2 档旋转角
                RB = s21.axis_angle_to_rotmat(axis, math.radians(deg))  # 构造相对旋转 RB
                drift_pairs.append((X_cur @ RB @ X_cur.T, RB))  # 按当前阶段外参生成对应 RA
    res_drift = s21.solve_axxb_rotation_pairs(drift_pairs)  # 执行求解检验分段稳定性指标
    assert res_drift["split_half_even_odd_deg"] is not None and res_drift["split_half_even_odd_deg"] < 1.0  # 奇偶交错切分掩盖漂移（<1°）
    assert res_drift["split_half_chronological_deg"] is not None and res_drift["split_half_chronological_deg"] > 9.0  # 时序前后切分成功检出 >9° 漂移
    assert not res_drift["stability_ok"]  # 断言稳定性标记判为 False
    assert res_drift["status"] != "PASS"  # 断言存在外参漂移时不得通过


# 依赖真实样本 episode0，缺失时跳过
@requires_episode
def test_non_circular_pika_wrist_handeye_axxb_and_injected_error_rejection() -> None:  # 实测非循环手眼 AX=XB 校验及 15° 误差注入拦截
    res_nom = s21.verify_pika_wrist_handeye_axxb(EPISODE_DIR, FILTER_PLAN)  # 用标称外参执行双臂手眼旋转审计
    left = res_nom["arms"]["left"]  # 取出左臂求解结果
    right = res_nom["arms"]["right"]  # 取出右臂求解结果
    assert left["observable_2axis"] and left["fit_quality_ok"] and left["stability_ok"]
    assert left["status"] == "PASS"
    assert left["nominal_error_deg"] < 3.0
    assert left["best_signed_axis_perm"] == "+X,+Y,+Z"
    assert left["margin_to_second_perm_deg"] > 75.0
    assert right["observable_2axis"] and right["fit_quality_ok"]
    assert right["best_signed_axis_perm"] == "+X,+Y,+Z"
    assert right["margin_to_second_perm_deg"] > 70.0

    R_bad_pitch = s21.rpy_to_rotmat(0.0, math.radians(15.0), 0.0)
    res_bad = s21.verify_pika_wrist_handeye_axxb(
        EPISODE_DIR, FILTER_PLAN, candidate_R_pika_from_canonical=R_bad_pitch
    )
    assert res_bad["arms"]["left"]["status"] != "PASS"
    assert res_bad["arms"]["left"]["nominal_error_deg"] > 12.0


def test_verify_autolife_flat_pose_cli_exit_codes_and_contracts(tmp_path: Path) -> None:  # 验证 flat_pose_check CLI 各分支退出码与契约
    cli = EXP_ROOT / "robot_ops" / "verification" / "stage_audits" / "flat_pose_check.py"  # 定位 CLI 脚本路径
    kin = s21.load_urdf_kinematics(URDF_PATH)  # 加载默认 AutoLife URDF
    q_reach = {"Joint_Left_Elbow": 90.0, "Joint_Right_Elbow": -90.0}  # 定义双臂平伸关节角（deg）
    Tl = kin.fk("Link_Left_Wrist_Lower_to_Gripper", q_reach, base_link="Link_Zero_Point")  # 计算平伸态左腕位姿
    Tr = kin.fk("Link_Right_Wrist_Lower_to_Gripper", q_reach, base_link="Link_Zero_Point")  # 计算平伸态右腕位姿
    eef_p = tmp_path / "eef.json"  # 临时合成 EEF JSON 路径
    ok_j = tmp_path / "joints_ok.json"  # 临时合法匹配关节 JSON 路径
    bad_j = tmp_path / "joints_bad.json"  # 临时冲突关节 JSON 路径
    # 写入合成末端位姿 JSON
    eef_p.write_text(
        json.dumps(  # 序列化 EEF 快照
            {
                "timestamp": 1000.000,  # 末端时间戳（s）
                "left_eef_pose": {"position": Tl[:3, 3].tolist(), "rotation": s21.rotmat_to_quat_xyzw(Tl[:3, :3]).tolist()},  # 左腕位置与四元数
                "right_eef_pose": {"position": Tr[:3, 3].tolist(), "rotation": s21.rotmat_to_quat_xyzw(Tr[:3, :3]).tolist()},  # 右腕位置与四元数
            }
        ),
        encoding="utf-8",  # UTF-8 编码写入
    )
    # 写入与 EEF 一致的关节快照 JSON
    ok_j.write_text(
        json.dumps(  # 序列化匹配关节快照
            {
                "timestamp": 1000.002,  # 时间差 2 ms 的关节时间戳（s）
                "leg_waist_joint_state": {"position": [0.0, 0.0, 0.0, 0.0]},  # 腿腰零位（deg）
                "left_arm_joint_state": {"position": [0.0, 0.0, 0.0, 90.0, 0.0, 0.0, 0.0]},  # 左肘 90°
                "right_arm_joint_state": {"position": [0.0, 0.0, 0.0, -90.0, 0.0, 0.0, 0.0]},  # 右肘 -90°
            }
        ),
        encoding="utf-8",  # UTF-8 编码写入
    )
    # 写入左肘角度不匹配的错误关节快照 JSON
    bad_j.write_text(
        json.dumps(  # 序列化冲突关节快照
            {
                "leg_waist_joint_state": {"position": [0.0, 0.0, 0.0, 0.0]},  # 腿腰零位（deg）
                "left_arm_joint_state": {"position": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]},  # 左肘错设为 0°
                "right_arm_joint_state": {"position": [0.0, 0.0, 0.0, -90.0, 0.0, 0.0, 0.0]},  # 右肘保持 -90°
            }
        ),
        encoding="utf-8",  # UTF-8 编码写入
    )

    r_ok = subprocess.run([sys.executable, str(cli), "--eef-json", str(eef_p), "--joints-json", str(ok_j)], capture_output=True, text=True, check=False)  # 执行匹配样本 CLI 检查
    assert r_ok.returncode == 0 and "[总状态: PASS]" in r_ok.stdout  # 断言退出码 0 且输出 PASS

    r_bad = subprocess.run([sys.executable, str(cli), "--eef-json", str(eef_p), "--joints-json", str(bad_j)], capture_output=True, text=True, check=False)  # 执行冲突样本 CLI 检查
    assert r_bad.returncode == 1 and "[总状态: FAIL]" in r_bad.stdout  # 断言退出码 1 且输出 FAIL

    r_only = subprocess.run([sys.executable, str(cli), "--eef-json", str(eef_p)], capture_output=True, text=True, check=False)  # 执行仅 EEF 无关节文件 CLI 检查
    assert r_only.returncode == 3 and "ORIENTATION_ONLY_UNVERIFIED_VS_FK" in r_only.stdout  # 断言退出码 3 且标示未做 FK 验证

    # 对仓库内实测非平伸硬件快照执行 CLI 检查
    live = subprocess.run(
        [sys.executable, str(cli), "--eef-json", str(LIVE_SNAPSHOT_EEF_JSON), "--joints-json", str(LIVE_SNAPSHOT_JOINTS_JSON)],  # 传入实测 EEF 与关节快照
        capture_output=True,  # 捕获标准输出与错误
        text=True,  # 按文本解码
        check=False,  # 由断言显式检查退出码
    )
    assert live.returncode == 3 and "PENDING_FLAT_POSE" in live.stdout  # 断言实测非平伸快照返回退出码 3 及待平伸状态
    assert "UNVERIFIED" in live.stdout and "NON_FLAT_POSE" in live.stdout  # 断言输出同时包含物理轴未验与非平伸提示

    # 传入不存在的 URDF 路径校验报错退出
    r_no_urdf = subprocess.run(
        [sys.executable, str(cli), "--eef-json", str(eef_p), "--joints-json", str(ok_j), "--urdf", str(tmp_path / "missing.urdf")],  # 指定缺失 URDF
        capture_output=True,  # 捕获标准输出与错误
        text=True,  # 按文本解码
    )
    assert r_no_urdf.returncode != 0  # 断言缺失 URDF 返回非零退出码

    null_p = tmp_path / "null.json"  # 准备内容为 JSON null 的畸变输入
    null_p.write_text("null", encoding="utf-8")  # 写入字面量 null
    r_null_j = subprocess.run([sys.executable, str(cli), "--eef-json", str(eef_p), "--joints-json", str(null_p)], capture_output=True, text=True, check=False)  # 关节文件传 null
    assert r_null_j.returncode != 0  # 断言拒绝 null 关节 JSON
    r_null_e = subprocess.run([sys.executable, str(cli), "--eef-json", str(null_p)], capture_output=True, text=True, check=False)  # EEF 文件传 null
    assert r_null_e.returncode != 0  # 断言拒绝 null EEF JSON


# 依赖真实样本 episode0，缺失时跳过
@requires_episode
def test_pika_static_axes_diagnostic_and_upstream_warnings(tmp_path: Path) -> None:  # 验证 Pika 静轴诊断与上游跳变告警汇总
    res = s21.verify_pika_static_axes(EPISODE_DIR, FILTER_PLAN)  # 运行样本 episode0 静态主轴运动诊断
    assert res["window_step_intervals"] == 15 and res["window_sample_count"] == 16  # 断言滑动窗口包含 15 个间隔即 16 个采样点
    assert res["arms"]["left"]["best_motion_windows"]["+X"]["cosine"] > 0.90  # 断言左臂 +X 主运动窗余弦对齐 >0.90
    assert res["arms"]["left"]["best_motion_windows"]["-Z"]["cosine"] > 0.90  # 断言左臂 -Z 主运动窗余弦对齐 >0.90

    warn = s21.collect_upstream_uncertainty_warnings(EPISODE_DIR, FILTER_PLAN, EXTRINSICS_YAML)  # 收集上游 Stage 1 与手眼不确定性告警
    assert warn["stage1_verdict"] == "WARN"  # 断言上游 Stage 1 结论为 WARN
    assert warn["stage1_raw_pose_jump_counts"]["localization/pose/pika_h"] == 19  # 断言原始头部追踪位姿跳变数为 19
    assert warn["stage1_retained_residual_jump_counts"]["localization/pose/pika_h"] == 19  # 断言未切分时保留的残余跳变数仍为 19
    assert warn["handeye_reproj_rmse_px"] > 8.0  # 断言当前手眼标定重投影 RMSE >8 px

    split_plan = json.loads(FILTER_PLAN.read_text(encoding="utf-8"))  # 读取过滤计划副本用于模拟切分
    for b in split_plan["episodes"][0]["pose_jump_breaks"]:  # 遍历全部位姿跳变断点记录
        if b["channel"] == "localization/pose/pika_h":  # 筛选头部 pika_h 通道断点
            b["applied_split"] = True  # 模拟上游已对这些跳变执行分段切分
    split_plan_p = tmp_path / "split_plan.json"  # 构造模拟切分后计划路径
    split_plan_p.write_text(json.dumps(split_plan), encoding="utf-8")  # 写出模拟计划 JSON
    warn_split = s21.collect_upstream_uncertainty_warnings(EPISODE_DIR, split_plan_p, EXTRINSICS_YAML)  # 重新统计告警计数
    assert warn_split["stage1_raw_pose_jump_counts"]["localization/pose/pika_h"] == 19  # 断言原始跳变统计仍保持 19
    assert warn_split["stage1_retained_residual_jump_counts"]["localization/pose/pika_h"] == 0  # 断言切分后残余跳变归零


def test_autolife_live_hardware_snapshot_matches_urdf_fk() -> None:  # 验证仓库内实测硬件快照与 URDF FK 吻合
    eef_live = json.loads(LIVE_SNAPSHOT_EEF_JSON.read_text(encoding="utf-8"))  # 读取实测 EEF 位姿快照
    joints_live = json.loads(LIVE_SNAPSHOT_JOINTS_JSON.read_text(encoding="utf-8"))  # 读取实测关节角快照
    res = s21.verify_autolife_eef_feedback(eef_live, urdf_path=URDF_PATH, joints_payload=joints_live)  # 执行实测快照 FK 对齐验证
    assert res["overall_status"] == "PENDING_FLAT_POSE"  # 断言非平伸构型下总状态为 PENDING_FLAT_POSE
    assert res["physical_axes_status"] == "UNVERIFIED"  # 断言物理轴方向尚未通过实机动作验证
    assert res["sync_status"] == "PASS"  # 断言 EEF 与关节快照时间戳同步通过
    for side in ("left", "right"):  # 检查左右双臂指标
        arm = res["arms"][side]  # 读取单臂验证摘要
        assert arm["fk_status"] == "PASS"  # 断言单臂 FK 与 URDF 一致
        assert arm["geometry_status"] == "PASS"  # 断言单臂夹爪几何校验通过
        assert arm["flat_reach_status"] == "NON_FLAT_POSE"  # 断言当前构型标记为非平伸态
        assert arm["urdf_fk_rot_err_deg"] < 1e-3  # 断言实测旋转误差 <0.001 deg
        assert arm["urdf_fk_pos_err_mm"] < 1e-2  # 断言实测位置误差 <0.01 mm


def test_autolife_position_and_gripper_sign_are_separate_checks(monkeypatch: pytest.MonkeyPatch) -> None:  # 验证位置误差与夹爪朝向符号检查相互独立
    eef = json.loads(LIVE_SNAPSHOT_EEF_JSON.read_text())  # 读取实测 EEF 快照
    joints = json.loads(LIVE_SNAPSHOT_JOINTS_JSON.read_text())  # 读取实测关节快照
    x = eef["right_eef_pose"]["position"][0]  # 记录右臂原始 X 坐标（m）
    eef["right_eef_pose"]["position"][0] = x + 0.1  # 人为注入 +0.1 m（100 mm）X 轴平移偏差
    shifted = s21.verify_autolife_eef_feedback(eef, urdf_path=URDF_PATH, joints_payload=joints)  # 执行平移故障样本校验
    right = shifted["arms"]["right"]  # 提取右臂校验结果
    assert right["urdf_fk_pos_err_mm"] == pytest.approx(100.0)  # 断言位置误差精确报出 100.0 mm
    assert shifted["overall_status"] == right["fk_status"] == "FAIL"  # 断言总状态与右臂 FK 均判失败
    assert right["urdf_fk_rot_ok"] and not right["urdf_fk_pos_ok"]  # 断言仅位置检查失败而旋转仍正常
    eef["right_eef_pose"]["position"][0] = x  # 恢复右臂 X 坐标以便独立测试朝向符号故障
    monkeypatch.setattr(orientation_audit, "R_AUTOLIFE_FROM_CANONICAL", orientation_audit.R_AUTOLIFE_FROM_CANONICAL.T)  # 转置规范旋转矩阵模拟 180° 符号翻转
    flipped = s21.verify_autolife_eef_feedback(eef, urdf_path=URDF_PATH, joints_payload=joints)  # 执行符号翻转故障样本校验
    assert flipped["overall_status"] == "FAIL"  # 断言总状态判失败
    for arm in flipped["arms"].values():  # 遍历左右双臂结果
        assert arm["fk_status"] == "PASS"  # 断言纯 FK 与关节数据本身仍通过
        assert arm["geometry_status"] == "FAIL" and arm["geometry_err_deg"] > 179.9  # 断言独立几何校验捕获到 ≈180° 朝向翻转


def test_autolife_bad_pair_is_not_validated_as_same_instant() -> None:  # 验证不同步或无时间戳的快照不会被当作同一时刻校验
    eef = json.loads(LIVE_SNAPSHOT_EEF_JSON.read_text())  # 读取实测 EEF 快照
    joints = json.loads(LIVE_SNAPSHOT_JOINTS_JSON.read_text())  # 读取实测关节快照
    joints["timestamp"] = eef["timestamp"] + 0.100  # 注入 100 ms 时间戳偏移超限
    result = s21.verify_autolife_eef_feedback(eef, urdf_path=URDF_PATH, joints_payload=joints)  # 执行失步快照校验
    assert result["overall_status"] == result["sync_status"] == "FAIL"  # 断言总状态与同步状态均判失败
    del joints["timestamp"]  # 删除关节快照时间戳模拟元数据缺失
    result = s21.verify_autolife_eef_feedback(eef, urdf_path=URDF_PATH, joints_payload=joints)  # 重新执行缺失时间戳校验
    assert result["sync_status"] == "UNVERIFIED" and result["overall_status"] != "PASS"  # 断言同步标记为未验证且总状态不得通过


def test_310_feedback_distinguishes_angle_units_and_quaternion_order() -> None:  # 验证校验器能区分角度单位错与四元数顺序错
    """同一对实测快照，分别注入错误的角度单位和四元数顺序。"""
    eef = json.loads(LIVE_SNAPSHOT_EEF_JSON.read_text())  # 读取实测 EEF 快照
    joints = json.loads(LIVE_SNAPSHOT_JOINTS_JSON.read_text())  # 读取实测关节快照
    wrong_units = copy.deepcopy(joints)  # 深拷贝关节快照用于注入弧度当度数的错误
    wrong_order = copy.deepcopy(eef)  # 深拷贝 EEF 快照用于注入四元数分量顺序错误
    for group in s21.AUTOLIFE_JOINT_GROUPS:  # 遍历全部 AutoLife 关节组
        wrong_units[group]["position"] = np.degrees(joints[group]["position"]).tolist()  # 将原本已是度的数值再做 rad→deg 放大 ≈57.3 倍
    for side in ("left", "right"):  # 遍历左右双臂末端字段
        field = side + "_eef_pose"  # 拼接末端位姿字典键名
        wrong_order[field]["rotation"] = np.roll(eef[field]["rotation"], -1).tolist()  # 循环左移 1 位将 xyzw 错变为 yzwx 顺序
    rad = s21.verify_autolife_eef_feedback(eef, urdf_path=URDF_PATH, joints_payload=wrong_units)  # 校验角度单位错乱样本
    wxyz = s21.verify_autolife_eef_feedback(wrong_order, urdf_path=URDF_PATH, joints_payload=joints)  # 校验四元数序错乱样本
    assert rad["overall_status"] == wxyz["overall_status"] == "FAIL"  # 断言两类故障均被判定 FAIL
    for side in ("left", "right"):
        assert rad["arms"][side]["urdf_fk_pos_err_mm"] > 250
        assert rad["arms"][side]["urdf_fk_rot_err_deg"] > 80
        assert wxyz["arms"][side]["urdf_fk_pos_err_mm"] < 1e-9
        assert wxyz["arms"][side]["urdf_fk_rot_err_deg"] > 90
