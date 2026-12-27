#!/usr/bin/env python3
"""Stage 1 -> Stage 5 端到端闭环、四组曲线对比与 AutoLife 310 Rerun 操作回放自动化回归测试。"""

from __future__ import annotations  # 启用延迟求值类型注解

import json  # 读写与深拷贝 JSON 测试报告及配置
import math  # 提供角度弧度转换与非有限浮点常量
import re  # 正则检测 RRD UI 文本中的非 ASCII 字符
import shutil  # 定位系统 PATH 中的 rerun CLI 可执行文件
import subprocess  # 调用外部 rerun CLI 执行校验与打印
import sys  # 获取当前 Python 解释器所在目录以兜底查找 rerun
import xml.etree.ElementTree as ET  # 解析生成的 SVG DOM 检查文本与折线几何
from pathlib import Path  # 跨平台路径对象与文件读写接口
from unittest import mock  # 注入故障桩以验证对抗性拦截逻辑

import numpy as np  # 矩阵运算、数值比较与 SE(3) 位姿构造
import pytest  # 测试断言、异常捕获与条件跳过装饰器

from embodiment_specs import (
    AUTOLIFE_LEG_WAIST_JOINTS,
    AUTOLIFE_NECK_JOINTS,
    autolife_wrist_to_canonical,
)
from policy_contract import CANONICAL_TABLE_STATE_FORMAT, TABLE_AXES, unpack_bimanual_action_20d, unpack_state_20d
import robot_kinematics
from robot_kinematics import (
    Bimanual7DofArmIK,
    ParallelFourBarGripperKinematics,
    load_urdf_kinematics,
)
from robot_posture.rollout_init_pose import load_rollout_init_pose_json
import robot_safety
from robot_safety import (
    ExecutionMode,
    SafeMotionExecutor,
    SafetyConfig,
)
from se3_math import (
    MonotonicPiecewiseLinear1D,
    axis_angle_to_rotmat,
    quat_xyzw_to_rotmat,
    rotmat_to_quat_xyzw,
    rotmat_to_rotvec,
    validate_se3,
)
from verification import e2e_sim as e2e_pkg
from verification.e2e_sim import (
    dataset_episode_loader,
    playback as e2e,
    sim_clock,
    svg_report,
)
from verification.e2e_sim.upstream_gates import verify_stage_2


def _has_module(name: str) -> bool:  # 探测可选依赖模块是否可导入
    try:  # 捕获导入期间的缺失或运行期异常
        __import__(name)  # 动态尝试导入指定模块名
        return True  # 导入成功表示依赖可用
    except Exception:  # 可选依赖不可用时降级返回 False
        return False  # 标记该可选依赖不可用


HAS_PYARROW = _has_module("pyarrow")  # 是否安装 pyarrow（parquet 读取依赖）
HAS_RERUN = _has_module("rerun") and _has_module("cv2")  # 是否同时安装 rerun 与 OpenCV（视频解码依赖）
HAS_REAL_DATA = e2e.DEFAULT_RAW_EPISODE.is_dir() and e2e.DEFAULT_LEROBOT_DATASET.is_dir()  # 真实原始与 LeRobot 数据目录是否均存在


# 定义 Liang-Barsky 线段与轴对齐矩形相交检测函数
def _segment_intersects_box(
    x1: float, y1: float, x2: float, y2: float, bx0: float, by0: float, bx1: float, by1: float  # 线段端点与矩形左下/右上边界坐标
) -> bool:  # 返回线段与矩形是否相交
    """Liang-Barsky 精确线段-矩形碰撞检测（覆盖整条线段，而非仅端点）。"""
    dx, dy = x2 - x1, y2 - y1  # 计算线段方向分量 (dx, dy)
    t0, t1 = 0.0, 1.0  # 初始化参数区间 [t0, t1] 对应整条线段
    for p, q in ((-dx, x1 - bx0), (dx, bx1 - x1), (-dy, y1 - by0), (dy, by1 - y1)):  # 遍历左/右/下/上四条裁剪边界不等式 p*t <= q
        if abs(p) < 1e-12:  # 线段平行于当前边界
            if q < 0.0:  # 线段整体位于该边界外侧则必然不相交
                return False  # 提前判定无碰撞
        else:  # 线段与当前边界存在交点参数 r
            r = q / p  # 计算与当前边界直线的交点参数 r
            if p < 0.0:  # 由外向内进入边界，收紧下界 t0
                if r > t1:  # 新下界超过当前上界说明无交集
                    return False  # 判定无碰撞
                t0 = max(t0, r)  # 更新有效参数下界 t0
            else:  # 由内向外离开边界，收紧上界 t1
                if r < t0:  # 新上界小于当前下界说明无交集
                    return False  # 判定无碰撞
                t1 = min(t1, r)  # 更新有效参数上界 t1
    return t0 <= t1  # 参数区间非空即线段与矩形相交


def _assert_svg_geometry_clean(svg_path: Path) -> None:  # 断言 SVG 无文本裁切、重叠及折线穿字
    root = ET.parse(svg_path).getroot()  # 解析 SVG 文件根节点
    W = float(root.attrib["width"])  # 读取画布总宽度（像素）
    H = float(root.attrib["height"])  # 读取画布总高度（像素）
    ns = "{http://www.w3.org/2000/svg}"  # SVG 默认 XML 命名空间前缀
    # 各类文本 CSS class 对应的字号表（像素）
    font_sizes = {"title": 20.0, "sub": 13.0, "ptitle": 14.0, "tick": 11.0, "leg": 11.0, "badge": 12.0}
    text_boxes: list[tuple[str, float, float, float, float]] = []  # 收集 (文本, x0, y0, x1, y1) 包围盒列表
    for el in root.findall(f".//{ns}text"):  # 遍历 SVG 中全部 text 元素
        txt = (el.text or "").strip()  # 提取去除首尾空白的文本内容
        if not txt:  # 跳过空文本节点
            continue  # 进入下一个 text 元素
        fs = font_sizes.get(el.attrib.get("class", "tick"), 12.0)  # 按 class 查字号，未知类回退 12px
        x, y = float(el.attrib["x"]), float(el.attrib["y"])  # 读取 SVG 文本锚点坐标
        est_w = len(txt) * fs * 0.56  # 按平均字符宽高比 0.56 估算文本像素宽度
        anchor = el.attrib.get("text-anchor", "start")  # 读取水平对齐方式（默认为左对齐 start）
        if anchor == "middle":  # 居中对齐时左右各占一半宽度
            x0, x1 = x - 0.5 * est_w, x + 0.5 * est_w  # 计算居中文本框水平范围
        elif anchor == "end":  # 右对齐时文本框位于锚点左侧
            x0, x1 = x - est_w, x  # 计算右对齐文本框水平范围
        else:  # 左对齐时文本框位于锚点右侧
            x0, x1 = x, x + est_w  # 计算左对齐文本框水平范围
        y0, y1 = y - fs * 0.85, y + fs * 0.25  # 按字高上伸 0.85、下延 0.25 估算垂直范围
        # 断言估算文本框完全落在 [0, W] x [0, H] 画布内
        assert 0.0 <= x0 and x1 <= W and 0.0 <= y0 and y1 <= H, f"Clipped text {txt!r}: {(x0, y0, x1, y1)}"
        text_boxes.append((txt, x0, y0, x1, y1))  # 登记文本框用于后续重叠与穿线检测

    for i in range(len(text_boxes)):  # 外层枚举首个文本框
        t1, ax0, ay0, ax1, ay1 = text_boxes[i]  # 解包第 i 个文本框边界
        for j in range(i + 1, len(text_boxes)):  # 内层枚举后续文本框避免重复配对
            t2, bx0, by0, bx1, by1 = text_boxes[j]  # 解包第 j 个文本框边界
            # 允许 1px 以内边界贴合，禁止任意两段文本出现实质性二维重叠
            assert not (min(ax1, bx1) - max(ax0, bx0) > 1.0 and min(ay1, by1) - max(ay0, by0) > 1.0), (
                f"Text overlap {t1!r} vs {t2!r}"  # 报错输出发生重叠的两段文本
            )

    for pl in root.findall(f".//{ns}polyline"):  # 遍历全部折线元素检查曲线是否穿过文字
        pts_raw = (pl.attrib.get("points") or "").strip().split()  # 拆分折线顶点坐标字符串
        pts = [tuple(map(float, p.split(","))) for p in pts_raw]  # 解析为 (x, y) 浮点坐标序列
        for k in range(len(pts) - 1):  # 逐段检查相邻顶点构成的线段
            x1, y1 = pts[k]  # 当前线段起点坐标
            x2, y2 = pts[k + 1]  # 当前线段终点坐标
            for txt, bx0, by0, bx1, by1 in text_boxes:  # 与所有已登记文本框逐一碰撞检测
                # 断言折线段不穿透任何文本框内部
                assert not _segment_intersects_box(x1, y1, x2, y2, bx0, by0, bx1, by1), (
                    f"Segment ({x1},{y1})->({x2},{y2}) intersects text {txt!r}"  # 报错输出穿字的线段端点与文本内容
                )


def test_7dof_fk_jacobian_ik_and_strict_inputs() -> None:
    """验证 7-DOF FK、解析雅可比、IK 精度及布尔/非有限/标量输入严格拦截。"""
    ik = e2e.make_autolife_arm_ik(e2e.DEFAULT_URDF, neck_deg=(0.0, -25.0, 0.0))
    kin21 = load_urdf_kinematics(e2e.DEFAULT_URDF)

    for side in ("left", "right"):  # 分别验证左臂与右臂
        cap = side.capitalize()  # 首字母大写以匹配 URDF link 命名
        lo, hi = ik.joint_limits_rad(side)  # 读取 7 个关节弧度下限与上限
        # 构造非零且避开奇异位形与限位的测试关节角（度转弧度）
        q_test = np.radians(
            np.array([-22.0, -18.0, 14.0, 82.0, -12.0, 8.0, 18.0])  # 左臂测试关节角（度）
            if side == "left"  # 按左右臂选择镜像对称测试姿态
            else np.array([18.0, 14.0, -16.0, -88.0, 15.0, -9.0, 22.0])  # 右臂测试关节角（度）
        )
        T_ours, J_ana = ik.fk_and_jacobian(side, q_test)  # 计算本模块腕部 FK 与 6x7 解析几何雅可比
        jmap = {"Joint_Neck_Roll": 0.0, "Joint_Neck_Pitch": -25.0, "Joint_Neck_Yaw": 0.0}  # 构造独立 FK 的颈部关节字典（度）
        for jn, qv in zip(ik.arm_joint_names(side), q_test):  # 写入当前手臂 7 个关节角（转回度）
            jmap[jn] = math.degrees(float(qv))  # 弧度转为 URDF 通用接口使用的角度
        # 以零点基座 Link_Zero_Point 为基准独立计算腕部位姿
        T_s21 = kin21.fk(f"Link_{cap}_Wrist_Lower_to_Gripper", jmap, base_link="Link_Zero_Point")
        assert float(np.max(np.abs(T_ours - T_s21))) < 1e-12  # 断言两套 FK 矩阵元素最大误差 < 1e-12

        eps = 1e-6  # 中心有限差分扰动步长（弧度）
        J_fd = np.zeros((6, 7), dtype=np.float64)  # 预分配 6x7 数值差分雅可比矩阵
        for k in range(7):  # 对 7 个关节逐维求中心差分
            qp, qm = q_test.copy(), q_test.copy()  # 复制基准关节角构造正负扰动
            qp[k] += eps  # 第 k 关节正向扰动 +eps
            qm[k] -= eps  # 第 k 关节负向扰动 -eps
            Tp, Tm = ik.fk(side, qp), ik.fk(side, qm)  # 计算正负扰动下的末端位姿
            J_fd[:3, k] = (Tp[:3, 3] - Tm[:3, 3]) / (2.0 * eps)  # 前 3 行：线速度差分列（m/rad）
            J_fd[3:, k] = rotmat_to_rotvec(Tp[:3, :3] @ Tm[:3, :3].T) / (2.0 * eps)  # 后 3 行：空间角速度差分列（rad/rad）
        assert float(np.max(np.abs(J_ana - J_fd))) < 1e-5  # 断言解析雅可比与数值差分最大误差 < 1e-5

        q_sol, T_ach, pe_mm, re_deg = ik.solve_initial(side, T_ours)  # 对目标位姿执行初值 IK 求解
        assert pe_mm < 0.05 and re_deg < 0.01  # 断言位置误差 < 0.05mm 且姿态误差 < 0.01deg
        assert np.all(q_sol >= lo) and np.all(q_sol <= hi)  # 断言解出的关节角严格在 URDF 限位内
        assert float(np.linalg.norm(T_ach[:3, 3] - T_ours[:3, 3])) * 1000.0 < 0.05  # 独立复算三维位置误差 < 0.05mm

    with pytest.raises(ValueError):  # 验证 FK 拒绝布尔数组输入
        ik.fk("left", np.array([True, False, False, False, False, False, False]))  # 传入 bool dtype 关节向量
    with pytest.raises(ValueError):  # 验证 IK 拒绝含无穷大的关节初值
        ik.solve_ik("left", np.eye(4), np.array([math.inf] * 7))  # 传入 inf 关节向量
    with pytest.raises(ValueError):  # 验证 IK 拒绝标量替代 7 维关节向量
        # 故意传入标量以检验维度校验
        ik.solve_ik("left", np.eye(4), 0.0)  # type: ignore[arg-type]
    with pytest.raises(ValueError):  # 验证 IK 拒绝布尔值作为位置容差
        # 故意传入 bool 以防其被当作 1.0 接受
        ik.solve_ik("left", np.eye(4), np.zeros(7), tol_pos_m=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError):  # 验证 IK 拒绝无穷大位置容差
        ik.solve_ik("left", np.eye(4), np.zeros(7), tol_pos_m=math.inf)  # 传入 inf 容差
    gkin = e2e.make_autolife_gripper_kinematics(e2e.DEFAULT_URDF)
    with pytest.raises(ValueError):
        gkin.expand_mimic_joints_rad("left", float("nan"))
    with pytest.raises(ValueError):
        gkin.expand_mimic_joints_rad("left", np.array(True))  # type: ignore[arg-type]
    with pytest.raises(ValueError):  # 验证虚拟时钟拒绝 NaN 睡眠时长
        e2e.VirtualClock().sleep(float("nan"))  # 传入 NaN 秒
    with pytest.raises(ValueError):  # 验证虚拟时钟拒绝 0 维布尔数组时长
        # 故意传入 bool 标量数组触发类型拒收
        e2e.VirtualClock().sleep(np.array(True))  # type: ignore[arg-type]
    with pytest.raises(ValueError):  # 验证虚拟时钟拒绝负数睡眠时长
        e2e.VirtualClock().sleep(-0.01)  # 传入 -10ms 非法倒退时长


def test_4bar_gripper_361pt_monotonicity_and_backend_atomicity() -> None:
    """验证 361 点全量单调检验（含中间点反转拦截）与后端原子提交/夹爪同步。"""
    s2_rep, _, gkin = verify_stage_2(e2e.DEFAULT_URDF, "pad_bbox_center")
    for side in ("left", "right"):
        res = s2_rep["gripper_4bar_361pt_check"][side]
        assert res["status"] == "PASS" and res["points_checked"] == 361

    valid_knots = list(gkin.gap_to_master_rad_curve("left").knots)
    step_dir = 1.0 if valid_knots[1][1] > valid_knots[0][1] else -1.0
    bad_knots = list(valid_knots)
    bad_knots[4] = (bad_knots[4][0], bad_knots[2][1] - step_dir * math.radians(2.0))
    with pytest.raises(ValueError, match="strictly monotonic"):
        MonotonicPiecewiseLinear1D.from_knots(bad_knots, name="bad_opening_curve")

    ik = e2e.make_autolife_arm_ik(e2e.DEFAULT_URDF, neck_deg=e2e.DEFAULT_NECK_DEG)
    T_l0 = ik.fk("left", np.radians([-20.0, -15.0, 10.0, 90.0, 0.0, 0.0, 0.0]))  # 计算左臂初始腕部参考位姿（度转弧度）
    T_r0 = ik.fk("right", np.radians([20.0, 15.0, -10.0, -90.0, 0.0, 0.0, 0.0]))  # 计算右臂初始腕部参考位姿（度转弧度）
    with pytest.raises(ValueError):  # 验证仿真后端拒绝布尔值作为初始夹爪开合度
        e2e.AutolifeUrdfSimBackend(  # 尝试构造含非法布尔夹爪初值的仿真后端
            # 故意在 left 夹爪传入 True 测试类型校验
            ik, gkin, initial_T_wrist={"left": T_l0, "right": T_r0}, initial_gripper_01={"left": True, "right": 0.5}  # type: ignore[dict-item]
        )

    clk = e2e.VirtualClock()  # 创建确定性虚拟时钟避免真实 sleep
    bk = e2e.AutolifeUrdfSimBackend(  # 创建合法双臂初始状态的仿真后端（夹爪开合 0.8）
        ik, gkin, initial_T_wrist={"left": T_l0, "right": T_r0}, initial_gripper_01={"left": 0.8, "right": 0.8}, clock=clk  # 注入双臂初始位姿、夹爪与虚拟时钟
    )
    bk.publish_gripper({"left_gripper_target_joints_position": [180.0]})  # 发布左夹爪目标关节位置（180 度）
    # 断言观测回读开合度与内部帧状态记录保持精确同步
    assert abs(bk.read_observation().left_gripper_01 - bk.frame_states[0]["left"]["gripper_01"]) < 1e-12

    orig_solve = ik.solve_ik  # 保存原始 solve_ik 方法供单侧透传调用
    snap_l_pos = bk.read_observation().left_pos.copy()  # 快照失败前的左腕位置
    snap_n_eef = len(bk.published_eef_commands)  # 快照失败前的 EEF 指令计数
    snap_n_fs = len(bk.frame_states)  # 快照失败前的帧状态计数

    def _fail_right(side, *args, **kwargs):  # 构造左臂成功、右臂抛错的故障桩
        if side == "right":  # 仅在右臂 IK 阶段注入异常
            raise RuntimeError("injected_right_ik_fail")  # 模拟右臂 IK 求解失败
        return orig_solve(side, *args, **kwargs)  # 左臂正常调用原求解器验证事务回滚

    with mock.patch.object(ik, "solve_ik", side_effect=_fail_right):  # 挂载右臂故障桩
        with pytest.raises(RuntimeError, match="injected_right_ik_fail"):  # 断言异常透传给调用方
            bk.publish_eef_pose(  # 发布左腕 +2mm 偏移、右腕不变的双臂目标位姿
                {
                    "pos_left_in_robot": (T_l0[:3, 3] + np.array([0.002, 0.0, 0.0])).tolist(),  # 左腕沿 X 轴前移 2mm
                    "quat_left_in_robot": rotmat_to_quat_xyzw(T_l0[:3, :3]).tolist(),  # 左腕姿态保持不变
                    "pos_right_in_robot": T_r0[:3, 3].tolist(),  # 右腕位置保持不变
                    "quat_right_in_robot": rotmat_to_quat_xyzw(T_r0[:3, :3]).tolist(),  # 右腕姿态保持不变
                }
            )
    assert np.allclose(bk.read_observation().left_pos, snap_l_pos)  # 断言左腕状态未发生半提交脏写
    assert len(bk.published_eef_commands) == snap_n_eef  # 断言 EEF 指令日志未追加半成品记录
    assert len(bk.frame_states) == snap_n_fs  # 断言帧状态列表未追加半成品记录


@pytest.mark.parametrize("with_head,mode", [(False, "umi"), (True, "umi_ego")])
def test_replay_raw_camera_layout(tmp_path: Path, with_head: bool, mode: str) -> None:
    from tests.policy.data_pipeline.test_interactive_pipeline import _write_raw_episode
    from verification.e2e_sim.upstream_gates import verify_stage_1

    episode = tmp_path / "episode0"
    _write_raw_episode(episode, n_frames=35, include_head=with_head)
    report = verify_stage_1(episode, 35)
    assert report["status"] == "PASS"
    assert report["mode"] == mode
    assert report["kept_frames"] == 35


def test_offline_synthetic_e2e_fuses_and_adversarial_mutations(tmp_path: Path) -> None:  # 测试离线合成全链路与对抗变异拦截
    """验证离线合成全链路、四组曲线、chunk 边界节拍、三道熔断、以及多类对抗变异拒收。"""
    with pytest.raises(ValueError):  # 验证缺省数据源且禁用离线合成时必须报错
        e2e.run_stage_1_to_5_e2e(raw_episode_dir=None, lerobot_dataset_dir=None, allow_offline_synthetic=False)  # 触发缺数据源拒收
    with pytest.raises(FileNotFoundError):  # 验证显式指定不存在原始目录时抛 FileNotFoundError
        e2e.run_stage_1_to_5_e2e(raw_episode_dir=tmp_path / "missing_raw", lerobot_dataset_dir=None, allow_offline_synthetic=True)  # 触发缺失路径拒收
    with pytest.raises(ValueError):  # 验证合成帧数 < 2 时拒绝执行（无法构成状态转移）
        e2e.run_stage_1_to_5_e2e(raw_episode_dir=None, lerobot_dataset_dir=None, allow_offline_synthetic=True, synthetic_frames=1)  # 触发最小帧数拒收
    with pytest.raises(ValueError):  # 验证 episode_index 拒绝布尔值 False（防止伪装为 0）
        # 故意传入 bool 作为 episode_index 检查严格整数校验
        e2e.run_stage_1_to_5_e2e(raw_episode_dir=None, lerobot_dataset_dir=None, allow_offline_synthetic=True, episode_index=False)  # type: ignore[arg-type]

    # 运行 36 帧（35 次转移）离线合成全链路，验证 chunk_size=20 与 k_exec=10 边界节拍
    rep, trace = e2e.run_stage_1_to_5_e2e(
        raw_episode_dir=None,  # 不读取真实原始录制目录
        lerobot_dataset_dir=None,  # 不读取真实 LeRobot 数据集
        start_offset_m=(0.0, 0.0, 0.0),  # 零起始偏置直接对接第 0 帧
        chunk_size=20,  # 每次推理生成 20 步动作块
        k_exec=10,  # 每个动作块仅执行前 10 步后重规划
        control_hz=8.0,  # 仿真控制频率 8 Hz
        allow_offline_synthetic=True,  # 显式允许离线合成 episode
        synthetic_frames=36,  # 合成 36 帧轨迹（产生 35 步动作）
    )
    assert rep["overall_status"] == "PASS"  # 断言正常合成闭环总体状态为 PASS
    s5 = rep["stage_5_safe_motion_and_7dof_ik"]  # 取出 Stage 5 安全执行与 IK 汇总指标
    # 断言 36 帧恰好发布并记录了 35 步 EEF 与夹爪指令
    assert s5["published_steps"] == 35 and s5["backend_eef_commands_recorded"] == 35 and s5["backend_gripper_commands_recorded"] == 35
    assert s5["ik_7dof_kinematics"]["urdf_velocity_limits_ok"] is True  # 断言全部关节速度未超出 URDF 限速
    fc_m = rep["four_curve_stage2_to_4_proof"]  # 取出四组曲线 Stage 2~4 一致性统计
    assert fc_m["right"]["raw_world_vs_base_max_pos_gap_m"] > 0.5  # 原始世界系与基座系应存在 >0.5m 明显偏差
    assert fc_m["right"]["proc_estar_step_max_pos_diff_mm"] < 0.05  # 处理后 E* 单步位移误差 < 0.05mm
    assert fc_m["right"]["raw_gripper_pearson_corr"] < -0.95  # 原始夹爪读数与 AutoLife 方向反向（相关系数 < -0.95）
    assert fc_m["right"]["proc_gripper_pearson_corr"] > 0.9999  # 映射后夹爪开合度高度正相关（> 0.9999）
    table_report = rep["stage_4_inter_hand_and_state_loop"]
    assert table_report["table_calibration_source"] == "offline_synthetic"
    for hand in ("left", "right"):
        assert table_report["table_pose_error"][hand]["max_pos_mm"] < 0.05
        assert table_report["table_pose_error"][hand]["max_rot_deg"] < 0.05
    assert fc_m["inter_hand_H_t_max_pos_diff_mm"] < 0.05
    assert fc_m["right"]["proc_base_max_pos_diff_mm"] < 0.02
    assert rep["stage_4_inter_hand_and_state_loop"]["closed_loop_base_frame_max_pos_err_mm"] < 0.02
    assert s5["clamped_steps"] == 0 and s5["estop_triggered"] is False
    assert s5["quaternion_continuity"]["left"]["sign_flips"] == 0
    assert s5["quaternion_continuity"]["right"]["sign_flips"] == 0  # 双手相对位姿 H_t 位置一致性误差 < 0.05mm

    for syn_n in (10, 20):  # 分别验证 10 帧（单 chunk）与 20 帧（跨 chunk）下的超距起始偏置熔断
        rep_fail, trace_fail = e2e.run_stage_1_to_5_e2e(  # 执行注入超距偏置的失败闭环
            raw_episode_dir=None,  # 使用离线合成数据
            lerobot_dataset_dir=None,  # 不加载真实 LeRobot 目录
            start_offset_m=(0.0, 0.0, 0.25),  # 注入 Z 轴 +25cm 超距起始偏置触发保护
            k_exec=10,  # 保持重规划步长 10
            allow_offline_synthetic=True,  # 允许离线合成
            synthetic_frames=syn_n,  # 当前测试用例帧数
        )
        assert rep_fail["overall_status"] == "FAIL"  # 断言整体判定为 FAIL
        assert rep_fail["stage_4_inter_hand_and_state_loop"]["status"] == "FAIL"  # Stage 4 状态闭环必须标 FAIL
        assert rep_fail["stage_5_safe_motion_and_7dof_ik"]["status"] == "FAIL"  # Stage 5 安全执行必须标 FAIL
        assert rep_fail["stage_5_safe_motion_and_7dof_ik"]["quaternion_continuity"]["status"] == "FAIL"  # 零发布步时四元数连续性不得伪装 PASS
        assert rep_fail["stage_5_safe_motion_and_7dof_ik"]["ik_7dof_kinematics"]["status"] == "FAIL"  # 零发布步时 IK 状态不得伪装 PASS
    fail_svg = tmp_path / "fail_zero_steps.svg"  # 临时目录中的零发布步失败报告 SVG 路径
    e2e.generate_stage_1_to_5_svg(fail_svg, rep_fail, trace_fail)  # 生成失败场景 SVG 报告
    assert "No published ROS2 EEF commands (0 steps)" in fail_svg.read_text(encoding="utf-8")  # 断言 SVG 明确提示 0 步发布
    _assert_svg_geometry_clean(fail_svg)  # 校验失败版 SVG 无文字裁切与重叠

    # 篡改头摄标定 (+30mm) 必须被独立 URDF FK 交叉核验拦截
    orig_cam = robot_kinematics.compute_urdf_camera_optical_pose

    def _corrupt_cam(*args, **kwargs):
        T = orig_cam(*args, **kwargs).copy()
        T[0, 3] += 0.03
        return T

    with mock.patch.object(robot_kinematics, "compute_urdf_camera_optical_pose", side_effect=_corrupt_cam):
        rep_cam, _ = e2e.run_stage_1_to_5_e2e(  # 运行受篡改的合成闭环验证 Stage 4 拦截
            raw_episode_dir=None,  # 离线合成数据源
            lerobot_dataset_dir=None,  # 无真实 LeRobot 数据
            start_offset_m=(0.0, 0.0, 0.0),  # 正常零偏置确保仅相机篡改触发失败
            allow_offline_synthetic=True,  # 启用合成数据
            synthetic_frames=20,  # 合成 20 帧
        )
    assert rep_cam["stage_4_inter_hand_and_state_loop"]["status"] == "FAIL"  # 断言 Stage 4 捕获相机 FK 不一致
    assert rep_cam["overall_status"] == "FAIL"  # 断言总结果被置为 FAIL

    # 篡改 action 夹爪或注入 +20mm 共模平移必须被 Stage 3 拦截
    orig_syn = dataset_episode_loader.build_synthetic_e2e_episode  # 保存原合成 episode 构造函数

    def _mut_grip(*args, **kwargs):  # 构造交换左右夹爪动作维度的对抗变异
        d = orig_syn(*args, **kwargs)  # 生成合法基准合成 episode
        d["actions"][:, 9], d["actions"][:, 19] = d["actions"][:, 19].copy(), d["actions"][:, 9].copy()  # 互换第 9 与 19 维夹爪动作
        return d  # 返回夹爪被互换的数据字典

    with mock.patch.object(dataset_episode_loader, "build_synthetic_e2e_episode", side_effect=_mut_grip):  # 注入夹爪互换篡改
        # 在零偏置下运行以单独验证夹爪校验
        rep_mg, _ = e2e.run_stage_1_to_5_e2e(
            raw_episode_dir=None, lerobot_dataset_dir=None, start_offset_m=(0.0, 0.0, 0.0), allow_offline_synthetic=True, synthetic_frames=20  # 零偏置 20 帧合成数据
        )
    assert rep_mg["stage_3_action_chunks"]["status"] == "FAIL" and rep_mg["overall_status"] == "FAIL"  # 断言 Stage 3 与总状态均为 FAIL

    def _mut_common_shift(*args, **kwargs):  # 构造双臂第 0 帧同向 +20mm 共模平移变异
        d = orig_syn(*args, **kwargs)  # 生成合法基准合成 episode
        d["actions"][0, 0] += 0.02  # 左臂 dx 增加 +20mm
        d["actions"][0, 10] += 0.02  # 右臂 dx 同步增加 +20mm（双手间距 H_t 不变）
        return d  # 返回含共模平移的数据字典

    with mock.patch.object(dataset_episode_loader, "build_synthetic_e2e_episode", side_effect=_mut_common_shift):  # 注入共模平移篡改
        # 在零偏置下验证 Stage 3 对共模漂移敏感
        rep_cs, _ = e2e.run_stage_1_to_5_e2e(
            raw_episode_dir=None, lerobot_dataset_dir=None, start_offset_m=(0.0, 0.0, 0.0), allow_offline_synthetic=True, synthetic_frames=20  # 零偏置 20 帧合成数据
        )
    assert rep_cs["stage_3_action_chunks"]["status"] == "FAIL" and rep_cs["overall_status"] == "FAIL"  # 断言共模平移被 Stage 3 拦截

    def _mut_table_origin(*args, **kwargs):
        data = orig_syn(*args, **kwargs)
        data["states"][:, [0, 10]] += 0.04
        return data

    with mock.patch.object(dataset_episode_loader, "build_synthetic_e2e_episode", side_effect=_mut_table_origin):
        shifted, fixed = e2e.run_stage_1_to_5_e2e(
            raw_episode_dir=None, lerobot_dataset_dir=None, init_pose_json=e2e.DEFAULT_INIT_POSE_JSON,
            allow_offline_synthetic=True, synthetic_frames=20,
        )
    stage = shifted["stage_4_inter_hand_and_state_loop"]
    assert stage["initial_inter_hand_pos_gap_mm"] < 1e-6
    for side in ("left", "right"):
        assert stage["table_pose_error"][side]["initial_pos_mm"] == pytest.approx(40.0, abs=1e-6)
        np.testing.assert_allclose(np.degrees(fixed["frame_states"][0][side]["q_rad"]),
                                   e2e.load_rollout_init_pose_json(e2e.DEFAULT_INIT_POSE_JSON)["arm_rest_deg"][side],
                                   rtol=0, atol=1e-10)
    assert fixed["preroll_steps"] == 0
    assert shifted["stage_3_action_chunks"]["status"] == "PASS"

    def _mut_initial_relative_pose(*args, **kwargs):
        data = orig_syn(*args, **kwargs)
        data["states"][0, 10] += 0.04
        return data

    with mock.patch.object(dataset_episode_loader, "build_synthetic_e2e_episode", side_effect=_mut_initial_relative_pose):
        mismatch, fixed = e2e.run_stage_1_to_5_e2e(
            raw_episode_dir=None, lerobot_dataset_dir=None, init_pose_json=e2e.DEFAULT_INIT_POSE_JSON,
            allow_offline_synthetic=True, synthetic_frames=20,
        )
    assert mismatch["stage_3_action_chunks"]["status"] == "FAIL"
    assert mismatch["stage_3_action_chunks"]["table_closure_max_pos_mm"] == pytest.approx(40.0, abs=1e-6)
    state_loop = mismatch["stage_4_inter_hand_and_state_loop"]
    assert state_loop["status"] == "FAIL"
    assert state_loop["table_pose_error"]["left"]["initial_pos_mm"] < 1e-6
    assert state_loop["table_pose_error"]["right"]["initial_pos_mm"] == pytest.approx(40.0, abs=1e-6)
    assert state_loop["initial_inter_hand_pos_gap_mm"] == pytest.approx(40.0, abs=1e-6)
    assert state_loop["closed_loop_base_frame_max_pos_err_mm"] < 0.02
    assert fixed["preroll_steps"] == 0
    preset = e2e.load_rollout_init_pose_json(e2e.DEFAULT_INIT_POSE_JSON)
    for side in ("left", "right"):
        first = fixed["frame_states"][0][side]
        np.testing.assert_allclose(np.degrees(first["q_rad"]), preset["arm_rest_deg"][side], rtol=0, atol=1e-10)
        assert first["gripper_01"] == preset["initial_gripper_01"][side] == 1.0

    orig_pub_grip = e2e.AutolifeUrdfSimBackend.publish_gripper  # 保存原始后端夹爪发布方法
    call_cnt = [0]  # 用单元素列表在闭包中累计调用次数

    def _drop_last_grip(self, payload):  # 构造丢弃第 19 次夹爪指令的通信丢包桩
        call_cnt[0] += 1  # 递增夹爪发布计数
        if call_cnt[0] == 19:  # 恰好丢弃最后一步夹爪指令
            return  # 静默吞掉不记录
        return orig_pub_grip(self, payload)  # 其余步数正常透传

    with mock.patch.object(e2e.AutolifeUrdfSimBackend, "publish_gripper", autospec=True, side_effect=_drop_last_grip):  # 挂载丢包桩
        # 20 帧对应 19 步，丢弃第 19 次夹爪指令
        rep_drop, _ = e2e.run_stage_1_to_5_e2e(
            raw_episode_dir=None, lerobot_dataset_dir=None, start_offset_m=(0.0, 0.0, 0.0), allow_offline_synthetic=True, synthetic_frames=20  # 零偏置 20 帧合成数据
        )
    assert rep_drop["stage_5_safe_motion_and_7dof_ik"]["backend_gripper_commands_recorded"] == 18  # 确认实际仅记录 18 条夹爪指令
    assert rep_drop["stage_5_safe_motion_and_7dof_ik"]["status"] == "FAIL"  # 断言 EEF 与夹爪计数失配触发 Stage 5 失败
    assert rep_drop["overall_status"] == "FAIL"  # 断言总结果标 FAIL

    ik = e2e.make_autolife_arm_ik(e2e.DEFAULT_URDF, neck_deg=e2e.DEFAULT_NECK_DEG)
    gkin = e2e.make_autolife_gripper_kinematics(e2e.DEFAULT_URDF)
    clk = e2e.VirtualClock()  # 创建虚拟时钟精确控制 50ms 间隔
    fs0 = trace["frame_states"][0]  # 复用合成轨迹第 0 帧合法初始状态
    bk = e2e.AutolifeUrdfSimBackend(  # 使用第 0 帧位姿与夹爪开合初始化仿真后端
        ik, gkin,  # 注入 IK 与夹爪运动学模型
        initial_T_wrist={"left": fs0["left"]["T_wrist"], "right": fs0["right"]["T_wrist"]},  # 初始双腕 SE(3) 位姿
        initial_gripper_01={"left": fs0["left"]["gripper_01"], "right": fs0["right"]["gripper_01"]},  # 初始双夹爪开合度
        clock=clk,  # 绑定虚拟时钟
    )
    # 构造启用运行时运动学熔断、不安装 OS 信号处理器的闭环安全配置
    cfg = SafetyConfig(mode=ExecutionMode.CLOSED_LOOP_SAFE, active_arms=("left", "right"), install_signal_handlers=False, enable_runtime_kinematic_fuses=True)
    # 使用虚拟时钟驱动安全执行器上下文
    with SafeMotionExecutor(cfg, backend=bk, monotonic_ns_fn=clk.monotonic_ns, wall_ns_fn=clk.wall_ns_now, sleep_fn=clk.sleep) as ex:
        _ = ex.read_observation()  # 读取首帧基线观测建立速度差分基准
        clk.sleep(0.05)  # 推进虚拟时钟 50ms
        bk._q_rad["left"][3] += math.radians(28.0)  # 在 50ms 内令左肘突变 +28 度（约 560 deg/s）模拟甩臂
        with pytest.raises(RuntimeError, match="Joint Whip E-Stop"):  # 断言读观测触发关节甩臂急停
            ex.read_observation()  # 再次采样触发熔断异常
        assert ex.is_estopped is True  # 断言执行器内部急停锁存标志置 True


# 缺少可选依赖 pyarrow 时跳过 parquet 契约测试
@pytest.mark.skipif(not HAS_PYARROW, reason="pyarrow not installed in system python")
def test_lerobot_manifest_and_parquet_strict_mutations(tmp_path: Path) -> None:  # 测试 LeRobot 元数据与 parquet 异常注入拦截
    """验证 manifest total_frames/total_episodes、uint8 回绕、1 帧 episode、浮点/空值/交错/乱序均被拦截。"""
    import pyarrow as pa  # 构造指定 Arrow 类型（如 uint8/float64/含 null）列
    import pyarrow.parquet as pq  # 写出测试用 parquet 分片文件

    # 内部夹具函数：在指定目录下构造最小合法或按需变异的 LeRobot 数据集
    def _write_ds(ds_dir: Path, *, deploy_ov=None, info_ov=None, ep_col=None, fr_col=None, gl_col=None) -> None:
        (ds_dir / "meta").mkdir(parents=True, exist_ok=True)  # 创建 meta 元数据目录
        (ds_dir / "data/chunk-000").mkdir(parents=True, exist_ok=True)  # 创建 parquet 数据分片目录
        deploy = {  # 构造默认部署契约元数据 autolife_deploy_meta.json
            "action_semantics": "canonical_e_star_20d",  # 动作语义：规范系 E* 20 维
            "action_chunk_representation": "chunk_anchored_se3",  # 在线动作块表示：块首锚定 SE(3)
            "parquet_action_storage": "step_delta_e_star_20d_composable_to_chunk_anchored",  # 落盘存储：可复合为块锚定的单步 E* 增量
            "mode": "umi_ego",
            "expected_state_format": CANONICAL_TABLE_STATE_FORMAT,
            "table_axes": list(TABLE_AXES),
            "table_fingerprint": "a" * 64,
            "rotation_6d_order": "column_major_r00_r10_r20_r01_r11_r21",  # 6D 旋转向量按列主序排列
            "state_dim": 20,  # 状态向量维度为 20
            "action_dim": 20,  # 动作向量维度为 20
            "control_hz": 30.0,  # 标称控制频率 30 Hz
            "chunk_size": 50,  # 动作块长度 50 步
            "recommended_bringup_k_exec": 10,  # 推荐上机联调执行步数 10
            "gripper_unit": "m",  # 1:1 物理米夹爪单位契约
        }
        if deploy_ov:  # 若传入部署元数据覆写项则合并
            deploy.update(deploy_ov)  # 用变异字段覆盖默认契约
        info = {  # 构造默认 info.json 数据集统计与特征描述
            "fps": 30,  # 数据集帧率 30 fps
            "total_frames": 6,  # 声明总帧数 6（2 条 episode 各 3 帧）
            "total_episodes": 2,  # 声明总 episode 数 2
            "features": {  # 定义特征字段类型与形状
                "observation.state": {"dtype": "float32", "shape": [20]},  # 20 维 float32 观测状态
                "action": {"dtype": "float32", "shape": [20]},  # 20 维 float32 动作
            },
        }
        if info_ov:  # 若传入 info.json 覆写项则合并
            info.update(info_ov)  # 用变异统计覆盖默认值
        (ds_dir / "meta/autolife_deploy_meta.json").write_text(json.dumps(deploy), encoding="utf-8")  # 写入部署契约文件
        (ds_dir / "meta/info.json").write_text(json.dumps(info), encoding="utf-8")  # 写入数据集信息文件
        id_row = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.045] * 2  # 双臂单位 SE(3) + 0.045 m 夹爪的 20D 占位行
        n = len(ep_col) if ep_col is not None else 6  # 按自定义 episode 列长度或默认 6 行确定样本数
        tbl = pa.table(  # 构建 Arrow 表用于落盘 parquet
            {
                "episode_index": ep_col if ep_col is not None else pa.array([0, 0, 0, 1, 1, 1], type=pa.int64()),  # 默认两条 3 帧 episode 索引
                "frame_index": fr_col if fr_col is not None else pa.array([0, 1, 2, 0, 1, 2], type=pa.int64()),  # 默认各 episode 内帧号 0~2
                "index": gl_col if gl_col is not None else pa.array([0, 1, 2, 3, 4, 5], type=pa.int64()),  # 默认全局连续帧号 0~5
                "observation.state": pa.array([id_row] * n),  # 填充 n 行观测状态列
                "action": pa.array([id_row] * n),  # 填充 n 行动作列
            }
        )
        pq.write_table(tbl, ds_dir / "data/chunk-000/file-000.parquet")  # 写入默认分片 file-000.parquet

    good = tmp_path / "good"  # 合法基准数据集目录
    _write_ds(good)  # 生成无缺陷测试数据集
    assert dataset_episode_loader.load_lerobot_episode_strict(good, episode_index=0)["manifest_mismatches"] == []  # 断言无任何元数据不一致

    with pytest.raises(ValueError, match="table_calibration"):
        e2e.run_stage_1_to_5_e2e(raw_episode_dir=good, lerobot_dataset_dir=good)

    for fmt in (None, "unknown_20d", "eef20d"):
        bad_format = tmp_path / f"bad_format_{fmt}"
        _write_ds(bad_format, deploy_ov={"expected_state_format": fmt})
        with pytest.raises(ValueError, match="expected_state_format"):
            dataset_episode_loader.load_lerobot_episode_strict(bad_format)

    bad_tot = tmp_path / "bad_tot"  # 统计总数造假的数据集目录
    _write_ds(bad_tot, info_ov={"total_frames": 99, "total_episodes": 5})  # 故意将总帧数/总 episode 改为错误值
    mm = dataset_episode_loader.load_lerobot_episode_strict(bad_tot)["manifest_mismatches"]  # 提取检出的元数据不一致列表
    assert any("total_frames" in m for m in mm) and any("total_episodes" in m for m in mm)  # 断言两项造假均被检出

    bad_1f = tmp_path / "bad_1f"  # 选中 episode 仅含 1 帧的数据集目录
    _write_ds(  # 构造 episode 0 仅 1 帧、episode 1 含 3 帧的数据集
        bad_1f,  # 目标目录
        info_ov={"total_frames": 4, "total_episodes": 2},  # 总数与实际一致以隔离单帧校验
        ep_col=pa.array([0, 1, 1, 1], type=pa.int64()),  # episode 0 仅占第 0 行
        fr_col=pa.array([0, 0, 1, 2], type=pa.int64()),  # 局部帧号连续
        gl_col=pa.array([0, 1, 2, 3], type=pa.int64()),  # 全局帧号连续
    )
    with pytest.raises(ValueError, match="fewer than 2 frames"):  # 选中单帧 episode 必须直接抛错
        dataset_episode_loader.load_lerobot_episode_strict(bad_1f, episode_index=0)  # 加载单帧 episode 0
    bad_unsel_1f = tmp_path / "bad_unsel_1f"  # 未选中 episode 仅含 1 帧的数据集目录
    _write_ds(  # 构造 episode 0 含 3 帧、episode 1 仅 1 帧的数据集
        bad_unsel_1f,  # 目标目录
        info_ov={"total_frames": 4, "total_episodes": 2},  # 总数与实际一致
        ep_col=pa.array([0, 0, 0, 1], type=pa.int64()),  # episode 1 仅占最后 1 行
        fr_col=pa.array([0, 1, 2, 0], type=pa.int64()),  # 局部帧号合法
        gl_col=pa.array([0, 1, 2, 3], type=pa.int64()),  # 全局帧号连续
    )
    # 断言加载 episode 0 时也能在全量 manifest 校验中报告 episode 1 少于 2 帧
    assert any(
        "fewer than 2 frames" in m  # 检查错配消息含少于 2 帧关键词
        for m in dataset_episode_loader.load_lerobot_episode_strict(bad_unsel_1f, episode_index=0)["manifest_mismatches"]  # 遍历全部元数据错配消息
    )

    bad_multi = tmp_path / "bad_multi"  # 多 parquet 分片统计漂移测试目录
    _write_ds(bad_multi)  # 先写入含 6 帧 2 episode 的首个分片
    id_row = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.045] * 2  # 复用 20D 单位占位行（0.045 m）
    extra_tbl = pa.table(  # 构造未计入 info.json 的额外 episode 2 分片
        {
            "episode_index": pa.array([2, 2], type=pa.int64()),  # 新增第 3 条 episode（索引 2）
            "frame_index": pa.array([0, 1], type=pa.int64()),  # 含 2 帧
            "index": pa.array([6, 7], type=pa.int64()),  # 全局帧号接续至 6、7
            "observation.state": pa.array([id_row] * 2),  # 2 行观测状态
            "action": pa.array([id_row] * 2),  # 2 行动作
        }
    )
    pq.write_table(extra_tbl, bad_multi / "data/chunk-000/file-001.parquet")  # 写入第二分片使实际帧数变 8、episode 变 3
    mm_multi = dataset_episode_loader.load_lerobot_episode_strict(bad_multi, episode_index=0)["manifest_mismatches"]  # 执行跨分片校验
    assert any("total_frames" in m for m in mm_multi) and any("total_episodes" in m for m in mm_multi)  # 断言多文件统计失配被检出

    bad_u8 = tmp_path / "bad_u8"  # uint8 索引溢出回绕测试目录
    n_u8 = 260  # 帧数 260 > 255 触发 uint8 模 256 回绕
    _write_ds(  # 构造含 uint8 回绕索引的数据集
        bad_u8,  # 目标目录
        info_ov={"total_frames": n_u8, "total_episodes": 1},  # manifest 声明 260 帧 1 episode
        ep_col=pa.array([0] * n_u8, type=pa.uint8()),  # 全部属于 episode 0
        fr_col=pa.array([i % 256 for i in range(n_u8)], type=pa.uint8()),  # 局部帧号在 256 处回绕为 0
        gl_col=pa.array([i % 256 for i in range(n_u8)], type=pa.uint8()),  # 全局帧号在 256 处回绕为 0
    )
    mm_u8 = dataset_episode_loader.load_lerobot_episode_strict(bad_u8, episode_index=0)["manifest_mismatches"]  # 读取并检测回绕错配
    assert any("global index" in m for m in mm_u8) and any("frame_index" in m for m in mm_u8)  # 断言全局与局部回绕均被检出

    bad_float = tmp_path / "bad_float"  # 浮点索引列测试目录
    _write_ds(bad_float, ep_col=pa.array([0.0, 0.5, 0.0, 1.0, 1.0, 1.0], type=pa.float64()))  # 将 episode_index 篡改为 float64
    with pytest.raises(ValueError, match="must be integer"):  # 断言非整型索引列被拒收
        dataset_episode_loader.load_lerobot_episode_strict(bad_float)  # 触发类型校验失败

    bad_null = tmp_path / "bad_null"  # 含空值索引列测试目录
    _write_ds(bad_null, gl_col=pa.array([0, None, 2, 3, 4, 5], type=pa.int64()))  # 在全局 index 中注入 NULL
    with pytest.raises(ValueError, match="nulls"):  # 断言含空值索引列被拒收
        dataset_episode_loader.load_lerobot_episode_strict(bad_null)  # 触发空值校验失败


def test_svg_precision_scale_and_dynamic_banner(tmp_path: Path) -> None:  # 测试百分比精度格式化与动态告警横幅
    """验证 fmt_pct 绝不将 2047/2048 圆整为 100%，SVG 线段-文本框零碰撞且动态展示 FAIL/E-Stop/Flip。"""
    assert svg_report.fmt_pct(1.0) == "100%"  # 精确 1.0 输出 100%
    assert svg_report.fmt_pct(748.0 / 749.0) == "99.9%"  # 近 1 比例 748/749 保留至小数点后 1 位避免虚报 100%
    assert svg_report.fmt_pct(2047.0 / 2048.0) == "99.95%"  # 2047/2048 提升精度显示 99.95%
    assert "100" not in svg_report.fmt_pct(math.nextafter(1.0, 0.0))  # 紧邻 1.0 的最大小于 1 浮点严禁显示 100

    # 运行 24 帧离线合成任务用于生成并校验正常 SVG 布局
    rep, trace = e2e.run_stage_1_to_5_e2e(
        raw_episode_dir=None, lerobot_dataset_dir=None, start_offset_m=(0.0, 0.0, 0.0), allow_offline_synthetic=True, synthetic_frames=24  # 零偏置 24 帧合成闭环
    )
    svg_p = tmp_path / "syn.svg"  # 正常 SVG 输出路径
    e2e.generate_stage_1_to_5_svg(svg_p, rep, trace)  # 生成合成版 SVG 对比图
    _assert_svg_geometry_clean(svg_p)  # 验证无文本裁切、重叠及曲线穿字

    mut_rep = json.loads(json.dumps(rep))  # 深拷贝正常报告构造 FAIL/E-Stop/翻转变异报告
    mut_rep["overall_status"] = "FAIL"  # 改写总状态为 FAIL
    mut_rep["stage_5_safe_motion_and_7dof_ik"]["estop_triggered"] = True  # 标记触发 1 次急停
    mut_rep["stage_5_safe_motion_and_7dof_ik"]["quaternion_continuity"]["left"]["sign_flips"] = 3  # 注入左臂 3 次四元数符号翻转
    mut_rep["stage_5_safe_motion_and_7dof_ik"]["quaternion_continuity"]["right"]["sign_flips"] = 2  # 注入右臂 2 次四元数符号翻转
    svg_fail = tmp_path / "mut_fail.svg"  # 变异失败 SVG 输出路径
    e2e.generate_stage_1_to_5_svg(svg_fail, mut_rep, trace)  # 生成动态失败横幅 SVG
    txt_fail = svg_fail.read_text(encoding="utf-8")  # 读取 SVG XML 文本内容
    assert "1 E-Stops, 5 Flips" in txt_fail  # 断言横幅正确汇总 1 次急停与 3+2=5 次翻转
    assert "0 E-Stops, 0 Flips" not in txt_fail  # 断言未硬编码残留全零占位文本
    _assert_svg_geometry_clean(svg_fail)  # 验证失败横幅 SVG 几何排版依然干净

    if e2e.DEFAULT_OUT_SVG.is_file():  # 若仓库已落盘默认 SVG 报告则顺带检查其排版
        _assert_svg_geometry_clean(e2e.DEFAULT_OUT_SVG)  # 验证落盘默认 SVG 无裁切重叠穿线


# 缺少 pyarrow 或真实 bottle_transfer 数据集时跳过实测回归
@pytest.mark.skipif(not (HAS_PYARROW and HAS_REAL_DATA), reason="requires pyarrow and real bottle_transfer dataset")
def test_real_bottle_transfer_e2e_source_identity_and_report_parity(tmp_path: Path) -> None:  # 测试真实数据集全链路与落盘报告一致性
    """原始数据与导出值逐项一致，机器人固定起手与示范的差异独立报告。"""
    # 此回归只对照相对量与固定起手。测试工位不会作为实测标定提供给其他调用者。
    table_file = tmp_path / "fixture_table.json"
    table_file.write_text(json.dumps({
        "schema": "autolife_table_v1", "base_link": "Link_Zero_Point", "translation_unit": "m",
        "axes": list(TABLE_AXES), "T_base_from_table": np.eye(4).tolist(),
    }))
    rep, trace = e2e.run_stage_1_to_5_e2e(table_calibration=table_file)
    assert rep["stage_3_action_chunks"]["source_identity_verification"]["status"] == "PASS"
    s4_r = rep["stage_4_inter_hand_and_state_loop"]
    assert s4_r["init_pose_json"] == str(e2e.DEFAULT_INIT_POSE_JSON.resolve())
    assert s4_r["init_pose_live_fk_max_err_mm"] < 0.01
    assert s4_r["init_pose_live_fk_max_rot_err_deg"] < 0.01
    assert s4_r["init_pose_live_head_fk_max_err_mm"] < 0.05
    assert s4_r["init_pose_live_head_fk_max_rot_err_deg"] < 0.05
    assert s4_r["preroll_from_init_pose"]["enabled"] is False
    assert s4_r["start_ready_offset_m"] == [0.0, 0.0, 0.0]
    assert set(s4_r["extra_body_joints_deg"]) == set(e2e.AUTOLIFE_LEG_WAIST_JOINTS)
    initial = e2e.load_rollout_init_pose_json(e2e.DEFAULT_INIT_POSE_JSON)
    for side in ("left", "right"):
        first = trace["frame_states"][0][side]
        np.testing.assert_allclose(np.degrees(first["q_rad"]), initial["arm_rest_deg"][side], atol=1e-10, rtol=0)
        assert first["gripper_01"] == initial["initial_gripper_01"][side] == 1.0
    s5 = rep["stage_5_safe_motion_and_7dof_ik"]
    assert s5["preroll_steps"] == 0
    assert s5["task_transitions"] == len(trace["global_indices"]) - 1
    assert s5["published_steps"] == len(trace["frame_states"]) - 1
    assert s5["backend_eef_commands_recorded"] == s5["published_steps"]
    assert s5["backend_gripper_commands_recorded"] == s5["published_steps"]
    assert s5["quaternion_continuity"]["left"]["sign_flips"] == 0
    assert s5["quaternion_continuity"]["right"]["sign_flips"] == 0
    ds = dataset_episode_loader.load_lerobot_episode_strict(e2e.DEFAULT_LEROBOT_DATASET)
    poses = [autolife_wrist_to_canonical(trace["frame_states"][0][s]["T_wrist"], s) for s in ("left", "right")]
    delta = np.linalg.inv(poses[0]) @ poses[1]
    tools = unpack_state_20d(ds["states"][0])
    demo_delta = np.linalg.inv(tools["left"][0]) @ tools["right"][0]
    expected_mm = 1000 * np.linalg.norm(demo_delta[:3, 3] - delta[:3, 3])
    assert s4_r["initial_inter_hand_pos_gap_mm"] == pytest.approx(expected_mm, abs=1e-6)
    if expected_mm >= 0.5:
        assert s4_r["status"] == rep["overall_status"] == "FAIL"
    with pytest.raises(ValueError, match="init_pose_json"):
        e2e.run_stage_1_to_5_e2e(init_pose_json=None)

    for other in e2e.DEFAULT_RAW_EPISODE.parent.glob("episode*"):
        if other != e2e.DEFAULT_RAW_EPISODE and other.is_dir():
            rep_mis, _ = e2e.run_stage_1_to_5_e2e(raw_episode_dir=other, table_calibration=table_file)
            assert rep_mis["stage_3_action_chunks"]["source_identity_verification"]["status"] == "FAIL"
            assert rep_mis["overall_status"] == "FAIL"
            break

    if e2e.DEFAULT_OUT_JSON.is_file():  # 若存在仓库落盘的基准报告则逐段核对完全一致
        saved = json.loads(e2e.DEFAULT_OUT_JSON.read_text(encoding="utf-8"))  # 读取落盘 JSON 报告
        for sec in (  # 遍历所有核心报告段落
            "overall_status",  # 总体结论
            "stage_1_data_filter",  # Stage 1 数据筛选指标
            "stage_2_se3_and_gripper",  # Stage 2 SE(3) 与夹爪标定指标
            "stage_3_action_chunks",  # Stage 3 动作块与同源校验指标
            "stage_4_inter_hand_and_state_loop",  # Stage 4 头部相机与状态闭环指标
            "stage_5_safe_motion_and_7dof_ik",  # Stage 5 安全执行与 IK 指标
            "four_curve_stage2_to_4_proof",  # 四组曲线数学对照指标
        ):
            # 仅对迁移过的静态资产路径归一化为文件名，其余所有指标精确比对
            assert _normalize_migrated_asset_paths(saved[sec]) == _normalize_migrated_asset_paths(rep[sec])


def _normalize_migrated_asset_paths(obj: object) -> object:  # 递归归一化报告中的静态资产路径字段
    """Normalize relocated static asset path fields (urdf_path / init_pose_json) by basename; keep all metrics exact."""
    if isinstance(obj, dict):  # 字典类型逐键递归处理
        return {  # 构造归一化后的新字典
            k: (  # 对每个键决定保留文件名还是继续递归
                Path(v).name  # 将静态资产完整路径折叠为 basename 屏蔽目录迁移差异
                if k in ("urdf_path", "init_pose_json") and isinstance(v, str)  # 仅针对两个字符串资产路径字段归一化
                else _normalize_migrated_asset_paths(v)  # 其余字段递归保持原值不变
            )
            for k, v in obj.items()  # 遍历所有键值对
        }
    if isinstance(obj, list):  # 列表类型逐元素递归处理
        return [_normalize_migrated_asset_paths(x) for x in obj]  # 返回归一化后的列表副本
    return obj  # 标量值原样返回


def test_stage2_parity_against_archived_e2e_report() -> None:  # 常驻比对 Stage 2 实时重算与归档报告
    """Always-run parity check: real URDF Stage 2 recomputation matches archived E2E JSON after asset path normalization."""
    from verification.e2e_sim.upstream_gates import verify_stage_2  # 局部导入 Stage 2 门控校验函数
    from verification.paths import URDF_PATH  # 局部导入仓库内置 URDF 路径常量

    if not (URDF_PATH.is_file() and e2e.DEFAULT_OUT_JSON.is_file()):  # 任一文件缺失时跳过比对
        pytest.skip("URDF or archived E2E JSON missing")  # 输出跳过原因
    saved = json.loads(e2e.DEFAULT_OUT_JSON.read_text(encoding="utf-8"))  # 读取归档 E2E JSON 报告
    live_s2, _, _ = verify_stage_2(URDF_PATH, "pad_bbox_center")  # 基于真实 URDF 与指垫包围盒中心重算 Stage 2
    assert live_s2["s22_vs_s23_max_t_diff_m"] == 0.0  # 断言 Stage 2.2 与 2.3 平移偏置完全零误差
    # 断言路径归一化后 Stage 2 全部指标与归档完全一致
    assert _normalize_migrated_asset_paths(live_s2) == _normalize_migrated_asset_paths(
        saved["stage_2_se3_and_gripper"]  # 归档报告中的 Stage 2 基准段
    )


# 缺少 rerun/cv2 或真实数据集时跳过 RRD 深度校验
@pytest.mark.skipif(not (HAS_RERUN and HAS_REAL_DATA), reason="requires rerun/cv2 and real bottle_transfer dataset")
def test_rerun_rrd_verify_pure_ascii_4curves_and_decode(tmp_path: Path) -> None:  # 深度校验 RRD 产物、纯 ASCII 与解码
    """验证 `.rrd` 零告警、100% 纯 ASCII、4 组曲线完整存在、0 颈角兼容及视频/参数边界校验。"""
    import cv2  # 局部导入 OpenCV 用于解码 RRD 中内嵌的 JPEG 帧

    rerun_bin = shutil.which("rerun") or str(Path(sys.executable).parent / "rerun")  # 查找 rerun CLI 可执行路径
    assert Path(rerun_bin).is_file()  # 确认 rerun CLI 实际存在

    # 构造 0 颈角（0, 0, 0）16 帧离线合成轨迹验证零俯仰兼容与边界防护
    rep, trace = e2e.run_stage_1_to_5_e2e(
        raw_episode_dir=None, lerobot_dataset_dir=None, neck_deg=(0.0, 0.0, 0.0), start_offset_m=(0.0, 0.0, 0.0),  # 无真实数据且颈角、偏置全零
        allow_offline_synthetic=True, synthetic_frames=16,  # 启用 16 帧离线合成
    )
    assert rep["overall_status"] == "PASS"  # 断言零颈角合成全链路 PASS
    with pytest.raises(ValueError):  # 验证 jpeg_quality 拒绝布尔值 True
        # 故意传入 bool 校验严格整型检查
        e2e.generate_stage_1_to_5_rerun(tmp_path / "bad_q.rrd", trace, jpeg_quality=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError):  # 验证 jpeg_quality 拒绝越界值 150（合法范围 1..100）
        e2e.generate_stage_1_to_5_rerun(tmp_path / "bad_q2.rrd", trace, jpeg_quality=150)  # 触发质量参数范围校验
    bad_trace = dict(trace)  # 浅拷贝轨迹字典用于注入非法底盘关节
    bad_trace["extra_joints_deg"] = {"Joint_Ground_Vehicle_X": 90.0}  # 注入禁止驱动的底盘平动关节
    sentinel_rrd = tmp_path / "existing_keep.rrd"  # 哨兵文件用于确认失败时不破坏已有 RRD
    sentinel_bytes = b"ORIGINAL_RRD_SENTINEL_BYTES"  # 哨兵原始内容字节
    sentinel_rrd.write_bytes(sentinel_bytes)  # 先行写入哨兵文件
    with pytest.raises(ValueError):  # 验证非法附加关节导致生成前即失败
        e2e.generate_stage_1_to_5_rerun(sentinel_rrd, bad_trace, stride=2, include_video=False)  # 尝试覆盖写出
    assert sentinel_rrd.read_bytes() == sentinel_bytes  # 断言原哨兵文件内容未被原子性破坏
    bad_prep_trace = dict(trace)  # 浅拷贝轨迹构造非法 preroll_steps（等于总帧数）
    bad_prep_trace["preroll_steps"] = len(trace["frame_states"])  # 令预备步数占满全部帧无任务帧
    with pytest.raises(ValueError):  # 断言未标记中断却无任务帧的 trace 被拒收
        e2e.generate_stage_1_to_5_rerun(sentinel_rrd, bad_prep_trace, stride=2, include_video=False)  # 再次尝试覆盖
    assert sentinel_rrd.read_bytes() == sentinel_bytes  # 断言原哨兵文件依旧完好无损
    for bad_ab in ("false", -1, 1):  # 枚举非 bool 的非法 preroll_aborted 取值
        bad_ab_trace = dict(bad_prep_trace)  # 复制轨迹字典
        bad_ab_trace["preroll_aborted"] = bad_ab  # 写入字符串或整型伪布尔标记
        with pytest.raises(TypeError, match="preroll_aborted"):  # 断言严格要求 bool 类型并抛 TypeError
            e2e.generate_stage_1_to_5_rerun(sentinel_rrd, bad_ab_trace, stride=2, include_video=False)  # 触发类型拦截
        assert sentinel_rrd.read_bytes() == sentinel_bytes  # 断言哨兵文件仍未被篡改

    syn_rrd = tmp_path / "syn_e2e.rrd"  # 合法合成 RRD 输出路径
    meta = e2e.generate_stage_1_to_5_rerun(syn_rrd, trace, stride=2, include_video=False)  # 以步幅 2 生成无视频合成 RRD
    assert meta["animated_urdf_joints_count"] == 26  # 确认包含 26 个动态 URDF 关节（双臂 14 + 夹爪联动 12）

    targets = [syn_rrd]  # 待检验 RRD 列表先加入合成文件
    if e2e.DEFAULT_OUT_RRD.is_file():  # 若存在仓库默认生成的真实 RRD 也一并纳入检验
        targets.append(e2e.DEFAULT_OUT_RRD)  # 追加真实 RRD 路径

    non_ascii_ui = re.compile(r"[^\x00-\x7f\u2500-\u257f\u2026]")  # 仅允许 ASCII、制表框线与省略号，拦截乱码/中文 UI 标签
    for rrd_file in targets:  # 逐一校验合成与真实 RRD 文件
        # 调用 rerun rrd verify 校验文件结构与 schema 零错误
        chk = subprocess.run([rerun_bin, "rrd", "verify", str(rrd_file)], capture_output=True, text=True, check=False)
        assert chk.returncode == 0, f"rerun rrd verify failed on {rrd_file}: {chk.stderr}"  # 断言 verify 返回码为 0
        # 调用 rerun rrd print -vvv 导出全部实体与消息内容文本
        pr = subprocess.run([rerun_bin, "rrd", "print", "-vvv", str(rrd_file)], capture_output=True, text=True, check=False)
        assert pr.returncode == 0  # 断言 print 命令执行成功
        for line in pr.stdout.splitlines():  # 逐行扫描导出文本检查非 ASCII 字符
            if "pi0.5微调实验记录" in line:  # 豁免本机中文仓库工作区绝对路径字符串
                continue  # 跳过路径行
            assert not non_ascii_ui.search(line), f"Non-ASCII UI text found in {rrd_file.name}: {line!r}"  # 断言 UI 文本纯 ASCII
        for ent in (  # 检查全部核心动画关节、安全框与四组曲线实体路径是否齐全
            "autolife/anim_joints/Joint_Left_Elbow",  # 左肘动画关节
            "autolife/anim_joints/Joint_Right_Elbow",  # 右肘动画关节
            "autolife/anim_joints/Joint_Left_Gripper_Left_Finger",  # 左夹爪主动指动画关节
            "autolife/stage5_safety_box",  # Stage 5 安全边界可视化框
            "curves/tab1_raw_xyz/1_raw_pika_R_x",  # 曲线 1：原始 Pika 右手 X
            "curves/tab1_raw_xyz/2_raw_auto_R_x",  # 曲线 1：原始 AutoLife 右手 X
            "curves/tab1_proc_estar_dp/3_proc_pika_R_dx",  # 曲线 2：处理后 Pika E* 位移 dx
            "curves/tab1_proc_estar_dp/4_proc_auto_R_dx",  # 曲线 2：处理后 AutoLife E* 位移 dx
            "curves/tab1_raw_gripper/1_raw_pika_R_mm",  # 曲线 3：原始 Pika 夹爪开距（mm）
            "curves/tab1_raw_gripper/2_raw_auto_R_deg",  # 曲线 3：原始 AutoLife 夹爪关节角（deg）
            "curves/tab1_proc_gripper/3_proc_pika_R_g01",  # 曲线 4：处理后 Pika 归一化夹爪 [0,1]
            "curves/tab1_proc_gripper/4_proc_auto_R_g01",  # 曲线 4：处理后 AutoLife 归一化夹爪 [0,1]
            "curves/tab3_proc_base_xyz/3_proc_pika_R_x",  # 基座系右手轨迹：Pika X
            "curves/tab3_proc_base_xyz/3_proc_pika_R_y",  # 基座系右手轨迹：Pika Y
            "curves/tab3_proc_base_xyz/3_proc_pika_R_z",  # 基座系右手轨迹：Pika Z
            "curves/tab3_proc_base_xyz/4_proc_auto_R_x",  # 基座系右手轨迹：AutoLife X
            "curves/tab3_proc_base_xyz/4_proc_auto_R_y",  # 基座系右手轨迹：AutoLife Y
            "curves/tab3_proc_base_xyz/4_proc_auto_R_z",  # 基座系右手轨迹：AutoLife Z
            "curves/tab3_proc_inter_hand/4_proc_auto_H_x",  # 双手相对位姿 H_t 的 X 分量
            "metrics/quat_left/qx",  # 左臂连续化四元数 qx 曲线
        ):
            assert ent in pr.stdout, f"Missing expected entity {ent!r} in {rrd_file.name}"  # 断言每个关键实体均已写入 RRD
        if rrd_file == e2e.DEFAULT_OUT_RRD:  # 真实 RRD 额外验证全身腿腰与颈部关节已同步写入
            for pose_j in (*AUTOLIFE_LEG_WAIST_JOINTS, *AUTOLIFE_NECK_JOINTS):  # 遍历 4 个腿腰 + 3 个颈部关节
                assert f"autolife/anim_joints/{pose_j}" in pr.stdout, f"Missing synced body/neck joint {pose_j!r}"  # 断言静态姿态关节已锚定

    if e2e.DEFAULT_OUT_RRD.is_file():  # 若存在真实落盘 RRD 则进一步解码图像并反算多时间轴 FK
        import rerun as rr  # 局部导入 rerun SDK 使用 RrdReader 流式解码

        def _q_to_R(q: np.ndarray) -> np.ndarray:  # 局部辅助：将 xyzw 四元数转为 3x3 旋转矩阵
            x, y, z, w = [float(v) for v in q]  # 解包四个四元数标量分量
            return np.array(  # 按标准右手单位四元数公式组装旋转矩阵
                [
                    [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],  # 第 1 行
                    [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],  # 第 2 行
                    [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],  # 第 3 行
                ],
                dtype=np.float64,  # 保持双精度减少链式 FK 舍入误差
            )

        def _dur_ns(v: object) -> int:  # 将 Rerun 时间戳/时长对象统一转换为整数纳秒
            if hasattr(v, "value"):  # Arrow DurationScalar 等含 .value 属性对象
                return int(getattr(v, "value"))  # 直接读取底层纳秒整数
            if hasattr(v, "total_seconds"):  # Python datetime.timedelta 兼容分支
                # 浮点秒乘以 1e9 并四舍五入为整数纳秒
                return int(round(float(v.total_seconds()) * 1e9))  # type: ignore[union-attr]
            # 兜底按整数纳秒强转
            return int(v)  # type: ignore[arg-type]

        reader = rr.chunk.RrdReader(str(e2e.DEFAULT_OUT_RRD))  # 打开真实 RRD 分块流读取器
        n_head = n_lw = n_rw = n_anim = 0  # 初始化三路视频帧与关节记录计数
        e_star_by_frame: dict[str, dict[int, np.ndarray]] = {"left": {}, "right": {}}  # 按帧缓存左右 E* 坐标轴原点
        cam_origin_rrd: np.ndarray | None = None  # 缓存头部相机 C_robot 坐标轴原点
        tf_static: dict[tuple[str, str], np.ndarray] = {}  # 存储静态 (parent, child) -> SE(3) 变换边
        tf_timeline: dict[tuple[str, str], list[tuple[int, int, int, np.ndarray]]] = {}  # 存储动态边及三条时间轴戳
        joint_timeline_rows: dict[str, list[tuple[int, int, int]]] = {}  # 按关节短名记录全部 (frame, ds_ns, sim_ns) 行
        for ch in reader.stream():  # 流式遍历 RRD 内每一个 chunk
            ep = ch.entity_path  # 获取当前 chunk 对应的实体路径
            rb = ch.to_record_batch()  # 转换为 PyArrow RecordBatch 便于按列访问
            cols = set(rb.schema.names)  # 提取当前批次全部列名集合
            if ep == "/video/head_rgb":  # 解码验证头部相机 RGB 视频帧
                for row in rb.column("EncodedImage:blob").to_pylist():  # 逐行取出编码图像字节列表
                    if row:  # 跳过空单元
                        img = cv2.imdecode(np.frombuffer(bytes(row[0]), np.uint8), cv2.IMREAD_COLOR)  # 按 JPEG/PNG 解码为 BGR 图像
                        assert img is not None and img.shape == (480, 640, 3)  # 断言头部图像成功解码且尺寸为 640x480
                        n_head += 1  # 累计头部视频帧数
            elif ep == "/video/left_wrist_rgb":  # 解码验证左腕相机 RGB 视频帧
                for row in rb.column("EncodedImage:blob").to_pylist():  # 逐行读取左腕编码帧
                    if row:  # 跳过空单元
                        img = cv2.imdecode(np.frombuffer(bytes(row[0]), np.uint8), cv2.IMREAD_COLOR)  # 解码左腕图像
                        assert img is not None and img.shape == (240, 320, 3)  # 断言左腕图像尺寸为 320x240
                        n_lw += 1  # 累计左腕视频帧数
            elif ep == "/video/right_wrist_rgb":  # 解码验证右腕相机 RGB 视频帧
                for row in rb.column("EncodedImage:blob").to_pylist():  # 逐行读取右腕编码帧
                    if row:  # 跳过空单元
                        img = cv2.imdecode(np.frombuffer(bytes(row[0]), np.uint8), cv2.IMREAD_COLOR)  # 解码右腕图像
                        assert img is not None and img.shape == (240, 320, 3)  # 断言右腕图像尺寸为 320x240
                        n_rw += 1  # 累计右腕视频帧数
            elif ep.startswith("/autolife/anim_joints/"):  # 统计动态/锚定关节 Transform3D 总行数
                n_anim += ch.num_rows  # 累加当前关节批次行数
            elif ep == "/autolife/head_camera/C_robot_axes" and "Arrows3D:origins" in cols:  # 提取头部相机光心位置
                cam_origin_rrd = np.asarray(rb.column("Arrows3D:origins").to_pylist()[0][0], dtype=np.float64)  # 读取首条箭头原点坐标（m）
            elif ep in ("/autolife/e_star/left_axes", "/autolife/e_star/right_axes") and "Arrows3D:origins" in cols:  # 提取 E* 坐标轴原点序列
                side = "left" if "left" in ep else "right"  # 根据实体路径判定左右臂
                frames_col = rb.column("frame").to_pylist()  # 读取帧号时间轴列
                orig_col = rb.column("Arrows3D:origins").to_pylist()  # 读取箭头原点列
                for fr_v, orig_v in zip(frames_col, orig_col):  # 按行映射帧号与 E* 原点
                    if orig_v and orig_v[0] is not None:  # 忽略空记录
                        e_star_by_frame[side][int(fr_v)] = np.asarray(orig_v[0], dtype=np.float64)  # 缓存该帧 E* 三维原点
            if {"Transform3D:parent_frame", "Transform3D:child_frame"} <= cols:  # 提取全部带父子帧的 3D 变换边
                pf = rb.column("Transform3D:parent_frame").to_pylist()  # 父坐标系名称列
                cf = rb.column("Transform3D:child_frame").to_pylist()  # 子坐标系名称列
                tr = rb.column("Transform3D:translation").to_pylist() if "Transform3D:translation" in cols else [None] * len(pf)  # 平移向量列（缺省全 None）
                qr = rb.column("Transform3D:quaternion").to_pylist() if "Transform3D:quaternion" in cols else [None] * len(pf)  # 旋转四元数列（缺省全 None）
                is_anim = ep.startswith("/autolife/anim_joints/")  # 判断是否属于按时间轴记录的关节变换
                if is_anim:  # 动态关节变换必须同时包含三条时间轴
                    assert {"frame", "dataset_time_s", "sim_time_s"} <= cols  # 断言三轴列齐全
                    fr_list = [int(v) for v in rb.column("frame").to_pylist()]  # 整数帧号序列
                    ds_list = [_dur_ns(v) for v in rb.column("dataset_time_s").to_pylist()]  # 数据集时间轴（ns）
                    sm_list = [_dur_ns(v) for v in rb.column("sim_time_s").to_pylist()]  # 仿真时间轴（ns）
                    j_short = ep.rsplit("/", 1)[-1]  # 截取路径末尾的关节短名
                    joint_timeline_rows.setdefault(j_short, []).extend(zip(fr_list, ds_list, sm_list))  # 登记该关节全部时间戳三元组
                for i in range(len(pf)):  # 遍历批次内每条变换边
                    if not pf[i] or not cf[i]:  # 跳过父/子帧缺失的占位行
                        continue  # 进入下一条记录
                    p_name, c_name = pf[i][0], cf[i][0]  # 取出父帧与子帧字符串名
                    T = np.eye(4, dtype=np.float64)  # 初始化 4x4 单位变换矩阵
                    if tr[i] and tr[i][0] is not None:  # 填入平移分量（若存在）
                        T[:3, 3] = np.asarray(tr[i][0], dtype=np.float64)  # 写入前三行第四列平移向量
                    if qr[i] and qr[i][0] is not None:  # 填入旋转分量（若存在）
                        T[:3, :3] = _q_to_R(np.asarray(qr[i][0], dtype=np.float64))  # 将四元数转为 3x3 旋转子阵
                    if is_anim:  # 按动态边或静态边分别归档
                        tf_timeline.setdefault((p_name, c_name), []).append((fr_list[i], ds_list[i], sm_list[i], T))  # 追加带三时间轴的动态边记录
                    else:  # 非 anim_joints 路径视作静态 URDF 边
                        tf_static[(p_name, c_name)] = T  # 写入静态边字典
        ep_gt = dataset_episode_loader.load_lerobot_episode_strict(e2e.DEFAULT_LEROBOT_DATASET, episode_index=0)
        expected_frames = ep_gt["n_frames"] // 2 + 1
        assert n_head == expected_frames and n_lw == expected_frames and n_rw == expected_frames  # 断言三路视频帧数完全对齐
        assert n_anim == 26 * expected_frames + 7  # 26 个运动关节逐帧记录 + 7 个腿腰/颈部静态锚定关节各 1 行
        assert len(tf_timeline) == 33  # 确认总动态/锚定关节边数为 26 + 7 = 33
        assert cam_origin_rrd is not None  # 断言已成功捕获头部相机坐标原点
        prep_end_fr = 0
        last_fr = expected_frames - 1  # 最后一帧采样帧号
        for check_fr in (0, prep_end_fr, last_fr):  # 检查首帧、预备终点与末帧均有左右 E* 原点
            assert check_fr in e_star_by_frame["left"] and check_fr in e_star_by_frame["right"]  # 断言关键帧 E* 记录完备

        # 计算预备段起点在数据集时间轴上的负时间戳（ns）
        init_ds_ns = 0
        static_body_joints = set((*AUTOLIFE_LEG_WAIST_JOINTS, *AUTOLIFE_NECK_JOINTS))  # 7 个静态姿态锚定关节集合
        for jn in static_body_joints:  # 逐一校验腿腰与颈部关节仅在起始时刻锚定一次
            rows_j = joint_timeline_rows.get(jn, [])  # 读取该关节全部时间轴记录
            # 断言静态姿态关节精确锚定于 (frame=0, dataset_time_s=init_ds_ns, sim_time_s=0)
            assert rows_j == [(0, init_ds_ns, 0)], f"Joint {jn} must be anchored at (0, {init_ds_ns}, 0), got {rows_j}"
        anim_only_joints = set(joint_timeline_rows.keys()) - static_body_joints  # 剔除静态锚定后剩余的动态关节集合
        assert len(anim_only_joints) == 26  # 断言恰好有 26 个逐帧运动关节（双臂 14 + 双夹爪联动 12）
        for jn in sorted(anim_only_joints):  # 对每个运动关节检查记录条数与三条时间轴严格递增
            rows_j = joint_timeline_rows[jn]  # 读取该关节的时间戳三元组列表
            assert len(rows_j) == expected_frames, f"Joint {jn} expected {expected_frames} rows, got {len(rows_j)}"  # 断言帧数匹配
            for tl_idx in (0, 1, 2):  # 依次核验 frame、dataset_time_s、sim_time_s 三条时间轴
                vals_tl = [r[tl_idx] for r in rows_j]  # 提取当前时间轴列的值序列
                # 断言时间轴严格单调递增防止重复或倒退时间戳
                assert all(vals_tl[i] < vals_tl[i + 1] for i in range(len(vals_tl) - 1)), (
                    f"Joint {jn} timeline[{tl_idx}] not strictly increasing"  # 报错输出非单调关节名与时间轴索引
                )

        def _fk_rrd_on_timeline(target_frame: str, tl_idx: int, q_val: int) -> np.ndarray:  # 按指定时间轴反算 RRD 内任意 link 的全局 FK
            merged_tf = dict(tf_static)  # 以全部静态 URDF 边为底图
            for key_edge, recs in tf_timeline.items():  # 用不晚于查询时刻的最新动态边覆盖底图
                eligible = [r for r in recs if r[tl_idx] <= q_val]  # 筛选时间戳 <= q_val 的候选变换
                assert eligible, f"No transform available for {key_edge} on timeline[{tl_idx}] <= {q_val}"  # 至少存在一条历史边
                best_t = max(r[tl_idx] for r in eligible)  # 取最新可用时间戳
                latest = [r for r in eligible if r[tl_idx] == best_t]  # 检查该时刻是否唯一
                assert len(latest) == 1, f"Duplicate timestamp {best_t} for {key_edge} on timeline[{tl_idx}]"  # 禁止同刻重复边
                merged_tf[key_edge] = latest[0][3]  # 用最新边矩阵更新变换树
            by_child = {c: (p, T) for (p, c), T in merged_tf.items()}  # 反建 child -> (parent, T) 指针表
            chain: list[np.ndarray] = []  # 保存自叶节点向根回溯的局部位姿链
            cur = target_frame  # 从目标坐标系出发回溯
            while cur in by_child:  # 沿父节点指针向上直到树根
                p, T = by_child[cur]  # 读取父帧名与子相对父的变换矩阵
                chain.append(T)  # 追加当前边变换
                cur = p  # 上移至父节点
            T_tot = np.eye(4, dtype=np.float64)  # 初始化累积全局变换矩阵为单位阵
            for T in reversed(chain):  # 自根向叶顺序左乘串联各边位姿
                T_tot = T_tot @ T  # 累乘得到 root -> target_frame 位姿
            return T_tot  # 返回反算的目标 link 位姿矩阵

        init_data_rrd = e2e.load_rollout_init_pose_json(e2e.DEFAULT_INIT_POSE_JSON)  # 加载实机初始位姿真值
        ik_gt = e2e.make_autolife_arm_ik(
            e2e.DEFAULT_URDF,
            neck_deg=init_data_rrd["neck_deg"],
            base_body_joints_deg=init_data_rrd["leg_waist_deg"],
            arm_rest_deg=init_data_rrd["arm_rest_deg"],
        )
        expected_E_gt: dict[int, dict[str, np.ndarray]] = {0: {}, prep_end_fr: {}, last_fr: {}}  # 预存三关键帧的 E* 真值位姿
        for side in ("left", "right"):  # 分别推演左臂与右臂规范系 E* 真值
            expected_E_gt[0][side] = autolife_wrist_to_canonical(  # 第 0 帧：实机初始腕部转换到规范系 E*
                init_data_rrd["measured_T_wrist"][side], side, reference="pad_bbox_center"  # 指垫包围盒中心作为参考点
            )
            T_e_cur = autolife_wrist_to_canonical(
                ik_gt.fk(side, np.radians(init_data_rrd["arm_rest_deg"][side])), side, reference="pad_bbox_center"
            )
            for t_k in range(ep_gt["n_frames"] - 1):  # 沿全部 727 步右乘复合单步规范动作增量
                T_e_cur = T_e_cur @ unpack_bimanual_action_20d(ep_gt["actions"][t_k])[side][0]  # 逐步递推至任务末帧
            expected_E_gt[last_fr][side] = T_e_cur.copy()  # 保存任务末帧 E* 真值位姿

        # 计算关键时间节点在仿真与数据集时间轴上的纳秒刻度
        end_ds_ns = int(round(((ep_gt["n_frames"] - 1) / e2e.DATASET_NATIVE_FPS) * 1e9))
        end_sim_ns = int(round(((ep_gt["n_frames"] - 1) / e2e.DEFAULT_CONTROL_HZ) * 1e9))
        timeline_queries = (
            (0, ((0, 0), (1, init_ds_ns), (2, 0))),
            (last_fr, ((0, last_fr), (1, end_ds_ns), (2, end_sim_ns))),
        )
        for q_fr, tl_specs in timeline_queries:  # 遍历三个关键时刻
            for tl_idx, q_val in tl_specs:  # 在三条时间轴上分别独立执行 FK 核验
                T_cam_rrd = _fk_rrd_on_timeline("autolife/Link_Camera_Head_Forehead", tl_idx, q_val)  # 反算头部相机 link 位置
                assert float(np.linalg.norm(T_cam_rrd[:3, 3] - cam_origin_rrd) * 1000.0) < 0.01  # 断言与记录的相机原点误差 < 0.01mm
                for side in ("left", "right"):  # 核验左右腕与规范系 E* 位姿
                    T_w_rrd = _fk_rrd_on_timeline(f"autolife/Link_{side.capitalize()}_Wrist_Lower_to_Gripper", tl_idx, q_val)  # 反算腕部全局位姿
                    T_e_rrd = autolife_wrist_to_canonical(T_w_rrd, side, reference="pad_bbox_center")  # 转换回规范系 E*
                    pe_gt, re_gt = sim_clock.se3_error_tuple(expected_E_gt[q_fr][side], T_e_rrd)  # 计算相对真值的位置（mm）与姿态（deg）误差
                    # 断言所有时间轴反算结果与独立真值误差均 < 0.01mm / 0.01deg
                    assert pe_gt < 0.01 and re_gt < 0.01, f"Frame {q_fr} tl={tl_idx} {side} GT err: {pe_gt}mm / {re_gt}deg"
                    # 断言与 RRD 内绘制的 E* 坐标轴箭头原点误差 < 0.01mm
                    assert float(np.linalg.norm(T_e_rrd[:3, 3] - e_star_by_frame[side][q_fr]) * 1000.0) < 0.01

        # 触发预备过渡阶段超距（+60cm X 偏置）中断，验证中断态 RRD 不写入伪造曲线数据
        rep_ab, tr_ab = e2e.run_stage_1_to_5_e2e(
            raw_episode_dir=None, lerobot_dataset_dir=None, init_pose_json=e2e.DEFAULT_INIT_POSE_JSON,  # 离线合成但使用默认实机初始位姿
            start_offset_m=(0.60, 0.0, 0.0), preroll_steps=24, allow_offline_synthetic=True, synthetic_frames=12,  # +60cm 偏置与 24 步预备段
        )
        assert rep_ab["overall_status"] == "FAIL" and tr_ab["preroll_aborted"] is True  # 确认总状态 FAIL 且标记预备中断
        assert rep_ab["stage_5_safe_motion_and_7dof_ik"]["clamped_steps"] <= 1  # 确认首步即被安全限幅/熔断拦截
        assert rep_ab["four_curve_stage2_to_4_proof"]["n_frames"] == 0  # 中断后四组曲线帧数必须为 0
        ab_rrd = tmp_path / "aborted_preroll.rrd"  # 中断场景 RRD 临时输出路径
        ab_meta = e2e.generate_stage_1_to_5_rerun(ab_rrd, tr_ab, stride=2, include_video=False)  # 生成中断态 RRD
        assert ab_meta["task_frames_logged"] == 0 and ab_meta["frames_logged"] >= 1  # 至少记录初始帧但零任务帧
        chk_ab = subprocess.run([rerun_bin, "rrd", "verify", str(ab_rrd)], capture_output=True, text=True, check=False)  # 结构校验中断态 RRD
        assert chk_ab.returncode == 0, f"Aborted preroll RRD failed verify: {chk_ab.stderr}"  # 断言 verify 零错误
        ab_reader = rr.chunk.RrdReader(str(ab_rrd))  # 流式读取中断态 RRD 核查内容约束
        for ch_ab in ab_reader.stream():  # 遍历全部记录分块
            rb_ab = ch_ab.to_record_batch()  # 转为 RecordBatch 检查 schema 与列值
            if ch_ab.entity_path.startswith("/curves/"):  # 曲线路径绝不能含任何标量或任务帧数据
                assert "Scalars:scalars" not in rb_ab.schema.names and "frame" not in rb_ab.schema.names, (  # 禁止存在标量列与 frame 列
                    f"Aborted preroll logged curve scalar data: {ch_ab.entity_path}"  # 报错输出违规曲线实体路径
                )
            if "dataset_time_s" in rb_ab.schema.names:  # 所有预备段记录的数据集时间必须严格为负
                for dv in rb_ab.column("dataset_time_s").to_pylist():  # 逐条检验时间戳符号
                    assert _dur_ns(dv) < 0, f"Aborted preroll must have strictly negative dataset_time_s, got {dv}"  # 断言时间戳为负 ns


def test_rollout_init_pose_json_sync_and_adversarial_mutations(tmp_path: Path) -> None:  # 测试实机初始位姿 JSON 同步与对抗变异
    """验证实机 rollout_init_pose.json 解析、全身 FK 精度以及篡改/通信掉线/非法底盘关节/CLI 参数拒收。"""
    assert e2e.DEFAULT_INIT_POSE_JSON.is_file()  # 确认默认实机初始位姿 JSON 存在于仓库
    data = e2e.load_rollout_init_pose_json(e2e.DEFAULT_INIT_POSE_JSON)  # 解析并校验实机初始位姿快照
    ik = e2e.make_autolife_arm_ik(
        e2e.DEFAULT_URDF,
        neck_deg=data["neck_deg"],
        base_body_joints_deg=data["leg_waist_deg"],
        arm_rest_deg=data["arm_rest_deg"],
    )
    for side in ("left", "right"):  # 核验左右腕 measured 与 raw 两种记录均与 URDF FK 吻合
        T_fk = ik.fk(side, np.radians(data["arm_rest_deg"][side]))  # 由臂关节角正算腕部位姿
        pe_mm, re_deg = sim_clock.se3_error_tuple(data["measured_T_wrist"][side], T_fk)  # 比较 Stage 5 观测腕部与 FK
        assert pe_mm < 0.01 and re_deg < 0.01  # 断言误差 < 0.01mm / 0.01deg
        pe_r, re_r = sim_clock.se3_error_tuple(data["raw_T_wrist"][side], T_fk)  # 比较原始 EEF 消息腕部与 FK
        assert pe_r < 0.01 and re_r < 0.01  # 断言误差 < 0.01mm / 0.01deg
    pe_h, re_h = sim_clock.se3_error_tuple(data["measured_T_head"], ik.head_link_pose())
    assert pe_h < 0.05 and re_h < 0.05  # 断言头部误差 < 0.05mm / 0.05deg

    with pytest.raises(FileNotFoundError):  # 验证不存在的 JSON 文件路径抛 FileNotFoundError
        e2e.load_rollout_init_pose_json(tmp_path / "missing_init_pose.json")  # 传入缺失路径

    bad_json = tmp_path / "bad_syntax.json"  # 非法 JSON 语法测试文件路径
    bad_json.write_text("{not valid json", encoding="utf-8")  # 写入损坏的 JSON 文本
    with pytest.raises(ValueError):  # 断言语法损坏被包装为 ValueError 拒收
        e2e.load_rollout_init_pose_json(bad_json)  # 尝试解析损坏文件

    base_raw = json.loads(e2e.DEFAULT_INIT_POSE_JSON.read_text(encoding="utf-8"))  # 加载原始 JSON 文本为变异模板

    m_bool = json.loads(json.dumps(base_raw))  # 深拷贝模板构造腿腰关节布尔值变异
    m_bool["raw_joints_msg"]["leg_waist_joint_state"]["position"][0] = False  # 将首个腿腰关节角替换为 False
    p_bool = tmp_path / "bool_lw.json"  # 布尔变异临时文件
    p_bool.write_text(json.dumps(m_bool), encoding="utf-8")  # 落盘变异 JSON
    with pytest.raises(ValueError):  # 断言布尔值不得伪装为 0.0 角度
        e2e.load_rollout_init_pose_json(p_bool)  # 触发严格数值类型校验

    for bad_q in ([0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.009]):  # 枚举零范数与超范数（>1）非法四元数
        m_q0 = json.loads(json.dumps(base_raw))  # 深拷贝模板
        m_q0["stage5_observation"]["left_quat_xyzw"] = bad_q  # 替换左腕观测四元数
        p_q0 = tmp_path / f"bad_quat_{bad_q[-1]}.json"  # 按 w 分量命名临时文件
        p_q0.write_text(json.dumps(m_q0), encoding="utf-8")  # 落盘变异 JSON
        with pytest.raises(ValueError):  # 断言非单位四元数被拒收
            e2e.load_rollout_init_pose_json(p_q0)  # 触发四元数范数校验

    m_comm = json.loads(json.dumps(base_raw))  # 深拷贝模板构造通信掉线标志变异
    m_comm["raw_joints_msg"]["leg_waist_joint_state"]["communication_lost"][1] = True  # 置膝关节 communication_lost=True
    p_comm = tmp_path / "comm_lost.json"  # 掉线变异临时文件
    p_comm.write_text(json.dumps(m_comm), encoding="utf-8")  # 落盘变异 JSON
    with pytest.raises(ValueError, match="communication_lost"):  # 断言掉线关节快照被直接拒收
        e2e.load_rollout_init_pose_json(p_comm)  # 触发通信健康校验

    m_comm_bad = json.loads(json.dumps(base_raw))  # 深拷贝模板构造非布尔 communication_lost 列表变异
    m_comm_bad["raw_joints_msg"]["neck_joint_state"]["communication_lost"] = [0, 0, 0]  # 用整型 0 替代布尔 False
    p_comm_bad = tmp_path / "comm_malformed.json"  # 格式异常掉线标记临时文件
    p_comm_bad.write_text(json.dumps(m_comm_bad), encoding="utf-8")  # 落盘变异 JSON
    with pytest.raises(ValueError, match="communication_lost"):  # 断言畸形掉线标记被拒收
        e2e.load_rollout_init_pose_json(p_comm_bad)  # 触发字段类型校验

    m_mis = json.loads(json.dumps(base_raw))  # 深拷贝模板构造颈部角度前后不一致变异
    m_mis["stage5_observation"]["neck_deg"][1] += 5.0  # 将 Stage 5 观测颈俯仰角篡改 +5 度
    p_mis = tmp_path / "neck_mismatch.json"  # 颈角不一致变异临时文件
    p_mis.write_text(json.dumps(m_mis), encoding="utf-8")  # 落盘变异 JSON
    with pytest.raises(ValueError):  # 断言 raw_joints_msg 与 stage5_observation 颈角失配被拒收
        e2e.load_rollout_init_pose_json(p_mis)  # 触发交叉一致性校验

    m_gmis = json.loads(json.dumps(base_raw))  # 深拷贝模板构造夹爪开合度失配变异
    m_gmis["stage5_observation"]["left_gripper_01"] = 0.90  # 将左夹爪观测开合度强改为 0.90
    p_gmis = tmp_path / "grip_mismatch.json"  # 夹爪失配变异临时文件
    p_gmis.write_text(json.dumps(m_gmis), encoding="utf-8")  # 落盘变异 JSON
    with pytest.raises(ValueError, match="left_gripper_01"):  # 断言左夹爪映射交叉校验失败
        e2e.load_rollout_init_pose_json(p_gmis)  # 触发夹爪一致性校验

    m_gnull = json.loads(json.dumps(base_raw))  # 深拷贝模板构造夹爪消息缺失变异
    m_gnull["raw_joints_msg"]["left_gripper_state"] = None  # 清空左夹爪原始关节状态
    p_gnull = tmp_path / "grip_null.json"  # 夹爪缺失变异临时文件
    p_gnull.write_text(json.dumps(m_gnull), encoding="utf-8")  # 落盘变异 JSON
    with pytest.raises(ValueError, match="left_gripper_state"):  # 断言必需夹爪字段为 None 被拒收
        e2e.load_rollout_init_pose_json(p_gnull)  # 触发字段完整性校验

    gkin = e2e.make_autolife_gripper_kinematics(e2e.DEFAULT_URDF)
    bad_q = {  # 构造与 measured_T_wrist 偏差 5 度的错误初始臂关节角
        "left": np.radians(data["arm_rest_deg"]["left"] + np.array([5.0, 0, 0, 0, 0, 0, 0])),  # 左肩第 0 轴偏置 +5 度
        "right": np.radians(data["arm_rest_deg"]["right"]),  # 右臂保持真实初始角
    }
    with pytest.raises(ValueError, match="diverges"):  # 断言初始关节角 FK 与腕部位姿不符被拒收
        e2e.AutolifeUrdfSimBackend(  # 尝试用失配的 initial_q_rad 初始化仿真后端
            ik, gkin,  # 传入运动学模型
            initial_T_wrist=data["measured_T_wrist"],  # 实机测量腕部位姿
            initial_gripper_01=data["initial_gripper_01"],  # 实机初始夹爪开合度
            initial_q_rad=bad_q,  # 注入 5 度偏差的关节角
        )
    for bad_partial in ({"left": np.radians(data["arm_rest_deg"]["left"])}, [1, 2, 3]):  # 测试缺右臂或非字典形态的 initial_q_rad
        with pytest.raises(ValueError, match="initial_q_rad"):  # 断言不完整或非法结构 initial_q_rad 被拒收
            e2e.AutolifeUrdfSimBackend(  # 尝试初始化仿真后端
                ik, gkin,  # 传入运动学模型
                initial_T_wrist=data["measured_T_wrist"],  # 合法腕部位姿
                initial_gripper_01=data["initial_gripper_01"],  # 合法夹爪开合度
                # 故意传入缺臂字典或列表测试参数结构校验
                initial_q_rad=bad_partial,  # type: ignore[arg-type]
            )
    nan_T = {"left": data["measured_T_wrist"]["left"].copy(), "right": data["measured_T_wrist"]["right"].copy()}  # 复制腕部位姿字典
    nan_T["left"][0, 3] = float("nan")  # 在左腕平移 X 分量注入 NaN
    with pytest.raises(ValueError, match="non-finite"):  # 断言非有限初始位姿被拒收
        e2e.AutolifeUrdfSimBackend(  # 尝试用含 NaN 位姿初始化后端
            ik, gkin,  # 传入运动学模型
            initial_T_wrist=nan_T,  # 含 NaN 的腕部位姿
            initial_gripper_01=data["initial_gripper_01"],  # 合法夹爪初值
            initial_q_rad={s: np.radians(data["arm_rest_deg"][s]) for s in ("left", "right")},  # 合法关节初值
        )
    mixed_bool_T = {  # 构造含布尔元素 True 的混合 4x4 矩阵
        "left": [[True, 0.0, 0.0, 0.25], [0.0, 1.0, 0.0, 0.2], [0.0, 0.0, 1.0, 0.98], [0.0, 0.0, 0.0, 1.0]],  # 左腕矩阵左上角混入 True
        "right": data["measured_T_wrist"]["right"].tolist(),  # 右腕保持合法浮点列表
    }
    with pytest.raises(ValueError, match="bool"):  # 断言矩阵内混入 bool 必须被拦截
        e2e.AutolifeUrdfSimBackend(  # 尝试用含 bool 位姿初始化后端
            ik, gkin,  # 传入运动学模型
            # 故意传入混有 bool 的嵌套列表测试严格 dtype 检查
            initial_T_wrist=mixed_bool_T,  # type: ignore[arg-type]
            initial_gripper_01=data["initial_gripper_01"],  # 合法夹爪初值
        )

    with pytest.raises(ValueError, match="preroll_steps"):  # 无实机初始位姿时禁止强行指定非零 preroll_steps
        e2e.run_stage_1_to_5_e2e(  # 触发预备步参数前提冲突异常
            raw_episode_dir=None, lerobot_dataset_dir=None, init_pose_json=None,  # 显式关闭初始位姿 JSON
            preroll_steps=10, allow_offline_synthetic=True, synthetic_frames=12,  # 强行要求 10 步预备过渡
        )
    # 仅给 2 步预备过渡迫使步长超限，验证预备失败熔断与 SVG 报告渲染
    rep_fast_prep, tr_fast_prep = e2e.run_stage_1_to_5_e2e(
        raw_episode_dir=None, lerobot_dataset_dir=None, init_pose_json=e2e.DEFAULT_INIT_POSE_JSON,  # 使用默认实机初始位姿
        start_offset_m=(0.0, 0.0, -0.05), preroll_steps=2, allow_offline_synthetic=True, synthetic_frames=12,  # Z -5cm 仅 2 步迫使超速
    )
    assert rep_fast_prep["stage_4_inter_hand_and_state_loop"]["preroll_from_init_pose"]["status"] == "FAIL"  # 预备状态必须标 FAIL
    assert rep_fast_prep["stage_4_inter_hand_and_state_loop"]["chunk_boundaries_verified"] == 0  # 未进入任务段故已验 chunk 边界为 0
    assert rep_fast_prep["four_curve_stage2_to_4_proof"]["n_frames"] == 0  # 未进入任务段故四组曲线帧数为 0
    assert rep_fast_prep["stage_5_safe_motion_and_7dof_ik"]["clamped_steps"] == 1  # 首步即触发 1 次安全限幅
    assert rep_fast_prep["stage_5_safe_motion_and_7dof_ik"]["published_steps"] == 1  # 仅发布了被限幅的首步
    assert rep_fast_prep["overall_status"] == "FAIL"  # 整体判定必须为 FAIL
    svg_fast = tmp_path / "fast_prep_fail.svg"  # 预备过快失败 SVG 路径
    e2e.generate_stage_1_to_5_svg(svg_fast, rep_fast_prep, tr_fast_prep)  # 生成失败态 SVG
    _assert_svg_geometry_clean(svg_fast)  # 校验失败态 SVG 无裁切重叠穿字

    for p_steps, p_hz in ((30, 8.0), (24, 5.0)):  # 验证较长预备步数（不同控制频率）均能平滑通过
        rep_long, _ = e2e.run_stage_1_to_5_e2e(  # 执行当前 (预备步数, 控制频率) 组合
            raw_episode_dir=None, lerobot_dataset_dir=None, init_pose_json=e2e.DEFAULT_INIT_POSE_JSON,  # 默认实机初始位姿
            start_offset_m=(0.0, 0.0, -0.05), preroll_steps=p_steps, control_hz=p_hz,  # 传入当前预备步数与频率
            allow_offline_synthetic=True, synthetic_frames=12,  # 12 帧离线合成数据
        )
        assert rep_long["overall_status"] == "PASS"  # 断言平滑预备全链路 PASS
        assert rep_long["stage_5_safe_motion_and_7dof_ik"]["published_steps"] == p_steps + 11  # 发布步数 = 预备步数 + 11 步合成任务

    # 覆盖腰部偏航角 +5 度后必须与初始位姿快照实测 FK 冲突而失败
    rep_yaw_ovr, _ = e2e.run_stage_1_to_5_e2e(
        raw_episode_dir=None, lerobot_dataset_dir=None, init_pose_json=e2e.DEFAULT_INIT_POSE_JSON,  # 默认实机初始位姿
        extra_joints_deg={"Joint_Waist_Yaw": 5.0}, start_offset_m=(0.0, 0.0, -0.05),  # 人工覆写腰偏航 +5 度制造冲突
        allow_offline_synthetic=True, synthetic_frames=12,  # 12 帧离线合成数据
    )
    assert rep_yaw_ovr["stage_4_inter_hand_and_state_loop"]["init_pose_live_fk_max_err_mm"] > 25.0  # 腕部位置偏差应 > 25mm
    assert rep_yaw_ovr["stage_4_inter_hand_and_state_loop"]["init_pose_live_fk_max_rot_err_deg"] > 4.5  # 腕部姿态偏差应 > 4.5deg
    assert rep_yaw_ovr["stage_4_inter_hand_and_state_loop"]["status"] == "FAIL"  # Stage 4 必须标 FAIL
    assert rep_yaw_ovr["overall_status"] == "FAIL"  # 整体判定必须为 FAIL

    ab_json = tmp_path / "aborted_cli.json"  # CLI 中断用例 JSON 输出路径
    ab_svg = tmp_path / "aborted_cli.svg"  # CLI 中断用例 SVG 输出路径
    rc_ab = e2e.main([  # 通过 CLI 入口触发 +60cm 预备中断
        "--offline-synthetic",  # 使用离线合成数据
        "--init-pose-json", str(e2e.DEFAULT_INIT_POSE_JSON),  # 指定默认实机初始位姿
        "--ready-offset-x-m", "0.60",  # 注入 X 轴 +60cm 超距偏置
        "--preroll-steps", "24",  # 指定 24 步预备段
        "--skip-rrd",  # 跳过 RRD 生成加速测试
        "--out-json", str(ab_json),  # 输出报告 JSON 路径
        "--out-svg", str(ab_svg),  # 输出报告 SVG 路径
    ])
    assert rc_ab == 1 and ab_json.is_file() and ab_svg.is_file()  # 失败必须返回退出码 1 且仍落盘 JSON/SVG 供诊断
    assert json.loads(ab_json.read_text(encoding="utf-8"))["overall_status"] == "FAIL"  # 确认落盘 JSON 标注 FAIL
    _assert_svg_geometry_clean(ab_svg)  # 验证 CLI 中断版 SVG 几何干净

    for bad_extra in (  # 枚举各类非法或越限附加关节参数
        {"Joint_NonExistent": 10.0},  # 不存在的关节名
        {"Joint_Ground_Vehicle_X": 90.0},  # 禁止控制的底盘 X 平动关节
        {"Joint_Ground_Vehicle_Y": 1.0},  # 禁止控制的底盘 Y 平动关节
        {"Joint_Ground_Vehicle_Z": 30.0},  # 禁止控制的底盘 Z 旋转关节
        {"Joint_Neck_Pitch": -10.0},  # 颈部关节应通过 neck_deg 而非 extra_joints_deg 传入
        {"Joint_Left_Elbow": 30.0},  # 臂部关节不允许混入附加全身关节字典
        {"Joint_Left_Gripper": 10.0},  # 夹爪关节不允许混入附加全身关节字典
        {"Joint_Ankle": 120.0},  # 超过 URDF 限位的踝关节角度
    ):
        with pytest.raises(ValueError):
            e2e.make_autolife_arm_ik(e2e.DEFAULT_URDF, base_body_joints_deg=bad_extra)
    with pytest.raises(ValueError):
        e2e.make_autolife_arm_ik(e2e.DEFAULT_URDF, neck_deg=(0.0, -90.0, 0.0))

    m_pos = json.loads(json.dumps(base_raw))  # 深拷贝模板构造 +0.2mm 位置微篡改
    m_pos["stage5_observation"]["left_pos"][0] += 0.0002  # 左腕观测 X 偏移 +0.2mm
    p_pos = tmp_path / "tampered_pos_0p2mm.json"  # 位置微篡改临时文件
    p_pos.write_text(json.dumps(m_pos), encoding="utf-8")  # 落盘变异 JSON
    rep_tp, _ = e2e.run_stage_1_to_5_e2e(  # 在零偏置下运行验证亚毫米级 FK 门控灵敏度
        raw_episode_dir=None, lerobot_dataset_dir=None, init_pose_json=p_pos,  # 注入 +0.2mm 位置篡改 JSON
        start_offset_m=(0.0, 0.0, 0.0), allow_offline_synthetic=True, synthetic_frames=12,  # 零偏置 12 帧合成数据
    )
    assert rep_tp["stage_4_inter_hand_and_state_loop"]["init_pose_live_fk_max_err_mm"] > 0.15  # 检出 > 0.15mm 位置误差
    assert rep_tp["stage_4_inter_hand_and_state_loop"]["status"] == "FAIL" and rep_tp["overall_status"] == "FAIL"  # 触发 FAIL

    m_rot = json.loads(json.dumps(base_raw))  # 深拷贝模板构造 0.06 度纯旋转微篡改
    R_orig = quat_xyzw_to_rotmat(m_rot["stage5_observation"]["left_quat_xyzw"])  # 原左腕旋转矩阵
    R_pert = R_orig @ axis_angle_to_rotmat(np.array([0.0, 0.0, 1.0]), math.radians(0.06))  # 绕局部 Z 轴右乘 0.06 度微扰
    m_rot["stage5_observation"]["left_quat_xyzw"] = rotmat_to_quat_xyzw(R_pert).tolist()  # 回写扰动后四元数
    p_rot = tmp_path / "tampered_rot_0p06deg.json"  # 旋转微篡改临时文件
    p_rot.write_text(json.dumps(m_rot), encoding="utf-8")  # 落盘变异 JSON
    rep_tr, _ = e2e.run_stage_1_to_5_e2e(  # 运行验证纯姿态微小偏差也能被拦截
        raw_episode_dir=None, lerobot_dataset_dir=None, init_pose_json=p_rot,  # 注入 0.06 度旋转篡改 JSON
        start_offset_m=(0.0, 0.0, 0.0), allow_offline_synthetic=True, synthetic_frames=12,  # 零偏置 12 帧合成数据
    )
    assert rep_tr["stage_4_inter_hand_and_state_loop"]["init_pose_live_fk_max_err_mm"] < 0.01  # 位置误差仍 < 0.01mm（隔离姿态测试）
    assert rep_tr["stage_4_inter_hand_and_state_loop"]["init_pose_live_fk_max_rot_err_deg"] > 0.055  # 检出 > 0.055deg 姿态误差
    assert rep_tr["stage_4_inter_hand_and_state_loop"]["status"] == "FAIL" and rep_tr["overall_status"] == "FAIL"  # 触发 FAIL

    m_raweef = json.loads(json.dumps(base_raw))  # 深拷贝模板构造原始 EEF 消息 +20cm 篡改
    m_raweef["raw_eef_msg"]["left_eef_pose"]["position"][0] += 0.20  # 左腕原始位置 X 偏移 +20cm
    p_raweef = tmp_path / "tampered_raweef.json"  # 原始 EEF 篡改临时文件
    p_raweef.write_text(json.dumps(m_raweef), encoding="utf-8")  # 落盘变异 JSON
    rep_re, _ = e2e.run_stage_1_to_5_e2e(  # 运行验证原始 EEF 偏差也会被 FK 门控捕获
        raw_episode_dir=None, lerobot_dataset_dir=None, init_pose_json=p_raweef,  # 注入原始 EEF +20cm 篡改 JSON
        start_offset_m=(0.0, 0.0, 0.0), allow_offline_synthetic=True, synthetic_frames=12,  # 零偏置 12 帧合成数据
    )
    assert rep_re["stage_4_inter_hand_and_state_loop"]["init_pose_live_fk_max_err_mm"] > 190.0  # 检出 > 190mm 位置偏差
    assert rep_re["stage_4_inter_hand_and_state_loop"]["status"] == "FAIL" and rep_re["overall_status"] == "FAIL"  # 触发 FAIL

    m_nyaw = json.loads(json.dumps(base_raw))
    m_nyaw["raw_joints_msg"]["neck_joint_state"]["position"][2] = -5.0
    m_nyaw["stage5_observation"]["neck_deg"][2] = -5.0
    p_nyaw = tmp_path / "tampered_neck_yaw.json"
    p_nyaw.write_text(json.dumps(m_nyaw), encoding="utf-8")
    rep_ny, _ = e2e.run_stage_1_to_5_e2e(
        raw_episode_dir=None, lerobot_dataset_dir=None, init_pose_json=p_nyaw,
        start_offset_m=(0.0, 0.0, 0.0), allow_offline_synthetic=True, synthetic_frames=12,
    )
    assert rep_ny["stage_4_inter_hand_and_state_loop"]["init_pose_live_head_fk_max_rot_err_deg"] > 4.0
    assert rep_ny["stage_4_inter_hand_and_state_loop"]["status"] == "FAIL" and rep_ny["overall_status"] == "FAIL"  # 触发 FAIL

    # 显式传入默认实机初始位姿 JSON 验证默认行为与第 0 帧零误差衔接
    rep_explicit_def, _ = e2e.run_stage_1_to_5_e2e(
        raw_episode_dir=None,  # 离线合成数据源
        lerobot_dataset_dir=None,  # 无真实 LeRobot 目录
        init_pose_json=e2e.DEFAULT_INIT_POSE_JSON,  # 显式传入默认初始位姿文件
        start_offset_m=(0.0, 0.0, -0.05),  # Z 轴 -5cm 合理就绪偏置
        allow_offline_synthetic=True,  # 允许合成数据
        synthetic_frames=12,  # 合成 12 帧
    )
    assert rep_explicit_def["overall_status"] == "PASS"  # 整体判定 PASS
    assert rep_explicit_def["stage_4_inter_hand_and_state_loop"]["preroll_from_init_pose"]["status"] == "PASS"  # 预备段 PASS
    assert rep_explicit_def["stage_4_inter_hand_and_state_loop"]["preroll_from_init_pose"]["frame0_arm_joint_max_err_deg"] == 0.0  # 精确零角误差
    assert rep_explicit_def["stage_4_inter_hand_and_state_loop"]["init_pose_json"] == str(e2e.DEFAULT_INIT_POSE_JSON.resolve())  # 规范绝对路径一致
    # 确认腿腰附加关节集合与规范常量完全一致
    assert set(rep_explicit_def["stage_4_inter_hand_and_state_loop"]["extra_body_joints_deg"].keys()) == set(
        e2e.AUTOLIFE_LEG_WAIST_JOINTS  # 规范腿腰关节名集合
    )

    with pytest.raises(FileNotFoundError):  # CLI 传入不存在初始位姿文件必须抛 FileNotFoundError
        e2e.main([  # 调用 CLI 主入口
            "--offline-synthetic",  # 离线合成模式
            "--init-pose-json", str(tmp_path / "nonexistent_cli.json"),  # 不存在的 JSON 路径
            "--skip-rrd", "--skip-svg", "--out-json", str(tmp_path / "unused.json"),  # 跳过可视化输出
        ])
    with pytest.raises(SystemExit) as exc_conflict:  # 同时传互斥参数 --no-init-pose 与 --init-pose-json 须触发 argparse 退出
        e2e.main([  # 调用 CLI 主入口
            "--no-init-pose",  # 显式禁用初始位姿
            "--init-pose-json", str(e2e.DEFAULT_INIT_POSE_JSON),  # 同时指定初始位姿文件（冲突）
            "--skip-rrd", "--skip-svg",  # 跳过可视化输出
        ])
    assert exc_conflict.value.code == 2  # argparse 互斥参数错误退出码为 2

    out_cli_json = tmp_path / "cli_neck_pitch.json"  # CLI 颈俯仰覆盖测试输出 JSON 路径
    live_pitch = float(data["neck_deg"][1])  # 读取实机快照中的真实颈俯仰角（deg）
    rc_cli = e2e.main([  # 以 9 位小数精度回传真实颈俯仰角验证 CLI 数值解析与舍入一致性
        "--offline-synthetic",  # 离线合成模式
        "--init-pose-json", str(e2e.DEFAULT_INIT_POSE_JSON),  # 传入默认初始位姿文件
        "--neck-pitch-deg", f"{live_pitch:.9f}",  # 精确传递颈俯仰角（deg）
        "--ready-offset-x-m", "0.0",  # 清零 X 就绪偏置
        "--skip-rrd", "--skip-svg",  # 跳过 RRD 与 SVG 生成
        "--out-json", str(out_cli_json),  # 输出报告 JSON 路径
    ])
    assert rc_cli == 0  # CLI 正常通过退出码为 0
    cli_rep = json.loads(out_cli_json.read_text(encoding="utf-8"))  # 读取 CLI 生成的 JSON 报告
    nk_cli = cli_rep["stage_4_inter_hand_and_state_loop"]["neck_deg"]  # 取出报告记录的三轴颈角（rounded to 3dp）
    assert abs(nk_cli[0] - round(float(data["neck_deg"][0]), 3)) < 1e-6  # 校验 roll 与实机保留 3 位小数一致
    assert abs(nk_cli[1] - round(live_pitch, 3)) < 1e-6  # 校验 pitch 与输入保留 3 位小数一致
    assert abs(nk_cli[2] - round(float(data["neck_deg"][2]), 3)) < 1e-6  # 校验 yaw 与实机保留 3 位小数一致

    # 测试无初始位姿文件时手动指定屈膝下蹲姿态的离线合成闭环
    rep_syn_crouch, _ = e2e.run_stage_1_to_5_e2e(
        raw_episode_dir=None,  # 离线合成数据源
        lerobot_dataset_dir=None,  # 无真实 LeRobot 目录
        neck_deg=(0.0, -25.0, 0.0),  # 颈部下俯 25 度
        extra_joints_deg={"Joint_Ankle": 10.0, "Joint_Knee": 20.0, "Joint_Waist_Pitch": 10.0},  # 踝/膝/腰俯仰下蹲姿态（deg）
        start_offset_m=(0.0, 0.0, -0.05),  # Z 轴 -5cm 就绪偏置
        allow_offline_synthetic=True,  # 允许离线合成
        synthetic_frames=16,  # 合成 16 帧
    )
    assert rep_syn_crouch["overall_status"] == "PASS"  # 屈膝下蹲合成任务应 PASS
    assert rep_syn_crouch["stage_4_inter_hand_and_state_loop"]["extra_body_joints_deg"]["Joint_Knee"] == 20.0  # 报告准确回显膝关节 20 度


def test_stage5_c1_exports_intact() -> None:
    """确认 robot_safety 公开导出符号完整可用。"""
    assert len(robot_safety.__all__) == 60
    for sym in robot_safety.__all__:
        assert hasattr(robot_safety, sym), f"Missing C1 symbol {sym!r}"


def test_validate_se3_matrix_rejects_strings_masked_and_complex() -> None:  # P2-02 回归：拒绝非实数/掩码 SE(3) 矩阵
    """P2-02 回归：validate_se3_matrix 与 se3_math.validate_se3 必须拒绝字符串、MaskedArray 与复数 4x4 单位阵。"""
    assert np.allclose(sim_clock.validate_se3_matrix(np.eye(4), "T_ok"), np.eye(4), atol=1e-12)  # 合法单位阵应通过 sim_clock 校验
    assert np.allclose(validate_se3(np.eye(4)), np.eye(4), atol=1e-12)  # 合法单位阵应通过 se3_math 校验
    bad_matrices: tuple[object, ...] = (  # 构造各类易被宽松强转放行的非法 4x4 矩阵
        np.eye(4).astype(str),  # 字符串 ndarray 形式的单位阵
        [  # 纯 Python 字符串嵌套列表形式的单位阵
            ["1", "0", "0", "0"],  # 第 1 行字符串元素
            ["0", "1", "0", "0"],  # 第 2 行字符串元素
            ["0", "0", "1", "0"],  # 第 3 行字符串元素
            ["0", "0", "0", "1"],  # 第 4 行字符串元素
        ],
        np.ma.masked_array(np.eye(4), mask=np.zeros((4, 4), dtype=bool)),  # NumPy MaskedArray（即使无掩码位也拒收）
        np.eye(4, dtype=np.complex128) + 1j * np.eye(4),  # 含虚部的 complex128 矩阵
        [  # 纯 Python 复数嵌套列表
            [1 + 1j, 0, 0, 0],  # 首元素含虚部 1j
            [0, 1, 0, 0],  # 第 2 行
            [0, 0, 1, 0],  # 第 3 行
            [0, 0, 0, 1],  # 第 4 行
        ],
    )
    for bad_T in bad_matrices:  # 逐一验证两套校验入口均拒绝非法矩阵
        with pytest.raises(ValueError):  # sim_clock 入口必须抛 ValueError
            sim_clock.validate_se3_matrix(bad_T, "T_bad")  # 触发严格校验
        with pytest.raises(ValueError):  # se3_math 入口必须抛 ValueError
            validate_se3(bad_T)  # 触发严格校验


def test_e2e_package_exports_and_offline_rerun_smoke(tmp_path: Path) -> None:
    """验证 verification.e2e_sim / playback 与底层共享导出一致，并做离线 RRD 冒烟验收。"""
    shared_kin = {
        "AUTOLIFE_LEG_WAIST_JOINTS": AUTOLIFE_LEG_WAIST_JOINTS,
        "Bimanual7DofArmIK": Bimanual7DofArmIK,
        "ParallelFourBarGripperKinematics": ParallelFourBarGripperKinematics,
        "load_rollout_init_pose_json": load_rollout_init_pose_json,
        "make_autolife_arm_ik": e2e_pkg.make_autolife_arm_ik,
        "make_autolife_gripper_kinematics": e2e_pkg.make_autolife_gripper_kinematics,
    }
    for sym, obj in shared_kin.items():
        assert getattr(e2e_pkg, sym) is obj
        assert getattr(e2e, sym) is obj

    if not HAS_RERUN:  # 未安装 rerun/cv2 时跳过离线 RRD 冒烟部分
        return  # 提前结束测试
    # 运行 0 颈角 16 帧离线合成闭环用于冒烟生成 RRD
    rep, trace = e2e.run_stage_1_to_5_e2e(
        raw_episode_dir=None,  # 不依赖真实原始数据
        lerobot_dataset_dir=None,  # 不依赖真实 LeRobot 数据集
        neck_deg=(0.0, 0.0, 0.0),  # 零颈角姿态
        start_offset_m=(0.0, 0.0, 0.0),  # 零起始偏置
        allow_offline_synthetic=True,  # 允许离线合成
        synthetic_frames=16,  # 合成 16 帧
    )
    assert rep["overall_status"] == "PASS"  # 断言离线合成闭环 PASS
    syn_rrd = tmp_path / "offline_smoke.rrd"  # 冒烟 RRD 输出路径
    meta = e2e.generate_stage_1_to_5_rerun(syn_rrd, trace, stride=2, include_video=False)  # 步幅 2 生成无视频 RRD
    assert meta["animated_urdf_joints_count"] == 26  # 确认写入 26 个运动关节
    rerun_bin = shutil.which("rerun") or str(Path(sys.executable).parent / "rerun")  # 查找 rerun CLI 路径
    if Path(rerun_bin).is_file():  # 若 CLI 可用则运行结构校验
        chk = subprocess.run([rerun_bin, "rrd", "verify", str(syn_rrd)], capture_output=True, text=True, check=False)  # 执行 rrd verify
        assert chk.returncode == 0, f"rerun rrd verify failed: {chk.stderr}"  # 断言零告警通过校验
