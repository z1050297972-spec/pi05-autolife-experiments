#!/usr/bin/env python3
"""多步交互式全链路计算验算探针（输入已知/自定义值 → 逐步计算 → 比对解析真值与安全围栏输出）。

支持两种运行方式：
1. 终端多步交互向导（默认，每步可直接回车使用可心算特例，也可输入任意数值并支持多时间步循环追加/撤销）：
   /home/shawn/miniconda3/envs/lerobot/bin/python verification/interactive_probe.py

2. 非交互一键预设回归（自动跑完 4 大阶段并输出对比表与可选 JSON 报告）：
   /home/shawn/miniconda3/envs/lerobot/bin/python verification/interactive_probe.py --preset default_3step
   /home/shawn/miniconda3/envs/lerobot/bin/python verification/interactive_probe.py --preset arc_90deg
   /home/shawn/miniconda3/envs/lerobot/bin/python verification/interactive_probe.py --preset clamp_stress
"""

from __future__ import annotations  # 启用延迟类型注解求值

import argparse  # 解析命令行参数
import json  # 读写快照与验算报告 JSON
import math  # 提供角度转弧度与有限值判断
from pathlib import Path  # 处理跨平台文件路径
import sys  # 用于脚本直跑时注入仓库根路径
from typing import Any, Callable  # 引入通用类型与可调用对象注解

import numpy as np  # 用于向量、矩阵与 SE(3) 数值计算

if __package__ in (None, ""):  # 直接运行脚本时补充仓库根目录到导入路径
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # 确保顶层包可正常导入

from embodiment_specs import autolife_wrist_to_canonical, get_autolife_T_robot_from_e_star
from gripper_mapping import build_gripper_mapper
from inference.robot.state_encoder import (
    load_runtime_gripper_config,
    load_runtime_virtual_camera_config,
    observation_to_state_vector,
    resolve_head_camera_pose_from_obs,
)
import policy_contract as pc
from robot_safety import (
    ActionChunkInput,
    CanonicalEStar20DAdapter,
    ExecutionMode,
    MockRobotBackend,
    RobotObservation,
    SafeMotionExecutor,
    SafetyConfig,
    combine_feedback_to_observation,
    make_default_safe_observation,
)
import se3_math as sm
from verification.ascii_json import sanitize_finite_json
from verification.e2e_sim.sim_clock import VirtualClock
from verification.paths import ROLLOUT_INIT_POSE_JSON

PRESET_CHOICES: tuple[str, ...] = ("interactive", "default_3step", "arc_90deg", "clamp_stress")
STATE_MODE_MAP: dict[str, tuple[str, str]] = {
    "1": ("umi", pc.CANONICAL_INTER_HAND_STATE_FORMAT),
    "umi": ("umi", pc.CANONICAL_INTER_HAND_STATE_FORMAT),
    "2": ("init", pc.CANONICAL_INIT_STATE_FORMAT),
    "init": ("init", pc.CANONICAL_INIT_STATE_FORMAT),
    "3": ("umi_ego", pc.CANONICAL_C_STATE_FORMAT),
    "umi_ego": ("umi_ego", pc.CANONICAL_C_STATE_FORMAT),
}


def _fmt_vec(v: Any, digits: int = 4) -> str:
    arr = np.asarray(v, dtype=np.float64).reshape(-1)
    return "[" + ", ".join(f"{float(x):.{digits}f}" for x in arr) + "]"


def _parse_float_list(text: str, expected_len: int, label: str) -> list[float]:
    tokens = text.replace(",", " ").split()
    if len(tokens) != expected_len:
        raise ValueError(f"{label} 需要 {expected_len} 个数值，实际收到 {len(tokens)} 个：{text!r}")
    return [sm.as_finite_float(float(tok), f"{label}[{i}]") for i, tok in enumerate(tokens)]


def _prompt_with_retry(  # 带默认值与解析校验重试的交互输入辅助函数
    prompt: str,  # 终端提示文案
    default_text: str,  # 空回车时采用的默认输入文本
    parser: Callable[[str], Any],  # 将输入字符串转换并校验的解析回调
    input_fn: Callable[[str], str],  # 注入的输入函数，便于预设回放与单测
    output_fn: Callable[[str], None],  # 注入的输出函数，便于捕获日志
) -> Any:  # 返回 parser 解析后的结果对象
    while True:  # 循环直至收到合法输入
        raw = input_fn(f"{prompt} [默认 {default_text}]: ").strip()  # 读取用户输入并去除首尾空白
        candidate = default_text if raw == "" else raw  # 空输入回退为默认值
        try:  # 尝试执行解析与业务约束校验
            return parser(candidate)  # 解析成功则直接返回结果
        except Exception as exc:  # 捕获任意解析或范围校验错误
            output_fn(f"  [输入错误] {exc}，请重新输入。")  # 输出错误详情并继续重试


def _load_initial_observation(  # 按用户选择构造机器人双臂初始观测及描述标签
    choice: str,  # 初姿编号：1 默认平伸 / 2 真机快照 / 3 自定义
    clock: VirtualClock,  # 提供单调时钟与挂钟时间戳的虚拟时钟
    *,  # 强制后续自定义位姿参数使用关键字传递
    custom_left_pose: list[float] | None = None,  # 自定义左手腕 [x,y,z(m), r,p,y(deg)]
    custom_right_pose: list[float] | None = None,  # 自定义右手腕 [x,y,z(m), r,p,y(deg)]
) -> tuple[RobotObservation, str]:  # 返回初始观测对象和人类可读标签
    wall_ns, mono_ns = clock.wall_ns_now(), clock.monotonic_ns()  # 读取当前虚拟挂钟与单调时钟(ns)
    obs = make_default_safe_observation(ts_ns=wall_ns, recv_monotonic_ns=mono_ns)  # 生成默认平伸安全观测基线
    obs.leg_waist_deg = np.zeros(4, dtype=np.float64)  # 将腿腰四关节默认置零度
    obs.source_eef_ts_s = wall_ns / 1e9  # 记录末端反馈源时间戳(s)
    obs.source_joints_ts_s = wall_ns / 1e9  # 记录关节反馈源时间戳(s)

    if choice == "1":  # 选项 1：直接使用默认平伸安全初姿
        return obs, "default_flat_safe (R_{B<-E*}=I_3, 双手朝正前平伸)"  # 返回默认观测及说明标签

    if choice == "2":  # 选项 2：加载 AutoLife 310 真机快照
        payload = json.loads(ROLLOUT_INIT_POSE_JSON.read_text(encoding="utf-8"))  # 读取快照 JSON 原文
        loaded = combine_feedback_to_observation(  # 合并原始末端与关节消息为统一观测
            payload["raw_eef_msg"],  # 快照中的末端反馈消息字典
            payload["raw_joints_msg"],  # 快照中的关节反馈消息字典
            recv_monotonic_ns=mono_ns,  # 赋予当前虚拟接收单调时间戳(ns)
            wall_ns=wall_ns,  # 赋予当前虚拟挂钟时间戳(ns)
        )
        loaded.source_eef_ts_s = wall_ns / 1e9  # 覆写末端源时间戳以匹配虚拟时钟(s)
        loaded.source_joints_ts_s = wall_ns / 1e9  # 覆写关节源时间戳以匹配虚拟时钟(s)
        if loaded.leg_waist_deg is None:  # 若快照缺省腿腰关节状态则补零
            loaded.leg_waist_deg = np.zeros(4, dtype=np.float64)  # 填充 4 维零度数组保证编码完整
        return loaded, f"autolife_310_rollout_snapshot ({ROLLOUT_INIT_POSE_JSON.name})"  # 返回真机快照观测及文件名

    if choice == "3":  # 选项 3：使用用户自定义左右手腕初姿
        if custom_left_pose is None or custom_right_pose is None:  # 校验双臂自定义 6 维位姿均已提供
            raise ValueError("choice='3' 需要提供 custom_left_pose 与 custom_right_pose。")  # 缺失任一臂位姿时抛出异常
        for side, vals in (("left", custom_left_pose), ("right", custom_right_pose)):  # 依次写入左右手腕位置与姿态
            pos = np.asarray(vals[0:3], dtype=np.float64)  # 提取前 3 维位置向量(m)
            # 将欧拉角(deg)转弧度后构建 SO(3) 旋转矩阵
            rot = sm.rpy_to_rotmat(math.radians(vals[3]), math.radians(vals[4]), math.radians(vals[5]))
            quat = sm.rotmat_to_quat_xyzw(rot)  # 将旋转矩阵转为 xyzw 顺序单位四元数
            setattr(obs, f"{side}_pos", pos)  # 更新观测中对应手臂的手腕位置(m)
            setattr(obs, f"{side}_quat_xyzw", quat)  # 更新观测中对应手臂的手腕四元数
        return obs, "custom_wrist_pose"  # 返回自定义观测与标签

    raise ValueError(f"未知初姿选项 {choice!r}，可选 1 / 2 / 3。")  # 非法初姿编号抛出异常


def _delta_from_xyz_rpy_deg(vals_6: list[float]) -> np.ndarray:  # 将 [dx,dy,dz(m), r,p,y(deg)] 转为 SE(3) 增量矩阵
    dx, dy, dz, r_deg, p_deg, y_deg = vals_6  # 解包平移(m)与欧拉角增量(deg)
    # 角度转弧度后构造 3x3 旋转增量矩阵
    rot = sm.rpy_to_rotmat(math.radians(r_deg), math.radians(p_deg), math.radians(y_deg))
    return sm.make_validated_se3(rot, [dx, dy, dz])  # 组装并校验 4x4 SE(3) 齐次变换矩阵


def _preset_scripted_inputs(preset: str) -> list[str]:  # 生成非交互预设回归模式对应的标准输入序列
    if preset == "default_3step":  # 默认 3 步直通与自定义合爪验算序列
        # 1:标准平伸初姿, 45.0/22.5mm 夹爪, 1:umi双爪相对状态, 步1前推10mm(直通) -> 步2绕Z转3deg(直通) -> 步3自定义合爪 -> d结束, y注入四元数反号
        return [  # 返回逐步喂入交互提示的脚本化答案列表
            "1",  # 初姿选 1：标准平伸初姿
            "45.0 22.5",  # 左右 Pika 夹爪 1:1 物理开口(mm)
            "1",  # 状态模式选 1：umi 双爪相对
            "1",  # 第 1 步：纯前推 +10mm
            "2",  # 第 2 步：选绕指尖 +Z 原地纯旋转
            "3",  # 第 2 步旋转角度：+3 deg（在安全上限内直通）
            "4",  # 第 3 步：自定义双臂局部增量
            "0.008 0.004 0.0 0 0 0 0.036",  # 左臂增量(m/deg)及目标夹爪物理开度 0.036 m (36 mm)
            "0.008 -0.004 0.0 0 0 0 0.0315",  # 右臂增量(m/deg)及目标夹爪物理开度 0.0315 m (31.5 mm)
            "d",  # 完成轨迹录入进入 Stage 4
            "y",  # 注入隔帧四元数反号扰动
        ]
    if preset == "arc_90deg":  # 指尖原地往返旋转 ±90° 圆弧验算序列
        # 步1绕指尖+Z原地转+90° -> 步2绕指尖+Z转-90°回原位（验证指尖全程零位移 + 闭环跨帧反号防护）
        return ["1", "45.0 45.0", "2", "2", "90", "2", "-90", "d", "y"]  # 平伸初姿+init模式+正反90°+反号注入
    if preset == "clamp_stress":  # 真机快照与超限大步长限幅压测序列
        # 2:310实机快照 + 头摄相对状态 umi_ego + 96.7mm(>90mm饱和) + 60mm 大步长触发单步限幅缩步
        return ["2", "96.7 0.0", "3", "3", "1", "d", "y"]  # 快照初姿+全开饱和/全闭夹爪+umi_ego+60mm+10mm+反号注入
    raise ValueError(f"Unsupported preset: {preset!r}")  # 不支持的预设名时抛出异常


def run_interactive_session(  # 启动并运行完整的 4 阶段计算与闭环真值比对会话
    *,  # 强制所有配置项使用关键字参数传递
    input_fn: Callable[[str], str] = input,  # 输入读取函数，默认终端标准输入
    output_fn: Callable[[str], None] = print,  # 输出打印函数，默认终端标准输出
    max_step_m: float = 0.015,  # 安全执行器单步手腕位移上限(m)
    max_rot_deg: float = 5.0,  # 安全执行器单步手腕旋转上限(deg)
    config_path: Path | None = None,  # 可选自定义 config/ 目录或标定 YAML 路径
) -> dict[str, Any]:  # 返回经有限性清洗后的各阶段验算汇总字典
    """执行 4 阶段多步交互计算与真值比对会话，返回结构化验算结果字典。"""
    clock = VirtualClock()  # 初始化确定性虚拟时钟驱动时间戳与休眠
    grip_cfg = load_runtime_gripper_config(config_path)
    vc_cfg = load_runtime_virtual_camera_config(config_path)
    gm = build_gripper_mapper(grip_cfg)
    max_open_m = gm.max_policy_open_m
    reference = vc_cfg.gripper_reference
    T_re_left = get_autolife_T_robot_from_e_star("left", reference=reference)
    T_re_right = get_autolife_T_robot_from_e_star("right", reference=reference)

    output_fn("=" * 78)  # 打印顶部横幅分隔线
    output_fn("  π0.5 ↔ AutoLife 310 多步交互式计算与真值比对探针")  # 打印探针标题
    # 展示当前指尖参考点与单步位移/旋转安全上限(mm/deg)
    output_fn(f"  当前激活指尖参考点: {reference} | 安全单步上限: {max_step_m*1000:.1f} mm / {max_rot_deg:.1f} deg")
    output_fn("=" * 78)  # 打印横幅底部结束线

    # ------------------------------------------------------------------
    # Stage 1: 初姿选择 + 双端夹爪量程映射比对
    # ------------------------------------------------------------------
    output_fn("\n[Step 1/4] 选择机器人双臂初始手腕状态 & 验证双端夹爪映射")  # 提示进入第 1 阶段
    output_fn("  1) 标准平伸心算初姿 (R_{B<-robot}=Rx(-90°)，使指尖系 R_{B<-E*}=I_3 朝正前)")  # 展示选项 1 说明
    output_fn("  2) AutoLife 310 真机胸前就绪快照 (assets/autolife_310/rollout_init_pose.json)")  # 展示选项 2 说明
    output_fn("  3) 自定义输入左右手腕 x y z(m) roll pitch yaw(deg)")  # 展示选项 3 说明
    pose_choice = _prompt_with_retry(  # 交互获取并校验初姿编号
        "请选择初姿编号 (1/2/3)",  # 提示语
        "1",  # 默认选标准平伸初姿
        # 仅接受 1/2/3，否则利用生成器抛出值错误触发重试
        lambda s: s if s in ("1", "2", "3") else (_ for _ in ()).throw(ValueError("请输入 1、2 或 3")),
        input_fn,  # 透传输入函数
        output_fn,  # 透传输出函数
    )
    custom_l = custom_r = None  # 初始化自定义左右手腕初姿占位变量
    if pose_choice == "3":  # 用户选择自定义双臂手腕初姿时采集 6D 参数
        custom_l = _prompt_with_retry(  # 交互读取左手腕 [x,y,z(m), r,p,y(deg)]
            "输入左手腕初始 [x y z(m) roll pitch yaw(deg)]",  # 左手腕输入提示
            "0.32 0.25 0.85 -90 0 0",  # 默认左侧平伸手腕初姿(m/deg)
            lambda s: _parse_float_list(s, 6, "左手腕初姿"),  # 校验恰好 6 个有限浮点值
            input_fn,  # 透传输入函数
            output_fn,  # 透传输出函数
        )
        custom_r = _prompt_with_retry(  # 交互读取右手腕 [x,y,z(m), r,p,y(deg)]
            "输入右手腕初始 [x y z(m) roll pitch yaw(deg)]",  # 右手腕输入提示
            "0.32 -0.25 0.85 -90 0 0",  # 默认右侧平伸手腕初姿(m/deg)
            lambda s: _parse_float_list(s, 6, "右手腕初姿"),  # 校验恰好 6 个有限浮点值
            input_fn,  # 透传输入函数
            output_fn,  # 透传输出函数
        )
    init_obs, pose_label = _load_initial_observation(  # 依据初姿选项加载观测与描述标签
        pose_choice, clock, custom_left_pose=custom_l, custom_right_pose=custom_r  # 传入选项、时钟及可选自定义位姿
    )

    pika_max_mm = gm.pika.max_open_mm  # Pika 夹爪物理最大开口(mm)
    al_max_mm = gm.autolife.max_open_mm  # AutoLife 夹爪物理最大开口(mm)
    def _parse_pika_mm_pair(raw_s: str) -> list[float]:  # 解析并校验左右 Pika 夹爪开口对(mm)
        vals = _parse_float_list(raw_s, 2, "Pika 左右夹爪开口(mm)")  # 解析恰好 2 个有限浮点值
        for v in vals:  # 逐侧试算以触发映射器物理量程校验
            gm.pika.clamp_opening_mm(v, clip=False)  # 越界开口会直接抛出异常并要求重输
        return vals  # 返回校验通过的 [左mm, 右mm]

    pika_mm_pair = _prompt_with_retry(  # 交互获取左右 Pika 夹爪开口(mm)
        f"输入左右 Pika 夹爪开口 [左mm 右mm] (范围 0~{pika_max_mm:.1f})",  # 提示合法物理开口范围
        f"{al_max_mm * 0.5:.2f} {al_max_mm * 0.5:.2f}",  # 默认 45.00 mm (AutoLife 半开物理宽度)
        _parse_pika_mm_pair,  # 挂载双侧开口量程校验回调
        input_fn,  # 透传输入函数
        output_fn,  # 透传输出函数
    )

    gripper_checks: dict[str, Any] = {}  # 存储左右夹爪 1:1 物理映射与往返误差检查结果
    for idx, (side, p_mm) in enumerate((("left", pika_mm_pair[0]), ("right", pika_mm_pair[1]))):  # 遍历左右双侧夹爪
        p_m = gm.pika.clamp_opening_mm(p_mm, clip=False) / 1000.0  # 1:1 策略层物理开度(m)
        al_mm_actual = gm.pika_opening_mm_to_autolife_opening_mm(p_mm)  # 1:1 映射为 AutoLife 物理开口(mm，>90mm 饱和)
        al_mm_expected = min(max(p_mm, gm.autolife.min_open_mm), al_max_mm)  # 解析 1:1 + 90mm 饱和期望值
        g_actual = gm.opening_m_to_autolife_c1_01(p_m, clip=True)  # AutoLife C1 行程比例 [0, 1]
        g_expected = (al_mm_expected - gm.autolife.min_open_mm) / (al_max_mm - gm.autolife.min_open_mm)  # 解析 C1 行程比例
        motor_deg = gm.pika_opening_m_to_autolife_motor_deg(p_m)  # 映射为 AutoLife 夹爪电机目标角(deg)
        p_mm_roundtrip = gm.autolife_motor_deg_to_pika_opening_m(motor_deg) * 1000.0  # 电机角反算回 1:1 物理开口(mm)
        rt_err_mm = abs(p_mm_roundtrip - al_mm_expected)  # 与饱和后真实物理开度比对往返误差(mm)
        setattr(init_obs, f"{side}_gripper_01", g_actual)  # 将 C1 行程比写入初始观测对象
        gripper_checks[side] = {  # 记录该侧夹爪全链路验算明细
            "input_pika_mm": p_mm,  # 输入 Pika 开口(mm)
            "policy_open_m": p_m,  # 20D 策略层 1:1 物理米开度(m)
            "g_01_actual": g_actual,  # AutoLife C1 行程比例实际值
            "g_01_expected": g_expected,  # AutoLife C1 行程比例解析期望值
            "autolife_mm_actual": al_mm_actual,  # 映射器输出的 AutoLife 物理开口(mm)
            "autolife_mm_expected": al_mm_expected,  # 期望 AutoLife 物理开口(mm)
            "saturated_at_autolife_max": bool(p_mm > al_max_mm + 1e-9),  # 是否触发 >90mm 物理上限饱和
            "autolife_motor_deg": motor_deg,  # 下发电机目标角(deg)
            "roundtrip_pika_mm": p_mm_roundtrip,  # 电机角反算回的物理开口(mm)
            "roundtrip_err_mm": rt_err_mm,  # 往返误差(mm)
            "pass": bool(abs(g_actual - g_expected) < 1e-12 and abs(al_mm_actual - al_mm_expected) < 1e-10 and rt_err_mm < 1e-9),
        }
        tag = "PASS" if gripper_checks[side]["pass"] else "FAIL"  # 转换布尔结果为打印状态标签
        output_fn(  # 输出单侧夹爪 1:1 物理映射与往返核对摘要
            f"  [{side:5s} 夹爪] 输入 Pika={p_mm:.3f}mm (d={p_m:.5f}m) -> AutoLife={al_mm_actual:.3f}mm (期望 {al_mm_expected:.3f}mm) "
            f"/ C1={g_actual:.6f} / 电机角={motor_deg:.2f}° -> 反算={p_mm_roundtrip:.6f}mm (误差 {rt_err_mm:.2e}mm) [{tag}]"
        )

    # ------------------------------------------------------------------
    # Stage 2: 规范指尖系 E* 换算 & 20D observation.state 编码与基座不变性比对
    # ------------------------------------------------------------------
    T_B_wl_0 = sm.pose_to_se3(init_obs.left_pos, init_obs.left_quat_xyzw)
    T_B_wr_0 = sm.pose_to_se3(init_obs.right_pos, init_obs.right_quat_xyzw)
    T_B_El_0 = autolife_wrist_to_canonical(T_B_wl_0, "left", T_robot_E=T_re_left)
    T_B_Er_0 = autolife_wrist_to_canonical(T_B_wr_0, "right", T_robot_E=T_re_right)

    output_fn(f"\n[Step 2/4] 规范指尖系 E* 换算与 20D 状态编码 (初姿: {pose_label})")  # 提示进入第 2 阶段
    output_fn(  # 打印左手腕、杠杆臂偏置及换算后的左规范指尖位姿
        f"  左手腕 p_robot={_fmt_vec(T_B_wl_0[:3, 3])} + 杠杆臂 t_{{robot<-E*}}={_fmt_vec(T_re_left[:3, 3])} "  # 左臂位置与杠杆臂(m)
        f"-> 左指尖 p_E*={_fmt_vec(T_B_El_0[:3, 3])}, RPY_E*(deg)={_fmt_vec(sm.rotmat_to_rpy_deg(T_B_El_0[:3, :3]), 2)}"  # 左指尖位置(m)与姿态(deg)
    )
    output_fn(  # 打印右手腕、杠杆臂偏置及换算后的右规范指尖位姿
        f"  右手腕 p_robot={_fmt_vec(T_B_wr_0[:3, 3])} + 杠杆臂 t_{{robot<-E*}}={_fmt_vec(T_re_right[:3, 3])} "  # 右臂位置与杠杆臂(m)
        f"-> 右指尖 p_E*={_fmt_vec(T_B_Er_0[:3, 3])}, RPY_E*(deg)={_fmt_vec(sm.rotmat_to_rpy_deg(T_B_Er_0[:3, :3]), 2)}"  # 右指尖位置(m)与姿态(deg)
    )
    output_fn("  选择 20D observation.state 编码模式:")  # 提示选择状态编码坐标系模式
    output_fn("    1) umi     — 无头双爪相对 canonical_inter_hand_e_star_20d (左爪恒为 I_4，右爪为 T_{E*_L<-E*_R})")  # 选项 1 说明
    output_fn("    2) init    — 起手 t=0 锚定 canonical_init_e_star_20d (t=0 时左右双臂均为 I_4)")  # 选项 2 说明
    output_fn("    3) umi_ego — 头摄光学系相对 canonical_c_e_star_20d (T_{C_robot<-E*})")  # 选项 3 说明

    mode_key, state_format = _prompt_with_retry(  # 交互获取内部模式名与标准状态格式字符串
        "请选择状态模式 (1/2/3 或 umi/init/umi_ego)",  # 提示语
        "1",  # 默认使用无头双爪相对模式 umi
        # 大小写无关查表，未命中则抛出异常触发重试
        lambda s: STATE_MODE_MAP[s.lower()] if s.lower() in STATE_MODE_MAP else (_ for _ in ()).throw(ValueError("请输入 1/2/3")),
        input_fn,  # 透传输入函数
        output_fn,  # 透传输出函数
    )

    T_B_C = resolve_head_camera_pose_from_obs(init_obs)
    state_f32 = observation_to_state_vector(
        init_obs,
        state_format=state_format,
        reference=reference,
        T_B_C_robot=T_B_C if state_format == pc.CANONICAL_C_STATE_FORMAT else None,
        init_anchor_obs=init_obs,
        embodiment_config_path=config_path,
    )
    M_shift = sm.make_validated_se3(
        sm.rpy_to_rotmat(math.radians(11.0), math.radians(-7.0), math.radians(-128.0)),
        [2.35, -1.60, 0.75],
    )
    obs_grip_l_m = gm.autolife_c1_01_to_opening_m(init_obs.left_gripper_01)
    obs_grip_r_m = gm.autolife_c1_01_to_opening_m(init_obs.right_gripper_01)
    if mode_key == "umi":
        T_exp_l = np.eye(4, dtype=np.float64)
        T_exp_r = sm.invert_validated_se3(T_B_El_0) @ T_B_Er_0
        st_f64 = pc.encode_autolife_state_20d(
            T_B_wl_0, obs_grip_l_m, T_B_wr_0, obs_grip_r_m, mode="umi", reference=reference, max_open_m=max_open_m
        )
        st_shifted = pc.encode_autolife_state_20d(
            M_shift @ T_B_wl_0, obs_grip_l_m, M_shift @ T_B_wr_0, obs_grip_r_m, mode="umi", reference=reference, max_open_m=max_open_m
        )
        st_from_ego = pc.transform_state_umi_ego_to_umi(
            pc.encode_autolife_state_20d(
                T_B_wl_0, obs_grip_l_m, T_B_wr_0, obs_grip_r_m, mode="umi_ego", T_B_C_robot=T_B_C, reference=reference, max_open_m=max_open_m
            )[None, :]
        )[0]
        algebra_cancel_err = float(np.max(np.abs(st_from_ego - state_f32)))
    elif mode_key == "init":
        T_exp_l = np.eye(4, dtype=np.float64)
        T_exp_r = np.eye(4, dtype=np.float64)
        st_f64 = pc.encode_autolife_init_anchored_state_20d(
            T_B_wl_0, obs_grip_l_m, T_B_wr_0, obs_grip_r_m,
            T_B_wl_init=T_B_wl_0, T_B_wr_init=T_B_wr_0, reference=reference, max_open_m=max_open_m,
        )
        st_shifted = pc.encode_autolife_init_anchored_state_20d(
            M_shift @ T_B_wl_0, obs_grip_l_m, M_shift @ T_B_wr_0, obs_grip_r_m,
            T_B_wl_init=M_shift @ T_B_wl_0, T_B_wr_init=M_shift @ T_B_wr_0, reference=reference, max_open_m=max_open_m,
        )
        algebra_cancel_err = 0.0
    else:
        T_exp_l = sm.invert_validated_se3(T_B_C) @ T_B_El_0
        T_exp_r = sm.invert_validated_se3(T_B_C) @ T_B_Er_0
        st_f64 = pc.encode_autolife_state_20d(
            T_B_wl_0, obs_grip_l_m, T_B_wr_0, obs_grip_r_m,
            mode="umi_ego", T_B_C_robot=T_B_C, reference=reference, max_open_m=max_open_m,
        )
        st_shifted = pc.encode_autolife_state_20d(
            M_shift @ T_B_wl_0, obs_grip_l_m, M_shift @ T_B_wr_0, obs_grip_r_m,
            mode="umi_ego", T_B_C_robot=M_shift @ T_B_C, reference=reference, max_open_m=max_open_m,
        )
        algebra_cancel_err = 0.0

    unpacked_st = pc.unpack_state_20d(st_f64, max_open_m=max_open_m)
    err_st_l = sm.se3_error(unpacked_st["left"][0], T_exp_l)  # 计算左臂解包矩阵相对解析期望的 SE(3) 误差
    err_st_r = sm.se3_error(unpacked_st["right"][0], T_exp_r)  # 计算右臂解包矩阵相对解析期望的 SE(3) 误差
    f32_diff = float(np.max(np.abs(state_f32.astype(np.float64) - st_f64)))  # 比较推理端 float32 与参考 float64 最大偏差
    invariance_err = float(np.max(np.abs(st_shifted - st_f64)))  # 计算刚体偏移不变性最大绝对误差
    state_pass = bool(  # 综合判定状态编解码精度、类型一致与刚体不变性全部达标
        err_st_l["pos_err_m"] < 1e-12  # 左臂位置误差小于 1e-12 m
        and err_st_r["pos_err_m"] < 1e-12  # 右臂位置误差小于 1e-12 m
        and err_st_l["rot_err_deg"] < 1e-10  # 左臂旋转误差小于 1e-10 deg
        and err_st_r["rot_err_deg"] < 1e-10  # 右臂旋转误差小于 1e-10 deg
        and f32_diff < 1e-6  # float32 量化偏差小于 1e-6
        and invariance_err < 1e-12  # 底座刚体变换不变性误差小于 1e-12
        and algebra_cancel_err < 1e-5  # umi_ego 到 umi 消元转换偏差小于 1e-5
    )

    output_fn(f"  20D state ({state_format}):")  # 打印状态向量模式标题
    output_fn(f"    左臂 [0:10]  = {_fmt_vec(state_f32[0:10], 4)}")  # 打印左臂 10D 状态（平移3+rot6d+夹爪1）
    output_fn(f"    右臂 [10:20] = {_fmt_vec(state_f32[10:20], 4)}")  # 打印右臂 10D 状态（平移3+rot6d+夹爪1）
    output_fn(  # 输出左右臂解码还原相对独立公式的位置(mm)与角度(deg)误差
        f"  [比对] 解码还原 vs 独立公式误差: 左={err_st_l['pos_err_mm']:.2e}mm/{err_st_l['rot_err_deg']:.2e}°, "  # 左臂误差指标
        f"右={err_st_r['pos_err_mm']:.2e}mm/{err_st_r['rot_err_deg']:.2e}°"  # 右臂误差指标
    )
    output_fn(  # 输出刚体不变性误差、float32 偏差与通过判定
        f"  [比对] 底座任意刚体旋转平移(-128°+[2.35,-1.60,0.75]m)不变性误差 = {invariance_err:.2e} "  # 刚体偏移不变性结果
        f"| state_encoder(f32) 偏差 = {f32_diff:.2e} [{'PASS' if state_pass else 'FAIL'}]"  # 编码器精度偏差与标签
    )

    # ------------------------------------------------------------------
    # Stage 3: 多时间步交互轨迹录入与单步共轭变换实时验算
    # ------------------------------------------------------------------
    output_fn("\n[Step 3/4] 多时间步动作交互录入 (局部指尖系 E* 增量 -> 20D rot6d -> 手腕共轭还原)")  # 提示进入第 3 阶段
    output_fn("  每一步可选快捷特例或自定义输入，可连续添加多步:")  # 提示可连续追加多个时间步
    output_fn("    1) 纯前推特例: 双臂指尖沿各自局部 +X 前进 +10.0 mm (0.01 m <= 15mm 安全限幅，零旋转直通)")  # 快捷动作 1 说明
    output_fn("    2) 杠杆臂圆弧特例: 双臂绕各自指尖局部 +Z 原地纯旋转指定角度 (手腕走圆弧，指尖 xyz 零位移)")  # 快捷动作 2 说明
    output_fn("    3) 大步长缩步特例: 双臂指尖前推 +60.0 mm (0.06 m > 安全限幅，测试 Step 4 耦合缩步)")  # 快捷动作 3 说明
    output_fn(f"    4) 自定义单步输入: 手动指定左右臂 [dx dy dz(m) droll dpitch dyaw(deg) grip_m(0~{gm.max_policy_open_m:.4f})]")  # 自定义动作 4 说明
    output_fn("    u) 撤销上一步   l) 查看已录步列表   d) 完成录入并进入多步连乘与安全闭环对比")  # 控制命令说明

    wrist_hist_l: list[np.ndarray] = [T_B_wl_0]  # 左手腕基座系位姿历史轨迹（含 t=0）
    wrist_hist_r: list[np.ndarray] = [T_B_wr_0]  # 右手腕基座系位姿历史轨迹（含 t=0）
    tip_expected_l: list[np.ndarray] = [T_B_El_0]  # 左指尖链式真值位姿历史（含 t=0）
    tip_expected_r: list[np.ndarray] = [T_B_Er_0]  # 右指尖链式真值位姿历史（含 t=0）
    grip_hist_l: list[float] = [float(gripper_checks["left"]["policy_open_m"])]  # 左夹爪 1:1 物理米开度历史（含 t=0）
    grip_hist_r: list[float] = [float(gripper_checks["right"]["policy_open_m"])]  # 右夹爪 1:1 物理米开度历史（含 t=0）
    step_actions_20d: list[np.ndarray] = []  # 已录入的单步增量 20D 动作列表
    step_records: list[dict[str, Any]] = []  # 各步验算记录字典列表

    while True:  # 循环交互录入动作步直至用户输入 d/done 结束
        cur_k = len(step_actions_20d) + 1  # 当前待录入步序号（从 1 开始）
        default_cmd = "1" if not step_actions_20d else "d"  # 至少录 1 步前默认前推，否则默认结束
        cmd = input_fn(f"\n  >> 第 {cur_k} 步动作选择 (1/2/3/4/u/l/d) [默认 {default_cmd}]: ").strip().lower()  # 读取并规范化命令
        if cmd == "":  # 空回车使用上下文默认命令
            cmd = default_cmd  # 赋值为默认命令

        if cmd in ("d", "done"):  # 结束动作录入并进入第 4 阶段
            if not step_actions_20d:  # 至少需要录入 1 步才允许继续
                output_fn("  [提示] 至少需要录入 1 步动作后再按 d 进入下一步。")  # 提示空轨迹不可结束
                continue  # 回到循环继续等待有效命令
            break  # 跳出录入循环

        if cmd == "u":  # 撤销最近一次录入的动作步
            if not step_actions_20d:  # 检查是否存在可撤销记录
                output_fn("  [提示] 当前还没有已录入的动作步。")  # 无历史步时提示用户
            else:  # 同步回滚所有轨迹历史列表的末尾元素
                wrist_hist_l.pop()  # 弹出左手腕位姿历史末项
                wrist_hist_r.pop()  # 弹出右手腕位姿历史末项
                tip_expected_l.pop()  # 弹出左指尖真值历史末项
                tip_expected_r.pop()  # 弹出右指尖真值历史末项
                grip_hist_l.pop()  # 弹出左夹爪开度历史末项
                grip_hist_r.pop()  # 弹出右夹爪开度历史末项
                step_actions_20d.pop()  # 弹出 20D 单步动作末项
                removed = step_records.pop()  # 弹出并取回被撤销的验算记录
                output_fn(f"  [已撤销] 第 {removed['step']} 步 ({removed['label']})，当前剩余 {len(step_actions_20d)} 步。")  # 打印撤销反馈
            continue  # 继续下一轮指令选择

        if cmd == "l":  # 列出当前已录入的全部动作步摘要
            if not step_records:  # 若尚无录入步则打印空列表提示
                output_fn("  [列表] 当前已录 0 步。")  # 空列表提示
            for rec in step_records:  # 逐条输出已录步序号、标签与双指尖位置(m)
                output_fn(  # 打印单步摘要行
                    f"    Step {rec['step']}: {rec['label']} | 左指尖={_fmt_vec(rec['left_tip_actual_m'])} "  # 步号、标签与左指尖坐标
                    f"| 右指尖={_fmt_vec(rec['right_tip_actual_m'])}"  # 右指尖坐标
                )
            continue  # 继续等待下一条命令

        g_l_cur, g_r_cur = grip_hist_l[-1], grip_hist_r[-1]  # 读取当前时刻左右夹爪归一化开度
        if cmd == "1":  # 快捷特例 1：局部 +X 纯前推 10mm
            dT_l = sm.make_validated_se3(np.eye(3), [0.01, 0.0, 0.0])  # 左指尖局部 +X 平移 0.01 m
            dT_r = sm.make_validated_se3(np.eye(3), [0.01, 0.0, 0.0])  # 右指尖局部 +X 平移 0.01 m
            g_l_next, g_r_next = g_l_cur, g_r_cur  # 保持当前双侧夹爪开度不变
            step_label = "preset_forward_10mm"  # 记录快捷步标签
        elif cmd == "2":  # 快捷特例 2：绕指尖 +Z 原地纯旋转
            ang_deg = _prompt_with_retry(  # 交互读取旋转角度(deg)
                "    输入绕指尖 +Z 原地纯旋转角度(deg)",  # 提示文案
                "90.0",  # 默认旋转 +90 deg 便于检验圆弧杠杆臂
                lambda s: _parse_float_list(s, 1, "旋转角(deg)")[0],  # 解析单一有限浮点角度
                input_fn,  # 透传输入函数
                output_fn,  # 透传输出函数
            )
            dT_l = sm.delta_se3_from_axis_angle([0.0, 0.0, 1.0], ang_deg, (0.0, 0.0, 0.0))  # 左指尖绕局部 Z 轴纯旋转增量
            dT_r = sm.delta_se3_from_axis_angle([0.0, 0.0, 1.0], ang_deg, (0.0, 0.0, 0.0))  # 右指尖绕局部 Z 轴纯旋转增量
            g_l_next, g_r_next = g_l_cur, g_r_cur  # 保持当前双侧夹爪开度不变
            step_label = f"preset_pure_tip_rot_z_{ang_deg:g}deg"  # 标记带角度的圆弧特例标签
        elif cmd == "3":  # 快捷特例 3：超限大步长前推 60mm
            dT_l = sm.make_validated_se3(np.eye(3), [0.06, 0.0, 0.0])  # 左指尖局部 +X 前推 0.06 m（超出默认 15mm 上限）
            dT_r = sm.make_validated_se3(np.eye(3), [0.06, 0.0, 0.0])  # 右指尖局部 +X 前推 0.06 m
            g_l_next, g_r_next = g_l_cur, g_r_cur  # 保持夹爪开度不变
            step_label = "preset_oversized_forward_60mm"  # 记录大步长压测标签
        elif cmd == "4":  # 自定义双臂局部 6D 增量与夹爪目标物理米开度
            vals_l = _prompt_with_retry(  # 交互读取左臂 7 维增量参数
                f"    输入左臂局部增量 [dx dy dz(m) droll dpitch dyaw(deg) d_L_m(0~{gm.max_policy_open_m:.4f})]",  # 左臂输入格式提示
                f"0.02 0.0 0.0 0 0 0 {g_l_cur:.4f}",  # 默认沿 +X 前移 2cm 且夹爪保持
                lambda s: _parse_float_list(s, 7, "左臂 7 参数"),  # 校验恰好 7 个有限浮点数
                input_fn,  # 透传输入函数
                output_fn,  # 透传输出函数
            )
            if not (0.0 <= vals_l[6] <= gm.max_policy_open_m):  # 校验左夹爪物理开度落在 [0, max_open_m]
                output_fn(f"  [输入错误] d_L_m 必须在 [0, {gm.max_policy_open_m:.4f}] m 内，请重新选择本步。")
                continue  # 跳过本次录入
            vals_r = _prompt_with_retry(  # 交互读取右臂 7 维增量参数
                f"    输入右臂局部增量 [dx dy dz(m) droll dpitch dyaw(deg) d_R_m(0~{gm.max_policy_open_m:.4f})]",  # 右臂输入格式提示
                f"0.02 0.0 0.0 0 0 0 {g_r_cur:.4f}",  # 默认沿 +X 前移 2cm 且夹爪保持
                lambda s: _parse_float_list(s, 7, "右臂 7 参数"),  # 校验恰好 7 个有限浮点数
                input_fn,  # 透传输入函数
                output_fn,  # 透传输出函数
            )
            if not (0.0 <= vals_r[6] <= gm.max_policy_open_m):  # 校验右夹爪物理开度落在 [0, max_open_m]
                output_fn(f"  [输入错误] d_R_m 必须在 [0, {gm.max_policy_open_m:.4f}] m 内，请重新选择本步。")
                continue  # 跳过本次录入
            dT_l = _delta_from_xyz_rpy_deg(vals_l[:6])  # 将左臂平移与欧拉角增量转为 SE(3)
            dT_r = _delta_from_xyz_rpy_deg(vals_r[:6])  # 将右臂平移与欧拉角增量转为 SE(3)
            g_l_next, g_r_next = float(vals_l[6]), float(vals_r[6])  # 提取双侧目标夹爪开度
            step_label = "custom_bimanual_delta"  # 记录自定义双臂步标签
        else:  # 无法识别的交互指令
            output_fn(f"  [输入错误] 未知指令 {cmd!r}，请输入 1/2/3/4/u/l/d。")  # 打印合法指令提示
            continue  # 重新等待输入

        act_20d = pc.pack_bimanual_action_20d(dT_l, g_l_next, dT_r, g_r_next, max_open_m=max_open_m)
        applied = pc.apply_action_20d_to_autolife_wrists(
            wrist_hist_l[-1],
            wrist_hist_r[-1],
            act_20d,
            reference=reference,
            T_robot_E_left=T_re_left,
            T_robot_E_right=T_re_right,
            clip_gripper=False,
            max_open_m=max_open_m,
        )
        T_tip_exp_l = tip_expected_l[-1] @ dT_l  # 独立右乘局部增量计算左指尖解析真值
        T_tip_exp_r = tip_expected_r[-1] @ dT_r  # 独立右乘局部增量计算右指尖解析真值
        err_l = sm.se3_error(applied["left"]["T_B_E_cmd"], T_tip_exp_l)  # 计算左指尖输出相对真值的位姿误差
        err_r = sm.se3_error(applied["right"]["T_B_E_cmd"], T_tip_exp_r)  # 计算右指尖输出相对真值的位姿误差
        # 计算本步左手腕目标位移范数(mm)
        wrist_shift_l_mm = float(np.linalg.norm(applied["left"]["T_B_robot_cmd"][:3, 3] - wrist_hist_l[-1][:3, 3])) * 1000.0
        # 计算本步左指尖实际位移范数(mm)，纯旋转特例下应接近 0
        tip_shift_l_mm = float(np.linalg.norm(applied["left"]["T_B_E_cmd"][:3, 3] - tip_expected_l[-1][:3, 3])) * 1000.0
        step_ok = bool(  # 综合检查双指尖误差与 SO(3) 正交度均满足高精度容差
            err_l["pos_err_m"] < 1e-12  # 左指尖位置误差 < 1e-12 m
            and err_r["pos_err_m"] < 1e-12  # 右指尖位置误差 < 1e-12 m
            and err_l["rot_err_deg"] < 1e-10  # 左指尖姿态误差 < 1e-10 deg
            and err_r["rot_err_deg"] < 1e-10  # 右指尖姿态误差 < 1e-10 deg
            and applied["left"]["so3_metrics"]["orthogonality_fro_err"] < 1e-12  # 左臂旋转阵 Frobenius 正交误差达标
            and applied["right"]["so3_metrics"]["orthogonality_fro_err"] < 1e-12  # 右臂旋转阵 Frobenius 正交误差达标
        )

        wrist_hist_l.append(applied["left"]["T_B_robot_cmd"])  # 追加新左手腕位姿到历史轨迹
        wrist_hist_r.append(applied["right"]["T_B_robot_cmd"])  # 追加新右手腕位姿到历史轨迹
        tip_expected_l.append(T_tip_exp_l)  # 追加新左指尖真值到历史轨迹
        tip_expected_r.append(T_tip_exp_r)  # 追加新右指尖真值到历史轨迹
        grip_hist_l.append(g_l_next)  # 追加新左夹爪开度
        grip_hist_r.append(g_r_next)  # 追加新右夹爪开度
        step_actions_20d.append(act_20d)  # 追加本步 20D 单步动作

        rec = {  # 汇总本步数值结果用于列表查询与 JSON 报告导出
            "step": cur_k,  # 当前步序号（1-based）
            "label": step_label,  # 动作来源标签
            "action_20d": act_20d.tolist(),  # 打包后的 20D 动作列表
            "left_wrist_cmd_m": applied["left"]["T_B_robot_cmd"][:3, 3].tolist(),  # 左手腕指令位置(m)
            "left_tip_actual_m": applied["left"]["T_B_E_cmd"][:3, 3].tolist(),  # 左指尖实际到达位置(m)
            "left_tip_expected_m": T_tip_exp_l[:3, 3].tolist(),  # 左指尖解析期望位置(m)
            "right_wrist_cmd_m": applied["right"]["T_B_robot_cmd"][:3, 3].tolist(),  # 右手腕指令位置(m)
            "right_tip_actual_m": applied["right"]["T_B_E_cmd"][:3, 3].tolist(),  # 右指尖实际到达位置(m)
            "right_tip_expected_m": T_tip_exp_r[:3, 3].tolist(),  # 右指尖解析期望位置(m)
            "left_wrist_shift_mm": wrist_shift_l_mm,  # 本步左手腕位移(mm)
            "left_tip_shift_mm": tip_shift_l_mm,  # 本步左指尖位移(mm)
            "left_pos_err_mm": err_l["pos_err_mm"],  # 左指尖位置误差(mm)
            "left_rot_err_deg": err_l["rot_err_deg"],  # 左指尖姿态误差(deg)
            "right_pos_err_mm": err_r["pos_err_mm"],  # 右指尖位置误差(mm)
            "right_rot_err_deg": err_r["rot_err_deg"],  # 右指尖姿态误差(deg)
            "max_so3_orth_err": max(  # 双臂旋转矩阵正交误差最大值
                applied["left"]["so3_metrics"]["orthogonality_fro_err"],  # 左臂正交 Frobenius 误差
                applied["right"]["so3_metrics"]["orthogonality_fro_err"],  # 右臂正交 Frobenius 误差
            ),
            "pass": step_ok,  # 本步单步数学验算是否通过
        }
        step_records.append(rec)  # 写入已录入步骤记录表

        output_fn(f"    [20D 打包] 左臂 10D = {_fmt_vec(act_20d[0:10], 4)} | 右臂 10D = {_fmt_vec(act_20d[10:20], 4)}")  # 打印打包结果
        output_fn(  # 打印左臂手腕圆弧位移与指尖实际/期望比对
            f"    [左臂输出] 手腕目标={_fmt_vec(applied['left']['T_B_robot_cmd'][:3, 3])} (本步手腕位移 {wrist_shift_l_mm:.2f}mm) "  # 左手腕目标与位移
            f"| 指尖实际={_fmt_vec(applied['left']['T_B_E_cmd'][:3, 3])} vs 期望={_fmt_vec(T_tip_exp_l[:3, 3])} "  # 左指尖实测与真值
            f"(指尖位移 {tip_shift_l_mm:.2f}mm)"  # 左指尖位移范数
        )
        output_fn(  # 打印双臂误差、正交度误差与通过标记
            f"    [误差比对] 左误差={err_l['pos_err_mm']:.2e}mm/{err_l['rot_err_deg']:.2e}° | "  # 左臂位置/角度误差
            f"右误差={err_r['pos_err_mm']:.2e}mm/{err_r['rot_err_deg']:.2e}° | "  # 右臂位置/角度误差
            f"SO(3)正交误差={rec['max_so3_orth_err']:.2e} [{'PASS' if step_ok else 'FAIL'}]"  # 最大正交误差与状态
        )

    # ------------------------------------------------------------------
    # Stage 4: 多步 SE(3) 块锚定连乘往返 & SafeMotionExecutor 闭环安全围栏执行
    # ------------------------------------------------------------------
    output_fn(f"\n[Step 4/4] 多步 SE(3) 块锚定连乘 (K={len(step_actions_20d)}) & 机载 SafeMotionExecutor 闭环验证")  # 提示进入第 4 阶段
    inject_flip = _prompt_with_retry(  # 询问是否在模拟后端反馈中注入隔帧四元数反号
        "是否在闭环反馈中注入隔帧四元数反号 (q -> -q) 测试符号连续性? (y/n)",  # 提示文案
        "y",  # 默认开启反号扰动验证双覆盖防护
        lambda s: True  # 接受 y/yes/1 为开启
        if s.lower() in ("y", "yes", "1")  # 匹配肯定输入
        else (False if s.lower() in ("n", "no", "0") else (_ for _ in ()).throw(ValueError("请输入 y 或 n"))),  # 匹配否定或抛错重试
        input_fn,  # 透传输入函数
        output_fn,  # 透传输出函数
    )

    step_arr = np.stack(step_actions_20d, axis=0)
    chunk_anchored = pc.compose_step_deltas_to_chunk_anchored(step_arr, max_open_m=max_open_m)
    decomposed_steps = pc.decompose_chunk_anchored_to_step_deltas(chunk_anchored, max_open_m=max_open_m)
    direct_chunk = pc.encode_chunk_anchored_actions_20d(
        tip_expected_l,
        grip_hist_l,
        tip_expected_r,
        grip_hist_r,
        start_idx=0,
        chunk_size=len(step_actions_20d),
        max_open_m=max_open_m,
    )
    chunk_compose_err = float(np.max(np.abs(chunk_anchored - direct_chunk)))
    chunk_roundtrip_err = float(np.max(np.abs(decomposed_steps - step_arr)))

    roll_chunk = pc.rollout_action_chunk_on_autolife(
        T_B_wl_0, T_B_wr_0, chunk_anchored, representation="chunk_anchored", reference=reference, max_open_m=max_open_m
    )
    roll_step = pc.rollout_action_chunk_on_autolife(
        T_B_wl_0, T_B_wr_0, step_arr, representation="step_delta", reference=reference, max_open_m=max_open_m
    )
    max_rollout_parity_mm = max(  # 统计两种表示展开轨迹在双臂各帧上的最大位置偏差(mm)
        sm.se3_error(a, b)["pos_err_mm"]  # 逐帧计算指尖位置误差(mm)
        for side in ("left", "right")  # 遍历左右双臂
        for a, b in zip(roll_chunk[side]["T_B_E"], roll_step[side]["T_B_E"])  # 逐帧配对两种展开结果的指尖位姿
    )
    chunk_math_pass = bool(  # 判定多步连乘、往返分解与双表示轨迹等价性均满足容差
        chunk_compose_err < 1e-12 and chunk_roundtrip_err < 1e-12 and max_rollout_parity_mm < 1e-9  # 数学一致性阈值
    )
    output_fn(  # 输出块锚定连乘与往返误差摘要
        f"  [块连乘比对] compose vs 直接锚定误差 = {chunk_compose_err:.2e} | "  # 连乘对比直编误差
        f"decompose 往返误差 = {chunk_roundtrip_err:.2e} | "  # 拆解往返误差
        f"chunk/step 轨迹展开偏差 = {max_rollout_parity_mm:.2e}mm [{'PASS' if chunk_math_pass else 'FAIL'}]"  # 展开一致性与判定
    )

    safety_cfg = SafetyConfig(  # 构建机载闭环安全执行器配置
        mode=ExecutionMode.CLOSED_LOOP_SAFE,  # 启用闭环安全限幅模式
        active_arms=("left", "right"),  # 同时激活左右双臂控制通道
        max_step_m=max_step_m,  # 单步手腕最大平移上限(m)
        max_rot_deg=max_rot_deg,  # 单步手腕最大旋转上限(deg)
        command_timeout_s=2.0,  # 单帧指令超时阈值(s)
        anchor_max_age_s=max(5.0, len(step_actions_20d) * 0.1 + 3.0),  # 随步数放宽锚点最大有效时长(s)
        install_signal_handlers=False,  # 探针脚本不接管全局进程信号
        enable_runtime_kinematic_fuses=False,  # 聚焦几何/限幅核对，关闭运行时运动学熔断
    )
    safety_gm = gm.autolife
    backend = MockRobotBackend(  # 构建离线模拟机器人后端
        initial_obs=init_obs,  # 注入初始双臂观测状态
        read_only=False,  # 允许模拟执行下发指令
        gripper_mapper=safety_gm,
        wall_ns_fn=clock.wall_ns_now,  # 绑定虚拟挂钟时间戳函数(ns)
        monotonic_ns_fn=clock.monotonic_ns,  # 绑定虚拟单调时钟函数(ns)
        inject_feedback_quat_flip=inject_flip,  # 按需启用隔帧四元数反号扰动
    )
    adapter = CanonicalEStar20DAdapter(  # 构建 20D 规范指尖系到双腕目标的动作适配器
        T_left_robot_from_e_star=T_re_left,  # 左手腕到规范指尖常值变换 T_{robot<-E*}
        T_right_robot_from_e_star=T_re_right,  # 右手腕到规范指尖常值变换 T_{robot<-E*}
        couple_step_limits=True,  # 开启平移/旋转联合耦合缩步限幅
        gripper_mapper=safety_gm,  # 对齐 YAML 4 点标定与 C1 边界换算
    )
    with SafeMotionExecutor(  # 在上下文管理器中安全启动并回收执行器
        safety_cfg,  # 传入安全参数配置
        backend=backend,  # 挂载离线模拟后端
        adapters={"canonical_e_star_20d": adapter},  # 注册 20D 语义适配器
        gripper_mapper=safety_gm,
        monotonic_ns_fn=clock.monotonic_ns,  # 绑定虚拟单调时钟
        wall_ns_fn=clock.wall_ns_now,  # 绑定虚拟挂钟
        sleep_fn=clock.sleep,  # 绑定虚拟休眠以零耗时推进闭环周期
    ) as executor:  # 获取已初始化的执行器实例
        anchor_live = executor.read_observation()  # 读取闭环起始时刻锚点观测
        report = executor.execute_chunk(  # 闭环下发整段块锚定动作并收集执行报告
            ActionChunkInput(  # 封装动作块输入元数据与数据矩阵
                frame_seq=1,  # 首个推理动作块序号
                anchor_obs=anchor_live,  # 绑定该动作块对应的锚点观测
                raw_chunk=chunk_anchored,  # 传入 (K, 20) 块锚定动作序列
                action_semantics="canonical_e_star_20d",  # 声明动作语义匹配适配器键名
            ),
            k_exec=len(step_actions_20d),  # 全部执行录入的 K 步动作
            hz=20.0,  # 按 20 Hz 虚拟控制频率逐帧推进
        )

    pub_eef = backend.published_eef_commands  # 读取模拟后端实际收到的全部末端下发报文
    safety_rows: list[dict[str, Any]] = []  # 记录每帧闭环安全执行与对比明细
    prev_ql: np.ndarray | None = None  # 上一帧左手腕下发四元数
    prev_qr: np.ndarray | None = None  # 上一帧右手腕下发四元数
    consecutive_dots: list[float] = []  # 记录相邻帧左右手腕四元数点积以检测跳变

    for idx, step_res in enumerate(report.steps):  # 逐帧核对安全执行报告与实际下发报文
        assert step_res.left is not None and step_res.right is not None  # 确保双臂执行结果均非空
        cmd_payload = pub_eef[idx]  # 取出对应帧的末端下发载荷字典
        ql = np.asarray(cmd_payload["quat_left_in_robot"], dtype=np.float64)  # 提取左手腕下发四元数
        qr = np.asarray(cmd_payload["quat_right_in_robot"], dtype=np.float64)  # 提取右手腕下发四元数
        if prev_ql is None or prev_qr is None:  # 第 0 帧尚无前驱四元数
            dot_l, dot_r = 1.0, 1.0  # 首帧点积默认记为 1.0
            dot_desc = "首帧基准"  # 打印文案标注为首帧基准
        else:  # 后续帧计算相邻四元数内积检验符号连续性
            dot_l = float(np.dot(ql, prev_ql))  # 左手腕相邻帧四元数点积（>=0 表示无反号翻折）
            dot_r = float(np.dot(qr, prev_qr))  # 右手腕相邻帧四元数点积
            consecutive_dots.extend((dot_l, dot_r))  # 收集双侧点积供全局最小值统计
            dot_desc = f"({dot_l:.4f}, {dot_r:.4f})"  # 格式化左右点积打印文本
        prev_ql, prev_qr = ql, qr  # 更新上一帧四元数缓存

        unclamped_l = roll_chunk["left"]["T_B_robot"][idx + 1][:3, 3]  # 对应帧无安全限幅的左手腕理论位置(m)
        unclamped_r = roll_chunk["right"]["T_B_robot"][idx + 1][:3, 3]  # 对应帧无安全限幅的右手腕理论位置(m)
        # 计算左手腕实发目标与无限幅理论解的欧氏偏差(mm)
        diff_vs_unclamped_mm = float(np.linalg.norm(step_res.left.target_pos - unclamped_l)) * 1000.0
        # 计算右手腕实发目标与无限幅理论解的欧氏偏差(mm)
        right_diff_vs_unclamped_mm = float(np.linalg.norm(step_res.right.target_pos - unclamped_r)) * 1000.0
        row = {  # 组装单帧闭环执行审计字典
            "step": idx + 1,  # 帧序号（1-based）
            "accepted": bool(step_res.accepted),  # 本帧是否通过安全门控接收
            "published": bool(step_res.published),  # 本帧是否成功发布到模拟后端
            "clamped": bool(step_res.clamped),  # 本帧任一臂是否触发限幅缩步
            "left_clamped": bool(step_res.left.clamped),  # 左臂是否触发限幅
            "right_clamped": bool(step_res.right.clamped),  # 右臂是否触发限幅
            "left_raw_step_mm": float(np.linalg.norm(step_res.left.raw_delta_pos)) * 1000.0,  # 左臂原始请求位移(mm)
            "left_clamped_step_mm": float(np.linalg.norm(step_res.left.clamped_delta_pos)) * 1000.0,  # 左臂限幅后位移(mm)
            "right_clamped_step_mm": float(np.linalg.norm(step_res.right.clamped_delta_pos)) * 1000.0,  # 右臂限幅后位移(mm)
            "left_raw_rot_deg": float(step_res.left.raw_rot_deg),  # 左臂原始请求转角(deg)
            "left_clamped_rot_deg": float(step_res.left.clamped_rot_deg),  # 左臂限幅后转角(deg)
            "left_target_pos_m": step_res.left.target_pos.tolist(),  # 左手腕实发目标位置(m)
            "left_unclamped_pos_m": unclamped_l.tolist(),  # 左手腕无约束参考位置(m)
            "left_diff_vs_unclamped_mm": diff_vs_unclamped_mm,  # 左臂实发与无约束解偏差(mm)
            "right_diff_vs_unclamped_mm": right_diff_vs_unclamped_mm,  # 右臂实发与无约束解偏差(mm)
            "left_gripper_deg": float(step_res.left.target_gripper_deg),  # 左夹爪实发电机角(deg)
            "quat_dot_left": dot_l,  # 左臂相邻帧四元数点积
            "quat_dot_right": dot_r,  # 右臂相邻帧四元数点积
        }
        safety_rows.append(row)  # 追加单帧闭环记录
        clamp_str = "CLAMPED(安全缩步)" if step_res.clamped else "EXACT(无缩步直通)"  # 生成限幅状态中文说明
        output_fn(  # 打印本帧闭环执行摘要
            f"  [闭环帧 {idx+1}/{len(report.steps)}] {clamp_str} | "  # 帧号与缩步标记
            f"左手腕单步: 请求 {row['left_raw_step_mm']:.2f}mm/{row['left_raw_rot_deg']:.2f}° -> "  # 原始请求步长
            f"实发 {row['left_clamped_step_mm']:.2f}mm/{row['left_clamped_rot_deg']:.2f}° | "  # 限幅后实发步长
            f"与无约束解偏差={diff_vs_unclamped_mm:.3f}mm | "  # 与无约束轨迹偏差(mm)
            f"相邻帧quat点积={dot_desc} | 左夹爪={row['left_gripper_deg']:.1f}°"  # 相邻点积与夹爪电机角
        )

    min_quat_dot = min(consecutive_dots) if consecutive_dots else 1.0  # 汇总全局最小相邻帧四元数点积（单步默认 1.0）

    safety_pass = bool(  # 判定闭环无中止、全部发包、无四元数反号且限幅/直通均符合契约
        not report.aborted  # 执行过程未被安全熔断中止
        and report.published_steps == len(step_actions_20d)  # 报告发布步数等于 K
        and len(pub_eef) == len(step_actions_20d)  # 模拟后端实际收包数等于 K
        and min_quat_dot >= -1e-12  # 所有相邻帧四元数点积非负（允许浮点微误差）
        and all(  # 逐帧检查左右双臂均满足直通精确性或限幅上界
            (  # 左臂断言分支
                (r["left_diff_vs_unclamped_mm"] < 1e-5)  # 未限幅时与无约束解偏差 < 1e-5 mm
                if not r["left_clamped"]  # 判断左臂是否触发限幅
                else (r["left_clamped_step_mm"] <= max_step_m * 1000.0 + 1e-6)  # 限幅后单步位移不超过上限(mm)
            )
            and (  # 右臂断言分支
                (r["right_diff_vs_unclamped_mm"] < 1e-5)  # 未限幅时与无约束解偏差 < 1e-5 mm
                if not r["right_clamped"]  # 判断右臂是否触发限幅
                else (r["right_clamped_step_mm"] <= max_step_m * 1000.0 + 1e-6)  # 限幅后单步位移不超过上限(mm)
            )
            for r in safety_rows  # 遍历全部闭环执行帧记录
        )
    )

    overall_pass = bool(  # 综合汇总 4 个阶段的全部校验判定
        all(v["pass"] for v in gripper_checks.values())  # Stage 1：双端夹爪映射全部通过
        and state_pass  # Stage 2：20D 状态编解码与不变性通过
        and all(r["pass"] for r in step_records)  # Stage 3：所有单步共轭验算通过
        and chunk_math_pass  # Stage 4a：块锚定连乘往返通过
        and safety_pass  # Stage 4b：闭环安全执行器验证通过
    )
    output_fn("\n" + "=" * 78)  # 打印总结区顶部分隔线
    output_fn(  # 输出最终总结状态、步数与反号防护点积
        f"  总结: {'ALL PASS' if overall_pass else 'FAILED'} | "  # 总体结论
        f"共验证 {len(step_records)} 步轨迹 | 最小相邻帧四元数点积={min_quat_dot:.4f} (反号扰动={inject_flip})"  # 关键指标
    )
    output_fn("=" * 78)  # 打印总结区底部分隔线

    return sanitize_finite_json(  # 清洗并校验返回字典内所有浮点值均为有限数
        {  # 构建结构化 4 阶段验算报告字典
            "overall_pass": overall_pass,  # 全局通过标志
            "initial_pose_label": pose_label,  # 选定的初姿来源标签
            "gripper_reference": reference,  # 激活的指尖参考点名称
            "stage1_gripper": gripper_checks,  # 第 1 阶段夹爪检查结果
            "stage2_state": {  # 第 2 阶段状态编码结果
                "mode": mode_key,  # 状态编码短模式名
                "state_format": state_format,  # 完整状态格式标识
                "state_20d": state_f32.astype(np.float64).tolist(),  # 转为 float64 列表后的 20D 状态
                "invariance_err": invariance_err,  # 刚体偏移不变性最大误差
                "f32_vs_f64_diff": f32_diff,  # float32 编码器与 float64 参考偏差
                "algebra_cancel_err": algebra_cancel_err,  # ego 转 umi 消元误差
                "pass": state_pass,  # 第 2 阶段是否通过
            },
            "stage3_steps": step_records,  # 第 3 阶段每步验算记录列表
            "stage4_chunk_and_safety": {  # 第 4 阶段块连乘与闭环安全结果
                "k_steps": len(step_actions_20d),  # 轨迹步数 K
                "inject_feedback_quat_flip": inject_flip,  # 是否注入隔帧四元数反号
                "chunk_compose_err": chunk_compose_err,  # 连乘相对直接锚定误差
                "chunk_roundtrip_err": chunk_roundtrip_err,  # 块分解往返误差
                "max_rollout_parity_mm": max_rollout_parity_mm,  # 双表示轨迹展开最大偏差(mm)
                "published_steps": int(report.published_steps),  # 闭环实际发布步数
                "clamped_steps": int(report.clamped_steps),  # 触发安全限幅的步数
                "min_quat_dot": min_quat_dot,  # 相邻帧四元数最小点积
                "rows": safety_rows,  # 逐帧闭环审计明细
                "pass": bool(chunk_math_pass and safety_pass),  # 第 4 阶段综合通过标志
            },
        }
    )


def main(argv: list[str] | None = None) -> int:  # 命令行入口函数，解析参数并执行会话
    parser = argparse.ArgumentParser(description="π0.5 ↔ AutoLife 310 多步交互式计算与真值比对探针")  # 创建参数解析器
    parser.add_argument(  # 添加运行预设选项
        "--preset",  # 预设模式参数名
        choices=PRESET_CHOICES,  # 限制为受支持的交互或预设模式
        default="interactive",  # 默认启动终端交互向导
        help="interactive 为终端多步交互模式；其余选项为自动喂入多步输入的预设验算",  # 帮助说明
    )
    parser.add_argument("--max-step-m", type=float, default=0.015, help="安全执行器单步手腕位移上限 (m，默认 0.015)")  # 位移上限参数(m)
    parser.add_argument("--max-rot-deg", type=float, default=5.0, help="安全执行器单步手腕旋转上限 (deg，默认 5.0)")  # 旋转上限参数(deg)
    parser.add_argument("--out-json", type=Path, default=None, help="可选：保存完整验算对比报告 JSON")  # 可选报告导出路径
    args = parser.parse_args(argv)  # 解析输入参数列表（缺省读 sys.argv）

    if args.preset == "interactive":  # 交互模式直接绑定标准输入
        input_fn: Callable[[str], str] = input  # 使用内置 input 函数
    else:  # 预设模式构造按序吐出脚本化答案的回调
        scripted = iter(_preset_scripted_inputs(args.preset))  # 创建预设输入迭代器

        def input_fn(prompt: str) -> str:  # 模拟用户输入并回显提示与所填值
            ans = next(scripted)  # 取出下一个预设答案
            print(f"{prompt}{ans}")  # 打印回显便于复查执行过程
            return ans  # 返回模拟输入字符串

    summary = run_interactive_session(  # 运行 4 阶段计算与闭环验算会话
        input_fn=input_fn,  # 注入交互或脚本化输入函数
        output_fn=print,  # 直接打印至标准输出
        max_step_m=args.max_step_m,  # 传入单步手腕位移上限(m)
        max_rot_deg=args.max_rot_deg,  # 传入单步手腕旋转上限(deg)
    )
    if args.out_json is not None:  # 若指定输出路径则持久化 JSON 报告
        args.out_json.parent.mkdir(parents=True, exist_ok=True)  # 自动创建父目录
        # 按禁止 NaN/Inf 的 UTF-8 美化 JSON 落盘
        args.out_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
        print(f"已导出 JSON 验算报告: {args.out_json}")  # 提示导出成功路径
    return 0 if summary["overall_pass"] else 1  # 全通过返回 0，否则返回非零退出码 1


__all__ = ["PRESET_CHOICES", "main", "run_interactive_session"]  # 声明本模块对外导出的公共符号

if __name__ == "__main__":  # 作为独立脚本直接执行时进入 main
    raise SystemExit(main())  # 以 main 返回值作为进程退出码
