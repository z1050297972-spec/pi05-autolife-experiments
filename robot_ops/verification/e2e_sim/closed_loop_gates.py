"""前置过渡、闭环追踪、URDF 速度限位与工作空间门禁评估，产出 Stage 4 & Stage 5 量化验收报告。"""

from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

import numpy as np

from embodiment_specs import ArmSide, VALID_ARM_SIDES, autolife_wrist_to_canonical
from gripper_mapping import DEFAULT_AUTOLIFE_GRIPPER_MAPPER
from inference.robot.state_encoder import encode_robot_observation_state_20d
from policy_contract import unpack_state_20d
from relative_pose import express_pose_in_reference
from robot_kinematics import Bimanual7DofArmIK, UrdfKinematics
from robot_safety import (
    REQUIRED_EEF_COMMAND_KEYS,
    RobotObservation,
    SafetyConfig,
)
from se3_math import make_se3, quat_xyzw_to_rotmat
from verification.e2e_sim.curve_builder import verify_quat_stream_continuity
from verification.e2e_sim.sim_clock import se3_error_tuple

__all__ = [  # 声明模块公开导出的评估函数列表
    "evaluate_closed_loop_reports",
    "record_boundary_errors",
    "evaluate_preroll_gate",  # 导出前置过渡段门禁评估函数
]


def evaluate_preroll_gate(  # 评估从实机初始姿态到 episode 0 起手位的前置过渡段
    *,  # 强制使用关键字参数防止传参错位
    n_prep: int,  # 前置过渡步数（<=0 表示禁用）
    init_pose_data: Mapping[str, Any] | None,  # 实机初始姿态参考数据（None 表示未提供）
    frame_states: Sequence[Mapping[str, Any]],  # 仿真逐帧关节与末端位姿状态序列
    T_B_E_ref: Mapping[ArmSide, Sequence[np.ndarray]],  # 任务段基座系下参考规范末端 E* 位姿序列
    g_ref: Mapping[ArmSide, Sequence[float]],  # 任务段归一化夹爪参考开合度序列
    valid_ref: str,  # 规范末端系 E* 参考定义标识
    preroll_aborted: bool,  # 前置过渡是否发生中止
    preroll_published: int,  # 前置过渡实际下发的命令步数
    preroll_clamped: int,  # 前置过渡中被安全限幅夹断的步数
) -> tuple[bool, dict[str, Any]]:  # 返回 (是否通过门禁, 过渡段报告字典)
    """校验前置过渡段起点（100% 实机关节一致）与终点（精确到达 ep0 起手位）。"""
    if n_prep <= 0 or init_pose_data is None:  # 未启用前置过渡或缺少初始姿态配置
        return True, {  # 视为通过并返回 SKIPPED 报告
            "enabled": False,  # 标记前置过渡未启用
            "status": "SKIPPED",  # 状态记为跳过
            "preroll_steps": 0,  # 过渡步数记为 0
        }

    # 计算第 0 帧双臂关节角与实机待命姿态的最大绝对偏差（度）
    f0_arm_err_deg = max(
        float(np.max(np.abs(np.degrees(frame_states[0][s]["q_rad"]) - init_pose_data["arm_rest_deg"][s])))  # 单臂 7 关节最大角度偏差（deg）
        for s in VALID_ARM_SIDES  # 遍历左臂与右臂
    )
    # 计算第 0 帧双臂归一化夹爪开合度与实机初始值最大偏差
    f0_grip_err = max(
        abs(float(frame_states[0][s]["gripper_01"]) - float(init_pose_data["initial_gripper_01"][s]))  # 单臂夹爪 [0,1] 绝对误差
        for s in VALID_ARM_SIDES  # 遍历左臂与右臂
    )
    if len(frame_states) > n_prep:  # 确保帧序列完整覆盖前置过渡终点帧（索引 n_prep）
        arr_fs = frame_states[n_prep]  # 取出到达 ep0 起手位时刻的仿真状态快照
        arr_pos_errs, arr_rot_errs, arr_g_errs = [], [], []  # 初始化双臂到达位置、旋转与夹爪误差列表
        for s in VALID_ARM_SIDES:  # 逐臂计算终点到达偏差
            T_e_arr = autolife_wrist_to_canonical(arr_fs[s]["T_wrist"], s, reference=valid_ref)  # 腕部法兰位姿转规范末端系 E*
            pe_a, re_a = se3_error_tuple(T_B_E_ref[s][0], T_e_arr)  # 计算相对 ep0 首帧参考位姿的 (mm, deg) 误差
            arr_pos_errs.append(pe_a)  # 追加到达位置误差（mm）
            arr_rot_errs.append(re_a)  # 追加到达旋转误差（deg）
            goal = DEFAULT_AUTOLIFE_GRIPPER_MAPPER.command_target_01(g_ref[s][0])
            arr_g_errs.append(abs(float(arr_fs[s]["gripper_01"]) - goal))
        arr_pos_mm = max(arr_pos_errs)  # 取双臂最大到达位置误差（mm）
        arr_rot_deg = max(arr_rot_errs)  # 取双臂最大到达旋转误差（deg）
        arr_grip_err = max(arr_g_errs)  # 取双臂最大到达夹爪误差
    else:  # 仿真提前中断导致未到达过渡终点
        arr_pos_mm = float("inf")  # 位置误差置无穷大以确保门禁失败
        arr_rot_deg = float("inf")  # 旋转误差置无穷大以确保门禁失败
        arr_grip_err = float("inf")  # 夹爪误差置无穷大以确保门禁失败

    # 综合断言过渡完整发布、零中止零夹断，且起止误差满足严格阈值
    preroll_ok = (
        not preroll_aborted  # 前置过渡未中止
        and preroll_published == n_prep  # 发布步数严格等于预期过渡步数
        and preroll_clamped == 0  # 未发生任何安全限幅夹断
        and f0_arm_err_deg < 1e-5  # 起点关节偏差小于 1e-5 度
        and f0_grip_err < 1e-6  # 起点夹爪偏差小于 1e-6
        and arr_pos_mm < 0.1  # 终点到达位置偏差小于 0.1 mm
        and arr_rot_deg < 0.05  # 终点到达姿态偏差小于 0.05 度
        and arr_grip_err < 1e-4  # 终点到达夹爪偏差小于 1e-4
    )
    return preroll_ok, {  # 返回门禁布尔结果与结构化量化报告
        "enabled": True,  # 标记前置过渡已启用
        "status": "PASS" if preroll_ok else "FAIL",  # 根据综合判定写入通过或失败
        "preroll_steps": n_prep,  # 预期过渡步数
        "published_steps": preroll_published,  # 实际发布步数
        "clamped_steps": preroll_clamped,  # 被夹断步数
        "frame0_arm_joint_max_err_deg": round(f0_arm_err_deg, 6),  # 第 0 帧关节最大偏差（deg）
        "frame0_gripper_max_err": round(f0_grip_err, 6),  # 第 0 帧夹爪最大偏差
        "arrival_at_ep0_max_pos_err_mm": round(arr_pos_mm, 6) if math.isfinite(arr_pos_mm) else None,  # 到达位置误差（mm），非有限值转 None
        "arrival_at_ep0_max_rot_err_deg": round(arr_rot_deg, 6) if math.isfinite(arr_rot_deg) else None,  # 到达姿态误差（deg），非有限值转 None
        "arrival_at_ep0_max_grip_err": round(arr_grip_err, 6) if math.isfinite(arr_grip_err) else None,  # 到达夹爪误差，非有限值转 None
    }


def record_boundary_errors(
    stats: Mapping[str, list[float]],
    observation: RobotObservation,
    index: int,
    *,
    reference: str,
    T_base_from_table: np.ndarray,
    states: np.ndarray,
    T_B_E_ref: Mapping[ArmSide, Sequence[np.ndarray]],
    initial_feedback: bool = False,
) -> None:
    """区分桌面系示范偏差、两手相对误差与基座系指令跟踪误差。"""
    measured = unpack_state_20d(encode_robot_observation_state_20d(
        observation, T_base_from_table=T_base_from_table, reference=reference,
    ))
    expected = unpack_state_20d(states[index])
    pos, rot = se3_error_tuple(
        express_pose_in_reference(expected["left"][0], expected["right"][0]),
        express_pose_in_reference(measured["left"][0], measured["right"][0]),
    )
    stats["chunk_boundary_inter_pos_mm"].append(pos)
    stats["chunk_boundary_inter_rot_deg"].append(rot)
    for side in VALID_ARM_SIDES:
        pos, rot = se3_error_tuple(expected[side][0], measured[side][0])
        stats[f"chunk_boundary_{side}_pos_mm"].append(pos)
        stats[f"chunk_boundary_{side}_rot_deg"].append(rot)
        wrist = make_se3(
            quat_xyzw_to_rotmat(getattr(observation, f"{side}_quat_xyzw")), getattr(observation, f"{side}_pos")
        )
        tool = autolife_wrist_to_canonical(wrist, side, reference=reference)
        pos, rot = se3_error_tuple(T_B_E_ref[side][index], tool)
        stats["chunk_boundary_base_pos_mm"].append(pos)
        stats["chunk_boundary_base_rot_deg"].append(rot)
    gm = DEFAULT_AUTOLIFE_GRIPPER_MAPPER
    errors = []
    for side in VALID_ARM_SIDES:
        opening = gm.opening_m_to_01(expected[side][1], clip=True)
        if not initial_feedback:
            opening = gm.command_target_01(opening)
        errors.append(abs(measured[side][1] - gm.gripper_01_to_opening_m(opening)))
    stats["chunk_boundary_grip_errs"].append(max(errors))


def evaluate_closed_loop_reports(
    *,
    ik_solver: Bimanual7DofArmIK,
    urdf: UrdfKinematics,
    controller_mode: str,
    cfg_s5: SafetyConfig,  # Stage 5 安全配置（含工作空间盒、控制模式与步长阈值）
    valid_ref: str,  # 规范末端系 E* 参考定义标识
    hz_val: float,  # 控制循环频率（Hz），用于由步长换算速度
    nk: np.ndarray,  # 当前颈部关节角数组（deg）
    shift_m: np.ndarray,  # 起点就绪偏移向量（m）
    merged_extra_deg: Mapping[str, float],  # 合并后的附加身体关节角度字典（deg）
    init_pose_data: Mapping[str, Any] | None,  # 实机初始姿态数据（None 表示未启用）
    init_pose_fk_errs: tuple[float | None, float | None, float | None, float | None],  # 实机初始姿态手部与头部 FK 误差四元组
    t_bc_parity_max: float,  # 独立头显相机正运动学 T_{B<-C} 一致性最大偏差
    fk_parity_max_m: float,  # IK 求解器 FK 与 Stage 2.1 参考的最大位置偏差（m）
    n_prep: int,  # 前置过渡步数
    n_frames: int,  # 任务段总帧数
    n_chunks: int,  # 任务段切分的 action chunk 数量
    T_base_from_table: np.ndarray,
    states: np.ndarray,  # 数据集桌面系 20D 双爪状态数组
    T_B_E_ref: Mapping[ArmSide, Sequence[np.ndarray]],  # 任务段基座系参考规范末端 E* 位姿序列
    g_ref: Mapping[ArmSide, Sequence[float]],  # 任务段参考夹爪归一化开合序列
    full_T_E_ref: Mapping[ArmSide, Sequence[np.ndarray]],  # 含前置过渡的全序列参考规范末端位姿
    full_g_ref: Mapping[ArmSide, Sequence[float]],  # 含前置过渡的全序列参考夹爪开合度
    frame_states: Sequence[Mapping[str, Any]],  # 仿真逐帧实际执行状态序列
    pub_eef: Sequence[Mapping[str, Any]],  # 后端记录的已发布 EEF 命令序列
    pub_grip: Sequence[Mapping[str, Any]],  # 后端记录的已发布夹爪命令序列
    exec_stats: Mapping[str, Any],  # 安全执行器统计字典（发布/拒绝/夹断/中止/急停）
    flip_stress_ok: bool,  # 四元数反馈翻转压测是否通过
    flip_stress_report: Mapping[str, Any],  # 四元数反馈翻转压测详细报告
    wall_ns_now: int,  # 终帧重编码构造观测所用的单调/墙钟纳秒时间戳
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:  # 返回 (stage_4_report, stage_5_report, trace_metrics)
    """汇总全序列闭环追踪误差、URDF 速度限位、工作空间盒与终帧重编码，产出 Stage 4 & 5 报告。"""
    n_trans = n_frames - 1  # 任务段相邻帧状态转移步数
    n_total_frames = n_prep + n_frames  # 含前置过渡的总帧数
    n_total_trans = n_prep + n_trans  # 含前置过渡的总转移命令步数

    # 第 0 帧是原始初态，包括旧的全开预设。其后每帧才对应实际发出的命令。
    gm = DEFAULT_AUTOLIFE_GRIPPER_MAPPER
    command_ref = {
        side: [seq[0], *(gm.command_target_01(g) for g in seq[1:])]
        for side, seq in full_g_ref.items()
    }
    saturation_mm = [
        abs(a - b) * gm.span_m * 1000.0
        for s in VALID_ARM_SIDES for a, b in zip(full_g_ref[s][1:], command_ref[s][1:])
    ]

    e2e_tip_pos_err_mm: dict[ArmSide, list[float]] = {"left": [], "right": []}  # 双臂规范末端 E* 闭环位置误差序列（mm）
    e2e_tip_rot_err_deg: dict[ArmSide, list[float]] = {"left": [], "right": []}  # 双臂规范末端 E* 闭环姿态误差序列（deg）
    e2e_grip_err: dict[ArmSide, list[float]] = {"left": [], "right": []}  # 双臂夹爪归一化开合闭环误差序列
    ik_pos_err_mm: dict[ArmSide, list[float]] = {"left": [], "right": []}  # 双臂 7-DOF IK 收敛位置残差（mm）
    ik_rot_err_deg: dict[ArmSide, list[float]] = {"left": [], "right": []}  # 双臂 7-DOF IK 收敛姿态残差（deg）
    ik_max_dq_deg: dict[ArmSide, list[float]] = {"left": [], "right": []}  # 双臂单步最大关节变化角（deg）
    ik_min_margin_deg: dict[ArmSide, list[float]] = {"left": [], "right": []}  # 双臂关节距限位最小余量（deg）
    wrist_xyz_all: dict[ArmSide, list[np.ndarray]] = {"left": [], "right": []}  # 双臂腕部法兰基座系 xyz 轨迹（m）
    motor_deg_all: dict[ArmSide, list[float]] = {"left": [], "right": []}  # 双臂夹爪电机角度轨迹（deg）
    urdf_grip_deg_all: dict[ArmSide, list[float]] = {"left": [], "right": []}  # 双臂 URDF 主夹爪关节角度轨迹（deg）
    arm_lims = {s: ik_solver.arm_velocity_limits_rad_s(s) for s in VALID_ARM_SIDES}
    urdf_lims = {
        s: np.array([urdf.joints_by_name[name].velocity_limit for name in ik_solver.arm_joint_names(s)])
        for s in VALID_ARM_SIDES
    }
    urdf_arm_vel_ok = True
    arm_vel_ratio_max: dict[ArmSide, float] = {"left": 0.0, "right": 0.0}
    arm_vel_exceed_count: dict[ArmSide, int] = {"left": 0, "right": 0}  # 双臂关节速度超限帧数统计
    grip_vel_max_rad_s: dict[ArmSide, float] = {"left": 0.0, "right": 0.0}  # 双臂夹爪最大角速度（rad/s）
    grip_vel_exceed_count: dict[ArmSide, int] = {"left": 0, "right": 0}  # 双臂夹爪速度超限帧数统计
    ws_min = np.asarray(cfg_s5.ws_min_m, dtype=np.float64)  # Stage 5 默认工作空间盒下界（m）
    ws_max = np.asarray(cfg_s5.ws_max_m, dtype=np.float64)  # Stage 5 默认工作空间盒上界（m）

    for idx_f, fs in enumerate(frame_states):  # 逐帧统计跟踪误差、IK 指标与关节速度
        if idx_f >= n_total_frames:  # 防止异常多帧越界访问参考轨迹
            break  # 达到期望总帧数后提前终止循环
        for side in VALID_ARM_SIDES:  # 分别处理左臂与右臂状态
            sd = fs[side]  # 取出当前帧该臂侧状态字典
            T_w = sd["T_wrist"]  # 基座系下实际腕部法兰 4x4 位姿
            T_e_ach = autolife_wrist_to_canonical(T_w, side, reference=valid_ref)  # 将实际腕部位姿转换至规范末端系 E*
            pe, re = se3_error_tuple(full_T_E_ref[side][idx_f], T_e_ach)  # 计算相对全序列参考的 (mm, deg) 误差
            e2e_tip_pos_err_mm[side].append(pe)  # 记录末端位置跟踪误差（mm）
            e2e_tip_rot_err_deg[side].append(re)  # 记录末端姿态跟踪误差（deg）
            e2e_grip_err[side].append(abs(float(sd["gripper_01"]) - command_ref[side][idx_f]))
            ik_pos_err_mm[side].append(float(sd["pos_err_mm"]))  # 记录 IK 求解位置残差（mm）
            ik_rot_err_deg[side].append(float(sd["rot_err_deg"]))  # 记录 IK 求解姿态残差（deg）
            ik_max_dq_deg[side].append(float(sd["max_joint_step_deg"]))  # 记录单步最大关节增量（deg）
            ik_min_margin_deg[side].append(float(sd["min_limit_margin_deg"]))  # 记录距关节软硬限位最小余量（deg）
            wrist_xyz_all[side].append(T_w[:3, 3].copy())  # 拷贝保存腕部位置向量用于工作空间盒检查
            motor_deg_all[side].append(float(sd["motor_deg"]))  # 记录夹爪电机角度（deg）
            urdf_grip_deg_all[side].append(float(sd["urdf_gripper_deg"]))  # 记录 URDF 主夹爪关节角（deg）

            if idx_f > 0:  # 第 2 帧起利用相邻帧差分与控制频率估算速度
                arm_vels = np.asarray(sd["joint_step_rad"], dtype=np.float64) * hz_val  # 7 关节角步长乘控制频率得到角速度（rad/s）
                if np.any(arm_vels > urdf_lims[side] + 1e-9):
                    urdf_arm_vel_ok = False
                arm_vel_ratio_max[side] = max(arm_vel_ratio_max[side], float(np.max(arm_vels / arm_lims[side])))
                if np.any(arm_vels > arm_lims[side] + 1e-9):
                    arm_vel_exceed_count[side] += 1  # 累加机械臂超速帧数

                prev_g_deg = float(frame_states[idx_f - 1][side]["urdf_gripper_deg"])  # 读取上一帧 URDF 主夹爪角度（deg）
                g_vel_rad_s = abs(math.radians(float(sd["urdf_gripper_deg"]) - prev_g_deg)) * hz_val  # 换算夹爪角速度（rad/s）
                grip_vel_max_rad_s[side] = max(grip_vel_max_rad_s[side], g_vel_rad_s)  # 更新夹爪峰值角速度
                if g_vel_rad_s > ik_solver.gripper_velocity_limit_rad_s(side) + 1e-9:  # 留 1e-9 浮点容差比对夹爪速度上限
                    grip_vel_exceed_count[side] += 1  # 累加夹爪超速帧数

    preroll_ok, preroll_report = evaluate_preroll_gate(  # 调用前置过渡段门禁评估函数
        n_prep=n_prep,  # 传入过渡步数
        init_pose_data=init_pose_data,  # 传入实机初始姿态数据
        frame_states=frame_states,  # 传入全序列仿真状态
        T_B_E_ref=T_B_E_ref,  # 传入任务段参考末端位姿
        g_ref=g_ref,  # 传入任务段参考夹爪值
        valid_ref=valid_ref,  # 传入规范末端参考定义
        preroll_aborted=bool(exec_stats["preroll_aborted"]),  # 传入过渡段中止标记
        preroll_published=int(exec_stats["preroll_published"]),  # 传入过渡段已发布步数
        preroll_clamped=int(exec_stats["preroll_clamped"]),  # 传入过渡段夹断步数
    )

    # 校验后端记录的 EEF/夹爪命令数与仿真总帧数严格一致
    backend_cmd_counts_ok = (
        len(pub_eef) == n_total_trans and len(pub_grip) == n_total_trans and len(frame_states) == n_total_frames  # 断言发布步数等于转移数且帧数完整
    )
    command_ranges = {}
    for side in VALID_ARM_SIDES:
        key = f"{side}_gripper_target_joints_position"
        sent = [float(payload[key][0]) for payload in pub_grip if key in payload]
        command_ranges[side] = [min(sent), max(sent)] if sent else None
    backend_grip_cmd_max_err = 0.0  # 初始化后端夹爪命令反算最大误差
    if backend_cmd_counts_ok:  # 仅在命令数量完整时逐帧核对夹爪下发值
        for k in range(n_total_trans):  # 遍历每一步夹爪控制命令
            for side in VALID_ARM_SIDES:  # 核对左爪与右爪下发字段
                gk = f"{side}_gripper_target_joints_position"  # 构造后端夹爪目标关节位置键名
                if gk not in pub_grip[k]:  # 缺失必填夹爪键名则判为不完整
                    backend_cmd_counts_ok = False  # 置命令完整性失败
                    break  # 终止当前步臂侧检查
                g_cmd_01 = DEFAULT_AUTOLIFE_GRIPPER_MAPPER.motor_deg_to_01(
                    float(pub_grip[k][gk][0]), encoder_overshoot_tol_deg=0.0
                )
                backend_grip_cmd_max_err = max(backend_grip_cmd_max_err, abs(g_cmd_01 - command_ref[side][k + 1]))

    quat_cont = verify_quat_stream_continuity(pub_eef, expected_commands=n_total_trans)  # 校验已发布 EEF 四元数流完整性与连续性
    # 校验每条 EEF 下发载荷严格包含必填的 4 个字段键
    payload_keys_ok = (len(pub_eef) == n_total_trans) and all(
        set(c.keys()) == set(REQUIRED_EEF_COMMAND_KEYS) for c in pub_eef  # 精确比对键集合防止多键或漏键
    )

    ws_stats: dict[str, Any] = {}  # 初始化各臂工作空间边界统计字典
    ws_all_ok = len(frame_states) == n_total_frames  # 要求帧数完整才允许工作空间门禁通过
    for side in VALID_ARM_SIDES:  # 逐臂统计腕部法兰位置范围与盒内占比
        arr = np.vstack(wrist_xyz_all[side]) if wrist_xyz_all[side] else np.zeros((0, 3), dtype=np.float64)  # 堆叠为 (N,3) 数组并兼容空序列
        # 判断每帧腕部坐标是否均落在 Stage 5 默认工作空间盒内（含 1e-9 容差）
        in_box = (
            np.all((arr >= ws_min - 1e-9) & (arr <= ws_max + 1e-9), axis=1)  # 三轴同时满足上下界约束
            if len(arr) > 0  # 非空时逐行判定
            else np.array([], dtype=bool)  # 空序列返回空布尔数组
        )
        in_cnt = int(np.sum(in_box))  # 统计盒内合规帧总数
        frac = float(in_cnt / len(arr)) if len(arr) > 0 else 0.0  # 计算盒内帧占比（空序列置 0）
        ws_all_ok = ws_all_ok and (len(arr) == n_total_frames and in_cnt == len(arr))  # 要求双臂全部帧均在工作空间盒内
        ws_stats[side] = {  # 记录当前臂侧的 xyz 极值与合规统计
            "x_m": [round(float(arr[:, 0].min()), 4), round(float(arr[:, 0].max()), 4)] if len(arr) else [0.0, 0.0],  # X 轴范围（m）
            "y_m": [round(float(arr[:, 1].min()), 4), round(float(arr[:, 1].max()), 4)] if len(arr) else [0.0, 0.0],  # Y 轴范围（m）
            "z_m": [round(float(arr[:, 2].min()), 4), round(float(arr[:, 2].max()), 4)] if len(arr) else [0.0, 0.0],  # Z 轴范围（m）
            "within_stage5_default_ws_count": in_cnt,  # 处于默认工作空间盒内的帧数
            "total_frames": int(len(arr)),  # 该臂记录的总帧数
            "within_stage5_default_ws_fraction": round(frac, 6),  # 盒内帧占比（保留 6 位小数）
        }

    boundaries = {key: list(values) for key, values in exec_stats.items() if key.startswith("chunk_boundary_")}
    aborted_chunks = int(exec_stats["aborted_chunks"])  # 提取执行期间被中止的 chunk 数
    estop_seen = bool(exec_stats["estop_seen"])  # 提取是否触发急停标志
    full_frames_ok = len(frame_states) == n_total_frames  # 校验实际仿真帧数是否等于预期总帧数

    final_frame_verified = False  # 终帧重编码闭环校验默认未完成
    if full_frames_ok and aborted_chunks == 0 and not estop_seen:  # 仅在全帧无中止无急停时校验终帧重编码
        fs_end = frame_states[-1]  # 取出最后一帧的实际仿真状态
        obs_end = RobotObservation(  # 将终帧腕部位姿、夹爪与颈角封装为标准观测对象
            ts_ns=wall_ns_now,  # 填入纳秒时间戳
            left_pos=fs_end["left"]["T_wrist"][:3, 3].copy(),  # 左腕基座系位置（m）
            left_quat_xyzw=fs_end["left"]["quat_xyzw"].copy(),  # 左腕基座系 xyzw 四元数
            right_pos=fs_end["right"]["T_wrist"][:3, 3].copy(),  # 右腕基座系位置（m）
            right_quat_xyzw=fs_end["right"]["quat_xyzw"].copy(),  # 右腕基座系 xyzw 四元数
            left_gripper_01=float(fs_end["left"]["gripper_01"]),  # 左爪归一化开合度 [0,1]
            right_gripper_01=float(fs_end["right"]["gripper_01"]),  # 右爪归一化开合度 [0,1]
            neck_deg=nk.copy(),  # 当前颈部关节角（deg）
        )
        record_boundary_errors(
            boundaries, obs_end, -1,
            T_base_from_table=T_base_from_table, reference=valid_ref, states=states, T_B_E_ref=T_B_E_ref,
        )
        final_frame_verified = True  # 标记终帧重编码闭环校验已完成

    # 确认全部 n_chunks 个起点边界加终帧共 n_chunks+1 个边界均已验证且全帧在工作空间内
    all_boundaries_checked = (
        len(boundaries["chunk_boundary_inter_pos_mm"]) == n_chunks + 1  # 校验边界数量含终帧
        and final_frame_verified  # 终帧已完成重编码校验
        and full_frames_ok  # 仿真帧数完整
        and ws_all_ok  # 全帧位于工作空间盒内
    )
    s4_base_pos = max(boundaries["chunk_boundary_base_pos_mm"], default=float("inf"))  # 基座系最大位置误差（空列表记无穷大）
    s4_base_rot = max(boundaries["chunk_boundary_base_rot_deg"], default=float("inf"))  # 基座系最大姿态误差（deg）
    s4_inter_pos = max(boundaries["chunk_boundary_inter_pos_mm"], default=float("inf"))  # 双臂相对最大位置误差（mm）
    s4_inter_rot = max(boundaries["chunk_boundary_inter_rot_deg"], default=float("inf"))  # 双臂相对最大姿态误差（deg）
    s4_grip_err = max(boundaries["chunk_boundary_grip_errs"], default=float("inf"))  # 边界夹爪最大绝对误差

    # 解包实机初始姿态手部与头部 FK 误差四元组
    init_pose_fk_err_mm, init_pose_fk_rot_err_deg, init_pose_head_fk_err_mm, init_pose_head_fk_rot_err_deg = (
        init_pose_fk_errs  # 依次为手部位置/旋转误差与头部位置/旋转误差
    )
    # 若启用实机初始姿态，要求手部与头部 FK 误差均低于 0.1 mm / 0.05 deg
    init_pose_ok = init_pose_fk_err_mm is None or (
        init_pose_fk_err_mm < 0.1  # 初始姿态手部 FK 位置误差 < 0.1 mm
        and init_pose_fk_rot_err_deg is not None  # 手部旋转误差须有效
        and init_pose_fk_rot_err_deg < 0.05  # 初始姿态手部 FK 旋转误差 < 0.05 deg
        and init_pose_head_fk_err_mm is not None  # 头部位置误差须有效
        and init_pose_head_fk_err_mm < 0.1  # 初始姿态头部 FK 位置误差 < 0.1 mm
        and init_pose_head_fk_rot_err_deg is not None  # 头部旋转误差须有效
        and init_pose_head_fk_rot_err_deg < 0.05  # 初始姿态头部 FK 旋转误差 < 0.05 deg
    )
    # 综合判定 Stage 4 几何一致性、往返重编码与全边界闭环误差是否达标
    s4_ok = (
        init_pose_ok  # 实机初始姿态 FK 校验通过
        and preroll_ok  # 前置过渡门禁通过
        and t_bc_parity_max < 1e-12  # 独立头部相机 FK 一致性达到机器精度
        and all_boundaries_checked  # 全部 chunk 边界及终帧完成校验
        and s4_inter_pos < 0.5  # 双臂相对位置最大误差 < 0.5 mm
        and s4_inter_rot < 0.05  # 双臂相对姿态最大误差 < 0.05 deg
        and s4_base_pos < 0.5  # 基座系位置最大误差 < 0.5 mm
        and s4_base_rot < 0.05  # 基座系姿态最大误差 < 0.05 deg
        and s4_grip_err < 1e-4  # 夹爪最大绝对偏差 < 1e-4
    )
    stage_4_report: dict[str, Any] = {  # 组装 Stage 4 量化验收报告字典
        "status": "PASS" if s4_ok else "FAIL",  # Stage 4 总体通过或失败状态
        "init_pose_json": None if init_pose_data is None else init_pose_data["path"],  # 使用的初始姿态 JSON 路径
        "init_pose_live_fk_max_err_mm": None if init_pose_fk_err_mm is None else round(init_pose_fk_err_mm, 6),  # 初始手部 FK 位置误差（mm）
        "init_pose_live_fk_max_rot_err_deg": (  # 初始手部 FK 姿态误差（deg）
            None if init_pose_fk_rot_err_deg is None else round(init_pose_fk_rot_err_deg, 6)  # 保留 6 位小数或置 None
        ),
        "init_pose_live_head_fk_max_err_mm": (  # 初始头部 FK 位置误差（mm）
            None if init_pose_head_fk_err_mm is None else round(init_pose_head_fk_err_mm, 6)  # 保留 6 位小数或置 None
        ),
        "init_pose_live_head_fk_max_rot_err_deg": (  # 初始头部 FK 姿态误差（deg）
            None if init_pose_head_fk_rot_err_deg is None else round(init_pose_head_fk_rot_err_deg, 6)  # 保留 6 位小数或置 None
        ),
        "preroll_from_init_pose": preroll_report,  # 内嵌前置过渡段门禁报告
        "extra_body_joints_deg": {k: round(float(v), 3) for k, v in merged_extra_deg.items()},  # 附加身体关节角（deg）
        "neck_deg": [round(float(x), 3) for x in nk],  # 颈部关节角列表（deg）
        "start_ready_offset_m": [round(float(x), 4) for x in shift_m],  # 起点就绪平移偏移（m）
        "independent_head_cam_fk_parity_max_abs": t_bc_parity_max,  # 独立头部相机 FK 最大绝对偏差
        "T_base_from_table": T_base_from_table.tolist(),
        "table_pose_error": {
            side: {
                "initial_pos_mm": next(iter(boundaries[f"chunk_boundary_{side}_pos_mm"]), None),
                "initial_rot_deg": next(iter(boundaries[f"chunk_boundary_{side}_rot_deg"]), None),
                "max_pos_mm": max(boundaries[f"chunk_boundary_{side}_pos_mm"], default=None),
                "max_rot_deg": max(boundaries[f"chunk_boundary_{side}_rot_deg"], default=None),
            } for side in VALID_ARM_SIDES
        },
        "initial_inter_hand_pos_gap_mm": next(iter(boundaries["chunk_boundary_inter_pos_mm"]), None),
        "initial_inter_hand_rot_gap_deg": next(iter(boundaries["chunk_boundary_inter_rot_deg"]), None),
        "chunk_boundaries_expected": n_chunks + 1,  # 期望校验边界总数（含终帧）
        "chunk_boundaries_verified": len(boundaries["chunk_boundary_inter_pos_mm"]),  # 实际完成校验边界数
        "final_frame_verified": final_frame_verified,  # 终帧是否已完成重编码验证
        "closed_loop_base_frame_max_pos_err_mm": round(s4_base_pos, 6) if math.isfinite(s4_base_pos) else None,  # 基座系闭环最大位置误差（mm）
        "closed_loop_base_frame_max_rot_err_deg": round(s4_base_rot, 6) if math.isfinite(s4_base_rot) else None,  # 基座系闭环最大姿态误差（deg）
        "closed_loop_inter_arm_max_pos_err_mm": round(s4_inter_pos, 6) if math.isfinite(s4_inter_pos) else None,  # 双臂相对闭环最大位置误差（mm）
        "closed_loop_inter_arm_max_rot_err_deg": round(s4_inter_rot, 6) if math.isfinite(s4_inter_rot) else None,  # 双臂相对闭环最大姿态误差（deg）
        "closed_loop_gripper_max_abs_diff": round(s4_grip_err, 6) if math.isfinite(s4_grip_err) else None,  # 边界夹爪最大绝对偏差
        "wrist_workspace_bounds": ws_stats,  # 双臂腕部工作空间范围与盒内占比统计
    }

    urdf_vel_ok = urdf_arm_vel_ok and not any(grip_vel_exceed_count.values())
    effective_vel_ok = urdf_vel_ok and not any(arm_vel_exceed_count.values())
    # 判定 7-DOF IK 精度、FK 一致性、速度限位、单步跳变与关节余量全部达标
    ik_ok = (
        full_frames_ok  # 仿真帧数完整
        and fk_parity_max_m < 1e-12  # IK FK 与 Stage 2.1 一致性达机器精度
        and effective_vel_ok
        and max(max(ik_pos_err_mm["left"]), max(ik_pos_err_mm["right"])) < 0.5  # 双臂 IK 位置残差 < 0.5 mm
        and max(max(ik_rot_err_deg["left"]), max(ik_rot_err_deg["right"])) < 0.1  # 双臂 IK 姿态残差 < 0.1 deg
        and max(max(ik_max_dq_deg["left"]), max(ik_max_dq_deg["right"])) < cfg_s5.max_measured_joint_step_deg  # 单步关节跳变低于实测安全上限
        and min(min(ik_min_margin_deg["left"]), min(ik_min_margin_deg["right"])) > 0.5  # 距关节限位余量大于 0.5 deg
    )
    # 判定规范末端系 E* 全序列闭环追踪误差达标
    e2e_track_ok = (
        full_frames_ok  # 仿真帧数完整
        and max(max(e2e_tip_pos_err_mm["left"]), max(e2e_tip_pos_err_mm["right"])) < 0.5  # 末端位置跟踪误差 < 0.5 mm
        and max(max(e2e_tip_rot_err_deg["left"]), max(e2e_tip_rot_err_deg["right"])) < 0.1  # 末端姿态跟踪误差 < 0.1 deg
        and max(max(e2e_grip_err["left"]), max(e2e_grip_err["right"])) < 1e-4  # 夹爪开合跟踪误差 < 1e-4
    )
    # 汇总 Stage 5 安全执行、命令完整性、连续性、压测、工作空间与运动学全部门禁
    s5_ok = (
        preroll_ok  # 前置过渡门禁通过
        and int(exec_stats["total_executed"]) == n_total_trans  # 执行步数等于总转移数
        and int(exec_stats["total_published"]) == n_total_trans  # 发布步数等于总转移数
        and backend_cmd_counts_ok  # 后端记录命令数完整且含夹爪键
        and backend_grip_cmd_max_err < 1e-4  # 后端夹爪下发反映射误差 < 1e-4
        and int(exec_stats["total_rejected"]) == 0  # 零拒绝步数
        and int(exec_stats["total_clamped"]) == 0  # 零夹断步数
        and int(exec_stats["total_partial"]) == 0  # 零部分发布步数
        and aborted_chunks == 0  # 零中止 chunk
        and not estop_seen  # 未触发急停
        and payload_keys_ok  # 所有 EEF 下发载荷严格包含 4 个必填键
        and quat_cont["status"] == "PASS"  # 四元数下发流零符号翻转
        and flip_stress_ok  # 四元数反馈翻转压测通过
        and ws_all_ok  # 全序列位于工作空间盒内
        and ik_ok  # 7-DOF IK 与速度限位通过
        and e2e_track_ok  # 规范末端系 E* 闭环追踪通过
    )
    stage_5_report: dict[str, Any] = {  # 组装 Stage 5 安全执行与运动学验收报告字典
        "status": "PASS" if s5_ok else "FAIL",  # Stage 5 总体状态
        "execution_mode": cfg_s5.mode.value,  # 安全执行器运行模式字符串
        "controller_mode": controller_mode,
        "active_arms": list(cfg_s5.active_arms),  # 启用的手臂列表
        "control_hz": hz_val,  # 控制循环频率（Hz）
        "safety_config_default_ws_min_m": list(cfg_s5.ws_min_m),  # 默认工作空间盒下界（m）
        "safety_config_default_ws_max_m": list(cfg_s5.ws_max_m),  # 默认工作空间盒上界（m）
        "runtime_kinematic_fuses_enabled": bool(cfg_s5.enable_runtime_kinematic_fuses),  # 是否启用运行时运动学熔断
        "preroll_steps": n_prep,  # 前置过渡步数
        "task_transitions": n_trans,  # 任务段转移步数
        "requested_transitions": n_total_trans,  # 总请求转移步数
        "executed_steps": int(exec_stats["total_executed"]),  # 实际执行步数
        "published_steps": int(exec_stats["total_published"]),  # 实际发布步数
        "backend_eef_commands_recorded": len(pub_eef),  # 后端记录的 EEF 命令数
        "backend_gripper_commands_recorded": len(pub_grip),  # 后端记录的夹爪命令数
        "backend_gripper_cmd_max_err_01": round(backend_grip_cmd_max_err, 6),  # 后端夹爪下发最大误差
        "gripper_command_saturation_max_mm": round(max(saturation_mm, default=0.0), 6),
        "gripper_command_saturated_targets": sum(delta > 1e-6 for delta in saturation_mm),
        "gripper_command_range_deg": command_ranges,
        "clamped_steps": int(exec_stats["total_clamped"]),  # 被安全限幅夹断步数
        "rejected_steps": int(exec_stats["total_rejected"]),  # 被安全策略拒绝步数
        "partial_publish_steps": int(exec_stats["total_partial"]),  # 双臂部分发布异常步数
        "aborted_chunks": aborted_chunks,  # 中止的 chunk 数
        "estop_triggered": estop_seen,  # 是否触发急停
        "estop_reason": exec_stats["estop_reason"],  # 急停触发原因文本
        "eef_payload_4keys_all_valid": payload_keys_ok,  # EEF 4 键载荷校验标志
        "quaternion_continuity": quat_cont,  # 四元数流连续性统计报告
        "quat_feedback_flip_stress_test": dict(flip_stress_report),  # 四元数反馈翻转压测报告副本
        "ik_7dof_kinematics": {  # 7-DOF 运动学与 URDF 速度限位汇总子报告
            "status": "PASS" if ik_ok else "FAIL",  # IK 子报告状态
            "fk_parity_vs_stage21_max_abs_m": fk_parity_max_m,  # 与 Stage 2.1 FK 的最大位置差（m）
            "urdf_velocity_limits_ok": urdf_vel_ok,  # URDF 速度限位通过标志
            "effective_velocity_limits_ok": effective_vel_ok,
            **{  # 展开左右臂各自 IK 与速度统计字典
                side: {  # 当前臂侧运动学统计
                    "max_pos_err_mm": round(max(ik_pos_err_mm[side]), 6),  # IK 最大位置残差（mm）
                    "max_rot_err_deg": round(max(ik_rot_err_deg[side]), 6),  # IK 最大姿态残差（deg）
                    "max_joint_step_deg": round(max(ik_max_dq_deg[side]), 4),  # 单步最大关节变化角（deg）
                    "min_limit_margin_deg": round(min(ik_min_margin_deg[side]), 3),  # 最小关节限位余量（deg）
                    "arm_vel_max_limit_ratio": round(arm_vel_ratio_max[side], 4),  # 机械臂最大速度占上限比值
                    "arm_vel_exceed_count": arm_vel_exceed_count[side],  # 机械臂超速帧数
                    "arm_velocity_limits_deg_s": np.degrees(arm_lims[side]).round(6).tolist(),
                    "gripper_vel_max_rad_s": round(grip_vel_max_rad_s[side], 4),  # 夹爪峰值角速度（rad/s）
                    "gripper_vel_limit_rad_s": round(ik_solver.gripper_velocity_limit_rad_s(side), 4),  # URDF 夹爪速度上限（rad/s）
                    "gripper_vel_exceed_count": grip_vel_exceed_count[side],  # 夹爪超速帧数
                }
                for side in VALID_ARM_SIDES  # 遍历左臂与右臂
            },
        },
        "closed_loop_e_star_tracking": {  # 规范末端系 E* 全序列闭环追踪子报告
            "status": "PASS" if e2e_track_ok else "FAIL",  # E* 追踪子报告状态
            "left_max_pos_err_mm": round(max(e2e_tip_pos_err_mm["left"]), 6),  # 左臂末端最大位置误差（mm）
            "left_max_rot_err_deg": round(max(e2e_tip_rot_err_deg["left"]), 6),  # 左臂末端最大姿态误差（deg）
            "right_max_pos_err_mm": round(max(e2e_tip_pos_err_mm["right"]), 6),  # 右臂末端最大位置误差（mm）
            "right_max_rot_err_deg": round(max(e2e_tip_rot_err_deg["right"]), 6),  # 右臂末端最大姿态误差（deg）
            "max_gripper_abs_diff": round(max(max(e2e_grip_err["left"]), max(e2e_grip_err["right"])), 6),  # 双臂夹爪最大绝对误差
        },
        "gripper_motor_range_deg": {  # 夹爪电机角度全序列运动范围（deg）
            "left": [round(min(motor_deg_all["left"]), 2), round(max(motor_deg_all["left"]), 2)],  # 左爪电机角范围
            "right": [round(min(motor_deg_all["right"]), 2), round(max(motor_deg_all["right"]), 2)],  # 右爪电机角范围
        },
        "gripper_urdf_master_range_deg": {  # URDF 主夹爪关节全序列运动范围（deg）
            "left": [round(min(urdf_grip_deg_all["left"]), 2), round(max(urdf_grip_deg_all["left"]), 2)],  # 左主夹爪关节范围
            "right": [round(min(urdf_grip_deg_all["right"]), 2), round(max(urdf_grip_deg_all["right"]), 2)],  # 右主夹爪关节范围
        },
    }

    trace_metrics = {  # 打包供可视化/SVG 报告复用的过程曲线统计量
        "ws_min_m": ws_min,  # 工作空间盒下界数组（m）
        "ws_max_m": ws_max,  # 工作空间盒上界数组（m）
        "ik_pos_err_mm": ik_pos_err_mm,  # 双臂逐帧 IK 位置残差序列（mm）
        "ik_max_dq_deg": ik_max_dq_deg,  # 双臂逐帧最大关节步长序列（deg）
        "motor_deg_all": motor_deg_all,  # 双臂逐帧夹爪电机角序列（deg）
        "urdf_grip_deg_all": urdf_grip_deg_all,  # 双臂逐帧 URDF 主夹爪角序列（deg）
        "quat_continuity": quat_cont,  # 四元数连续性报告
    }
    return stage_4_report, stage_5_report, trace_metrics  # 返回 Stage 4 报告、Stage 5 报告与过程指标
