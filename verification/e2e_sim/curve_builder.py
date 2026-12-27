"""四组对照曲线（未处理/处理后 UMI+Ego vs AutoLife）量化构造与四元数流连续性统计。"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np

from embodiment_specs import ArmSide, VALID_ARM_SIDES, autolife_wrist_to_canonical
from gripper_mapping import DEFAULT_AUTOLIFE_MAX_OPEN_M
from policy_contract import unpack_bimanual_action_20d, unpack_state_20d
from relative_pose import compute_local_delta_se3
from se3_math import invert_se3, rotmat_to_rotvec, rotmat_to_rpy_deg

__all__ = [  # 声明模块公开导出的符号列表
    "build_four_curve_series",  # 导出四组对照曲线与量化指标构造函数
    "local_step_deltas",  # 导出相邻 SE(3) 局部步进增量函数
    "pearson_corr",  # 导出皮尔逊相关系数计算函数
    "verify_quat_stream_continuity",  # 导出四元数下发流连续性校验函数
]


def local_step_deltas(T_seq: Sequence[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:  # 计算序列相邻帧局部位姿增量
    """计算相邻 SE(3) 序列的局部坐标系增量 ``(dp_mm: (N,3), drpy_deg: (N,3))``，首帧为 0。"""
    n = len(T_seq)  # 获取位姿序列总帧数
    dp_mm = np.zeros((n, 3), dtype=np.float64)  # 预分配局部平移增量数组（毫米），首帧保持 0
    drpy_deg = np.zeros((n, 3), dtype=np.float64)  # 预分配局部旋转增量数组（度），首帧保持 0
    for k in range(1, n):  # 从第 2 帧开始逐对计算相对前帧的局部增量
        dT = compute_local_delta_se3(T_seq[k - 1], T_seq[k])  # 在前一帧局部系下求相对 SE(3) 增量
        dp_mm[k] = dT[:3, 3] * 1000.0  # 提取平移分量并由米换算为毫米
        drpy_deg[k] = np.degrees(rotmat_to_rotvec(dT[:3, :3]))  # 将相对旋转矩阵转为旋转向量（度）
    return dp_mm, drpy_deg  # 返回平移与旋转增量序列


def pearson_corr(a: np.ndarray, b: np.ndarray) -> float:  # 计算两个一维数组的皮尔逊相关系数
    """计算两个一维序列的皮尔逊相关系数（退化常值序列返回 0.0）。"""
    if len(a) < 2 or len(b) < 2:  # 样本点数不足 2 无法定义相关性
        return 0.0  # 样本不足时退化返回 0.0
    sa, sb = float(np.std(a)), float(np.std(b))  # 计算两条序列的标准差
    if sa < 1e-12 or sb < 1e-12:  # 若任一序列近乎常值则避免除零产生 NaN
        return 0.0  # 常值序列退化返回 0.0
    return float(np.corrcoef(a, b)[0, 1])  # 返回 2x2 相关矩阵非对角线元素


def verify_quat_stream_continuity(  # 校验下发 EEF 四元数命令流的完整性与半球连续性
    eef_cmds: Sequence[Mapping[str, Any]],  # 已发布的 EEF 控制命令字典序列
    *,  # 以下参数必须以关键字形式传入
    expected_commands: int | None = None,  # 期望的命令总数，None 表示仅要求非空
) -> dict[str, Any]:  # 返回整体及左右臂四元数连续性校验报告
    """验证 ROS 2 EEF 下发四元数序列非空、命令数完整且零符号翻转。"""
    n_cmds = len(eef_cmds)  # 统计实际下发的 EEF 命令条数
    count_ok = n_cmds > 0 and (expected_commands is None or n_cmds == expected_commands)  # 断言命令非空且条数精确匹配
    out: dict[str, Any] = {"command_count": n_cmds}  # 初始化报告字典并写入命令总数
    all_ok = count_ok  # 用条数校验结果初始化双臂汇总通过标记
    for side in VALID_ARM_SIDES:  # 分别检查左臂与右臂的四元数流
        key = f"quat_{side}_in_robot"  # 构造对应臂侧在机器人基座系下的四元数字段名
        dots: list[float] = []  # 收集相邻帧四元数点积以评估半球连续性
        flips = 0  # 记录发生符号翻转（点积为负）的跳变次数
        prev_q: np.ndarray | None = None  # 上一帧四元数初值置空
        for cmd in eef_cmds:  # 顺序遍历全部 EEF 下发命令
            q = np.asarray(cmd[key], dtype=np.float64)  # 读取并转为双精度四元数数组
            if prev_q is not None:  # 首帧之外与前一帧计算点积
                d = float(np.dot(prev_q, q))  # 计算相邻四元数内积（负值意味着跨半球翻转）
                dots.append(d)  # 记录该步相邻点积
                if d < 0.0:  # 点积严格小于 0 判定为双覆盖符号翻转
                    flips += 1  # 累加符号翻转计数
            prev_q = q  # 更新上一帧四元数供下一步比较
        min_dot = min(dots) if dots else (1.0 if count_ok else 0.0)  # 无跳变对时按命令数是否合规取 1.0 或 0.0
        ok = count_ok and flips == 0 and min_dot >= 0.0  # 单臂需命令数合规、零翻转且最小点积非负
        all_ok = all_ok and ok  # 合并当前臂侧校验结果至总体标志
        out[side] = {  # 写入当前臂侧的连续性统计详情
            "status": "PASS" if ok else "FAIL",  # 单臂连续性通过或失败状态
            "transitions": len(dots),  # 相邻命令跳变对总数
            "sign_flips": flips,  # 检出的符号翻转次数
            "min_adjacent_dot": round(min_dot, 8),  # 保留 8 位小数的最小相邻点积
        }
    out["status"] = "PASS" if all_ok else "FAIL"  # 汇总双臂结果生成总体状态
    return out  # 返回四元数流连续性报告字典


def build_four_curve_series(  # 构造四组对照曲线序列并统计对齐收益指标
    *,  # 所有参数强制关键字传参以防顺序误用
    raw_aligned: Mapping[str, Any],  # 时间对齐后的原始 Pika 采集数据字典
    actions: np.ndarray,  # 处理后的 20D 双臂局部动作增量序列
    states: np.ndarray,  # 处理后的 20D 相机系双臂状态序列
    frame_states: Sequence[Mapping[str, Any]],  # 仿真闭环逐帧关节与末端状态列表
    T_B_E_ref: Mapping[ArmSide, Sequence[np.ndarray]],  # 基座系下参考规范末端 E* 位姿序列
    T_B_C_robot: np.ndarray,  # 机器人基座到头显相机的外参变换 T_{B<-C}
    reference: str,  # 规范末端系 E* 参考定义标识
) -> tuple[dict[str, Any], dict[str, Any]]:  # 返回 (曲线数组字典, 量化统计指标字典)
    """构造四组曲线（未处理 UMI+Ego / 未处理 AutoLife / 处理后 UMI+Ego / 处理后 AutoLife）并量化收益。"""
    n_avail = min(len(frame_states), len(states), int(raw_aligned["n_frames"]))  # 取三路数据共同对齐的有效帧数
    T_CB = invert_se3(T_B_C_robot)  # 求逆得到相机相对基座变换 T_{C<-B}

    curves: dict[str, Any] = {"n_frames": n_avail}  # 初始化曲线字典并记录共同帧数
    metrics: dict[str, Any] = {"n_frames": n_avail}  # 初始化量化指标字典并记录共同帧数

    for side in VALID_ARM_SIDES:  # 逐臂构造四组对照轨迹与差异指标
        raw_pika_Ts = raw_aligned[f"T_W_pika_{side}"][:n_avail]  # 截取未处理 Pika 世界系位姿序列 T_{W<-pika}
        raw_auto_Ts = [np.asarray(frame_states[i][side]["T_wrist"], dtype=np.float64) for i in range(n_avail)]  # 截取仿真未转换的基座系腕部法兰位姿
        proc_auto_E_Ts = [autolife_wrist_to_canonical(Tw, side, reference=reference) for Tw in raw_auto_Ts]  # 将腕部法兰位姿统一转换至规范系 E*
        proc_pika_E_Ts = list(T_B_E_ref[side][:n_avail])  # 截取参考轨迹在基座系下的规范系 E* 位姿

        raw_pika_xyz = np.array([T[:3, 3] for T in raw_pika_Ts], dtype=np.float64).reshape(n_avail, 3)  # 提取原始 Pika 世界系 xyz（m），保证空序列仍为 (0,3)
        raw_auto_xyz = np.array([T[:3, 3] for T in raw_auto_Ts], dtype=np.float64).reshape(n_avail, 3)  # 提取原始 AutoLife 基座系腕部 xyz（m）
        raw_pika_dp_mm, raw_pika_dr_deg = local_step_deltas(raw_pika_Ts)  # 计算原始 Pika 局部步进平移（mm）与旋转（deg）
        raw_auto_dp_mm, raw_auto_dr_deg = local_step_deltas(raw_auto_Ts)  # 计算原始 AutoLife 腕部系步进平移（mm）与旋转（deg）

        proc_pika_dp_mm = np.zeros((n_avail, 3), dtype=np.float64)  # 预分配处理后 Pika 规范系步进平移数组（mm）
        proc_pika_dr_deg = np.zeros((n_avail, 3), dtype=np.float64)  # 预分配处理后 Pika 规范系步进旋转数组（deg）
        for k in range(1, n_avail):  # 从第 2 帧起从动作张量解包单步增量
            ua = unpack_bimanual_action_20d(actions[k - 1])[side][0]  # 解包 actions[k-1] 中当前臂侧的 4x4 相对变换
            proc_pika_dp_mm[k] = ua[:3, 3] * 1000.0  # 提取动作平移分量并换算为毫米
            proc_pika_dr_deg[k] = np.degrees(rotmat_to_rotvec(ua[:3, :3]))  # 将动作相对旋转矩阵转为旋转向量（度）
        proc_auto_dp_mm, proc_auto_dr_deg = local_step_deltas(proc_auto_E_Ts)  # 计算仿真端规范系 E* 的局部步进增量

        proc_pika_c_xyz = np.array([(T_CB @ T)[:3, 3] for T in proc_pika_E_Ts], dtype=np.float64).reshape(n_avail, 3)  # 参考 E* 左乘 T_CB 转至相机系 C 位置（m）
        proc_auto_c_xyz = np.array([(T_CB @ T)[:3, 3] for T in proc_auto_E_Ts], dtype=np.float64).reshape(n_avail, 3)  # 仿真 E* 左乘 T_CB 转至相机系 C 位置（m）
        # 将参考规范系 E* 姿态变换至相机系 C 并提取 RPY 角（度）
        proc_pika_c_rpy_deg = np.array(
            [rotmat_to_rpy_deg((T_CB @ T)[:3, :3]) for T in proc_pika_E_Ts], dtype=np.float64  # 逐帧计算参考 E* 在相机系下的 RPY（deg）
        ).reshape(n_avail, 3)  # 固定形状为 (n_avail, 3) 以兼容 0 帧
        # 将仿真规范系 E* 姿态变换至相机系 C 并提取 RPY 角（度）
        proc_auto_c_rpy_deg = np.array(
            [rotmat_to_rpy_deg((T_CB @ T)[:3, :3]) for T in proc_auto_E_Ts], dtype=np.float64  # 逐帧计算仿真 E* 在相机系下的 RPY（deg）
        ).reshape(n_avail, 3)  # 固定形状为 (n_avail, 3) 以兼容 0 帧

        raw_pika_grip_mm = np.asarray(raw_aligned[f"raw_gripper_mm_{side}"][:n_avail], dtype=np.float64)  # 原始 Pika 夹爪开距（mm，张开偏大）
        raw_auto_grip_deg = np.array([float(frame_states[i][side]["motor_deg"]) for i in range(n_avail)], dtype=np.float64)  # 原始 AutoLife 夹爪电机角（deg，张开偏小）
        g_col = 9 if side == "left" else 19  # 20D 状态向量中的夹爪列索引（左爪 9，右爪 19，单位 m）
        proc_pika_grip_m = np.asarray(states[:n_avail, g_col], dtype=np.float64)  # 处理后参考夹爪 1:1 物理开度（m）
        proc_pika_grip_01 = np.clip(proc_pika_grip_m / DEFAULT_AUTOLIFE_MAX_OPEN_M, 0.0, 1.0)  # 投影至 AutoLife C1 [0,1] 行程比（>90mm 饱和至 1.0）
        proc_auto_grip_01 = np.array([float(frame_states[i][side]["gripper_01"]) for i in range(n_avail)], dtype=np.float64)  # 仿真侧 AutoLife C1 行程比 [0,1]
        proc_auto_grip_m = proc_auto_grip_01 * DEFAULT_AUTOLIFE_MAX_OPEN_M  # 仿真侧 AutoLife 1:1 物理开度（m）

        curves[side] = {  # 打包当前臂侧的对照时间序列
            "raw_pika_world_xyz_m": raw_pika_xyz,  # 组1：未处理 Pika 世界系位置（m）
            "raw_autolife_base_xyz_m": raw_auto_xyz,  # 组2：未处理 AutoLife 基座系腕部位置（m）
            "raw_pika_local_dp_mm": raw_pika_dp_mm,  # 组1：未处理 Pika 局部平移步长（mm）
            "raw_autolife_wrist_dp_mm": raw_auto_dp_mm,  # 组2：未处理 AutoLife 腕部平移步长（mm）
            "raw_pika_local_dr_deg": raw_pika_dr_deg,  # 组1：未处理 Pika 局部旋转步长（deg）
            "raw_autolife_wrist_dr_deg": raw_auto_dr_deg,  # 组2：未处理 AutoLife 腕部旋转步长（deg）
            "proc_pika_estar_dp_mm": proc_pika_dp_mm,  # 组3：处理后 Pika 规范系 E* 平移步长（mm）
            "proc_autolife_estar_dp_mm": proc_auto_dp_mm,  # 组4：处理后 AutoLife 规范系 E* 平移步长（mm）
            "proc_pika_estar_dr_deg": proc_pika_dr_deg,  # 组3：处理后 Pika 规范系 E* 旋转步长（deg）
            "proc_autolife_estar_dr_deg": proc_auto_dr_deg,  # 组4：处理后 AutoLife 规范系 E* 旋转步长（deg）
            "proc_pika_cam_xyz_m": proc_pika_c_xyz,  # 组3：处理后 Pika 相机系 C 位置（m）
            "proc_autolife_cam_xyz_m": proc_auto_c_xyz,  # 组4：处理后 AutoLife 相机系 C 位置（m）
            "proc_pika_cam_rpy_deg": proc_pika_c_rpy_deg,  # 组3：处理后 Pika 相机系 C 姿态 RPY（deg）
            "proc_autolife_cam_rpy_deg": proc_auto_c_rpy_deg,  # 组4：处理后 AutoLife 相机系 C 姿态 RPY（deg）
            "raw_pika_gripper_mm": raw_pika_grip_mm,  # 组1：未处理 Pika 夹爪开距（mm）
            "raw_autolife_motor_deg": raw_auto_grip_deg,  # 组2：未处理 AutoLife 夹爪电机角（deg）
            "proc_pika_gripper_m": proc_pika_grip_m,  # 组3：处理后 Pika 1:1 物理夹爪开距（m）
            "proc_autolife_gripper_m": proc_auto_grip_m,  # 组4：处理后 AutoLife 1:1 物理夹爪开距（m）
            "proc_pika_gripper_01": proc_pika_grip_01,  # 组3：处理后 Pika 投影 AutoLife C1 行程比 [0,1]
            "proc_autolife_gripper_01": proc_auto_grip_01,  # 组4：处理后 AutoLife C1 行程比 [0,1]
        }

        raw_pos_gap_m = float(np.max(np.linalg.norm(raw_pika_xyz - raw_auto_xyz, axis=1))) if n_avail > 0 else 0.0  # 原始世界系与基座系最大位置偏差（m）
        raw_dp_diff_mm = float(np.max(np.linalg.norm(raw_pika_dp_mm - raw_auto_dp_mm, axis=1))) if n_avail > 1 else 0.0  # 原始局部步进最大平移差（mm）
        raw_dy_diff_mm = float(np.max(np.abs(raw_pika_dp_mm[:, 1] - raw_auto_dp_mm[:, 1]))) if n_avail > 1 else 0.0  # 原始局部 Y 轴步进最大偏差（mm）
        raw_dr_diff_deg = float(np.max(np.linalg.norm(raw_pika_dr_deg - raw_auto_dr_deg, axis=1))) if n_avail > 1 else 0.0  # 原始局部步进最大旋转差（deg）
        proc_dp_diff_mm = float(np.max(np.linalg.norm(proc_pika_dp_mm - proc_auto_dp_mm, axis=1))) if n_avail > 1 else 0.0  # 处理后 E* 步进最大平移差（mm）
        proc_dy_diff_mm = float(np.max(np.abs(proc_pika_dp_mm[:, 1] - proc_auto_dp_mm[:, 1]))) if n_avail > 1 else 0.0  # 处理后 E* Y 轴步进最大偏差（mm）
        proc_dr_diff_deg = float(np.max(np.linalg.norm(proc_pika_dr_deg - proc_auto_dr_deg, axis=1))) if n_avail > 1 else 0.0  # 处理后 E* 步进最大旋转差（deg）
        # 处理后相机系 C 下的最大三维位置误差（m 换算为 mm）
        proc_cam_diff_mm = (
            float(np.max(np.linalg.norm(proc_pika_c_xyz - proc_auto_c_xyz, axis=1)) * 1000.0) if n_avail > 0 else 0.0  # 无帧时返回 0.0 避免 np.max 报错
        )
        proc_grip_diff = float(np.max(np.abs(proc_pika_grip_01 - proc_auto_grip_01))) if n_avail > 0 else 0.0  # 处理后 C1 行程比最大绝对偏差
        proc_grip_m_diff = (
            float(np.max(np.abs(np.minimum(proc_pika_grip_m, DEFAULT_AUTOLIFE_MAX_OPEN_M) - proc_auto_grip_m)))
            if n_avail > 0
            else 0.0
        )

        metrics[side] = {  # 汇总当前臂侧在处理前后的量化对齐指标
            "raw_world_vs_base_max_pos_gap_m": round(raw_pos_gap_m, 4),  # 未对齐坐标系最大绝对位置差（m）
            "raw_local_step_max_pos_diff_mm": round(raw_dp_diff_mm, 4),  # 未对齐局部系最大平移步差（mm）
            "raw_local_step_dy_max_diff_mm": round(raw_dy_diff_mm, 4),  # 未对齐局部 Y 轴最大步差（mm）
            "raw_local_step_max_rot_diff_deg": round(raw_dr_diff_deg, 4),  # 未对齐局部系最大旋转步差（deg）
            "raw_gripper_pearson_corr": round(pearson_corr(raw_pika_grip_mm, raw_auto_grip_deg), 6),  # 未映射夹爪相关性（因方向相反通常为负）
            "proc_estar_step_max_pos_diff_mm": round(proc_dp_diff_mm, 6),  # 规范系 E* 下最大平移步差（mm）
            "proc_estar_step_dy_max_diff_mm": round(proc_dy_diff_mm, 6),  # 规范系 E* 下 Y 轴最大步差（mm）
            "proc_estar_step_max_rot_diff_deg": round(proc_dr_diff_deg, 6),  # 规范系 E* 下最大旋转步差（deg）
            "proc_cam_c_max_pos_diff_mm": round(proc_cam_diff_mm, 6),  # 相机系 C 下最大位置误差（mm）
            "proc_gripper_m_max_abs_diff": round(proc_grip_m_diff, 6),  # 1:1 物理夹爪开度（米，90mm 饱和后）最大绝对误差
            "proc_gripper_01_max_abs_diff": round(proc_grip_diff, 6),  # C1 行程比最大绝对误差
            "proc_gripper_pearson_corr": round(pearson_corr(proc_pika_grip_01, proc_auto_grip_01), 6),  # 映射后夹爪相关性（期望接近 +1）
        }

    inter_pika_xyz = np.zeros((n_avail, 3), dtype=np.float64)  # 预分配参考双臂相对位置 H_t 平移数组（m）
    inter_auto_xyz = np.zeros((n_avail, 3), dtype=np.float64)  # 预分配仿真双臂相对位置 H_t 平移数组（m）
    for i in range(n_avail):  # 逐帧计算左右规范末端间的相对位姿 H_t = T_L^-1 @ T_R
        us = unpack_state_20d(states[i])  # 解包参考 20D 状态中的左右相机系末端位姿
        H_pika = invert_se3(us["left"][0]) @ us["right"][0]  # 计算参考轨迹下右臂相对左臂的 SE(3) 位姿
        T_el_a = autolife_wrist_to_canonical(frame_states[i]["left"]["T_wrist"], "left", reference=reference)  # 仿真左腕法兰转规范系 E*
        T_er_a = autolife_wrist_to_canonical(frame_states[i]["right"]["T_wrist"], "right", reference=reference)  # 仿真右腕法兰转规范系 E*
        H_auto = invert_se3(T_el_a) @ T_er_a  # 计算仿真闭环下右臂相对左臂的 SE(3) 位姿
        inter_pika_xyz[i] = H_pika[:3, 3]  # 记录参考双臂相对平移向量（m）
        inter_auto_xyz[i] = H_auto[:3, 3]  # 记录仿真双臂相对平移向量（m）
    curves["inter_hand_pika_xyz_m"] = inter_pika_xyz  # 写入参考双臂相对平移曲线
    curves["inter_hand_autolife_xyz_m"] = inter_auto_xyz  # 写入仿真双臂相对平移曲线
    # 计算双臂相对位置 H_t 全序列最大误差（mm）
    inter_max_diff_mm = (
        float(np.max(np.linalg.norm(inter_pika_xyz - inter_auto_xyz, axis=1)) * 1000.0) if n_avail > 0 else 0.0  # 空序列保护返回 0.0
    )
    metrics["inter_hand_H_t_max_pos_diff_mm"] = round(inter_max_diff_mm, 6)  # 写入保留 6 位小数的双臂相对位置最大误差

    def _rng(arr: np.ndarray) -> list[float]:  # 计算一维序列的 [最小值, 最大值] 范围
        return [round(float(arr.min()), 4), round(float(arr.max()), 4)] if len(arr) > 0 else [0.0, 0.0]  # 空数组返回 [0.0, 0.0]

    metrics["groups"] = {  # 记录四组对照曲线的坐标系约定、夹爪单位与右爪取值范围
        "1_raw_umi_ego": {  # 组 1：未处理 UMI+Ego 原始数据元信息
            "frame": "pika_steamvr_world_W_and_tracker",  # Pika SteamVR 世界系 W 与 tracker 系
            "gripper_unit": "mm_open_high",  # 毫米开距（张开值更大）
            "right_gripper_range": _rng(curves["right"]["raw_pika_gripper_mm"]),  # 右爪原始开距范围（mm）
        },
        "2_raw_autolife": {  # 组 2：未处理 AutoLife 原始数据元信息
            "frame": "autolife_base_B_and_wrist_flange",  # AutoLife 基座系 B 与腕部法兰系
            "gripper_unit": "motor_deg_open_low",  # 电机角度（张开值更小）
            "right_gripper_range": _rng(curves["right"]["raw_autolife_motor_deg"]),  # 右爪原始电机角范围（deg）
        },
        "3_processed_umi_ego": {  # 组 3：处理后 UMI+Ego 规范数据元信息
            "frame": "canonical_E_star_and_camera_C",  # 规范末端系 E* 与相机系 C
            "gripper_unit": "m_open_high",  # 1:1 物理开度（米，张开为高）
            "right_gripper_range_m": _rng(curves["right"]["proc_pika_gripper_m"]),  # 右爪物理开距范围（m）
            "right_gripper_range": _rng(curves["right"]["proc_pika_gripper_01"]),  # 右爪投影 C1 [0,1] 行程范围
        },
        "4_processed_autolife": {  # 组 4：处理后 AutoLife 仿真数据元信息
            "frame": "canonical_E_star_and_camera_C_from_7dof_fk",  # 经 7-DOF 正运动学得到的规范系 E* 与相机系 C
            "gripper_unit": "m_open_high",  # 1:1 物理开度（米，张开为高）
            "right_gripper_range_m": _rng(curves["right"]["proc_autolife_gripper_m"]),  # 仿真右爪物理开距范围（m）
            "right_gripper_range": _rng(curves["right"]["proc_autolife_gripper_01"]),  # 仿真右爪 C1 [0,1] 行程范围
        },
    }
    return curves, metrics  # 返回四组对照曲线与量化统计指标
