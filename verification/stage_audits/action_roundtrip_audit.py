"""Stage 3 门禁 1–3：原始轨迹对齐加载、无噪声往返、加噪 Gram-Schmidt 漂移与跨底座不变性验收。"""

from __future__ import annotations  # 启用延迟类型注解解析，支持前向类型引用

import math  # 提供角度转弧度函数
from pathlib import Path  # 统一处理跨平台文件路径
from typing import Any  # 通用字典返回值类型注解

import numpy as np  # 数组运算、随机数生成与数值误差统计

from embodiment_specs import autolife_wrist_to_canonical
from policy_contract import (
    apply_action_20d_to_autolife_wrists,
    compose_step_deltas_to_chunk_anchored,
    decompose_chunk_anchored_to_step_deltas,
    encode_chunk_anchored_actions_20d,
    encode_trajectory_step_actions_20d,
    pack_bimanual_action_20d,
    rollout_action_chunk_on_autolife,
    unpack_bimanual_action_20d,
)
from relative_pose import compute_local_delta_se3
from robot_kinematics import load_urdf_kinematics
from se3_math import (
    delta_se3_from_axis_angle,
    make_validated_se3 as make_se3,
    reject_booleans,
    rpy_to_rotmat,
    se3_error,
    so3_orthogonality_metrics,
    validate_se3,
)
from verification.paths import URDF_PATH
from verification.stage_audits.state_sequence_loader import load_aligned_poses as _load_raw_episode_aligned_poses


def verify_roundtrip_and_noise_stress(  # 执行门禁 1 & 2 的往返精度、双射与加噪漂移验收
    T_W_El: list[np.ndarray],  # 世界系下左规范端位姿序列
    g_l_01: list[float],  # 归一化左夹爪开度序列
    T_W_Er: list[np.ndarray],  # 世界系下右规范端位姿序列
    g_r_01: list[float],  # 归一化右夹爪开度序列
    *,  # 以下超参数仅限关键字传入
    chunk_size: int = 50,  # 动作块长度（默认 50 步）
    noise_pos_std_m: float = 0.0015,  # 模拟预测平移噪声标准差（米，默认 1.5mm）
    noise_rot6d_std: float = 0.02,  # 模拟预测 6D 旋转分量噪声标准差
    noise_grip_std: float = 0.002,  # 模拟预测夹爪物理开度噪声标准差（米，默认 2.0mm）
    seed: int = 20260303,  # 固定随机种子以保证压测可复现
) -> dict[str, Any]:  # 返回门禁 1 & 2 的结构化验收报告
    """门禁 1 & 2：无噪声闭环往返（<1e-6 m / <1e-5°）+ 加噪预测 Gram-Schmidt 正交化与 50 步漂移对比。"""
    L = len(T_W_El)  # 获取轨迹总帧数
    step_actions = encode_trajectory_step_actions_20d(T_W_El, g_l_01, T_W_Er, g_r_01)  # 编码整段轨迹的单步 20D 增量

    clean_max_pos_err_m = 0.0  # 初始化无噪声往返最大位置误差（米）
    clean_max_rot_err_deg = 0.0  # 初始化无噪声往返最大旋转误差（度）
    clean_max_grip_err = 0.0  # 初始化无噪声往返最大夹爪误差
    for side, T_gt, g_gt in (("left", T_W_El, g_l_01), ("right", T_W_Er, g_r_01)):  # 分别验收左、右双臂
        T_rec = T_gt[0].copy()  # 以轨迹首帧真实位姿作为递推重建起点
        for t in range(L - 1):  # 逐步右乘单步增量重建后续每一帧
            unpacked = unpack_bimanual_action_20d(step_actions[t])  # 解包第 t 步双手动作增量与目标夹爪
            dT, g_rec = unpacked[side]  # 取出当前臂的局部增量与重建夹爪开度
            T_rec = validate_se3(T_rec @ dT)  # 右乘局部 SE(3) 增量并校验仍为合法刚体变换
            err = se3_error(T_rec, T_gt[t + 1])  # 对比重建位姿与第 t+1 帧真值位姿
            clean_max_pos_err_m = max(clean_max_pos_err_m, err["pos_err_m"])  # 更新最大位置误差
            clean_max_rot_err_deg = max(clean_max_rot_err_deg, err["rot_err_deg"])  # 更新最大旋转误差
            clean_max_grip_err = max(clean_max_grip_err, abs(g_rec - g_gt[t + 1]))  # 更新最大夹爪开度误差
        last_u = unpack_bimanual_action_20d(step_actions[-1])  # 解包尾帧占位动作（应为单位增量）
        last_dT, last_g = last_u[side]  # 取出当前臂尾帧增量与夹爪值
        last_err = se3_error(last_dT, np.eye(4))  # 校验尾帧局部增量为单位阵 I_4
        clean_max_pos_err_m = max(clean_max_pos_err_m, last_err["pos_err_m"])  # 计入尾帧位置误差
        clean_max_rot_err_deg = max(clean_max_rot_err_deg, last_err["rot_err_deg"])  # 计入尾帧旋转误差
        clean_max_grip_err = max(clean_max_grip_err, abs(last_g - g_gt[-1]))  # 校验尾帧夹爪保持终值

    test_starts = sorted({0, max(0, L // 3), max(0, L - 20), max(0, L - 1)})  # 选取首、中、尾边界起点测试块双射
    chunk_bijection_max_pos_m = 0.0  # 合成与直编码块动作的最大位置差（米）
    chunk_bijection_max_rot_deg = 0.0  # 合成与直编码块动作的最大旋转差（度）
    chunk_bijection_max_grip_err = 0.0  # 合成与直编码块动作的最大夹爪差
    compose_max_20d_abs = 0.0  # 合成与直编码 20D 原始向量最大绝对差
    decomp_max_pos_m = 0.0  # 分解还原单步增量后的最大位置差（米）
    decomp_max_rot_deg = 0.0  # 分解还原单步增量后的最大旋转差（度）
    decomp_max_grip_err = 0.0  # 分解还原单步增量后的最大夹爪差
    decomp_max_20d_abs = 0.0  # 分解还原 20D 原始向量最大绝对差
    for t0 in test_starts:  # 逐个起点检查单步<->块锚定的可逆性
        idxs = [min(t0 + k, L - 1) for k in range(chunk_size)]  # 生成越界处重复末帧的窗口索引
        step_window = step_actions[idxs]  # 切片取出对应的单步动作窗口
        composed = compose_step_deltas_to_chunk_anchored(step_window)  # 由单步增量连乘合成为块锚定动作
        direct = encode_chunk_anchored_actions_20d(  # 从原始位姿直接编码块锚定动作作真值对照
            T_W_El, g_l_01, T_W_Er, g_r_01, start_idx=t0, chunk_size=chunk_size  # 传入双手轨迹及窗口起点/长度
        )
        decomposed = decompose_chunk_anchored_to_step_deltas(composed)  # 将块锚定动作反向分解回单步增量
        # 统计合成与直编码 20D 向量层面的最大绝对偏差
        compose_max_20d_abs = max(compose_max_20d_abs, float(np.max(np.abs(composed - direct))))
        # 统计分解还原与原始单步 20D 向量层面的最大绝对偏差
        decomp_max_20d_abs = max(decomp_max_20d_abs, float(np.max(np.abs(decomposed - step_window))))
        for k in range(chunk_size):  # 逐时间步校验解包后的物理 SE(3) 与夹爪误差
            u_c = unpack_bimanual_action_20d(composed[k])  # 解包合成块动作第 k 步
            u_d = unpack_bimanual_action_20d(direct[k])  # 解包直编码块动作第 k 步
            u_s0 = unpack_bimanual_action_20d(step_window[k])  # 解包原始单步动作第 k 步
            u_s1 = unpack_bimanual_action_20d(decomposed[k])  # 解包分解还原单步动作第 k 步
            for side in ("left", "right"):  # 分别统计左右臂几何与夹爪偏差
                ec = se3_error(u_c[side][0], u_d[side][0])  # 比较合成与直编码块动作的 SE(3) 误差
                es = se3_error(u_s1[side][0], u_s0[side][0])  # 比较分解还原与原始单步的 SE(3) 误差
                chunk_bijection_max_pos_m = max(chunk_bijection_max_pos_m, ec["pos_err_m"])  # 更新块双射位置误差
                chunk_bijection_max_rot_deg = max(chunk_bijection_max_rot_deg, ec["rot_err_deg"])  # 更新块双射旋转误差
                # 更新块双射夹爪开度误差
                chunk_bijection_max_grip_err = max(chunk_bijection_max_grip_err, abs(u_c[side][1] - u_d[side][1]))
                decomp_max_pos_m = max(decomp_max_pos_m, es["pos_err_m"])  # 更新分解还原位置误差
                decomp_max_rot_deg = max(decomp_max_rot_deg, es["rot_err_deg"])  # 更新分解还原旋转误差
                decomp_max_grip_err = max(decomp_max_grip_err, abs(u_s1[side][1] - u_s0[side][1]))  # 更新分解还原夹爪误差

    rng = np.random.default_rng(seed)  # 使用固定种子创建独立随机数生成器
    t_mid = min(max(0, L // 4), max(0, L - chunk_size - 1))  # 选取轨迹前段稳态位置作为加噪压测起点
    mid_idxs = [min(t_mid + k, L - 1) for k in range(chunk_size)]  # 构造压测窗口帧索引（越界夹紧到末帧）
    clean_step_win = step_actions[mid_idxs]  # 取出无噪声单步增量动作窗口
    clean_chunk_win = encode_chunk_anchored_actions_20d(  # 编码无噪声块锚定动作窗口
        T_W_El, g_l_01, T_W_Er, g_r_01, start_idx=t_mid, chunk_size=chunk_size  # 与单步窗口对齐同一锚点
    )

    def _add_noise(mat: np.ndarray) -> np.ndarray:  # 向 20D 动作窗口各物理分量叠加高斯噪声
        noisy = mat.copy()  # 复制矩阵避免污染无噪声真值
        for off in (0, 10):  # 0 为左臂槽位偏移，10 为右臂槽位偏移
            # 平移分量（3 维，单位：米）叠加噪声
            noisy[:, off : off + 3] += rng.normal(0.0, noise_pos_std_m, size=(mat.shape[0], 3))
            # 6D 旋转表征分量叠加噪声以测试 Gram-Schmidt 投影
            noisy[:, off + 3 : off + 9] += rng.normal(0.0, noise_rot6d_std, size=(mat.shape[0], 6))
            # 夹爪开度标量叠加噪声
            noisy[:, off + 9] += rng.normal(0.0, noise_grip_std, size=(mat.shape[0],))
        return noisy  # 返回加噪后的 20D 动作矩阵

    noisy_chunk = _add_noise(clean_chunk_win)  # 对块锚定动作窗口加噪
    noisy_step = _add_noise(clean_step_win)  # 对单步增量动作窗口加噪

    max_orth_err = 0.0  # 记录正交化后最大 ||R^T R - I||_F 误差
    max_det_err = 0.0  # 记录正交化后最大 |det(R) - 1| 误差
    chunk_curve_mm: list[float] = []  # 块锚定方案各步双手平均位置误差曲线（毫米）
    step_curve_mm: list[float] = []  # 单步链式方案各步双手平均位置误差曲线（毫米）
    chunk_rot_curve_deg: list[float] = []  # 块锚定方案各步双手平均旋转误差曲线（度）
    step_rot_curve_deg: list[float] = []  # 单步链式方案各步双手平均旋转误差曲线（度）

    T_step_cur_l = T_W_El[t_mid].copy()  # 单步链式推演左臂当前累积位姿初值
    T_step_cur_r = T_W_Er[t_mid].copy()  # 单步链式推演右臂当前累积位姿初值
    for k in range(chunk_size):  # 逐帧对比块锚定与单步链式的误差累积
        u_nc = unpack_bimanual_action_20d(noisy_chunk[k], clip_gripper=True)  # 解包加噪块动作并裁剪夹爪至 [0,1]
        u_ns = unpack_bimanual_action_20d(noisy_step[k], clip_gripper=True)  # 解包加噪单步动作并裁剪夹爪至 [0,1]
        for u in (u_nc, u_ns):  # 校验两种方案解包出的旋转矩阵均严格满足 SO(3)
            for side in ("left", "right"):  # 检查左右双臂旋转块
                m = so3_orthogonality_metrics(u[side][0][:3, :3])  # 计算正交性与行列式偏差
                max_orth_err = max(max_orth_err, m["orthogonality_fro_err"])  # 更新最大正交性误差
                max_det_err = max(max_det_err, m["det_err"])  # 更新最大行列式偏差

        tk = min(t_mid + k + 1, L - 1)  # 对应第 k 步推演结果的真值帧索引
        T_c_l = T_W_El[t_mid] @ u_nc["left"][0]  # 块锚定左臂：始终相对锚点 t_mid 直接右乘
        T_c_r = T_W_Er[t_mid] @ u_nc["right"][0]  # 块锚定右臂：始终相对锚点 t_mid 直接右乘
        T_step_cur_l = T_step_cur_l @ u_ns["left"][0]  # 单步链式左臂：在上一步预测位姿上累积右乘
        T_step_cur_r = T_step_cur_r @ u_ns["right"][0]  # 单步链式右臂：在上一步预测位姿上累积右乘

        ec_l = se3_error(T_c_l, T_W_El[tk])  # 计算块锚定左臂相对真值误差
        ec_r = se3_error(T_c_r, T_W_Er[tk])  # 计算块锚定右臂相对真值误差
        es_l = se3_error(T_step_cur_l, T_W_El[tk])  # 计算单步链式左臂相对真值误差
        es_r = se3_error(T_step_cur_r, T_W_Er[tk])  # 计算单步链式右臂相对真值误差
        chunk_curve_mm.append(round(0.5 * (ec_l["pos_err_mm"] + ec_r["pos_err_mm"]), 3))  # 记录块锚定双手均位置误差
        step_curve_mm.append(round(0.5 * (es_l["pos_err_mm"] + es_r["pos_err_mm"]), 3))  # 记录单步链式双手均位置误差
        chunk_rot_curve_deg.append(round(0.5 * (ec_l["rot_err_deg"] + ec_r["rot_err_deg"]), 3))  # 记录块锚定双手均旋转误差
        step_rot_curve_deg.append(round(0.5 * (es_l["rot_err_deg"] + es_r["rot_err_deg"]), 3))  # 记录单步链式双手均旋转误差

    # 门禁 1 阈值：<1e-6 m 位置误差、<1e-5° 旋转误差、<1e-12 夹爪误差
    clean_ok = clean_max_pos_err_m < 1e-6 and clean_max_rot_err_deg < 1e-5 and clean_max_grip_err < 1e-12
    bijection_ok = (  # 单步<->块锚定双向转换均须满足数值可逆门禁
        chunk_bijection_max_pos_m < 1e-6  # 合成 vs 直编码位置差 < 1 微米
        and chunk_bijection_max_rot_deg < 1e-5  # 合成 vs 直编码旋转差 < 1e-5 度
        and chunk_bijection_max_grip_err < 1e-12  # 合成 vs 直编码夹爪差 < 1e-12
        and compose_max_20d_abs < 1e-6  # 合成 vs 直编码 20D 原始差 < 1e-6
        and decomp_max_pos_m < 1e-6  # 分解还原位置差 < 1 微米
        and decomp_max_rot_deg < 1e-5  # 分解还原旋转差 < 1e-5 度
        and decomp_max_grip_err < 1e-12  # 分解还原夹爪差 < 1e-12
        and decomp_max_20d_abs < 1e-6  # 分解还原 20D 原始差 < 1e-6
    )
    gram_schmidt_ok = max_orth_err < 1e-13 and max_det_err < 1e-13  # 正交性与行列式约束须接近机器精度

    return {  # 汇总门禁 1 & 2 全部数值指标与通过状态
        "status": "PASS" if (clean_ok and bijection_ok and gram_schmidt_ok) else "FAIL",  # 三项子门禁全过才算 PASS
        "n_frames": L,  # 被测轨迹总帧数
        "chunk_size": chunk_size,  # 动作块窗口长度
        "clean_full_trajectory_roundtrip": {  # 无噪声整轨单步往返指标
            "max_pos_err_m": clean_max_pos_err_m,  # 最大位置误差（米）
            "max_rot_err_deg": clean_max_rot_err_deg,  # 最大旋转误差（度）
            "max_grip_err": clean_max_grip_err,  # 最大夹爪误差
            "passed_1e6m_1e5deg_gate": clean_ok,  # 是否通过无噪声往返门禁
        },
        "scheme_a_step_chunk_bijection": {  # 方案 A 单步<->块锚定双射指标
            "tested_start_indices": test_starts,  # 抽样测试的窗口起始帧索引
            "compose_vs_direct_max_pos_err_m": chunk_bijection_max_pos_m,  # 合成与直编码位置差（米）
            "compose_vs_direct_max_rot_err_deg": chunk_bijection_max_rot_deg,  # 合成与直编码旋转差（度）
            "compose_vs_direct_max_grip_err": chunk_bijection_max_grip_err,  # 合成与直编码夹爪差
            "compose_vs_direct_max_20d_abs": compose_max_20d_abs,  # 合成与直编码 20D 绝对差
            "decompose_roundtrip_max_pos_err_m": decomp_max_pos_m,  # 分解还原位置差（米）
            "decompose_roundtrip_max_rot_err_deg": decomp_max_rot_deg,  # 分解还原旋转差（度）
            "decompose_roundtrip_max_grip_err": decomp_max_grip_err,  # 分解还原夹爪差
            "decompose_roundtrip_max_20d_abs": decomp_max_20d_abs,  # 分解还原 20D 绝对差
            "passed": bijection_ok,  # 双射校验是否通过
        },
        "noisy_prediction_gram_schmidt": {  # 加噪预测 Gram-Schmidt 正交化与漂移对比
            "noise_pos_std_mm": noise_pos_std_m * 1000.0,  # 注入平移噪声标准差（毫米）
            "noise_rot6d_std": noise_rot6d_std,  # 注入 6D 旋转噪声标准差
            "noise_grip_std": noise_grip_std,  # 注入夹爪噪声标准差
            "max_so3_orthogonality_fro_err": max_orth_err,  # 最大正交性 Frobenius 误差
            "max_so3_det_err": max_det_err,  # 最大行列式偏差
            "passed_so3_constraints": gram_schmidt_ok,  # SO(3) 约束是否通过
            "chunk_anchored_end_pos_err_mm": chunk_curve_mm[-1],  # 块锚定末步位置误差（毫米）
            "step_chained_end_pos_err_mm": step_curve_mm[-1],  # 单步链式末步位置误差（毫米）
            "chunk_anchored_max_pos_err_mm": max(chunk_curve_mm),  # 块锚定全程最大位置误差（毫米）
            "step_chained_max_pos_err_mm": max(step_curve_mm),  # 单步链式全程最大位置误差（毫米）
            "chunk_anchored_end_rot_err_deg": chunk_rot_curve_deg[-1],  # 块锚定末步旋转误差（度）
            "step_chained_end_rot_err_deg": step_rot_curve_deg[-1],  # 单步链式末步旋转误差（度）
            # 计算单步链式相对块锚定的末步漂移放大倍数（分母防除零）
            "drift_reduction_factor": round(step_curve_mm[-1] / max(chunk_curve_mm[-1], 1e-6), 2),
            "chunk_anchored_curve_mm": chunk_curve_mm,  # 块锚定逐帧位置误差曲线（毫米）
            "step_chained_curve_mm": step_curve_mm,  # 单步链式逐帧位置误差曲线（毫米）
        },
    }


def verify_base_frame_invariance(  # 执行门禁 3 的跨底座朝向不变性验收
    sample_chunk_20d: np.ndarray,  # 实测 20D 动作块样例，形状 (K>=1, 20)
    *,  # 以下参数仅限关键字传入
    urdf_path: Path = URDF_PATH,  # 用于计算基准双腕 FK 的 URDF 文件路径
    reference: str = "pad_bbox_center",  # 规范端参考点定义
) -> dict[str, Any]:  # 返回 6 种底座姿态的不变性验收报告
    """门禁 3：跨底座朝向不变性测试（6 种任意 3D 底座旋转+平移下，局部 ``E*`` 物理运动 100% 一致）。"""
    kin = load_urdf_kinematics(Path(urdf_path).resolve())  # 解析规范化 URDF 路径并加载运动学树
    q_reach = {"Joint_Left_Elbow": 90.0, "Joint_Right_Elbow": -90.0}  # 设置双肘前伸测试构型（度）
    # 计算默认基座 Link_Zero_Point 下的左腕初始 FK 位姿
    T_B0_wl = kin.fk("Link_Left_Wrist_Lower_to_Gripper", q_reach, base_link="Link_Zero_Point")
    # 计算默认基座 Link_Zero_Point 下的右腕初始 FK 位姿
    T_B0_wr = kin.fk("Link_Right_Wrist_Lower_to_Gripper", q_reach, base_link="Link_Zero_Point")

    probes_l = [  # 左臂 6 个单自由度探针增量（3 平移 + 3 轴向旋转）与物理夹爪目标（米）
        ("forward_+50mm", delta_se3_from_axis_angle((0, 0, 1), 0.0, (0.050, 0.0, 0.0)), 0.035),  # 前进 +50mm
        ("left_+30mm", delta_se3_from_axis_angle((0, 0, 1), 0.0, (0.0, 0.030, 0.0)), 0.040),  # 左移 +30mm
        ("up_+20mm", delta_se3_from_axis_angle((0, 0, 1), 0.0, (0.0, 0.0, 0.020)), 0.045),  # 上升 +20mm
        ("yaw_left_+45deg", delta_se3_from_axis_angle((0, 0, 1), 45.0, (0.0, 0.0, 0.0)), 0.050),  # 绕 Z 左偏航 +45°
        ("pitch_-30deg", delta_se3_from_axis_angle((0, 1, 0), -30.0, (0.0, 0.0, 0.0)), 0.055),  # 绕 Y 俯仰 -30°
        ("roll_+60deg", delta_se3_from_axis_angle((1, 0, 0), 60.0, (0.0, 0.0, 0.0)), 0.060),  # 绕 X 翻滚 +60°
    ]
    probes_r = [  # 右臂 6 个单自由度探针增量（3 平移 + 3 轴向旋转）与物理夹爪目标（米）
        ("forward_+35mm", delta_se3_from_axis_angle((0, 0, 1), 0.0, (0.035, 0.0, 0.0)), 0.085),  # 前进 +35mm
        ("right_-25mm", delta_se3_from_axis_angle((0, 0, 1), 0.0, (0.0, -0.025, 0.0)), 0.080),  # 右移 -25mm
        ("down_-15mm", delta_se3_from_axis_angle((0, 0, 1), 0.0, (0.0, 0.0, -0.015)), 0.075),  # 下降 -15mm
        ("yaw_right_-35deg", delta_se3_from_axis_angle((0, 0, 1), -35.0, (0.0, 0.0, 0.0)), 0.070),  # 绕 Z 右偏航 -35°
        ("pitch_+25deg", delta_se3_from_axis_angle((0, 1, 0), 25.0, (0.0, 0.0, 0.0)), 0.065),  # 绕 Y 俯仰 +25°
        ("roll_-50deg", delta_se3_from_axis_angle((1, 0, 0), -50.0, (0.0, 0.0, 0.0)), 0.025),  # 绕 X 翻滚 -50°
    ]
    probe_actions = np.vstack(  # 将 6 组双臂探针打包为 (6, 20) 动作矩阵
        # 逐对打包左右臂局部 SE(3) 增量与夹爪目标
        [pack_bimanual_action_20d(dT_l, gl, dT_r, gr) for (_, dT_l, gl), (_, dT_r, gr) in zip(probes_l, probes_r)]
    )

    base_configs = [  # 构造 6 种任意 3D 底座变换 T_room_B 以验证坐标无关性
        ("identity_0deg", make_se3(np.eye(3), [0.0, 0.0, 0.0])),  # 单位阵基准底座
        # 绕 Z 偏航 -90° 并带三维平移
        ("yaw_-90deg_+shift", make_se3(rpy_to_rotmat(0.0, 0.0, math.radians(-90.0)), [1.2, -0.8, 0.35])),
        # 绕 Z 偏航 +180° 并带三维平移
        ("yaw_+180deg_+shift", make_se3(rpy_to_rotmat(0.0, 0.0, math.radians(180.0)), [-2.1, 0.9, -0.25])),
        # 绕 Y 俯仰 +35° 并带三维平移
        ("pitch_+35deg", make_se3(rpy_to_rotmat(0.0, math.radians(35.0), 0.0), [0.4, 1.5, 0.6])),
        # 绕 X 翻滚 -45° 并带三维平移
        ("roll_-45deg", make_se3(rpy_to_rotmat(math.radians(-45.0), 0.0, 0.0), [-0.7, -1.3, 0.8])),
        (  # 任意一般 3D 姿态 (roll=37°, pitch=-52°, yaw=141°) 加平移
            "arbitrary_3d_rpy_37_-52_141",  # 测试用例名称
            make_se3(  # 构造合法 SE(3) 底座变换
                rpy_to_rotmat(math.radians(37.0), math.radians(-52.0), math.radians(141.0)),  # 欧拉角转旋转矩阵
                [2.7, -1.8, 0.9],  # 底座平移向量（米）
            ),
        ),
    ]

    reject_booleans(sample_chunk_20d, "sample_chunk_20d")  # 拒绝布尔数组误传入数值动作块
    chunk_arr = np.asarray(sample_chunk_20d, dtype=np.float64)  # 转为双精度浮点二维数组
    if chunk_arr.ndim != 2 or chunk_arr.shape[0] < 1 or chunk_arr.shape[1] != 20:  # 校验形状必须为 (K>=1, 20)
        raise ValueError(f"Expected sample_chunk_20d shape (K>=1, 20), got {chunk_arr.shape}.")  # 形状非法则抛错
    # 预先解包整段样例块动作作为各底座共享的期望局部增量
    expected_chunk = [unpack_bimanual_action_20d(chunk_arr[k], clip_gripper=True) for k in range(chunk_arr.shape[0])]

    case_reports: list[dict[str, Any]] = []  # 收集每种底座姿态的验收子报告
    all_ok = True  # 全局通过标志，任一底座失败即置 False
    for name, T_room_B in base_configs:  # 遍历全部 6 种底座旋转平移配置
        T_wl = validate_se3(T_room_B @ T_B0_wl)  # 将左腕位姿变换到当前房间底座下
        T_wr = validate_se3(T_room_B @ T_B0_wr)  # 将右腕位姿变换到当前房间底座下
        T_El0 = autolife_wrist_to_canonical(T_wl, "left", reference=reference)  # 计算当前底座下左规范端锚点 E*
        T_Er0 = autolife_wrist_to_canonical(T_wr, "right", reference=reference)  # 计算当前底座下右规范端锚点 E*

        probe_max_pos_m = 0.0  # 该底座下 6 方向探针最大位置误差（米）
        probe_max_rot_deg = 0.0  # 该底座下 6 方向探针最大旋转误差（度）
        probe_max_grip_err = 0.0  # 该底座下 6 方向探针最大夹爪误差
        for p_idx in range(len(probes_l)):  # 逐一执行 6 个单自由度探针动作
            res_p = apply_action_20d_to_autolife_wrists(T_wl, T_wr, probe_actions[p_idx], reference=reference)  # 下发探针动作
            probe_gt = {  # 组织左右臂对应的锚点与期望局部增量/夹爪真值
                "left": (T_El0, probes_l[p_idx][1], probes_l[p_idx][2]),  # 左臂真值三元组
                "right": (T_Er0, probes_r[p_idx][1], probes_r[p_idx][2]),  # 右臂真值三元组
            }
            for side, (T_E0, dT_gt, g_gt) in probe_gt.items():  # 核对双臂腕部反推与内部 E* 自洽性
                # 由目标腕部指令位姿反算实际规范端位姿
                T_E_from_wrist = autolife_wrist_to_canonical(res_p[side]["T_B_robot_cmd"], side, reference=reference)
                dT_actual = compute_local_delta_se3(T_E0, T_E_from_wrist)  # 计算实际产生的局部 E* 增量
                err = se3_error(dT_actual, dT_gt)  # 与期望探针增量对比几何误差
                err_self = se3_error(res_p[side]["T_B_E_cmd"], T_E_from_wrist)  # 校验返回的 T_B_E_cmd 与腕部反算自洽
                probe_max_pos_m = max(probe_max_pos_m, err["pos_err_m"], err_self["pos_err_m"])  # 更新最大位置误差
                probe_max_rot_deg = max(probe_max_rot_deg, err["rot_err_deg"], err_self["rot_err_deg"])  # 更新最大旋转误差
                probe_max_grip_err = max(probe_max_grip_err, abs(res_p[side]["gripper_m"] - g_gt))  # 更新最大夹爪物理开度误差（米）

        ro = rollout_action_chunk_on_autolife(  # 在当前底座下按块锚定推演真实 20D 动作块
            T_wl, T_wr, chunk_arr, representation="chunk_anchored", reference=reference  # 传入初始双腕与参考点
        )
        chunk_max_pos_m = 0.0  # 真实块推演最大位置误差（米）
        chunk_max_rot_deg = 0.0  # 真实块推演最大旋转误差（度）
        chunk_max_grip_err = 0.0  # 真实块推演最大夹爪误差
        anchors_by_side = {"left": (T_wl, T_El0), "right": (T_wr, T_Er0)}  # 绑定双臂腕部与规范端初值锚点
        for side, (T_w_anchor, T_E0_anchor) in anchors_by_side.items():  # 核对双臂推演锚点及每一步动作
            err_w0 = se3_error(ro[side]["T_B_robot"][0], T_w_anchor)  # 校验推演第 0 帧腕部等于锚点
            err_e0 = se3_error(ro[side]["T_B_E"][0], T_E0_anchor)  # 校验推演第 0 帧 E* 等于锚点
            chunk_max_pos_m = max(chunk_max_pos_m, err_w0["pos_err_m"], err_e0["pos_err_m"])  # 计入锚点位置误差
            chunk_max_rot_deg = max(chunk_max_rot_deg, err_w0["rot_err_deg"], err_e0["rot_err_deg"])  # 计入锚点旋转误差
            for k in range(chunk_arr.shape[0]):  # 逐帧核对块内每一步动作增量
                # 从第 k+1 帧推演腕部位姿反算规范端 E* 位姿
                T_Ek = autolife_wrist_to_canonical(ro[side]["T_B_robot"][k + 1], side, reference=reference)
                dT_act = compute_local_delta_se3(T_E0_anchor, T_Ek)  # 计算相对第 0 帧锚点的实际增量
                dT_exp, g_exp = expected_chunk[k][side]  # 取出期望增量与夹爪目标
                err = se3_error(dT_act, dT_exp)  # 对比实际增量与期望增量
                err_self = se3_error(ro[side]["T_B_E"][k + 1], T_Ek)  # 校验推演返回 E* 与腕部反算一致
                chunk_max_pos_m = max(chunk_max_pos_m, err["pos_err_m"], err_self["pos_err_m"])  # 更新块最大位置误差
                chunk_max_rot_deg = max(chunk_max_rot_deg, err["rot_err_deg"], err_self["rot_err_deg"])  # 更新块最大旋转误差
                chunk_max_grip_err = max(chunk_max_grip_err, abs(ro[side]["gripper_m"][k] - g_exp))  # 更新块最大夹爪物理开度误差（米）

        ok = (  # 跨底座门禁阈值：位置 <1e-12 m、旋转 <1e-10°、夹爪 <1e-12
            max(probe_max_pos_m, chunk_max_pos_m) < 1e-12  # 探针与真实块最大位置误差均达皮米级
            and max(probe_max_rot_deg, chunk_max_rot_deg) < 1e-10  # 探针与真实块最大旋转误差 < 1e-10 度
            and max(probe_max_grip_err, chunk_max_grip_err) < 1e-12  # 探针与真实块最大夹爪误差 < 1e-12
        )
        all_ok = all_ok and ok  # 累积所有底座用例的通过状态
        case_reports.append(  # 记录当前底座姿态的详细验收数据
            {
                "base_pose": name,  # 底座姿态配置名称
                "status": "PASS" if ok else "FAIL",  # 当前底座验收状态
                "probe_6dir_max_pos_err_m": probe_max_pos_m,  # 6 方向探针最大位置误差（米）
                "probe_6dir_max_rot_err_deg": probe_max_rot_deg,  # 6 方向探针最大旋转误差（度）
                "probe_6dir_max_grip_err": probe_max_grip_err,  # 6 方向探针最大夹爪误差
                "real_chunk_max_pos_err_m": chunk_max_pos_m,  # 真实动作块最大位置误差（米）
                "real_chunk_max_rot_err_deg": chunk_max_rot_deg,  # 真实动作块最大旋转误差（度）
                "real_chunk_max_grip_err": chunk_max_grip_err,  # 真实动作块最大夹爪误差
            }
        )

    return {  # 返回门禁 3 汇总验收报告
        "status": "PASS" if all_ok else "FAIL",  # 全部 6 种底座通过才判 PASS
        "num_base_poses": len(case_reports),  # 测试底座姿态数量
        "chunk_steps": int(chunk_arr.shape[0]),  # 推演的真实动作块步数
        "cases": case_reports,  # 各底座姿态明细结果列表
    }


__all__ = [  # 显式导出本模块的公开与测试接口
    "_load_raw_episode_aligned_poses",  # 原始 episode 对齐加载函数
    "verify_base_frame_invariance",  # 门禁 3 跨底座不变性验证函数
    "verify_roundtrip_and_noise_stress",  # 门禁 1 & 2 往返与加噪压测函数
]
