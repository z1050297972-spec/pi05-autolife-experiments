"""Stage 3 门禁 4 & 总控：LeRobot Parquet 动作存储、导出器对齐与 ``robot_safety`` 桥接验收。"""

from __future__ import annotations  # 启用类型注解延迟求值

import math  # 提供离线合成轨迹所需的正余弦函数
from pathlib import Path  # 引入跨平台路径处理对象
from typing import Any  # 引入通用返回字典类型注解

import numpy as np  # 引入数组与数值统计库

from embodiment_specs import (
    get_autolife_T_robot_from_e_star as get_autolife_canonical_transform,
    validate_gripper_ref,
)
from policy_contract import (
    ACTION_20D_NAMES,
    apply_action_20d_to_autolife_wrists,
    compose_step_deltas_to_chunk_anchored,
    encode_chunk_anchored_actions_20d,
    rollout_action_chunk_on_autolife,
    unpack_bimanual_action_20d,
)
from robot_kinematics import load_urdf_kinematics
from se3_math import (
    invert_se3,
    make_validated_se3 as make_se3,
    pose9d_col_major_to_se3,
    quat_xyzw_to_rotmat,
    rpy_to_rotmat,
    se3_error,
    strict_rotmat_to_quat_xyzw as rotmat_to_quat_xyzw,
)
from verification.dataset_checks import (
    check_dataset_counts,
    dataset_gripper_limit,
    inter_hand_closure_errors,
    load_lerobot_parquet_episodes_strict,
    read_audit_metadata,
)
from verification.external_isolation import DEFAULT_ROBOT_SAFETY_PATH, load_pika_exporter_module, load_safety_submodule  # 导入外部 robot_safety 隔离加载器与默认路径
from verification.paths import DEFAULT_LEROBOT_DATASET, DEFAULT_RAW_EPISODE, PIKA_EXPORTER, URDF_PATH  # 导入仓库配置的导出器脚本与 URDF 默认路径
from verification.stage_audits.action_parquet_checks import (  # 导入 Parquet 与元数据清单校验子模块
    check_action_manifest,  # 核验 info/deploy_meta/chunk_stats 三份清单字段契约
    load_lerobot_parquet_episodes as _load_lerobot_parquet_episodes,  # 读取并按 episode 切分 Parquet 动作与状态序列
    verify_chunk_action_stats,  # 复算全量 chunk 动作统计量并对比 JSON 存储值
)
from verification.stage_audits.action_roundtrip_audit import (  # 导入往返精度与底座不变性审计子模块
    _load_raw_episode_aligned_poses,  # 读取原始采集 episode 对齐后的双臂 E* 位姿与夹爪序列
    verify_base_frame_invariance,  # 校验动作块在不同机器人底座位姿下的不变性
    verify_roundtrip_and_noise_stress,  # 校验无噪声往返双射及加噪 Gram-Schmidt 抗漂移能力
)

DEFAULT_PIKA_EXPORTER = PIKA_EXPORTER  # 默认 Pika 导出器脚本路径


def verify_lerobot_dataset_and_cross_contracts(  # 定义门禁 4 数据集与双端代码契约核验函数
    dataset_dir: Path,  # 待核验的 LeRobot 数据集根目录
    *,  # 以下参数强制以关键字传递
    reference: str = "pad_bbox_center",  # 夹爪规范系参考点名称
    robot_safety_path: Path | None = DEFAULT_ROBOT_SAFETY_PATH,  # 可选外部 robot_safety 模块路径（None 则跳过）
    pika_exporter_path: Path | None = DEFAULT_PIKA_EXPORTER,  # 可选外部 Pika 导出器脚本路径（None 则跳过）
) -> dict[str, Any]:  # 返回门禁 4 综合验收报告字典
    """门禁 4：核验 20D LeRobot Parquet 数据集、双清单元数据、chunk 统计量与双端代码契约一致。"""
    ds = Path(dataset_dir).resolve()  # 规范化数据集目录为绝对路径
    if not ds.is_dir():  # 确认数据集目录存在
        raise FileNotFoundError(f"LeRobot dataset directory not found: {ds}")  # 目录缺失时立即报错
    info, deploy_meta, chunk_stats, stats_meta, schema_ok, chunk_size, manifest_mismatches = check_action_manifest(
        *read_audit_metadata(ds)
    )
    loaded = load_lerobot_parquet_episodes_strict(ds)
    manifest_mismatches.extend(loaded["schema_mismatches"])
    episodes = loaded["episodes"]
    if not episodes:
        raise ValueError(f"No valid episodes found in Parquet dataset {ds}: {manifest_mismatches}")
    check_dataset_counts(info, stats_meta, episodes, manifest_mismatches)
    max_open_m = dataset_gripper_limit(deploy_meta, manifest_mismatches)
    manifest_ok = not manifest_mismatches

    all_composed: list[np.ndarray] = []  # 收集全量复算的 chunk_anchored 样本以重算统计量
    ep_summaries: list[dict[str, Any]] = []  # 收集各 episode 的验收明细
    parquet_ok = manifest_ok  # Parquet 总判定先以清单核验结果为初值

    for ep in episodes:  # 逐 episode 核验数值合法性、闭环一致性与推演等价性
        acts, states = ep["actions"], ep["states"]  # 取出当前 episode 的 20D 动作与状态序列
        L = acts.shape[0]  # 当前 episode 的总帧数
        finite_ok = bool(np.all(np.isfinite(acts)) and np.all(np.isfinite(states)))  # 检查动作与状态均无 NaN/Inf
        g_l, g_r, sg_l, sg_r = acts[:, 9], acts[:, 19], states[:, 9], states[:, 19]  # 提取左右臂动作与状态中的物理夹爪开度（米）
        grip_hi = max_open_m + 1e-6
        grip_ok = bool(  # 检查所有夹爪物理开度落在合法区间 [0, max_open_m]
            np.all((g_l >= 0.0) & (g_l <= grip_hi) & (g_r >= 0.0) & (g_r <= grip_hi))  # 动作夹爪越界检查
            and np.all((sg_l >= 0.0) & (sg_l <= grip_hi) & (sg_r >= 0.0) & (sg_r <= grip_hi))  # 状态夹爪越界检查
        )
        next_idx = np.minimum(np.arange(L, dtype=np.int64) + 1, L - 1)  # 构造 t+1 索引，末帧钳制到自身实现零动作填充
        max_grip_state_err = float(max(np.max(np.abs(g_l - sg_l[next_idx])), np.max(np.abs(g_r - sg_r[next_idx]))))  # 计算动作夹爪与下一帧状态夹爪的最大偏差
        grip_state_aligned_ok = max_grip_state_err < 1e-5  # 校验夹爪动作-状态时间对齐误差低于 1e-5

        T_st_l = [pose9d_col_major_to_se3(states[t, 0:9]) for t in range(L)]  # 将左臂每帧 9D 状态转为 SE(3) 位姿
        T_st_r = [pose9d_col_major_to_se3(states[t, 10:19]) for t in range(L)]  # 将右臂每帧 9D 状态转为 SE(3) 位姿
        H_series = [invert_se3(T_st_l[t]) @ T_st_r[t] for t in range(L)]  # 计算每帧双臂间相对位姿 H_t = T_l^{-1} T_r
        max_inter_arm_pos_m, max_inter_arm_rot_deg = inter_hand_closure_errors(H_series, acts)
        inter_arm_closure_ok = max_inter_arm_pos_m < 1e-4 and max_inter_arm_rot_deg < 1e-2  # 判定闭环误差是否低于 0.1 mm 与 0.01°

        last_u = unpack_bimanual_action_20d(acts[-1], max_open_m=max_open_m)  # 解包末帧双臂动作增量
        last_l_err = se3_error(last_u["left"][0], np.eye(4))  # 测量末帧左臂增量相对单位矩阵误差
        last_r_err = se3_error(last_u["right"][0], np.eye(4))  # 测量末帧右臂增量相对单位矩阵误差
        last_id_ok = (  # 校验末帧填充动作为严格单位变换 SE(3)
            max(last_l_err["pos_err_m"], last_r_err["pos_err_m"]) < 1e-6  # 末帧平移误差阈值 1 µm
            and max(last_l_err["rot_err_deg"], last_r_err["rot_err_deg"]) < 1e-4  # 末帧旋转误差阈值 1e-4°
        )

        for t0 in range(L):  # 遍历每个起始帧构建完整 chunk_size 窗口
            idxs = [min(t0 + k, L - 1) for k in range(chunk_size)]  # 越界帧按末帧重复填充
            all_composed.append(
                compose_step_deltas_to_chunk_anchored(acts[idxs], max_open_m=max_open_m).astype(np.float32)
            )  # 累乘为 chunk_anchored 并转 float32 以匹配训练存储

        t_chk = min(L // 3, max(0, L - chunk_size))  # 选取约 1/3 处作为两种动作表征等价性抽检起点
        win = acts[[min(t_chk + k, L - 1) for k in range(chunk_size)]]  # 截取该起点对应的 step_delta 动作窗口
        comp_win = compose_step_deltas_to_chunk_anchored(win, max_open_m=max_open_m)  # 将窗口转为等价的 chunk_anchored 表征
        ro_step = rollout_action_chunk_on_autolife(  # 以单位起点推演 step_delta 动作窗口
            np.eye(4), np.eye(4), win, representation="step_delta", reference=reference, max_open_m=max_open_m
        )
        ro_chunk = rollout_action_chunk_on_autolife(  # 以相同起点推演 chunk_anchored 动作窗口
            np.eye(4), np.eye(4), comp_win, representation="chunk_anchored", reference=reference, max_open_m=max_open_m
        )
        max_sc_pos = max_sc_rot = max_sc_grip = 0.0  # 初始化两种表征推演的最大位置、旋转与夹爪偏差
        for side in ("left", "right"):  # 分别核验左右臂推演结果
            for k in range(1, len(ro_step[side]["T_B_E"])):  # 跳过第 0 步初始位姿，逐帧对比推演位姿
                e = se3_error(ro_step[side]["T_B_E"][k], ro_chunk[side]["T_B_E"][k])  # 计算第 k 步规范指尖系位姿误差
                max_sc_pos = max(max_sc_pos, e["pos_err_m"])  # 更新最大推演位置偏差（米）
                max_sc_rot = max(max_sc_rot, e["rot_err_deg"])  # 更新最大推演旋转偏差（度）
            for g_s, g_c in zip(ro_step[side]["gripper_m"], ro_chunk[side]["gripper_m"]):  # 逐帧对比两种表征的物理夹爪开度（米）
                max_sc_grip = max(max_sc_grip, abs(g_s - g_c))  # 更新最大夹爪数值偏差

        ep_ok = (  # 汇总当前 episode 的全部硬性验收条件
            finite_ok  # 全量数值有限
            and grip_ok  # 夹爪开合度合法
            and grip_state_aligned_ok  # 夹爪动作与下一帧状态对齐
            and inter_arm_closure_ok  # 双臂相对位姿闭环一致
            and last_id_ok  # 末帧为单位动作填充
            and max_sc_pos < 1e-12  # 两种表征推演位置差低于 1e-12 m
            and max_sc_rot < 1e-10  # 两种表征推演旋转差低于 1e-10°
            and max_sc_grip < 1e-12  # 两种表征推演夹爪差低于 1e-12
        )
        parquet_ok = parquet_ok and ep_ok  # 与操作合并当前 episode 判定到总结果
        ep_summaries.append(  # 记录当前 episode 量化指标与状态摘要
            {
                "episode_index": ep["episode_index"],  # episode 编号
                "n_frames": L,  # episode 帧数
                "status": "PASS" if ep_ok else "FAIL",  # 单 episode 通过/失败状态
                "left_grip_range_01": [round(float(g_l.min()), 4), round(float(g_l.max()), 4)],  # 左夹爪动作值范围
                "right_grip_range_01": [round(float(g_r.min()), 4), round(float(g_r.max()), 4)],  # 右夹爪动作值范围
                "action_vs_next_state_gripper_max_err": max_grip_state_err,  # 动作-下一帧状态夹爪最大误差
                "inter_arm_closure_max_pos_err_m": max_inter_arm_pos_m,  # 双臂闭环最大位置误差（米）
                "inter_arm_closure_max_rot_err_deg": max_inter_arm_rot_deg,  # 双臂闭环最大旋转误差（度）
                "final_frame_identity_pos_err_m": max(last_l_err["pos_err_m"], last_r_err["pos_err_m"]),  # 末帧单位位姿最大平移误差（米）
                "final_frame_identity_rot_err_deg": max(last_l_err["rot_err_deg"], last_r_err["rot_err_deg"]),  # 末帧单位位姿最大旋转误差（度）
                "step_vs_chunk_rollout_max_pos_err_m": max_sc_pos,  # step/chunk 推演最大位置差（米）
                "step_vs_chunk_rollout_max_rot_err_deg": max_sc_rot,  # step/chunk 推演最大旋转差（度）
                "step_vs_chunk_rollout_max_grip_err": max_sc_grip,  # step/chunk 推演最大夹爪差
            }
        )

    flat_chunks = np.vstack(all_composed).astype(np.float64)  # 展平所有 chunk 样本并升为 float64 以精确复算统计量
    stats_ok, stat_diffs, stats_mismatches = verify_chunk_action_stats(flat_chunks, chunk_stats, stats_meta)  # 复算均值/分位数等统计量并核对 JSON

    ep0_acts = episodes[0]["actions"]  # 取首个 episode 的动作序列用于跨端代码对齐抽检
    L0 = ep0_acts.shape[0]  # 记录首个 episode 的帧数

    exporter_check: dict[str, Any] = {"status": "SKIPPED"}  # 默认将 Pika 导出器对齐状态置为跳过
    if pika_exporter_path is not None:  # 若提供导出器脚本路径则执行一致性核验
        exp_path = Path(pika_exporter_path).resolve()  # 规范化导出器脚本为绝对路径
        mod = load_pika_exporter_module(exp_path)
        t_exp = min(100, max(0, L0 - chunk_size))
        sample_win = ep0_acts[np.minimum(t_exp + np.arange(chunk_size), L0 - 1)]
        if mod.compose_step_deltas_to_chunk_anchored is compose_step_deltas_to_chunk_anchored:
            # 默认导出器复用同一编码器，需以独立的齐次矩阵连乘作为对照。
            from data_pipeline.umi_strip.verify import independent_se3_chain_reference

            ours = independent_se3_chain_reference(sample_win, max_open_m=max_open_m)
            theirs = mod.compose_step_deltas_to_chunk_anchored(sample_win, max_open_m=max_open_m)
        else:
            ours = compose_step_deltas_to_chunk_anchored(sample_win, max_open_m=max_open_m)
            theirs = np.asarray(mod.compose_step_deltas_to_chunk_anchored(sample_win), dtype=np.float64)
        max_abs = float(np.max(np.abs(ours - theirs)))  # 计算两端输出矩阵元素的最大绝对偏差
        exp_ok = max_abs < 1e-6  # 判定导出器与 Stage 3 误差是否低于 1e-6
        exporter_check = {  # 组装导出器对齐核验明细
            "status": "PASS" if exp_ok else "FAIL",  # 导出器一致性结论
            "exporter_path": str(exp_path),  # 实际核验的导出器路径
            "anchor_index": t_exp,  # 抽检动作块锚点帧索引
            "chunk_steps": chunk_size,  # 抽检动作块长度（步数）
            "max_abs_diff_vs_stage3": max_abs,  # 与 Stage 3 实现的最大绝对差
        }
        parquet_ok = parquet_ok and exp_ok  # 将导出器核验结果并入总判定

    safety_check: dict[str, Any] = {"status": "SKIPPED"}  # 默认将 robot_safety 适配层对齐状态置为跳过
    if robot_safety_path is not None:  # 若提供外部 robot_safety 路径则执行解码核验
        s_path = Path(robot_safety_path).resolve()  # 规范化外部安全模块路径
        with load_safety_submodule(s_path, None) as (safety_mod, resolved_mod_file):  # 在隔离上下文中导入外部安全适配模块
            T_re_l = get_autolife_canonical_transform("left", reference=reference)  # 获取左臂腕部到规范指尖系 E* 外参
            T_re_r = get_autolife_canonical_transform("right", reference=reference)  # 获取右臂腕部到规范指尖系 E* 外参
            adapter = safety_mod.CanonicalEStar20DAdapter(  # 实例化 Stage 5 20D 规范指尖系动作适配器
                T_left_robot_from_e_star=T_re_l,  # 注入左臂 T_{robot<-E*} 外参
                T_right_robot_from_e_star=T_re_r,  # 注入右臂 T_{robot<-E*} 外参
            )
            kin = load_urdf_kinematics(URDF_PATH)  # 加载 Autolife URDF 运动学模型
            q_reach = {"Joint_Left_Elbow": 90.0, "Joint_Right_Elbow": -90.0}  # 设定非奇异双肘弯曲姿态（度）用于 FK 采样
            T_wl0 = kin.fk("Link_Left_Wrist_Lower_to_Gripper", q_reach, base_link="Link_Zero_Point")  # 计算基座系下左腕初始位姿
            T_wr0 = kin.fk("Link_Right_Wrist_Lower_to_Gripper", q_reach, base_link="Link_Zero_Point")  # 计算基座系下右腕初始位姿
            obs = safety_mod.RobotObservation(  # 构造模拟机器人观测对象作为锚点与当前状态
                ts_ns=1_000_000_000,  # 模拟时间戳 1 秒（纳秒）
                left_pos=T_wl0[:3, 3].copy(),  # 左腕当前位置（米）
                left_quat_xyzw=rotmat_to_quat_xyzw(T_wl0[:3, :3]),  # 左腕当前姿态 xyzw 四元数
                right_pos=T_wr0[:3, 3].copy(),  # 右腕当前位置（米）
                right_quat_xyzw=rotmat_to_quat_xyzw(T_wr0[:3, :3]),  # 右腕当前姿态 xyzw 四元数
                left_gripper_01=0.5,  # 左夹爪当前归一化开合度
                right_gripper_01=0.5,  # 右夹爪当前归一化开合度
            )
            cfg = safety_mod.SafetyConfig(active_arms=("left", "right"))  # 启用双臂联动安全配置
            t_s5 = min(120, max(0, L0 - chunk_size))  # 优先选第 120 帧作为安全适配器抽检锚点
            sample_chunk = compose_step_deltas_to_chunk_anchored(  # 合成用于测试的 chunk_anchored 动作块
                ep0_acts[[min(t_s5 + k, L0 - 1) for k in range(chunk_size)]]  # 按窗口截取并在末帧重复填充
            )
            probe_k = min(24, chunk_size - 1)  # 选取动作块中后段第 24 步（或末步）做单步解码比对
            raw_act = sample_chunk[probe_k]  # 取出待比对的 20D 原始动作向量
            s5_targets, s5_diags = adapter.decode_step_with_diagnostics(  # 调用 Stage 5 安全适配器解码目标位姿与诊断
                raw_act, anchor_obs=obs, current_obs=obs, active_arms=("left", "right"), config=cfg,  # 以同一观测作为锚点与当前状态
            )
            s3_targets = apply_action_20d_to_autolife_wrists(T_wl0, T_wr0, raw_act, reference=reference)  # 调用本仓库 Stage 3 参考函数解码腕部目标
            max_p = max_r = max_g = 0.0  # 初始化双端解码的最大位置、旋转与夹爪差
            for side in ("left", "right"):
                T_s5 = make_se3(
                    quat_xyzw_to_rotmat(s5_diags[side].raw_target_quat_xyzw, norm_metric="l2"),
                    s5_diags[side].raw_target_pos,
                )
                e = se3_error(T_s5, s3_targets[side]["T_B_robot_cmd"])  # 对比 Stage 5 与 Stage 3 解码的腕部 SE(3) 位姿
                max_p = max(max_p, e["pos_err_m"])  # 更新最大腕部位置误差（米）
                max_r = max(max_r, e["rot_err_deg"])  # 更新最大腕部旋转误差（度）
                max_g = max(max_g, abs(float(s5_targets[side][2]) - s3_targets[side]["gripper_01"]))  # 更新最大夹爪指令误差
        s5_ok = max_p < 1e-12 and max_r < 1e-10 and max_g < 1e-12  # 判定两端数值精度是否达到机器精度级一致
        safety_check = {  # 组装安全适配器对齐核验明细
            "status": "PASS" if s5_ok else "FAIL",  # 安全适配器对齐结论
            "safety_interface_path": str(s_path),  # 传入的外部安全接口路径
            "resolved_module_file": str(resolved_mod_file),  # 实际加载解析到的模块文件路径
            "anchor_index": t_s5,  # 抽检锚点帧索引
            "probe_step_index": probe_k,  # 动作块内抽检步索引
            "wrist_pos_diff_m": max_p,  # 双端腕部位置差（米）
            "wrist_rot_diff_deg": max_r,  # 双端腕部旋转差（度）
            "gripper_diff": max_g,  # 双端夹爪数值差
        }
        parquet_ok = parquet_ok and s5_ok  # 将安全适配器核验结果并入总判定

    overall_ok = parquet_ok and stats_ok and manifest_ok  # 综合数据集、统计复算与清单契约得出最终状态
    return {  # 返回门禁 4 结构化验收报告
        "status": "PASS" if overall_ok else "FAIL",  # 门禁 4 最终通过状态
        "dataset_dir": str(ds),  # 数据集绝对路径
        "action_schema_matches_20d": schema_ok,  # 动作列名与维度是否匹配 20D 规范
        "manifest_contract_passed": manifest_ok,  # 清单元数据是否全部一致
        "manifest_mismatches": manifest_mismatches,  # 清单不一致项列表
        "deploy_meta_action_semantics": deploy_meta.get("action_semantics"),  # 部署元数据声明的动作语义
        "deploy_meta_chunk_representation": deploy_meta.get("action_chunk_representation"),  # 部署元数据声明的动作块表征
        "deploy_meta_parquet_storage": deploy_meta.get("parquet_action_storage"),  # 部署元数据声明的 Parquet 存储格式
        "deploy_meta_rotation_6d_order": deploy_meta.get("rotation_6d_order"),  # 部署元数据声明的 6D 旋转排列顺序
        "stats_meta_chunk_representation": stats_meta.get("action_chunk_representation"),  # 统计元数据声明的动作块表征
        "stats_meta_rotation_6d_order": stats_meta.get("rotation_6d_order"),  # 统计元数据声明的 6D 旋转排列顺序
        "chunk_size": chunk_size,  # 校验使用的动作块步数
        "num_episodes": len(episodes),  # 实际核验的 episode 总数
        "total_chunk_samples_verified": int(flat_chunks.shape[0]),  # 参与统计复算的 chunk 样本总行数
        "chunk_stats_max_abs_diffs": stat_diffs,  # 复算统计量与 JSON 存储值的最大绝对差
        "chunk_stats_mismatches": stats_mismatches,  # 统计量超差项列表
        "chunk_stats_recompute_passed": stats_ok,  # 统计量复算是否通过
        "episodes": ep_summaries,  # 各 episode 详细指标列表
        "pika_exporter_parity": exporter_check,  # Pika 导出器对齐结果
        "stage5_safety_adapter_parity": safety_check,  # Stage 5 安全适配器对齐结果
    }


def verify_stage_3_action_alignment(  # 定义 Stage 3 离线闭环验收总控函数
    *,  # 所有参数强制以关键字传递
    urdf_path: Path = URDF_PATH,  # 机器人 URDF 文件路径
    reference: str = "pad_bbox_center",  # 夹爪规范系参考点
    raw_episode_dir: Path | None = DEFAULT_RAW_EPISODE,  # 原始 Pika episode 目录（None 需显式开启合成模式）
    lerobot_dataset_dir: Path | None = DEFAULT_LEROBOT_DATASET,  # LeRobot 数据集目录（None 需显式开启合成模式）
    chunk_size: int = 50,  # 动作块长度（默认 50 步）
    allow_offline_synthetic: bool = False,  # 是否允许在缺失真实数据时回退到合成轨迹或跳过数据集核验
) -> dict[str, Any]:  # 返回 Stage 3 总验收报告字典
    """执行 Stage 3 全套闭环验收（无噪声往返 + 加噪 Gram-Schmidt + 跨底座不变性 + 跨端契约核验）。"""
    urdf_path = Path(urdf_path).resolve()  # 规范化 URDF 路径
    valid_ref = validate_gripper_ref(reference)  # 校验并返回合法参考点名称

    if raw_episode_dir is not None:  # 优先使用真实采集 episode 轨迹
        raw_path = Path(raw_episode_dir).resolve()  # 规范化原始 episode 目录
        if not raw_path.is_dir():  # 确认原始目录存在
            raise FileNotFoundError(f"Raw episode directory not found: {raw_path}")  # 缺失时显式报错
        raw = _load_raw_episode_aligned_poses(raw_path)  # 加载对齐后的双臂世界系 E* 位姿与夹爪序列
        T_W_El, T_W_Er, g_l, g_r = raw["T_W_El"], raw["T_W_Er"], raw["g_l_01"], raw["g_r_01"]  # 解包双臂轨迹与夹爪 [0, 1]
        traj_source = str(raw["episode_dir"])  # 记录真实轨迹来源路径
    else:  # 未指定真实 episode 时的保护逻辑
        if not allow_offline_synthetic:  # 禁止未显式授权就静默回退到假轨迹
            raise ValueError(  # 抛出显式参数错误提示需要 opt-in
                "raw_episode_dir is None; pass allow_offline_synthetic=True to explicitly opt into synthetic fallback."  # 提示启用 allow_offline_synthetic=True
            )
        L = 120  # 合成轨迹总帧数（120 帧）
        ts = np.linspace(0.0, 4.0, L)  # 在 [0, 4] 秒内均匀采样时间轴
        T_W_El, T_W_Er, g_l, g_r = [], [], [], []  # 初始化左右臂合成位姿与夹爪列表
        for t in ts:  # 生成平滑连续的 3D 双臂正弦演示轨迹
            Rl = rpy_to_rotmat(0.3 * math.sin(t), 0.25 * math.cos(t), 0.6 * t)  # 构造左臂随时间平滑变化的旋转矩阵（弧度）
            Rr = rpy_to_rotmat(-0.25 * math.cos(t), 0.3 * math.sin(t), -0.5 * t)  # 构造右臂随时间平滑变化的旋转矩阵（弧度）
            T_W_El.append(make_se3(Rl, [0.2 + 0.1 * math.sin(t), 0.15 + 0.08 * math.cos(t), 0.1 + 0.05 * math.sin(2 * t)]))  # 合成左臂世界系 SE(3) 位姿（米）
            T_W_Er.append(make_se3(Rr, [0.2 + 0.09 * math.cos(t), -0.15 + 0.08 * math.sin(t), 0.12 + 0.04 * math.cos(2 * t)]))  # 合成右臂世界系 SE(3) 位姿（米）
            g_l.append(0.045 + 0.036 * math.sin(t))  # 合成左夹爪物理开度（范围 [0.009, 0.081] m）
            g_r.append(0.045 - 0.036 * math.cos(t))  # 合成右夹爪物理开度（范围 [0.009, 0.081] m）
        traj_source = "synthetic_bimanual_120f"  # 标记轨迹来源为离线合成 120 帧数据

    rt_report = verify_roundtrip_and_noise_stress(T_W_El, g_l, T_W_Er, g_r, chunk_size=chunk_size)  # 执行往返双射与加噪 Gram-Schmidt 抗漂移测试
    t0_inv = min(len(T_W_El) // 4, max(0, len(T_W_El) - chunk_size - 1))  # 选取约 1/4 处作为跨底座不变性测试锚点
    sample_chunk = encode_chunk_anchored_actions_20d(  # 编码用于不变性校验的样本动作块
        T_W_El, g_l, T_W_Er, g_r, start_idx=t0_inv, chunk_size=chunk_size  # 传入双臂轨迹、起始索引与动作块步数
    )
    inv_report = verify_base_frame_invariance(sample_chunk, urdf_path=urdf_path, reference=valid_ref)  # 检验同一动作块在多组底座位姿下的相对几何不变性

    if lerobot_dataset_dir is not None:  # 若提供 LeRobot 数据集目录则执行门禁 4
        ds_path = Path(lerobot_dataset_dir).resolve()  # 规范化数据集绝对路径
        if not ds_path.is_dir():  # 确认数据集目录存在
            raise FileNotFoundError(f"LeRobot dataset directory not found: {ds_path}")  # 缺失时显式报错
        ds_report = verify_lerobot_dataset_and_cross_contracts(ds_path, reference=valid_ref)  # 执行 Parquet 与双端契约核验
    else:  # 未指定数据集目录时的保护逻辑
        if not allow_offline_synthetic:  # 禁止未授权跳过数据集校验
            raise ValueError(  # 抛出显式参数错误
                "lerobot_dataset_dir is None; pass allow_offline_synthetic=True to explicitly skip dataset verification."  # 提示启用 allow_offline_synthetic=True
            )
        ds_report = {"status": "SKIPPED", "reason": "offline_synthetic_opt_in"}  # 显式记录离线合成模式下跳过数据集核验

    all_ok = (  # 综合三项子门禁判定 Stage 3 是否全部通过
        rt_report["status"] == "PASS"  # 往返与抗噪压力测试通过
        and inv_report["status"] == "PASS"  # 跨底座不变性测试通过
        and (ds_report["status"] == "PASS" or (allow_offline_synthetic and ds_report["status"] == "SKIPPED"))  # 数据集核验通过或经显式授权跳过
    )
    return {  # 返回 Stage 3 总验收报告
        "stage": "3",  # 阶段编号
        "overall_status": "PASS" if all_ok else "FAIL",  # Stage 3 综合状态
        "offline_synthetic_mode": bool(  # 标记本次运行是否处于离线合成/跳过模式
            allow_offline_synthetic and (raw_episode_dir is None or lerobot_dataset_dir is None)  # 仅在显式允许且任一真实源缺失时为 True
        ),
        "reference": valid_ref,  # 实际使用的夹爪参考点
        "urdf_path": str(urdf_path),  # 实际使用的 URDF 绝对路径
        "trajectory_source": traj_source,  # 轨迹数据来源描述
        "action_schema": list(ACTION_20D_NAMES),  # 20D 动作字段名清单
        "roundtrip_and_noise": rt_report,  # 往返与加噪压力测试报告
        "base_frame_invariance": inv_report,  # 跨底座不变性报告
        "lerobot_dataset_and_contracts": ds_report,  # LeRobot 数据集与跨端契约报告
    }


__all__ = [  # 显式导出本模块公共符号（含被测试/CLI 复用的辅助符号）
    "DEFAULT_LEROBOT_DATASET",  # 默认 LeRobot 数据集路径
    "DEFAULT_PIKA_EXPORTER",  # 默认 Pika 导出器路径
    "DEFAULT_RAW_EPISODE",  # 默认原始 episode 路径
    "DEFAULT_ROBOT_SAFETY_PATH",  # 默认 robot_safety 模块路径
    "_load_lerobot_parquet_episodes",  # 透传 Parquet episode 加载辅助函数
    "verify_lerobot_dataset_and_cross_contracts",  # 门禁 4 数据集与双端契约核验函数
    "verify_stage_3_action_alignment",  # Stage 3 总控验收函数
]
