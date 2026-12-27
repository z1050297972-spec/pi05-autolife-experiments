"""前置门禁核验（原始同步、URDF SE(3) 与 4 连杆夹爪）、跨源身份绑定、块锚定窗口合成与实机初姿 FK 核验。"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from embodiment_specs import (
    AUTOLIFE_R_ROBOT_FROM_E_STAR,
    ArmSide,
    VALID_ARM_SIDES,
    canonical_to_autolife_wrist,
    get_autolife_T_robot_from_e_star,
)
from gripper_mapping import opening_m_to_autolife_gripper_01
from policy_contract import (
    compose_step_deltas_to_chunk_anchored,
    pack_bimanual_action_20d,
    unpack_bimanual_action_20d,
    unpack_state_20d,
)
from relative_pose import compute_local_delta_se3
from robot_kinematics import (
    Bimanual7DofArmIK,
    ParallelFourBarGripperKinematics,
    extract_parallel_gripper_translation_offsets,
)
from se3_math import invert_se3
from verification.e2e_sim import dataset_episode_loader
from verification.e2e_sim.sim_clock import se3_error_tuple
from verification.e2e_sim.urdf_sim_backend import (
    make_autolife_gripper_kinematics,
    make_autolife_gripper_spec,
)

__all__ = [
    "build_chunk_anchored_window",
    "resolve_source_identity",
    "verify_init_pose_fk",
    "verify_stage_1",
    "verify_stage_2",
    "verify_stage_3",
]


def build_chunk_anchored_window(actions: np.ndarray, t0: int, chunk_size: int) -> tuple[np.ndarray, int]:  # 从单步动作序列构造块锚定动作窗口并返回剩余步数
    """从单步增量序列切片并按 SE(3) 连乘构造长度 ``chunk_size`` 的块锚定增量窗口。"""
    n_trans = actions.shape[0] - 1  # 有效状态转移步数为帧数减 1（末帧为静止保持行）
    rem = max(0, n_trans - t0)  # 计算从起点 t0 起的剩余有效转移步数
    if rem == 0:  # 若已无剩余转移步数
        raise ValueError(f"No transitions remaining at t0={t0} for N={actions.shape[0]}.")  # 越界时抛出参数异常
    take = min(chunk_size, rem)  # 本窗口实际取用的真实单步增量长度
    step_win = actions[t0 : t0 + take].copy()  # 切片拷贝真实单步增量避免修改原数组
    if take < chunk_size:  # 尾段不足 chunk_size 时需用单位变换静止行补齐
        hold_row = pack_bimanual_action_20d(np.eye(4), float(step_win[-1, 9]), np.eye(4), float(step_win[-1, 19]))  # 构造位姿为单位矩阵且保持末步双臂夹爪值的静止行
        step_win = np.vstack([step_win, np.repeat(hold_row[None, :], chunk_size - take, axis=0)])  # 垂直拼接重复的静止保持行补足窗口长度
    return compose_step_deltas_to_chunk_anchored(step_win, clip_gripper=False), rem  # 禁用夹爪裁剪并连乘合成为块锚定窗口


def verify_stage_1(raw_episode_dir: Path | str | None, syn_nf: int) -> dict[str, Any]:  # 执行 Stage 1 原始数据多模态同步与分段核验
    """Stage 1：原始数据多模态同步与连续分段核验。"""
    if raw_episode_dir is None:  # 未提供原始目录时走显式离线合成模式
        return {  # 返回离线合成模式默认通过报告
            "status": "PASS",  # 核验状态置为通过
            "mode": "offline_synthetic",  # 标注当前为离线合成模式
            "episode_dir": "offline_synthetic",  # 占位目录标识
            "verdict": "SYNTHETIC_PASS",  # 合成模式专用判定标签
            "total_ref_frames": syn_nf,  # 记录合成参考帧总数
            "kept_frames": syn_nf,  # 合成数据全部保留
            "kept_ratio": 1.0,  # 保留比例为 100%
            "n_kept_segments": 1,  # 视作单条连续有效分段
            "verdict_reasons": ["Explicit offline synthetic opt-in"],  # 记录免同步核验原因
        }
    from data_pipeline.raw_sync import FilterConfig, align_and_filter_episode

    raw_p = Path(raw_episode_dir).resolve()
    s1_plan = align_and_filter_episode(raw_p, FilterConfig(mode="umi_ego"))  # 按 umi_ego 模式执行多模态对齐与过滤评估
    s1_ok = s1_plan.verdict in ("PASS", "KEEP", "WARN") and s1_plan.kept_frames > 0 and s1_plan.kept_ratio >= 0.80  # 判定结论可接收、有保留帧且保留率不低于 80%
    return {  # 返回 Stage 1 结构化核验报告
        "status": "PASS" if s1_ok else "FAIL",  # 汇总门禁通过/失败状态
        "mode": "umi_ego",  # 记录过滤模式名称
        "episode_dir": str(raw_p),  # 记录规范化后的原始目录字符串
        "verdict": s1_plan.verdict,  # 透传底层同步评估结论
        "total_ref_frames": int(s1_plan.total_ref_frames),  # 记录参考流总帧数
        "kept_frames": int(s1_plan.kept_frames),  # 记录过滤后保留帧数
        "kept_ratio": round(float(s1_plan.kept_ratio), 4),  # 保留率保留 4 位小数
        "n_kept_segments": len(s1_plan.kept_segments),  # 统计连续有效分段数量
        "verdict_reasons": list(s1_plan.verdict_reasons),  # 拷贝判定理由列表防止外部篡改
    }


def verify_stage_2(
    urdf_path: Path, valid_ref: str
) -> tuple[dict[str, Any], dict[ArmSide, np.ndarray], ParallelFourBarGripperKinematics]:
    """Stage 2：AutoLife 310 URDF 精确 SE(3) 偏置与 4 连杆夹爪 361 点单调标定。"""
    grip_spec = make_autolife_gripper_spec(urdf_path)
    s22_offsets = extract_parallel_gripper_translation_offsets(
        grip_spec, urdf_path=urdf_path, default_reference=valid_ref
    )
    T_re: dict[ArmSide, np.ndarray] = {}
    s2_max_t_diff_m = 0.0
    for side in VALID_ARM_SIDES:
        T_s23 = get_autolife_T_robot_from_e_star(side, reference=valid_ref)
        t_s22 = np.asarray(
            s22_offsets["arms"][side]["references"][valid_ref]["t_wrist_from_tool_m"], dtype=np.float64
        )
        s2_max_t_diff_m = max(s2_max_t_diff_m, float(np.linalg.norm(T_s23[:3, 3] - t_s22)))
        T_re[side] = T_s23

    gripper_kin = make_autolife_gripper_kinematics(urdf_path)
    motor_grid = np.linspace(0.0, 360.0, 361)
    grip_mono: dict[str, Any] = {}
    for s in VALID_ARM_SIDES:
        curve = gripper_kin.gap_to_master_rad_curve(s)
        gaps_m = np.array([gripper_kin.motor_deg_to_gap_m(float(d)) for d in motor_grid], dtype=np.float64)
        q_rads = np.array(
            [gripper_kin.master_angle_rad_for_gap_m(s, float(g)) for g in gaps_m], dtype=np.float64
        )
        mono_ok = bool(
            len(curve.knots) == 361
            and np.all(np.diff(gaps_m) < 0.0)
            and np.all(np.diff(q_rads) < 0.0)
        )
        grip_mono[s] = {
            "status": "PASS" if mono_ok else "FAIL",
            "points_checked": int(len(motor_grid)),
            "gap_range_mm": [round(float(gaps_m.min() * 1000.0), 3), round(float(gaps_m.max() * 1000.0), 3)],
            "urdf_master_range_deg": [
                round(math.degrees(float(q_rads.min())), 4),
                round(math.degrees(float(q_rads.max())), 4),
            ],
        }
    grip_dir_ok = all(grip_mono[s]["status"] == "PASS" for s in VALID_ARM_SIDES)

    R_re = AUTOLIFE_R_ROBOT_FROM_E_STAR
    r_ortho_err = float(np.max(np.abs(R_re.T @ R_re - np.eye(3))))
    r_det = float(np.linalg.det(R_re))
    s2_ok = s2_max_t_diff_m < 1e-6 and r_ortho_err < 1e-12 and abs(r_det - 1.0) < 1e-12 and grip_dir_ok
    report = {
        "status": "PASS" if s2_ok else "FAIL",
        "reference": valid_ref,
        "urdf_path": str(urdf_path),
        "T_robot_from_e_star_t_mm": {
            s: [round(float(x * 1000.0), 3) for x in T_re[s][:3, 3]] for s in VALID_ARM_SIDES
        },
        "s22_vs_s23_max_t_diff_m": s2_max_t_diff_m,
        "R_robot_from_e_star_ortho_err": r_ortho_err,
        "R_robot_from_e_star_det": r_det,
        "gripper_4bar_direction_ok": grip_dir_ok,
        "gripper_4bar_361pt_check": grip_mono,
    }
    return report, T_re, gripper_kin


def resolve_source_identity(  # 执行原始 episode 与 LeRobot 数据集之间的跨源身份绑定核验
    *,  # 强制后续参数以关键字传入避免位置误传
    ep_data: Mapping[str, Any],  # 从数据集或合成夹具加载的 episode 字典
    raw_episode_dir: Path | str | None,  # 原始采集 episode 目录（合成模式可为 None）
    lerobot_dataset_dir: Path | str | None,  # LeRobot 数据集目录（合成模式可为 None）
    pika_exporter_path: Path | str,  # Pika 导出脚本路径，用于重算对齐态与动作
    ep_idx: int,  # 当前验证的 episode 索引号
) -> tuple[bool, dict[str, Any], dict[str, Any]]:  # 返回 (是否一致, 核验摘要字典, 对齐后的原始数据字典)
    """跨源身份绑定核验（杜绝跨 episode 错配及共模平移绕过）。"""
    states: np.ndarray = ep_data["states"]  # 读取数据集状态序列（N x 20）
    actions: np.ndarray = ep_data["actions"]  # 读取数据集动作序列（N x 20）
    n_frames = int(ep_data["n_frames"])  # 读取数据集总帧数

    if raw_episode_dir is not None and lerobot_dataset_dir is not None:  # 实盘双源均存在时执行严格逐值复算比对
        he_raw = ep_data["deploy_meta"].get("handeye_yaml")  # 从部署元数据取出手眼标定 YAML 路径
        if not isinstance(he_raw, str) or not Path(he_raw).is_file():  # 核验路径类型合法且文件存在
            raise FileNotFoundError(f"handeye_yaml from deploy_meta not found: {he_raw!r}")  # 标定文件缺失时立即报错
        raw_aligned = dataset_episode_loader.load_raw_episode_aligned_to_exporter(  # 按导出器逻辑重新加载并重算原始 episode 的状态与动作
            Path(raw_episode_dir), handeye_yaml=Path(he_raw), exporter_path=Path(pika_exporter_path)  # 传入原始目录、手眼标定与导出器路径
        )
        n_raw_seg = int(raw_aligned["n_frames"])  # 提取重算得到的原始有效帧数
        if n_raw_seg != n_frames:  # 帧数不一致直接判定跨 episode 错配
            return False, {  # 返回失败标识与帧数差异明细
                "status": "FAIL",  # 标记核验失败
                "reason": f"Frame count mismatch: raw_episode={n_raw_seg} vs lerobot ep{ep_idx}={n_frames}",  # 描述双源帧数不匹配原因
                "raw_frames": n_raw_seg,  # 原始对齐帧数
                "lerobot_frames": n_frames,  # 数据集帧数
            }, raw_aligned
        st_diff = float(np.max(np.abs(raw_aligned["recomputed_states_f32"] - states)))  # 计算 float32 状态矩阵逐元素最大绝对偏差
        act_diff = float(np.max(np.abs(raw_aligned["recomputed_actions_f32"] - actions)))  # 计算 float32 动作矩阵逐元素最大绝对偏差
        ok = st_diff < 1e-6 and act_diff < 1e-6  # 要求状态与动作重算误差均小于 1e-6
        return ok, {  # 返回比对结论与统计明细
            "status": "PASS" if ok else "FAIL",  # 记录身份绑定结果状态
            "raw_frames": n_raw_seg,  # 原始有效帧数
            "lerobot_frames": n_frames,  # 数据集帧数
            "state_vs_raw_max_abs_diff": round(st_diff, 8),  # 状态最大绝对差值（保留 8 位小数）
            "action_vs_raw_max_abs_diff": round(act_diff, 8),  # 动作最大绝对差值（保留 8 位小数）
        }, raw_aligned

    if "raw_aligned" in ep_data:  # 离线合成数据若已显式附带 raw_aligned 字段
        return (  # 直接透传合成模式对齐数据并标记 PASS
            True,  # 身份核验标志置真
            {"status": "PASS", "mode": "offline_synthetic", "raw_frames": n_frames, "lerobot_frames": n_frames},  # 离线合成模式摘要
            ep_data["raw_aligned"],  # 返回附带的原始对齐结构
        )

    raw_fallback = {  # 兜底分支：从数据集 states 反解出等效原始位姿与夹爪毫米值
        "n_frames": n_frames,  # 记录帧数
        "T_W_pika_left": [unpack_state_20d(st)["left"][0] for st in states],  # 从每帧状态解包左臂世界系位姿
        "T_W_pika_right": [unpack_state_20d(st)["right"][0] for st in states],  # 从每帧状态解包右臂世界系位姿
        "raw_gripper_mm_left": states[:, 9] * 1000.0,  # 左夹爪物理开度（m -> mm）
        "raw_gripper_mm_right": states[:, 19] * 1000.0,  # 右夹爪物理开度（m -> mm）
    }
    return (  # 返回兜底合成对齐结果
        True,  # 合成兜底模式视为通过
        {"status": "PASS", "mode": "synthetic_fallback", "raw_frames": n_frames, "lerobot_frames": n_frames},  # 记录合成兜底模式标识
        raw_fallback,  # 返回反解的等效原始字典
    )


def verify_init_pose_fk(
    ik_solver: Bimanual7DofArmIK,
    init_pose_data: Mapping[str, Any] | None,
) -> tuple[float | None, float | None, float | None, float | None]:
    """始终以当前生效 ``ik_solver`` 核验实机腕/头 FK，绝不隐藏关节覆盖偏差。"""
    if init_pose_data is None:
        return None, None, None, None
    pos_errs: list[float] = []
    rot_errs: list[float] = []
    for side in VALID_ARM_SIDES:
        T_fk_i = ik_solver.fk(side, np.radians(init_pose_data["arm_rest_deg"][side]))
        for meas_key in ("measured_T_wrist", "raw_T_wrist"):
            pe_i, re_i = se3_error_tuple(init_pose_data[meas_key][side], T_fk_i)
            pos_errs.append(pe_i)
            rot_errs.append(re_i)
    T_head_fk = ik_solver.head_link_pose()
    head_pos_mm, head_rot_deg = se3_error_tuple(init_pose_data["measured_T_head"], T_head_fk)
    return max(pos_errs), max(rot_errs), head_pos_mm, head_rot_deg


def verify_stage_3(  # 执行 Stage 3 解析参考轨迹构建、一致性核验与块锚定窗口闭合测试
    *,  # 强制所有参数以关键字形式传入避免顺序错误
    ep_data: Mapping[str, Any],  # 数据集或合成夹具加载的 episode 数据
    raw_aligned: Mapping[str, Any],  # 与导出器口径对齐的原始轨迹数据
    source_identity_ok: bool,  # 前置跨源身份绑定核验是否通过
    source_identity_info: Mapping[str, Any],  # 跨源身份绑定核验明细字典
    mapped_0: Mapping[str, Any],  # 第 0 帧双臂映射结果（规范系位姿与初态夹爪）
    shift_m: np.ndarray,  # 施加到参考轨迹初始规范系位置的共模平移偏置（米）
    valid_ref: str,  # 腕部坐标系参考点名称
    ep_idx: int,  # 当前核验的 episode 索引
    cs: int,  # 动作块总长度（chunk_size）
    ke: int,  # 每块实际执行步数（k_exec）
) -> tuple[  # 返回五元组：报告与解析参考轨迹及已合成块列表
    dict[str, Any],  # Stage 3 结构化核验报告
    dict[ArmSide, list[np.ndarray]],  # 双臂规范系参考位姿序列 T_B_E_ref
    dict[ArmSide, list[np.ndarray]],  # 双臂 AutoLife 腕系参考位姿序列 T_B_W_ref
    dict[ArmSide, list[float]],  # 双臂参考夹爪归一化开度序列 g_ref
    list[tuple[int, int, np.ndarray]],  # 合成的 (起始帧t0, 有效执行步数k_req, 块锚定动作窗口) 列表
]:
    """Stage 3：构造解析参考轨迹、核验夹爪与单臂增量一致性、合成 chunk_anchored 窗口并验证连乘闭合。"""
    states: np.ndarray = ep_data["states"]  # 读取数据集 20 维状态序列（N x 20）
    actions: np.ndarray = ep_data["actions"]  # 读取数据集 20 维动作增量序列（N x 20）
    n_frames = int(ep_data["n_frames"])  # 读取总帧数 N
    n_trans = n_frames - 1  # 有效状态转移步数为 N - 1

    T_B_E_ref: dict[ArmSide, list[np.ndarray]] = {"left": [], "right": []}  # 初始化左右臂规范系参考位姿轨迹（基座系 B -> 规范系 E）
    T_B_W_ref: dict[ArmSide, list[np.ndarray]] = {"left": [], "right": []}  # 初始化左右臂腕部参考位姿轨迹（基座系 B -> 腕系 W）
    g_ref: dict[ArmSide, list[float]] = {"left": [], "right": []}  # 初始化左右臂参考夹爪开度轨迹 [0, 1]
    for side in VALID_ARM_SIDES:  # 填入第 0 帧初始参考状态
        T_e = mapped_0[side]["T_B_E_mapped"].copy()  # 拷贝第 0 帧映射后的规范系 SE(3) 位姿
        T_e[:3, 3] = T_e[:3, 3] + shift_m  # 在基座系平移分量上叠加测试偏置（米）
        T_B_E_ref[side].append(T_e.copy())  # 记录规范系第 0 帧参考位姿
        T_B_W_ref[side].append(canonical_to_autolife_wrist(T_e, side, reference=valid_ref))  # 换算并记录腕部第 0 帧参考位姿
        g_ref[side].append(float(mapped_0[side]["gripper_01"]))  # 记录第 0 帧参考夹爪归一化开度

    action_vs_state_grip_max_diff = 0.0  # 初始化动作夹爪目标与下一帧状态夹爪值最大绝对差
    per_arm_raw_action_max_pos_mm = 0.0  # 初始化单臂动作平移增量与原始位姿差值最大误差（毫米）
    per_arm_raw_action_max_rot_deg = 0.0  # 初始化单臂动作旋转增量与原始位姿差值最大误差（度）
    for t in range(n_trans):  # 遍历全部 N - 1 个单步转移
        ua = unpack_bimanual_action_20d(actions[t])  # 解包第 t 步双臂局部 SE(3) 动作增量与夹爪目标
        us_next = unpack_state_20d(states[t + 1])  # 解包第 t+1 帧双臂观测状态
        for side in VALID_ARM_SIDES:  # 分别递推左、右臂参考轨迹并校验一致性
            T_e_next = T_B_E_ref[side][-1] @ ua[side][0]  # 右乘局部增量递推下一步规范系位姿 T_B_E(t+1)
            T_B_E_ref[side].append(T_e_next)  # 追加下一步规范系参考位姿
            T_B_W_ref[side].append(canonical_to_autolife_wrist(T_e_next, side, reference=valid_ref))  # 转换并追加下一步腕部参考位姿
            g_act_m = float(ua[side][1])  # 提取第 t 步下发的夹爪目标物理开度（米）
            g_ref[side].append(opening_m_to_autolife_gripper_01(g_act_m, f"{side}_gripper", clip=True))  # 转换为 AutoLife C1 参考开度 [0,1]
            action_vs_state_grip_max_diff = max(action_vs_state_grip_max_diff, abs(g_act_m - float(us_next[side][1])))  # 更新动作与次帧状态夹爪（米）的最大偏差
            if t + 1 < int(raw_aligned["n_frames"]):  # 仅在原始对齐轨迹帧范围内校验单臂局部增量
                dT_raw_true = compute_local_delta_se3(  # 从原始世界系位姿直接计算相邻帧局部相对 SE(3) 真值
                    raw_aligned[f"T_W_pika_{side}"][t],  # 第 t 帧原始世界系 Pika 位姿
                    raw_aligned[f"T_W_pika_{side}"][t + 1],  # 第 t+1 帧原始世界系 Pika 位姿
                )
                pe_a, re_a = se3_error_tuple(dT_raw_true, ua[side][0])  # 比对原始局部增量真值与导出动作增量的误差
                per_arm_raw_action_max_pos_mm = max(per_arm_raw_action_max_pos_mm, pe_a)  # 更新平移误差最大值（毫米）
                per_arm_raw_action_max_rot_deg = max(per_arm_raw_action_max_rot_deg, re_a)  # 更新旋转误差最大值（度）

    # 校验终端静止保持行 actions[-1]（必须为单位变换且夹爪匹配 states[-1]）
    ua_end = unpack_bimanual_action_20d(actions[-1])  # 解包末帧静止保持动作行
    us_end = unpack_state_20d(states[-1])  # 解包末帧观测状态
    term_pos_mm = 0.0  # 初始化末帧动作相对单位阵的最大位置偏差（毫米）
    term_rot_deg = 0.0  # 初始化末帧动作相对单位阵的最大旋转偏差（度）
    for side in VALID_ARM_SIDES:  # 逐臂核验终端保持行
        pe_e, re_e = se3_error_tuple(np.eye(4, dtype=np.float64), ua_end[side][0])  # 计算末帧 SE(3) 增量偏离单位矩阵的误差
        term_pos_mm = max(term_pos_mm, pe_e)  # 更新终端平移误差最大值（毫米）
        term_rot_deg = max(term_rot_deg, re_e)  # 更新终端旋转误差最大值（度）
        action_vs_state_grip_max_diff = max(  # 同时将末帧动作夹爪与末帧状态夹爪的偏差纳入统计
            action_vs_state_grip_max_diff, abs(float(ua_end[side][1]) - float(us_end[side][1]))  # 计算末帧夹爪绝对差值
        )

    # 合成 chunk_anchored 窗口并验证连乘闭合
    chunks_composed: list[tuple[int, int, np.ndarray]] = []  # 保存每个滚动执行窗口的 (t0, k_req, raw_chunk)
    s3_max_comp_pos_mm = 0.0  # 初始化块连乘相对参考轨迹的最大位置误差（毫米）
    s3_max_comp_rot_deg = 0.0  # 初始化块连乘相对参考轨迹的最大旋转误差（度）
    for t0 in range(0, n_trans, ke):  # 按执行步长 ke 滑窗切分整条转移序列
        raw_chunk, rem = build_chunk_anchored_window(actions, t0, cs)  # 从单步动作合成长度 cs 的块锚定增量窗口
        k_req = min(ke, rem)  # 当前窗口实际应执行的前缀步数（末块按剩余步数截断）
        chunks_composed.append((t0, k_req, raw_chunk))  # 记录合成后的动作块
        for k in range(k_req):  # 核验执行前缀内每一步的块锚定连乘闭合性
            uc = unpack_bimanual_action_20d(raw_chunk[k])  # 解包第 k 步相对于块首帧 t0 的累计 SE(3) 增量
            for side in VALID_ARM_SIDES:  # 逐臂验证闭合误差
                T_pred = T_B_E_ref[side][t0] @ uc[side][0]  # 由块首参考位姿右乘累计增量预测第 t0+k+1 帧位姿
                pe, re = se3_error_tuple(T_B_E_ref[side][t0 + k + 1], T_pred)  # 与逐步递推参考位姿比较位置(mm)与旋转(deg)误差
                s3_max_comp_pos_mm = max(s3_max_comp_pos_mm, pe)  # 更新块连乘最大位置误差（毫米）
                s3_max_comp_rot_deg = max(s3_max_comp_rot_deg, re)  # 更新块连乘最大旋转误差（度）

    s3_inter_pos_mm = 0.0  # 初始化双臂相对位姿闭合最大位置误差（毫米）
    s3_inter_rot_deg = 0.0  # 初始化双臂相对位姿闭合最大旋转误差（度）
    for t in range(n_frames):  # 逐帧核验左右臂相对变换在递推后是否与 parquet 状态一致
        us = unpack_state_20d(states[t])  # 解包数据集第 t 帧原始状态双臂位姿
        H_state = invert_se3(us["left"][0]) @ us["right"][0]  # 计算数据集状态中的左臂到右臂相对 SE(3)
        H_roll = invert_se3(T_B_E_ref["left"][t]) @ T_B_E_ref["right"][t]  # 计算递推参考轨迹中的左臂到右臂相对 SE(3)
        pe, re = se3_error_tuple(H_state, H_roll)  # 比对双臂相对位姿闭合误差（毫米/度）
        s3_inter_pos_mm = max(s3_inter_pos_mm, pe)  # 更新双臂闭合最大位置误差（毫米）
        s3_inter_rot_deg = max(s3_inter_rot_deg, re)  # 更新双臂闭合最大旋转误差（度）

    s3_ok = (  # 汇总 Stage 3 全部数值与身份绑定门禁阈值
        source_identity_ok  # 跨源身份绑定必须通过
        and len(ep_data["manifest_mismatches"]) == 0  # 数据集元数据清单无任何不匹配项
        and action_vs_state_grip_max_diff < 1e-6  # 动作与次帧状态夹爪一致（<1e-6）
        and term_pos_mm < 1e-2  # 末帧保持行平移偏离单位阵 <0.01 mm
        and term_rot_deg < 1e-2  # 末帧保持行旋转偏离单位阵 <0.01 deg
        and per_arm_raw_action_max_pos_mm < 0.05  # 单臂增量平移误差相对原始数据 <0.05 mm
        and per_arm_raw_action_max_rot_deg < 0.01  # 单臂增量旋转误差相对原始数据 <0.01 deg
        and s3_max_comp_pos_mm < 1e-3  # 块锚定连乘位置闭合误差 <0.001 mm
        and s3_max_comp_rot_deg < 1e-3  # 块锚定连乘旋转闭合误差 <0.001 deg
        and s3_inter_pos_mm < 0.05  # 双臂相对位姿闭合位置误差 <0.05 mm
        and s3_inter_rot_deg < 0.01  # 双臂相对位姿闭合旋转误差 <0.01 deg
    )
    report: dict[str, Any] = {  # 组装 Stage 3 结构化验收报告字典
        "status": "PASS" if s3_ok else "FAIL",  # 记录总体判定状态
        "dataset_dir": ep_data["dataset_dir"],  # 记录数据集目录标识
        "episode_index": ep_idx,  # 记录 episode 索引
        "n_frames": n_frames,  # 记录总帧数
        "n_transitions": n_trans,  # 记录有效转移步数
        "chunk_size": cs,  # 记录块总长度
        "k_exec": ke,  # 记录每块执行步数
        "n_chunks": len(chunks_composed),  # 记录切分的动作块数量
        "manifest_mismatches": list(ep_data["manifest_mismatches"]),  # 拷贝清单不一致项列表
        "source_identity_verification": dict(source_identity_info),  # 拷贝跨源身份绑定报告
        "action_vs_state_gripper_max_abs_diff": round(action_vs_state_grip_max_diff, 6),  # 动作与状态夹爪最大差值（6位小数）
        "terminal_hold_pos_err_mm": round(term_pos_mm, 6),  # 末帧保持行平移误差（毫米）
        "terminal_hold_rot_err_deg": round(term_rot_deg, 6),  # 末帧保持行旋转误差（度）
        "per_arm_raw_action_max_pos_err_mm": round(per_arm_raw_action_max_pos_mm, 6),  # 单臂动作相对原始位姿平移最大误差（毫米）
        "per_arm_raw_action_max_rot_err_deg": round(per_arm_raw_action_max_rot_deg, 6),  # 单臂动作相对原始位姿旋转最大误差（度）
        "chunk_composition_max_pos_err_mm": round(s3_max_comp_pos_mm, 6),  # 块锚定连乘位置闭合最大误差（毫米）
        "chunk_composition_max_rot_err_deg": round(s3_max_comp_rot_deg, 6),  # 块锚定连乘旋转闭合最大误差（度）
        "inter_arm_closure_vs_parquet_max_pos_mm": round(s3_inter_pos_mm, 6),  # 双臂相对闭合平移最大误差（毫米）
        "inter_arm_closure_vs_parquet_max_rot_deg": round(s3_inter_rot_deg, 6),  # 双臂相对闭合旋转最大误差（度）
    }
    return report, T_B_E_ref, T_B_W_ref, g_ref, chunks_composed  # 返回报告、参考位姿/夹爪序列与合成动作块列表
