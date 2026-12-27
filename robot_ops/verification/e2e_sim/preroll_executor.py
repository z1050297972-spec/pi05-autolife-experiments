"""余弦缓动前置过渡（preroll）、``SafeMotionExecutor`` 闭环步进执行与隔帧反号压力测试。"""

from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

import numpy as np

from embodiment_specs import ArmSide, VALID_ARM_SIDES, autolife_wrist_to_canonical
from gripper_mapping import (
    DEFAULT_AUTOLIFE_GRIPPER_MAPPER,
    autolife_gripper_01_to_m,
)
from policy_contract import (
    compose_step_deltas_to_chunk_anchored,
    pack_bimanual_action_20d,
)
from relative_pose import compute_local_delta_se3
from robot_kinematics import (
    Bimanual7DofArmIK,
    ParallelFourBarGripperKinematics,
)
from robot_safety import (
    ActionChunkInput,
    CanonicalEStar20DAdapter,
    ObservationReadError,
    SafeMotionExecutor,
    SafetyConfig,
)
from se3_math import as_finite_int, make_se3, slerp_rotmat
from verification.e2e_sim.closed_loop_gates import record_boundary_errors
from verification.e2e_sim.curve_builder import verify_quat_stream_continuity
from verification.e2e_sim.sim_clock import VirtualClock
from verification.e2e_sim.upstream_gates import build_chunk_anchored_window
from verification.e2e_sim.urdf_sim_backend import AutolifeUrdfSimBackend

__all__ = [
    "build_preroll_step_deltas",
    "run_closed_loop_execution",
    "run_quat_flip_stress_test",
]


def build_preroll_step_deltas(
    T_E_start: Mapping[ArmSide, np.ndarray],
    g_start: Mapping[ArmSide, float],
    T_E_target: Mapping[ArmSide, np.ndarray],
    g_target: Mapping[ArmSide, float],
    n_steps: int,
) -> tuple[np.ndarray, dict[ArmSide, list[np.ndarray]], dict[ArmSide, list[float]]]:
    """构造从真机初始双臂位姿平滑过渡到任务起手位姿的余弦缓动 20D canonical E* 局部步进增量。"""
    ns = as_finite_int(n_steps, "preroll_steps", min_val=0, max_val=200)
    T_seq: dict[ArmSide, list[np.ndarray]] = {s: [T_E_start[s].copy()] for s in VALID_ARM_SIDES}  # 初始化双臂参考位姿轨迹（首帧为初姿拷贝）
    g_seq: dict[ArmSide, list[float]] = {s: [float(g_start[s])] for s in VALID_ARM_SIDES}  # 初始化双臂夹爪参考序列（首帧为初值）
    if ns == 0:  # 过渡步数为 0 时无需生成前置动作
        return np.zeros((0, 20), dtype=np.float64), T_seq, g_seq  # 返回空 (0, 20) 增量矩阵及仅含起点的序列

    prep_steps = np.zeros((ns, 20), dtype=np.float64)  # 预分配 (ns, 20) 的前置步进动作数组
    for k in range(1, ns + 1):  # 按步索引 1..ns 生成每一步插值目标
        u = float(k) / float(ns)  # 归一化时间进度 u ∈ (0, 1]
        alpha = 0.5 * (1.0 - math.cos(math.pi * u))  # 余弦缓动权重（起止速度为 0 的平滑 S 曲线）
        dT: dict[ArmSide, np.ndarray] = {}  # 存放当前步双臂局部 SE(3) 增量
        g_cur: dict[ArmSide, float] = {}  # 存放当前步双臂目标夹爪值
        for s in VALID_ARM_SIDES:  # 分别插值左右双臂位姿与夹爪
            p_k = (1.0 - alpha) * T_E_start[s][:3, 3] + alpha * T_E_target[s][:3, 3]  # 位置向量按余弦权重线性插值（米）
            R_k = slerp_rotmat(T_E_start[s][:3, :3], T_E_target[s][:3, :3], alpha, canonicalize_pi_axis=True)
            T_k = make_se3(R_k, p_k)  # 组装当前步 4x4 齐次变换矩阵
            dT[s] = compute_local_delta_se3(T_seq[s][-1], T_k)  # 计算相对上一参考帧的局部增量 SE(3)
            T_seq[s].append(T_k)  # 将当前参考位姿追加至轨迹序列
            gv = (1.0 - alpha) * float(g_start[s]) + alpha * float(g_target[s])  # 夹爪开合度按同一权重线性插值
            g_cur[s] = gv  # 记录当前步夹爪目标值
            g_seq[s].append(gv)  # 追加夹爪参考值到序列
        prep_steps[k - 1] = pack_bimanual_action_20d(
            dT["left"],
            autolife_gripper_01_to_m(g_cur["left"], "left_gripper"),
            dT["right"],
            autolife_gripper_01_to_m(g_cur["right"], "right_gripper"),
        )  # 将双臂增量与物理米夹爪目标打包为 20D 动作行
    return prep_steps, T_seq, g_seq  # 返回全部前置步进动作与双臂参考轨迹


def run_closed_loop_execution(
    *,
    ik_solver: Bimanual7DofArmIK,
    gripper_kin: ParallelFourBarGripperKinematics,
    adapter: CanonicalEStar20DAdapter,  # 20D canonical E* 动作语义适配器
    cfg_s5: SafetyConfig,  # Stage 5 安全配置参数
    valid_ref: str,  # 校验通过的 E* 参考系名称
    nk: np.ndarray,  # 颈部关节角度配置（度）
    T_base_from_table: np.ndarray,
    states: np.ndarray,  # 数据集原始 20D 参考状态序列
    T_B_E_ref: Mapping[ArmSide, list[np.ndarray]],  # 基座系下双臂参考 E* 位姿序列
    T_B_W_ref: Mapping[ArmSide, list[np.ndarray]],  # 基座系下双臂参考腕部位姿序列
    g_ref: Mapping[ArmSide, list[float]],  # 双臂参考夹爪开合度序列
    chunks_composed: Sequence[tuple[int, int, np.ndarray]],  # 预构造的 (起始帧, 执行步数, 锚定动作块) 列表
    n_prep: int,  # Phase 1 前置过渡步数（0 表示跳过）
    init_pose_data: Mapping[str, Any] | None,  # 真机初始停靠姿字典（n_prep > 0 时必传）
    hz_val: float,  # 闭环控制发布频率（Hz）
) -> tuple[  # 返回仿真后端、时钟、拼接后参考轨迹与统计指标
    AutolifeUrdfSimBackend,  # 运行结束后的仿真机器人后端实例
    VirtualClock,  # 驱动闭环执行的虚拟时钟实例
    dict[ArmSide, list[np.ndarray]],  # 含前置段（如有）的双臂参考 E* 轨迹
    dict[ArmSide, list[float]],  # 含前置段（如有）的双臂参考夹爪轨迹
    dict[str, Any],  # 闭环边界误差、发布统计与急停摘要字典
]:  # 结束返回类型注解
    """执行 Phase 1（实机初姿平滑前置过渡）+ Phase 2（``SafeMotionExecutor`` 闭环 chunks 与每边界重编码核验）。"""
    clock = VirtualClock()  # 创建确定性虚拟时钟避免真实 sleep
    prep_steps_20d: np.ndarray | None = None  # 初始化前置过渡增量矩阵占位
    if n_prep > 0:  # 需执行 Phase 1 从停靠姿过渡到起手姿
        assert init_pose_data is not None  # 断言前置过渡模式下必须提供初始姿数据
        init_q_rad: dict[ArmSide, np.ndarray] | None = {  # 将双臂初始关节角从度转为弧度
            s: np.radians(init_pose_data["arm_rest_deg"][s]) for s in VALID_ARM_SIDES  # 按臂侧逐一转换单位 deg -> rad
        }  # 结束 init_q_rad 字典推导
        init_T_wrist_start: dict[ArmSide, np.ndarray] = {s: ik_solver.fk(s, init_q_rad[s]) for s in VALID_ARM_SIDES}  # 由初始关节角正运动学求解腕部位姿
        init_T_E_start: dict[ArmSide, np.ndarray] = {  # 将初始腕部位姿转换至规范 E* 系
            s: autolife_wrist_to_canonical(init_T_wrist_start[s], s, reference=valid_ref) for s in VALID_ARM_SIDES  # 按臂侧和参考系做规范变换
        }  # 结束 init_T_E_start 字典推导
        init_g_start: dict[ArmSide, float] = dict(init_pose_data["initial_gripper_01"])  # 复制初始夹爪开合度映射 [0, 1]
        prep_steps_20d, prep_T_E_ref, prep_g_ref = build_preroll_step_deltas(  # 生成余弦缓动前置动作与参考序列
            init_T_E_start,  # 起点规范 E* 位姿
            init_g_start,  # 起点夹爪开合度
            {s: T_B_E_ref[s][0] for s in VALID_ARM_SIDES},  # 目标为任务首帧 E* 位姿
            {s: g_ref[s][0] for s in VALID_ARM_SIDES},  # 目标为任务首帧夹爪开合度
            n_prep,  # 前置过渡总步数
        )  # 结束 build_preroll_step_deltas 调用
        full_T_E_ref: dict[ArmSide, list[np.ndarray]] = {  # 拼接前置段与任务段参考 E* 轨迹
            s: prep_T_E_ref[s][:-1] + T_B_E_ref[s] for s in VALID_ARM_SIDES  # 丢弃前置末帧避免与任务首帧重复
        }  # 结束 full_T_E_ref 字典推导
        full_g_ref: dict[ArmSide, list[float]] = {s: prep_g_ref[s][:-1] + g_ref[s] for s in VALID_ARM_SIDES}  # 同理拼接夹爪参考序列去重边界帧
    else:  # 跳过前置过渡，直接从任务首帧起动
        init_T_wrist_start = {side: T_B_W_ref[side][0] for side in VALID_ARM_SIDES}
        init_g_start = {side: g_ref[side][0] for side in VALID_ARM_SIDES}
        init_q_rad = (
            {side: np.radians(init_pose_data["arm_rest_deg"][side]) for side in VALID_ARM_SIDES}
            if init_pose_data is not None else None
        )
        full_T_E_ref = dict(T_B_E_ref)
        full_g_ref = dict(g_ref)

    backend = AutolifeUrdfSimBackend(
        ik_solver, gripper_kin, initial_T_wrist=init_T_wrist_start, initial_gripper_01=init_g_start,
        initial_q_rad=init_q_rad, neck_deg=nk, clock=clock, gripper_mapper=DEFAULT_AUTOLIFE_GRIPPER_MAPPER,
        read_only=False, inject_feedback_quat_flip=False,
    )
    stats: dict[str, Any] = {  # 初始化闭环执行统计与误差记录字典
        **{f"chunk_boundary_{side}_{unit}": [] for side in VALID_ARM_SIDES for unit in ("pos_mm", "rot_deg")},
        "chunk_boundary_inter_pos_mm": [],  # 动作块边界双手相对位置误差列表（mm）
        "chunk_boundary_inter_rot_deg": [],  # 动作块边界双手相对旋转误差列表（deg）
        "chunk_boundary_base_pos_mm": [],  # 动作块边界基座系末端位置误差列表（mm）
        "chunk_boundary_base_rot_deg": [],  # 动作块边界基座系末端旋转误差列表（deg）
        "chunk_boundary_grip_errs": [],  # 动作块边界双臂最大夹爪误差列表
        "total_executed": 0,  # 累计已执行步数
        "total_published": 0,  # 累计成功发布指令步数
        "total_clamped": 0,  # 累计触发安全限幅步数
        "total_rejected": 0,  # 累计被安全层拒绝步数
        "total_partial": 0,  # 累计部分发布步数
        "aborted_chunks": 0,  # 累计中止的动作块数量
        "estop_seen": False,  # 执行过程中是否触发过急停
        "estop_reason": None,  # 急停触发原因文本
        "preroll_published": 0,  # 前置过渡阶段成功发布步数
        "preroll_clamped": 0,  # 前置过渡阶段被限幅步数
        "preroll_aborted": False,  # 前置过渡阶段是否异常中止
    }  # 结束 stats 字典初始化

    with SafeMotionExecutor(  # 使用上下文管理器确保安全执行器正确启停与资源释放
        cfg_s5,  # 传入 Stage 5 安全配置
        backend=backend,  # 绑定 URDF 仿真机器人后端
        adapters={"canonical_e_star_20d": adapter},  # 注册 20D canonical E* 动作适配器
        gripper_mapper=DEFAULT_AUTOLIFE_GRIPPER_MAPPER,  # 绑定默认夹爪映射器
        monotonic_ns_fn=clock.monotonic_ns,  # 注入虚拟单调时钟（纳秒）
        wall_ns_fn=clock.wall_ns_now,  # 注入虚拟墙上时钟（纳秒）
        sleep_fn=clock.sleep,  # 注入虚拟休眠函数
    ) as executor:  # 绑定上下文内的执行器实例
        next_frame_seq = 0  # 递增动作块帧序号从 0 开始
        if n_prep > 0 and prep_steps_20d is not None:  # 存在前置过渡步骤时先逐拍执行 Phase 1
            for p_idx in range(n_prep):  # 按单步滚动方式执行每一步前置过渡
                if p_idx > 0:  # 首拍无需等待，后续步按控制周期推进时钟
                    clock.sleep(1.0 / hz_val)  # 推进虚拟时钟一个控制周期（1/hz 秒）
                try:  # 捕获观测读取或执行器运行时异常并记录中止状态
                    prep_obs = executor.read_observation(timeout_s=1.0)  # 读取当前仿真机器人实时观测
                    prep_anchored = compose_step_deltas_to_chunk_anchored(  # 将单步增量包装为锚定单步动作块
                        prep_steps_20d[p_idx : p_idx + 1], clip_gripper=False  # 切片保留二维形状且不对夹爪预裁剪
                    )  # 结束锚定动作块转换
                    prep_rep = executor.execute_chunk(  # 经安全执行器下发当前前置过渡步
                        ActionChunkInput(  # 构造动作块输入对象
                            frame_seq=next_frame_seq,  # 当前递增帧序号
                            anchor_obs=prep_obs,  # 以当前观测作为锚点
                            raw_chunk=prep_anchored,  # 单步锚定动作块数据
                            action_semantics="canonical_e_star_20d",  # 声明 20D canonical E* 语义
                        ),  # 结束 ActionChunkInput 构造
                        k_exec=1,  # 前置过渡每次仅执行 1 步
                        hz=hz_val,  # 按目标控制频率执行
                    )  # 结束前置步执行
                    next_frame_seq += 1  # 帧序号递增 1
                    stats["total_executed"] += prep_rep.executed_steps  # 累加总执行步数
                    stats["total_published"] += prep_rep.published_steps  # 累加总发布步数
                    stats["total_clamped"] += prep_rep.clamped_steps  # 累加总限幅步数
                    stats["total_rejected"] += prep_rep.rejected_steps  # 累加总拒绝步数
                    stats["total_partial"] += prep_rep.partial_publish_steps  # 累加总部分发布步数
                    stats["preroll_published"] += prep_rep.published_steps  # 累加前置发布步数
                    stats["preroll_clamped"] += prep_rep.clamped_steps  # 累加前置限幅步数
                    if (  # 前置过渡要求每步零限幅零拒绝零急停，任一异常即中止
                        prep_rep.aborted  # 执行器报告中止
                        or prep_rep.estop_active  # 急停标志已激活
                        or prep_rep.clamped_steps > 0  # 出现安全限幅
                        or prep_rep.rejected_steps > 0  # 出现指令拒绝
                        or prep_rep.partial_publish_steps > 0  # 出现部分发布
                    ):  # 结束异常判定条件
                        stats["preroll_aborted"] = True  # 标记前置过渡失败中止
                        if prep_rep.aborted:  # 仅当报告中止时累加中止块计数
                            stats["aborted_chunks"] += 1  # 递增中止动作块数
                        if prep_rep.estop_active:  # 若激活急停则同步急停状态与原因
                            stats["estop_seen"] = True  # 标记观测到急停
                            stats["estop_reason"] = prep_rep.estop_reason  # 保存急停原因
                        break  # 立即跳出前置过渡循环
                except (RuntimeError, ObservationReadError) as exc:  # 捕获观测读取失败或执行期运行时错误
                    stats["preroll_aborted"] = True  # 标记前置过渡中止
                    stats["aborted_chunks"] += 1  # 计入中止动作块数
                    stats["estop_seen"] = bool(executor.is_estopped)  # 同步执行器急停标志
                    stats["estop_reason"] = executor.estop_reason or str(exc)  # 优先记录急停原因否则用异常文本
                    break  # 异常后立即终止前置过渡

        for chunk_idx, (t0, k_req, raw_chunk) in enumerate(chunks_composed):  # Phase 2：按顺序闭环执行全部任务动作块
            if stats["preroll_aborted"]:  # 若前置阶段已中止则跳过全部任务块
                break  # 退出任务块循环
            if chunk_idx > 0 or n_prep > 0:  # 非全程首拍时推进一个控制周期
                clock.sleep(1.0 / hz_val)  # 推进虚拟时钟间隔 1/hz 秒
            try:  # 捕获动作块边界读取观测时的异常
                live_obs = executor.read_observation(timeout_s=1.0)  # 在块边界读取实时机器人观测
            except (RuntimeError, ObservationReadError) as exc:  # 观测读取失败时记录急停与中止
                stats["aborted_chunks"] += 1  # 递增中止块计数
                stats["estop_seen"] = bool(executor.is_estopped)  # 记录当前急停状态
                stats["estop_reason"] = executor.estop_reason or str(exc)  # 记录急停原因或异常信息
                break  # 终止后续动作块执行

            record_boundary_errors(
                stats, live_obs, t0,
                T_base_from_table=T_base_from_table, reference=valid_ref, states=states, T_B_E_ref=T_B_E_ref,
                initial_feedback=n_prep == 0 and t0 == 0,
            )

            rep = executor.execute_chunk(  # 经安全执行器闭环下发当前任务动作块
                ActionChunkInput(  # 构造当前块执行输入
                    frame_seq=next_frame_seq,  # 递增动作块帧序号
                    anchor_obs=live_obs,  # 以边界实时观测作为动作块锚点
                    raw_chunk=raw_chunk,  # 预复合好的锚定动作块
                    action_semantics="canonical_e_star_20d",  # 声明 20D canonical E* 语义
                ),  # 结束 ActionChunkInput 构造
                k_exec=k_req,  # 指定本块请求执行步数
                hz=hz_val,  # 指定控制发布频率（Hz）
            )  # 结束 execute_chunk 调用
            next_frame_seq += 1  # 帧序号递增 1
            stats["total_executed"] += rep.executed_steps  # 累加总执行步数
            stats["total_published"] += rep.published_steps  # 累加总发布步数
            stats["total_clamped"] += rep.clamped_steps  # 累加总限幅步数
            stats["total_rejected"] += rep.rejected_steps  # 累加总拒绝步数
            stats["total_partial"] += rep.partial_publish_steps  # 累加总部分发布步数
            if rep.aborted:  # 报告中止时累加中止块计数
                stats["aborted_chunks"] += 1  # 递增中止动作块数
            if rep.estop_active:  # 若触发急停则记录状态与原因
                stats["estop_seen"] = True  # 标记发生过急停
                stats["estop_reason"] = rep.estop_reason  # 保存急停原因文本
            if rep.aborted or rep.estop_active:  # 一旦中止或急停立即结束后续块
                break  # 跳出任务块循环

    return backend, clock, full_T_E_ref, full_g_ref, stats  # 返回执行后端、时钟、参考轨迹与汇总统计


def run_quat_flip_stress_test(
    *,
    ik_solver: Bimanual7DofArmIK,
    gripper_kin: ParallelFourBarGripperKinematics,
    adapter: CanonicalEStar20DAdapter,  # 20D canonical E* 动作语义适配器
    cfg_s5: SafetyConfig,  # Stage 5 安全配置
    T_B_W_ref: Mapping[ArmSide, Sequence[np.ndarray]],  # 基座系双臂参考腕部位姿序列
    g_ref: Mapping[ArmSide, Sequence[float]],  # 双臂参考夹爪开合度序列
    actions: np.ndarray,  # 原始动作序列数组
    nk: np.ndarray,  # 颈部关节角度配置（度）
    cs: int,  # 动作块窗口长度（chunk size）
    ke: int,  # 单块计划执行步数（k_exec）
    hz_val: float,  # 控制发布频率（Hz）
) -> tuple[bool, dict[str, Any]]:  # 返回通过布尔值与连续性核验明细
    """独立压力测试：注入反馈四元数隔帧反号，核验 ``SafeMotionExecutor`` 依然输出零符号翻转。"""
    n_trans = actions.shape[0] - 1  # 计算可执行的转移步总数（帧数减 1）
    flip_clock = VirtualClock()  # 为压力测试创建独立虚拟时钟
    flip_backend = AutolifeUrdfSimBackend(  # 初始化注入反馈四元数反号的仿真后端
        ik_solver,  # 传入 IK/FK 求解器
        gripper_kin,  # 传入夹爪运动学模型
        initial_T_wrist={"left": T_B_W_ref["left"][0], "right": T_B_W_ref["right"][0]},  # 初始腕部位姿取参考首帧
        initial_gripper_01={"left": g_ref["left"][0], "right": g_ref["right"][0]},  # 初始夹爪开合度取参考首帧
        neck_deg=nk,  # 设定固定颈部关节角（deg）
        clock=flip_clock,  # 绑定独立虚拟时钟
        gripper_mapper=DEFAULT_AUTOLIFE_GRIPPER_MAPPER,  # 使用默认夹爪映射器
        read_only=False,  # 允许闭环下发指令
        inject_feedback_quat_flip=True,  # 开启反馈四元数隔帧反号故障注入
    )  # 结束压力测试仿真后端初始化
    flip_k = min(ke, n_trans)  # 实际测试步数不超过可用转移步数
    flip_chunk, _ = build_chunk_anchored_window(actions, 0, cs)  # 从第 0 帧构造锚定测试动作块
    with SafeMotionExecutor(  # 在独立上下文中运行安全执行器
        cfg_s5,  # 传入 Stage 5 安全配置
        backend=flip_backend,  # 绑定故障注入仿真后端
        adapters={"canonical_e_star_20d": adapter},  # 注册 20D canonical E* 适配器
        gripper_mapper=DEFAULT_AUTOLIFE_GRIPPER_MAPPER,  # 使用默认夹爪映射器
        monotonic_ns_fn=flip_clock.monotonic_ns,  # 注入虚拟单调时钟（纳秒）
        wall_ns_fn=flip_clock.wall_ns_now,  # 注入虚拟墙上时钟（纳秒）
        sleep_fn=flip_clock.sleep,  # 注入虚拟休眠函数
    ) as flip_ex:  # 绑定压力测试执行器实例
        try:  # 捕获观测读取或执行异常
            flip_obs0 = flip_ex.read_observation()  # 读取带潜在反号四元数的初始观测
            flip_rep = flip_ex.execute_chunk(  # 执行测试动作块验证输出半球连续性
                ActionChunkInput(0, flip_obs0, flip_chunk, "canonical_e_star_20d"),  # 帧序号 0 的动作块输入
                k_exec=flip_k,  # 指定测试执行步数
                hz=hz_val,  # 指定控制频率（Hz）
            )  # 结束测试动作块执行
            flip_aborted = flip_rep.aborted or flip_rep.estop_active  # 中止或急停均视为测试未通过
            flip_pub_steps = flip_rep.published_steps  # 记录实际发布的指令步数
        except (RuntimeError, ObservationReadError):  # 捕获运行时或观测异常视为测试失败
            flip_aborted = True  # 标记异常中止
            flip_pub_steps = 0  # 发布步数记为 0
    flip_cont = verify_quat_stream_continuity(flip_backend.published_eef_commands, expected_commands=flip_k)  # 检查已发布末端指令流无四元数符号翻转
    ok = (  # 汇总压力测试全部通过判据
        not flip_aborted  # 未发生中止或急停
        and flip_pub_steps == flip_k  # 发布步数精确等于计划测试步数
        and len(flip_backend.published_eef_commands) == flip_k  # 后端实际收到的指令数一致
        and flip_cont["status"] == "PASS"  # 四元数连续性校验结果为 PASS
    )  # 结束通过判据布尔表达式
    return ok, {  # 返回测试通过标志与结果摘要字典
        "status": "PASS" if ok else "FAIL",  # 状态字符串 PASS 或 FAIL
        "steps_tested": flip_k,  # 计划测试步数
        "published_steps": flip_pub_steps,  # 实际发布步数
        "continuity": flip_cont,  # 四元数流连续性详细报告
    }  # 结束返回字典
