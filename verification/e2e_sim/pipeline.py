"""Stage 1 -> Stage 5 端到端闭环主编排 ``run_stage_1_to_5_e2e``。"""

from __future__ import annotations  # 延迟解析类型注解以支持前向引用与联合类型写法

import math  # 执行弧度与角度之间的标量转换
from pathlib import Path  # 统一处理与校验跨平台文件路径
from typing import Any, Mapping, Sequence  # 类型注解：通用对象、只读映射与序列

import numpy as np  # 数组运算、矩阵差值与数值极值统计

from embodiment_specs import (
    AUTOLIFE_NECK_JOINTS,
    AUTOLIFE_R_LINK_FROM_OPTICAL,
    AUTOLIFE_WRIST_LINKS,
    DEFAULT_BASE_LINK,
    DEFAULT_CAMERA_LINK,
    VALID_ARM_SIDES,
    validate_gripper_ref,
)
from gripper_mapping import DEFAULT_AUTOLIFE_MAX_OPEN_M
from inference.robot.state_encoder import encode_robot_observation_state_20d
from policy_contract import map_camera_state_to_autolife_chest
import robot_kinematics
from robot_posture.rollout_init_pose import DEFAULT_INIT_POSE_JSON, load_rollout_init_pose_json
from robot_safety import (
    CanonicalEStar20DAdapter,
    ExecutionMode,
    RobotObservation,
    SafetyConfig,
)
from se3_math import as_finite_float, as_finite_int, as_finite_vec, invert_se3, rotmat_to_quat_xyzw
from verification.ascii_json import sanitize_finite_json
from verification.e2e_sim import dataset_episode_loader
from verification.e2e_sim.closed_loop_gates import evaluate_closed_loop_reports
from verification.e2e_sim.curve_builder import build_four_curve_series
from verification.e2e_sim.dataset_episode_loader import (
    DEFAULT_CHUNK_SIZE,
    DEFAULT_K_EXEC,
    DEFAULT_LEROBOT_DATASET,
    DEFAULT_PIKA_EXPORTER,
    DEFAULT_RAW_EPISODE,
)
from verification.e2e_sim.preroll_executor import (
    build_preroll_step_deltas,
    run_closed_loop_execution,
    run_quat_flip_stress_test,
)
from verification.e2e_sim.upstream_gates import (
    build_chunk_anchored_window,
    resolve_source_identity,
    verify_init_pose_fk,
    verify_stage_1,
    verify_stage_2,
    verify_stage_3,
)
from verification.e2e_sim.urdf_sim_backend import (
    DEFAULT_NECK_DEG,
    DEFAULT_URDF,
    make_autolife_arm_ik,
)

_UNSET_INIT_POSE: object = object()  # 哨兵对象，用于区分“未传参（自动加载）”与“显式传 None（禁用初始位姿）”
# 配合实机 rollout_init_pose.json 下肢微屈与颈部低头位姿，沿 +X_B 前移 12 cm，
# 使双臂在桌面高度（Z≈1.07-1.17 m）保持充裕 7-DOF 关节限位裕度且追踪精度达 0.007 mm。
DEFAULT_READY_OFFSET_M: tuple[float, float, float] = (0.12, 0.0, 0.0)
# 8.0 Hz 安全联调回放频率（<= recommended_bringup_hz=10.0 Hz），保证 728 帧全序列满足
# robot_v2_2.urdf 夹爪 1.0 rad/s 速度硬限（实测峰值 0.958 rad/s < 1.0 rad/s）且零夹爪限幅。
DEFAULT_CONTROL_HZ: float = 8.0
DEFAULT_PREROLL_STEPS: int = 24  # 从实机初始位姿平滑过渡到任务起手位的默认余弦缓动步数

# 显式声明模块公开导出的默认常量与编排函数
__all__ = [
    "DEFAULT_CONTROL_HZ",  # 导出默认闭环控制频率（Hz）
    "DEFAULT_PREROLL_STEPS",  # 导出默认前置余弦缓动步数
    "DEFAULT_READY_OFFSET_M",  # 导出默认起手位平移偏置（m）
    "build_chunk_anchored_window",  # 重导出分块锚定窗口构建函数
    "build_preroll_step_deltas",  # 重导出前置过渡步增量生成函数
    "run_stage_1_to_5_e2e",  # 导出全链路端到端验证主编排函数
]


# 编排执行 Stage 1 -> Stage 5 端到端闭环验证与可视化轨迹采集
def run_stage_1_to_5_e2e(
    *,  # 强制所有参数通过关键字传递以防位置参数误用
    urdf_path: Path | str = DEFAULT_URDF,  # AutoLife 310 URDF 文件路径
    raw_episode_dir: Path | str | None = DEFAULT_RAW_EPISODE,  # 原始 Pika episode 目录（离线合成传 None）
    lerobot_dataset_dir: Path | str | None = DEFAULT_LEROBOT_DATASET,  # LeRobot v3.0 数据集目录（离线合成传 None）
    pika_exporter_path: Path | str = DEFAULT_PIKA_EXPORTER,  # Pika 导出脚本路径，用于跨源身份复算
    init_pose_json: Path | str | None | object = _UNSET_INIT_POSE,  # 实机初始位姿 JSON（哨兵=自动默认，None=禁用）
    episode_index: int = 0,  # 目标 episode 索引（>= 0）
    reference: str = "pad_bbox_center",  # 夹爪末端参考点定义名
    neck_deg: Sequence[float] | None = None,  # 可选覆盖颈部三轴角 [yaw, pitch, roll]（度）
    extra_joints_deg: Mapping[str, float] | None = None,  # 可选额外关节角覆盖字典（度）
    start_offset_m: Sequence[float] = DEFAULT_READY_OFFSET_M,  # 任务起手位相对映射基座坐标的平移偏移（m）
    chunk_size: int = DEFAULT_CHUNK_SIZE,  # 动作分块长度 H（步）
    k_exec: int = DEFAULT_K_EXEC,  # 每次滚动执行的步数 k_exec
    control_hz: float = DEFAULT_CONTROL_HZ,  # 闭环仿真控制频率（Hz）
    preroll_steps: int | None = None,  # 前置过渡步数（None 按是否启用初始位姿取默认）
    allow_offline_synthetic: bool = False,  # 是否允许在缺少真实数据集时启用离线合成轨迹
    synthetic_frames: int = 80,  # 离线合成轨迹总帧数（>= 2）
) -> tuple[dict[str, Any], dict[str, Any]]:
    """运行 Stage 1 -> Stage 5 全链路闭环验证与四组曲线生成，返回 ``(report_dict, playback_trace_dict)``。"""
    up = Path(urdf_path).resolve()  # 解析 URDF 文件绝对路径
    if not up.is_file():  # 校验 URDF 模型文件存在
        raise FileNotFoundError(f"AutoLife URDF not found: {up}")  # 文件缺失时立即失败
    valid_ref = validate_gripper_ref(reference)  # 校验并规范化夹爪末端参考点名称

    offline_any = raw_episode_dir is None or lerobot_dataset_dir is None  # 任一真实数据目录为空即进入离线模式
    if offline_any and not allow_offline_synthetic:  # 禁止未显式授权的静默降级至合成数据
        raise ValueError("raw_episode_dir and lerobot_dataset_dir are required unless allow_offline_synthetic=True.")  # 明确报错提示授权开关

    init_pose_data: dict[str, Any] | None = None  # 初始化实机位姿配置字典（默认未加载）
    if init_pose_json is _UNSET_INIT_POSE:  # 调用方未显式传 init_pose_json 时按模式自动决定
        use_init_json: Path | str | None = None if offline_any else DEFAULT_INIT_POSE_JSON  # 离线模式禁用，真实模式用默认文件
    else:  # 调用方显式传入了路径或 None，直接覆盖默认策略
        # 将显式参数原样赋予目标变量以保留 mypy/pyright 忽略指令
        use_init_json = init_pose_json  # type: ignore[assignment]
    if use_init_json is not None:  # 需要启用实机初始位姿时读取并校验 JSON
        init_pose_data = load_rollout_init_pose_json(use_init_json)  # 解析颈角、腰腿角与双臂静止角

    nk_src = (
        neck_deg
        if neck_deg is not None
        else (init_pose_data["neck_deg"] if init_pose_data is not None else DEFAULT_NECK_DEG)
    )
    nk = as_finite_vec(nk_src, 3, "neck_deg")
    merged_extra_deg: dict[str, float] = {}
    if init_pose_data is not None:
        merged_extra_deg.update(init_pose_data["leg_waist_deg"])
    if extra_joints_deg is not None:
        for k, v in extra_joints_deg.items():
            merged_extra_deg[str(k)] = as_finite_float(v, f"extra_joints_deg[{k!r}]")
    arm_rest_deg = init_pose_data["arm_rest_deg"] if init_pose_data is not None else None

    shift_m = as_finite_vec(start_offset_m, 3, "start_offset_m")
    ep_idx = as_finite_int(episode_index, "episode_index", min_val=0)
    cs = as_finite_int(chunk_size, "chunk_size", min_val=1)
    ke = as_finite_int(k_exec, "k_exec", min_val=1, max_val=cs)
    hz_val = as_finite_float(control_hz, "control_hz", min_val=0.5, max_val=100.0)
    syn_nf = as_finite_int(synthetic_frames, "synthetic_frames", min_val=2)
    if preroll_steps is None:
        n_prep = DEFAULT_PREROLL_STEPS if init_pose_data is not None else 0
    else:
        n_prep = as_finite_int(preroll_steps, "preroll_steps", min_val=0, max_val=200)
        if n_prep > 0 and init_pose_data is None:
            raise ValueError("preroll_steps > 0 requires init_pose_json.")

    for lbl, pval in (("raw_episode_dir", raw_episode_dir), ("lerobot_dataset_dir", lerobot_dataset_dir)):  # 校验提供的真实目录存在
        if pval is not None:  # 仅检查非空目录参数
            p = Path(pval).resolve()  # 解析目标目录绝对路径
            if not p.is_dir():  # 目录不存在或不是文件夹时报错
                raise FileNotFoundError(f"{lbl} not found: {p}")  # 抛出目录缺失异常

    stage_1_report = verify_stage_1(raw_episode_dir, syn_nf)  # 运行 Stage 1 原始数据过滤与片段门禁校验
    stage_2_report, T_re, gripper_kin = verify_stage_2(up, valid_ref)  # 运行 Stage 2 标定外参 T_re 与夹爪运动学校验

    if lerobot_dataset_dir is not None:  # 真实模式严格校验并加载 LeRobot Parquet 数据
        ep_data = dataset_episode_loader.load_lerobot_episode_strict(Path(lerobot_dataset_dir), episode_index=ep_idx)  # 读取目标 episode
    else:  # 离线模式生成物理可达的合成 20D 双臂轨迹
        # 依据当前 URDF、颈角与参考点构造合成 episode 数据包
        ep_data = dataset_episode_loader.build_synthetic_e2e_episode(
            urdf_path=up,  # URDF 路径
            neck_deg=nk,  # 颈部角度（度）
            extra_joints_deg=merged_extra_deg or None,  # 合并后的额外关节角或 None
            reference=valid_ref,  # 夹爪末端参考点
            n_frames=syn_nf,  # 合成轨迹帧数
        )
    states: np.ndarray = ep_data["states"]  # 提取 20D 状态数组 (N, 20)
    actions: np.ndarray = ep_data["actions"]  # 提取 20D 动作数组 (N, 20)
    n_frames = int(ep_data["n_frames"])  # 记录本轮验证的总任务帧数

    # 解析并核验 LeRobot 与原始 Pika 源数据的跨源身份绑定关系
    source_identity_ok, source_identity_info, raw_aligned = resolve_source_identity(
        ep_data=ep_data,  # 已加载的 LeRobot 或合成数据包
        raw_episode_dir=raw_episode_dir,  # 原始 Pika episode 目录或 None
        lerobot_dataset_dir=lerobot_dataset_dir,  # LeRobot 数据集目录或 None
        pika_exporter_path=pika_exporter_path,  # 导出脚本路径用于复算核对
        ep_idx=ep_idx,  # 目标 episode 索引
    )

    ik_solver = make_autolife_arm_ik(
        up, neck_deg=nk, base_body_joints_deg=merged_extra_deg, arm_rest_deg=arm_rest_deg
    )
    init_pose_fk_errs = verify_init_pose_fk(ik_solver, init_pose_data)

    kin_urdf = robot_kinematics.load_urdf_kinematics(up)
    q_cam: dict[str, float] = dict(merged_extra_deg)
    q_cam.update(zip(AUTOLIFE_NECK_JOINTS, (float(v) for v in nk)))
    T_B_C_robot = robot_kinematics.compute_urdf_camera_optical_pose(
        kin_urdf,
        q_cam,
        camera_link=DEFAULT_CAMERA_LINK,
        base_link=DEFAULT_BASE_LINK,
        R_link_from_optical=AUTOLIFE_R_LINK_FROM_OPTICAL,
    )
    T_B_C_indep = ik_solver.head_camera_pose()
    t_bc_parity_max = float(np.max(np.abs(T_B_C_robot - T_B_C_indep)))  # 量化两条头部相机 FK 计算路径的最大矩阵元素差
    T_C_B_indep = invert_se3(T_B_C_indep)  # 求逆得到相机光学系 C 到基座 B 的变换矩阵

    mapped_0 = map_camera_state_to_autolife_chest(states[0], T_B_C_robot=T_B_C_robot, reference=valid_ref)  # 将首帧相机系 20D 状态映射至机器人基座系 B
    # 构造未加 start_offset_m 偏移的首帧虚拟观测，用于验证状态编解码闭环无损
    obs0_unshifted = RobotObservation(
        ts_ns=1_797_702_252_000_000_000,  # 固定确定性纳秒时间戳
        left_pos=mapped_0["left"]["T_B_robot_mapped"][:3, 3].copy(),  # 左末端映射位置（m，基座系）
        left_quat_xyzw=rotmat_to_quat_xyzw(mapped_0["left"]["T_B_robot_mapped"][:3, :3]),  # 左末端映射姿态四元数（xyzw）
        right_pos=mapped_0["right"]["T_B_robot_mapped"][:3, 3].copy(),  # 右末端映射位置（m，基座系）
        right_quat_xyzw=rotmat_to_quat_xyzw(mapped_0["right"]["T_B_robot_mapped"][:3, :3]),  # 右末端映射姿态四元数（xyzw）
        left_gripper_01=float(mapped_0["left"]["gripper_01"]),  # 左夹爪归一化开合度 [0, 1]
        right_gripper_01=float(mapped_0["right"]["gripper_01"]),  # 右夹爪归一化开合度 [0, 1]
        neck_deg=nk.copy(),  # 当前颈部三轴角快照（度）
    )
    # 将首帧虚拟观测重新编码回 20D umi_ego 状态向量，检验正逆映射闭环
    st0_reencoded = encode_robot_observation_state_20d(
        obs0_unshifted,  # 首帧观测对象
        mode="umi_ego",  # 使用与数据集一致的 umi_ego 编码模式
        kin=kin_urdf,  # 参考 URDF 运动学模型
        neck_deg_fallback=nk,  # 颈角回退值（度）
        extra_joints_deg=merged_extra_deg or None,  # 额外关节角覆盖或 None
        reference=valid_ref,  # 夹爪末端参考点名
    )
    st0_expected = states[0].copy()
    st0_expected[[9, 19]] = np.minimum(st0_expected[[9, 19]], DEFAULT_AUTOLIFE_MAX_OPEN_M)
    st0_unshifted_max_diff = float(np.max(np.abs(st0_reencoded - st0_expected)))  # 计算未偏移首帧重编码与原状态（90mm 饱和后）的最大绝对差

    # 执行 Stage 3 动作分块合成，生成基座系末端参考轨迹与腕部目标序列
    stage_3_report, T_B_E_ref, T_B_W_ref, g_ref, chunks_composed = verify_stage_3(
        ep_data=ep_data,  # 当前 episode 数据包
        raw_aligned=raw_aligned,  # 对齐后的原始 Pika 数据（或 None）
        source_identity_ok=source_identity_ok,  # 跨源身份校验布尔结果
        source_identity_info=source_identity_info,  # 跨源身份校验明细
        mapped_0=mapped_0,  # 首帧基座系映射结果
        shift_m=shift_m,  # 任务起手位平移偏移量（m）
        valid_ref=valid_ref,  # 夹爪末端参考点
        ep_idx=ep_idx,  # episode 索引
        cs=cs,  # 分块长度 H
        ke=ke,  # 每块执行步数 k_exec
    )

    fk_parity_max_m = 0.0  # 累计双臂 7-DOF FK 在自研求解器与 URDF 参考树之间的最大矩阵差
    for side in VALID_ARM_SIDES:  # 分别对左、右臂做探针关节角正运动学交叉验证
        q_probe = np.radians(np.array([-15.0, -10.0, 20.0, 60.0 if side == "left" else -60.0, 10.0, -5.0, 12.0]))  # 构造非零通用探针关节角（rad）
        T_ours = ik_solver.fk(side, q_probe)  # 调用 7-DOF IK 求解器内置 FK
        jmap = dict(merged_extra_deg)  # 复制腿腰等固定额外关节角（度）
        for jname, ang in zip(AUTOLIFE_NECK_JOINTS, nk):  # 写入颈部三轴角（度）
            jmap[jname] = float(ang)  # 设置单个颈关节角
        for jname, qv in zip(ik_solver.arm_joint_names(side), q_probe):  # 写入当前探针臂的 7 个关节角（rad -> deg）
            jmap[jname] = math.degrees(float(qv))  # 设置单个臂关节角（度）
        T_ref_fk = kin_urdf.fk(AUTOLIFE_WRIST_LINKS[side], jmap, base_link=DEFAULT_BASE_LINK)  # 用参考 URDF 树计算腕部基座系位姿
        fk_parity_max_m = max(fk_parity_max_m, float(np.max(np.abs(T_ours - T_ref_fk))))  # 更新两路 FK 最大偏差

    # 创建规范化 E* 20D 安全动作适配器并启用耦合步幅限制
    adapter = CanonicalEStar20DAdapter(
        T_left_robot_from_e_star=T_re["left"],  # 左臂 E* 到机器人末端固定外参变换
        T_right_robot_from_e_star=T_re["right"],  # 右臂 E* 到机器人末端固定外参变换
        couple_step_limits=True,  # 开启双臂联合步进限幅，保持同步协调
    )
    # 配置 Stage 5 闭环安全执行器策略与看门狗超时阈值
    cfg_s5 = SafetyConfig(
        mode=ExecutionMode.CLOSED_LOOP_SAFE,  # 使用闭环安全模式
        active_arms=("left", "right"),  # 同时启用双臂控制
        install_signal_handlers=False,  # 库函数内禁用全局信号处理器抢占
        enable_runtime_kinematic_fuses=True,  # 开启运行时运动学安全熔断
        command_timeout_s=1.0,  # 单条指令超时阈值（s）
        obs_max_age_s=1.0,  # 观测数据时效上限（s）
        anchor_max_age_s=3.0,  # 动作分块锚点最大允许时效（s）
    )

    # 运行前置缓动过渡与全序列闭环 SafeMotionExecutor 仿真回放
    backend, clock, full_T_E_ref, full_g_ref, exec_stats = run_closed_loop_execution(
        urdf_path=kin_urdf,
        ik_solver=ik_solver,  # 7-DOF 臂逆解器
        gripper_kin=gripper_kin,  # 夹爪四连杆运动学模型
        adapter=adapter,  # 20D E* 安全动作适配器
        cfg_s5=cfg_s5,  # 安全执行器配置
        valid_ref=valid_ref,  # 夹爪参考点名
        nk=nk,  # 颈部三轴角（度）
        merged_extra_deg=merged_extra_deg,  # 额外固定关节角（度）
        T_C_B_indep=T_C_B_indep,  # 相机到基座变换矩阵
        states=states,  # 原始 20D 状态序列
        T_B_E_ref=T_B_E_ref,  # 基座系末端参考轨迹
        T_B_W_ref=T_B_W_ref,  # 基座系腕部参考轨迹
        g_ref=g_ref,  # 目标夹爪归一化开合序列
        chunks_composed=chunks_composed,  # 分块锚定合成窗口序列
        n_prep=n_prep,  # 前置过渡步数
        init_pose_data=init_pose_data,  # 实机初始位姿配置（或 None）
        hz_val=hz_val,  # 闭环仿真控制频率（Hz）
    )
    # 运行四元数符号隔帧翻转压测，验证双覆盖连续性护栏有效
    flip_stress_ok, flip_stress_report = run_quat_flip_stress_test(
        ik_solver=ik_solver,  # 7-DOF 臂逆解器
        gripper_kin=gripper_kin,  # 夹爪四连杆运动学模型
        adapter=adapter,  # 20D E* 安全动作适配器
        cfg_s5=cfg_s5,  # 安全执行器配置
        T_B_W_ref=T_B_W_ref,  # 基座系腕部参考轨迹
        g_ref=g_ref,  # 目标夹爪归一化开合序列
        actions=actions,  # 原始 20D 动作序列
        nk=nk,  # 颈部三轴角（度）
        cs=cs,  # 分块长度 H
        ke=ke,  # 每块执行步数 k_exec
        hz_val=hz_val,  # 控制频率（Hz）
    )

    frame_states = backend.frame_states  # 提取仿真后端记录的逐帧关节与位姿状态
    pub_eef = backend.published_eef_commands  # 提取安全执行器实际发布的末端指令序列
    pub_grip = backend.published_gripper_commands  # 提取安全执行器实际发布的夹爪指令序列

    # 评估 Stage 4（头部相机与状态闭环）及 Stage 5（安全执行与 7-DOF IK）全部门禁指标
    stage_4_report, stage_5_report, trace_metrics = evaluate_closed_loop_reports(
        urdf_path=kin_urdf,
        ik_solver=ik_solver,  # 7-DOF 臂逆解器
        cfg_s5=cfg_s5,  # 安全执行器配置
        valid_ref=valid_ref,  # 夹爪参考点名
        hz_val=hz_val,  # 控制频率（Hz）
        nk=nk,  # 颈部三轴角（度）
        shift_m=shift_m,  # 起手位平移偏移量（m）
        merged_extra_deg=merged_extra_deg,  # 额外固定关节角（度）
        init_pose_data=init_pose_data,  # 实机初始位姿配置（或 None）
        init_pose_fk_errs=init_pose_fk_errs,  # 初始位姿 FK 误差统计
        t_bc_parity_max=t_bc_parity_max,  # 头部相机两路 FK 最大偏差
        T_C_B_indep=T_C_B_indep,  # 相机到基座变换矩阵
        st0_unshifted_max_diff=st0_unshifted_max_diff,  # 首帧未偏移状态重编码最大误差
        fk_parity_max_m=fk_parity_max_m,  # 双臂探针 FK 最大偏差
        n_prep=n_prep,  # 前置过渡步数
        n_frames=n_frames,  # 任务主体帧数
        n_chunks=len(chunks_composed),  # 动作分块总数
        states=states,  # 原始 20D 状态序列
        T_B_E_ref=T_B_E_ref,  # 任务阶段末端参考轨迹
        g_ref=g_ref,  # 任务阶段夹爪参考序列
        full_T_E_ref=full_T_E_ref,  # 含前置段的完整末端参考轨迹
        full_g_ref=full_g_ref,  # 含前置段的完整夹爪参考序列
        frame_states=frame_states,  # 后端逐帧状态记录
        pub_eef=pub_eef,  # 已发布末端指令记录
        pub_grip=pub_grip,  # 已发布夹爪指令记录
        exec_stats=exec_stats,  # 执行器步进与熔断统计
        flip_stress_ok=flip_stress_ok,  # 反号压测是否通过
        flip_stress_report=flip_stress_report,  # 反号压测详细指标
        wall_ns_now=clock.wall_ns_now(),  # 虚拟时钟当前墙钟纳秒戳
    )

    preroll_aborted = bool(exec_stats["preroll_aborted"])  # 标记前置过渡阶段是否因安全熔断提前中止
    task_frame_states = [] if preroll_aborted else (frame_states[n_prep:] if len(frame_states) > n_prep else [])  # 切片剥离前置段，仅保留任务帧用于四曲线对齐
    # 构建原始/处理后/参考/闭环回放四组对照曲线及量化证明指标
    four_curves, four_curve_metrics = build_four_curve_series(
        raw_aligned=raw_aligned,  # 对齐后的原始 Pika 数据（或 None）
        actions=actions,  # 20D 动作数组
        states=states,  # 20D 状态数组
        frame_states=task_frame_states,  # 剥离前置段后的任务帧闭环状态
        T_B_E_ref=T_B_E_ref,  # 任务末端参考位姿序列
        T_B_C_robot=T_B_C_indep,  # 独立核验后的头部相机位姿
        reference=valid_ref,  # 夹爪参考点名
    )

    # 汇总五个阶段状态，全部为 PASS 时整体结论才判为 PASS
    overall_ok = all(
        rep_sec["status"] == "PASS"  # 检查单阶段报告状态是否为 PASS
        for rep_sec in (stage_1_report, stage_2_report, stage_3_report, stage_4_report, stage_5_report)  # 遍历 Stage 1..5 报告
    )
    # 组装并规整有限浮点数后的端到端验证报告字典
    report = sanitize_finite_json(
        {
            "pipeline": "stage_1_to_5_e2e_autolife",  # 流水线固定标识名
            "overall_status": "PASS" if overall_ok else "FAIL",  # 全链路总结论
            "offline_synthetic_mode": bool(offline_any),  # 是否运行于离线合成模式
            "stage_1_data_filter": stage_1_report,  # Stage 1 数据过滤报告
            "stage_2_se3_and_gripper": stage_2_report,  # Stage 2 SE(3) 与夹爪标定报告
            "stage_3_action_chunks": stage_3_report,  # Stage 3 动作分块报告
            "stage_4_head_camera_and_state_loop": stage_4_report,  # Stage 4 头部相机与状态闭环报告
            "stage_5_safe_motion_and_7dof_ik": stage_5_report,  # Stage 5 安全执行与 7-DOF IK 报告
            "four_curve_stage2_to_4_proof": four_curve_metrics,  # 四组对照曲线统计指标
        }
    )

    # 组装供 Rerun 3D 回放与证明 SVG 渲染使用的完整轨迹字典
    trace = {
        "urdf_path": up,  # 机器人 URDF 绝对路径
        "dataset_dir": None if lerobot_dataset_dir is None else Path(lerobot_dataset_dir).resolve(),  # 数据集绝对路径或 None
        "episode_index": ep_idx,  # 当前回放的 episode 编号
        "global_indices": ep_data["global_indices"],  # Parquet 全局行索引数组（供视频解码对齐）
        "reference": valid_ref,  # 夹爪末端参考点名
        "neck_deg": nk,  # 颈部三轴角度数组（度）
        "extra_joints_deg": dict(merged_extra_deg),  # 腿腰附加关节角副本（度）
        "T_B_C_robot": T_B_C_indep,  # 基座系下头部相机光学系位姿
        "T_re": T_re,  # E* 到机器人末端的固定外参字典
        "ws_min_m": trace_metrics["ws_min_m"],  # 末端工作空间包围盒最小角点（m）
        "ws_max_m": trace_metrics["ws_max_m"],  # 末端工作空间包围盒最大角点（m）
        "control_hz": hz_val,  # 闭环仿真控制频率（Hz）
        "k_exec": ke,  # 每块执行步数 k_exec
        "preroll_steps": n_prep,  # 前置过渡步数
        "preroll_aborted": preroll_aborted,  # 前置过渡是否提前中止标志
        "frame_states": frame_states,  # 仿真后端全序列逐帧状态
        "published_eef_commands": pub_eef,  # 已发布末端位姿指令列表
        "published_gripper_commands": pub_grip,  # 已发布夹爪指令列表
        "arm_joint_names": {s: ik_solver.arm_joint_names(s) for s in VALID_ARM_SIDES},  # 左右臂 7-DOF URDF 关节名表
        "ik_pos_err_mm": trace_metrics["ik_pos_err_mm"],  # 逐帧 IK 位置追踪误差（mm）
        "ik_max_dq_deg": trace_metrics["ik_max_dq_deg"],  # 逐帧最大单关节步进角变化（度）
        "motor_deg_all": trace_metrics["motor_deg_all"],  # 逐帧双臂电机角度序列（度）
        "urdf_grip_deg_all": trace_metrics["urdf_grip_deg_all"],  # 逐帧 URDF 夹爪主关节角序列（度）
        "four_curves": four_curves,  # 四组对照曲线原始时间序列
        "quat_continuity": trace_metrics["quat_continuity"],  # 四元数流符号连续性指标
    }
    return report, trace  # 返回报告与轨迹供 CLI 输出和可视化渲染
