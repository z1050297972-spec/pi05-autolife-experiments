#!/usr/bin/env python3
"""Stage 1 -> Stage 5 端到端闭环连贯验证、四组曲线对比与 AutoLife 310 Rerun 3D 全臂操作回放台 CLI。

底层运动学与安全执行一律复用 ``rigid_body`` / ``relative_pose`` / ``robot_safety`` / ``data_pipeline.raw_sync``，
端到端仿真编排拆分为单功能模块：
  - ``sim_clock.py``：确定性虚拟时钟与边界校验辅助
  - ``urdf_sim_backend.py``：实现 ``RobotBackend`` 的原子提交 7-DOF URDF 仿真后端
  - ``dataset_episode_loader.py``：原始/LeRobot Parquet 严格对齐加载与离线合成轨迹
  - ``video_frame_decoder.py``：AV1/MP4 三路相机帧按需解码
  - ``upstream_gates.py``：前置门禁核验、跨源身份绑定与块锚定窗口合成
  - ``curve_builder.py``：四组对照曲线与四元数流连续性量化
  - ``closed_loop_gates.py``：前置过渡、闭环追踪、URDF 速度限位与工作空间评估
  - ``preroll_executor.py``：余弦缓动前置过渡、``SafeMotionExecutor`` 步进与隔帧反号压测
  - ``pipeline.py``：全链路主编排 ``run_stage_1_to_5_e2e``
  - ``rerun_blueprint.py`` + ``rerun_viz.py``：纯 ASCII Rerun 3D AutoLife URDF + 三时间轴 + 4-Tab 曲线 ``.rrd`` 生成
  - ``svg_report.py``：6 面板工程证明 SVG 绘制
"""

from __future__ import annotations  # 延迟解析类型注解以支持前向引用与联合语法

import argparse  # 解析命令行参数
import json  # 序列化端到端验证报告为 JSON
import sys  # 操作模块搜索路径以支持脚本直跑
from pathlib import Path  # 统一处理跨平台文件路径对象

if __package__ in (None, ""):  # 以脚本直接运行时，将实验根目录及分类目录加入导入路径
    _root = next(
        (
            p
            for p in Path(__file__).resolve().parents
            if (p / "pyproject.toml").is_file() or (p / "config" / "virtual_camera.yaml").is_file()
        ),
        Path(__file__).resolve().parents[3],
    )
    for _sub in ("robot_ops", "policy", "embodiment", "core", ""):
        _cand = _root / _sub if _sub else _root
        if _cand.is_dir() and str(_cand) not in sys.path:
            sys.path.insert(0, str(_cand))

from embodiment_specs import (
    AUTOLIFE_ARM_JOINT_NAMES,
    AUTOLIFE_GRIPPER_MIMICS,
    AUTOLIFE_LEG_WAIST_JOINTS,
    VALID_GRIPPER_REFS,
)
from robot_kinematics import Bimanual7DofArmIK, ParallelFourBarGripperKinematics
from robot_posture.config_loader import CONTROLLER_MODES, DEFAULT_CONTROLLER_MODE
from robot_posture.rollout_init_pose import DEFAULT_INIT_POSE_JSON, load_rollout_init_pose_json
from verification.ascii_json import sanitize_finite_json
from verification.e2e_sim.dataset_episode_loader import (
    DATASET_NATIVE_FPS,
    DEFAULT_CHUNK_SIZE,
    DEFAULT_K_EXEC,
    DEFAULT_LEROBOT_DATASET,
    DEFAULT_PIKA_EXPORTER,
    DEFAULT_PIKA_MAX_OPEN_MM,
    DEFAULT_RAW_EPISODE,
)
from verification.e2e_sim.pipeline import (
    DEFAULT_CONTROL_HZ,
    DEFAULT_PREROLL_STEPS,
    DEFAULT_READY_OFFSET_M,
    run_stage_1_to_5_e2e,
)
from verification.e2e_sim.rerun_viz import generate_stage_1_to_5_rerun
from verification.e2e_sim.sim_clock import VirtualClock
from verification.e2e_sim.svg_report import generate_stage_1_to_5_svg
from verification.e2e_sim.urdf_sim_backend import (
    AutolifeUrdfSimBackend,
    DEFAULT_NECK_DEG,
    DEFAULT_URDF,
    make_autolife_arm_ik,
    make_autolife_gripper_kinematics,
    make_autolife_gripper_spec,
)
from verification.paths import artifacts_dir

ARTIFACTS_DIR = artifacts_dir("e2e")
DEFAULT_OUT_JSON = ARTIFACTS_DIR / "stage_1_to_5_e2e_report.json"
DEFAULT_OUT_RRD = ARTIFACTS_DIR / "stage_1_to_5_e2e_autolife.rrd"
DEFAULT_OUT_SVG = ARTIFACTS_DIR / "images/stage_1_to_5_e2e_proof.svg"

__all__ = [
    "ARTIFACTS_DIR",
    "AUTOLIFE_ARM_JOINT_NAMES",
    "AUTOLIFE_GRIPPER_MIMICS",
    "AUTOLIFE_LEG_WAIST_JOINTS",
    "AutolifeUrdfSimBackend",
    "Bimanual7DofArmIK",
    "DATASET_NATIVE_FPS",
    "DEFAULT_CHUNK_SIZE",
    "DEFAULT_CONTROL_HZ",
    "DEFAULT_INIT_POSE_JSON",
    "DEFAULT_K_EXEC",
    "DEFAULT_LEROBOT_DATASET",
    "DEFAULT_NECK_DEG",
    "DEFAULT_OUT_JSON",
    "DEFAULT_OUT_RRD",
    "DEFAULT_OUT_SVG",
    "DEFAULT_PIKA_EXPORTER",
    "DEFAULT_PIKA_MAX_OPEN_MM",
    "DEFAULT_PREROLL_STEPS",
    "DEFAULT_RAW_EPISODE",
    "DEFAULT_READY_OFFSET_M",
    "DEFAULT_URDF",
    "ParallelFourBarGripperKinematics",
    "VirtualClock",
    "build_arg_parser",
    "generate_stage_1_to_5_rerun",
    "generate_stage_1_to_5_svg",
    "load_rollout_init_pose_json",
    "main",
    "make_autolife_arm_ik",
    "make_autolife_gripper_kinematics",
    "make_autolife_gripper_spec",
    "run_stage_1_to_5_e2e",
]


def build_arg_parser() -> argparse.ArgumentParser:  # 构造回放台命令行参数解析器
    # 初始化 ArgumentParser 并填写用途说明
    p = argparse.ArgumentParser(
        description="Stage 1 -> Stage 5 AutoLife 310 端到端闭环验证、四组曲线与 Rerun 3D 回放生成"  # CLI 帮助文本标题
    )
    p.add_argument("--urdf", type=Path, default=DEFAULT_URDF)  # 指定 AutoLife 310 机器人 URDF 路径
    # 允许显式传入实机初始位姿 JSON 文件覆盖默认发现逻辑
    p.add_argument(
        "--init-pose-json",  # 参数长选项名
        type=Path,  # 自动转为 Path 对象
        default=None,  # 缺省留空以区分显式指定与自动加载
        help="显式指定实机 rollout_init_pose.json（缺省时真实模式自动读取默认路径）",  # 帮助说明
    )
    # 提供开关以跳过实机初始位姿并退回零位站姿
    p.add_argument(
        "--no-init-pose",  # 参数长选项名
        action="store_true",  # 出现该开关时设为 True
        help="仅合成测试可省略初始位姿文件",  # 帮助说明
    )
    p.add_argument("--raw-episode", type=Path, default=DEFAULT_RAW_EPISODE)  # 指定原始 Pika episode 目录
    p.add_argument("--lerobot-dataset", type=Path, default=DEFAULT_LEROBOT_DATASET)  # 指定 LeRobot v3.0 数据集目录
    p.add_argument("--table-calibration", type=Path, help="AutoLife 实测桌面标定（基座 ← 桌面），录制回放必填")
    p.add_argument("--episode-index", type=int, default=0)  # 选择要回放验证的 episode 索引
    p.add_argument("--reference", choices=list(VALID_GRIPPER_REFS), default="pad_bbox_center")  # 夹爪末端参考点定义
    p.add_argument("--neck-pitch-deg", type=float, default=None)  # 可选覆盖颈部俯仰角（度）
    p.add_argument("--ready-offset-x-m", type=float, default=DEFAULT_READY_OFFSET_M[0])  # 起手位沿基座 +X 前移量（m）
    p.add_argument("--chunk-size", type=int, default=DEFAULT_CHUNK_SIZE)  # 动作分块长度 H（步）
    p.add_argument("--k-exec", type=int, default=DEFAULT_K_EXEC)  # 每块执行前 k_exec 步后重锚
    p.add_argument("--control-hz", type=float, default=DEFAULT_CONTROL_HZ)  # 闭环仿真回放控制频率（Hz）
    p.add_argument("--controller-mode", choices=CONTROLLER_MODES, default=DEFAULT_CONTROLLER_MODE,
                   help="选择离线回放的机载限速表，不切换真机模式")
    # 控制从实机初始位姿平滑过渡到起手位的余弦缓动步数
    p.add_argument(
        "--preroll-steps",  # 参数长选项名
        type=int,  # 解析为整数步数
        default=None,  # 缺省由 pipeline 依据是否加载初始位姿决定默认值
        help="默认直接从统一初始位姿回放，显式设置非零偏移时默认过渡 24 步",  # 帮助说明
    )
    p.add_argument("--stride", type=int, default=2)  # 写入 Rerun .rrd 时的抽帧步长
    p.add_argument("--no-video", action="store_true")  # 关闭三路相机视频帧解码写入
    p.add_argument("--offline-synthetic", action="store_true", help="显式启用离线合成轨迹（零外部数据集依赖）")  # 无外部数据依赖合成模式
    p.add_argument("--out-json", type=Path, default=DEFAULT_OUT_JSON)  # 验证报告 JSON 输出路径
    p.add_argument("--out-rrd", type=Path, default=DEFAULT_OUT_RRD)  # Rerun 3D 回放产物输出路径
    p.add_argument("--out-svg", type=Path, default=DEFAULT_OUT_SVG)  # 6 面板证明 SVG 输出路径
    p.add_argument("--skip-rrd", action="store_true")  # 跳过 Rerun .rrd 文件生成
    p.add_argument("--skip-svg", action="store_true")  # 跳过证明 SVG 图生成
    return p  # 返回构造完成的解析器


def main(argv: list[str] | None = None) -> int:  # CLI 主入口，返回进程退出码（0 通过，1 失败）
    parser = build_arg_parser()  # 创建命令行解析器实例
    args = parser.parse_args(argv)  # 解析传入参数（None 时读取 sys.argv）
    if args.no_init_pose and args.init_pose_json is not None:  # 拦截互斥的初始位姿选项组合
        parser.error("Cannot specify both --no-init-pose and --init-pose-json.")  # 报告参数冲突并退出
    if not args.offline_synthetic and args.table_calibration is None:
        parser.error("录制数据回放需要 --table-calibration 指定机器人端桌面标定。")
    raw_ep = None if args.offline_synthetic else args.raw_episode  # 离线合成模式下禁用原始数据目录
    lr_ds = None if args.offline_synthetic else args.lerobot_dataset  # 离线合成模式下禁用 LeRobot 数据目录
    if args.init_pose_json is not None:  # 优先使用用户显式指定的初始位姿 JSON
        init_json: Path | None = args.init_pose_json  # 记录显式初始位姿路径
    elif args.no_init_pose or args.offline_synthetic:  # 显式忽略初始位姿或离线模式时不加载实机 JSON
        init_json = None  # 清空初始位姿路径
    else:
        init_json = DEFAULT_INIT_POSE_JSON
    if args.neck_pitch_deg is None:  # 未指定颈部俯仰角覆盖值时沿用初始配置或默认角
        neck_override = None  # 不向编排函数传颈角覆盖
    else:  # 仅替换俯仰角分量，其余两轴保留自初始位姿或默认颈角
        base_nk = load_rollout_init_pose_json(init_json)["neck_deg"] if init_json is not None else DEFAULT_NECK_DEG  # 选取基准颈角三元组
        neck_override = (float(base_nk[0]), float(args.neck_pitch_deg), float(base_nk[2]))  # [roll, pitch, yaw]（度）

    # 调用 Stage 1 -> 5 全链路闭环验证并返回 JSON 报告与可视化轨迹
    report, trace = run_stage_1_to_5_e2e(
        urdf_path=args.urdf,  # 机器人 URDF 模型路径
        raw_episode_dir=raw_ep,  # 原始 Pika episode 目录或 None
        lerobot_dataset_dir=lr_ds,  # LeRobot 数据集目录或 None
        table_calibration=args.table_calibration,
        init_pose_json=init_json,  # 实机初始位姿 JSON 路径或 None
        episode_index=args.episode_index,  # 目标 episode 索引
        reference=args.reference,  # 夹爪参考点名
        neck_deg=neck_override,  # 可选颈部三轴角度覆盖（度）
        start_offset_m=(float(args.ready_offset_x_m), 0.0, 0.0),  # 仅沿 +X_B 应用起手位平移偏移（m）
        chunk_size=args.chunk_size,  # 动作分块长度 H
        k_exec=args.k_exec,  # 滚动重锚步数 k_exec
        control_hz=args.control_hz,  # 闭环仿真控制频率（Hz）
        controller_mode=args.controller_mode,
        preroll_steps=args.preroll_steps,  # 前置平滑过渡步数（或 None 取默认）
        allow_offline_synthetic=bool(args.offline_synthetic),  # 显式授权离线合成模式
    )

    if not args.skip_rrd and args.out_rrd is not None:  # 未跳过且路径有效时写出 Rerun 回放
        # 渲染 3D AutoLife 模型、时间轴及曲线到 .rrd 文件
        report["rerun_artifact"] = generate_stage_1_to_5_rerun(
            args.out_rrd, trace, stride=args.stride, include_video=not args.no_video  # 按步长抽帧并按开关决定是否含视频
        )
    if not args.skip_svg and args.out_svg is not None:  # 未跳过且路径有效时写出证明 SVG
        report["svg_artifact"] = generate_stage_1_to_5_svg(args.out_svg, report, trace)  # 生成 6 面板工程验证图

    if args.out_json is not None:  # 报告输出路径非空时落盘 JSON
        args.out_json.parent.mkdir(parents=True, exist_ok=True)  # 自动创建缺失的父目录
        # 规整非有限浮点并按 UTF-8 美化格式写入报告 JSON
        args.out_json.write_text(
            json.dumps(sanitize_finite_json(report), ensure_ascii=False, indent=2, allow_nan=False) + "\n",  # 禁用 NaN 并保留中文
            encoding="utf-8",  # 显式使用 UTF-8 编码写盘
        )

    print(f"=== Stage 1 -> Stage 5 End-to-End AutoLife 310 Playback => {report['overall_status']} ===")  # 打印全链路总结论
    # 依次打印五个阶段的 PASS/FAIL 门禁状态
    for k in (
        "stage_1_data_filter",  # Stage 1 原始数据过滤与片段门禁键
        "stage_2_se3_and_gripper",  # Stage 2 SE(3) 标定与夹爪门禁键
        "stage_3_action_chunks",  # Stage 3 动作分块合成门禁键
        "stage_4_inter_hand_and_state_loop",  # Stage 4 桌面状态与双爪关系闭环门禁键
        "stage_5_safe_motion_and_7dof_ik",  # Stage 5 安全执行与 7-DOF IK 门禁键
    ):
        print(f"  [{report[k]['status']}] {k}")  # 输出单阶段门禁状态行
    fc_m = report["four_curve_stage2_to_4_proof"]  # 取出四组曲线对照指标字典
    # 汇总右臂原始->处理后步进位置误差、夹爪皮尔逊相关系数与双手相对误差
    print(
        f"  [4-CURVE] Right Raw->Proc: step_pos {fc_m['right']['raw_local_step_max_pos_diff_mm']:.2f}mm -> "  # 原始 vs 处理后最大步进位差（mm）
        f"{fc_m['right']['proc_estar_step_max_pos_diff_mm']:.4f}mm | "  # E* 规范化后最大步进位差（mm）
        f"gripper r: {fc_m['right']['raw_gripper_pearson_corr']:+.3f} -> "  # 原始夹爪相关系数 r
        f"{fc_m['right']['proc_gripper_pearson_corr']:+.4f} | "  # 处理后夹爪相关系数 r
        f"inter-hand H_t: {fc_m['inter_hand_H_t_max_pos_diff_mm']:.4f}mm"  # 双手间刚体变换 H_t 最大位置偏差（mm）
    )
    if "rerun_artifact" in report:  # 若生成了 Rerun 产物则补充打印摘要
        ra = report["rerun_artifact"]  # 取出 Rerun 产物元数据
        # 打印 .rrd 路径、体积、记录帧数、动画关节数及视频帧数
        print(
            f"  [RRD] {ra['rrd_path']} ({ra['size_mb']:.3f} MB, {ra['frames_logged']} frames, "  # 路径、体积（MB）与轨迹帧数
            f"{ra['animated_urdf_joints_count']} animated URDF joints, video={ra['video_frames_logged']})"  # 驱动关节数与视频帧数
        )
    return 0 if report["overall_status"] == "PASS" else 1  # 全通过返回 0，否则返回 1


if __name__ == "__main__":  # 作为独立脚本执行时触发 CLI 主入口
    raise SystemExit(main())  # 以 main 的返回值作为进程退出码
