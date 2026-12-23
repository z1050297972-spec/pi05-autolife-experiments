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

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

if __package__ in (None, ""):  # 以脚本直接运行时，将实验根目录加入导入路径
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from relative_pose.contract_20d import VALID_GRIPPER_REFS
from rigid_body.arm_ik_7dof import Autolife7DofArmIK, DEFAULT_NECK_DEG, DEFAULT_URDF
from rigid_body.autolife_extrinsics import AUTOLIFE_LEG_WAIST_JOINTS
from rigid_body.gripper_four_bar import AUTOLIFE_GRIPPER_MIMICS, AutolifeGripperKinematics
from rigid_body.rollout_init_pose import (
    AUTOLIFE_ARM_JOINT_SUFFIXES,
    DEFAULT_INIT_POSE_JSON,
    load_rollout_init_pose_json,
)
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
from verification.e2e_sim.urdf_sim_backend import AutolifeUrdfSimBackend
from verification.paths import artifacts_dir

ARTIFACTS_DIR = artifacts_dir("e2e")
DEFAULT_OUT_JSON = ARTIFACTS_DIR / "stage_1_to_5_e2e_report.json"
DEFAULT_OUT_RRD = ARTIFACTS_DIR / "stage_1_to_5_e2e_autolife.rrd"
DEFAULT_OUT_SVG = ARTIFACTS_DIR / "images/stage_1_to_5_e2e_proof.svg"

__all__ = [
    "ARTIFACTS_DIR",
    "AUTOLIFE_ARM_JOINT_SUFFIXES",
    "AUTOLIFE_GRIPPER_MIMICS",
    "AUTOLIFE_LEG_WAIST_JOINTS",
    "Autolife7DofArmIK",
    "AutolifeGripperKinematics",
    "AutolifeUrdfSimBackend",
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
    "VirtualClock",
    "build_arg_parser",
    "generate_stage_1_to_5_rerun",
    "generate_stage_1_to_5_svg",
    "load_rollout_init_pose_json",
    "main",
    "run_stage_1_to_5_e2e",
]


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Stage 1 -> Stage 5 AutoLife 310 端到端闭环验证、四组曲线与 Rerun 3D 回放生成"
    )
    p.add_argument("--urdf", type=Path, default=DEFAULT_URDF)
    p.add_argument(
        "--init-pose-json",
        type=Path,
        default=None,
        help="显式指定实机 rollout_init_pose.json（缺省时真实模式自动读取默认路径）",
    )
    p.add_argument(
        "--no-init-pose",
        action="store_true",
        help="忽略 rollout_init_pose.json，退回直立零位 + --neck-pitch-deg",
    )
    p.add_argument("--raw-episode", type=Path, default=DEFAULT_RAW_EPISODE)
    p.add_argument("--lerobot-dataset", type=Path, default=DEFAULT_LEROBOT_DATASET)
    p.add_argument("--episode-index", type=int, default=0)
    p.add_argument("--reference", choices=list(VALID_GRIPPER_REFS), default="pad_bbox_center")
    p.add_argument("--neck-pitch-deg", type=float, default=None)
    p.add_argument("--ready-offset-x-m", type=float, default=DEFAULT_READY_OFFSET_M[0])
    p.add_argument("--chunk-size", type=int, default=DEFAULT_CHUNK_SIZE)
    p.add_argument("--k-exec", type=int, default=DEFAULT_K_EXEC)
    p.add_argument("--control-hz", type=float, default=DEFAULT_CONTROL_HZ)
    p.add_argument(
        "--preroll-steps",
        type=int,
        default=None,
        help="从 rollout_init_pose.json 实机双臂平滑过渡到起手位的步数（默认 24，传 0 跳过）",
    )
    p.add_argument("--stride", type=int, default=2)
    p.add_argument("--no-video", action="store_true")
    p.add_argument("--offline-synthetic", action="store_true", help="显式启用离线合成轨迹（零外部数据集依赖）")
    p.add_argument("--out-json", type=Path, default=DEFAULT_OUT_JSON)
    p.add_argument("--out-rrd", type=Path, default=DEFAULT_OUT_RRD)
    p.add_argument("--out-svg", type=Path, default=DEFAULT_OUT_SVG)
    p.add_argument("--skip-rrd", action="store_true")
    p.add_argument("--skip-svg", action="store_true")
    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    if args.no_init_pose and args.init_pose_json is not None:
        parser.error("Cannot specify both --no-init-pose and --init-pose-json.")
    raw_ep = None if args.offline_synthetic else args.raw_episode
    lr_ds = None if args.offline_synthetic else args.lerobot_dataset
    if args.init_pose_json is not None:
        init_json: Path | None = args.init_pose_json
    elif args.no_init_pose or args.offline_synthetic:
        init_json = None
    else:
        init_json = DEFAULT_INIT_POSE_JSON if DEFAULT_INIT_POSE_JSON.is_file() else None
    if args.neck_pitch_deg is None:
        neck_override = None
    else:
        base_nk = load_rollout_init_pose_json(init_json)["neck_deg"] if init_json is not None else DEFAULT_NECK_DEG
        neck_override = (float(base_nk[0]), float(args.neck_pitch_deg), float(base_nk[2]))

    report, trace = run_stage_1_to_5_e2e(
        urdf_path=args.urdf,
        raw_episode_dir=raw_ep,
        lerobot_dataset_dir=lr_ds,
        init_pose_json=init_json,
        episode_index=args.episode_index,
        reference=args.reference,
        neck_deg=neck_override,
        start_offset_m=(float(args.ready_offset_x_m), 0.0, 0.0),
        chunk_size=args.chunk_size,
        k_exec=args.k_exec,
        control_hz=args.control_hz,
        preroll_steps=args.preroll_steps,
        allow_offline_synthetic=bool(args.offline_synthetic),
    )

    if not args.skip_rrd and args.out_rrd is not None:
        report["rerun_artifact"] = generate_stage_1_to_5_rerun(
            args.out_rrd, trace, stride=args.stride, include_video=not args.no_video
        )
    if not args.skip_svg and args.out_svg is not None:
        report["svg_artifact"] = generate_stage_1_to_5_svg(args.out_svg, report, trace)

    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(
            json.dumps(sanitize_finite_json(report), ensure_ascii=False, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )

    print(f"=== Stage 1 -> Stage 5 End-to-End AutoLife 310 Playback => {report['overall_status']} ===")
    for k in (
        "stage_1_data_filter",
        "stage_2_se3_and_gripper",
        "stage_3_action_chunks",
        "stage_4_head_camera_and_state_loop",
        "stage_5_safe_motion_and_7dof_ik",
    ):
        print(f"  [{report[k]['status']}] {k}")
    fc_m = report["four_curve_stage2_to_4_proof"]
    print(
        f"  [4-CURVE] Right Raw->Proc: step_pos {fc_m['right']['raw_local_step_max_pos_diff_mm']:.2f}mm -> "
        f"{fc_m['right']['proc_estar_step_max_pos_diff_mm']:.4f}mm | "
        f"gripper r: {fc_m['right']['raw_gripper_pearson_corr']:+.3f} -> "
        f"{fc_m['right']['proc_gripper_pearson_corr']:+.4f} | "
        f"inter-hand H_t: {fc_m['inter_hand_H_t_max_pos_diff_mm']:.4f}mm"
    )
    if "rerun_artifact" in report:
        ra = report["rerun_artifact"]
        print(
            f"  [RRD] {ra['rrd_path']} ({ra['size_mb']:.3f} MB, {ra['frames_logged']} frames, "
            f"{ra['animated_urdf_joints_count']} animated URDF joints, video={ra['video_frames_logged']})"
        )
    return 0 if report["overall_status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
