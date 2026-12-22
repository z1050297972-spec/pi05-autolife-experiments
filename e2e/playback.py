#!/usr/bin/env python3
"""Stage 1 -> Stage 5 端到端闭环连贯验证、四组曲线对比与 AutoLife 310 Rerun 3D 全臂操作回放台 CLI。

本文件为轻量命令行编排入口并重导出顶层公共符号，具体实现已按单一职责拆分至：
  - ``e2e/kinematics.py``：AutoLife 310 7-DOF IK、4 连杆夹爪运动学与实机初姿快照解析
  - ``e2e/sim_backend.py``：虚拟时钟与原子提交 7-DOF URDF 仿真后端
  - ``e2e/dataset_loader.py``：原始/LeRobot Parquet 严格对齐加载、离线合成轨迹与视频解码
  - ``e2e/stage_checks.py``：Stage 1->3 前置门禁核验、跨源身份绑定与块锚定窗口合成
  - ``e2e/metrics.py``：四组对照曲线与 Stage 4/5 量化门禁评估
  - ``e2e/pipeline.py``：前置平滑过渡、Stage 5 闭环执行与端到端编排主流程
  - ``e2e/rerun_viz.py``：纯 ASCII Rerun 3D AutoLife URDF + 三时间轴 + 4-Tab 曲线 ``.rrd`` 生成
  - ``e2e/svg_report.py``：6 面板工程证明 SVG 绘制
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

if __package__ in (None, ""):  # 以脚本直接运行时，将实验根目录加入导入路径
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from common.contract import VALID_GRIPPER_REFS
from common.paths import artifacts_dir
from e2e.dataset_loader import (
    DATASET_NATIVE_FPS,
    DEFAULT_CHUNK_SIZE,
    DEFAULT_K_EXEC,
    DEFAULT_LEROBOT_DATASET,
    DEFAULT_PIKA_EXPORTER,
    DEFAULT_PIKA_MAX_OPEN_MM,
    DEFAULT_RAW_EPISODE,
)
from e2e.kinematics import (
    AUTOLIFE_ARM_JOINT_SUFFIXES,
    AUTOLIFE_GRIPPER_MIMICS,
    AUTOLIFE_LEG_WAIST_JOINTS,
    Autolife7DofArmIK,
    AutolifeGripperKinematics,
    DEFAULT_INIT_POSE_JSON,
    DEFAULT_NECK_DEG,
    DEFAULT_URDF,
    load_rollout_init_pose_json,
)
from e2e.pipeline import (
    DEFAULT_CONTROL_HZ,
    DEFAULT_PREROLL_STEPS,
    DEFAULT_READY_OFFSET_M,
    run_stage_1_to_5_e2e,
)
from e2e.rerun_viz import generate_stage_1_to_5_rerun
from e2e.sim_backend import AutolifeUrdfSimBackend, VirtualClock
from e2e.svg_report import generate_stage_1_to_5_svg
from e2e.validation import sanitize_json_strict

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
            json.dumps(sanitize_json_strict(report), ensure_ascii=False, indent=2, allow_nan=False) + "\n",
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
