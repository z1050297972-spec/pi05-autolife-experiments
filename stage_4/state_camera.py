#!/usr/bin/env python3
"""Stage 4: 消除 observation.state 分布偏移 —— 统一到头部相机光学系 C（方案 A）与纯 UMI 消融兼容。

本文件为轻量 CLI 入口并完整重导出全部公共/内部兼容符号，核心实现按单一职责拆分至：
  - ``stage_4/encoding.py``：手眼外参/内参加载、20D 状态编解码、AutoLife 额头相机 FK 与 2D 视觉重投影
  - ``stage_4/kinematics_gates.py``：原始/合成序列加载、Gate 1 参考系不变性/胸前映射往返、Gate 2 额头光学系与真机快照 FK
  - ``stage_4/reprojection_gate.py``：合成重投影精度、内参交叉核对、2×3 接触表与 Gate 3 实拍重投影/胸前工作空间验收
  - ``stage_4/dataset_gate.py``：LeRobot Parquet 严格读取、Gate 4 双模式契约/导出器对齐与 Stage 4 全流程门禁编排
  - ``stage_4/viz.py``：纯 ASCII Rerun 3D/2D 联动 ``.rrd`` 验证台与双联工程证明 SVG 绘制
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

if __package__ in (None, ""):  # 以脚本直接运行时，将实验根目录加入导入路径
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from common.contract import VALID_GRIPPER_REFS
from stage_4.dataset_gate import (
    _load_lerobot_parquet_episodes_strict,
    verify_lerobot_state_and_umi_ablation,
    verify_stage_4_state_alignment,
)
from stage_4.encoding import (
    ACTION_20D_NAMES,
    ARTIFACTS_DIR,
    AUTOLIFE_NECK_JOINTS,
    ArmSide,
    DEFAULT_BASE_LINK,
    DEFAULT_CAMERA_LINK,
    DEFAULT_ERGONOMIC_NECK_DEG,
    DEFAULT_HANDEYE_YAML,
    DEFAULT_LEROBOT_DATASET,
    DEFAULT_LIVE_EEF_JSON,
    DEFAULT_LIVE_JOINTS_JSON,
    DEFAULT_PIKA_EXPORTER,
    DEFAULT_PIKA_MAX_OPEN_M,
    DEFAULT_RAW_EPISODE,
    DEFAULT_STAGE_5_SAFETY,
    DEFAULT_URDF,
    EXPECTED_CAMERA_FEATURE_MAP_BY_MODE,
    EXPECTED_CHUNK_STATS_SCHEMA,
    EXPECTED_EMPTY_CAMERAS_BY_MODE,
    EXPECTED_ROTATION_6D_ORDER,
    EXPECTED_STATE_FORMAT_BY_MODE,
    R_LINK_FROM_OPTICAL,
    STAGE5_DEFAULT_WS_MAX_M,
    STAGE5_DEFAULT_WS_MIN_M,
    STAGE_2_DIR,
    STAGE_3_DIR,
    STAGE_4_DIR,
    STATE_20D_NAMES,
    StateMode,
    VALID_STATE_MODES,
    _assert_pure_ascii,
    _is_exact_int,
    _pack_state_20d_from_se3,
    _validate_state_mode,
    compute_autolife_head_camera_pose,
    encode_autolife_state_20d,
    encode_pika_state_20d,
    encode_robot_observation_state_20d,
    load_camera_intrinsics,
    load_ego_extrinsics_se3,
    map_camera_state_to_autolife_chest,
    project_canonical_axes_to_head_image,
    unpack_state_20d,
)
from stage_4.kinematics_gates import (
    _build_synthetic_pika_sequence,
    _load_raw_episode_with_head,
    verify_autolife_head_camera_and_live_snapshot,
    verify_frame_invariance_and_roundtrip,
)
from stage_4.reprojection_gate import (
    _build_reprojection_contact_sheet,
    _cross_check_intrinsics_vs_handeye_yaml,
    _verify_synthetic_reprojection_accuracy,
    verify_real_episode_reprojection_and_chest_mapping,
)
from stage_4.viz import generate_stage_4_proof_svg, generate_stage_4_rerun

__all__ = [
    "ACTION_20D_NAMES",
    "ARTIFACTS_DIR",
    "AUTOLIFE_NECK_JOINTS",
    "ArmSide",
    "DEFAULT_BASE_LINK",
    "DEFAULT_CAMERA_LINK",
    "DEFAULT_ERGONOMIC_NECK_DEG",
    "DEFAULT_HANDEYE_YAML",
    "DEFAULT_LEROBOT_DATASET",
    "DEFAULT_LIVE_EEF_JSON",
    "DEFAULT_LIVE_JOINTS_JSON",
    "DEFAULT_PIKA_EXPORTER",
    "DEFAULT_PIKA_MAX_OPEN_M",
    "DEFAULT_RAW_EPISODE",
    "DEFAULT_STAGE_5_SAFETY",
    "DEFAULT_URDF",
    "EXPECTED_CAMERA_FEATURE_MAP_BY_MODE",
    "EXPECTED_CHUNK_STATS_SCHEMA",
    "EXPECTED_EMPTY_CAMERAS_BY_MODE",
    "EXPECTED_ROTATION_6D_ORDER",
    "EXPECTED_STATE_FORMAT_BY_MODE",
    "R_LINK_FROM_OPTICAL",
    "STAGE5_DEFAULT_WS_MAX_M",
    "STAGE5_DEFAULT_WS_MIN_M",
    "STAGE_2_DIR",
    "STAGE_3_DIR",
    "STAGE_4_DIR",
    "STATE_20D_NAMES",
    "StateMode",
    "VALID_STATE_MODES",
    "build_arg_parser",
    "compute_autolife_head_camera_pose",
    "encode_autolife_state_20d",
    "encode_pika_state_20d",
    "encode_robot_observation_state_20d",
    "generate_stage_4_proof_svg",
    "generate_stage_4_rerun",
    "load_camera_intrinsics",
    "load_ego_extrinsics_se3",
    "main",
    "map_camera_state_to_autolife_chest",
    "project_canonical_axes_to_head_image",
    "unpack_state_20d",
    "verify_autolife_head_camera_and_live_snapshot",
    "verify_frame_invariance_and_roundtrip",
    "verify_lerobot_state_and_umi_ablation",
    "verify_real_episode_reprojection_and_chest_mapping",
    "verify_stage_4_state_alignment",
]


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Stage 4: Camera-frame 20D observation.state alignment, reprojection & Pure UMI verification"
    )
    parser.add_argument("--urdf", type=Path, default=DEFAULT_URDF)
    parser.add_argument("--reference", choices=VALID_GRIPPER_REFS, default="pad_bbox_center")
    parser.add_argument("--handeye-yaml", type=Path, default=None)
    parser.add_argument("--raw-episode", type=Path, default=None)
    parser.add_argument("--lerobot-dataset", type=Path, default=None)
    parser.add_argument("--live-joints", type=Path, default=None)
    parser.add_argument("--live-eef", type=Path, default=None)
    parser.add_argument("--offline-synthetic", action="store_true", help="显式启用离线合成模式（跳过缺失的真实录制与数据集）")
    parser.add_argument("--stride", type=int, default=4)
    parser.add_argument("--out-report", type=Path, default=ARTIFACTS_DIR / "stage_4_report.json")
    parser.add_argument("--out-rrd", type=Path, default=ARTIFACTS_DIR / "stage_4_verify.rrd")
    parser.add_argument(
        "--out-contact-sheet",
        type=Path,
        default=ARTIFACTS_DIR / "images" / "stage_4_head_reprojection_grid.jpg",
    )
    parser.add_argument(
        "--out-svg",
        type=Path,
        default=ARTIFACTS_DIR / "images" / "stage_4_state_alignment_proof.svg",
    )
    parser.add_argument("--skip-rerun", action="store_true")
    parser.add_argument("--no-video", action="store_true")
    parser.add_argument("--visual-signoff-status", type=str, default=None, help="显式记录实拍人工视觉重投影签收状态（ASCII）")
    parser.add_argument("--visual-signoff-note", type=str, default=None, help="显式视觉签收说明")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)

    hy = args.handeye_yaml if args.handeye_yaml is not None else (None if args.offline_synthetic else DEFAULT_HANDEYE_YAML)
    raw_ep = args.raw_episode if args.raw_episode is not None else (None if args.offline_synthetic else DEFAULT_RAW_EPISODE)
    ds_dir = args.lerobot_dataset if args.lerobot_dataset is not None else (None if args.offline_synthetic else DEFAULT_LEROBOT_DATASET)
    lj = args.live_joints if args.live_joints is not None else (None if args.offline_synthetic else DEFAULT_LIVE_JOINTS_JSON)
    le = args.live_eef if args.live_eef is not None else (None if args.offline_synthetic else DEFAULT_LIVE_EEF_JSON)
    sheet_path = args.out_contact_sheet if raw_ep is not None else None

    # 若提供真实 raw_ep，仅解析一次 JSON 并在 Gate 1 / Gate 3 / Rerun 间共享（消除 3x 重复 I/O）
    preloaded_raw: dict[str, Any] | None = None
    if raw_ep is not None:
        if not Path(raw_ep).resolve().is_dir():
            raise FileNotFoundError(f"Raw episode directory not found: {Path(raw_ep).resolve()}")
        preloaded_raw = _load_raw_episode_with_head(raw_ep)

    report = verify_stage_4_state_alignment(
        urdf_path=args.urdf,
        reference=args.reference,
        handeye_yaml=hy,
        raw_episode_dir=raw_ep,
        lerobot_dataset_dir=ds_dir,
        live_joints_json=lj,
        live_eef_json=le,
        out_contact_sheet=sheet_path,
        allow_offline_synthetic=args.offline_synthetic,
        raw_data=preloaded_raw,
        visual_signoff_status_override=args.visual_signoff_status,
        visual_signoff_note=args.visual_signoff_note,
    )

    if not args.skip_rerun and raw_ep is not None and hy is not None:
        rrd_info = generate_stage_4_rerun(
            args.out_rrd,
            raw_episode_dir=raw_ep,
            handeye_yaml=hy,
            urdf_path=args.urdf,
            reference=args.reference,
            neck_deg=DEFAULT_ERGONOMIC_NECK_DEG,
            stride=args.stride,
            include_video=not args.no_video,
            raw_data=preloaded_raw,
        )
        report["rerun_artifact"] = rrd_info

    svg_path = generate_stage_4_proof_svg(args.out_svg, report)
    report["proof_svg"] = str(svg_path)

    args.out_report.parent.mkdir(parents=True, exist_ok=True)
    args.out_report.write_text(
        json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )

    g1 = report["gate_1_frame_invariance_and_roundtrip"]
    g2 = report["gate_2_autolife_head_camera_and_live_snapshot"]
    g3 = report["gate_3_reprojection_and_chest_mapping"]
    g4 = report["gate_4_lerobot_state_and_umi_ablation"]
    print(
        f"[Stage 4] overall_status={report['overall_status']} | "
        f"visual_signoff={report.get('visual_reprojection_signoff_status')} | ref={report['reference']}"
    )
    print(
        f"  Gate 1 (6-pose invariance & round-trip): {g1['status']} | "
        f"chest_rt={g1['chest_mapping_roundtrip']['max_pos_err_m']:.2e} m / "
        f"{g1['chest_mapping_roundtrip']['max_rot_err_deg']:.2e} deg"
    )
    print(
        f"  Gate 2 (AutoLife head optical frame & live snapshot): {g2['status']} | "
        f"live={g2['live_snapshot'].get('status')}"
    )
    print(
        f"  Gate 3 (Reprojection & chest mapping, {g3['n_frames']}f): {g3['status']} | "
        f"L_z>0={g3['arms']['left']['positive_z_fraction']*100:.1f}% "
        f"R_z>0={g3['arms']['right']['positive_z_fraction']*100:.1f}%"
    )
    print(
        f"  Gate 4 (LeRobot state & Pure UMI ablation): {g4['status']} | "
        f"stats_ok={g4.get('state_stats_recompute_passed')} | "
        f"exporter={g4.get('pika_exporter_parity', {}).get('status')}"
    )
    if "rerun_artifact" in report:
        r = report["rerun_artifact"]
        print(
            f"  RRD saved: {r['rrd_path']} ({r['size_mb']} MB, {r['logged_frames']} frames, "
            f"video={r['video_frames_embedded']} frames)"
        )
    print(f"  Report saved: {args.out_report}")
    return 0 if report["overall_status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
