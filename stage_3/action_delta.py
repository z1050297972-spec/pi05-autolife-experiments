#!/usr/bin/env python3
"""Stage 3: 消除外部参考系差异 —— 20 维局部相对 SE(3) Action 对齐与闭环验证。

本模块完全对齐方案 A 三方契约（pika_to_lerobot_pi05.py ↔ 训练读窗 ↔ stage_5/safety_interface.py）：
- 规范指尖系 E* 下的局部相对增量（彻底脱钩训练基站系 W 与机器人底座系 B）：
      Delta_T(t -> t+k) = inv(T_{ref <- E*}(t)) @ T_{ref <- E*}(t+k)
- 20 维双臂动作布局（每臂 10 维，全程保留列优先 6D 旋转 + 绝对归一化夹爪，不做相对夹爪增量）：
      左臂 [0:10] : [dx, dy, dz, dr00, dr10, dr20, dr01, dr11, dr21, g_left_abs]
      右臂 [10:20]: [dx, dy, dz, dr00, dr10, dr20, dr01, dr11, dr21, g_right_abs]
- 方案 A 双表示无损互转：
      Parquet 硬盘存单步增量 Delta_T(t -> t+1)（末帧为单位阵 I_4，尾部补帧天然等价原地保持）；
      训练读窗与真机执行统一使用 chunk-anchored 累计增量 Delta_T(t0 -> t0+k+1)，消除 50 步误差累积；
- 推理还原链路（衔接 Stage 2.3）：
      20D 预测 -> Gram-Schmidt 正交化还原 Delta_R -> 组装 Delta_T -> Stage 2.3 相似变换反推手腕指令：
      T_{B <- robot}^{cmd} = T_{B <- robot}(t0) @ T_{robot <- E*} @ Delta_T @ inv(T_{robot <- E*})
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

if __package__ in (None, ""):  # 以脚本直接运行时，将实验根目录加入导入路径
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from common.action import compose_step_deltas_to_chunk_anchored, parse_gripper_01
from common.contract import (
    ACTION_20D_NAMES,
    EXPECTED_ACTION_CHUNK_REPRESENTATION,
    EXPECTED_ACTION_SEMANTICS,
    EXPECTED_CHUNK_STATS_SCHEMA,
    EXPECTED_PARQUET_ACTION_STORAGE,
    EXPECTED_ROTATION_6D_ORDER,
    STATE_20D_NAMES,
)
from common.geometry import (
    as_float_array,
    reject_booleans,
    rot6d_col_major_to_rotmat,
    rotmat_to_rot6d_col_major,
    so3_orthogonality_metrics,
)
from common.paths import EXP_ROOT, PIKA_EXPORTER, artifacts_dir
from stage_2 import orientation as s21
from stage_2 import se3_alignment as s23
from stage_2 import translation as s22
from stage_3.dataset_checks import (
    DEFAULT_LEROBOT_DATASET,
    DEFAULT_PIKA_EXPORTER,
    DEFAULT_RAW_EPISODE,
    DEFAULT_STAGE_5_SAFETY,
    _load_lerobot_parquet_episodes,
    verify_lerobot_dataset_and_cross_contracts,
    verify_stage_3_action_alignment,
)
from stage_3.encoding import (
    DEFAULT_PIKA_MAX_OPEN_M,
    ActionRepresentation,
    ArmSide,
    apply_action_20d_to_autolife_wrists,
    compute_local_delta_se3,
    decompose_chunk_anchored_to_step_deltas,
    encode_chunk_anchored_actions_20d,
    encode_trajectory_step_actions_20d,
    normalize_gripper_01,
    pack_bimanual_action_20d,
    pose9d_col_major_to_se3,
    rollout_action_chunk_on_autolife,
    se3_to_pose9d_col_major,
    unpack_bimanual_action_20d,
)
from stage_3.roundtrip_checks import (
    _load_raw_episode_aligned_poses,
    verify_base_frame_invariance,
    verify_roundtrip_and_noise_stress,
)
from stage_3.viz import (
    _decode_video_frames_jpeg,
    generate_stage_3_proof_svg,
    generate_stage_3_rerun,
)

ARTIFACTS_DIR = artifacts_dir("stage_3")
STAGE_3_DIR = Path(__file__).resolve().parent
STAGE_2_DIR = STAGE_3_DIR.parent / "stage_2"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Stage 3: 20D local relative SE(3) action alignment & verification")
    parser.add_argument("--urdf", type=Path, default=s23.DEFAULT_URDF)
    parser.add_argument("--reference", choices=s23.VALID_GRIPPER_REFS, default="pad_bbox_center")
    parser.add_argument("--raw-episode", type=Path, default=None)
    parser.add_argument("--lerobot-dataset", type=Path, default=None)
    parser.add_argument("--offline-synthetic", action="store_true", help="显式启用离线合成轨迹并跳过 LeRobot 数据集校验")
    parser.add_argument("--episode-index", type=int, default=0)
    parser.add_argument("--chunk-size", type=int, default=50)
    parser.add_argument("--stride", type=int, default=4)
    parser.add_argument("--out-report", type=Path, default=ARTIFACTS_DIR / "stage_3_report.json")
    parser.add_argument("--out-rrd", type=Path, default=ARTIFACTS_DIR / "stage_3_verify.rrd")
    parser.add_argument("--out-svg", type=Path, default=ARTIFACTS_DIR / "images" / "stage_3_roundtrip_and_invariance.svg")
    parser.add_argument("--skip-rerun", action="store_true")
    parser.add_argument("--no-video", action="store_true")
    args = parser.parse_args(argv)

    raw_ep = args.raw_episode if args.raw_episode is not None else (None if args.offline_synthetic else DEFAULT_RAW_EPISODE)
    ds_dir = args.lerobot_dataset if args.lerobot_dataset is not None else (None if args.offline_synthetic else DEFAULT_LEROBOT_DATASET)
    report = verify_stage_3_action_alignment(
        urdf_path=args.urdf,
        reference=args.reference,
        raw_episode_dir=raw_ep,
        lerobot_dataset_dir=ds_dir,
        chunk_size=args.chunk_size,
        allow_offline_synthetic=args.offline_synthetic,
    )

    if not args.skip_rerun and ds_dir is not None:
        rrd_info = generate_stage_3_rerun(
            args.out_rrd,
            dataset_dir=ds_dir,
            episode_index=args.episode_index,
            urdf_path=args.urdf,
            reference=args.reference,
            stride=args.stride,
            chunk_size=args.chunk_size,
            include_video=not args.no_video,
        )
        report["rerun_artifact"] = rrd_info

    svg_path = generate_stage_3_proof_svg(args.out_svg, report)
    report["proof_svg"] = str(svg_path)

    args.out_report.parent.mkdir(parents=True, exist_ok=True)
    args.out_report.write_text(
        json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )

    rt = report["roundtrip_and_noise"]
    c = rt["clean_full_trajectory_roundtrip"]
    n = rt["noisy_prediction_gram_schmidt"]
    inv = report["base_frame_invariance"]
    ds = report["lerobot_dataset_and_contracts"]
    print(f"[Stage 3] overall_status={report['overall_status']} | ref={report['reference']}")
    print(
        f"  Clean round-trip ({rt['n_frames']}f): pos={c['max_pos_err_m']:.3e} m, "
        f"rot={c['max_rot_err_deg']:.3e} deg | Scheme A bijection: "
        f"pos={rt['scheme_a_step_chunk_bijection']['compose_vs_direct_max_pos_err_m']:.3e} m"
    )
    print(
        f"  Noisy Gram-Schmidt: orth={n['max_so3_orthogonality_fro_err']:.3e}, det_err={n['max_so3_det_err']:.3e} "
        f"| 50-step drift: chunk_anchored={n['chunk_anchored_end_pos_err_mm']:.2f} mm vs step_chained={n['step_chained_end_pos_err_mm']:.2f} mm ({n['drift_reduction_factor']}x)"
    )
    print(f"  Base-frame invariance ({inv['num_base_poses']} poses): {inv['status']}")
    print(
        f"  Dataset & contracts: {ds['status']} | stats_ok={ds.get('chunk_stats_recompute_passed')} "
        f"| exporter={ds.get('pika_exporter_parity', {}).get('status')} "
        f"| stage5={ds.get('stage5_safety_adapter_parity', {}).get('status')}"
    )
    if "rerun_artifact" in report:
        r = report["rerun_artifact"]
        print(
            f"  RRD saved: {r['rrd_path']} ({r['size_mb']} MB, {r['logged_frames']} frames, "
            f"video={r['video_frames_embedded']} frames, chunk_vs_step={r['chunk_vs_step_max_diff_um']} um)"
        )
    print(f"  Report saved: {args.out_report}")
    return 0 if report["overall_status"] == "PASS" else 1


__all__ = [
    "ACTION_20D_NAMES",
    "ARTIFACTS_DIR",
    "ActionRepresentation",
    "ArmSide",
    "DEFAULT_LEROBOT_DATASET",
    "DEFAULT_PIKA_EXPORTER",
    "DEFAULT_PIKA_MAX_OPEN_M",
    "DEFAULT_RAW_EPISODE",
    "DEFAULT_STAGE_5_SAFETY",
    "EXPECTED_ACTION_CHUNK_REPRESENTATION",
    "EXPECTED_ACTION_SEMANTICS",
    "EXPECTED_CHUNK_STATS_SCHEMA",
    "EXPECTED_PARQUET_ACTION_STORAGE",
    "EXPECTED_ROTATION_6D_ORDER",
    "EXP_ROOT",
    "PIKA_EXPORTER",
    "STAGE_2_DIR",
    "STAGE_3_DIR",
    "STATE_20D_NAMES",
    "apply_action_20d_to_autolife_wrists",
    "artifacts_dir",
    "as_float_array",
    "compose_step_deltas_to_chunk_anchored",
    "compute_local_delta_se3",
    "decompose_chunk_anchored_to_step_deltas",
    "encode_chunk_anchored_actions_20d",
    "encode_trajectory_step_actions_20d",
    "generate_stage_3_proof_svg",
    "generate_stage_3_rerun",
    "main",
    "normalize_gripper_01",
    "pack_bimanual_action_20d",
    "parse_gripper_01",
    "pose9d_col_major_to_se3",
    "reject_booleans",
    "rollout_action_chunk_on_autolife",
    "rot6d_col_major_to_rotmat",
    "rotmat_to_rot6d_col_major",
    "s21",
    "s22",
    "s23",
    "se3_to_pose9d_col_major",
    "so3_orthogonality_metrics",
    "unpack_bimanual_action_20d",
    "verify_base_frame_invariance",
    "verify_lerobot_dataset_and_cross_contracts",
    "verify_roundtrip_and_noise_stress",
    "verify_stage_3_action_alignment",
]

if __name__ == "__main__":
    raise SystemExit(main())
