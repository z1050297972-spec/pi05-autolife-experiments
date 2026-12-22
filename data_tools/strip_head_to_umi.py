#!/usr/bin/env python3
"""命令行入口：把 3 路相机 ``umi_ego`` LeRobot v3.0 数据集无损剥离为 2 路纯双腕 ``umi`` 数据集。

实现位于 ``data_tools/umi_strip/``（剥离主流程见 ``strip``，独立验收见 ``verify``）。

用法::

    python data_tools/strip_head_to_umi.py --src <umi_ego 数据集> --dst <输出目录> [--video-mode hardlink] [--verify]
    python data_tools/strip_head_to_umi.py --src <umi_ego 数据集> --dst <已剥离目录> --verify-only
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

if __package__ in (None, ""):  # 以脚本直接运行时，将实验根目录加入导入路径
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from common.action import compose_step_deltas_to_chunk_anchored
from common.geometry import (
    geodesic_angle_deg_batch as so3_geodesic_deg_batch,
    rot6d_col_major_to_rotmat_batch,
)
from data_tools.umi_strip.geometry import (
    transform_state_umi_ego_to_umi,
    verify_episode_geometric_invariants,
)
from data_tools.umi_strip.meta_pass import compute_umi_calibration_fingerprint
from data_tools.umi_strip.stats import (
    compute_chunk_anchored_stats_from_episodes,
    compute_exact_vector_stats,
)
from data_tools.umi_strip.strip import strip_umi_ego_dataset_to_umi
from data_tools.umi_strip.verify import verify_stripped_umi_dataset

__all__ = [
    "build_arg_parser",
    "compose_step_deltas_to_chunk_anchored",
    "compute_chunk_anchored_stats_from_episodes",
    "compute_exact_vector_stats",
    "compute_umi_calibration_fingerprint",
    "main",
    "rot6d_col_major_to_rotmat_batch",
    "so3_geodesic_deg_batch",
    "strip_umi_ego_dataset_to_umi",
    "transform_state_umi_ego_to_umi",
    "verify_episode_geometric_invariants",
    "verify_stripped_umi_dataset",
]


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Losslessly strip head camera & head-frame state from a 3-camera umi_ego "
            "LeRobot v3.0 dataset into a 2-camera pure umi dataset ready for pi0.5 fine-tuning."
        )
    )
    parser.add_argument(
        "--src",
        type=Path,
        required=True,
        help="Source 3-camera umi_ego LeRobot v3.0 dataset directory.",
    )
    parser.add_argument(
        "--dst",
        type=Path,
        required=True,
        help="Output 2-camera pure umi LeRobot v3.0 dataset directory.",
    )
    parser.add_argument(
        "--video-mode",
        choices=("copy", "hardlink"),
        default="copy",
        help="How to transfer wrist .mp4 videos without re-encoding (default: copy).",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace --dst if it already exists.",
    )
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Run full post-strip verification (data parity, wrist video pixel parity, Scheme A dry-run).",
    )
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="Skip stripping and only run verification on existing --src and --dst.",
    )
    parser.add_argument(
        "--skip-scheme-a-dry-run",
        action="store_true",
        help="Skip train_pi05_scheme_a.run_dry_run_check during --verify.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    if args.verify_only:
        ver = verify_stripped_umi_dataset(
            args.src,
            args.dst,
            run_scheme_a_dry_run=not args.skip_scheme_a_dry_run,
        )
        print(json.dumps(ver, indent=2, ensure_ascii=False))
        return 0

    strip_rep = strip_umi_ego_dataset_to_umi(
        args.src,
        args.dst,
        video_mode=args.video_mode,
        overwrite=args.overwrite,
    )
    out: dict[str, Any] = {"strip_report": strip_rep}
    if args.verify:
        out["verification"] = verify_stripped_umi_dataset(
            args.src,
            args.dst,
            run_scheme_a_dry_run=not args.skip_scheme_a_dry_run,
        )
    print(json.dumps(out, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
