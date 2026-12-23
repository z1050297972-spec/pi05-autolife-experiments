#!/usr/bin/env python3
"""Stage 2.3 CLI 入口：指尖原地圆弧 ``SE(3)`` 闭环验收与可视化导出。"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from verification.paths import artifacts_dir
from verification.stage_audits.se3_arc_audit import (
    AUTOLIFE_CANONICAL_TRANSLATION_M,
    ArmSide,
    DEFAULT_SAMPLE_EPISODE,
    DEFAULT_URDF,
    GripperRef,
    VALID_GRIPPER_REFS,
    _load_pose_json_se3,
    apply_canonical_delta_se3,
    apply_canonical_delta_to_autolife_wrist,
    autolife_wrist_to_canonical,
    canonical_pose_to_pika,
    canonical_to_autolife_wrist,
    delta_se3_from_axis_angle,
    get_autolife_canonical_transform,
    get_pika_canonical_transform,
    invert_se3,
    load_pika_pivot_translation,
    make_se3,
    pika_pose_to_canonical,
    reject_booleans,
    se3_error,
    validate_gripper_ref,
    validate_se3,
    verify_in_place_fingertip_rotation,
    verify_stage_2_3_alignment,
)
from verification.stage_audits.se3_arc_viz import (
    _build_closed_gripper_mesh_in_wrist,
    generate_stage_2_3_arc_svg,
    generate_stage_2_3_rerun,
)

ARTIFACTS_DIR = artifacts_dir("stage_2")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Stage 2.3: SE(3) canonical TCP alignment & 90-deg arc verification")
    parser.add_argument("--urdf", type=Path, default=DEFAULT_URDF)
    parser.add_argument("--reference", choices=VALID_GRIPPER_REFS, default="pad_bbox_center")
    parser.add_argument("--pika-pivot-left", type=Path, default=None)
    parser.add_argument("--pika-pivot-right", type=Path, default=None)
    parser.add_argument("--sample-episode", type=Path, default=DEFAULT_SAMPLE_EPISODE)
    parser.add_argument("--out-report", type=Path, default=ARTIFACTS_DIR / "stage_2_3_report.json")
    parser.add_argument("--out-rrd", type=Path, default=ARTIFACTS_DIR / "stage_2_3_verify.rrd")
    parser.add_argument("--out-svg", type=Path, default=ARTIFACTS_DIR / "images" / "stage_2_3_se3_arc_proof.svg")
    parser.add_argument("--skip-rerun", action="store_true")
    args = parser.parse_args(argv)

    ep_dir = args.sample_episode if (args.sample_episode and args.sample_episode.is_dir()) else None
    report = verify_stage_2_3_alignment(
        urdf_path=args.urdf,
        reference=args.reference,
        pika_pivot_left_json=args.pika_pivot_left,
        pika_pivot_right_json=args.pika_pivot_right,
        sample_episode_dir=ep_dir,
    )

    if not args.skip_rerun:
        rrd_info = generate_stage_2_3_rerun(args.out_rrd, urdf_path=args.urdf, reference=args.reference)
        report["rerun_artifact"] = rrd_info

    svg_path = generate_stage_2_3_arc_svg(args.out_svg, report, urdf_path=args.urdf, reference=args.reference)
    report["arc_diagram_svg"] = str(svg_path)

    args.out_report.parent.mkdir(parents=True, exist_ok=True)
    args.out_report.write_text(
        json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )

    print(f"[Stage 2.3] overall_status={report['overall_status']} | ref={report['reference']}")
    print(f"  const_vs_live_urdf_max_diff = {report['constant_vs_live_urdf_max_diff_m']:.3e} m")
    for side in ("left", "right"):
        yr = report["arms"][side]["in_place_90deg_yaw_reach"]
        ab = yr["ablations_at_end_angle"]
        print(
            f"  [{side:5s}] 90deg yaw tip_err={yr['max_fingertip_pos_err_m']:.3e} m "
            f"| wrist_arc_R={yr['wrist_arc_radius_mm']:.2f} mm, chord={yr['wrist_end_chord_mm']:.2f} mm "
            f"| ablations: naive={ab['naive_unaligned_I4']['fingertip_pos_err_mm']:.1f}mm/"
            f"{ab['naive_unaligned_I4']['fingertip_rot_err_deg']:.1f}deg, "
            f"rot_only={ab['rotation_only_no_translation']['fingertip_pos_err_mm']:.1f}mm, "
            f"no_ecc={ab['forward_x_only_no_lateral_eccentricity']['fingertip_pos_err_mm']:.1f}mm"
        )
    if "rerun_artifact" in report:
        print(f"  RRD saved: {report['rerun_artifact']['rrd_path']} ({report['rerun_artifact']['size_mb']} MB)")
    print(f"  Report saved: {args.out_report}")
    return 0 if report["overall_status"] == "PASS" else 1


__all__ = [
    "ARTIFACTS_DIR",
    "AUTOLIFE_CANONICAL_TRANSLATION_M",
    "ArmSide",
    "DEFAULT_SAMPLE_EPISODE",
    "DEFAULT_URDF",
    "GripperRef",
    "VALID_GRIPPER_REFS",
    "_build_closed_gripper_mesh_in_wrist",
    "_load_pose_json_se3",
    "apply_canonical_delta_se3",
    "apply_canonical_delta_to_autolife_wrist",
    "artifacts_dir",
    "autolife_wrist_to_canonical",
    "canonical_pose_to_pika",
    "canonical_to_autolife_wrist",
    "delta_se3_from_axis_angle",
    "generate_stage_2_3_arc_svg",
    "generate_stage_2_3_rerun",
    "get_autolife_canonical_transform",
    "get_pika_canonical_transform",
    "invert_se3",
    "load_pika_pivot_translation",
    "main",
    "make_se3",
    "pika_pose_to_canonical",
    "reject_booleans",
    "se3_error",
    "validate_gripper_ref",
    "validate_se3",
    "verify_in_place_fingertip_rotation",
    "verify_stage_2_3_alignment",
]

if __name__ == "__main__":
    raise SystemExit(main())
