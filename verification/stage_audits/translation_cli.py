#!/usr/bin/env python3
"""Stage 2.2 CLI 入口：末端刚体杠杆臂平移标定与验证。"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from verification.paths import URDF_PATH, artifacts_dir
from verification.stage_audits.translation_audit import (
    DEFAULT_PAD_CENTER_SETBACK_M,
    DEFAULT_THREE_LOCATOR_BIN,
    ONBOARD_310_SDK_SHA256,
    PIKA_DRIVER_ROT_RPY_DEG,
    PIKA_DRIVER_TRANS_M,
    REFERENCE_SETBACK_M,
    _eval_autolife_gripper_at_angle,
    _verify_publish_pose_mul_order,
    compute_autolife_translation_offsets,
    inspect_pika_driver_offset,
    load_pika_pose_dir,
    load_pivot_capture_json,
    load_pivot_capture_with_metadata,
    read_binary_stl_triangles,
    run_synthetic_pivot_benchmark,
    solve_pivot_calibration,
)
from verification.stage_audits.translation_viz import generate_stage_2_2_rerun

ARTIFACTS_DIR = artifacts_dir("stage_2")
DEFAULT_URDF = URDF_PATH


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Stage 2.2 末端刚体平移偏移高精度标定与验证")
    parser.add_argument("--urdf", type=Path, default=DEFAULT_URDF, help="AutoLife S2 URDF 路径")
    parser.add_argument(
        "--reference",
        choices=("pad_bbox_center", "pad_area_centroid", "distal_tip"),
        default="pad_bbox_center",
        help="AutoLife 默认 E* 参考点定义（推荐 pad_bbox_center）",
    )
    parser.add_argument("--pika-pivot-left", type=Path, default=None, help="可选：左 Pika 实测定点旋转位姿目录或 JSON")
    parser.add_argument("--pika-pivot-right", type=Path, default=None, help="可选：右 Pika 实测定点旋转位姿目录或 JSON")
    parser.add_argument("--out-json", type=Path, default=ARTIFACTS_DIR / "stage_2_2_report.json")
    parser.add_argument("--out-rrd", type=Path, default=ARTIFACTS_DIR / "stage_2_2_verify.rrd")
    args = parser.parse_args(argv)

    autolife = compute_autolife_translation_offsets(args.urdf, default_reference=args.reference)
    pika_driver = inspect_pika_driver_offset()
    synth_res, synth_pos, synth_rot = run_synthetic_pivot_benchmark()

    pika_live: dict[str, Any] = {}
    for side, src_path in (("left", args.pika_pivot_left), ("right", args.pika_pivot_right)):
        if src_path is None:
            pika_live[side] = {
                "status": "PENDING_PIVOT_CAPTURE",
                "nominal_t_pika_from_canonical_m": [0.0, 0.0, 0.0],
                "note": "three_locator_node 内部已内置 (+172, 0, -76) mm 标称指尖平移；运行 rigid_body/pivot_cli.py 完成 15 秒定点旋转即可获得 <1 mm 实机残差。",
            }
        else:
            if src_path.is_dir():
                ts, pos, rot = load_pika_pose_dir(src_path)
                pivot_point = "distal_tip"
            else:
                ts, pos, rot, meta = load_pivot_capture_with_metadata(src_path, expected_side=side)
                pivot_point = meta["pivot_point"] or "distal_tip"
            setback = REFERENCE_SETBACK_M[args.reference] - REFERENCE_SETBACK_M[pivot_point]
            pika_live[side] = solve_pivot_calibration(
                pos,
                rot,
                timestamps=ts,
                pivot_point_name=pivot_point,
                tip_to_canonical_setback_m=setback,
            )

    rv = generate_stage_2_2_rerun(
        args.out_rrd,
        autolife,
        urdf_path=args.urdf,
        pivot_positions=synth_pos,
        pivot_rotations=synth_rot,
        pivot_result=synth_res,
    )

    report = {
        "stage": "2.2",
        "autolife_translation": autolife,
        "pika_driver_dissection": pika_driver,
        "pika_pivot_calibration": pika_live,
        "pika_pivot_synthetic_benchmark": synth_res,
        "rerun_visualization": rv,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    print("=== Stage 2.2 刚体平移标定汇总 ===")
    for side in ("left", "right"):
        a = autolife["arms"][side]
        tw = np.asarray(a["t_robot_from_canonical_m"]) * 1000.0
        tc = np.asarray(a["t_in_canonical_dirs_m"]) * 1000.0
        print(
            f"[AutoLife {side:5s}] {args.reference}: wrist={np.round(tw, 3).tolist()} mm | "
            f"canon(前,左,上)={np.round(tc, 3).tolist()} mm | "
            f"满开回缩={a['open_90mm_state']['x_retraction_vs_closed_mm']:.2f} mm"
        )
    print(
        f"[AutoLife 对称性] 左右臂差={autolife['left_right_diff_mm']:.4f} mm | "
        f"机载 SHA-256 一致={autolife['onboard_sha256_all_matched']}"
    )
    print(
        f"[Pika 驱动内置] constants_verified={pika_driver['constants_verified_in_binary']} | "
        f"trans={pika_driver['expected_trans_m']} m"
    )
    print(
        f"[Pivot 仿真检验] status={synth_res['status']} | 恢复误差={synth_res['estimation_error_mm']:.4f} mm | "
        f"残差 RMS={synth_res['residuals_mm']['rms']:.4f} mm"
    )
    print(f"[Rerun 3D] {rv['rrd_path']} ({rv['rrd_size_mb']} MB, {rv['frames_logged']} 帧)")


__all__ = [
    "ARTIFACTS_DIR",
    "DEFAULT_PAD_CENTER_SETBACK_M",
    "DEFAULT_THREE_LOCATOR_BIN",
    "DEFAULT_URDF",
    "ONBOARD_310_SDK_SHA256",
    "PIKA_DRIVER_ROT_RPY_DEG",
    "PIKA_DRIVER_TRANS_M",
    "REFERENCE_SETBACK_M",
    "URDF_PATH",
    "_eval_autolife_gripper_at_angle",
    "_verify_publish_pose_mul_order",
    "artifacts_dir",
    "compute_autolife_translation_offsets",
    "generate_stage_2_2_rerun",
    "inspect_pika_driver_offset",
    "load_pika_pose_dir",
    "load_pivot_capture_json",
    "load_pivot_capture_with_metadata",
    "main",
    "read_binary_stl_triangles",
    "run_synthetic_pivot_benchmark",
    "solve_pivot_calibration",
]

if __name__ == "__main__":
    main()
