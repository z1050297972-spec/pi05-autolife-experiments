#!/usr/bin/env python3
"""Stage 2.1 CLI 入口：末端三轴朝向统一与 Pika 非循环手眼独立验收。"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from verification.paths import HANDEYE_YAML, STAGE_1_FILTER_PLAN_JSON, URDF_PATH
from verification.stage_audits.handeye_pika_audit import (
    R_CANONICAL_FROM_WRIST_OPTICAL,
    collect_upstream_uncertainty_warnings,
    slerp_rotmat,
    solve_axxb_rotation_pairs,
    verify_pika_static_axes,
    verify_pika_wrist_handeye_axxb,
)
from verification.stage_audits.orientation_audit import (
    AUTOLIFE_JOINT_GROUPS,
    ArmSide,
    R_AUTOLIFE_FROM_CANONICAL,
    R_PIKA_FROM_CANONICAL,
    THREE_LOCATOR_BAKED_RPY_DEG,
    THREE_LOCATOR_BAKED_TRANS_M,
    UrdfJointSpec,
    UrdfKinematics,
    _rotmat_to_rotvec,
    apply_canonical_delta_rotation,
    autolife_rot_to_canonical,
    autolife_sync_skew_sec,
    axis_angle_to_rotmat,
    canonical_rot_to_autolife,
    canonical_rot_to_pika,
    compute_urdf_fk,
    geodesic_angle_deg,
    get_autolife_canonical_rotation,
    get_pika_canonical_rotation,
    load_urdf_kinematics,
    parse_autolife_joints_status,
    pika_rot_to_canonical,
    quat_xyzw_to_rotmat,
    read_binary_stl_vertices,
    rotmat_to_quat_xyzw,
    rotmat_to_rotvec,
    rotmat_to_rpy_deg,
    rpy_to_rotmat,
    validate_rotation_matrix,
    validate_side,
    verify_autolife_eef_feedback,
    verify_autolife_urdf_orientation,
)
from verification.stage_audits.orientation_viz import (
    draw_pika_canonical_axes_on_head_rgb,
    generate_stage_2_1_rerun,
)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Stage 2.1: 末端三轴朝向统一与独立验证工具")
    parser.add_argument("--urdf", type=Path, default=URDF_PATH)
    parser.add_argument("--episode", type=Path, default=Path("/home/shawn/pika_datasets/test/episode0"))
    parser.add_argument("--filter-plan", type=Path, default=STAGE_1_FILTER_PLAN_JSON)
    parser.add_argument("--extrinsics", type=Path, default=HANDEYE_YAML)
    parser.add_argument("--out-rrd", type=Path, default=None, help="若提供路径，则生成 Rerun 3D 可视化文件")
    parser.add_argument("--out-json", type=Path, default=None, help="若提供路径，则导出严格 JSON 报告")
    args = parser.parse_args(argv)

    urdf_res = verify_autolife_urdf_orientation(args.urdf)
    axxb_res = verify_pika_wrist_handeye_axxb(args.episode, args.filter_plan)
    pika_static_res = verify_pika_static_axes(args.episode, args.filter_plan)
    uncertainty = collect_upstream_uncertainty_warnings(args.episode, args.filter_plan, args.extrinsics)

    summary: dict[str, Any] = {
        "autolife_urdf_verification": urdf_res,
        "pika_independent_axxb_verification": axxb_res,
        "pika_static_axis_diagnostic": pika_static_res,
        "upstream_uncertainty_warnings": uncertainty,
    }
    if args.out_rrd is not None:
        summary["rerun_visualization"] = generate_stage_2_1_rerun(
            args.urdf, args.episode, args.filter_plan, args.extrinsics, args.out_rrd
        )

    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")

    print("=== Stage 2.1 末端三轴朝向独立验证摘要 ===")
    for side in ("left", "right"):
        a = urdf_res["arms"][side]
        print(
            f"[AutoLife {side:5s}] 平伸 90° E* vs I_3={a['q_reach_canonical_vs_base_I_deg']:.4f}° | "
            f"STL 几何推导 vs Rx(+90°)={a['geom_derived_vs_Rx90_deg']:.4f}°"
        )
    for side in ("left", "right"):
        ax = axxb_res["arms"][side]
        r_e, p_e, y_e = ax["candidate_error_rpy_deg"]
        print(
            f"[Pika AX=XB {side:5s}] {ax['status']} | 实测 vs I_3={ax['candidate_error_deg']:.2f}° "
            f"(r={r_e:+.2f}°, p={p_e:+.2f}°, y={y_e:+.2f}°) | 中位残差={ax['pair_residual_median_deg']:.2f}° "
            f"拆半(奇偶/时序)={ax['split_half_even_odd_deg']}°/{ax['split_half_chronological_deg']}° | "
            f"最优轴={ax['best_signed_axis_perm']} (裕度 +{ax['margin_to_second_perm_deg']:.1f}°, "
            f"内点 {ax['inlier_pairs']}/{ax['total_pairs']})"
        )
    pika_h_retained = uncertainty["stage1_retained_residual_jump_counts"].get("localization/pose/pika_h", 0)
    pika_h_raw = uncertainty["stage1_raw_pose_jump_counts"].get("localization/pose/pika_h", 0)
    print(
        f"[上游提示] Stage 1 结论={uncertainty['stage1_verdict']} "
        f"(pika_h 保留片段内残留跳变={pika_h_retained}/{pika_h_raw} 处) | "
        f"手眼标定全帧 RMSE={uncertainty.get('handeye_reproj_rmse_px')} px "
        f"(LOOCV={uncertainty.get('handeye_loocv_reproj_rmse_px')} px)"
    )
    if "rerun_visualization" in summary:
        rv = summary["rerun_visualization"]
        print(
            f"[Rerun] 已生成 {rv['rrd_path']} ({rv['rrd_size_mb']} MB, {rv['frames_logged']} 帧, "
            f"含全 {rv['segments_included']} 段)"
        )


__all__ = [
    "AUTOLIFE_JOINT_GROUPS",
    "ArmSide",
    "HANDEYE_YAML",
    "R_AUTOLIFE_FROM_CANONICAL",
    "R_CANONICAL_FROM_WRIST_OPTICAL",
    "R_PIKA_FROM_CANONICAL",
    "STAGE_1_FILTER_PLAN_JSON",
    "THREE_LOCATOR_BAKED_RPY_DEG",
    "THREE_LOCATOR_BAKED_TRANS_M",
    "URDF_PATH",
    "UrdfJointSpec",
    "UrdfKinematics",
    "_rotmat_to_rotvec",
    "apply_canonical_delta_rotation",
    "autolife_rot_to_canonical",
    "autolife_sync_skew_sec",
    "axis_angle_to_rotmat",
    "canonical_rot_to_autolife",
    "canonical_rot_to_pika",
    "collect_upstream_uncertainty_warnings",
    "compute_urdf_fk",
    "draw_pika_canonical_axes_on_head_rgb",
    "generate_stage_2_1_rerun",
    "geodesic_angle_deg",
    "get_autolife_canonical_rotation",
    "get_pika_canonical_rotation",
    "load_urdf_kinematics",
    "main",
    "parse_autolife_joints_status",
    "pika_rot_to_canonical",
    "quat_xyzw_to_rotmat",
    "read_binary_stl_vertices",
    "rotmat_to_quat_xyzw",
    "rotmat_to_rotvec",
    "rotmat_to_rpy_deg",
    "rpy_to_rotmat",
    "slerp_rotmat",
    "solve_axxb_rotation_pairs",
    "validate_rotation_matrix",
    "validate_side",
    "verify_autolife_eef_feedback",
    "verify_autolife_urdf_orientation",
    "verify_pika_static_axes",
    "verify_pika_wrist_handeye_axxb",
]

if __name__ == "__main__":
    main()
