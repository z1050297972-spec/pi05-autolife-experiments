#!/usr/bin/env python3
"""松灵 Pika < 1 mm 3D 球窝定点旋转标定（Pivot Calibration）工作站 CLI 工具。

退出码：0=PASS 或 WARN，1=FAIL（激励不足 / 残差过大 / 明显滑移 / 自检失败）。
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any, Sequence

import numpy as np

if __package__ in (None, ""):
    _root = next(
        (
            p
            for p in Path(__file__).resolve().parents
            if (p / "pyproject.toml").is_file() or (p / "config" / "virtual_camera.yaml").is_file()
        ),
        Path(__file__).resolve().parents[2],
    )
    for _sub in ("robot_ops", "policy", "embodiment", "core", ""):
        _cand = _root / _sub if _sub else _root
        if _cand.is_dir() and str(_cand) not in sys.path:
            sys.path.insert(0, str(_cand))

from embodiment_specs import VALID_ARM_SIDES, validate_gripper_ref, validate_side
from embodiment_specs.pika import (
    PIKA_LIVE_POSE_TOPICS,
    REFERENCE_SETBACK_M,
    THREE_LOCATOR_BAKED_RPY_DEG,
    THREE_LOCATOR_BAKED_TRANS_M,
)
from se3_math import as_finite_float, as_finite_int
from spatial_calibration import (
    load_pivot_capture_with_metadata,
    load_pose_dir,
    run_synthetic_pivot_benchmark,
    solve_pivot_calibration,
)

PIVOT_POINTS = tuple(REFERENCE_SETBACK_M)


def save_pivot_report(path: Path, report: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def load_pivot_samples(
    path: Path, *, directory: bool, side: str, pivot_point: str | None
) -> tuple[np.ndarray, np.ndarray, np.ndarray, str]:
    if directory:
        ts, pos, rot = load_pose_dir(path)
    else:
        ts, pos, rot, meta = load_pivot_capture_with_metadata(path, expected_side=side, allowed_references=PIVOT_POINTS)
        captured = meta["pivot_point"]
        if captured is not None and pivot_point is not None and pivot_point != captured:
            raise ValueError(f"选定的碰触点 {pivot_point!r} 与采集记录 pivot_point={captured!r} 冲突。")
        pivot_point = captured or pivot_point
    return ts, pos, rot, validate_gripper_ref(pivot_point or "distal_tip")


def solve_pika_pivot(
    ts: np.ndarray, pos: np.ndarray, rot: np.ndarray, *, side: str, pivot_point: str,
    target_reference: str, setback_mm: float | None = None,
) -> dict[str, Any]:
    if setback_mm is None:
        target_ref = validate_gripper_ref(target_reference)
        setback_m = REFERENCE_SETBACK_M[target_ref] - REFERENCE_SETBACK_M[pivot_point]
    else:
        setback_m = setback_mm / 1000.0
        target_ref = pivot_point if abs(setback_m) <= 1e-12 else "custom_setback"
    res = solve_pivot_calibration(pos, rot, timestamps=ts, setback_m=setback_m, reference_name=target_ref)
    res.update(
        side=side,
        pivot_point_name=pivot_point,
        tip_to_canonical_setback_m=setback_m,
        t_pika_from_pivot_point_m=res["t_body_from_pivot_m"],
        t_pika_from_canonical_m=res["t_body_from_reference_m"],
        t_tracker_total_to_canonical_m=(THREE_LOCATOR_BAKED_TRANS_M + res["t_body_from_reference_m"]).tolist(),
        three_locator_baked_rpy_deg=list(THREE_LOCATOR_BAKED_RPY_DEG),
        three_locator_baked_trans_m=THREE_LOCATOR_BAKED_TRANS_M.tolist(),
    )
    return res


def build_arg_parser() -> argparse.ArgumentParser:
    """构造 Pivot 标定命令行解析器。"""
    parser = argparse.ArgumentParser(description="松灵 Pika < 1 mm 3D 定点旋转标定工具")
    parser.add_argument(
        "--side",
        choices=VALID_ARM_SIDES,
        default=None,
        help="标定左手还是右手 Pika（非 --self-test 模式必填）",
    )
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--pose-dir", type=Path, help="离线位姿目录（如 episode/localization/pose/pika_l）")
    src.add_argument("--pose-json", type=Path, help="离线捕捉 JSON 文件路径")
    src.add_argument("--live", action="store_true", help="实时订阅 ROS 2 /pika_pose_{l,r} 话题")
    src.add_argument("--self-test", action="store_true", help="运行内置带噪声+5%%跳变合成基准自检")
    parser.add_argument(
        "--topic",
        type=str,
        default=None,
        help="--live 模式自定义话题名（默认按 --side 取 /pika_pose_l 或 /pika_pose_r）",
    )
    parser.add_argument("--duration", type=float, default=15.0, help="--live 模式采集时长（秒，必须有限且 > 0）")
    parser.add_argument("--countdown", type=int, default=3, help="--live 模式准备倒计时（秒，>= 0）")
    parser.add_argument("--save-raw", type=Path, default=None, help="--live 模式保存原始位姿 JSON")
    parser.add_argument(
        "--pivot-point",
        choices=PIVOT_POINTS,
        default=None,
        help="物理碰触固定尖点的夹爪位置（默认读取 JSON 元数据或取 distal_tip）",
    )
    parser.add_argument(
        "--target-reference",
        choices=PIVOT_POINTS,
        default="pad_bbox_center",
        help="未显式指定 --setback-mm 时换算到的目标 E* 参考点（默认 pad_bbox_center）",
    )
    parser.add_argument(
        "--setback-mm",
        type=float,
        default=None,
        help="由碰触点沿 -X_E* 回退到目标 E* 的距离（毫米）；默认按 --pivot-point 与 --target-reference 自动换算",
    )
    parser.add_argument("--out-json", type=Path, default=None, help="可选：保存标定报告 JSON")
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    """CLI 主入口。"""
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    if args.self_test:
        default_sb_m = REFERENCE_SETBACK_M["pad_bbox_center"] - REFERENCE_SETBACK_M["distal_tip"]
        res, _, _ = run_synthetic_pivot_benchmark(
            setback_m=default_sb_m,
            reference_name="pad_bbox_center",
        )
        ok = res["status"] == "PASS" and float(res["estimation_error_mm"]) < 1.0
        if args.out_json is not None:
            save_pivot_report(args.out_json, res)
        print(
            f"=== Pika Pivot Self-Test [状态: {res['status']}] ===\n"
            f"  内点: {res['frames_inlier']}/{res['frames_total']} ({res['inlier_ratio'] * 100:.1f}%) | "
            f"残差 RMS: {res['residuals_mm']['rms']:.4f} mm | "
            f"真值恢复误差: {res['estimation_error_mm']:.4f} mm (< 1.0 mm: {ok})"
        )
        sys.exit(0 if ok else 1)

    if args.side is None:
        parser.error("--side is required unless --self-test is specified.")
    side = validate_side(args.side)

    setback_mm_override = (
        None if args.setback_mm is None else as_finite_float(args.setback_mm, "--setback-mm")
    )

    if args.live:
        duration_s = as_finite_float(args.duration, "--duration")
        if duration_s <= 0.0:
            raise ValueError(f"--duration must be finite and > 0, got {args.duration!r}.")
        countdown_s = as_finite_int(args.countdown, "--countdown", min_val=0)
        if args.topic is not None and not args.topic.strip():
            raise ValueError("--topic must be a non-empty string when provided.")
        topic = args.topic.strip() if args.topic is not None else PIKA_LIVE_POSE_TOPICS[side]
        pivot_point = validate_gripper_ref(args.pivot_point) if args.pivot_point is not None else "distal_tip"

        from device_connect.pika_ros2_capture import capture_live_pika_poses

        ts, pos, rot, raw_records = capture_live_pika_poses(
            topic,
            duration_s,
            side=side,
            countdown_sec=countdown_s,
        )
        if args.save_raw is not None:
            save_pivot_report(args.save_raw, {"side": side, "pivot_point": pivot_point, "topic": topic, "poses": raw_records})
    else:
        ts, pos, rot, pivot_point = load_pivot_samples(
            args.pose_dir or args.pose_json, directory=args.pose_dir is not None, side=side, pivot_point=args.pivot_point
        )

    res = solve_pika_pivot(
        ts, pos, rot, side=side, pivot_point=pivot_point,
        target_reference=args.target_reference, setback_mm=setback_mm_override,
    )
    if args.out_json is not None:
        save_pivot_report(args.out_json, res)

    setback_m = res["setback_m"]
    t_piv_mm = np.asarray(res["t_pika_from_pivot_point_m"]) * 1000.0
    t_can_mm = np.asarray(res["t_pika_from_canonical_m"]) * 1000.0
    t_tot_mm = np.asarray(res["t_tracker_total_to_canonical_m"]) * 1000.0
    raw_scatter = res["raw_origin_scatter_mm"]
    print(f"=== 松灵 Pika [{side}] 定点旋转标定结果 [状态: {res['status']}] ===")
    print(
        f"  帧数: {res['frames_inlier']}/{res['frames_total']} ({res['inlier_ratio'] * 100:.1f}%) | "
        f"旋转跨度: {res['max_rot_span_deg']:.1f}° | λ_min={res['excitation_eigvals'][2]:.4f}"
    )
    print(
        f"  驱动原始原点散度 RMS: {raw_scatter['rms']:.2f} mm -> "
        f"标定后残差 RMS: {res['residuals_mm']['rms']:.3f} mm (P90={res['residuals_mm']['p90']:.3f} mm, "
        f"收敛 {raw_scatter['reduction_factor']:.1f}x)"
    )
    print(
        f"  多窗时序定点滑移 ({res['stability_mm']['slip_window_count']} 窗): "
        f"{res['stability_mm']['chronological_pivot_slip']:.3f} mm | "
        f"奇偶拆半差: {res['stability_mm']['even_odd_split_diff']} mm"
    )
    print(f"  实测残差 t_{{pika <- {pivot_point}}} (mm): {np.round(t_piv_mm, 3).tolist()}")
    print(f"  最终外参 t_{{pika <- E*}} (setback={setback_m * 1000:.3f} mm): {np.round(t_can_mm, 3).tolist()} mm")
    print(f"  等效 Vive Tracker 总偏移 (驱动+残差): {np.round(t_tot_mm, 3).tolist()} mm")
    for reason in res["reasons"]:
        print(f"  [提示] {reason}")

    sys.exit(1 if res["status"] == "FAIL" else 0)


__all__ = [
    "PIVOT_POINTS",
    "load_pivot_samples",
    "save_pivot_report",
    "solve_pika_pivot",
    "build_arg_parser",
    "main",
]

if __name__ == "__main__":
    main()
