#!/usr/bin/env python3
"""松灵 Pika < 1 mm 3D 定点旋转标定（Pivot Calibration）独立 CLI 工具。

用法 1（内置合成基准自检，支持从任意工作目录运行）：
    python3 rigid_body/pivot_cli.py --self-test

用法 2（离线读取已录制的 episode 目录）：
    python3 rigid_body/pivot_cli.py --side left \
        --pose-dir /path/to/episode/localization/pose/pika_l \
        --out-json pika_pivot_left.json

用法 3（离线重跑已保存的捕捉 JSON）：
    python3 rigid_body/pivot_cli.py --side left \
        --pose-json pika_pivot_left_raw.json \
        --out-json pika_pivot_left.json

用法 4（实时订阅 ROS 2 话题 ``/pika_pose_l`` 或 ``/pika_pose_r``）：
    python3 rigid_body/pivot_cli.py --side left --live --duration 15 \
        --save-raw pika_pivot_left_raw.json --out-json pika_pivot_left.json

退出码：0=PASS 或 WARN，1=FAIL（激励不足 / 残差过大 / 明显滑移 / 自检失败）。
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
import time
from typing import Any, Sequence

import numpy as np


def _capture_live_pika_poses(
    topic: str,
    duration_sec: float,
    *,
    countdown_sec: int = 3,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[dict[str, Any]]]:
    """实时只读订阅松灵 Pika ``PoseStamped`` 话题，收集定点旋转位姿流（倒计时后订阅并锁定单一时间源）。"""
    if not math.isfinite(duration_sec) or duration_sec <= 0.0:
        raise ValueError(f"--duration must be finite and > 0, got {duration_sec!r}.")
    import rclpy
    from geometry_msgs.msg import PoseStamped
    from rclpy.node import Node
    from rclpy.qos import qos_profile_sensor_data

    from se3_math.quaternion import quat_xyzw_to_rotmat_euclidean

    print(
        f"准备采集 {topic}（时长 {duration_sec:.1f}s）：请闭合夹爪并将指尖前端抵住固定尖点，{countdown_sec} 秒后开始缓慢多轴旋转..."
    )
    for sec in range(countdown_sec, 0, -1):
        print(f"  倒计时 {sec}...", flush=True)
        time.sleep(1.0)

    rclpy.init(args=["--ros-args", "--disable-external-lib-logs", "--disable-rosout-logs"])
    node = Node("rigid_body_pika_pivot_calibrator", enable_rosout=False, start_parameter_services=False)
    raw_records: list[dict[str, Any]] = []
    ts_list: list[float] = []
    pos_list: list[np.ndarray] = []
    rot_list: list[np.ndarray] = []
    stamp_domain: str | None = None
    cb_error: list[Exception] = []

    def _cb(msg: PoseStamped) -> None:
        nonlocal stamp_domain
        if cb_error:
            return
        try:
            header_t = float(msg.header.stamp.sec) + float(msg.header.stamp.nanosec) * 1e-9
            if stamp_domain is None:
                stamp_domain = "header" if header_t > 0.0 else "monotonic"
            if stamp_domain == "header":
                if header_t <= 0.0 or not math.isfinite(header_t):
                    raise ValueError(
                        f"Mixed invalid/zero ROS header timestamp ({header_t!r}) in header-stamped stream."
                    )
                t = header_t
            else:
                if header_t > 0.0:
                    raise ValueError(
                        f"Mixed non-zero ROS header timestamp ({header_t!r}) in zero-stamped stream."
                    )
                t = time.monotonic()
            pos = np.array([msg.pose.position.x, msg.pose.position.y, msg.pose.position.z], dtype=np.float64)
            q = [msg.pose.orientation.x, msg.pose.orientation.y, msg.pose.orientation.z, msg.pose.orientation.w]
            R = quat_xyzw_to_rotmat_euclidean(q)
            ts_list.append(t)
            pos_list.append(pos)
            rot_list.append(R)
            raw_records.append({"t": t, "position": pos.tolist(), "quat_xyzw": q})
        except Exception as exc:  # pragma: no cover - surfaced right after spin loop
            cb_error.append(exc)

    node.create_subscription(PoseStamped, topic, _cb, qos_profile_sensor_data)
    print(">>> 开始采集！请保持指尖不动，缓慢做俯仰 / 偏航 / 滚转旋转...", flush=True)
    deadline = time.monotonic() + duration_sec
    try:
        while time.monotonic() < deadline and not cb_error:
            rclpy.spin_once(node, timeout_sec=0.02)
    finally:
        node.destroy_node()
        rclpy.shutdown()

    if cb_error:
        raise cb_error[0]
    if not raw_records:
        raise TimeoutError(f"在 {duration_sec:.1f}s 内未收到任何 {topic} 消息，请确认 three_locator_node 已启动。")
    print(f"采集完成，共收到 {len(raw_records)} 帧（时间源: {stamp_domain}）。")
    return (
        np.asarray(ts_list, dtype=np.float64),
        np.asarray(pos_list, dtype=np.float64),
        np.asarray(rot_list, dtype=np.float64),
        raw_records,
    )


def build_arg_parser() -> argparse.ArgumentParser:
    """构造 Pivot 标定命令行解析器。"""
    parser = argparse.ArgumentParser(description="松灵 Pika < 1 mm 3D 定点旋转标定工具")
    parser.add_argument(
        "--side",
        choices=("left", "right"),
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
        help="--live 模式自定义话题名（默认 /pika_pose_l 或 /pika_pose_r）",
    )
    parser.add_argument("--duration", type=float, default=15.0, help="--live 模式采集时长（秒，必须有限且 > 0）")
    parser.add_argument("--save-raw", type=Path, default=None, help="--live 模式保存原始位姿 JSON")
    parser.add_argument(
        "--pivot-point",
        choices=("distal_tip", "pad_bbox_center", "pad_area_centroid"),
        default=None,
        help="物理碰触固定尖点的夹爪位置（默认读取 JSON 元数据或取 distal_tip）",
    )
    parser.add_argument(
        "--setback-mm",
        type=float,
        default=None,
        help="由碰触点沿 -X_E* 回退到目标 E* 的距离（毫米）；默认按 pivot-point 自动换算到 pad_bbox_center",
    )
    parser.add_argument("--out-json", type=Path, default=None, help="可选：保存标定报告 JSON")
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    """CLI 主入口。"""
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    from rigid_body.pika_extrinsics import REFERENCE_SETBACK_M
    from rigid_body.pivot_io import (
        load_pika_pose_dir,
        load_pivot_capture_with_metadata,
        run_synthetic_pivot_benchmark,
    )
    from rigid_body.pivot_solver import solve_pivot_calibration

    if args.self_test:
        res, _, _ = run_synthetic_pivot_benchmark()
        ok = res["status"] == "PASS" and float(res["estimation_error_mm"]) < 1.0
        if args.out_json is not None:
            args.out_json.parent.mkdir(parents=True, exist_ok=True)
            args.out_json.write_text(
                json.dumps(res, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                encoding="utf-8",
            )
        print(
            f"=== Pika Pivot Self-Test [状态: {res['status']}] ===\n"
            f"  内点: {res['frames_inlier']}/{res['frames_total']} ({res['inlier_ratio'] * 100:.1f}%) | "
            f"残差 RMS: {res['residuals_mm']['rms']:.4f} mm | "
            f"真值恢复误差: {res['estimation_error_mm']:.4f} mm (< 1.0 mm: {ok})"
        )
        sys.exit(0 if ok else 1)

    if args.side is None:
        parser.error("--side is required unless --self-test is specified.")

    if args.live and (not math.isfinite(args.duration) or args.duration <= 0.0):
        raise ValueError(f"--duration must be finite and > 0, got {args.duration!r}.")
    if args.setback_mm is not None and not math.isfinite(args.setback_mm):
        raise ValueError(f"--setback-mm must be finite, got {args.setback_mm!r}.")

    if args.live:
        pivot_point = args.pivot_point or "distal_tip"
        topic = args.topic or f"/pika_pose_{args.side[0]}"
        ts, pos, rot, raw_records = _capture_live_pika_poses(topic, args.duration)
        if args.save_raw is not None:
            args.save_raw.parent.mkdir(parents=True, exist_ok=True)
            args.save_raw.write_text(
                json.dumps(
                    {
                        "side": args.side,
                        "pivot_point": pivot_point,
                        "topic": topic,
                        "poses": raw_records,
                    },
                    ensure_ascii=False,
                    indent=2,
                ),
                encoding="utf-8",
            )
    elif args.pose_dir is not None:
        pivot_point = args.pivot_point or "distal_tip"
        ts, pos, rot = load_pika_pose_dir(args.pose_dir)
    else:
        ts, pos, rot, meta = load_pivot_capture_with_metadata(args.pose_json, expected_side=args.side)
        meta_pp = meta["pivot_point"]
        if meta_pp is not None and args.pivot_point is not None and args.pivot_point != meta_pp:
            raise ValueError(
                f"CLI --pivot-point={args.pivot_point!r} conflicts with capture metadata pivot_point={meta_pp!r}."
            )
        pivot_point = meta_pp or args.pivot_point or "distal_tip"

    if args.setback_mm is None:
        setback_m = REFERENCE_SETBACK_M["pad_bbox_center"] - REFERENCE_SETBACK_M[pivot_point]
    else:
        setback_m = args.setback_mm / 1000.0

    res = solve_pivot_calibration(
        pos,
        rot,
        timestamps=ts,
        pivot_point_name=pivot_point,
        tip_to_canonical_setback_m=setback_m,
    )
    res["side"] = args.side

    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(
            json.dumps(res, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )

    t_piv = np.asarray(res["t_pika_from_pivot_point_m"]) * 1000.0
    t_can = np.asarray(res["t_pika_from_canonical_m"]) * 1000.0
    t_tot = np.asarray(res["t_tracker_total_to_canonical_m"]) * 1000.0
    print(f"=== 松灵 Pika [{args.side}] 定点旋转标定结果 [状态: {res['status']}] ===")
    print(
        f"  帧数: {res['frames_inlier']}/{res['frames_total']} ({res['inlier_ratio'] * 100:.1f}%) | "
        f"旋转跨度: {res['max_rot_span_deg']:.1f}° | λ_min={res['excitation_eigvals'][2]:.4f}"
    )
    print(
        f"  驱动原始原点散度 RMS: {res['raw_driver_origin_scatter_mm']['rms']:.2f} mm -> "
        f"标定后残差 RMS: {res['residuals_mm']['rms']:.3f} mm (P90={res['residuals_mm']['p90']:.3f} mm, "
        f"收敛 {res['raw_driver_origin_scatter_mm']['reduction_factor']:.1f}x)"
    )
    print(
        f"  多窗时序定点滑移 ({res['stability_mm']['slip_window_count']} 窗): "
        f"{res['stability_mm']['chronological_pivot_slip']:.3f} mm | "
        f"奇偶拆半差: {res['stability_mm']['even_odd_split_diff']} mm"
    )
    print(f"  实测残差 t_{{pika <- {pivot_point}}} (mm): {np.round(t_piv, 3).tolist()}")
    print(f"  最终外参 t_{{pika <- E*}} (setback={setback_m * 1000:.3f} mm): {np.round(t_can, 3).tolist()} mm")
    print(f"  等效 Vive Tracker 总偏移 (驱动+残差): {np.round(t_tot, 3).tolist()} mm")
    if res["reasons"]:
        for r in res["reasons"]:
            print(f"  [提示] {r}")

    sys.exit(1 if res["status"] == "FAIL" else 0)


__all__ = [
    "build_arg_parser",
    "main",
]

if __name__ == "__main__":
    if __package__ in (None, ""):
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    main()
