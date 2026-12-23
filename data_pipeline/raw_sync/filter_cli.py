#!/usr/bin/env python3
"""原始采集同步体检与质量过滤 CLI 入口（支持单条 episode 或数据集根目录批量扫描）。"""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys

if __package__ in (None, ""):  # 以脚本直接运行时，将实验根目录加入导入路径
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from data_pipeline.raw_sync.episode_aligner import align_and_filter_episode
from data_pipeline.raw_sync.models import EpisodeFilterPlan, FilterConfig


def discover_episode_dirs(input_path: Path) -> list[Path]:
    """接受单条 episode 目录或包含 ``episode*`` 子目录的数据集根目录。"""
    if (input_path / "camera").is_dir():
        return [input_path]
    episodes = sorted(
        p
        for p in input_path.iterdir()
        if p.is_dir() and p.name.startswith("episode") and (p / "camera").is_dir()
    )
    if not episodes:
        raise FileNotFoundError(f"No Pika episode* directory found under {input_path}")
    return episodes


def _fmt_opt(val: float | None, fmt: str, suffix: str = "") -> str:
    return "N/A" if val is None else f"{val:{fmt}}{suffix}"


def format_plan_summary(plan: EpisodeFilterPlan) -> str:
    """将单条 episode 的体检与分段计划格式化为紧凑可读终端摘要。"""
    cfg = plan.config
    n_grp = cfg["num_groups"]
    lines = [
        f"=== Raw Sync Data Filter Report: {Path(plan.episode_dir).name} ===",
        f"Mode: {cfg['mode']} | Ref: {cfg['reference_channel']} | Target FPS: {cfg['target_fps']:.1f} Hz",
        (
            f"Thresholds: interval_err<={cfg['max_interval_error_ratio']*100:.0f}% | "
            f"cam_delta<={cfg['max_camera_sync_delta_ms']:.1f} ms | "
            f"highrate_delta<={cfg['max_highrate_sync_delta_ms']:.1f} ms | "
            f"pose_screen>{cfg['raw_pose_jump_mm']:.1f} mm / {cfg['raw_pose_jump_deg']:.1f} deg"
        ),
        f"Verdict: {plan.verdict} — {'; '.join(plan.verdict_reasons)}",
        (
            f"Overlap: {plan.overlap_duration_s:.3f} s | Ref frames: {plan.total_ref_frames} | "
            f"Kept: {plan.kept_frames}/{plan.total_ref_frames} ({plan.kept_ratio*100:.1f}%)"
        ),
        f"Kept segments ({len(plan.kept_segments)}): {[(s.start, s.end, s.length) for s in plan.kept_segments]}",
        f"Dropped short segments ({len(plan.short_segments)}): {[(s.start, s.end, s.length) for s in plan.short_segments]}",
    ]
    if plan.optional_channel_warnings:
        lines.append("Optional channel warnings: " + "; ".join(plan.optional_channel_warnings))
    lines.append("")
    lines.append(f"[1] {n_grp}-Group Sensor Raw Frequencies over Overlap (Hz):")
    for st in plan.channel_group_stats:
        lines.append(
            f"  {st.channel:34s} | mean={_fmt_opt(st.mean_hz, '7.2f')} ± {_fmt_opt(st.std_hz, '4.2f')} Hz "
            f"[{_fmt_opt(st.min_hz, '6.2f')}, {_fmt_opt(st.max_hz, '6.2f')}] | "
            f"dt p50={_fmt_opt(st.dt_p50_ms, '5.2f', 'ms')} max={_fmt_opt(st.dt_max_ms, '5.2f', 'ms')}"
        )
    lines.append(f"\n[2] Overlap Cross-Channel Time Deltas vs {cfg['reference_channel']} (ms):")
    for pd_st in plan.peer_delta_group_stats:
        lines.append(
            f"  {pd_st.channel:34s} | {n_grp}-grp mean={_fmt_opt(pd_st.mean_of_group_means_ms, '5.2f', 'ms')} "
            f"p50={_fmt_opt(pd_st.overlap_p50_ms, '5.2f', 'ms')} "
            f"p95={_fmt_opt(pd_st.overlap_p95_ms, '5.2f', 'ms')} "
            f"max={_fmt_opt(pd_st.overlap_max_ms, '5.2f', 'ms')} "
            f"| >{pd_st.tolerance_ms:.0f}ms(ov/edge): {pd_st.overlap_exceed_count}/{pd_st.out_of_overlap_exceed_count} "
            f"| dup: {pd_st.duplicate_match_count}"
        )
    lines.append("\n[3] High-Rate Pose Anomaly Screening & Euler Wrap-Around Audit:")
    for pr in plan.pose_reports:
        mapped_cnt = sum(1 for b in plan.pose_jump_breaks if b["channel"] == pr.channel)
        coh = (
            f", dir_cos_med={pr.direction_coherence_median:.3f}"
            if pr.direction_coherence_median is not None
            else ""
        )
        lines.append(
            f"  {pr.channel:34s} | max_dp={pr.raw_max_dp_mm:5.2f}mm max_drot={pr.raw_max_drot_deg:4.2f}deg "
            f"| raw/mapped={len(pr.jump_events)}/{mapped_cnt}{coh} | euler_wrap={pr.euler_wrap_count} (info only)"
        )
    return "\n".join(lines)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Pika UMI+Ego sensor frequency profiler, reference-anchored aligner & quality filter."
    )
    parser.add_argument(
        "input_path", type=Path, help="Single episode directory or parent directory of episode* dirs"
    )
    parser.add_argument("--mode", choices=("umi_ego", "umi"), default="umi_ego")
    parser.add_argument("--reference-channel", default="camera/color/pikaDepthCamera_l")
    parser.add_argument("--target-fps", type=float, default=30.0)
    parser.add_argument("--max-interval-error-ratio", type=float, default=0.20)
    parser.add_argument("--max-camera-sync-delta-ms", type=float, default=20.0)
    parser.add_argument("--max-highrate-sync-delta-ms", type=float, default=10.0)
    parser.add_argument("--allow-duplicate-camera-match", action="store_true")
    parser.add_argument("--raw-pose-jump-mm", type=float, default=5.0)
    parser.add_argument("--raw-pose-jump-deg", type=float, default=2.0)
    parser.add_argument("--no-split-on-hand-pose-jump", action="store_true")
    parser.add_argument("--split-on-head-pose-jump", action="store_true")
    parser.add_argument("--min-segment-frames", type=int, default=90)
    parser.add_argument("--num-groups", type=int, default=10)
    parser.add_argument(
        "--output-plan", type=Path, default=None, help="Optional path to write full JSON filter plan"
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    cfg = FilterConfig(
        mode=args.mode,
        target_fps=args.target_fps,
        reference_channel=args.reference_channel,
        max_interval_error_ratio=args.max_interval_error_ratio,
        max_camera_sync_delta_ms=args.max_camera_sync_delta_ms,
        max_highrate_sync_delta_ms=args.max_highrate_sync_delta_ms,
        reject_duplicate_camera_match=not args.allow_duplicate_camera_match,
        raw_pose_jump_mm=args.raw_pose_jump_mm,
        raw_pose_jump_deg=args.raw_pose_jump_deg,
        split_on_hand_pose_jump=not args.no_split_on_hand_pose_jump,
        split_on_head_pose_jump=args.split_on_head_pose_jump,
        min_segment_frames=args.min_segment_frames,
        num_groups=args.num_groups,
    )
    episodes = discover_episode_dirs(args.input_path)
    plans: list[EpisodeFilterPlan] = []
    errors: list[dict[str, str]] = []

    for ep in episodes:
        try:
            plan = align_and_filter_episode(ep, cfg)
            plans.append(plan)
            print(format_plan_summary(plan))
            print()
        except (OSError, ValueError, KeyError, TypeError) as exc:
            errors.append({"episode_dir": str(ep), "error_type": type(exc).__name__, "error": str(exc)})
            print(f"=== Raw Sync Data Filter ERROR: {ep.name} ===\n  {type(exc).__name__}: {exc}\n")

    if args.output_plan is not None:
        payload = {
            "config": asdict(cfg),
            "summary": {
                "total_discovered": len(episodes),
                "processed": len(plans),
                "errors": len(errors),
                "pass": sum(1 for p in plans if p.verdict == "PASS"),
                "warn": sum(1 for p in plans if p.verdict == "WARN"),
                "reject": sum(1 for p in plans if p.verdict == "REJECT"),
            },
            "episodes": [p.to_dict() for p in plans],
            "errors": errors,
        }
        args.output_plan.parent.mkdir(parents=True, exist_ok=True)
        args.output_plan.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        print(f"Saved filter plan JSON to: {args.output_plan}")

    return 0 if not errors and all(p.verdict != "REJECT" for p in plans) else 1


__all__ = [
    "build_arg_parser",
    "discover_episode_dirs",
    "format_plan_summary",
    "main",
]


if __name__ == "__main__":
    raise SystemExit(main())
