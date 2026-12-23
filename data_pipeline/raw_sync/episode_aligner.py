"""单条 Pika 原始 episode 的多传感器对齐、同步体检、位姿跳变筛查与连续切段总编排。"""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np

from data_pipeline.raw_sync.channel_loader import load_episode_streams
from data_pipeline.raw_sync.duplicate_frame_dp import resolve_duplicate_camera_matches
from data_pipeline.raw_sync.models import (
    EpisodeFilterPlan, FilterConfig, HEAD_POSE_CHANNEL, PoseChannelReport, SegmentSlice,
)
from data_pipeline.raw_sync.pose_jump_detector import (
    POSE_BOUNDARY_EPS, detect_raw_pose_jumps, map_pose_jumps_to_aligned_frames, position_jump_coherence,
)
from data_pipeline.raw_sync.segment_slicer import build_continuous_segments
from data_pipeline.raw_sync.sync_stats import compute_channel_group_stats, compute_peer_delta_group_stats
from data_pipeline.raw_sync.timestamp_cadence import (
    NS_PER_MS, NS_PER_SEC, detect_cadence_breaks, nearest_indices,
)


def _evaluate_episode_verdict(
    *,
    cfg: FilterConfig,
    kept_segments: list[SegmentSlice],
    kept_frames: int,
    kept_ratio: float,
    interval_breaks: list[dict[str, Any]],
    sync_bad: np.ndarray,
    dup_cam_bad: np.ndarray,
    bad_frames: np.ndarray,
    pose_reports: list[PoseChannelReport],
    pose_jump_breaks: list[dict[str, Any]],
) -> tuple[str, list[str]]:
    """汇总全部独立体检结论（REJECT 时同样保留所有告警原因），返回 ``(verdict, reasons)``。"""
    mapped_hand_breaks = [b for b in pose_jump_breaks if b["channel"] != HEAD_POSE_CHANNEL]
    mapped_head_breaks = [b for b in pose_jump_breaks if b["channel"] == HEAD_POSE_CHANNEL]

    def _inside_kept(frame_from: int, frame_to: int) -> bool:
        return any(seg.start <= frame_from and frame_to < seg.end for seg in kept_segments)

    unsplit_hand_in_kept = sum(
        1 for b in mapped_hand_breaks if not b["applied_split"] and _inside_kept(b["frame_from"], b["frame_to"])
    )
    unsplit_head_in_kept = sum(
        1 for b in mapped_head_breaks if not b["applied_split"] and _inside_kept(b["frame_from"], b["frame_to"])
    )

    verdict_reasons: list[str] = []
    has_warn = False

    if kept_frames == 0:
        verdict_reasons.append(f"无满足最短长度 ({cfg.min_segment_frames} 帧) 的连续有效片段")

    if mapped_hand_breaks:
        has_warn = True
        action_txt = (
            "已自动切段隔离"
            if cfg.split_on_hand_pose_jump
            else f"未开启切段，保留片段内残留 {unsplit_hand_in_kept} 处"
        )
        verdict_reasons.append(
            f"手部定位器在对齐区间内检出 {len(mapped_hand_breaks)} 处高频位姿突变（{action_txt}）"
        )

    if cfg.mode == "umi_ego" and mapped_head_breaks:
        has_warn = True
        head_rep = next(r for r in pose_reports if r.channel == HEAD_POSE_CHANNEL)
        mapped_head_raw_ids = {j for b in mapped_head_breaks for j in b["raw_jump_indices"]}
        mapped_head_events = [ev for ev in head_rep.jump_events if ev.raw_index_from in mapped_head_raw_ids]
        mapped_coh = position_jump_coherence(mapped_head_events, cfg.raw_pose_jump_mm)
        mapped_pos_cnt = sum(
            1 for ev in mapped_head_events if ev.dp_mm > cfg.raw_pose_jump_mm + POSE_BOUNDARY_EPS
        )
        diag_kind = (
            f"疑似同向锯齿拉回，方向相似度 {mapped_coh:.3f}"
            if mapped_coh is not None and mapped_coh >= 0.90 and mapped_pos_cnt >= 3
            else "高频位姿突变"
        )
        action_txt = (
            "已自动切段隔离"
            if cfg.split_on_head_pose_jump
            else f"未切段，保留片段内残留 {unsplit_head_in_kept} 处，Ego 训练前须复核"
        )
        verdict_reasons.append(
            f"头盔定位器 pika_h 在对齐区间内检出 {len(mapped_head_breaks)} 处{diag_kind}（{action_txt}）"
        )

    if interval_breaks or int(bad_frames.sum()) > 0:
        verdict_reasons.append(
            f"检出 {len(interval_breaks)} 处参考帧间隔断点、{int(sync_bad.sum())} 个同步超限帧、"
            f"{int(dup_cam_bad.sum())} 个重复图像帧，切分为 {len(kept_segments)} 段有效连续序列（保留 {kept_ratio * 100:.1f}%）"
        )

    if not verdict_reasons:
        verdict_reasons.append("全帧频率、跨通道同步与位姿连续性全部达标")

    if kept_frames == 0:
        verdict = "REJECT"
    elif has_warn:
        verdict = "WARN"
    else:
        verdict = "PASS"
    return verdict, verdict_reasons


def align_and_filter_episode(
    episode_dir: Path,
    config: FilterConfig | None = None,
) -> EpisodeFilterPlan:
    """执行单条 episode 的全量同步测量、参考锚定对齐、高频位姿跳变筛查与连续切段规划。"""
    cfg = config or FilterConfig()
    episode_dir = Path(episode_dir)

    streams, optional_warnings = load_episode_streams(episode_dir, cfg.core_channels)

    # 核心通道公共重叠窗口（用于口径一致的分组频率与同步差描述统计）
    t_start_ns = max(int(streams[ch].timestamps_ns[0]) for ch in cfg.core_channels)
    t_end_ns = min(int(streams[ch].timestamps_ns[-1]) for ch in cfg.core_channels)
    if t_end_ns <= t_start_ns:
        raise ValueError(f"Core channels have no overlapping time range in {episode_dir}")

    # 以参考相机完整时间轴为锚点（窗口外边缘帧由同步门限自然剔除）
    ref_stream = streams[cfg.reference_channel]
    ref_indices = np.arange(len(ref_stream.timestamps_ns), dtype=np.int64)
    ref_ns = ref_stream.timestamps_ns
    n_ref = len(ref_ns)
    in_overlap_ref = (ref_ns >= t_start_ns) & (ref_ns <= t_end_ns)

    # 1. N 组原始频率统计
    channel_group_stats = compute_channel_group_stats(streams, t_start_ns, t_end_ns, cfg.num_groups)

    # 2. 参考通道有理数步长断点检查
    interval_break_indices, interval_breaks = detect_cadence_breaks(
        ref_ns, cfg.target_fps, cfg.max_interval_error_ratio
    )

    # 3. 跨通道最近邻匹配与精确整数纳秒同步门限判定
    matched_map: dict[str, np.ndarray] = {cfg.reference_channel: ref_indices}
    sync_bad = np.zeros(n_ref, dtype=bool)
    peer_channels = [ch for ch in cfg.core_channels if ch != cfg.reference_channel]
    raw_peer_matches: dict[str, tuple[np.ndarray, np.ndarray, int, float, bool]] = {}

    for ch in peer_channels:
        is_cam = ch in cfg.camera_channels
        tol_ms = cfg.max_camera_sync_delta_ms if is_cam else cfg.max_highrate_sync_delta_ms
        tol_ns = round(tol_ms * NS_PER_MS)
        m_idx = nearest_indices(ref_ns, streams[ch].timestamps_ns)
        abs_dt_ns = np.abs(streams[ch].timestamps_ns[m_idx] - ref_ns)
        matched_map[ch] = m_idx
        raw_peer_matches[ch] = (m_idx, abs_dt_ns, tol_ns, tol_ms, is_cam)
        sync_bad |= abs_dt_ns > tol_ns

    peer_cam_channels = [ch for ch in peer_channels if ch in cfg.camera_channels]
    total_cam_delta_ns = np.sum([raw_peer_matches[ch][1] for ch in peer_cam_channels], axis=0)
    if cfg.reject_duplicate_camera_match:
        dup_cam_bad, dup_counts_by_ch = resolve_duplicate_camera_matches(
            {ch: raw_peer_matches[ch][0] for ch in peer_cam_channels},
            total_cam_delta_ns,
            sync_bad,
        )
    else:
        dup_cam_bad = np.zeros(n_ref, dtype=bool)
        dup_counts_by_ch = {ch: 0 for ch in peer_cam_channels}

    peer_delta_stats = compute_peer_delta_group_stats(
        ref_ns, in_overlap_ref, peer_channels, raw_peer_matches,
        dup_counts_by_ch, t_start_ns, t_end_ns, cfg.num_groups,
    )

    # 4. 原始高频位姿跳变筛查与对齐帧映射
    bad_frames = sync_bad | dup_cam_bad
    pose_reports = [
        detect_raw_pose_jumps(episode_dir, streams[ch], cfg.raw_pose_jump_mm, cfg.raw_pose_jump_deg)
        for ch in cfg.pose_channels
    ]
    pose_jump_breaks, pose_break_after = map_pose_jumps_to_aligned_frames(
        pose_reports,
        matched_map,
        bad_frames,
        split_on_hand_pose_jump=cfg.split_on_hand_pose_jump,
        split_on_head_pose_jump=cfg.split_on_head_pose_jump,
    )
    break_after: set[int] = {int(i) for i in interval_break_indices} | pose_break_after

    # 5. 连续片段切分与匹配文件清单汇总
    kept_segments, short_segments = build_continuous_segments(
        ref_ns, bad_frames, break_after, cfg.min_segment_frames
    )
    kept_frames = sum(seg.length for seg in kept_segments)
    kept_ratio = kept_frames / n_ref

    segment_matched_files: list[dict[str, list[str]]] = []
    segment_ref_timestamps: list[list[float]] = []
    for seg in kept_segments:
        sl = slice(seg.start, seg.end)
        segment_ref_timestamps.append([int(t) / NS_PER_SEC for t in ref_ns[sl]])
        segment_matched_files.append(
            {ch: [streams[ch].filenames[int(idx)] for idx in matched_map[ch][sl]] for ch in cfg.core_channels}
        )

    # 6. 体检判定
    verdict, verdict_reasons = _evaluate_episode_verdict(
        cfg=cfg,
        kept_segments=kept_segments,
        kept_frames=kept_frames,
        kept_ratio=kept_ratio,
        interval_breaks=interval_breaks,
        sync_bad=sync_bad,
        dup_cam_bad=dup_cam_bad,
        bad_frames=bad_frames,
        pose_reports=pose_reports,
        pose_jump_breaks=pose_jump_breaks,
    )

    return EpisodeFilterPlan(
        episode_dir=str(episode_dir),
        config=asdict(cfg),
        overlap_start_sec=t_start_ns / NS_PER_SEC,
        overlap_end_sec=t_end_ns / NS_PER_SEC,
        overlap_duration_s=(t_end_ns - t_start_ns) / NS_PER_SEC,
        total_ref_frames=n_ref,
        interval_breaks=interval_breaks,
        sync_bad_frames=[int(i) for i in np.where(sync_bad)[0]],
        duplicate_camera_frames=[int(i) for i in np.where(dup_cam_bad)[0]],
        pose_jump_breaks=pose_jump_breaks,
        optional_channel_warnings=optional_warnings,
        channel_group_stats=channel_group_stats,
        peer_delta_group_stats=peer_delta_stats,
        pose_reports=pose_reports,
        kept_segments=kept_segments,
        short_segments=short_segments,
        kept_frames=kept_frames,
        kept_ratio=kept_ratio,
        verdict=verdict,
        verdict_reasons=verdict_reasons,
        segment_matched_files=segment_matched_files,
        segment_ref_timestamps=segment_ref_timestamps,
    )


__all__ = ["align_and_filter_episode"]
