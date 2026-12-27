"""单条 Pika 原始 episode 的多传感器对齐、同步体检、位姿跳变筛查与连续切段总编排。"""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np

from data_pipeline.raw_sync.channel_loader import (
    load_episode_streams,
    load_gripper_json_distance_m,
)
from data_pipeline.raw_sync.double_click_trim import (
    DEFAULT_DOUBLE_CLICK_TRIM_CONFIG,
    DoubleClickTrimConfig,
    detect_bimanual_double_click_cutoff_ns,
)
from data_pipeline.raw_sync.duplicate_frame_dp import resolve_duplicate_camera_matches
from data_pipeline.raw_sync.models import (
    EpisodeFilterPlan,
    FilterConfig,
    PoseChannelReport,
    SegmentSlice,
)
from data_pipeline.raw_sync.pose_jump_detector import (
    POSE_BOUNDARY_EPS,
    detect_raw_pose_jumps,
    map_pose_jumps_to_aligned_frames,
    position_jump_coherence,
)
from data_pipeline.raw_sync.segment_slicer import build_continuous_segments
from data_pipeline.raw_sync.sync_stats import (
    compute_channel_group_stats,
    compute_peer_delta_group_stats,
)
from data_pipeline.raw_sync.timestamp_cadence import (
    NS_PER_MS,
    NS_PER_SEC,
    build_causal_zoh_grid,
    detect_cadence_breaks,
    match_camera_causal_zoh,
    nearest_indices,
)
from embodiment_specs import (
    HEAD_POSE_CHANNEL,
    LEFT_GRIPPER_CHANNEL,
    RIGHT_GRIPPER_CHANNEL,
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

    if cfg.effective_require_head_pose and mapped_head_breaks:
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
    *,
    trim_cfg: DoubleClickTrimConfig = DEFAULT_DOUBLE_CLICK_TRIM_CONFIG,
) -> EpisodeFilterPlan:
    """执行单条 episode 的全量同步测量、参考锚定对齐、高频位姿跳变筛查与连续切段规划。"""
    cfg = config or FilterConfig()
    episode_dir = Path(episode_dir)

    streams, optional_warnings = load_episode_streams(episode_dir, cfg.core_channels)
    if cfg.require_head_pose is False:
        streams.pop(HEAD_POSE_CHANNEL, None)

    t_start_ns = max(int(streams[ch].timestamps_ns[0]) for ch in cfg.core_channels)
    t_end_ns = min(int(streams[ch].timestamps_ns[-1]) for ch in cfg.core_channels)
    if t_end_ns <= t_start_ns:
        raise ValueError(f"Core channels have no overlapping time range in {episode_dir}")

    ref_stream = streams[cfg.reference_channel]
    raw_ref_ns = ref_stream.timestamps_ns
    n_raw_ref = len(raw_ref_ns)

    channel_group_stats = compute_channel_group_stats(streams, t_start_ns, t_end_ns, cfg.num_groups)

    gl_dist_m: np.ndarray | None = None
    gr_dist_m: np.ndarray | None = None
    trim_dict: dict[str, Any] | None = None
    trim_cutoff_ns: int | None = None
    if cfg.trim_double_click or cfg.drop_idle_tail_fragments:
        gl_s = streams[LEFT_GRIPPER_CHANNEL]
        gr_s = streams[RIGHT_GRIPPER_CHANNEL]
        gl_dist_m = np.fromiter(
            (load_gripper_json_distance_m(episode_dir / gl_s.channel / fn) for fn in gl_s.filenames),
            dtype=np.float64,
            count=len(gl_s.filenames),
        )
        gr_dist_m = np.fromiter(
            (load_gripper_json_distance_m(episode_dir / gr_s.channel / fn) for fn in gr_s.filenames),
            dtype=np.float64,
            count=len(gr_s.filenames),
        )
        if cfg.trim_double_click:
            trim_res = detect_bimanual_double_click_cutoff_ns(
                gl_s.timestamps_ns, gl_dist_m, gr_s.timestamps_ns, gr_dist_m, cfg=trim_cfg
            )
            trim_dict = asdict(trim_res)
            if trim_res.detected:
                trim_cutoff_ns = trim_res.cutoff_ts_ns

    peer_channels = [ch for ch in cfg.core_channels if ch != cfg.reference_channel]
    raw_peer_matches: dict[str, tuple[np.ndarray, np.ndarray, int, float, bool]] = {}
    cam_held_masks: dict[str, np.ndarray] = {}

    if cfg.bridge_single_frame_drops:
        ref_ns, cadence_break_set, interval_breaks = build_causal_zoh_grid(
            raw_ref_ns, cfg.target_fps, cfg.max_interval_error_ratio
        )
        n_grid = len(ref_ns)
        in_overlap_ref = (ref_ns >= t_start_ns) & (ref_ns <= t_end_ns)
        matched_map: dict[str, np.ndarray] = {}
        sync_bad = np.zeros(n_grid, dtype=bool)
        dup_cam_bad = np.zeros(n_grid, dtype=bool)
        dup_counts_by_ch = {ch: 0 for ch in peer_channels if ch in cfg.camera_channels}

        max_cam_age_ns = round((NS_PER_SEC / cfg.target_fps) * cfg.max_bridged_camera_age_periods)
        for ch in cfg.camera_channels:
            m_idx, ch_bad, held_mask, age_ns = match_camera_causal_zoh(
                ref_ns, streams[ch].timestamps_ns, max_cam_age_ns
            )
            matched_map[ch] = m_idx
            cam_held_masks[ch] = held_mask
            sync_bad |= ch_bad
            if ch != cfg.reference_channel:
                raw_peer_matches[ch] = (m_idx, age_ns, max_cam_age_ns, max_cam_age_ns / NS_PER_MS, True)

        hr_tol_ns = round(cfg.max_highrate_sync_delta_ms * NS_PER_MS)
        for ch in cfg.highrate_channels:
            m_idx = nearest_indices(ref_ns, streams[ch].timestamps_ns)
            abs_dt_ns = np.abs(streams[ch].timestamps_ns[m_idx] - ref_ns)
            matched_map[ch] = m_idx
            raw_peer_matches[ch] = (m_idx, abs_dt_ns, hr_tol_ns, cfg.max_highrate_sync_delta_ms, False)
            sync_bad |= abs_dt_ns > hr_tol_ns
    else:
        ref_ns = raw_ref_ns
        n_grid = n_raw_ref
        in_overlap_ref = (ref_ns >= t_start_ns) & (ref_ns <= t_end_ns)
        interval_break_indices, interval_breaks = detect_cadence_breaks(
            ref_ns, cfg.target_fps, cfg.max_interval_error_ratio
        )
        cadence_break_set = {int(i) for i in interval_break_indices}
        matched_map = {cfg.reference_channel: np.arange(n_grid, dtype=np.int64)}
        sync_bad = np.zeros(n_grid, dtype=bool)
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
            dup_cam_bad = np.zeros(n_grid, dtype=bool)
            dup_counts_by_ch = {ch: 0 for ch in peer_cam_channels}

    peer_delta_stats = compute_peer_delta_group_stats(
        ref_ns,
        in_overlap_ref,
        peer_channels,
        raw_peer_matches,
        dup_counts_by_ch,
        t_start_ns,
        t_end_ns,
        cfg.num_groups,
    )

    trim_bad = np.zeros(n_grid, dtype=bool)
    trimmed_ref_frames = 0
    if trim_cutoff_ns is not None:
        trim_bad = ref_ns >= trim_cutoff_ns
        trimmed_ref_frames = int(np.sum(raw_ref_ns >= trim_cutoff_ns))

    bad_frames = sync_bad | dup_cam_bad | trim_bad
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
    break_after: set[int] = cadence_break_set | pose_break_after

    kept_segments, short_segments = build_continuous_segments(
        ref_ns, bad_frames, break_after, cfg.min_segment_frames
    )
    dropped_idle_tail: list[tuple[int, int, int]] = []
    if cfg.drop_idle_tail_fragments and gl_dist_m is not None and gr_dist_m is not None:
        while len(kept_segments) > 1:
            tail = kept_segments[-1]
            if tail.length > cfg.idle_tail_max_frames:
                break
            sl = slice(tail.start, tail.end)
            t_gl = gl_dist_m[matched_map[LEFT_GRIPPER_CHANNEL][sl]]
            t_gr = gr_dist_m[matched_map[RIGHT_GRIPPER_CHANNEL][sl]]
            gl_idle = (
                float(np.min(t_gl)) >= cfg.idle_tail_open_floor_m
                and float(np.max(t_gl) - np.min(t_gl)) <= cfg.idle_tail_max_stroke_m
            )
            gr_idle = (
                float(np.min(t_gr)) >= cfg.idle_tail_open_floor_m
                and float(np.max(t_gr) - np.min(t_gr)) <= cfg.idle_tail_max_stroke_m
            )
            if not (gl_idle and gr_idle):
                break
            kept_segments.pop()
            dropped_idle_tail.append((tail.start, tail.end, tail.length))
        dropped_idle_tail.reverse()

    kept_frames = sum(seg.length for seg in kept_segments)
    kept_ratio = kept_frames / max(1, n_grid - trimmed_ref_frames) if cfg.trim_double_click else (kept_frames / n_raw_ref)

    kept_mask = np.zeros(n_grid, dtype=bool)
    segment_matched_files: list[dict[str, list[str]]] = []
    segment_ref_timestamps: list[list[float]] = []
    for seg in kept_segments:
        sl = slice(seg.start, seg.end)
        kept_mask[sl] = True
        segment_ref_timestamps.append([int(t) / NS_PER_SEC for t in ref_ns[sl]])
        segment_matched_files.append(
            {ch: [streams[ch].filenames[int(idx)] for idx in matched_map[ch][sl]] for ch in cfg.core_channels}
        )

    bridged_by_ch = (
        {ch: int(np.sum(cam_held_masks[ch] & kept_mask)) for ch in cfg.camera_channels}
        if cfg.bridge_single_frame_drops
        else None
    )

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
        total_ref_frames=n_raw_ref,
        interval_breaks=interval_breaks,
        sync_bad_frames=[int(i) for i in np.where(sync_bad & ~trim_bad)[0]],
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
        total_grid_frames=n_grid,
        trimmed_ref_frames=trimmed_ref_frames,
        trimmed_double_click=trim_dict,
        bridged_camera_frames_by_channel=bridged_by_ch,
        total_bridged_camera_frames=sum(bridged_by_ch.values()) if bridged_by_ch else 0,
        dropped_idle_tail_segments=dropped_idle_tail or None,
    )


__all__ = ["align_and_filter_episode"]
