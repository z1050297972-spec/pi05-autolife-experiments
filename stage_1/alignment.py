"""Stage 1 multi-sensor timestamp alignment, group stats, pose jump screening, and segmentation."""

from __future__ import annotations

from dataclasses import asdict
from decimal import Decimal, InvalidOperation
from fractions import Fraction
import json
import math
import os
from pathlib import Path
from typing import Any

import numpy as np

from common.geometry import geodesic_angle_deg_batch
from stage_1.models import (
    ChannelGroupStat,
    EpisodeFilterPlan,
    FilterConfig,
    HEAD_POSE_CHANNEL,
    PeerDeltaGroupStat,
    PoseChannelReport,
    PoseJumpEvent,
    RawChannelStream,
    SegmentSlice,
)

_IGNORED_FILENAMES = frozenset({"sync.txt", "config.json"})
_NS_PER_SEC = 1_000_000_000
_NS_PER_MS = 1_000_000
_DECIMAL_NS_SCALE = Decimal(_NS_PER_SEC)
_INT64_MIN = -(1 << 63)
_INT64_MAX = (1 << 63) - 1
_POSE_BOUNDARY_EPS = 1e-9  # Absorbs float64 subtraction / arccos noise at exact mm/deg boundaries


def parse_timestamp_ns(stem: str) -> int:
    """Parse a decimal epoch timestamp string (seconds) into exact int64 nanoseconds."""
    try:
        dec = Decimal(stem)
    except InvalidOperation as exc:
        raise ValueError(f"Invalid numeric timestamp {stem!r}") from exc
    if not dec.is_finite():
        raise ValueError(f"Non-finite timestamp {stem!r}")
    scaled = dec * _DECIMAL_NS_SCALE
    ts_ns = int(scaled)
    if scaled != ts_ns:
        raise ValueError(f"Timestamp {stem!r} exceeds nanosecond precision")
    if ts_ns < _INT64_MIN or ts_ns > _INT64_MAX:
        raise ValueError(f"Timestamp {stem!r} overflows int64 nanoseconds")
    return ts_ns


def cadence_bounds_ns(target_fps: float, max_interval_error_ratio: float) -> tuple[int, int]:
    """Compute exact inclusive [min_dt_ns, max_dt_ns] bounds for |dt - 1/fps|/(1/fps) <= ratio."""
    fps_q = Fraction(str(target_fps))
    ratio_q = Fraction(str(max_interval_error_ratio))
    scale_q = Fraction(_NS_PER_SEC)
    min_dt_ns = math.ceil(scale_q * (1 - ratio_q) / fps_q)
    max_dt_ns = math.floor(scale_q * (1 + ratio_q) / fps_q)
    return min_dt_ns, max_dt_ns


def frame_interval_error_ratio_ns(dt_ns: np.ndarray, target_fps: float) -> np.ndarray:
    """Compute |dt - 1/fps| / (1/fps) from integer nanosecond intervals for diagnostic display."""
    expected_ns = _NS_PER_SEC / target_fps
    return np.abs(dt_ns.astype(np.float64) - expected_ns) / expected_ns


def geodesic_angle_deg(rot_a: np.ndarray, rot_b: np.ndarray) -> np.ndarray:
    """兼容基线关键字参数 (rot_a, rot_b) 的批量 SO(3) 测地角（度）。"""
    return geodesic_angle_deg_batch(rot_a, rot_b)


def rpy_to_rotmats(rpy: np.ndarray) -> np.ndarray:
    """Convert (N, 3) [roll, pitch, yaw] radians (extrinsic XYZ / intrinsic ZYX) to (N, 3, 3) SO(3)."""
    r = rpy[:, 0]
    p = rpy[:, 1]
    y = rpy[:, 2]
    cr, sr = np.cos(r), np.sin(r)
    cp, sp = np.cos(p), np.sin(p)
    cy, sy = np.cos(y), np.sin(y)
    rot = np.empty((len(rpy), 3, 3), dtype=np.float64)
    rot[:, 0, 0] = cy * cp
    rot[:, 0, 1] = cy * sp * sr - sy * cr
    rot[:, 0, 2] = cy * sp * cr + sy * sr
    rot[:, 1, 0] = sy * cp
    rot[:, 1, 1] = sy * sp * sr + cy * cr
    rot[:, 1, 2] = sy * sp * cr - cy * sr
    rot[:, 2, 0] = -sp
    rot[:, 2, 1] = cp * sr
    rot[:, 2, 2] = cp * cr
    return rot


def nearest_indices(ref_ns: np.ndarray, target_ns: np.ndarray) -> np.ndarray:
    """Find index in strictly increasing target_ns closest to each timestamp in ref_ns (ties pick earlier)."""
    if len(target_ns) == 0:
        raise ValueError("target_ns must not be empty")
    right = np.searchsorted(target_ns, ref_ns, side="left")
    left = np.clip(right - 1, 0, len(target_ns) - 1)
    right = np.clip(right, 0, len(target_ns) - 1)
    dl = np.abs(ref_ns - target_ns[left])
    dr = np.abs(target_ns[right] - ref_ns)
    return np.where(dr < dl, right, left)


def load_raw_channel(episode_dir: Path, channel: str) -> RawChannelStream:
    """Load strictly increasing raw nanosecond timestamps and filenames from one sensor directory."""
    ch_dir = episode_dir / channel
    if not ch_dir.is_dir():
        raise FileNotFoundError(f"Sensor directory not found: {ch_dir}")

    items: list[tuple[int, str]] = []
    for entry in ch_dir.iterdir():
        if not entry.is_file() or entry.name in _IGNORED_FILENAMES:
            continue
        ts_ns = parse_timestamp_ns(entry.stem)
        items.append((ts_ns, entry.name))

    if len(items) < 2:
        raise ValueError(f"Sensor channel {channel!r} has fewer than 2 raw files in {ch_dir}")

    items.sort(key=lambda pair: (pair[0], pair[1]))
    timestamps_ns = np.array([pair[0] for pair in items], dtype=np.int64)
    dup_pos = np.where(np.diff(timestamps_ns) == 0)[0]
    if len(dup_pos) > 0:
        idx = int(dup_pos[0])
        raise ValueError(
            f"Duplicate numeric timestamp in {channel!r}: {items[idx][1]!r} and {items[idx + 1][1]!r}"
        )
    filenames = tuple(pair[1] for pair in items)
    return RawChannelStream(channel=channel, timestamps_ns=timestamps_ns, filenames=filenames)


def discover_all_raw_channels(episode_dir: Path) -> tuple[list[str], list[str]]:
    """Discover all readable sensor subdirs with numeric-timestamped files; report unreadable ones."""
    channels: list[str] = []
    warnings: list[str] = []

    def _on_walk_error(exc: OSError) -> None:
        warnings.append(f"跳过不可读目录 {exc.filename}: {exc.strerror or exc}")

    for root, dirnames, filenames in os.walk(episode_dir, onerror=_on_walk_error):
        dirnames.sort()
        sub = Path(root)
        if sub == episode_dir:
            continue
        for name in filenames:
            if name in _IGNORED_FILENAMES:
                continue
            try:
                parse_timestamp_ns(Path(name).stem)
                channels.append(str(sub.relative_to(episode_dir)))
                break
            except ValueError:
                continue
    return sorted(channels), warnings


def _window_edges_ns(t_start_ns: int, t_end_ns: int, num_groups: int) -> list[int]:
    """Compute integer nanosecond edges dividing [t_start_ns, t_end_ns] into num_groups windows."""
    span = t_end_ns - t_start_ns
    return [t_start_ns + (span * g) // num_groups for g in range(num_groups)] + [t_end_ns]


def compute_channel_group_stats(
    streams: dict[str, RawChannelStream],
    t_start_ns: int,
    t_end_ns: int,
    num_groups: int,
) -> list[ChannelGroupStat]:
    """Divide [t_start_ns, t_end_ns] into num_groups equal windows and compute per-group raw Hz."""
    edges = _window_edges_ns(t_start_ns, t_end_ns, num_groups)
    stats: list[ChannelGroupStat] = []
    for ch in sorted(streams.keys()):
        ts_ns = streams[ch].timestamps_ns
        in_win = ts_ns[(ts_ns >= t_start_ns) & (ts_ns <= t_end_ns)]
        dt_ms = np.diff(in_win).astype(np.float64) / _NS_PER_MS
        overall_hz = (
            float((len(in_win) - 1) * _NS_PER_SEC / (int(in_win[-1]) - int(in_win[0])))
            if len(in_win) >= 2
            else None
        )
        group_hz: list[float | None] = []
        for g in range(num_groups):
            lo, hi = edges[g], edges[g + 1]
            mask = (in_win >= lo) & (in_win <= hi if g == num_groups - 1 else in_win < hi)
            seg = in_win[mask]
            if len(seg) >= 2:
                group_hz.append(float((len(seg) - 1) * _NS_PER_SEC / (int(seg[-1]) - int(seg[0]))))
            else:
                group_hz.append(None)
        valid_hz = [v for v in group_hz if v is not None]
        stats.append(
            ChannelGroupStat(
                channel=ch,
                raw_count=len(in_win),
                overall_hz=overall_hz,
                group_hz=group_hz,
                mean_hz=float(np.mean(valid_hz)) if valid_hz else None,
                std_hz=float(np.std(valid_hz)) if valid_hz else None,
                min_hz=float(np.min(valid_hz)) if valid_hz else None,
                max_hz=float(np.max(valid_hz)) if valid_hz else None,
                dt_p50_ms=float(np.median(dt_ms)) if len(dt_ms) else None,
                dt_p95_ms=float(np.percentile(dt_ms, 95)) if len(dt_ms) else None,
                dt_max_ms=float(np.max(dt_ms)) if len(dt_ms) else None,
            )
        )
    return stats


def _position_jump_coherence(events: list[PoseJumpEvent], jump_mm: float) -> float | None:
    """Compute median cosine similarity to mean jump direction for position jumps exceeding jump_mm."""
    pos_vecs = np.array(
        [ev.dxyz_mm for ev in events if ev.dp_mm > jump_mm + _POSE_BOUNDARY_EPS],
        dtype=np.float64,
    )
    if len(pos_vecs) < 2:
        return None
    norms = np.linalg.norm(pos_vecs, axis=1, keepdims=True)
    unit_dirs = pos_vecs / norms
    mean_dir = unit_dirs.mean(axis=0)
    mean_norm = float(np.linalg.norm(mean_dir))
    if mean_norm <= 1e-12:
        return None
    return float(np.median(unit_dirs @ (mean_dir / mean_norm)))


def detect_raw_pose_jumps(
    episode_dir: Path,
    stream: RawChannelStream,
    jump_mm: float,
    jump_deg: float,
) -> PoseChannelReport:
    """Screen a raw high-rate pose stream for abrupt transitions using SO(3) geodesic angles."""
    ch_dir = episode_dir / stream.channel
    xyz = np.empty((len(stream.filenames), 3), dtype=np.float64)
    rpy = np.empty((len(stream.filenames), 3), dtype=np.float64)
    for i, fname in enumerate(stream.filenames):
        data = json.loads((ch_dir / fname).read_text(encoding="utf-8"))
        xyz[i] = (data["x"], data["y"], data["z"])
        rpy[i] = (data["roll"], data["pitch"], data["yaw"])

    if not (np.isfinite(xyz).all() and np.isfinite(rpy).all()):
        raise ValueError(f"Pose channel {stream.channel!r} contains NaN/Inf values")

    rotmats = rpy_to_rotmats(rpy)
    dxyz_mm = np.diff(xyz, axis=0) * 1000.0
    dp_mm = np.linalg.norm(dxyz_mm, axis=1)
    drot_deg = geodesic_angle_deg_batch(rotmats[:-1], rotmats[1:])
    dt_ms = np.diff(stream.timestamps_ns).astype(np.float64) / _NS_PER_MS

    # Diagnostic only: count Euler +-180 deg wrap-around events (proving why raw Euler diff must not be filtered)
    euler_wrap_count = int(np.sum(np.degrees(np.abs(np.diff(rpy, axis=0))).max(axis=1) > 180.0))

    jump_indices = np.where((dp_mm > jump_mm + _POSE_BOUNDARY_EPS) | (drot_deg > jump_deg + _POSE_BOUNDARY_EPS))[0]
    events = [
        PoseJumpEvent(
            raw_index_from=int(idx),
            raw_index_to=int(idx + 1),
            t_from_sec=float(stream.timestamps_ns[idx]) / _NS_PER_SEC,
            t_to_sec=float(stream.timestamps_ns[idx + 1]) / _NS_PER_SEC,
            dt_ms=float(dt_ms[idx]),
            dp_mm=float(dp_mm[idx]),
            drot_deg=float(drot_deg[idx]),
            dxyz_mm=(float(dxyz_mm[idx, 0]), float(dxyz_mm[idx, 1]), float(dxyz_mm[idx, 2])),
        )
        for idx in jump_indices
    ]

    return PoseChannelReport(
        channel=stream.channel,
        raw_count=len(stream.filenames),
        raw_max_dp_mm=float(dp_mm.max()),
        raw_max_drot_deg=float(drot_deg.max()),
        euler_wrap_count=euler_wrap_count,
        jump_events=events,
        direction_coherence_median=_position_jump_coherence(events, jump_mm),
    )


def resolve_duplicate_camera_matches(
    cam_matched_indices: dict[str, np.ndarray],
    total_cam_delta_ns: np.ndarray,
    sync_bad: np.ndarray,
) -> tuple[np.ndarray, dict[str, int]]:
    """Globally optimal O(N) DP across all peer cameras: maximize kept frames, then minimize delta.

    Because every peer camera's matched raw indices are monotonically non-decreasing, any frames
    sharing a raw image form contiguous runs. Solving weighted independent-set DP on the combined
    conflict intervals avoids greedy double-rejection on overlapping runs such as [89,90] + [90,91].
    """
    n_ref = len(sync_bad)
    valid_frames = [i for i in range(n_ref) if not sync_bad[i]]
    k_len = len(valid_frames)
    dup_bad = np.zeros(n_ref, dtype=bool)
    if k_len <= 1:
        return dup_bad, {ch: 0 for ch in cam_matched_indices}

    cam_names = list(cam_matched_indices.keys())
    run_start = {ch: 0 for ch in cam_names}
    prev_ok: list[int] = []
    dp: list[tuple[int, int]] = []  # (kept_count, -total_delta_ns)
    take_choice: list[bool] = []

    for k, frame_idx in enumerate(valid_frames):
        if k > 0:
            prev_frame = valid_frames[k - 1]
            for ch in cam_names:
                if cam_matched_indices[ch][frame_idx] != cam_matched_indices[ch][prev_frame]:
                    run_start[ch] = k
        p = min(run_start.values()) - 1
        prev_ok.append(p)

        cost = int(total_cam_delta_ns[frame_idx])
        base_cnt, base_neg_cost = dp[p] if p >= 0 else (0, 0)
        cand_take = (base_cnt + 1, base_neg_cost - cost)
        cand_skip = dp[k - 1] if k > 0 else (0, 0)

        # Strict '>' keeps the earlier frame on exact (count, -cost) ties.
        if cand_take > cand_skip:
            dp.append(cand_take)
            take_choice.append(True)
        else:
            dp.append(cand_skip)
            take_choice.append(False)

    kept_k = [False] * k_len
    k = k_len - 1
    while k >= 0:
        if take_choice[k]:
            kept_k[k] = True
            k = prev_ok[k]
        else:
            k -= 1

    for k, is_kept in enumerate(kept_k):
        if not is_kept:
            dup_bad[valid_frames[k]] = True

    # Attribute each rejected duplicate frame to the camera(s) whose raw image was already kept.
    dup_counts_by_ch: dict[str, int] = {}
    for ch, m_arr in cam_matched_indices.items():
        kept_raw_ids = {int(m_arr[valid_frames[k]]) for k, is_kept in enumerate(kept_k) if is_kept}
        dup_counts_by_ch[ch] = sum(
            1 for k, is_kept in enumerate(kept_k) if not is_kept and int(m_arr[valid_frames[k]]) in kept_raw_ids
        )
    return dup_bad, dup_counts_by_ch


def build_continuous_segments(
    ref_ns: np.ndarray,
    bad_frames: np.ndarray,
    break_after: set[int],
    min_segment_frames: int,
) -> tuple[list[SegmentSlice], list[SegmentSlice]]:
    """Split timeline into continuous segments without bridging over bad frames or breaks."""
    runs: list[tuple[int, int]] = []
    start: int | None = None
    for i in range(len(ref_ns)):
        if bad_frames[i]:
            if start is not None:
                runs.append((start, i))
                start = None
            continue
        if start is not None and (i - 1) in break_after:
            runs.append((start, i))
            start = i
        elif start is None:
            start = i
    if start is not None:
        runs.append((start, len(ref_ns)))

    kept: list[SegmentSlice] = []
    short: list[SegmentSlice] = []
    for a, b in runs:
        t_a = int(ref_ns[a])
        t_b = int(ref_ns[b - 1])
        seg = SegmentSlice(
            start=a,
            end=b,
            length=b - a,
            t_start_sec=t_a / _NS_PER_SEC,
            t_end_sec=t_b / _NS_PER_SEC,
            duration_s=(t_b - t_a) / _NS_PER_SEC,
        )
        if seg.length >= min_segment_frames:
            kept.append(seg)
        else:
            short.append(seg)
    return kept, short


def align_and_filter_episode(
    episode_dir: Path,
    config: FilterConfig | None = None,
) -> EpisodeFilterPlan:
    """Run full Stage 1 measurement, reference alignment, jump audit, and segment planning."""
    cfg = config or FilterConfig()
    episode_dir = Path(episode_dir)

    # Core channels are mandatory; optional discovered channels are diagnostic only and never abort.
    streams: dict[str, RawChannelStream] = {
        ch: load_raw_channel(episode_dir, ch) for ch in cfg.core_channels
    }
    discovered_channels, optional_warnings = discover_all_raw_channels(episode_dir)
    for ch in discovered_channels:
        if ch in streams:
            continue
        try:
            streams[ch] = load_raw_channel(episode_dir, ch)
        except (ValueError, OSError) as exc:
            optional_warnings.append(f"跳过可选通道 {ch}: {exc}")

    # Common overlap window across core channels (used for consistent descriptive statistics).
    t_start_ns = max(int(streams[ch].timestamps_ns[0]) for ch in cfg.core_channels)
    t_end_ns = min(int(streams[ch].timestamps_ns[-1]) for ch in cfg.core_channels)
    if t_end_ns <= t_start_ns:
        raise ValueError(f"Core channels have no overlapping time range in {episode_dir}")

    # Align on full reference timeline (like mcap2lerobot); out-of-range edges fail sync delta naturally.
    ref_stream = streams[cfg.reference_channel]
    ref_indices = np.arange(len(ref_stream.timestamps_ns), dtype=np.int64)
    ref_ns = ref_stream.timestamps_ns
    n_ref = len(ref_ns)
    in_overlap_ref = (ref_ns >= t_start_ns) & (ref_ns <= t_end_ns)

    # 1. N-group raw frequency statistics across all valid discovered channels over overlap window.
    channel_group_stats = compute_channel_group_stats(streams, t_start_ns, t_end_ns, cfg.num_groups)

    # 2. Reference cadence interval check (exact rational integer-ns bounds, no float boundary drift).
    dt_ref_ns = np.diff(ref_ns)
    min_dt_ns, max_dt_ns = cadence_bounds_ns(cfg.target_fps, cfg.max_interval_error_ratio)
    err_ratio = frame_interval_error_ratio_ns(dt_ref_ns, cfg.target_fps)
    interval_break_indices = np.where((dt_ref_ns < min_dt_ns) | (dt_ref_ns > max_dt_ns))[0]
    interval_breaks = [
        {
            "frame_from": int(i),
            "frame_to": int(i + 1),
            "dt_ms": round(float(dt_ref_ns[i]) / _NS_PER_MS, 3),
            "interval_error_ratio": round(float(err_ratio[i]), 4),
        }
        for i in interval_break_indices
    ]

    # 3. Cross-channel nearest-neighbor matching (exact integer ns tolerance comparisons).
    matched_map: dict[str, np.ndarray] = {cfg.reference_channel: ref_indices}
    sync_bad = np.zeros(n_ref, dtype=bool)
    peer_channels = [ch for ch in cfg.core_channels if ch != cfg.reference_channel]
    raw_peer_matches: dict[str, tuple[np.ndarray, np.ndarray, int, float, bool]] = {}

    for ch in peer_channels:
        is_cam = ch in cfg.camera_channels
        tol_ms = cfg.max_camera_sync_delta_ms if is_cam else cfg.max_highrate_sync_delta_ms
        tol_ns = round(tol_ms * _NS_PER_MS)
        m_idx = nearest_indices(ref_ns, streams[ch].timestamps_ns)
        abs_dt_ns = np.abs(streams[ch].timestamps_ns[m_idx] - ref_ns)
        matched_map[ch] = m_idx
        raw_peer_matches[ch] = (m_idx, abs_dt_ns, tol_ns, tol_ms, is_cam)
        sync_bad |= abs_dt_ns > tol_ns

    # Jointly resolve duplicate camera matches via globally optimal O(N) DP across all peer cameras.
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

    # Compute overlap-consistent per-group and overall sync-delta statistics.
    edges = _window_edges_ns(t_start_ns, t_end_ns, cfg.num_groups)
    peer_delta_stats: list[PeerDeltaGroupStat] = []
    for ch in peer_channels:
        _, abs_dt_ns, tol_ns, tol_ms, is_cam = raw_peer_matches[ch]
        abs_dt_ms = abs_dt_ns.astype(np.float64) / _NS_PER_MS
        ov_dt_ms = abs_dt_ms[in_overlap_ref]
        g_means: list[float | None] = []
        g_maxs: list[float | None] = []
        for g in range(cfg.num_groups):
            lo, hi = edges[g], edges[g + 1]
            g_mask = (ref_ns >= lo) & (ref_ns <= hi if g == cfg.num_groups - 1 else ref_ns < hi)
            vals = abs_dt_ms[g_mask]
            g_means.append(float(vals.mean()) if len(vals) else None)
            g_maxs.append(float(vals.max()) if len(vals) else None)
        valid_g_means = [v for v in g_means if v is not None]
        exceed_mask = abs_dt_ns > tol_ns
        peer_delta_stats.append(
            PeerDeltaGroupStat(
                channel=ch,
                is_camera=is_cam,
                tolerance_ms=tol_ms,
                group_mean_ms=g_means,
                group_max_ms=g_maxs,
                mean_of_group_means_ms=float(np.mean(valid_g_means)) if valid_g_means else None,
                overlap_p50_ms=float(np.median(ov_dt_ms)) if len(ov_dt_ms) else None,
                overlap_p95_ms=float(np.percentile(ov_dt_ms, 95)) if len(ov_dt_ms) else None,
                overlap_max_ms=float(np.max(ov_dt_ms)) if len(ov_dt_ms) else None,
                overlap_exceed_count=int(np.sum(exceed_mask & in_overlap_ref)),
                out_of_overlap_exceed_count=int(np.sum(exceed_mask & ~in_overlap_ref)),
                duplicate_match_count=dup_counts_by_ch.get(ch, 0),
            )
        )

    # 4. Raw high-rate pose anomaly screening & Euler wrap-around audit.
    bad_frames = sync_bad | dup_cam_bad
    pose_reports = [
        detect_raw_pose_jumps(episode_dir, streams[ch], cfg.raw_pose_jump_mm, cfg.raw_pose_jump_deg)
        for ch in cfg.pose_channels
    ]
    pose_jump_breaks: list[dict[str, Any]] = []
    break_after: set[int] = {int(i) for i in interval_break_indices}

    for rep in pose_reports:
        should_split = (
            cfg.split_on_head_pose_jump if rep.channel == HEAD_POSE_CHANNEL else cfg.split_on_hand_pose_jump
        )
        if not rep.jump_events:
            continue
        m_pose = matched_map[rep.channel]
        raw_jump_indices = [ev.raw_index_from for ev in rep.jump_events]
        # Raw transition j -> j+1 falls between valid aligned frames i-1 and i iff m[i-1] <= j < m[i].
        for i in range(1, n_ref):
            if bad_frames[i - 1] or bad_frames[i]:
                continue
            lo_raw, hi_raw = int(m_pose[i - 1]), int(m_pose[i])
            hit = [j for j in raw_jump_indices if lo_raw <= j < hi_raw]
            if hit:
                pose_jump_breaks.append(
                    {
                        "channel": rep.channel,
                        "frame_from": i - 1,
                        "frame_to": i,
                        "raw_jump_indices": hit,
                        "applied_split": should_split,
                    }
                )
                if should_split:
                    break_after.add(i - 1)

    # 5. Build continuous segments (never stitch across bad frames or breaks).
    kept_segments, short_segments = build_continuous_segments(
        ref_ns, bad_frames, break_after, cfg.min_segment_frames
    )
    kept_frames = sum(seg.length for seg in kept_segments)
    kept_ratio = kept_frames / n_ref

    # 6. Collect matched raw filenames for every kept segment.
    segment_matched_files: list[dict[str, list[str]]] = []
    segment_ref_timestamps: list[list[float]] = []
    for seg in kept_segments:
        sl = slice(seg.start, seg.end)
        segment_ref_timestamps.append([int(t) / _NS_PER_SEC for t in ref_ns[sl]])
        seg_files: dict[str, list[str]] = {}
        for ch in cfg.core_channels:
            fnames = streams[ch].filenames
            seg_files[ch] = [fnames[int(idx)] for idx in matched_map[ch][sl]]
        segment_matched_files.append(seg_files)

    # 7. Policy-clear episode verdict: always accumulate all independent findings (never suppress on REJECT).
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
        verdict_reasons.append(f"手部定位器在对齐区间内检出 {len(mapped_hand_breaks)} 处高频位姿突变（{action_txt}）")

    if cfg.mode == "umi_ego" and mapped_head_breaks:
        has_warn = True
        head_rep = next(r for r in pose_reports if r.channel == HEAD_POSE_CHANNEL)
        mapped_head_raw_ids = {j for b in mapped_head_breaks for j in b["raw_jump_indices"]}
        mapped_head_events = [ev for ev in head_rep.jump_events if ev.raw_index_from in mapped_head_raw_ids]
        mapped_coh = _position_jump_coherence(mapped_head_events, cfg.raw_pose_jump_mm)
        mapped_pos_cnt = sum(
            1 for ev in mapped_head_events if ev.dp_mm > cfg.raw_pose_jump_mm + _POSE_BOUNDARY_EPS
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

    return EpisodeFilterPlan(
        episode_dir=str(episode_dir),
        config=asdict(cfg),
        overlap_start_sec=t_start_ns / _NS_PER_SEC,
        overlap_end_sec=t_end_ns / _NS_PER_SEC,
        overlap_duration_s=(t_end_ns - t_start_ns) / _NS_PER_SEC,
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


__all__ = [
    "align_and_filter_episode",
    "build_continuous_segments",
    "cadence_bounds_ns",
    "compute_channel_group_stats",
    "detect_raw_pose_jumps",
    "discover_all_raw_channels",
    "frame_interval_error_ratio_ns",
    "geodesic_angle_deg",
    "load_raw_channel",
    "nearest_indices",
    "parse_timestamp_ns",
    "resolve_duplicate_camera_matches",
    "rpy_to_rotmats",
]
