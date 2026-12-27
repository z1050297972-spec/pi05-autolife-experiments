"""多传感器 N 组原始频率统计与跨通道对等同步时间差（peer delta）统计。"""

from __future__ import annotations

import numpy as np

from data_pipeline.raw_sync.models import (
    ChannelGroupStat,
    PeerDeltaGroupStat,
    RawChannelStream,
)
from data_pipeline.raw_sync.timestamp_cadence import (
    NS_PER_MS,
    NS_PER_SEC,
    window_edges_ns,
)


def compute_channel_group_stats(
    streams: dict[str, RawChannelStream],
    t_start_ns: int,
    t_end_ns: int,
    num_groups: int,
) -> list[ChannelGroupStat]:
    """将重叠窗口 ``[t_start_ns, t_end_ns]`` 均分为 ``num_groups`` 组，计算各通道原始频率统计。"""
    edges = window_edges_ns(t_start_ns, t_end_ns, num_groups)
    stats: list[ChannelGroupStat] = []
    for ch in sorted(streams.keys()):
        ts_ns = streams[ch].timestamps_ns
        in_win = ts_ns[(ts_ns >= t_start_ns) & (ts_ns <= t_end_ns)]
        dt_ms = np.diff(in_win).astype(np.float64) / NS_PER_MS
        overall_hz = (
            float((len(in_win) - 1) * NS_PER_SEC / (int(in_win[-1]) - int(in_win[0])))
            if len(in_win) >= 2
            else None
        )
        group_hz: list[float | None] = []
        for g in range(num_groups):
            lo, hi = edges[g], edges[g + 1]
            mask = (in_win >= lo) & (in_win <= hi if g == num_groups - 1 else in_win < hi)
            seg = in_win[mask]
            if len(seg) >= 2:
                group_hz.append(float((len(seg) - 1) * NS_PER_SEC / (int(seg[-1]) - int(seg[0]))))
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


def compute_peer_delta_group_stats(
    ref_ns: np.ndarray,
    in_overlap_ref: np.ndarray,
    peer_channels: list[str],
    raw_peer_matches: dict[str, tuple[np.ndarray, np.ndarray, int, float, bool]],
    dup_counts_by_ch: dict[str, int],
    t_start_ns: int,
    t_end_ns: int,
    num_groups: int,
) -> list[PeerDeltaGroupStat]:
    """统计各对等通道在重叠窗口内与边缘的 ``|t_peer - t_ref|`` 分组均值、分位数及超限计数。"""
    edges = window_edges_ns(t_start_ns, t_end_ns, num_groups)
    peer_delta_stats: list[PeerDeltaGroupStat] = []
    for ch in peer_channels:
        _, abs_dt_ns, tol_ns, tol_ms, is_cam = raw_peer_matches[ch]
        abs_dt_ms = abs_dt_ns.astype(np.float64) / NS_PER_MS
        ov_dt_ms = abs_dt_ms[in_overlap_ref]
        g_means: list[float | None] = []
        g_maxs: list[float | None] = []
        for g in range(num_groups):
            lo, hi = edges[g], edges[g + 1]
            g_mask = (ref_ns >= lo) & (ref_ns <= hi if g == num_groups - 1 else ref_ns < hi)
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
    return peer_delta_stats


__all__ = [
    "compute_channel_group_stats",
    "compute_peer_delta_group_stats",
]
