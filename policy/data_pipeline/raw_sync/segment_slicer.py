"""有效帧掩码连续切段、最短片段过滤与尾部静态裁剪。"""

from __future__ import annotations

import numpy as np

from data_pipeline.raw_sync.models import SegmentSlice
from data_pipeline.raw_sync.timestamp_cadence import NS_PER_SEC
from se3_math import as_finite_float, as_finite_int, as_float_array


def build_continuous_segments(
    ref_ns: np.ndarray,
    bad_frames: np.ndarray,
    break_after: set[int],
    min_segment_frames: int,
) -> tuple[list[SegmentSlice], list[SegmentSlice]]:
    """按坏帧掩码与断点集合切分连续片段（绝不跨坏帧或断点硬拼），并按最短帧数分离保留/过短片段。"""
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
            t_start_sec=t_a / NS_PER_SEC,
            t_end_sec=t_b / NS_PER_SEC,
            duration_s=(t_b - t_a) / NS_PER_SEC,
        )
        if seg.length >= min_segment_frames:
            kept.append(seg)
        else:
            short.append(seg)
    return kept, short


def trim_static_tail(
    ref_ns: np.ndarray,
    segment: SegmentSlice,
    step_motion: np.ndarray,
    *,
    min_motion_threshold: float,
    min_segment_frames: int = 2,
    keep_tail_frames: int = 0,
) -> SegmentSlice | None:
    """裁去片段尾部低于 ``min_motion_threshold`` 的连续静态帧；若裁剪后不足最短长度则返回 ``None``。"""
    expected_steps = segment.length - 1
    motion = as_float_array(step_motion, (expected_steps,), "step_motion")
    thresh = as_finite_float(min_motion_threshold, "min_motion_threshold", min_val=0.0)
    min_frames = as_finite_int(min_segment_frames, "min_segment_frames", min_val=1)
    tail_buf = as_finite_int(keep_tail_frames, "keep_tail_frames", min_val=0)

    active_steps = np.flatnonzero(motion > thresh)
    if len(active_steps) == 0:
        return None
    new_len = min(segment.length, int(active_steps[-1]) + 2 + tail_buf)
    if new_len < min_frames:
        return None

    new_end = segment.start + new_len
    t_a = int(ref_ns[segment.start])
    t_b = int(ref_ns[new_end - 1])
    return SegmentSlice(
        start=segment.start,
        end=new_end,
        length=new_len,
        t_start_sec=t_a / NS_PER_SEC,
        t_end_sec=t_b / NS_PER_SEC,
        duration_s=(t_b - t_a) / NS_PER_SEC,
    )


__all__ = [
    "build_continuous_segments",
    "trim_static_tail",
]
