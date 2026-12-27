"""精确 int64 纳秒时间戳解析、有理数帧率步长边界与最近邻时间匹配。"""

from __future__ import annotations

from decimal import Decimal, InvalidOperation
from fractions import Fraction
import math
from typing import Any

import numpy as np

NS_PER_SEC = 1_000_000_000
NS_PER_MS = 1_000_000
_DECIMAL_NS_SCALE = Decimal(NS_PER_SEC)
_INT64_MIN = -(1 << 63)
_INT64_MAX = (1 << 63) - 1


def parse_timestamp_ns(stem: str) -> int:
    """将十进制秒级时间戳字符串解析为精确 int64 纳秒整数。"""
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
    """用精确有理数计算 ``|dt - 1/fps| / (1/fps) <= ratio`` 的闭区间整数纳秒边界 ``[min_dt_ns, max_dt_ns]``。"""
    fps_q = Fraction(str(target_fps))
    ratio_q = Fraction(str(max_interval_error_ratio))
    scale_q = Fraction(NS_PER_SEC)
    min_dt_ns = math.ceil(scale_q * (1 - ratio_q) / fps_q)
    max_dt_ns = math.floor(scale_q * (1 + ratio_q) / fps_q)
    return min_dt_ns, max_dt_ns


def frame_interval_error_ratio_ns(dt_ns: np.ndarray, target_fps: float) -> np.ndarray:
    """由整数纳秒间隔计算 ``|dt - 1/fps| / (1/fps)``，用于诊断展示。"""
    expected_ns = NS_PER_SEC / target_fps
    return np.abs(dt_ns.astype(np.float64) - expected_ns) / expected_ns


def nearest_indices(ref_ns: np.ndarray, target_ns: np.ndarray) -> np.ndarray:
    """在严格递增的 ``target_ns`` 中为 ``ref_ns`` 每个时间戳寻找最近索引（等距时选更早帧）。"""
    if len(target_ns) == 0:
        raise ValueError("target_ns must not be empty")
    right = np.searchsorted(target_ns, ref_ns, side="left")
    left = np.clip(right - 1, 0, len(target_ns) - 1)
    right = np.clip(right, 0, len(target_ns) - 1)
    dl = np.abs(ref_ns - target_ns[left])
    dr = np.abs(target_ns[right] - ref_ns)
    return np.where(dr < dl, right, left)


def window_edges_ns(t_start_ns: int, t_end_ns: int, num_groups: int) -> list[int]:
    """将 ``[t_start_ns, t_end_ns]`` 均分为 ``num_groups`` 个整数纳秒子窗口边界。"""
    span = t_end_ns - t_start_ns
    return [t_start_ns + (span * g) // num_groups for g in range(num_groups)] + [t_end_ns]


def detect_cadence_breaks(
    ref_ns: np.ndarray,
    target_fps: float,
    max_interval_error_ratio: float,
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    """在参考时间轴上按精确有理数步长边界检出帧间隔断点，返回 ``(断点索引数组, 断点诊断列表)``。"""
    dt_ref_ns = np.diff(ref_ns)
    min_dt_ns, max_dt_ns = cadence_bounds_ns(target_fps, max_interval_error_ratio)
    err_ratio = frame_interval_error_ratio_ns(dt_ref_ns, target_fps)
    break_indices = np.where((dt_ref_ns < min_dt_ns) | (dt_ref_ns > max_dt_ns))[0]
    breaks = [
        {
            "frame_from": int(i),
            "frame_to": int(i + 1),
            "dt_ms": round(float(dt_ref_ns[i]) / NS_PER_MS, 3),
            "interval_error_ratio": round(float(err_ratio[i]), 4),
        }
        for i in break_indices
    ]
    return break_indices, breaks


def build_causal_zoh_grid(
    ref_ns: np.ndarray,
    target_fps: float,
    max_interval_error_ratio: float,
) -> tuple[np.ndarray, set[int], list[dict[str, Any]]]:
    """在参考时间轴上对孤立单帧丢帧（2T 间隔）插中点桥接，其余越界处记为断点。"""
    min_dt_ns, max_dt_ns = cadence_bounds_ns(target_fps, max_interval_error_ratio)
    fps_q = Fraction(str(target_fps))
    ratio_q = Fraction(str(max_interval_error_ratio))
    scale_q = Fraction(NS_PER_SEC)
    bridge_min_ns = math.ceil(scale_q * (2 - ratio_q) / fps_q)
    bridge_max_ns = math.floor(scale_q * (2 + ratio_q) / fps_q)

    grid_list: list[int] = []
    break_after: set[int] = set()
    breaks: list[dict[str, Any]] = []
    prev_bridged = False
    n_ref = len(ref_ns)
    expected_ns = NS_PER_SEC / target_fps

    for i in range(n_ref):
        grid_list.append(int(ref_ns[i]))
        if i + 1 < n_ref:
            dt = int(ref_ns[i + 1]) - int(ref_ns[i])
            if min_dt_ns <= dt <= max_dt_ns:
                prev_bridged = False
            elif bridge_min_ns <= dt <= bridge_max_ns and not prev_bridged:
                grid_list.append((int(ref_ns[i]) + int(ref_ns[i + 1])) // 2)
                prev_bridged = True
            else:
                idx = len(grid_list) - 1
                break_after.add(idx)
                breaks.append(
                    {
                        "frame_from": idx,
                        "frame_to": idx + 1,
                        "dt_ms": round(dt / NS_PER_MS, 3),
                        "interval_error_ratio": round(abs(dt - expected_ns) / expected_ns, 4),
                    }
                )
                prev_bridged = False
    return np.asarray(grid_list, dtype=np.int64), break_after, breaks


def match_camera_causal_zoh(
    grid_ns: np.ndarray,
    cam_ts_ns: np.ndarray,
    max_cam_age_ns: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """对单路相机执行严格因果 ZOH 匹配（``t_cam <= t_grid``，仅允许孤立单帧保持）。"""
    idx = np.searchsorted(cam_ts_ns, grid_ns, side="right") - 1
    valid = idx >= 0
    clamped = np.maximum(idx, 0).astype(np.int64)
    age_ns = np.where(valid, grid_ns - cam_ts_ns[clamped], _INT64_MAX)

    n = len(grid_ns)
    ch_bad = np.zeros(n, dtype=bool)
    held_mask = np.zeros(n, dtype=bool)
    run_len = 0
    prev_idx = -2
    prev_run_was_held = False
    for k in range(n):
        if (not valid[k]) or int(age_ns[k]) > max_cam_age_ns:
            ch_bad[k] = True
            run_len = 0
            prev_idx = -2
            prev_run_was_held = False
            continue
        cur_idx = int(clamped[k])
        if cur_idx == prev_idx:
            run_len += 1
            if run_len > 2 or prev_run_was_held:
                ch_bad[k] = True
            else:
                held_mask[k] = True
        else:
            prev_run_was_held = run_len == 2
            run_len = 1
            prev_idx = cur_idx
    return clamped, ch_bad, held_mask, age_ns


__all__ = [
    "NS_PER_MS",
    "NS_PER_SEC",
    "build_causal_zoh_grid",
    "cadence_bounds_ns",
    "detect_cadence_breaks",
    "frame_interval_error_ratio_ns",
    "match_camera_causal_zoh",
    "nearest_indices",
    "parse_timestamp_ns",
    "window_edges_ns",
]
