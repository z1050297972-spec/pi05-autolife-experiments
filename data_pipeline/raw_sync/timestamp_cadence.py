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


__all__ = [
    "NS_PER_MS",
    "NS_PER_SEC",
    "cadence_bounds_ns",
    "detect_cadence_breaks",
    "frame_interval_error_ratio_ns",
    "nearest_indices",
    "parse_timestamp_ns",
    "window_edges_ns",
]
