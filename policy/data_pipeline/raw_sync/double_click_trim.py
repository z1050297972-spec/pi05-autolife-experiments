"""Pika 双爪尾部双击停止/退出脉冲检测与截止时间戳定位。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from data_pipeline.raw_sync.timestamp_cadence import NS_PER_SEC


@dataclass(frozen=True)
class DoubleClickTrimConfig:
    """Pika 双爪尾部双击控制脉冲检测参数（避免把结束操作录进动作轨迹）。"""

    enabled: bool = True
    tail_search_s: float = 8.5
    close_thresh_m: float = 0.020
    open_thresh_m: float = 0.025
    entry_open_floor_m: float = 0.060
    min_reopen_prominence_m: float = 0.012
    max_first_pulse_s: float = 0.70
    max_second_pulse_s: float = 0.75
    max_inter_click_gap_s: float = 0.60
    max_second_pulse_end_lag_s: float = 0.65
    max_right_sync_end_lag_s: float = 2.60
    retry_idle_floor_m: float = 0.050
    clamp_floor_m: float = 0.045
    regrasp_drop_m: float = 0.015
    regrasp_ceil_m: float = 0.075
    max_post_click_grasp_hold_s: float = 0.50
    onset_open_floor_m: float = 0.080
    onset_drop_tol_m: float = 0.003
    safety_margin_s: float = 0.05


@dataclass(frozen=True)
class DoubleClickTrimResult:
    detected: bool
    cutoff_ts_ns: int | None
    trimmed_duration_s: float
    pulses: list[dict[str, Any]]
    reason: str
    trigger_side: str = "none"


DEFAULT_DOUBLE_CLICK_TRIM_CONFIG = DoubleClickTrimConfig()


def _has_post_click_regrasp_or_clamp(
    timestamps_ns: np.ndarray,
    distances_m: np.ndarray,
    *,
    clamp_floor_m: float,
    regrasp_drop_m: float,
    regrasp_ceil_m: float,
    max_hold_s: float,
) -> bool:
    if len(timestamps_ns) < 2:
        return False
    in_clamp = False
    clamp_start_ns = 0
    in_regrasp = False
    regrasp_start_ns = 0
    running_peak = float(distances_m[0])
    for i, raw_val in enumerate(distances_m):
        val = float(raw_val)
        ts = int(timestamps_ns[i])
        if val > running_peak:
            running_peak = val
        if val < clamp_floor_m:
            if not in_clamp:
                in_clamp = True
                clamp_start_ns = ts
            elif (ts - clamp_start_ns) / NS_PER_SEC > max_hold_s:
                return True
        else:
            in_clamp = False

        if running_peak >= clamp_floor_m and val <= running_peak - regrasp_drop_m and val < regrasp_ceil_m:
            if not in_regrasp:
                in_regrasp = True
                regrasp_start_ns = ts
            elif (ts - regrasp_start_ns) / NS_PER_SEC > max_hold_s:
                return True
        else:
            in_regrasp = False
    return False


def _detect_single_side_double_click(
    timestamps_ns: np.ndarray,
    distances_m: np.ndarray,
    cfg: DoubleClickTrimConfig,
    *,
    side: str,
    max_end_lag_s: float,
) -> DoubleClickTrimResult:
    if not cfg.enabled:
        return DoubleClickTrimResult(False, None, 0.0, [], "trim disabled", "none")
    if len(timestamps_ns) < 10 or len(timestamps_ns) != len(distances_m):
        return DoubleClickTrimResult(False, None, 0.0, [], "stream too short", "none")

    t_end_ns = int(timestamps_ns[-1])
    win_start_ns = t_end_ns - round(cfg.tail_search_s * NS_PER_SEC)
    tail_idx = np.where(timestamps_ns >= win_start_ns)[0]
    if len(tail_idx) < 8:
        return DoubleClickTrimResult(False, None, 0.0, [], "insufficient tail samples", "none")

    t_tail = timestamps_ns[tail_idx]
    d_tail = np.asarray(distances_m[tail_idx], dtype=np.float64)

    below = d_tail < cfg.open_thresh_m
    raw_dips: list[tuple[int, int, float]] = []
    in_dip = False
    dip_start = 0
    for i, flag in enumerate(below):
        if flag and not in_dip:
            in_dip = True
            dip_start = i
        elif not flag and in_dip:
            in_dip = False
            raw_dips.append((dip_start, i - 1, float(np.min(d_tail[dip_start:i]))))
    if in_dip:
        raw_dips.append((dip_start, len(d_tail) - 1, float(np.min(d_tail[dip_start:]))))

    deep_dips = [dip for dip in raw_dips if dip[2] <= cfg.close_thresh_m]
    if len(deep_dips) < 2:
        return DoubleClickTrimResult(False, None, 0.0, [], "no tail double-click pattern", "none")

    def _pulse_dict(dip: tuple[int, int, float]) -> dict[str, Any]:
        s_i, e_i, min_m = dip
        return {
            "side": side,
            "t_start_rel_end_s": round((int(t_tail[s_i]) - t_end_ns) / NS_PER_SEC, 4),
            "t_end_rel_end_s": round((int(t_tail[e_i]) - t_end_ns) / NS_PER_SEC, 4),
            "min_mm": round(min_m * 1000.0, 2),
        }

    valid_pairs: list[int] = []
    last_reject = "no tail double-click pattern"
    last_pair_pulses = [_pulse_dict(deep_dips[-2]), _pulse_dict(deep_dips[-1])]
    for k in range(len(deep_dips) - 1):
        p1_s, p1_e, p1_min = deep_dips[k]
        p2_s, p2_e, p2_min = deep_dips[k + 1]
        p1_dur = (int(t_tail[p1_e]) - int(t_tail[p1_s])) / NS_PER_SEC
        p2_dur = (int(t_tail[p2_e]) - int(t_tail[p2_s])) / NS_PER_SEC
        gap_s = (int(t_tail[p2_s]) - int(t_tail[p1_e])) / NS_PER_SEC
        peak_between = float(np.max(d_tail[p1_e : p2_s + 1])) if p2_s > p1_e else 0.0
        prominence = peak_between - max(p1_min, p2_min)
        if p1_dur > cfg.max_first_pulse_s:
            last_reject = f"pulse1 too long ({p1_dur:.2f}s)"
            continue
        if p2_dur > cfg.max_second_pulse_s:
            last_reject = f"pulse2 too long ({p2_dur:.2f}s)"
            continue
        if gap_s > cfg.max_inter_click_gap_s or peak_between < cfg.open_thresh_m or prominence < cfg.min_reopen_prominence_m:
            last_reject = f"inter-click gap invalid ({gap_s:.2f}s)"
            continue
        valid_pairs.append(k)

    if not valid_pairs:
        return DoubleClickTrimResult(False, None, 0.0, last_pair_pulses, last_reject, "none")

    terminal_k = valid_pairs[-1]
    term_p2_e = deep_dips[terminal_k + 1][1]
    term_pulses = [_pulse_dict(deep_dips[terminal_k]), _pulse_dict(deep_dips[terminal_k + 1])]
    end_lag_s = (t_end_ns - int(t_tail[term_p2_e])) / NS_PER_SEC
    if end_lag_s > max_end_lag_s:
        return DoubleClickTrimResult(False, None, 0.0, term_pulses, f"pulse2 too far from episode end ({end_lag_s:.2f}s)", "none")
    if term_p2_e + 1 < len(d_tail) and _has_post_click_regrasp_or_clamp(
        t_tail[term_p2_e + 1 :],
        d_tail[term_p2_e + 1 :],
        clamp_floor_m=cfg.clamp_floor_m,
        regrasp_drop_m=cfg.regrasp_drop_m,
        regrasp_ceil_m=cfg.regrasp_ceil_m,
        max_hold_s=cfg.max_post_click_grasp_hold_s,
    ):
        return DoubleClickTrimResult(False, None, 0.0, term_pulses, "sustained grasp hold after double-click", "none")

    chained_pairs = [terminal_k]
    cur_k = terminal_k
    for prev_k in reversed(valid_pairs[:-1]):
        if prev_k + 1 == cur_k:
            chained_pairs.append(prev_k)
            cur_k = prev_k
            continue
        prev_p2_e = deep_dips[prev_k + 1][1]
        cur_p1_s = deep_dips[cur_k][0]
        mid_t = t_tail[prev_p2_e + 1 : cur_p1_s]
        mid_d = d_tail[prev_p2_e + 1 : cur_p1_s]
        if _has_post_click_regrasp_or_clamp(
            mid_t,
            mid_d,
            clamp_floor_m=cfg.clamp_floor_m,
            regrasp_drop_m=cfg.regrasp_drop_m,
            regrasp_ceil_m=cfg.regrasp_ceil_m,
            max_hold_s=cfg.max_post_click_grasp_hold_s,
        ):
            break
        if len(mid_d) >= 5 and float(np.median(mid_d)) < cfg.retry_idle_floor_m:
            break
        chained_pairs.append(prev_k)
        cur_k = prev_k

    chained_dip_ids = sorted({idx for k in chained_pairs for idx in (k, k + 1)})
    pulses_info = [_pulse_dict(deep_dips[idx]) for idx in chained_dip_ids]
    anchor_p1_s, _, p1_min = deep_dips[chained_dip_ids[0]]
    _, _, p2_min = deep_dips[chained_dip_ids[1]]

    raw_p1_s = int(tail_idx[anchor_p1_s])
    lookback_lo = max(0, raw_p1_s - 25)
    if raw_p1_s > lookback_lo and float(np.max(distances_m[lookback_lo:raw_p1_s])) >= cfg.entry_open_floor_m:
        global_p1_s = raw_p1_s
        while global_p1_s > lookback_lo and float(distances_m[global_p1_s - 1]) < cfg.entry_open_floor_m:
            global_p1_s -= 1
    else:
        global_p1_s = raw_p1_s

    pre_window_lo = max(0, global_p1_s - 60)
    pre_baseline = (
        float(np.percentile(distances_m[pre_window_lo:global_p1_s], 90))
        if global_p1_s > pre_window_lo
        else float(distances_m[global_p1_s])
    )
    onset_level = min(pre_baseline - cfg.onset_drop_tol_m, max(cfg.onset_open_floor_m, pre_baseline - 0.008))

    onset_idx = global_p1_s
    while onset_idx > pre_window_lo and float(distances_m[onset_idx - 1]) < onset_level:
        onset_idx -= 1
    while onset_idx > pre_window_lo and float(distances_m[onset_idx]) < pre_baseline - cfg.onset_drop_tol_m:
        onset_idx -= 1

    cutoff_ns = max(int(timestamps_ns[0]), int(timestamps_ns[onset_idx]) - round(cfg.safety_margin_s * NS_PER_SEC))
    trimmed_s = (t_end_ns - cutoff_ns) / NS_PER_SEC
    retry_note = f" (chained {len(pulses_info)} pulses)" if len(pulses_info) > 2 else ""
    return DoubleClickTrimResult(
        detected=True,
        cutoff_ts_ns=cutoff_ns,
        trimmed_duration_s=round(trimmed_s, 4),
        pulses=pulses_info,
        reason=f"detected {side} double-click{retry_note} ({p1_min*1000:.1f}mm / {p2_min*1000:.1f}mm); trimmed last {trimmed_s:.2f}s",
        trigger_side=side,
    )


def detect_bimanual_double_click_cutoff_ns(
    left_timestamps_ns: np.ndarray,
    left_distances_m: np.ndarray,
    right_timestamps_ns: np.ndarray,
    right_distances_m: np.ndarray,
    cfg: DoubleClickTrimConfig = DEFAULT_DOUBLE_CLICK_TRIM_CONFIG,
) -> DoubleClickTrimResult:
    """检测左右爪尾部的双击停止/同步退出脉冲，返回最早截止纳秒时间戳。"""
    if not cfg.enabled:
        return DoubleClickTrimResult(False, None, 0.0, [], "trim disabled", "none")
    left_res = _detect_single_side_double_click(
        left_timestamps_ns, left_distances_m, cfg, side="left", max_end_lag_s=cfg.max_second_pulse_end_lag_s
    )
    right_res = _detect_single_side_double_click(
        right_timestamps_ns, right_distances_m, cfg, side="right", max_end_lag_s=cfg.max_right_sync_end_lag_s
    )
    if left_res.detected and right_res.detected:
        assert left_res.cutoff_ts_ns is not None and right_res.cutoff_ts_ns is not None
        cutoff_ns = min(left_res.cutoff_ts_ns, right_res.cutoff_ts_ns)
        t_end_ns = max(int(left_timestamps_ns[-1]), int(right_timestamps_ns[-1]))
        trimmed_s = round((t_end_ns - cutoff_ns) / NS_PER_SEC, 4)
        combined = sorted(left_res.pulses + right_res.pulses, key=lambda p: float(p.get("t_start_rel_end_s", 0.0)))
        order = "right+left" if right_res.cutoff_ts_ns < left_res.cutoff_ts_ns else "left+right"
        return DoubleClickTrimResult(
            detected=True,
            cutoff_ts_ns=cutoff_ns,
            trimmed_duration_s=trimmed_s,
            pulses=combined,
            reason=f"detected bimanual ({order}) double-click ({len(combined)} pulses); trimmed last {trimmed_s:.2f}s",
            trigger_side="both",
        )
    return left_res if left_res.detected else (right_res if right_res.detected else left_res)


__all__ = [
    "DEFAULT_DOUBLE_CLICK_TRIM_CONFIG",
    "DoubleClickTrimConfig",
    "DoubleClickTrimResult",
    "detect_bimanual_double_click_cutoff_ns",
]
