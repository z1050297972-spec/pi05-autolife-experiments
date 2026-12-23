"""原始 Pika 采集通道自动发现、文件时间戳扫描与流加载。"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np

from data_pipeline.raw_sync.models import RawChannelStream
from data_pipeline.raw_sync.timestamp_cadence import parse_timestamp_ns

IGNORED_FILENAMES = frozenset({"sync.txt", "config.json"})


def load_raw_channel(episode_dir: Path, channel: str) -> RawChannelStream:
    """读取单个传感器目录并按精确纳秒时间戳严格升序组装 ``RawChannelStream``。"""
    ch_dir = episode_dir / channel
    if not ch_dir.is_dir():
        raise FileNotFoundError(f"Sensor directory not found: {ch_dir}")

    items: list[tuple[int, str]] = []
    for entry in ch_dir.iterdir():
        if not entry.is_file() or entry.name in IGNORED_FILENAMES:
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
    """发现包含数字时间戳文件的全部可读传感器子目录，同时汇总不可读目录告警。"""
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
            if name in IGNORED_FILENAMES:
                continue
            try:
                parse_timestamp_ns(Path(name).stem)
                channels.append(str(sub.relative_to(episode_dir)))
                break
            except ValueError:
                continue
    return sorted(channels), warnings


def load_episode_streams(
    episode_dir: Path,
    core_channels: tuple[str, ...],
) -> tuple[dict[str, RawChannelStream], list[str]]:
    """加载必选核心通道，并容错扫描其余可选通道用于诊断统计（可选通道异常不中断流程）。"""
    streams: dict[str, RawChannelStream] = {
        ch: load_raw_channel(episode_dir, ch) for ch in core_channels
    }
    discovered_channels, optional_warnings = discover_all_raw_channels(episode_dir)
    for ch in discovered_channels:
        if ch in streams:
            continue
        try:
            streams[ch] = load_raw_channel(episode_dir, ch)
        except (ValueError, OSError) as exc:
            optional_warnings.append(f"跳过可选通道 {ch}: {exc}")
    return streams, optional_warnings


__all__ = [
    "IGNORED_FILENAMES",
    "discover_all_raw_channels",
    "load_episode_streams",
    "load_raw_channel",
]
