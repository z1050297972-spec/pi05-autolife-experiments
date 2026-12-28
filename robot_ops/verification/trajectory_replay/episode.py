"""LeRobot v3 的轨迹目录与逐路视频时间定位。"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import ExitStack, closing
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq
from data_pipeline.table_poses import load_verified_table_report
from data_pipeline.umi_strip.parquet_io import read_json, sorted_chunk_parquets
from policy_contract import (
    EXPECTED_CAMERA_FEATURE_MAP_BY_MODE,
    compose_step_deltas_to_chunk_anchored,
    validate_canonical_20d_deploy,
)
from se3_math import as_finite_float, as_finite_int

from verification.e2e_sim.dataset_episode_loader import load_lerobot_episode_strict


@dataclass
class Episode:
    root: Path
    index: int
    source: str
    states: np.ndarray
    actions: np.ndarray
    fps: float
    deploy: dict[str, Any]
    row: dict[str, Any]
    camera_offsets: dict[str, int]
    max_open_m: float
    origin_from_left_mm: float | None

    def action_chunks(self, steps: int) -> list[np.ndarray]:
        # 最后一行保持末帧。只将实际转移换算为安全执行器需要的块内累计增量。
        moves = self.actions[:-1]
        return [
            compose_step_deltas_to_chunk_anchored(moves[i:i+steps], max_open_m=self.max_open_m)
            for i in range(0, len(moves), steps)
        ]


def list_episodes(dataset: Path) -> list[dict[str, Any]]:
    root = dataset.expanduser().resolve()
    info = read_json(root / "meta/info.json")
    if info.get("codebase_version") != "v3.0":
        raise ValueError("请选择已导出的 LeRobot v3.0 数据集根目录。")
    rows = []
    for path in sorted_chunk_parquets(root / "meta/episodes"):
        rows.extend(pq.read_table(path, columns=["episode_index", "length"]).to_pylist())
    if not rows or len(rows) != info.get("total_episodes"):
        raise ValueError(f"轨迹数不一致：episodes 表有 {len(rows)} 条，info 声明 {info.get('total_episodes')} 条。")
    if any(as_finite_int(r["episode_index"], "episode_index", min_val=0) != i for i,r in enumerate(rows)):
        raise ValueError("episode_index 必须从 0 开始连续且无重复。")
    frames = sum(as_finite_int(r["length"], "length", min_val=2) for r in rows)
    if frames != info.get("total_frames"):
        raise ValueError("轨迹表与数据集声明的总帧数不一致。")
    names = root / "meta/episode_list.txt"
    labels = names.read_text(encoding="utf-8").splitlines() if names.is_file() else []
    for i, row in enumerate(rows):
        row["source"] = labels[i] if len(labels) == len(rows) else ""
    return rows


def load_episode(root: Path, index: int, *, with_video: bool = True) -> Episode:
    root = root.expanduser().resolve()
    index = as_finite_int(index, "episode", min_val=0)
    ep = load_lerobot_episode_strict(root, episode_index=index)
    if ep["manifest_mismatches"]:
        raise ValueError("；".join(ep["manifest_mismatches"]))
    deploy = ep["deploy_meta"]
    max_open = validate_canonical_20d_deploy(deploy)
    fps = as_finite_float(ep["info"].get("fps", ep["fps"]), "fps")
    if fps <= 0:
        raise ValueError("录制帧率 fps 必须大于 0。")
    cameras = ()
    if with_video and (root / "videos").is_dir():
        expected = EXPECTED_CAMERA_FEATURE_MAP_BY_MODE[deploy["mode"]]
        if deploy.get("camera_feature_map") != expected:
            raise ValueError("录制相机通道与数据集模式不匹配。")
        cameras = tuple(expected.values())
    columns = ["episode_index", "length", "dataset_from_index", "dataset_to_index"]
    columns.extend(f"videos/{key}/{field}" for key in cameras
                   for field in ("chunk_index", "file_index", "from_timestamp", "to_timestamp"))
    rows = []
    for path in sorted_chunk_parquets(root / "meta/episodes"):
        rows.extend(pq.read_table(path, columns=columns, filters=[("episode_index", "<=", index)]).to_pylist())
    selected = [r for r in rows if r["episode_index"] == index]
    if len(selected) != 1:
        raise ValueError(f"找不到唯一的 episode {index} 信息。")
    row = selected[0]
    indices = ep["global_indices"]
    if (row["length"] != len(indices) or row["dataset_from_index"] != indices[0]
            or row["dataset_to_index"] != indices[-1] + 1):
        raise ValueError("轨迹元数据的帧范围与实际数据不一致。")
    report = load_verified_table_report(root / "meta")
    segment = next(s for item in report["episodes"] for s in item["exported_segments"]
                   if s["export_episode_index"] == index)
    offsets = {}
    for key in cameras:
        shard = (f"videos/{key}/chunk_index", f"videos/{key}/file_index")
        offsets[key] = sum(r["length"] for r in rows
                           if r["episode_index"] < index and all(r[k] == row[k] for k in shard))
    episode = Episode(root, index, segment.get("source_episode", "来源未记录"), ep["states"], ep["actions"], fps,
                      deploy, row, offsets, max_open, report["table_calibration"].get("origin_from_left_mm"))
    for key in cameras:
        _camera_clip(episode, key)
    return episode


def _camera_clip(ep: Episode, key: str) -> tuple[Path, float]:
    prefix = f"videos/{key}"
    chunk = as_finite_int(ep.row[f"{prefix}/chunk_index"], "video_chunk", min_val=0)
    file = as_finite_int(ep.row[f"{prefix}/file_index"], "video_file", min_val=0)
    start = as_finite_float(ep.row[f"{prefix}/from_timestamp"], "from_timestamp", min_val=0)
    end = as_finite_float(ep.row[f"{prefix}/to_timestamp"], "to_timestamp", min_val=0)
    if (abs(start * ep.fps - ep.camera_offsets[key]) >= 0.5
            or abs((end - start) * ep.fps - len(ep.states)) >= 0.5):
        raise ValueError(f"{key} 的视频时间段与第 {ep.index} 条轨迹不匹配。")
    return ep.root / prefix / f"chunk-{chunk:03d}" / f"file-{file:03d}.mp4", start


def _camera_frames(ep: Episode, key: str) -> Iterator[np.ndarray]:
    import av

    path, start = _camera_clip(ep, key)
    with av.open(str(path)) as decoder:
        video = decoder.streams.video[0]
        # 各路独立分片，时间戳相对于该视频文件而非整个数据集。
        decoder.seek(int(start / video.time_base), stream=video, backward=True)
        wanted = 0
        for frame in decoder.decode(video):
            if frame.pts is None:
                raise ValueError(f"{path} 缺少视频帧时间戳。")
            offset = (float(frame.pts * video.time_base) - start) * ep.fps
            if offset < -0.5:
                continue
            if abs(offset - wanted) >= 0.5:
                raise ValueError(f"{key} 的第 {wanted} 帧缺失或错位。")
            yield frame.to_ndarray(format="bgr24")
            wanted += 1
            if wanted == len(ep.states):
                return
    raise ValueError(f"{key} 在第 {wanted} 帧提前结束。")


def video_frames(ep: Episode) -> Iterator[dict[str, np.ndarray]]:
    with ExitStack() as stack:
        streams = {key: stack.enter_context(closing(_camera_frames(ep, key))) for key in ep.camera_offsets}
        for _ in range(len(ep.states)):
            yield {c: next(reader) for c, reader in streams.items()}
