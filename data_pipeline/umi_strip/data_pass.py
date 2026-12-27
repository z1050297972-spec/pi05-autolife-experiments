"""数据层剥离：改写 ``data/*.parquet`` 状态列（头摄系 → 双爪相对系）与双腕视频零重编码传输。"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa

from data_pipeline.umi_strip.chunk_stats import compute_exact_vector_stats
from data_pipeline.umi_strip.parquet_io import (
    WRIST_CAM_KEYS,
    VideoMode,
    copy_or_link_file,
    read_int_column,
    read_parquet_table,
    read_vector_column,
    write_parquet_atomic,
)
from data_pipeline.umi_strip.source_discovery import UmiEgoSource
from policy_contract import (
    CANONICAL_INTER_HAND_STATE_FORMAT,
    IDENTITY_POSE9D_F32,
    transform_state_umi_ego_to_umi,
)
from se3_math import rot6d_col_major_to_rotmat_batch

_EpisodePart = tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]


def _validate_inter_hand_passthrough(state_in: np.ndarray, pf: Path) -> np.ndarray:
    """校验已是 ``canonical_inter_hand_e_star_20d`` 的状态并零损耗透传（避免二次浮点舍入）。"""
    s = np.asarray(state_in, dtype=np.float32)
    if s.ndim != 2 or s.shape[1] != 20 or s.shape[0] == 0:
        raise ValueError(f"Expected non-empty (N, 20) states in {pf}, got shape={s.shape}")
    if not np.all(np.isfinite(s)):
        raise ValueError(f"Non-finite values in observation.state of {pf}")
    if float(np.max(np.abs(s[:, 0:9] - IDENTITY_POSE9D_F32[None, :]))) > 0.0:
        raise ValueError(f"Inter-hand source left pose [0:9] is not exact I_4 in {pf}")
    rot6d_col_major_to_rotmat_batch(s[:, 13:19])
    return s


@dataclass(frozen=True)
class StrippedEpisodes:
    """数据 Parquet 改写汇总结果。"""

    episodes_data: list[tuple[int, np.ndarray, np.ndarray]]
    index_ranges: dict[int, tuple[int, int, int]]
    state_stats: dict[int, dict[str, list[Any]]]
    total_rows: int


@dataclass
class _EpisodeOrderGuard:
    """跨文件跟踪物理行序：``episode_index`` 必须从 0 开始、单调递增、连续且不交错。"""

    last_ep_seen: int = -1
    finished_eps: set[int] = field(default_factory=set)

    def check(self, ep_idx_col: np.ndarray, pf: Path) -> None:
        if int(ep_idx_col.shape[0]) == 0:
            return
        ep_changes = np.flatnonzero(np.diff(ep_idx_col) != 0) + 1
        run_starts = np.concatenate(([0], ep_changes))
        for rs in run_starts:
            ep_i = int(ep_idx_col[rs])
            if ep_i < self.last_ep_seen or ep_i in self.finished_eps:
                raise ValueError(
                    f"Non-monotonic or interleaved episode_index={ep_i} in {pf} "
                    f"(previous={self.last_ep_seen})."
                )
            if self.last_ep_seen != -1 and ep_i != self.last_ep_seen:
                if ep_i != self.last_ep_seen + 1:
                    raise ValueError(
                        f"Episode index gap in {pf}: jumped from {self.last_ep_seen} to {ep_i}."
                    )
                self.finished_eps.add(self.last_ep_seen)
            elif self.last_ep_seen == -1 and ep_i != 0:
                raise ValueError(f"First episode_index in {pf} must be 0, got {ep_i}.")
            self.last_ep_seen = ep_i


def _replace_state_column(tbl: pa.Table, state_new: np.ndarray) -> pa.Table:
    """按源 schema 精确重建 ``observation.state`` 列（保留 FixedSizeList 子字段可空性）。"""
    state_idx = tbl.column_names.index("observation.state")
    state_field = tbl.schema.field(state_idx)
    flat_values = pa.array(state_new.reshape(-1), type=pa.float32())
    if pa.types.is_fixed_size_list(state_field.type):
        new_state_arr = pa.FixedSizeListArray.from_arrays(flat_values, type=state_field.type)
    else:
        new_state_arr = pa.array(state_new.tolist(), type=state_field.type)
    return tbl.set_column(state_idx, state_field, new_state_arr)


def _transform_data_parquets(
    source: UmiEgoSource, staging_dir: Path
) -> tuple[dict[int, list[_EpisodePart]], int]:
    """逐文件改写状态列并原子写入暂存目录，返回按 episode 分组的片段与总行数。"""
    per_ep_parts: dict[int, list[_EpisodePart]] = {}
    total_rows = 0
    order_guard = _EpisodeOrderGuard()

    for pf in source.data_parquets:
        tbl = read_parquet_table(pf)
        if "observation.state" not in tbl.column_names or "action" not in tbl.column_names:
            raise ValueError(f"Data parquet {pf} missing observation.state or action.")

        state_in = read_vector_column(tbl, "observation.state")
        action_in = read_vector_column(tbl, "action")
        ep_idx_col = read_int_column(tbl, "episode_index")
        frame_idx_col = read_int_column(tbl, "frame_index")
        global_idx_col = read_int_column(tbl, "index")

        if not np.all(np.isfinite(action_in)):
            raise ValueError(f"Non-finite values in action column of {pf}")

        n_pf = int(state_in.shape[0])
        expected_pf_gidx = np.arange(total_rows, total_rows + n_pf, dtype=np.int64)
        if not np.array_equal(global_idx_col, expected_pf_gidx):
            raise ValueError(
                f"Data parquet {pf} global 'index' is not physically contiguous "
                f"{total_rows}..{total_rows + n_pf - 1}."
            )
        order_guard.check(ep_idx_col, pf)

        if source.state_format == CANONICAL_INTER_HAND_STATE_FORMAT:
            state_new = _validate_inter_hand_passthrough(state_in, pf)
        else:
            state_new = transform_state_umi_ego_to_umi(state_in)
        total_rows += n_pf

        for ep_val in np.unique(ep_idx_col):
            ep_i = int(ep_val)
            mask = ep_idx_col == ep_i
            per_ep_parts.setdefault(ep_i, []).append(
                (frame_idx_col[mask], global_idx_col[mask], state_new[mask], action_in[mask])
            )

        out_pf = staging_dir / pf.relative_to(source.root)
        write_parquet_atomic(_replace_state_column(tbl, state_new), out_pf)

    return per_ep_parts, total_rows


def _assemble_episode(ep_i: int, parts: list[_EpisodePart]) -> tuple[np.ndarray, np.ndarray, int]:
    """拼接并按 frame_index 排序一条 episode，校验 frame / 全局 index 连续。"""
    f_idx = np.concatenate([p[0] for p in parts])
    g_idx = np.concatenate([p[1] for p in parts])
    st_ep = np.concatenate([p[2] for p in parts], axis=0)
    ac_ep = np.concatenate([p[3] for p in parts], axis=0)

    order = np.argsort(f_idx, kind="stable")
    f_idx, g_idx, st_ep, ac_ep = f_idx[order], g_idx[order], st_ep[order], ac_ep[order]

    L = int(st_ep.shape[0])
    if not np.array_equal(f_idx, np.arange(L, dtype=np.int64)):
        raise ValueError(f"Episode {ep_i} frame_index is not contiguous 0..{L-1}.")
    g0 = int(g_idx[0])
    if not np.array_equal(g_idx, np.arange(g0, g0 + L, dtype=np.int64)):
        raise ValueError(f"Episode {ep_i} global index is not contiguous.")
    return st_ep, ac_ep, g0


def rewrite_data_parquets(source: UmiEgoSource, staging_dir: Path) -> StrippedEpisodes:
    """改写全部数据 Parquet 至 ``staging_dir``，返回逐 episode 数组、索引区间与状态统计量。"""
    per_ep_parts, total_rows = _transform_data_parquets(source, staging_dir)
    if total_rows != source.expected_total_frames:
        raise ValueError(
            f"Data parquet row count ({total_rows}) != info.json total_frames ({source.expected_total_frames})"
        )
    if len(per_ep_parts) != source.expected_total_episodes:
        raise ValueError(
            f"Unique episodes in data ({len(per_ep_parts)}) != info.json total_episodes ({source.expected_total_episodes})"
        )

    episodes_data: list[tuple[int, np.ndarray, np.ndarray]] = []
    index_ranges: dict[int, tuple[int, int, int]] = {}
    state_stats: dict[int, dict[str, list[Any]]] = {}
    for ep_i in sorted(per_ep_parts.keys()):
        st_ep, ac_ep, g0 = _assemble_episode(ep_i, per_ep_parts[ep_i])
        L = int(st_ep.shape[0])
        episodes_data.append((ep_i, st_ep, ac_ep))
        index_ranges[ep_i] = (g0, g0 + L, L)
        state_stats[ep_i] = compute_exact_vector_stats(st_ep, lock_identity_left_pose=True)

    return StrippedEpisodes(
        episodes_data=episodes_data,
        index_ranges=index_ranges,
        state_stats=state_stats,
        total_rows=total_rows,
    )


def copy_wrist_videos(src: Path, staging_dir: Path, *, video_mode: VideoMode) -> list[str]:
    """仅复制或硬链接两路腕摄视频（严格排除 ``base_0_rgb``），返回相对 POSIX 路径列表。"""
    copied: list[str] = []
    for cam_key in WRIST_CAM_KEYS:
        for vf in sorted((src / "videos" / cam_key).rglob("*.mp4")):
            rel = vf.relative_to(src)
            copy_or_link_file(vf, staging_dir / rel, video_mode=video_mode)
            copied.append(rel.as_posix())
    return copied


__all__ = [
    "StrippedEpisodes",
    "copy_wrist_videos",
    "rewrite_data_parquets",
]
