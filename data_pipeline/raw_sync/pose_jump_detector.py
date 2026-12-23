"""基于 ``se3_math.rotation_matrix.geodesic_angle_deg_batch`` 的高频 SO(3) 位姿跳变与冻结检测。"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from data_pipeline.raw_sync.models import (
    HEAD_POSE_CHANNEL,
    PoseChannelReport,
    PoseJumpEvent,
    RawChannelStream,
)
from data_pipeline.raw_sync.timestamp_cadence import NS_PER_MS, NS_PER_SEC
from se3_math.rotation_matrix import geodesic_angle_deg_batch

# 吸收精确阈值边界（如 5.0 mm / 2.0 deg）处的 float64 减法与反三角舍入噪声
POSE_BOUNDARY_EPS = 1e-9


def geodesic_angle_deg(rot_a: np.ndarray, rot_b: np.ndarray) -> np.ndarray:
    """兼容关键字参数 ``(rot_a, rot_b)`` 的批量 SO(3) 测地角（度）。"""
    return geodesic_angle_deg_batch(rot_a, rot_b)


def rpy_to_rotmats(rpy: np.ndarray) -> np.ndarray:
    """批量将 ``(N, 3)`` 欧拉角 ``[roll, pitch, yaw]``（弧度，外旋 XYZ / 内旋 ZYX）转为 ``(N, 3, 3)`` SO(3)。"""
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


def position_jump_coherence(events: list[PoseJumpEvent], jump_mm: float) -> float | None:
    """计算超过 ``jump_mm`` 的位置跳变向量与平均跳变方向的余弦相似度中位数（锯齿拉回诊断）。"""
    pos_vecs = np.array(
        [ev.dxyz_mm for ev in events if ev.dp_mm > jump_mm + POSE_BOUNDARY_EPS],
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


def detect_pose_freeze_runs(
    dp_mm: np.ndarray,
    drot_deg: np.ndarray,
    *,
    max_dp_mm: float = 1e-3,
    max_drot_deg: float = 1e-3,
    min_run_steps: int = 10,
) -> list[tuple[int, int]]:
    """检出相邻帧位移与转角同时冻结（近零变化）的连续区间 ``[(start_idx, end_idx_excl), ...]``。"""
    if min_run_steps < 1:
        raise ValueError(f"min_run_steps must be >= 1, got {min_run_steps}")
    frozen = (dp_mm <= max_dp_mm + POSE_BOUNDARY_EPS) & (drot_deg <= max_drot_deg + POSE_BOUNDARY_EPS)
    runs: list[tuple[int, int]] = []
    start: int | None = None
    for idx, is_frozen in enumerate(frozen):
        if is_frozen and start is None:
            start = idx
        elif not is_frozen and start is not None:
            if idx - start >= min_run_steps:
                runs.append((start, idx + 1))
            start = None
    if start is not None and len(frozen) - start >= min_run_steps:
        runs.append((start, len(frozen) + 1))
    return runs


def detect_raw_pose_jumps(
    episode_dir: Path,
    stream: RawChannelStream,
    jump_mm: float,
    jump_deg: float,
) -> PoseChannelReport:
    """在原始高频位姿流上使用 SO(3) 测地角筛查突跳，并统计欧拉角 ±180° 翻折（仅诊断）。"""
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
    dt_ms = np.diff(stream.timestamps_ns).astype(np.float64) / NS_PER_MS

    # 仅诊断统计：证明为何不能对原始欧拉角差分做门限过滤
    euler_wrap_count = int(np.sum(np.degrees(np.abs(np.diff(rpy, axis=0))).max(axis=1) > 180.0))

    jump_indices = np.where(
        (dp_mm > jump_mm + POSE_BOUNDARY_EPS) | (drot_deg > jump_deg + POSE_BOUNDARY_EPS)
    )[0]
    events = [
        PoseJumpEvent(
            raw_index_from=int(idx),
            raw_index_to=int(idx + 1),
            t_from_sec=float(stream.timestamps_ns[idx]) / NS_PER_SEC,
            t_to_sec=float(stream.timestamps_ns[idx + 1]) / NS_PER_SEC,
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
        direction_coherence_median=position_jump_coherence(events, jump_mm),
    )


def map_pose_jumps_to_aligned_frames(
    pose_reports: list[PoseChannelReport],
    matched_map: dict[str, np.ndarray],
    bad_frames: np.ndarray,
    *,
    split_on_hand_pose_jump: bool,
    split_on_head_pose_jump: bool,
) -> tuple[list[dict[str, Any]], set[int]]:
    """将原始高频位姿跳变映射到对齐后的参考相邻帧 ``(i-1 -> i)``，返回跳变记录与需切段的索引集合。"""
    n_ref = len(bad_frames)
    pose_jump_breaks: list[dict[str, Any]] = []
    break_after: set[int] = set()

    for rep in pose_reports:
        should_split = (
            split_on_head_pose_jump if rep.channel == HEAD_POSE_CHANNEL else split_on_hand_pose_jump
        )
        if not rep.jump_events:
            continue
        m_pose = matched_map[rep.channel]
        raw_jump_indices = [ev.raw_index_from for ev in rep.jump_events]
        # 原始跳变 j -> j+1 落在有效对齐帧 i-1 与 i 之间当且仅当 m[i-1] <= j < m[i]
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
    return pose_jump_breaks, break_after


__all__ = [
    "POSE_BOUNDARY_EPS",
    "detect_pose_freeze_runs",
    "detect_raw_pose_jumps",
    "geodesic_angle_deg",
    "geodesic_angle_deg_batch",
    "map_pose_jumps_to_aligned_frames",
    "position_jump_coherence",
    "rpy_to_rotmats",
]
