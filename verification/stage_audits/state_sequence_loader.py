"""Stage 4 原始录制头摄对齐序列加载与离线合成双臂序列构造。"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from data_pipeline.raw_sync import NS_PER_MS, NS_PER_SEC, nearest_indices, parse_timestamp_ns
from relative_pose import (
    DEFAULT_PIKA_MAX_OPEN_M,
    normalize_gripper_01,
    pika_pose_to_canonical,
)
from rigid_body.pika_extrinsics import get_pika_canonical_transform, load_camera_intrinsics
from se3_math import make_validated_se3 as make_se3, rpy_to_rotmat, validate_se3
from verification.stage_audits.se3_arc_audit import _load_pose_json_se3


def _load_raw_episode_with_head(
    episode_dir: Path,
    *,
    T_pika_l_E: np.ndarray | None = None,
    T_pika_r_E: np.ndarray | None = None,
    max_open_m: float = DEFAULT_PIKA_MAX_OPEN_M,
) -> dict[str, Any]:
    """按头摄 30Hz 精确纳秒时间轴加载原始录制目录的头/左/右位姿、夹爪开度及头摄 RGB 路径与内参。"""
    ep_dir = Path(episode_dir).resolve()
    if not ep_dir.is_dir():
        raise FileNotFoundError(f"Raw episode directory not found: {ep_dir}")

    def _load_ts_files(rel: str, ext: str) -> list[tuple[int, Path]]:
        items: list[tuple[int, Path]] = []
        for p in sorted((ep_dir / rel).glob(f"*{ext}")):
            try:
                items.append((parse_timestamp_ns(p.stem), p))
            except ValueError:
                continue
        items.sort(key=lambda item: item[0])
        return items

    cam_h = _load_ts_files("camera/color/pikaDepthCamera_h", ".jpg")
    ph = _load_ts_files("localization/pose/pika_h", ".json")
    pl = _load_ts_files("localization/pose/pika_l", ".json")
    pr = _load_ts_files("localization/pose/pika_r", ".json")
    gl = _load_ts_files("gripper/encoder/pika_l", ".json")
    gr = _load_ts_files("gripper/encoder/pika_r", ".json")
    if min(len(cam_h), len(ph), len(pl), len(pr), len(gl), len(gr)) < 10:
        raise ValueError(f"Incomplete raw episode channels in {ep_dir}.")

    intr = load_camera_intrinsics(ep_dir / "camera/color/pikaDepthCamera_h/config.json")

    def _nearest_paths(stream: list[tuple[int, Path]], ref_ns: np.ndarray) -> tuple[list[Path], np.ndarray]:
        st_ns = np.array([x[0] for x in stream], dtype=np.int64)
        pick = nearest_indices(ref_ns, st_ns)
        dt_ms = np.abs(st_ns[pick] - ref_ns).astype(np.float64) / float(NS_PER_MS)
        return [stream[int(i)][1] for i in pick], dt_ms

    ref_ns = np.array([x[0] for x in cam_h], dtype=np.int64)
    ref_ts = ref_ns.astype(np.float64) / float(NS_PER_SEC)
    cam_paths = [x[1] for x in cam_h]
    ph_paths, ph_dt_ms = _nearest_paths(ph, ref_ns)
    pl_paths, pl_dt_ms = _nearest_paths(pl, ref_ns)
    pr_paths, pr_dt_ms = _nearest_paths(pr, ref_ns)
    gl_paths, gl_dt_ms = _nearest_paths(gl, ref_ns)
    gr_paths, gr_dt_ms = _nearest_paths(gr, ref_ns)
    hand_dt_ms = np.maximum(pl_dt_ms, pr_dt_ms)
    sync_diagnostics = {
        "max_head_sync_dt_ms": round(float(np.max(ph_dt_ms)), 3),
        "p95_head_sync_dt_ms": round(float(np.quantile(ph_dt_ms, 0.95)), 3),
        "head_stale_frames_over_10ms": int(np.sum(ph_dt_ms > 10.0)),
        "max_hand_sync_dt_ms": round(float(np.max(hand_dt_ms)), 3),
        "p95_hand_sync_dt_ms": round(float(np.quantile(hand_dt_ms, 0.95)), 3),
        "hand_stale_frames_over_10ms": int(np.sum(hand_dt_ms > 10.0)),
        "max_gripper_sync_dt_ms": round(float(np.max(np.maximum(gl_dt_ms, gr_dt_ms))), 3),
        "note": (
            "Raw head-camera timeline includes boundary/tail frames that pika_to_lerobot_pi05.py trims "
            "(double-click stop trim + Stage 1 10 ms high-rate sync/cadence gate, yielding 728/749 frames on episode3)."
        ),
    }

    T_pl_E = get_pika_canonical_transform("left") if T_pika_l_E is None else validate_se3(T_pika_l_E)
    T_pr_E = get_pika_canonical_transform("right") if T_pika_r_E is None else validate_se3(T_pika_r_E)

    T_W_head = [_load_pose_json_se3(p) for p in ph_paths]
    T_W_El = [pika_pose_to_canonical(_load_pose_json_se3(p), "left", T_pika_E=T_pl_E) for p in pl_paths]
    T_W_Er = [pika_pose_to_canonical(_load_pose_json_se3(p), "right", T_pika_E=T_pr_E) for p in pr_paths]
    g_l = [
        normalize_gripper_01(json.loads(p.read_text(encoding="utf-8"))["distance"], max_open_m=max_open_m)
        for p in gl_paths
    ]
    g_r = [
        normalize_gripper_01(json.loads(p.read_text(encoding="utf-8"))["distance"], max_open_m=max_open_m)
        for p in gr_paths
    ]
    return {
        "episode_dir": str(ep_dir),
        "n_frames": len(cam_h),
        "timestamps_s": ref_ts,
        "head_image_paths": cam_paths,
        "intrinsics": intr,
        "head_sync_dt_ms": ph_dt_ms,
        "sync_diagnostics": sync_diagnostics,
        "T_W_head": T_W_head,
        "T_W_El": T_W_El,
        "T_W_Er": T_W_Er,
        "g_l_01": g_l,
        "g_r_01": g_r,
    }


def _build_synthetic_pika_sequence(n_frames: int = 120) -> dict[str, Any]:
    """构造离线纯合成的双臂 + 头盔相机序列（仅用于显式 ``--offline-synthetic`` 模式）。"""
    ts = np.linspace(0.0, 4.0, n_frames)
    R_head_C = np.array(
        [
            [0.0, 0.7071067811865476, 0.7071067811865476],
            [-1.0, 0.0, 0.0],
            [0.0, -0.7071067811865476, 0.7071067811865476],
        ],
        dtype=np.float64,
    )
    T_head_C = make_se3(R_head_C, [0.08, 0.0, -0.02])

    T_W_head: list[np.ndarray] = []
    T_W_El: list[np.ndarray] = []
    T_W_Er: list[np.ndarray] = []
    g_l: list[float] = []
    g_r: list[float] = []
    for t in ts:
        R_h = rpy_to_rotmat(0.05 * math.sin(t), 0.08 * math.cos(t), 0.12 * math.sin(0.5 * t))
        T_Wh = make_se3(R_h, [0.05 * math.sin(t), 0.03 * math.cos(t), 1.50])
        T_WC = T_Wh @ T_head_C
        p_c_l = np.array([-0.14 + 0.06 * math.sin(t), 0.06 + 0.04 * math.cos(t), 0.52 + 0.06 * math.sin(1.5 * t)])
        p_c_r = np.array([0.14 - 0.06 * math.cos(t), 0.09 + 0.04 * math.sin(t), 0.49 + 0.05 * math.cos(1.5 * t)])
        R_c_l = rpy_to_rotmat(0.2 * math.sin(t), 0.3 * math.cos(t), 0.4 * math.sin(0.7 * t))
        R_c_r = rpy_to_rotmat(-0.2 * math.cos(t), 0.25 * math.sin(t), -0.35 * math.cos(0.7 * t))
        T_W_head.append(T_Wh)
        T_W_El.append(validate_se3(T_WC @ make_se3(R_c_l, p_c_l)))
        T_W_Er.append(validate_se3(T_WC @ make_se3(R_c_r, p_c_r)))
        g_l.append(0.5 + 0.35 * math.sin(t))
        g_r.append(0.5 - 0.35 * math.cos(t))

    K = np.array([[393.5, 0.0, 320.0], [0.0, 392.5, 240.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    D = np.zeros(5, dtype=np.float64)
    return {
        "n_frames": n_frames,
        "T_head_C": T_head_C,
        "T_W_head": T_W_head,
        "T_W_El": T_W_El,
        "T_W_Er": T_W_Er,
        "g_l_01": g_l,
        "g_r_01": g_r,
        "intrinsics": {"K": K, "D": D, "width": 640, "height": 480, "distortion_model": "plumb_bob"},
    }


__all__ = [
    "_build_synthetic_pika_sequence",
    "_load_raw_episode_with_head",
]
