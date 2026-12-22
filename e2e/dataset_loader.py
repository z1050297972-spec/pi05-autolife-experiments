"""数据加载、跨源同源对齐、严格 LeRobot v3.0 Parquet 核验、离线合成轨迹与相机帧解码。

PyArrow / PyAV / OpenCV 按需延迟导入，保持纯 NumPy 核心零重型顶层依赖。
"""

from __future__ import annotations

import importlib.util
import json
import math
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from common.contract import (
    ACTION_20D_NAMES,
    EXPECTED_ACTION_CHUNK_REPRESENTATION,
    EXPECTED_ACTION_SEMANTICS,
    EXPECTED_PARQUET_ACTION_STORAGE,
    EXPECTED_ROTATION_6D_ORDER,
    EXPECTED_STATE_FORMAT_BY_MODE,
    STATE_20D_NAMES,
)
from common.geometry import axis_angle_to_rotmat, invert_se3, make_se3
from common.paths import PIKA_EXPORTER
from e2e.kinematics import DEFAULT_NECK_DEG
from e2e.validation import is_bool_like, req_strict_int
from stage_3 import action_delta as s3
from stage_4 import encoding as s4_enc
from stage_4 import state_camera as s4

DEFAULT_RAW_EPISODE = Path("/home/shawn/pika_datasets/bottle_transfer_3camera_1/episode3")
DEFAULT_LEROBOT_DATASET = Path("/home/shawn/pika_datasets/bottle_transfer_3camera_1_lerobot_pi05")
DEFAULT_PIKA_EXPORTER = PIKA_EXPORTER
DEFAULT_CHUNK_SIZE: int = 50
DEFAULT_K_EXEC: int = 10
DATASET_NATIVE_FPS: float = 30.0
DEFAULT_PIKA_MAX_OPEN_MM: float = 96.7

__all__ = [
    "DATASET_NATIVE_FPS",
    "DEFAULT_CHUNK_SIZE",
    "DEFAULT_K_EXEC",
    "DEFAULT_LEROBOT_DATASET",
    "DEFAULT_PIKA_EXPORTER",
    "DEFAULT_PIKA_MAX_OPEN_MM",
    "DEFAULT_RAW_EPISODE",
    "build_synthetic_e2e_episode",
    "decode_lerobot_camera_frames",
    "load_lerobot_episode_strict",
    "load_pika_exporter_module",
    "load_raw_episode_aligned_to_exporter",
]


def load_pika_exporter_module(exporter_path: Path) -> Any:
    """动态加载 ``pika_to_lerobot_pi05.py`` 导出器模块（加载后清理 ``sys.modules`` 临时名）。"""
    ep = Path(exporter_path).resolve()
    if not ep.is_file():
        raise FileNotFoundError(f"pika_to_lerobot_pi05 exporter not found: {ep}")
    mod_name = "_e2e_pika_exporter"
    spec = importlib.util.spec_from_file_location(mod_name, ep)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to load exporter module from {ep}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    try:
        spec.loader.exec_module(mod)
    finally:
        sys.modules.pop(mod_name, None)
    return mod


def load_raw_episode_aligned_to_exporter(
    raw_episode_dir: Path,
    *,
    handeye_yaml: Path,
    exporter_path: Path = DEFAULT_PIKA_EXPORTER,
) -> dict[str, Any]:
    """按导出器完全一致的同步/裁切逻辑读取原始 episode，用于跨源身份核验与未处理 UMI+Ego 曲线。"""
    ep_dir = Path(raw_episode_dir).resolve()
    he_path = Path(handeye_yaml).resolve()
    if not ep_dir.is_dir():
        raise FileNotFoundError(f"raw_episode_dir not found: {ep_dir}")
    if not he_path.is_file():
        raise FileNotFoundError(f"handeye_yaml not found: {he_path}")

    mod = load_pika_exporter_module(exporter_path)
    plan = mod.align_trim_and_segment_episode(ep_dir, mod.Stage1Config(mode="umi_ego"), mod.DoubleClickTrimConfig())
    kept = plan.get("kept_segments") or []
    if not kept:
        raise ValueError(f"No kept segments produced from raw episode {ep_dir}")
    seg = kept[0]

    T_W_pika_l = [mod.load_pose_json_se3(ep_dir / "localization/pose/pika_l" / fn) for fn in seg.matched_files["localization/pose/pika_l"]]
    T_W_pika_r = [mod.load_pose_json_se3(ep_dir / "localization/pose/pika_r" / fn) for fn in seg.matched_files["localization/pose/pika_r"]]
    T_W_head = [mod.load_pose_json_se3(ep_dir / "localization/pose/pika_h" / fn) for fn in seg.matched_files["localization/pose/pika_h"]]
    gl_m = [float(mod.load_gripper_json_distance_m(ep_dir / "gripper/encoder/pika_l" / fn)) for fn in seg.matched_files["gripper/encoder/pika_l"]]
    gr_m = [float(mod.load_gripper_json_distance_m(ep_dir / "gripper/encoder/pika_r" / fn)) for fn in seg.matched_files["gripper/encoder/pika_r"]]
    T_head_C = s4.load_ego_extrinsics_se3(he_path)

    recomp_states, recomp_actions, _ = mod.compute_pi05_segment_state_action(
        T_W_pika_l, T_W_pika_r, gl_m, gr_m, mode="umi_ego", T_W_head=T_W_head, T_head_from_C=T_head_C
    )
    return {
        "n_frames": len(T_W_pika_l),
        "T_W_pika_left": T_W_pika_l,
        "T_W_pika_right": T_W_pika_r,
        "T_W_head": T_W_head,
        "T_head_C": T_head_C,
        "raw_gripper_mm_left": np.asarray(gl_m, dtype=np.float64) * 1000.0,
        "raw_gripper_mm_right": np.asarray(gr_m, dtype=np.float64) * 1000.0,
        "recomputed_states_f32": np.asarray(recomp_states, dtype=np.float64),
        "recomputed_actions_f32": np.asarray(recomp_actions, dtype=np.float64),
    }


def load_lerobot_episode_strict(
    dataset_dir: Path,
    *,
    episode_index: int = 0,
) -> dict[str, Any]:
    """严格校验 meta/info.json、meta/autolife_deploy_meta.json 与 Parquet 整数连续索引并加载指定 episode。"""
    import pyarrow as pa
    import pyarrow.parquet as pq

    ep_idx = req_strict_int(episode_index, "episode_index", min_val=0)
    ds = Path(dataset_dir).resolve()
    info_path = ds / "meta/info.json"
    deploy_path = ds / "meta/autolife_deploy_meta.json"
    data_dir = ds / "data"
    for lbl, p in (("info.json", info_path), ("autolife_deploy_meta.json", deploy_path)):
        if not p.is_file():
            raise FileNotFoundError(f"LeRobot {lbl} not found: {p}")
    parquet_files = sorted(data_dir.rglob("*.parquet")) if data_dir.is_dir() else []
    if not parquet_files:
        raise FileNotFoundError(f"No Parquet files found under {data_dir}")

    info = json.loads(info_path.read_text(encoding="utf-8"))
    deploy = json.loads(deploy_path.read_text(encoding="utf-8"))
    if not isinstance(info, dict) or not isinstance(deploy, dict):
        raise ValueError("LeRobot manifest files must be JSON objects.")

    mismatches: list[str] = []
    expected_deploy = {
        "action_semantics": EXPECTED_ACTION_SEMANTICS,
        "action_chunk_representation": EXPECTED_ACTION_CHUNK_REPRESENTATION,
        "parquet_action_storage": EXPECTED_PARQUET_ACTION_STORAGE,
        "expected_state_format": EXPECTED_STATE_FORMAT_BY_MODE["umi_ego"],
        "rotation_6d_order": EXPECTED_ROTATION_6D_ORDER,
        "state_dim": len(STATE_20D_NAMES),
        "action_dim": len(ACTION_20D_NAMES),
    }
    for k, exp in expected_deploy.items():
        actual = deploy.get(k)
        if is_bool_like(actual) or actual != exp:
            mismatches.append(f"deploy.{k}={actual!r} != {exp!r}")

    feats = info.get("features")
    if not isinstance(feats, dict):
        mismatches.append("info.features missing or not dict")
    else:
        for fk, expected_dim in (("observation.state", len(STATE_20D_NAMES)), ("action", len(ACTION_20D_NAMES))):
            fobj = feats.get(fk)
            if not isinstance(fobj, dict):
                mismatches.append(f"info.features[{fk!r}] missing")
                continue
            if fobj.get("dtype") != "float32" or fobj.get("shape") != [expected_dim]:
                mismatches.append(f"info.features[{fk!r}] dtype/shape={fobj.get('dtype')}/{fobj.get('shape')}")

    tables = [pq.read_table(pf) for pf in parquet_files]
    tbl = tables[0] if len(tables) == 1 else pa.concat_tables(tables)
    for req_col in ("episode_index", "frame_index", "index", "observation.state", "action"):
        if req_col not in tbl.column_names:
            raise ValueError(f"Parquet missing required column {req_col!r}")

    for col_name in ("episode_index", "frame_index", "index"):
        col = tbl[col_name]
        if not pa.types.is_integer(col.type):
            raise ValueError(f"Parquet column {col_name!r} must be integer, got {col.type}")
        if col.null_count > 0:
            raise ValueError(f"Parquet column {col_name!r} contains {col.null_count} nulls.")

    # 强制提升至 int64 再比较，彻底杜绝 uint8 255->0 回绕漏检
    ep_ids = tbl["episode_index"].to_numpy(zero_copy_only=False).astype(np.int64)
    fr_ids = tbl["frame_index"].to_numpy(zero_copy_only=False).astype(np.int64)
    gl_ids = tbl["index"].to_numpy(zero_copy_only=False).astype(np.int64)
    n_total = len(ep_ids)
    if n_total < 2:
        raise ValueError(f"Parquet has too few rows: {n_total}")
    if not np.array_equal(gl_ids, np.arange(n_total, dtype=np.int64)):
        mismatches.append("Parquet global index column is not contiguous 0..N-1")

    seen_eps: list[int] = []
    idx_cursor = 0
    while idx_cursor < n_total:
        cur_ep = int(ep_ids[idx_cursor])
        end_cursor = idx_cursor + 1
        while end_cursor < n_total and int(ep_ids[end_cursor]) == cur_ep:
            end_cursor += 1
        ep_len = end_cursor - idx_cursor
        if cur_ep in seen_eps:
            mismatches.append(f"Interleaved episode_index={cur_ep} detected")
        elif not seen_eps and cur_ep != 0:
            mismatches.append(f"First episode_index={cur_ep} != 0")
        elif seen_eps and cur_ep != seen_eps[-1] + 1:
            mismatches.append(f"Out-of-order episode_index sequence: {seen_eps[-1]} -> {cur_ep}")
        if ep_len < 2:
            mismatches.append(f"Episode {cur_ep} has fewer than 2 frames ({ep_len})")
        seen_eps.append(cur_ep)
        if not np.array_equal(fr_ids[idx_cursor:end_cursor], np.arange(ep_len, dtype=np.int64)):
            mismatches.append(f"Non-contiguous frame_index in episode {cur_ep}")
        idx_cursor = end_cursor

    # 强制核对 info.json 中 total_frames / total_episodes 与 Parquet 实际完全一致
    for mk, actual_v in (("total_frames", n_total), ("total_episodes", len(seen_eps))):
        if mk in info:
            mv = info[mk]
            if is_bool_like(mv) or not isinstance(mv, int) or mv != actual_v:
                mismatches.append(f"info.{mk}={mv!r} != actual {actual_v}")
        else:
            mismatches.append(f"info.{mk} missing")

    if ep_idx not in seen_eps:
        raise ValueError(f"Requested episode_index={ep_idx} not present in dataset (found {seen_eps}).")

    mask = ep_ids == ep_idx
    global_indices = gl_ids[mask].copy()
    states = np.asarray(tbl["observation.state"].to_pylist(), dtype=np.float64)[mask]
    actions = np.asarray(tbl["action"].to_pylist(), dtype=np.float64)[mask]
    if states.shape[0] < 2:
        raise ValueError(f"Selected episode {ep_idx} has fewer than 2 frames ({states.shape[0]}).")
    if not (np.all(np.isfinite(states)) and np.all(np.isfinite(actions))):
        raise ValueError("Parquet states or actions contain NaN/Inf.")
    if states.shape[1] != 20 or actions.shape[1] != 20:
        raise ValueError(f"Unexpected state/action shapes: {states.shape}, {actions.shape}")

    return {
        "dataset_dir": str(ds),
        "episode_index": ep_idx,
        "n_frames": int(states.shape[0]),
        "global_indices": global_indices,
        "states": states,
        "actions": actions,
        "fps": float(info.get("fps", deploy.get("control_hz", DATASET_NATIVE_FPS))),
        "chunk_size": int(deploy.get("chunk_size", DEFAULT_CHUNK_SIZE)),
        "recommended_k_exec": int(deploy.get("recommended_bringup_k_exec", DEFAULT_K_EXEC)),
        "manifest_mismatches": mismatches,
        "info": info,
        "deploy_meta": deploy,
    }


def build_synthetic_e2e_episode(
    *,
    urdf_path: Path,
    neck_deg: Sequence[float] = DEFAULT_NECK_DEG,
    extra_joints_deg: Mapping[str, float] | None = None,
    reference: str = "pad_bbox_center",
    n_frames: int = 80,
) -> dict[str, Any]:
    """构造物理可达、零外部数据依赖的离线合成 20D 双臂轨迹（含合成未处理世界系 W 位姿）。"""
    nf = req_strict_int(n_frames, "synthetic_frames", min_val=2)
    T_BC = s4.compute_autolife_head_camera_pose(
        urdf_path, neck_deg=neck_deg, extra_joints_deg=extra_joints_deg or None
    )
    T_CB = invert_se3(T_BC)

    # 构造一个独立任意偏航/偏移的合成 SteamVR 世界系 W_syn，用于模拟真实未处理 Pika 世界坐标差异
    T_Wsyn_B = make_se3(
        axis_angle_to_rotmat(np.array([0.0, 0.0, 1.0]), math.radians(38.0)),
        np.array([-0.15, 0.25, -1.10], dtype=np.float64),
    )

    T_B_El_list: list[np.ndarray] = []
    T_B_Er_list: list[np.ndarray] = []
    T_W_pika_l: list[np.ndarray] = []
    T_W_pika_r: list[np.ndarray] = []
    g_l_list: list[float] = []
    g_r_list: list[float] = []
    for k in range(nf):
        t_s = float(k) / DATASET_NATIVE_FPS
        ph = 1.2 * t_s
        u = float(k) / max(1, nf - 1)
        p_l = np.array([0.52 + 0.04 * math.sin(ph), 0.22 - 0.04 * math.sin(0.5 * ph), 1.18 + 0.025 * math.sin(ph)])
        p_r = np.array([0.48 + 0.04 * math.cos(ph), -0.22 + 0.04 * math.sin(0.5 * ph), 1.16 + 0.025 * math.sin(ph)])
        R_el = axis_angle_to_rotmat(np.array([0.0, 0.0, 1.0]), math.radians(-10.0 + 8.0 * math.sin(ph)))
        R_er = axis_angle_to_rotmat(np.array([0.0, 0.0, 1.0]), math.radians(10.0 - 8.0 * math.sin(ph)))
        T_l = make_se3(R_el, p_l)
        T_r = make_se3(R_er, p_r)
        T_B_El_list.append(T_l)
        T_B_Er_list.append(T_r)
        T_W_pika_l.append(T_Wsyn_B @ T_l)
        T_W_pika_r.append(T_Wsyn_B @ T_r)
        g_l_list.append(float(0.85 - 0.25 * math.sin(math.pi * u)))
        g_r_list.append(float(0.55 + 0.35 * math.sin(math.pi * u)))

    states = np.empty((nf, 20), dtype=np.float64)
    actions = np.empty((nf, 20), dtype=np.float64)
    for k in range(nf):
        states[k] = s4_enc._pack_state_20d_from_se3(T_CB @ T_B_El_list[k], g_l_list[k], T_CB @ T_B_Er_list[k], g_r_list[k])
    for k in range(nf - 1):
        dT_l = s3.compute_local_delta_se3(T_B_El_list[k], T_B_El_list[k + 1])
        dT_r = s3.compute_local_delta_se3(T_B_Er_list[k], T_B_Er_list[k + 1])
        actions[k] = s3.pack_bimanual_action_20d(dT_l, g_l_list[k + 1], dT_r, g_r_list[k + 1])
    actions[-1] = s3.pack_bimanual_action_20d(np.eye(4), g_l_list[-1], np.eye(4), g_r_list[-1])

    return {
        "dataset_dir": "offline_synthetic",
        "episode_index": 0,
        "n_frames": nf,
        "global_indices": np.arange(nf, dtype=np.int64),
        "states": states,
        "actions": actions,
        "fps": DATASET_NATIVE_FPS,
        "chunk_size": DEFAULT_CHUNK_SIZE,
        "recommended_k_exec": DEFAULT_K_EXEC,
        "manifest_mismatches": [],
        "reference": reference,
        "raw_aligned": {
            "n_frames": nf,
            "T_W_pika_left": T_W_pika_l,
            "T_W_pika_right": T_W_pika_r,
            "raw_gripper_mm_left": np.asarray(g_l_list, dtype=np.float64) * DEFAULT_PIKA_MAX_OPEN_MM,
            "raw_gripper_mm_right": np.asarray(g_r_list, dtype=np.float64) * DEFAULT_PIKA_MAX_OPEN_MM,
        },
    }


def decode_lerobot_camera_frames(
    dataset_dir: Path,
    cam_key: str,
    target_global_indices: Sequence[int],
    *,
    resize_wh: tuple[int, int] | None = None,
) -> dict[int, np.ndarray]:
    """按全局帧号从 LeRobot v3.0 AV1 视频解码指定相机帧（BGR24）。"""
    import av
    import cv2

    video_path = Path(dataset_dir) / f"videos/observation.images.{cam_key}/chunk-000/file-000.mp4"
    if not video_path.is_file():
        return {}
    wanted = {int(i) for i in target_global_indices}
    if not wanted:
        return {}
    max_idx = max(wanted)
    out: dict[int, np.ndarray] = {}
    with av.open(str(video_path)) as container:
        for idx, frame in enumerate(container.decode(video=0)):
            if idx in wanted:
                img_bgr = frame.to_ndarray(format="bgr24")
                if resize_wh is not None and (img_bgr.shape[1], img_bgr.shape[0]) != resize_wh:
                    img_bgr = cv2.resize(img_bgr, resize_wh, interpolation=cv2.INTER_AREA)
                out[idx] = img_bgr
                if len(out) == len(wanted):
                    break
            if idx >= max_idx:
                break
    return out
