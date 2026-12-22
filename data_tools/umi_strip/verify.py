"""剥离结果的独立验收：头摄零残留、数据逐位/重算一致、统计量一致、腕摄像素一致与方案 A 预检。"""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq

from common.contract import (
    EXPECTED_EMPTY_CAMERAS_BY_MODE,
    EXPECTED_STATE_FORMAT_BY_MODE,
    HEAD_CAM_KEY,
    LEFT_WRIST_CAM_KEY,
    RIGHT_WRIST_CAM_KEY,
)
from data_tools.umi_strip.geometry import (
    IDENTITY_POSE9D_F32,
    transform_state_umi_ego_to_umi,
    verify_episode_geometric_invariants,
)
from data_tools.umi_strip.io import (
    WRIST_CAM_KEYS,
    check_metadata_no_head_camera,
    read_int_column,
    read_json,
    read_vector_column,
    sorted_chunk_parquets,
)
from data_tools.umi_strip.stats import STAT_VALUE_KEYS

_UMI_STATE_FORMAT = EXPECTED_STATE_FORMAT_BY_MODE["umi"]
_UMI_EMPTY_CAMERAS = EXPECTED_EMPTY_CAMERAS_BY_MODE["umi"]

# 剥离前后必须逐位一致的数据列
_UNCHANGED_DATA_COLUMNS: tuple[str, ...] = (
    "timestamp",
    "frame_index",
    "episode_index",
    "index",
    "task_index",
)


@dataclass(frozen=True)
class _DataParity:
    max_action_diff: float
    max_state_recompute_err: float
    max_left_id_err: float
    episodes_data: list[tuple[int, np.ndarray, np.ndarray]]


def verify_stripped_umi_dataset(
    src_dir: Path | str,
    dst_dir: Path | str,
    *,
    run_scheme_a_dry_run: bool = True,
    sample_video_frames: int = 3,
) -> dict[str, Any]:
    """相对 3 路源数据集独立验收剥离后的 2 路纯 ``umi`` 数据集，全部通过时返回验收报告。"""
    if run_scheme_a_dry_run:
        # 必须在首次导入 lerobot / huggingface_hub 之前设置离线模式，避免 socks:// 代理触发 httpx 异常
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

    src = Path(src_dir).expanduser().resolve()
    dst = Path(dst_dir).expanduser().resolve()

    dst_stats, dst_deploy, dst_cstats = _check_meta_json_head_free(dst)
    _check_episode_meta_parquets(dst)
    parity = _check_data_parquets_against_source(src, dst)
    geom = verify_episode_geometric_invariants(parity.episodes_data)
    stats_state_parity_err = _check_state_stats_parity(dst_stats, dst_cstats)
    dst_ds, probe_ids, max_video_pixel_diff = _check_lerobot_samples(
        src, dst, sample_video_frames=sample_video_frames
    )
    dry_run_report = (
        _run_scheme_a_dry_run(dst, chunk_size=int(dst_deploy["chunk_size"]))
        if run_scheme_a_dry_run
        else None
    )

    return {
        "status": "PASS",
        "source_dir": str(src),
        "target_dir": str(dst),
        "num_episodes": int(dst_ds.num_episodes),
        "num_frames": int(len(dst_ds)),
        "camera_keys": list(dst_ds.meta.camera_keys),
        "max_action_diff": parity.max_action_diff,
        "max_state_recompute_err": parity.max_state_recompute_err,
        "max_left_identity_err": parity.max_left_id_err,
        "stats_state_parity_err": stats_state_parity_err,
        "video_probes_checked": probe_ids,
        "max_video_pixel_diff": max_video_pixel_diff,
        "geometric_invariants": geom,
        "scheme_a_dry_run": dry_run_report,
    }


def _check_meta_json_head_free(dst: Path) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """磁盘与元数据 JSON 中零头摄残留；返回 (stats.json, deploy_meta, 块锚定统计量)。"""
    if (dst / "videos" / HEAD_CAM_KEY).exists():
        raise AssertionError(f"Head camera video directory still exists in {dst}")

    dst_info = read_json(dst / "meta/info.json")
    dst_stats = read_json(dst / "meta/stats.json")
    dst_deploy = read_json(dst / "meta/autolife_deploy_meta.json")
    dst_cstats = read_json(dst / "meta/pi05_chunk_anchored_stats.json")

    if HEAD_CAM_KEY in dst_info["features"]:
        raise AssertionError("base_0_rgb still present in dst meta/info.json")
    if HEAD_CAM_KEY in dst_stats:
        raise AssertionError("base_0_rgb still present in dst meta/stats.json")
    if dst_deploy["mode"] != "umi":
        raise AssertionError(f"dst deploy_meta.mode={dst_deploy['mode']!r}, expected 'umi'")
    if dst_deploy["expected_state_format"] != _UMI_STATE_FORMAT:
        raise AssertionError(
            f"dst expected_state_format={dst_deploy['expected_state_format']!r}"
        )
    if dst_deploy["handeye_yaml"] is not None:
        raise AssertionError("dst deploy_meta.handeye_yaml must be None in pure UMI mode")
    if HEAD_CAM_KEY in dst_deploy["camera_feature_map"].values():
        raise AssertionError("base_0_rgb still present in dst deploy_meta.camera_feature_map")
    return dst_stats, dst_deploy, dst_cstats


def _check_episode_meta_parquets(dst: Path) -> None:
    """episodes 元数据：无 ``base_0_rgb`` 列 / 页脚残留，episode 顺序连续，引用的腕摄视频均存在。"""
    ep_pos = 0
    for ep_pf in sorted_chunk_parquets(dst / "meta/episodes"):
        sc = pq.read_schema(ep_pf)
        bad_cols = [n for n in sc.names if "base_0_rgb" in n]
        if bad_cols:
            raise AssertionError(f"Residual base_0_rgb columns in {ep_pf}: {bad_cols}")
        check_metadata_no_head_camera(sc.metadata, str(ep_pf))
        ep_t = pq.read_table(ep_pf)
        ep_vals = [int(x) for x in ep_t["episode_index"].to_pylist()]
        if ep_vals != list(range(ep_pos, ep_pos + len(ep_vals))):
            raise AssertionError(f"Non-sequential episode_index in {ep_pf}: {ep_vals[:10]}")
        ep_pos += len(ep_vals)
        for cam_key in WRIST_CAM_KEYS:
            for c_idx, f_idx in zip(
                ep_t[f"videos/{cam_key}/chunk_index"].to_pylist(),
                ep_t[f"videos/{cam_key}/file_index"].to_pylist(),
            ):
                vf = dst / f"videos/{cam_key}/chunk-{int(c_idx):03d}/file-{int(f_idx):03d}.mp4"
                if not vf.is_file():
                    raise AssertionError(f"Referenced wrist video missing: {vf}")


def _check_data_parquets_against_source(src: Path, dst: Path) -> _DataParity:
    """逐文件比对数据 Parquet：不变列与 action 逐位一致，状态与源重算结果完全一致。"""
    src_pfs = sorted_chunk_parquets(src / "data")
    dst_pfs = sorted_chunk_parquets(dst / "data")
    if [p.relative_to(src) for p in src_pfs] != [p.relative_to(dst) for p in dst_pfs]:
        raise AssertionError("Data parquet file layout differs between src and dst.")

    max_state_recompute_err = 0.0
    max_action_diff = 0.0
    max_left_id_err = 0.0
    episodes_map: dict[int, list[tuple[np.ndarray, np.ndarray, np.ndarray]]] = {}

    for spf, dpf in zip(src_pfs, dst_pfs):
        st = pq.read_table(spf)
        dt = pq.read_table(dpf)
        if st.column_names != dt.column_names:
            raise AssertionError(f"Column mismatch in {dpf}")
        if st.num_rows != dt.num_rows:
            raise AssertionError(f"Row count mismatch in {dpf}")

        for unchanged in _UNCHANGED_DATA_COLUMNS:
            s_arr = st[unchanged].to_numpy(zero_copy_only=False)
            d_arr = dt[unchanged].to_numpy(zero_copy_only=False)
            if not np.array_equal(s_arr, d_arr):
                raise AssertionError(f"Column {unchanged!r} altered in {dpf}")

        s_act = read_vector_column(st, "action")
        d_act = read_vector_column(dt, "action")
        if not np.all(np.isfinite(d_act)):
            raise AssertionError(f"Non-finite values found in destination action of {dpf}")
        max_action_diff = max(max_action_diff, float(np.max(np.abs(s_act - d_act))))
        if not np.array_equal(s_act, d_act):
            raise AssertionError(f"action column is not bit-for-bit identical in {dpf}")

        s_state = read_vector_column(st, "observation.state")
        d_state = read_vector_column(dt, "observation.state")
        if not np.all(np.isfinite(d_state)):
            raise AssertionError(f"Non-finite values found in destination observation.state of {dpf}")
        ref_state = transform_state_umi_ego_to_umi(s_state)
        state_diff = float(np.max(np.abs(d_state - ref_state)))
        left_diff = float(np.max(np.abs(d_state[:, 0:9] - IDENTITY_POSE9D_F32[None, :])))
        if not np.isfinite(state_diff) or not np.isfinite(left_diff):
            raise AssertionError(f"Non-finite state diff in {dpf}")
        max_state_recompute_err = max(max_state_recompute_err, state_diff)
        max_left_id_err = max(max_left_id_err, left_diff)

        ep_col = read_int_column(dt, "episode_index")
        fr_col = read_int_column(dt, "frame_index")
        for ep_v in np.unique(ep_col):
            m = ep_col == int(ep_v)
            episodes_map.setdefault(int(ep_v), []).append((fr_col[m], d_state[m], d_act[m]))

    if max_state_recompute_err > 0.0:
        raise AssertionError(f"State recompute diff {max_state_recompute_err} > 0")
    if max_left_id_err > 0.0:
        raise AssertionError(f"Left identity pose err {max_left_id_err} > 0")

    episodes_data: list[tuple[int, np.ndarray, np.ndarray]] = []
    for ep_i in sorted(episodes_map.keys()):
        parts = episodes_map[ep_i]
        order = np.argsort(np.concatenate([p[0] for p in parts]), kind="stable")
        st_ep = np.concatenate([p[1] for p in parts], axis=0)[order]
        ac_ep = np.concatenate([p[2] for p in parts], axis=0)[order]
        episodes_data.append((ep_i, st_ep, ac_ep))

    return _DataParity(
        max_action_diff=max_action_diff,
        max_state_recompute_err=max_state_recompute_err,
        max_left_id_err=max_left_id_err,
        episodes_data=episodes_data,
    )


def _check_state_stats_parity(dst_stats: dict[str, Any], dst_cstats: dict[str, Any]) -> float:
    """``stats.json`` 与 ``pi05_chunk_anchored_stats.json`` 的 ``observation.state`` 必须一致。"""
    err = 0.0
    for k in STAT_VALUE_KEYS:
        a = np.asarray(dst_stats["observation.state"][k], dtype=np.float64)
        b = np.asarray(dst_cstats["observation.state"][k], dtype=np.float64)
        err = max(err, float(np.max(np.abs(a - b))))
    if err > 1e-12:
        raise AssertionError(
            f"stats.json vs chunk_anchored_stats observation.state mismatch: {err:.3e}"
        )
    return err


def _check_lerobot_samples(
    src: Path, dst: Path, *, sample_video_frames: int
) -> tuple[Any, list[int], int]:
    """以 ``LeRobotDataset`` 加载两端，抽样比对任务文本与解码后的腕摄像素；返回 (dst 数据集, 探针, 最大像素差)。"""
    import torch
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    src_ds = LeRobotDataset(f"verify_src/{src.name}", root=src, return_uint8=True)
    dst_ds = LeRobotDataset(f"verify_dst/{dst.name}", root=dst, return_uint8=True)
    if len(src_ds) != len(dst_ds) or src_ds.num_episodes != dst_ds.num_episodes:
        raise AssertionError("LeRobotDataset frame/episode count mismatch.")
    if dst_ds.meta.camera_keys != [LEFT_WRIST_CAM_KEY, RIGHT_WRIST_CAM_KEY]:
        raise AssertionError(f"Unexpected dst camera_keys: {dst_ds.meta.camera_keys}")

    n_total = len(dst_ds)
    probe_ids = sorted({0, n_total // 2, n_total - 1})[: max(1, sample_video_frames)]
    max_video_pixel_diff = 0
    for idx in probe_ids:
        s_item = src_ds[idx]
        d_item = dst_ds[idx]
        if HEAD_CAM_KEY in d_item:
            raise AssertionError(f"Sample {idx} still contains {HEAD_CAM_KEY}")
        for cam_k in WRIST_CAM_KEYS:
            diff = int((s_item[cam_k].to(dtype=torch.int16) - d_item[cam_k].to(dtype=torch.int16)).abs().max().item())
            max_video_pixel_diff = max(max_video_pixel_diff, diff)
        if d_item["task"] != s_item["task"]:
            raise AssertionError(f"Task text mismatch at sample {idx}: {d_item['task']!r} != {s_item['task']!r}")
    if max_video_pixel_diff != 0:
        raise AssertionError(f"Wrist video frames differ by max {max_video_pixel_diff} pixel levels.")
    return dst_ds, probe_ids, max_video_pixel_diff


def _run_scheme_a_dry_run(dst: Path, *, chunk_size: int) -> dict[str, Any]:
    """方案 A 训练零 GPU 预检（校验 PI05 ``empty_cameras=1`` 与归一化器）。"""
    from train.scheme_a.dry_run import run_dry_run_check

    report = run_dry_run_check(dst, chunk_size=chunk_size)
    if report.get("status") != "PASS":
        raise AssertionError(f"Scheme A dry-run check failed: {report}")
    if report.get("expected_empty_cameras") != _UMI_EMPTY_CAMERAS:
        raise AssertionError(
            f"Expected empty_cameras={_UMI_EMPTY_CAMERAS}, got {report.get('expected_empty_cameras')}"
        )
    return report
