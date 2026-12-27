"""剥离结果独立验收：头摄零残留、数据逐位/重算一致、统计量一致、腕摄像素一致与方案 A 零 GPU 预检。"""

from __future__ import annotations

from dataclasses import dataclass
import filecmp
import os
from pathlib import Path
from typing import Any

import numpy as np

from data_pipeline.table_poses import TABLE_POSES, check_table_poses
from data_pipeline.umi_strip.chunk_stats import STAT_VALUE_KEYS
from data_pipeline.umi_strip.inter_hand_invariants import verify_episode_geometric_invariants
from data_pipeline.umi_strip.parquet_io import (
    WRIST_CAM_KEYS,
    check_metadata_no_head_camera,
    read_int_column,
    read_json,
    read_parquet_schema,
    read_parquet_table,
    read_vector_column,
    sorted_chunk_parquets,
)
from gripper_mapping import clamp_gripper_m
from policy_contract import (
    ARM_OFFSETS,
    CANONICAL_INTER_HAND_STATE_FORMAT,
    EXPECTED_EMPTY_CAMERAS_BY_MODE,
    EXPECTED_GRIPPER_UNIT,
    EXPECTED_STATE_FORMAT_BY_MODE,
    HEAD_CAM_KEY,
    IDENTITY_POSE9D_F32,
    LEFT_WRIST_CAM_KEY,
    RIGHT_WRIST_CAM_KEY,
    compose_step_deltas_to_chunk_anchored,
    transform_state_umi_ego_to_umi,
    validate_chunk_anchored_sample,
    validate_scheme_a_metadata,
)
from se3_math import pose9d_col_major_to_se3, se3_to_pose9d_col_major

_UMI_STATE_FORMAT = EXPECTED_STATE_FORMAT_BY_MODE["umi"]
_UMI_EMPTY_CAMERAS = EXPECTED_EMPTY_CAMERAS_BY_MODE["umi"]
_UNCHANGED_DATA_COLUMNS = ("timestamp", "frame_index", "episode_index", "index", "task_index")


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
    # 首次导入 lerobot / huggingface_hub 前强制设置离线模式，防止 socks:// 代理触发 httpx 异常
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

    src, dst = Path(src_dir).expanduser().resolve(), Path(dst_dir).expanduser().resolve()
    dst_stats, dst_deploy, dst_cstats = _check_meta_json_head_free(dst)
    _check_episode_meta_parquets(dst)
    table_ids = []
    for root in (src, dst):
        report = root / "meta/pi05_export_report.json"
        export = read_json(report) if report.is_file() else {}
        has_table = check_table_poses(root / "meta", export)
        table_ids.append(export["table_calibration"]["fingerprint"] if has_table else None)
    if table_ids[0] != table_ids[1] or (table_ids[0] and not filecmp.cmp(
        src / "meta" / TABLE_POSES, dst / "meta" / TABLE_POSES, shallow=False
    )):
        raise AssertionError(f"Mismatch in {TABLE_POSES} or table calibration")
    parity = _check_data_parquets_against_source(src, dst)
    geom = verify_episode_geometric_invariants(parity.episodes_data)
    stats_state_parity_err = _check_state_stats_parity(dst_stats, dst_cstats)
    dst_ds, probe_ids, max_video_pixel_diff = _check_lerobot_samples(src, dst, sample_video_frames=sample_video_frames)
    dry_run_report = (
        _run_scheme_a_dry_run(dst, chunk_size=int(dst_deploy["chunk_size"])) if run_scheme_a_dry_run else None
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
        raise AssertionError(f"dst expected_state_format={dst_deploy['expected_state_format']!r}")
    if dst_deploy.get("gripper_unit") != EXPECTED_GRIPPER_UNIT:
        raise AssertionError(
            f"dst deploy_meta.gripper_unit={dst_deploy.get('gripper_unit')!r}, expected {EXPECTED_GRIPPER_UNIT!r}"
        )
    if "empty_cameras" in dst_deploy and int(dst_deploy["empty_cameras"]) != _UMI_EMPTY_CAMERAS:
        raise AssertionError(
            f"dst deploy_meta.empty_cameras={dst_deploy['empty_cameras']!r}, expected {_UMI_EMPTY_CAMERAS}"
        )
    if dst_deploy["handeye_yaml"] is not None:
        raise AssertionError("dst deploy_meta.handeye_yaml must be None in pure UMI mode")
    if HEAD_CAM_KEY in dst_deploy["camera_feature_map"].values():
        raise AssertionError("base_0_rgb still present in dst deploy_meta.camera_feature_map")
    return dst_stats, dst_deploy, dst_cstats


def _check_episode_meta_parquets(dst: Path) -> None:
    ep_pos = 0
    for ep_pf in sorted_chunk_parquets(dst / "meta/episodes"):
        sc = read_parquet_schema(ep_pf)
        bad_cols = [n for n in sc.names if "base_0_rgb" in n]
        if bad_cols:
            raise AssertionError(f"Residual base_0_rgb columns in {ep_pf}: {bad_cols}")
        check_metadata_no_head_camera(sc.metadata, str(ep_pf))
        ep_t = read_parquet_table(ep_pf)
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
    src_deploy = read_json(src / "meta/autolife_deploy_meta.json")
    if src_deploy.get("gripper_unit") != EXPECTED_GRIPPER_UNIT:
        raise AssertionError(
            f"src deploy_meta.gripper_unit={src_deploy.get('gripper_unit')!r}, expected {EXPECTED_GRIPPER_UNIT!r}"
        )
    src_state_format = str(src_deploy.get("expected_state_format", ""))
    src_pfs = sorted_chunk_parquets(src / "data")
    dst_pfs = sorted_chunk_parquets(dst / "data")
    if [p.relative_to(src) for p in src_pfs] != [p.relative_to(dst) for p in dst_pfs]:
        raise AssertionError("Data parquet file layout differs between src and dst.")

    max_state_recompute_err = 0.0
    max_action_diff = 0.0
    max_left_id_err = 0.0
    episodes_map: dict[int, list[tuple[np.ndarray, np.ndarray, np.ndarray]]] = {}

    for spf, dpf in zip(src_pfs, dst_pfs):
        st = read_parquet_table(spf)
        dt = read_parquet_table(dpf)
        if st.column_names != dt.column_names:
            raise AssertionError(f"Column mismatch in {dpf}")
        if st.num_rows != dt.num_rows:
            raise AssertionError(f"Row count mismatch in {dpf}")

        for unchanged in _UNCHANGED_DATA_COLUMNS:
            if not np.array_equal(
                st[unchanged].to_numpy(zero_copy_only=False),
                dt[unchanged].to_numpy(zero_copy_only=False),
            ):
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
        if src_state_format == CANONICAL_INTER_HAND_STATE_FORMAT:
            ref_state = s_state
        else:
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
    err = 0.0
    for k in STAT_VALUE_KEYS:
        a = np.asarray(dst_stats["observation.state"][k], dtype=np.float64)
        b = np.asarray(dst_cstats["observation.state"][k], dtype=np.float64)
        err = max(err, float(np.max(np.abs(a - b))))
    if err > 1e-12:
        raise AssertionError(f"stats.json vs chunk_anchored_stats observation.state mismatch: {err:.3e}")
    return err


def _check_lerobot_samples(
    src: Path, dst: Path, *, sample_video_frames: int
) -> tuple[Any, list[int], int]:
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
            # 转为 int16 再相减，防止 uint8 无符号下溢掩盖真实像素差
            diff = int(
                (s_item[cam_k].to(dtype=torch.int16) - d_item[cam_k].to(dtype=torch.int16))
                .abs()
                .max()
                .item()
            )
            max_video_pixel_diff = max(max_video_pixel_diff, diff)
        if d_item["task"] != s_item["task"]:
            raise AssertionError(f"Task text mismatch at sample {idx}: {d_item['task']!r} != {s_item['task']!r}")
    if max_video_pixel_diff != 0:
        raise AssertionError(f"Wrist video frames differ by max {max_video_pixel_diff} pixel levels.")
    return dst_ds, probe_ids, max_video_pixel_diff


def _validate_scheme_a_dataset_contract(
    dataset_root: Path | str,
    *,
    expected_chunk_size: int | None = None,
) -> dict[str, Any]:
    """基于 ``policy_contract`` 自包含核验方案 A 20D 数据集契约与块锚定统计量（零 ``train`` 跨层依赖）。"""
    root = Path(dataset_root).resolve()
    meta_dir = root / "meta"
    paths = [meta_dir / name for name in ("info.json", "autolife_deploy_meta.json", "pi05_chunk_anchored_stats.json")]
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(f"Required Scheme A metadata file missing (meta/{path.name}): {path}")
    contract = validate_scheme_a_metadata(*(read_json(path) for path in paths), expected_chunk_size=expected_chunk_size)
    return {"dataset_root": root, **contract}


def independent_se3_chain_reference(step_chunk: np.ndarray, *, max_open_m: float) -> np.ndarray:
    """独立 4x4 齐次矩阵逐帧右乘参考实现，用于与在线块锚定连乘交叉对账。"""
    arr = np.asarray(step_chunk, dtype=np.float64)
    out = np.empty_like(arr, dtype=np.float64)
    for offset in ARM_OFFSETS:
        T_cum = np.eye(4, dtype=np.float64)
        for k in range(arr.shape[0]):
            T_cum = T_cum @ pose9d_col_major_to_se3(arr[k, offset : offset + 9])
            out[k, offset : offset + 9] = se3_to_pose9d_col_major(T_cum)
            out[k, offset + 9] = clamp_gripper_m(arr[k, offset + 9], max_open_m=max_open_m, clip=True)
    return out.astype(np.float32)


def _run_scheme_a_dry_run(dst: Path, *, chunk_size: int) -> dict[str, Any]:
    """零 GPU 端到端预检：元数据契约、在线 SE(3) 连乘、尾帧补齐不变性与 20D processor 归一化往返。"""
    import torch
    from lerobot.configs.types import FeatureType
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from lerobot.policies.pi05.configuration_pi05 import PI05Config
    from lerobot.policies.pi05.processor_pi05 import Pi05PrepareStateTokenizerProcessorStep
    from lerobot.processor.factory import (
        make_default_policy_processor_steps,
        make_policy_processor_pipelines,
    )
    from lerobot.utils.constants import ACTION, OBS_STATE
    from lerobot.utils.feature_utils import dataset_to_policy_features

    contract = _validate_scheme_a_dataset_contract(dst, expected_chunk_size=chunk_size)
    k_size = int(contract["chunk_size"])
    fps = float(contract["fps"])
    max_open_m = float(contract["gripper_max_open_m"])
    expected_empty_cameras = int(contract["expected_empty_cameras"])
    if expected_empty_cameras != _UMI_EMPTY_CAMERAS:
        raise AssertionError(f"Expected empty_cameras={_UMI_EMPTY_CAMERAS}, got {expected_empty_cameras}")

    base_ds = LeRobotDataset(
        f"local/{contract['dataset_root'].name}",
        root=contract["dataset_root"],
        delta_timestamps={"action": [i / fps for i in range(k_size)]},
        return_uint8=True,
    )

    sample_indices = [0] if len(base_ds) <= 1 else [0, len(base_ds) - 1]
    sample_reports: list[dict[str, Any]] = []
    sample0_item: dict[str, Any] | None = None
    sample0_comp_np: np.ndarray | None = None

    for idx in sample_indices:
        raw_item = base_ds[idx]
        raw_np = raw_item[ACTION].detach().cpu().numpy()
        comp_np = compose_step_deltas_to_chunk_anchored(
            raw_np, clip_gripper=True, max_open_m=max_open_m
        ).astype(np.float32)
        if idx == 0:
            sample0_item = raw_item
            sample0_comp_np = comp_np

        ref_np = independent_se3_chain_reference(raw_np, max_open_m=max_open_m)
        pad_mask = raw_item.get("action_is_pad")
        sample_reports.append(validate_chunk_anchored_sample(
            comp_np, ref_np, index=idx, chunk_size=k_size,
            pad_mask=None if pad_mask is None else pad_mask.detach().cpu().numpy(),
        ))

    assert sample0_item is not None and sample0_comp_np is not None
    feats = dataset_to_policy_features(base_ds.meta.features)
    pi_cfg = PI05Config(
        device="cpu",
        dtype="bfloat16",
        use_relative_actions=False,
        push_to_hub=False,
        chunk_size=k_size,
        n_action_steps=k_size,
        empty_cameras=expected_empty_cameras,
    )
    pi_cfg.output_features = {k: v for k, v in feats.items() if v.type is FeatureType.ACTION}
    pi_cfg.input_features = {k: v for k, v in feats.items() if k not in pi_cfg.output_features}
    pi_cfg.validate_features()

    steps = make_default_policy_processor_steps(pi_cfg, contract["chunk_stats_numpy"])
    pre, post = make_policy_processor_pipelines(
        input_steps=[
            steps.rename_observations,
            steps.add_batch_dim,
            steps.normalize,
            Pi05PrepareStateTokenizerProcessorStep(
                max_state_dim=pi_cfg.max_state_dim,
                include_state_in_prompt=not pi_cfg.use_proprioceptive_memory,
            ),
            steps.to_device,
        ],
        output_steps=[steps.unnormalize, steps.to_cpu],
    )

    act_batch = torch.from_numpy(sample0_comp_np).unsqueeze(0)
    batch: dict[str, Any] = {
        OBS_STATE: sample0_item[OBS_STATE].unsqueeze(0),
        ACTION: act_batch,
        "task": [sample0_item["task"]],
    }
    for cam_key in base_ds.meta.camera_keys:
        batch[cam_key] = sample0_item[cam_key].unsqueeze(0).to(dtype=torch.float32) / 255.0

    proc = pre(batch)
    unnorm = post(proc[ACTION])
    roundtrip_err = float((unnorm - act_batch).abs().max().item())
    if roundtrip_err > 1e-4:
        raise AssertionError(f"Processor normalize/unnormalize roundtrip error {roundtrip_err} > 1e-4")

    return {
        "status": "PASS",
        "dataset_root": str(contract["dataset_root"]),
        "mode": contract["mode"],
        "expected_state_format": contract["expected_state_format"],
        "expected_empty_cameras": expected_empty_cameras,
        "chunk_size": k_size,
        "num_episodes": int(base_ds.num_episodes),
        "num_frames": int(len(base_ds)),
        "pretrained_processor_source": "from_config",
        "policy_input_state_shape": list(pi_cfg.input_features[OBS_STATE].shape),
        "policy_output_action_shape": list(pi_cfg.output_features[ACTION].shape),
        "norm_state_range": [
            round(float(proc[OBS_STATE].min().item()), 4),
            round(float(proc[OBS_STATE].max().item()), 4),
        ],
        "norm_action_range": [
            round(float(proc[ACTION].min().item()), 4),
            round(float(proc[ACTION].max().item()), 4),
        ],
        "unnormalize_max_abs_err": roundtrip_err,
        "samples": sample_reports,
    }


__all__ = ["independent_se3_chain_reference", "verify_stripped_umi_dataset"]
