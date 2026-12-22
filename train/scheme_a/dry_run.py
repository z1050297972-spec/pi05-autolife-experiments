"""方案 A 零 GPU 端到端预检：元数据、在线 SE(3) 连乘、尾帧保持不变性与 20D pre/post processor 往返。"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from common.geometry import rot6d_col_major_to_rotmat, so3_orthogonality_metrics
from common.paths import PI05_BASE_SNAPSHOT
from train import domain_adapt_aug as da
from train.scheme_a.dataset import SchemeAChunkAnchoredDataset
from train.scheme_a.lerobot_patch import reset_stale_pretrained_input_features_if_needed
from train.scheme_a.metadata import SchemeAMetadataBundle, load_and_validate_scheme_a_metadata

DEFAULT_PI05_BASE_SNAPSHOT = PI05_BASE_SNAPSHOT


def _independent_se3_chain_reference(step_chunk: np.ndarray) -> np.ndarray:
    """独立 4x4 齐次矩阵逐帧右乘参考实现（不调用 common.action，消除同源假绿）。"""
    arr = np.asarray(step_chunk, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] < 1 or arr.shape[1] != 20:
        raise ValueError(f"Expected 2D (K>=1, 20) step_chunk, got shape={arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError("step_chunk contains non-finite values.")

    out = np.empty_like(arr, dtype=np.float64)
    for offset in (0, 10):
        T_cum = np.eye(4, dtype=np.float64)
        for k in range(arr.shape[0]):
            row = arr[k]
            c0_raw = row[offset + 3 : offset + 6]
            c1_raw = row[offset + 6 : offset + 9]
            n0 = float(np.linalg.norm(c0_raw))
            n1_raw = float(np.linalg.norm(c1_raw))
            if n0 < 1e-8 or n1_raw < 1e-8:
                raise ValueError(f"Degenerate rot6d column norm at step {k}, offset {offset}.")
            b0 = c0_raw / n0
            c1_unit = c1_raw / n1_raw
            u1 = c1_unit - float(np.dot(b0, c1_unit)) * b0
            n1 = float(np.linalg.norm(u1))
            if n1 < 1e-8:
                raise ValueError(f"Collinear rot6d columns at step {k}, offset {offset}.")
            b1 = u1 / n1
            u1_re = b1 - float(np.dot(b0, b1)) * b0
            b1 = u1_re / float(np.linalg.norm(u1_re))
            b2 = np.cross(b0, b1)

            T_step = np.eye(4, dtype=np.float64)
            T_step[:3, 0] = b0
            T_step[:3, 1] = b1
            T_step[:3, 2] = b2
            T_step[:3, 3] = row[offset : offset + 3]

            T_cum = T_cum @ T_step
            out[k, offset : offset + 3] = T_cum[:3, 3]
            out[k, offset + 3 : offset + 6] = T_cum[:3, 0]
            out[k, offset + 6 : offset + 9] = T_cum[:3, 1]
            out[k, offset + 9] = row[offset + 9]
    return out.astype(np.float32)


def _verify_dataset_samples(
    base_ds: Any,
    wrapped: SchemeAChunkAnchoredDataset,
    bundle: SchemeAMetadataBundle,
    *,
    action_key: str,
) -> list[dict[str, Any]]:
    """抽样核对首末帧的在线 SE(3) 连乘一致性、尾帧 pad 保持不变性与 rot6d 正交性。"""
    sample_indices = [0]
    if len(wrapped) > 1:
        sample_indices.append(len(wrapped) - 1)

    sample_reports: list[dict[str, Any]] = []
    for idx in sample_indices:
        raw_item = base_ds[idx]
        comp_item = wrapped[idx]
        comp_np = comp_item[action_key].detach().cpu().numpy()
        ref_np = _independent_se3_chain_reference(raw_item[action_key].detach().cpu().numpy())
        parity_err = float(np.max(np.abs(comp_np - ref_np)))
        if parity_err > 1e-6:
            raise AssertionError(f"Sample {idx} compose parity error {parity_err} > 1e-6")

        # 核验尾帧 pad 段保持末端位姿恒定（I_4 连乘不变性）
        pad_mask = comp_item.get("action_is_pad")
        tail_hold_err = 0.0
        n_padded = 0
        if pad_mask is not None:
            pad_np = pad_mask.detach().cpu().numpy().astype(bool)
            n_padded = int(pad_np.sum())
            if n_padded >= 2:
                pad_actions = comp_np[pad_np]
                tail_hold_err = float(np.max(np.abs(pad_actions - pad_actions[0:1])))
                if tail_hold_err > 1e-5:
                    raise AssertionError(f"Tail-padded chunk drifted by {tail_hold_err}")

        # 核验关键步的旋转 6D 正交性
        max_ortho_err = 0.0
        for step_k in (0, bundle.chunk_size // 2, bundle.chunk_size - 1):
            for offset in (3, 13):
                R = rot6d_col_major_to_rotmat(comp_np[step_k, offset : offset + 6])
                m = so3_orthogonality_metrics(R)
                max_ortho_err = max(max_ortho_err, float(m["orthogonality_fro_err"]))

        sample_reports.append(
            {
                "index": idx,
                "action_shape": list(comp_np.shape),
                "n_padded": n_padded,
                "compose_parity_err": parity_err,
                "tail_hold_err": tail_hold_err,
                "max_so3_ortho_err": max_ortho_err,
                "action_min": round(float(comp_np.min()), 6),
                "action_max": round(float(comp_np.max()), 6),
            }
        )
    return sample_reports


def _build_dry_run_pi05_config(
    wrapped: SchemeAChunkAnchoredDataset,
    bundle: SchemeAMetadataBundle,
    *,
    pretrained_path: Path | str | None,
) -> tuple[Any, str | None]:
    """构造 20D 方案 A 的 CPU ``PI05Config``（兼容从 32D ``pi05_base`` 自动重置特征）并校验特征契约。"""
    from lerobot.configs import FeatureType
    from lerobot.policies.pi05.configuration_pi05 import PI05Config
    from lerobot.utils.feature_utils import dataset_to_policy_features

    feats = dataset_to_policy_features(wrapped.meta.features)
    resolved_pre = None
    if pretrained_path is not None:
        resolved_pre = str(Path(pretrained_path).resolve())
        pi_cfg = PI05Config.from_pretrained(resolved_pre)
    elif DEFAULT_PI05_BASE_SNAPSHOT.is_dir():
        resolved_pre = str(DEFAULT_PI05_BASE_SNAPSHOT)
        pi_cfg = PI05Config.from_pretrained(resolved_pre)
    else:
        pi_cfg = PI05Config()

    pi_cfg.device = "cpu"
    pi_cfg.dtype = "bfloat16"
    pi_cfg.use_relative_actions = False
    pi_cfg.push_to_hub = False
    pi_cfg.chunk_size = bundle.chunk_size
    pi_cfg.n_action_steps = bundle.chunk_size
    pi_cfg.empty_cameras = bundle.expected_empty_cameras
    reset_stale_pretrained_input_features_if_needed(pi_cfg, wrapped.meta, is_resume=False)
    pi_cfg.output_features = {k: v for k, v in feats.items() if v.type is FeatureType.ACTION}
    if not pi_cfg.input_features:
        pi_cfg.input_features = {k: v for k, v in feats.items() if k not in pi_cfg.output_features}
    pi_cfg.validate_features()
    return pi_cfg, resolved_pre


def _verify_processor_roundtrip(
    wrapped: SchemeAChunkAnchoredDataset,
    pi_cfg: Any,
    resolved_pre: str | None,
    *,
    obs_state_key: str,
    action_key: str,
) -> tuple[dict[str, Any], float]:
    """校验 20D pre/post processor 归一化 → 反归一化往返误差 <= 1e-4。"""
    import torch
    from lerobot.policies.factory import make_pre_post_processors

    pre_overrides = (
        {
            "device_processor": {"device": "cpu"},
            "normalizer_processor": {
                "features": {**pi_cfg.input_features, **pi_cfg.output_features},
                "norm_map": pi_cfg.normalization_mapping,
                "stats": wrapped.meta.stats,
            },
            "rename_observations_processor": {"rename_map": {}},
        }
        if resolved_pre is not None
        else None
    )
    post_overrides = (
        {
            "unnormalizer_processor": {
                "features": pi_cfg.output_features,
                "norm_map": pi_cfg.normalization_mapping,
                "stats": wrapped.meta.stats,
            },
        }
        if resolved_pre is not None
        else None
    )
    pre, post = make_pre_post_processors(
        policy_cfg=pi_cfg,
        pretrained_path=resolved_pre,
        dataset_stats=wrapped.meta.stats,
        preprocessor_overrides=pre_overrides,
        postprocessor_overrides=post_overrides,
    )

    sample0 = wrapped[0]
    batch: dict[str, Any] = {
        obs_state_key: sample0[obs_state_key].unsqueeze(0),
        action_key: sample0[action_key].unsqueeze(0),
        "task": [sample0["task"]],
    }
    for cam_key in wrapped.meta.camera_keys:
        batch[cam_key] = sample0[cam_key].unsqueeze(0).to(dtype=torch.float32) / 255.0

    proc = pre(batch)
    unnorm = post(proc[action_key])
    roundtrip_err = float((unnorm - batch[action_key]).abs().max().item())
    if roundtrip_err > 1e-4:
        raise AssertionError(f"Processor normalize/unnormalize roundtrip error {roundtrip_err} > 1e-4")
    return proc, roundtrip_err


def run_dry_run_check(
    dataset_root: Path | str,
    *,
    pretrained_path: Path | str | None = None,
    chunk_size: int = 50,
    repo_id: str | None = None,
    domain_adapt_cfg: da.AutolifeDomainAdaptConfig | None = None,
) -> dict[str, Any]:
    """零 GPU 端到端预检：校验元数据、方案 A 实时连乘、尾帧补齐不变性与 20D pre/post processor 往返。"""
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from lerobot.utils.constants import ACTION, OBS_STATE

    bundle = load_and_validate_scheme_a_metadata(
        dataset_root,
        expected_chunk_size=chunk_size,
        domain_adapt_cfg=domain_adapt_cfg,
    )
    resolved_repo_id = repo_id or f"local/{bundle.dataset_root.name}"
    base_ds = LeRobotDataset(
        resolved_repo_id,
        root=bundle.dataset_root,
        delta_timestamps={"action": [i / bundle.fps for i in range(bundle.chunk_size)]},
        return_uint8=True,
    )
    wrapped = SchemeAChunkAnchoredDataset(
        base_ds,
        bundle,
        domain_adapt_cfg=domain_adapt_cfg,
        deterministic_eval=False,
    )

    sample_reports = _verify_dataset_samples(base_ds, wrapped, bundle, action_key=ACTION)
    pi_cfg, resolved_pre = _build_dry_run_pi05_config(wrapped, bundle, pretrained_path=pretrained_path)
    proc, roundtrip_err = _verify_processor_roundtrip(
        wrapped, pi_cfg, resolved_pre, obs_state_key=OBS_STATE, action_key=ACTION
    )

    return {
        "status": "PASS",
        "dataset_root": str(bundle.dataset_root),
        "mode": bundle.mode,
        "expected_state_format": bundle.expected_state_format,
        "expected_empty_cameras": bundle.expected_empty_cameras,
        "chunk_size": bundle.chunk_size,
        "num_episodes": int(wrapped.num_episodes),
        "num_frames": int(wrapped.num_frames),
        "pretrained_processor_source": resolved_pre or "from_config",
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
