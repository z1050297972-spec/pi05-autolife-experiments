"""方案 A ``lerobot_train`` 注入钩子：训练配置校验、32D 特征重置、checkpoint 元数据落盘与上下文补丁。

在不改动上游 ``lerobot`` 源码的前提下，通过作用域上下文 ``patch_lerobot_train_for_scheme_a``
接管数据集构建、预训练权重加载校验（含多卡错峰加载防 CPU OOM）及 checkpoint 落盘。
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import asdict
from datetime import datetime, timezone
import gc
import json
import logging
from pathlib import Path
import shutil
from typing import Any, Iterator

from common.contract import (
    EXPECTED_ACTION_CHUNK_REPRESENTATION,
    EXPECTED_ACTION_SEMANTICS,
)
from train import domain_adapt_aug as da
from train.scheme_a.dataset import SchemeAChunkAnchoredDataset
from train.scheme_a.metadata import (
    SchemeAMetadataBundle,
    load_and_validate_scheme_a_metadata,
)

_LOGGER = logging.getLogger("train.pi05_scheme_a")


# ---------------------------------------------------------------------------
# 训练配置契约校验与 32D 预训练特征重置
# ---------------------------------------------------------------------------


def validate_train_pipeline_config(cfg: Any, bundle: SchemeAMetadataBundle) -> None:
    """在启动训练前强校验 ``TrainPipelineConfig`` 与方案 A 契约完全一致。"""
    policy_cfg = cfg.policy
    if policy_cfg is None:
        raise ValueError("TrainPipelineConfig.policy must be set (pi05) for Scheme A training.")
    if getattr(policy_cfg, "type", None) != "pi05":
        raise ValueError(
            f"Scheme A training wrapper targets policy.type='pi05', got {getattr(policy_cfg, 'type', None)!r}."
        )
    if bool(getattr(policy_cfg, "use_relative_actions", False)):
        raise ValueError(
            "policy.use_relative_actions MUST be False for Scheme A! "
            "Scheme A actions are already local SE(3) deltas in canonical fingertip frame E*; "
            "enabling LeRobot's additive RelativeActionsProcessorStep would corrupt SE(3) targets."
        )
    if int(getattr(policy_cfg, "chunk_size", -1)) != bundle.chunk_size:
        raise ValueError(
            f"policy.chunk_size={getattr(policy_cfg, 'chunk_size', None)} != "
            f"dataset chunk_size={bundle.chunk_size} (pi05_chunk_anchored_stats.json)."
        )
    empty_cams = int(getattr(policy_cfg, "empty_cameras", 0))
    if empty_cams != bundle.expected_empty_cameras:
        raise ValueError(
            f"policy.empty_cameras={empty_cams} mismatches dataset mode={bundle.mode!r} "
            f"(expected empty_cameras={bundle.expected_empty_cameras})."
        )
    if bool(getattr(cfg.dataset, "streaming", False)):
        raise ValueError(
            "dataset.streaming=true is not supported by SchemeAChunkAnchoredDataset; "
            "use local map-style LeRobotDataset (streaming=false)."
        )


def reset_stale_pretrained_input_features_if_needed(
    policy_cfg: Any,
    ds_meta: Any,
    *,
    is_resume: bool,
) -> bool:
    """从 32D ``pi05_base`` 微调 20D 数据集时清空陈旧的 ``input_features``，让 ``make_policy`` 按真实维度重建。"""
    if is_resume:
        return False
    input_feats = getattr(policy_cfg, "input_features", None)
    if not input_feats:
        return False
    ds_state_shape = tuple(ds_meta.features["observation.state"]["shape"])
    cfg_state = input_feats.get("observation.state")
    cfg_state_shape = tuple(cfg_state.shape) if cfg_state is not None else None
    ds_cam_keys = set(ds_meta.camera_keys)
    cfg_cam_keys = {
        k
        for k in input_feats
        if k.startswith("observation.images.") and ".empty_camera_" not in k
    }
    if cfg_state_shape != ds_state_shape or cfg_cam_keys != ds_cam_keys:
        _LOGGER.info(
            "Resetting pretrained input_features (state %s->%s, cams %s->%s) so make_policy adapts to Scheme A dataset.",
            cfg_state_shape,
            ds_state_shape,
            sorted(cfg_cam_keys),
            sorted(ds_cam_keys),
        )
        policy_cfg.input_features = {}
        return True
    return False


# ---------------------------------------------------------------------------
# Checkpoint 契约元数据落盘
# ---------------------------------------------------------------------------


def save_scheme_a_checkpoint_metadata(
    checkpoint_dir: Path,
    bundle: SchemeAMetadataBundle,
    *,
    step: int | None = None,
    domain_adapt_cfg: da.AutolifeDomainAdaptConfig | None = None,
) -> list[Path]:
    """将 ``autolife_deploy_meta.json`` 与训练契约元信息写入 checkpoint 的 ``pretrained_model`` 目录。"""
    written: list[Path] = []
    train_meta = {
        "wrapper": "train_pi05_scheme_a_v1",
        "saved_at_utc": datetime.now(timezone.utc).isoformat(),
        "step": step,
        "dataset_root": str(bundle.dataset_root),
        "mode": bundle.mode,
        "expected_state_format": bundle.expected_state_format,
        "action_semantics": EXPECTED_ACTION_SEMANTICS,
        "action_chunk_representation": EXPECTED_ACTION_CHUNK_REPRESENTATION,
        "chunk_size": bundle.chunk_size,
        "state_dim": bundle.state_dim,
        "action_dim": bundle.action_dim,
        "calibration_fingerprint": bundle.deploy_meta.get("calibration_fingerprint"),
        "autolife_domain_adapt": asdict(domain_adapt_cfg) if domain_adapt_cfg is not None else None,
        "post_finetune_recheck_required": [
            "verify checkpoint config.json has observation.state=[20], action=[20], use_relative_actions=false",
            "verify policy_preprocessor/postprocessor quantile stats match pi05_chunk_anchored_stats.json",
            "verify inference/stage5_adapter.py uses expected_state_format and synced to AutoLife 310 before live rollout",
        ],
    }
    for sub in ("pretrained_model", "pretrained_model_ema"):
        target_dir = Path(checkpoint_dir) / sub
        if not target_dir.is_dir():
            continue
        dst_deploy = target_dir / "autolife_deploy_meta.json"
        shutil.copy2(bundle.deploy_meta_path, dst_deploy)
        dst_train = target_dir / "scheme_a_training_meta.json"
        dst_train.write_text(json.dumps(train_meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        written.extend([dst_deploy, dst_train])
    return written


# ---------------------------------------------------------------------------
# 预训练权重防静默失败校验与多卡错峰加载
# ---------------------------------------------------------------------------


def _check_local_pretrained_weights_exist(pre_path: Any) -> None:
    """加载前 fail-fast：LeRobot 0.6.2 ``PI05Policy.from_pretrained`` 会静默吞掉缺失的 ``model.safetensors``。"""
    p_dir = Path(str(pre_path)).expanduser()
    if p_dir.exists():
        wf = p_dir / "model.safetensors"
        if not wf.is_file() or wf.stat().st_size == 0:
            raise FileNotFoundError(
                f"Refusing training from local pretrained_path without non-empty model.safetensors: {wf}"
            )


def _verify_loaded_pretrained_weights(pol: Any, pre_path: Any) -> None:
    """抽样核对内存中的权重张量与磁盘 safetensors 一致，捕获 ``from_pretrained`` 静默回退为随机初始化。"""
    import torch
    from safetensors import safe_open

    wf = Path(str(pre_path)).expanduser() / "model.safetensors"
    if not (wf.is_file() and hasattr(pol, "_fix_pytorch_state_dict_keys")):
        return
    with safe_open(str(wf), framework="pt", device="cpu") as sf:
        keys = list(sf.keys())
        if not keys:
            raise RuntimeError(f"Empty safetensors checkpoint: {wf}")
        sample_k = keys[0]
        sample_t = sf.get_tensor(sample_k)
        remapped = pol._fix_pytorch_state_dict_keys({sample_k: sample_t}, pol.config)
        pol_sd = pol.state_dict()
        for rk, rv in remapped.items():
            full_k = rk if rk.startswith("model.") else f"model.{rk}"
            if full_k in pol_sd:
                actual = pol_sd[full_k].detach().cpu().to(dtype=rv.dtype)
                if not torch.allclose(actual, rv, atol=1e-2, rtol=1e-2):
                    raise RuntimeError(
                        f"Pretrained weight verification failed on {full_k}: "
                        f"PI05Policy.from_pretrained silently failed to load {wf}!"
                    )
                break


def _load_policy_staggered(load_fn: Any) -> Any:
    """多卡 DDP/FSDP 下错峰逐 rank 加载 3.6B 权重并释放 CPU 内存，避免 30 GiB 主机内存并发峰值触发 OOM-Kill。"""
    import torch
    import torch.distributed as dist

    if not (dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1):
        return load_fn()

    rank = dist.get_rank()
    world = dist.get_world_size()
    policy = None
    for target_rank in range(world):
        if rank == target_rank:
            _LOGGER.info("Staggered policy load: rank %d/%d loading pretrained weights...", rank + 1, world)
            policy = load_fn()
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        dist.barrier()
    return policy


# ---------------------------------------------------------------------------
# lerobot_train 作用域钩子
# ---------------------------------------------------------------------------


@contextmanager
def patch_lerobot_train_for_scheme_a(
    bundle_holder: dict[str, Any],
    *,
    domain_adapt_cfg: da.AutolifeDomainAdaptConfig | None = None,
    da_seed: int = 2026,
) -> Iterator[None]:
    """在不改动上游 ``lerobot`` 源码的情况下，以作用域上下文为 ``lerobot_train`` 注入方案 A 钩子。"""
    from lerobot.scripts import lerobot_train

    orig_make_datasets = lerobot_train.make_train_eval_datasets
    orig_make_policy = lerobot_train.make_policy
    orig_save_checkpoint = lerobot_train.save_checkpoint
    orig_update_last_checkpoint = getattr(lerobot_train, "update_last_checkpoint", None)

    def _wrapped_make_train_eval_datasets(cfg: Any):
        if cfg.dataset.root is None:
            raise ValueError(
                "Scheme A training requires an explicit local --dataset.root pointing to the exported LeRobot V3 dir."
            )
        bundle = load_and_validate_scheme_a_metadata(
            cfg.dataset.root,
            expected_chunk_size=int(cfg.policy.chunk_size),
            domain_adapt_cfg=domain_adapt_cfg,
        )
        validate_train_pipeline_config(cfg, bundle)
        bundle_holder["bundle"] = bundle
        bundle_holder["cfg"] = cfg

        train_ds, eval_ds = orig_make_datasets(cfg)
        wrapped_train = SchemeAChunkAnchoredDataset(
            train_ds,
            bundle,
            domain_adapt_cfg=domain_adapt_cfg,
            deterministic_eval=False,
            da_seed=da_seed,
        )
        wrapped_eval = (
            SchemeAChunkAnchoredDataset(
                eval_ds,
                bundle,
                domain_adapt_cfg=domain_adapt_cfg,
                deterministic_eval=True,
                da_seed=da_seed,
            )
            if eval_ds is not None
            else None
        )
        _LOGGER.info(
            "Scheme A active: mode=%s state_format=%s chunk_size=%d train_frames=%d eval_frames=%s domain_adapt=%s",
            bundle.mode,
            bundle.expected_state_format,
            bundle.chunk_size,
            wrapped_train.num_frames,
            wrapped_eval.num_frames if wrapped_eval is not None else "none",
            domain_adapt_cfg is not None,
        )
        return wrapped_train, wrapped_eval

    def _wrapped_make_policy(*, cfg: Any, ds_meta: Any = None, **kwargs: Any):
        train_cfg = bundle_holder.get("cfg")
        is_resume = bool(getattr(train_cfg, "resume", False)) if train_cfg is not None else False
        if ds_meta is not None:
            reset_stale_pretrained_input_features_if_needed(cfg, ds_meta, is_resume=is_resume)

        pre_path = getattr(cfg, "pretrained_path", None)
        if pre_path is not None and not is_resume:
            _check_local_pretrained_weights_exist(pre_path)

        def _load_and_verify() -> Any:
            pol = orig_make_policy(cfg=cfg, ds_meta=ds_meta, **kwargs)
            if pre_path is not None and not is_resume:
                _verify_loaded_pretrained_weights(pol, pre_path)
            return pol

        return _load_policy_staggered(_load_and_verify)

    def _wrapped_save_checkpoint(checkpoint_dir: Path, step: int, *args: Any, **kwargs: Any):
        res = orig_save_checkpoint(checkpoint_dir, step, *args, **kwargs)
        bundle_holder["last_step"] = step
        bundle = bundle_holder.get("bundle")
        if bundle is not None and lerobot_train.is_main_process():
            save_scheme_a_checkpoint_metadata(
                Path(checkpoint_dir),
                bundle,
                step=step,
                domain_adapt_cfg=domain_adapt_cfg,
            )
        return res

    def _wrapped_update_last_checkpoint(checkpoint_dir: Path, *args: Any, **kwargs: Any):
        bundle = bundle_holder.get("bundle")
        if bundle is not None and lerobot_train.is_main_process():
            # 在 lerobot_train 创建 pretrained_model_ema 后再次落盘，确保 EMA 目录也带完整契约元数据
            save_scheme_a_checkpoint_metadata(
                Path(checkpoint_dir),
                bundle,
                step=bundle_holder.get("last_step"),
                domain_adapt_cfg=domain_adapt_cfg,
            )
        assert orig_update_last_checkpoint is not None
        return orig_update_last_checkpoint(checkpoint_dir, *args, **kwargs)

    lerobot_train.make_train_eval_datasets = _wrapped_make_train_eval_datasets
    lerobot_train.make_policy = _wrapped_make_policy
    lerobot_train.save_checkpoint = _wrapped_save_checkpoint
    if orig_update_last_checkpoint is not None:
        lerobot_train.update_last_checkpoint = _wrapped_update_last_checkpoint
    try:
        yield
    finally:
        lerobot_train.make_train_eval_datasets = orig_make_datasets
        lerobot_train.make_policy = orig_make_policy
        lerobot_train.save_checkpoint = orig_save_checkpoint
        if orig_update_last_checkpoint is not None:
            lerobot_train.update_last_checkpoint = orig_update_last_checkpoint
