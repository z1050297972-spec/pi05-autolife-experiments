"""20D 块锚定 ``lerobot_train`` 配置契约校验与作用域钩子上下文管理器。"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
import logging
from pathlib import Path
from typing import Any

from se3_math import as_finite_int
from train.chunk_anchored.checkpoint_meta import (
    CHECKPOINT_MODEL_SUBDIRS,
    save_chunk_anchored_checkpoint_metadata,
)
from train.chunk_anchored.dataset import ChunkAnchoredDataset
from train.chunk_anchored.expert_fast_forward import install_expert_only_fast_forward
from train.chunk_anchored.feature_reset import reset_stale_pretrained_input_features_if_needed
from train.chunk_anchored.metadata import (
    ChunkAnchoredMetadataBundle,
    load_and_validate_chunk_anchored_metadata,
)
from train.chunk_anchored.pretrained_loader import (
    check_local_pretrained_weights_exist,
    load_policy_staggered,
    verify_loaded_pretrained_weights,
)
from train.domain_adapt import AutolifeDomainAdaptConfig

_LOGGER = logging.getLogger("train.pi05_chunk_anchored")


def validate_train_pipeline_config(cfg: Any, bundle: ChunkAnchoredMetadataBundle) -> None:
    """在启动训练前强校验 ``TrainPipelineConfig`` 与 20D 块锚定契约完全一致。"""
    policy_cfg = cfg.policy
    if policy_cfg is None:
        raise ValueError("TrainPipelineConfig.policy must be set (pi05) for chunk-anchored training.")
    if getattr(policy_cfg, "type", None) != "pi05":
        raise ValueError(
            f"Chunk-anchored training wrapper targets policy.type='pi05', got {getattr(policy_cfg, 'type', None)!r}."
        )
    if bool(getattr(policy_cfg, "use_relative_actions", False)):
        # 20D 动作已是规范指尖系 E* 下的局部 SE(3) 增量，二次相对化会破坏目标
        raise ValueError(
            "policy.use_relative_actions MUST be False for canonical 20D chunk-anchored training! "
            "Actions are already local SE(3) deltas in canonical fingertip frame E*; "
            "enabling LeRobot's additive RelativeActionsProcessorStep would corrupt SE(3) targets."
        )
    cfg_chunk_size = as_finite_int(getattr(policy_cfg, "chunk_size", -1), "policy.chunk_size")
    if cfg_chunk_size != bundle.chunk_size:
        raise ValueError(
            f"policy.chunk_size={cfg_chunk_size} != "
            f"dataset chunk_size={bundle.chunk_size} (pi05_chunk_anchored_stats.json)."
        )
    empty_cams = as_finite_int(getattr(policy_cfg, "empty_cameras", 0), "policy.empty_cameras")
    if empty_cams != bundle.expected_empty_cameras:
        raise ValueError(
            f"policy.empty_cameras={empty_cams} mismatches dataset mode={bundle.mode!r} "
            f"(expected empty_cameras={bundle.expected_empty_cameras})."
        )
    if bool(getattr(cfg.dataset, "streaming", False)):
        raise ValueError(
            "dataset.streaming=true is not supported by ChunkAnchoredDataset; "
            "use local map-style LeRobotDataset (streaming=false)."
        )


@contextmanager
def patch_lerobot_train_for_chunk_anchored(
    bundle_holder: dict[str, Any],
    *,
    domain_adapt_cfg: AutolifeDomainAdaptConfig | None = None,
    da_seed: int = 2026,
) -> Iterator[None]:
    """在不改动上游 ``lerobot`` 源码的情况下，以作用域上下文为 ``lerobot_train`` 注入块锚定训练钩子。"""
    seed = as_finite_int(da_seed, "da_seed")
    from lerobot.scripts import lerobot_train

    orig_make_datasets = lerobot_train.make_train_eval_datasets
    orig_make_policy = lerobot_train.make_policy
    orig_save_checkpoint = lerobot_train.save_checkpoint
    orig_update_last_checkpoint = lerobot_train.update_last_checkpoint

    def _wrapped_make_train_eval_datasets(cfg: Any):
        if cfg.dataset.root is None:
            raise ValueError(
                "Chunk-anchored training requires an explicit local --dataset.root pointing to the exported LeRobot V3 dir."
            )
        bundle = load_and_validate_chunk_anchored_metadata(
            cfg.dataset.root,
            expected_chunk_size=as_finite_int(cfg.policy.chunk_size, "policy.chunk_size"),
        )
        validate_train_pipeline_config(cfg, bundle)
        bundle_holder["bundle"] = bundle
        bundle_holder["cfg"] = cfg

        train_ds, eval_ds = orig_make_datasets(cfg)
        wrapped_train = ChunkAnchoredDataset(
            train_ds,
            bundle,
            domain_adapt_cfg=domain_adapt_cfg,
            deterministic_eval=False,
            da_seed=seed,
        )
        wrapped_eval = (
            ChunkAnchoredDataset(
                eval_ds,
                bundle,
                domain_adapt_cfg=domain_adapt_cfg,
                deterministic_eval=True,
                da_seed=seed,
            )
            if eval_ds is not None
            else None
        )
        _LOGGER.info(
            "Chunk-anchored training active: mode=%s state_format=%s chunk_size=%d train_frames=%d eval_frames=%s domain_adapt=%s",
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
            check_local_pretrained_weights_exist(pre_path)

        def _load_and_verify() -> Any:
            pol = orig_make_policy(cfg=cfg, ds_meta=ds_meta, **kwargs)
            if pre_path is not None and not is_resume:
                verify_loaded_pretrained_weights(pol, pre_path)
            install_expert_only_fast_forward(pol)
            return pol

        return load_policy_staggered(_load_and_verify)

    def _write_metadata(checkpoint_dir: Path, *, ema_only: bool = False) -> None:
        bundle = bundle_holder.get("bundle")
        if bundle is not None and lerobot_train.is_main_process():
            save_chunk_anchored_checkpoint_metadata(
                checkpoint_dir, bundle, step=bundle_holder.get("last_step"),
                domain_adapt_cfg=domain_adapt_cfg, ema_only=ema_only,
            )

    def _wrapped_save_checkpoint(checkpoint_dir: Path, step: int, *args: Any, **kwargs: Any):
        res = orig_save_checkpoint(checkpoint_dir, step, *args, **kwargs)
        bundle_holder["last_step"] = step
        _write_metadata(Path(checkpoint_dir))
        return res

    def _wrapped_update_last_checkpoint(checkpoint_dir: Path, *args: Any, **kwargs: Any):
        # LeRobot 在 save_checkpoint 返回后才写 EMA 副本。
        if (Path(checkpoint_dir) / CHECKPOINT_MODEL_SUBDIRS[1]).is_dir():
            _write_metadata(Path(checkpoint_dir), ema_only=True)
        return orig_update_last_checkpoint(checkpoint_dir, *args, **kwargs)

    lerobot_train.make_train_eval_datasets = _wrapped_make_train_eval_datasets
    lerobot_train.make_policy = _wrapped_make_policy
    lerobot_train.save_checkpoint = _wrapped_save_checkpoint
    lerobot_train.update_last_checkpoint = _wrapped_update_last_checkpoint
    try:
        yield
    finally:
        lerobot_train.make_train_eval_datasets = orig_make_datasets
        lerobot_train.make_policy = orig_make_policy
        lerobot_train.save_checkpoint = orig_save_checkpoint
        lerobot_train.update_last_checkpoint = orig_update_last_checkpoint


__all__ = [
    "patch_lerobot_train_for_chunk_anchored",
    "reset_stale_pretrained_input_features_if_needed",
    "save_chunk_anchored_checkpoint_metadata",
    "validate_train_pipeline_config",
]
