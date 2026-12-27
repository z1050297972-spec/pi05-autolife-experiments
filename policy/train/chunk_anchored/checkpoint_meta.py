"""训练 checkpoint 与 ``pretrained_model_ema`` 双目录部署契约元数据落盘。"""

from __future__ import annotations

from dataclasses import asdict
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil

from policy_contract import (
    EXPECTED_ACTION_CHUNK_REPRESENTATION,
    EXPECTED_ACTION_SEMANTICS,
)
from se3_math import as_finite_int
from train.domain_adapt import AutolifeDomainAdaptConfig
from train.chunk_anchored.metadata import ChunkAnchoredMetadataBundle, effective_domain_adapt_config

CHECKPOINT_MODEL_SUBDIRS: tuple[str, str] = ("pretrained_model", "pretrained_model_ema")


def save_chunk_anchored_checkpoint_metadata(
    checkpoint_dir: Path,
    bundle: ChunkAnchoredMetadataBundle,
    *,
    step: int | None = None,
    ema_only: bool = False,
    domain_adapt_cfg: AutolifeDomainAdaptConfig | None = None,
) -> list[Path]:
    """将 ``autolife_deploy_meta.json`` 与 ``pi05_training_meta.json`` 同步写入 ``pretrained_model`` 与 ``pretrained_model_ema``。"""
    validated_step = None if step is None else as_finite_int(step, "step", min_val=0)
    written: list[Path] = []
    domain_adapt_cfg = effective_domain_adapt_config(bundle, domain_adapt_cfg)
    train_meta = {
        "wrapper": "train_pi05_chunk_anchored_v1",
        "saved_at_utc": datetime.now(timezone.utc).isoformat(),
        "step": validated_step,
        "dataset_root": str(bundle.dataset_root),
        "mode": bundle.mode,
        "expected_state_format": bundle.expected_state_format,
        "table_axes": bundle.deploy_meta["table_axes"],
        "table_fingerprint": bundle.deploy_meta["table_fingerprint"],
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
            "verify inference/robot/safety_adapter.py uses expected_state_format and synced to AutoLife 310 before live rollout",
        ],
    }
    for sub in (CHECKPOINT_MODEL_SUBDIRS[1:] if ema_only else CHECKPOINT_MODEL_SUBDIRS):
        target_dir = Path(checkpoint_dir) / sub
        if not target_dir.is_dir():
            continue
        dst_deploy = target_dir / "autolife_deploy_meta.json"
        shutil.copy2(bundle.deploy_meta_path, dst_deploy)
        dst_train = target_dir / "pi05_training_meta.json"
        dst_train.write_text(json.dumps(train_meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        written.extend([dst_deploy, dst_train])
    return written


__all__ = [
    "CHECKPOINT_MODEL_SUBDIRS",
    "save_chunk_anchored_checkpoint_metadata",
]
