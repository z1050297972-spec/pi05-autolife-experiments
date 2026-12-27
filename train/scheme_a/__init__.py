"""方案 A π0.5 微调核心包：在不改动上游 ``lerobot`` 源码的前提下绑定 20D 块锚定 SE(3) 契约。"""

from __future__ import annotations

from train.scheme_a.checkpoint_meta import (
    CHECKPOINT_MODEL_SUBDIRS,
    save_scheme_a_checkpoint_metadata,
)
from train.scheme_a.dataset import (
    SchemeAChunkAnchoredDataset,
    compose_step_delta_tensor_to_chunk_anchored,
    inject_chunk_anchored_stats,
)
from train.scheme_a.dry_run import DEFAULT_PI05_BASE_SNAPSHOT, run_dry_run_check
from train.scheme_a.expert_fast_forward import enable_ampere_tf32_and_cudnn, install_expert_only_fast_forward
from train.scheme_a.feature_reset import reset_stale_pretrained_input_features_if_needed
from train.scheme_a.lerobot_patch import (
    patch_lerobot_train_for_scheme_a,
    validate_train_pipeline_config,
)
from train.scheme_a.metadata import (
    REQUIRED_STAT_KEYS,
    SchemeAMetadataBundle,
    load_and_validate_scheme_a_metadata,
)
from train.scheme_a.pretrained_loader import (
    check_local_pretrained_weights_exist,
    load_policy_staggered,
    verify_loaded_pretrained_weights,
)

__all__ = [
    "CHECKPOINT_MODEL_SUBDIRS",
    "DEFAULT_PI05_BASE_SNAPSHOT",
    "REQUIRED_STAT_KEYS",
    "SchemeAChunkAnchoredDataset",
    "SchemeAMetadataBundle",
    "check_local_pretrained_weights_exist",
    "compose_step_delta_tensor_to_chunk_anchored",
    "enable_ampere_tf32_and_cudnn",
    "inject_chunk_anchored_stats",
    "install_expert_only_fast_forward",
    "load_and_validate_scheme_a_metadata",
    "load_policy_staggered",
    "patch_lerobot_train_for_scheme_a",
    "reset_stale_pretrained_input_features_if_needed",
    "run_dry_run_check",
    "save_scheme_a_checkpoint_metadata",
    "validate_train_pipeline_config",
    "verify_loaded_pretrained_weights",
]
