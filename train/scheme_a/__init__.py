"""方案 A π0.5 微调核心包：在不改动上游 ``lerobot`` 源码的前提下绑定 20D 块锚定 SE(3) 契约。

单功能模块划分：
- ``metadata``：fail-fast 加载并校验 ``autolife_deploy_meta.json`` / ``pi05_chunk_anchored_stats.json`` / ``info.json``
- ``dataset``：``SchemeAChunkAnchoredDataset`` 实时 50 步 SE(3) 块锚定连乘与统计量注入
- ``feature_reset``：32D 预训练 ``input_features`` 重置为 20D 双臂特征
- ``pretrained_loader``：预训练权重防静默失败校验与 DDP 多卡错峰加载
- ``checkpoint_meta``：checkpoint 与 ``pretrained_model_ema`` 双目录元数据落盘
- ``lerobot_patch``：训练配置契约校验与 ``lerobot_train`` 作用域上下文补丁
- ``dry_run``：零 GPU 端到端预检（含独立 4x4 SE(3) 矩阵参考实现）
"""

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
    "inject_chunk_anchored_stats",
    "load_and_validate_scheme_a_metadata",
    "load_policy_staggered",
    "patch_lerobot_train_for_scheme_a",
    "reset_stale_pretrained_input_features_if_needed",
    "run_dry_run_check",
    "save_scheme_a_checkpoint_metadata",
    "validate_train_pipeline_config",
    "verify_loaded_pretrained_weights",
]
