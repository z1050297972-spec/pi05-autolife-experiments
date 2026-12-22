"""方案 A π0.5 微调：在不改动上游 ``lerobot`` 源码的前提下绑定 Stage 3 块锚定 SE(3) 契约。

模块划分（依赖自上而下）：

- ``metadata``：fail-fast 加载并校验 ``autolife_deploy_meta.json`` / ``pi05_chunk_anchored_stats.json`` / ``info.json``
- ``dataset``：数据集包装（读窗时单步增量 → 块锚定连乘、块锚定统计量注入、可选域适应）
- ``lerobot_patch``：训练配置校验、32D 预训练特征重置、checkpoint 元数据落盘与 ``lerobot_train`` 作用域钩子
- ``dry_run``：零 GPU 端到端预检

命令行入口见 ``train/train_pi05_scheme_a.py``。
"""

from train.scheme_a.dataset import (
    SchemeAChunkAnchoredDataset,
    compose_step_delta_tensor_to_chunk_anchored,
    inject_chunk_anchored_stats,
)
from train.scheme_a.dry_run import DEFAULT_PI05_BASE_SNAPSHOT, run_dry_run_check
from train.scheme_a.lerobot_patch import (
    patch_lerobot_train_for_scheme_a,
    reset_stale_pretrained_input_features_if_needed,
    save_scheme_a_checkpoint_metadata,
    validate_train_pipeline_config,
)
from train.scheme_a.metadata import (
    REQUIRED_STAT_KEYS,
    SchemeAMetadataBundle,
    load_and_validate_scheme_a_metadata,
)

__all__ = [
    "DEFAULT_PI05_BASE_SNAPSHOT",
    "REQUIRED_STAT_KEYS",
    "SchemeAChunkAnchoredDataset",
    "SchemeAMetadataBundle",
    "compose_step_delta_tensor_to_chunk_anchored",
    "inject_chunk_anchored_stats",
    "load_and_validate_scheme_a_metadata",
    "patch_lerobot_train_for_scheme_a",
    "reset_stale_pretrained_input_features_if_needed",
    "run_dry_run_check",
    "save_scheme_a_checkpoint_metadata",
    "validate_train_pipeline_config",
]
