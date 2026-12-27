#!/usr/bin/env python3
"""π0.5 块锚定微调训练 CLI 入口（对齐 20D 块锚定 SE(3) 契约与 LeRobot 0.6.2）。"""

from __future__ import annotations

import argparse
import json
import logging
import os
from pathlib import Path
import sys
from typing import Any

# 默认开启离线模式，避免本机 Clash socks:// 代理在加载本地 HF 缓存（pi05_base / PaliGemma tokenizer）时触发 httpx 异常。
if "--allow-online" not in sys.argv:
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

if __package__ in (None, ""):
    _root = next(
        (
            p
            for p in Path(__file__).resolve().parents
            if (p / "pyproject.toml").is_file() or (p / "config" / "virtual_camera.yaml").is_file()
        ),
        Path(__file__).resolve().parents[2],
    )
    for _sub in ("robot_ops", "policy", "embodiment", "core", ""):
        _cand = _root / _sub if _sub else _root
        if _cand.is_dir() and str(_cand) not in sys.path:
            sys.path.insert(0, str(_cand))

from train.domain_adapt import (
    AutolifeDomainAdaptConfig,
    add_domain_adapt_cli_args,
    apply_autolife_domain_adapt_sample,
    make_domain_adapt_config,
)
from train.chunk_anchored import (
    ChunkAnchoredDataset,
    ChunkAnchoredMetadataBundle,
    DEFAULT_PI05_BASE_SNAPSHOT,
    REQUIRED_STAT_KEYS,
    check_local_pretrained_weights_exist,
    compose_step_delta_tensor_to_chunk_anchored,
    inject_chunk_anchored_stats,
    load_and_validate_chunk_anchored_metadata,
    load_policy_staggered,
    patch_lerobot_train_for_chunk_anchored,
    reset_stale_pretrained_input_features_if_needed,
    run_dry_run_check,
    save_chunk_anchored_checkpoint_metadata,
    validate_train_pipeline_config,
    verify_loaded_pretrained_weights,
)

__all__ = [
    "AutolifeDomainAdaptConfig",
    "ChunkAnchoredDataset",
    "ChunkAnchoredMetadataBundle",
    "DEFAULT_PI05_BASE_SNAPSHOT",
    "REQUIRED_STAT_KEYS",
    "apply_autolife_domain_adapt_sample",
    "check_local_pretrained_weights_exist",
    "compose_step_delta_tensor_to_chunk_anchored",
    "inject_chunk_anchored_stats",
    "load_and_validate_chunk_anchored_metadata",
    "load_policy_staggered",
    "main",
    "make_domain_adapt_config",
    "patch_lerobot_train_for_chunk_anchored",
    "reset_stale_pretrained_input_features_if_needed",
    "run_dry_run_check",
    "save_chunk_anchored_checkpoint_metadata",
    "validate_train_pipeline_config",
    "verify_loaded_pretrained_weights",
]


def _strip_wrapper_flags(argv: list[str]) -> tuple[argparse.Namespace, list[str]]:
    parser = argparse.ArgumentParser(
        description="pi0.5 fine-tuning wrapper (SE(3) chunk-anchored online composition + stats injection).",
        add_help=False,
    )
    parser.add_argument("--dry-run-check", action="store_true", help="零 GPU 预检数据集、块锚定连乘与 20D processor")
    parser.add_argument("--dataset-root", type=Path, default=None, help="--dry-run-check 使用的数据集目录")
    parser.add_argument("--pretrained-path", type=Path, default=None, help="--dry-run-check 使用的预训练模型目录")
    parser.add_argument("--chunk-size", type=int, default=50, help="--dry-run-check 期望 chunk_size（默认 50）")
    parser.add_argument("--allow-online", action="store_true", help="允许联网访问 HuggingFace Hub（默认强制离线）")
    add_domain_adapt_cli_args(parser)
    parser.add_argument("--wrapper-help", action="store_true", help="显示包装脚本帮助并退出")
    return parser.parse_known_args(argv)


def main(argv: list[str] | None = None) -> int:
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    ns, remaining = _strip_wrapper_flags(raw_argv)

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    if ns.wrapper_help or (not raw_argv):
        print(
            "Usage:\n"
            "  1) Dry-run verification (no GPU needed):\n"
            "     python policy/train/train_pi05.py --dry-run-check --dataset-root /path/to/lerobot_pi05\n"
            "  2) Launch pi0.5 chunk-anchored fine-tuning (passes remaining flags to lerobot_train):\n"
            "     python policy/train/train_pi05.py \\\n"
            "       --dataset.repo_id=local/my_task --dataset.root=/path/to/lerobot_pi05 \\\n"
            f"       --policy.path={DEFAULT_PI05_BASE_SNAPSHOT} \\\n"
            "       --policy.device=cuda --policy.dtype=bfloat16 --policy.gradient_checkpointing=true \\\n"
            "       --policy.train_expert_only=true --policy.use_relative_actions=false --policy.push_to_hub=false \\\n"
            "       --batch_size=4 --steps=10000 --output_dir=/path/to/out\n"
        )
        return 0

    da_cfg = make_domain_adapt_config(ns.autolife_da_preset) if ns.autolife_domain_adapt else None

    if ns.dry_run_check:
        if ns.dataset_root is None:
            raise SystemExit("ERROR: --dry-run-check requires --dataset-root <path>")
        report = run_dry_run_check(
            ns.dataset_root,
            pretrained_path=ns.pretrained_path,
            chunk_size=ns.chunk_size,
            domain_adapt_cfg=da_cfg,
        )
        print(json.dumps(report, indent=2, ensure_ascii=False))
        return 0

    from lerobot.scripts import lerobot_train

    bundle_holder: dict[str, Any] = {}
    orig_sys_argv = sys.argv[:]
    sys.argv = [orig_sys_argv[0], *remaining]
    try:
        with patch_lerobot_train_for_chunk_anchored(
            bundle_holder,
            domain_adapt_cfg=da_cfg,
            da_seed=ns.autolife_da_seed,
        ):
            lerobot_train.main()
    finally:
        sys.argv = orig_sys_argv
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
