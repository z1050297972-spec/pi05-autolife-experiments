"""20D 块锚定数据集包装：读窗时把 ``(H, 20)`` 单步增量连乘为块锚定 SE(3) 标签，并注入块锚定统计量。"""

from __future__ import annotations

from collections.abc import Mapping
import logging
import os
import time
from typing import Any

import numpy as np
import torch

from gripper_mapping import DEFAULT_PIKA_MAX_OPEN_M
from policy_contract import compose_step_deltas_to_chunk_anchored
from se3_math import (
    as_finite_float,
    as_finite_int,
    as_positive_int,
    as_real_numeric_array,
    as_strict_bool,
)
from train.domain_adapt import (
    AutolifeDomainAdaptConfig,
    apply_autolife_domain_adapt_sample,
)
from train.chunk_anchored.metadata import ChunkAnchoredMetadataBundle, effective_domain_adapt_config

_LOGGER = logging.getLogger("train.pi05_chunk_anchored")


def inject_chunk_anchored_stats(
    dataset_meta: Any,
    bundle: ChunkAnchoredMetadataBundle,
    *,
    state_parity_atol: float = 1e-4,
) -> None:
    """将 ``dataset.meta.stats['action']``（及 ``observation.state``）替换为 20D 块锚定统计量。"""
    tol = as_finite_float(state_parity_atol, "state_parity_atol", min_val=0.0)
    if getattr(dataset_meta, "stats", None) is None:
        dataset_meta.stats = {}
    existing_state = dataset_meta.stats.get("observation.state")
    if isinstance(existing_state, Mapping) and "min" in existing_state and "max" in existing_state:
        for k in ("min", "max", "mean"):
            if k not in existing_state:
                continue
            diff = float(
                np.max(
                    np.abs(
                        np.asarray(existing_state[k], dtype=np.float64)
                        - bundle.chunk_stats_numpy["observation.state"][k]
                    )
                )
            )
            if diff > tol:
                _LOGGER.warning(
                    "observation.state.%s differs between stats.json and pi05_chunk_anchored_stats.json "
                    "(max_abs_diff=%.3e); overriding with pi05_chunk_anchored_stats.json.",
                    k,
                    diff,
                )
    for feature_key in ("observation.state", "action"):
        dataset_meta.stats[feature_key] = {
            k: v.copy() for k, v in bundle.chunk_stats_numpy[feature_key].items()
        }


def compose_step_delta_tensor_to_chunk_anchored(
    step_actions: Any,
    *,
    expected_chunk_size: int | None = None,
    max_open_m: float = DEFAULT_PIKA_MAX_OPEN_M,
) -> Any:
    """将单个 ``(H, 20)`` 或批量 ``(B, H, 20)`` 单步增量张量在 SE(3) 上实时连乘为块锚定增量。"""
    is_tensor = isinstance(step_actions, torch.Tensor)
    if is_tensor:
        orig_device = step_actions.device
        orig_dtype = step_actions.dtype
        raw_arr: Any = step_actions.detach().cpu().numpy()
    else:
        orig_device = None
        orig_dtype = None
        raw_arr = step_actions

    arr = as_real_numeric_array(raw_arr, "step_actions", dtype=None)
    if arr.ndim not in (2, 3) or arr.shape[-1] != 20:
        raise ValueError(
            f"Chunk-anchored dataset expects 2D (H, 20) or 3D (B, H, 20) action step_deltas, got shape {arr.shape}."
        )
    if expected_chunk_size is not None:
        chunk_len = as_positive_int(expected_chunk_size, "expected_chunk_size")
        if arr.shape[-2] != chunk_len:
            raise ValueError(
                f"Action chunk length {arr.shape[-2]} != expected_chunk_size {chunk_len}."
            )

    composed = compose_step_deltas_to_chunk_anchored(
        arr, clip_gripper=False, max_open_m=max_open_m
    ).astype(np.float32, copy=False)
    if not is_tensor:
        return composed
    out = torch.from_numpy(np.ascontiguousarray(composed))
    if orig_dtype is not None and out.dtype != orig_dtype:
        out = out.to(dtype=orig_dtype)
    if orig_device is not None and orig_device.type != "cpu":
        out = out.to(device=orig_device)
    return out


class ChunkAnchoredDataset:
    """在 LeRobotDataset 读窗边界即时把 ``(H, 20)`` 单步增量连乘为块锚定 SE(3) 标签的轻量包装器。"""

    def __init__(
        self,
        base_dataset: Any,
        bundle: ChunkAnchoredMetadataBundle,
        *,
        action_key: str = "action",
        domain_adapt_cfg: AutolifeDomainAdaptConfig | None = None,
        deterministic_eval: bool = False,
        da_seed: int = 2026,
    ) -> None:
        self.base_dataset = base_dataset
        self.bundle = bundle
        self.action_key = action_key
        self.domain_adapt_cfg = effective_domain_adapt_config(bundle, domain_adapt_cfg)
        self.deterministic_eval = as_strict_bool(deterministic_eval, "deterministic_eval")
        self.da_seed = as_finite_int(da_seed, "da_seed")
        self._worker_rng: np.random.Generator | None = None
        self._worker_rng_pid: int | None = None
        if hasattr(base_dataset, "meta"):
            inject_chunk_anchored_stats(base_dataset.meta, bundle)

    def _get_rng(self) -> np.random.Generator:
        """按 (种子, 进程, DataLoader worker, 时间) 为每个 worker 进程惰性创建独立随机数发生器。"""
        pid = os.getpid()
        if self._worker_rng is None or self._worker_rng_pid != pid:
            winfo = torch.utils.data.get_worker_info()
            wid = int(winfo.id) if winfo is not None else 0
            ss = np.random.SeedSequence([self.da_seed, pid, wid, time.time_ns() & 0xFFFFFFFF])
            self._worker_rng = np.random.default_rng(ss)
            self._worker_rng_pid = pid
        return self._worker_rng

    def __len__(self) -> int:
        return len(self.base_dataset)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        item = self.base_dataset[idx]
        if self.action_key not in item:
            raise KeyError(
                f"Sample {idx} missing required action key {self.action_key!r}; keys={list(item.keys())}"
            )
        composed = compose_step_delta_tensor_to_chunk_anchored(
            item[self.action_key],
            expected_chunk_size=self.bundle.chunk_size,
            max_open_m=self.bundle.gripper_max_open_m,
        )
        out = dict(item)
        out[self.action_key] = composed
        if self.domain_adapt_cfg is not None:
            out = apply_autolife_domain_adapt_sample(
                out,
                self.domain_adapt_cfg,
                rng=None if self.deterministic_eval else self._get_rng(),
                deterministic_eval=self.deterministic_eval,
                mode=self.bundle.mode,
                state_format=self.bundle.expected_state_format,
            )
        return out

    def __getattr__(self, name: str) -> Any:
        # 禁止代理 dunder 特殊方法，防止 pickle / deepcopy 在 __init__ 完成前陷入递归
        if name.startswith("__") and name.endswith("__"):
            raise AttributeError(name)
        base = self.__dict__.get("base_dataset")
        if base is None:
            raise AttributeError(name)
        return getattr(base, name)


__all__ = [
    "ChunkAnchoredDataset",
    "compose_step_delta_tensor_to_chunk_anchored",
    "inject_chunk_anchored_stats",
]
