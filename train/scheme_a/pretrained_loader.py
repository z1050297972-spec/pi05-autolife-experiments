"""预训练权重防静默失败严格校验与 DDP 多卡错峰加载钩子。"""

from __future__ import annotations

import gc
import logging
from pathlib import Path
from typing import Any

_LOGGER = logging.getLogger("train.pi05_scheme_a")


def check_local_pretrained_weights_exist(pre_path: Any) -> None:
    """加载前 fail-fast：LeRobot 0.6.2 ``PI05Policy.from_pretrained`` 会静默吞掉缺失的 ``model.safetensors``。"""
    p_dir = Path(str(pre_path)).expanduser()
    if p_dir.exists():
        wf = p_dir / "model.safetensors"
        if not wf.is_file() or wf.stat().st_size == 0:
            raise FileNotFoundError(
                f"Refusing training from local pretrained_path without non-empty model.safetensors: {wf}"
            )


def verify_loaded_pretrained_weights(pol: Any, pre_path: Any) -> None:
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


def load_policy_staggered(load_fn: Any) -> Any:
    """多卡 DDP/FSDP 下错峰逐 rank 加载 3.6B 权重并释放 CPU 内存，避免主机内存并发峰值 OOM-Kill。"""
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


_check_local_pretrained_weights_exist = check_local_pretrained_weights_exist
_verify_loaded_pretrained_weights = verify_loaded_pretrained_weights
_load_policy_staggered = load_policy_staggered

__all__ = [
    "check_local_pretrained_weights_exist",
    "load_policy_staggered",
    "verify_loaded_pretrained_weights",
]
