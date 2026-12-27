"""双爪桌面状态的位置、夹爪开度微噪。"""

from __future__ import annotations

import numpy as np
import torch

from policy_contract import (
    ARM_OFFSETS,
    resolve_effective_state_format,
)
from train.domain_adapt.config import AutolifeDomainAdaptConfig


def augment_state_20d(
    st: torch.Tensor,
    cfg: AutolifeDomainAdaptConfig,
    g: np.random.Generator,
    *,
    mode: str,
    state_format: str | None = None,
) -> torch.Tensor:
    """只扰动两手的桌面位置和开度，保留旋转。"""
    resolve_effective_state_format(mode, state_format, caller="augment_state_20d")
    st_np = st.detach().cpu().numpy().astype(np.float64, copy=True)

    # 保留训练复现所需的抽样顺序，先抽完位置噪声再抽夹爪噪声。
    if cfg.state_xyz_noise_std_m > 0.0:
        for offset in ARM_OFFSETS:
            st_np[offset : offset + 3] += g.normal(0.0, cfg.state_xyz_noise_std_m, size=3)
    if cfg.state_gripper_noise_std > 0.0:
        for offset in ARM_OFFSETS:
            st_np[offset + 9] = np.clip(
                st_np[offset + 9] + g.normal(0.0, cfg.state_gripper_noise_std), 0.0, cfg.state_gripper_max_open_m
            )

    return torch.from_numpy(st_np.astype(np.float32)).to(dtype=st.dtype, device=st.device)


__all__ = [
    "augment_state_20d",
]
