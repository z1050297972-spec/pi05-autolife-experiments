"""头摄虚拟外参 SE(3) 微扰、20D ``observation.state`` 同步变换与统计量边界扩张。

严格保持原有数学公式与 RNG 调用顺序一字不差：
- ``umi_ego``（``canonical_c_e_star_20d``）：对左右手共享刚体旋转 ``dR`` 与平移 ``dp``（保持双爪相对位姿与局部动作 100% 不变），
  可选 xyz 中点 dropout 与独立本体感受微噪；
- ``umi``（``canonical_inter_hand_e_star_20d``）：严格锁定左爪 ``[0:9] = I_4``，跳过头摄系 SE(3) 变换与统计量扩张，
  仅对右爪相对位置 ``[10:13]`` 与双夹爪 ``[9, 19]`` 施加小幅本体微噪。
"""

from __future__ import annotations

import math
from typing import Mapping

import numpy as np
import torch

from relative_pose.contract_20d import VALID_STATE_MODES
from relative_pose.inter_hand_state import IDENTITY_POSE9D_F64
from se3_math.euler_rpy import rpy_to_rotmat
from se3_math.rot6d import rot6d_col_major_to_rotmat, rotmat_to_rot6d_col_major
from train.domain_adapt.config import AutolifeDomainAdaptConfig


def expand_state_stats_for_domain_adapt(
    state_stats: Mapping[str, np.ndarray],
    cfg: AutolifeDomainAdaptConfig,
    *,
    mode: str = "umi_ego",
) -> dict[str, np.ndarray]:
    """返回同步扩张后的 ``observation.state`` 统计量副本（纯 ``umi`` 模式下原样拷贝不扩张）。"""
    if mode not in VALID_STATE_MODES:
        raise ValueError(f"Unsupported mode={mode!r} for expand_state_stats_for_domain_adapt.")
    out = {k: np.array(v, copy=True) for k, v in state_stats.items()}
    if mode == "umi":
        return out
    lo_d = np.array([cfg.stats_dx_expand_m[0], cfg.stats_dy_expand_m[0], cfg.stats_dz_expand_m[0]], dtype=np.float64)
    hi_d = np.array([cfg.stats_dx_expand_m[1], cfg.stats_dy_expand_m[1], cfg.stats_dz_expand_m[1]], dtype=np.float64)
    mean_d = 0.5 * (lo_d + hi_d) * cfg.state_shift_prob

    for offset in (0, 10):
        sl = slice(offset, offset + 3)
        if "min" in out:
            out["min"][sl] = out["min"][sl] + lo_d
        if "q01" in out:
            out["q01"][sl] = out["q01"][sl] + lo_d
        if "q10" in out:
            out["q10"][sl] = out["q10"][sl] + 0.5 * lo_d
        if "mean" in out:
            out["mean"][sl] = out["mean"][sl] + mean_d
        if "q50" in out:
            out["q50"][sl] = out["q50"][sl] + mean_d
        if "q90" in out:
            out["q90"][sl] = out["q90"][sl] + 0.5 * hi_d
        if "q99" in out:
            out["q99"][sl] = out["q99"][sl] + hi_d
        if "max" in out:
            out["max"][sl] = out["max"][sl] + hi_d
        if "std" in out:
            extra_var = ((hi_d - lo_d) ** 2) / 12.0 * cfg.state_shift_prob
            out["std"][sl] = np.sqrt(np.maximum(out["std"][sl] ** 2 + extra_var, 1e-12))

        if cfg.stats_rot6d_expand > 0.0:
            rsl = slice(offset + 3, offset + 9)
            pad = float(cfg.stats_rot6d_expand)
            if "min" in out:
                out["min"][rsl] = np.clip(out["min"][rsl] - pad, -1.0, 1.0)
            if "q01" in out:
                out["q01"][rsl] = np.clip(out["q01"][rsl] - pad, -1.0, 1.0)
            if "q99" in out:
                out["q99"][rsl] = np.clip(out["q99"][rsl] + pad, -1.0, 1.0)
            if "max" in out:
                out["max"][rsl] = np.clip(out["max"][rsl] + pad, -1.0, 1.0)
    return out


def _augment_state_20d(
    st: torch.Tensor,
    cfg: AutolifeDomainAdaptConfig,
    g: np.random.Generator,
    *,
    mode: str,
) -> torch.Tensor:
    """对 20D 本体状态施加虚拟外参 SE(3) 微扰与本体微噪（严格保持原公式与 RNG 顺序）。"""
    st_np = st.detach().cpu().numpy().astype(np.float64, copy=True)

    if mode == "umi":
        st_np[0:9] = IDENTITY_POSE9D_F64
        if cfg.state_xyz_noise_std_m > 0.0:
            st_np[10:13] += g.normal(0.0, cfg.state_xyz_noise_std_m, size=3)
        if cfg.state_gripper_noise_std > 0.0:
            st_np[9] = float(np.clip(st_np[9] + g.normal(0.0, cfg.state_gripper_noise_std), 0.0, 1.0))
            st_np[19] = float(np.clip(st_np[19] + g.normal(0.0, cfg.state_gripper_noise_std), 0.0, 1.0))
    else:
        if float(g.random()) < cfg.state_rot_prob:
            dR = rpy_to_rotmat(
                *(math.radians(float(g.uniform(-lim, lim))) for lim in cfg.state_rot_deg_xyz[:3])
            )
            for offset in (0, 10):
                st_np[offset : offset + 3] = dR @ st_np[offset : offset + 3]
                R_cur = rot6d_col_major_to_rotmat(st_np[offset + 3 : offset + 9])
                st_np[offset + 3 : offset + 9] = rotmat_to_rot6d_col_major(dR @ R_cur)

        if cfg.state_xyz_dropout_prob > 0.0 and float(g.random()) < cfg.state_xyz_dropout_prob:
            st_np[0:3] = np.asarray(cfg.state_xyz_dropout_left_m, dtype=np.float64)
            st_np[10:13] = np.asarray(cfg.state_xyz_dropout_right_m, dtype=np.float64)
        else:
            if float(g.random()) < cfg.state_shift_prob:
                dp = np.array(
                    [
                        float(g.uniform(*cfg.state_dx_range_m)),
                        float(g.uniform(*cfg.state_dy_range_m)),
                        float(g.uniform(*cfg.state_dz_range_m)),
                    ],
                    dtype=np.float64,
                )
                st_np[0:3] += dp
                st_np[10:13] += dp

            if cfg.state_xyz_noise_std_m > 0.0:
                st_np[0:3] += g.normal(0.0, cfg.state_xyz_noise_std_m, size=3)
                st_np[10:13] += g.normal(0.0, cfg.state_xyz_noise_std_m, size=3)

        if cfg.state_gripper_noise_std > 0.0:
            st_np[9] = float(np.clip(st_np[9] + g.normal(0.0, cfg.state_gripper_noise_std), 0.0, 1.0))
            st_np[19] = float(np.clip(st_np[19] + g.normal(0.0, cfg.state_gripper_noise_std), 0.0, 1.0))

    return torch.from_numpy(st_np.astype(np.float32)).to(dtype=st.dtype, device=st.device)


augment_state_20d = _augment_state_20d

__all__ = [
    "_augment_state_20d",
    "augment_state_20d",
    "expand_state_stats_for_domain_adapt",
]
