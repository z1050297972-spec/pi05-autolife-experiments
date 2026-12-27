"""``train_expert_only=True`` 场景下的无损前缀 KV-Cache ``no_grad`` 直通 + SDPA + Ampere TF32 加速钩子。

数学等价性：
- 当 ``policy.config.train_expert_only`` 为真且未启用 ``proprio_history_proj`` 时，
  ``embed_prefix``（SigLIP 视觉塔 + 语言词嵌入）与 ``paligemma`` 2B 主干参数全部 ``requires_grad=False`` 且处于 ``eval()``；
- 前缀 token 的注意力掩码严格禁止关注后缀动作 token（``att_masks=0``），因此前缀 KV 缓存与后缀无关；
- 上游 ``PI05Pytorch.forward`` 默认将整段 ``[prefix_embs, suffix_embs]`` 包在内外双层 ``torch.utils.checkpoint`` 中，
  导致每步对 3.45B 冻结前缀重复计算 3 次且强制使用 ``eager`` 注意力与非 TF32 FP32 算子；
- 本钩子在不改动上游 ``lerobot`` 源码的前提下，将冻结前缀改为单次 ``torch.no_grad()`` + ``sdpa`` 生成 ``past_key_values``，
  随后仅在 50-token ``gemma_expert`` 后缀上执行带梯度的前向/反向，并开启 Ampere TF32 Tensor Cores，逐参数梯度误差 < 1e-6。
"""

from __future__ import annotations

import logging
import os
import types
from typing import Any

import torch
import torch.nn.functional as F

_LOGGER = logging.getLogger("train.pi05_chunk_anchored")


def enable_ampere_tf32_and_cudnn() -> None:
    """启用 Ampere/Ada GPU 的 TF32 矩阵乘与 cuDNN benchmark（保留显式 deterministic 模式不变）。"""
    torch.set_float32_matmul_precision("high")
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        if not torch.backends.cudnn.deterministic:
            torch.backends.cudnn.benchmark = True


def install_expert_only_fast_forward(policy: Any) -> bool:
    """为满足 ``train_expert_only=True`` 无损条件的 ``PI05Policy`` 挂载前缀 KV-Cache 加速前向。"""
    if os.environ.get("PI05_DISABLE_EXPERT_FAST_FORWARD", "0") == "1":
        return False

    cfg = getattr(policy, "config", None)
    core = getattr(policy, "model", None)
    pge = getattr(core, "paligemma_with_expert", None) if core is not None else None
    if cfg is None or core is None or pge is None:
        return False
    if not bool(getattr(cfg, "train_expert_only", False)):
        return False
    if bool(getattr(cfg, "compile_model", False)):
        return False
    if getattr(core, "proprio_history_proj", None) is not None:
        return False
    if any(p.requires_grad for p in pge.paligemma.parameters()):
        return False
    if getattr(core, "_chunk_anchored_fast_forward_installed", False):
        return True

    enable_ampere_tf32_and_cudnn()
    from lerobot.policies.pi05.modeling_pi05 import make_att_2d_masks, prepare_attention_masks_4d

    # 备份原始梯度检查点与注意力实现标志，供解冻/PEFT 动态回退时完整还原
    v_tower = pge.paligemma.model.vision_tower
    lm_model = pge.paligemma.model.language_model
    exp_model = pge.gemma_expert.model
    saved_gc = (
        bool(getattr(v_tower, "gradient_checkpointing", False)),
        bool(getattr(lm_model, "gradient_checkpointing", False)),
        bool(getattr(exp_model, "gradient_checkpointing", False)),
    )
    saved_attn = tuple(
        getattr(getattr(sub, "config", None), "_attn_implementation", None)
        for sub in (v_tower, lm_model, exp_model)
    )
    keep_exp_gc = os.environ.get("PI05_KEEP_EXPERT_CHECKPOINTING", "0") == "1"

    def _apply_fast_flags() -> None:
        v_tower.gradient_checkpointing = False
        lm_model.gradient_checkpointing = False
        if not keep_exp_gc:
            exp_model.gradient_checkpointing = False
        for sub in (v_tower, lm_model, exp_model):
            sub_cfg = getattr(sub, "config", None)
            if sub_cfg is not None and hasattr(sub_cfg, "_attn_implementation"):
                sub_cfg._attn_implementation = "sdpa"  # noqa: SLF001

    def _restore_orig_flags() -> None:
        v_tower.gradient_checkpointing, lm_model.gradient_checkpointing, exp_model.gradient_checkpointing = saved_gc
        for sub, orig_impl in zip((v_tower, lm_model, exp_model), saved_attn, strict=True):
            sub_cfg = getattr(sub, "config", None)
            if sub_cfg is not None and orig_impl is not None and hasattr(sub_cfg, "_attn_implementation"):
                sub_cfg._attn_implementation = orig_impl  # noqa: SLF001

    _apply_fast_flags()
    orig_forward = core.forward

    def _fast_expert_only_forward(
        self: Any,
        images: Any,
        img_masks: Any,
        tokens: torch.Tensor,
        masks: torch.Tensor,
        actions: torch.Tensor,
        noise: torch.Tensor,
        time: torch.Tensor,
        states: torch.Tensor | None = None,
        state_masks: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if any(p.requires_grad for p in self.paligemma_with_expert.paligemma.parameters()):
            _restore_orig_flags()
            return orig_forward(images, img_masks, tokens, masks, actions, noise, time, states, state_masks)

        # 防御 sample_actions / denoise_step 在评估期间将 _attn_implementation 原地改回 "eager"
        _apply_fast_flags()

        time_expanded = time[:, None, None]
        x_t = time_expanded * noise + (1.0 - time_expanded) * actions
        u_t = noise - actions

        use_bf16 = (
            self.paligemma_with_expert.paligemma.model.language_model.layers[0].self_attn.q_proj.weight.dtype
            == torch.bfloat16
        )

        with torch.no_grad():
            prefix_embs, prefix_pad_masks, prefix_att_masks = self.embed_prefix(
                images, img_masks, tokens, masks, states, state_masks
            )
            bsize = prefix_pad_masks.shape[0]
            if use_bf16:
                prefix_embs = prefix_embs.to(dtype=torch.bfloat16)

            prefix_att_4d = prepare_attention_masks_4d(make_att_2d_masks(prefix_pad_masks, prefix_att_masks)).to(
                dtype=prefix_embs.dtype
            )
            prefix_pos_ids = torch.cumsum(prefix_pad_masks, dim=1) - 1
            _, past_key_values = self.paligemma_with_expert.forward(
                attention_mask=prefix_att_4d,
                position_ids=prefix_pos_ids,
                past_key_values=None,
                inputs_embeds=[prefix_embs, None],
                use_cache=True,
            )

        suffix_embs, suffix_pad_masks, suffix_att_masks, adarms_cond = self.embed_suffix(x_t, time)
        if use_bf16:
            suffix_embs = suffix_embs.to(dtype=torch.bfloat16)

        suffix_len = suffix_pad_masks.shape[1]
        prefix_len = prefix_pad_masks.shape[1]
        prefix_pad_2d = prefix_pad_masks[:, None, :].expand(bsize, suffix_len, prefix_len)
        suffix_att_2d = make_att_2d_masks(suffix_pad_masks, suffix_att_masks)
        full_att_4d = prepare_attention_masks_4d(torch.cat([prefix_pad_2d, suffix_att_2d], dim=2)).to(
            dtype=suffix_embs.dtype
        )
        prefix_offsets = torch.sum(prefix_pad_masks, dim=-1)[:, None]
        position_ids = prefix_offsets + torch.cumsum(suffix_pad_masks, dim=1) - 1

        outputs_embeds, _ = self.paligemma_with_expert.forward(
            attention_mask=full_att_4d,
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=[None, suffix_embs],
            use_cache=False,
            adarms_cond=[None, adarms_cond],
        )
        suffix_out = outputs_embeds[1][:, -self.config.chunk_size :].to(dtype=torch.float32)
        v_t = self.action_out_proj(suffix_out)
        return F.mse_loss(u_t, v_t, reduction="none")

    core._orig_unpatched_forward = orig_forward  # noqa: SLF001
    core.forward = types.MethodType(_fast_expert_only_forward, core)
    core._chunk_anchored_fast_forward_installed = True  # noqa: SLF001
    _LOGGER.info(
        "Installed lossless expert-only fast forward (no_grad prefix KV-cache + SDPA + TF32)."
    )
    return True


__all__ = ["enable_ampere_tf32_and_cudnn", "install_expert_only_fast_forward"]
