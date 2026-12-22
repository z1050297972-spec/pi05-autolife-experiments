#!/usr/bin/env python3
"""方案 A π0.5 微调训练包装脚本（对齐 Stage 3 块锚定 SE(3) 契约与 LeRobot 0.6.2）。

解决的核心问题：
1. 硬盘 Parquet 存的是 20D 单步相对增量 Delta_T(t -> t+1) + g_{t+1}（末帧为 I_4 + g_{L-1}），
   而 Stage 5 真机安全接口 (`canonical_e_star_20d`) 要求模型输出的 50 步 chunk 为块锚定增量
   Delta_T(t0 -> t0+k+1) + g_{t0+k+1}（抗 50 步连乘漂移 17.2x）。
2. 本脚本在不改动上游 `lerobot` 源码的前提下，通过外层包装完成 5 项强制契约绑定：
   - 启动前 fail-fast 核验 `meta/autolife_deploy_meta.json` 与 `meta/pi05_chunk_anchored_stats.json`；
   - 将训练/验证 `LeRobotDataset` 包装为 `SchemeAChunkAnchoredDataset`，在 `__getitem__` 读窗时实时调用
     `stage_3_action_delta.compose_step_deltas_to_chunk_anchored` 将 `(H, 20)` 单步增量连乘为块锚定标签；
   - 将 `dataset.meta.stats["action"]`（及 `observation.state`）替换为 `pi05_chunk_anchored_stats.json`
     的块锚定 `q01/q99` 分位数统计量（避免被单步统计量错误缩放）；
   - 强制禁用 `policy.use_relative_actions=False`、校验 `chunk_size` 与 `empty_cameras`，并在从 32D
     预训练基座 (`lerobot/pi05_base`) 微调时自动重置陈旧的 32D `input_features` 为数据集真实 20D 特征；
   - 每次保存 checkpoint 时自动把 `autolife_deploy_meta.json` 与 `scheme_a_training_meta.json` 写入
     `<checkpoint>/pretrained_model/`，供 `inference/server.py` 与部署复核直接校验。
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import json
import logging
import os
from pathlib import Path
import shutil
import sys
from typing import Any, Iterator, Mapping

# 默认开启离线模式，避免本机 Clash socks:// 代理在加载本地 HF 缓存（pi05_base / PaliGemma tokenizer）时触发 httpx 异常。
if "--allow-online" not in sys.argv:
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import numpy as np

TRAIN_DIR = Path(__file__).resolve().parent
EXP_ROOT = TRAIN_DIR.parent
STAGE_3_DIR = EXP_ROOT / "stage_3"
STAGE_2_DIR = EXP_ROOT / "stage_2"
for _p in (TRAIN_DIR, STAGE_3_DIR, STAGE_2_DIR):
    _ps = str(_p)
    if _ps not in sys.path:
        sys.path.insert(0, _ps)

import domain_adapt_aug as da  # noqa: E402
import stage_3_action_delta as s3  # noqa: E402

_LOGGER = logging.getLogger("train.pi05_scheme_a")

DEFAULT_PI05_BASE_SNAPSHOT = Path(
    "/home/shawn/.cache/huggingface/hub/models--lerobot--pi05_base/"
    "snapshots/22c30e5b34f9e7ab738b1b34fc2fc5ecfe2d28f0"
)
EXPECTED_ACTION_SEMANTICS = "canonical_e_star_20d"
EXPECTED_ACTION_CHUNK_REP = s3.EXPECTED_ACTION_CHUNK_REPRESENTATION
EXPECTED_PARQUET_STORAGE = s3.EXPECTED_PARQUET_ACTION_STORAGE
EXPECTED_CHUNK_STATS_SCHEMA = s3.EXPECTED_CHUNK_STATS_SCHEMA
EXPECTED_ROT6D_ORDER = "column_major_r00_r10_r20_r01_r11_r21"
EXPECTED_STATE_FORMAT_BY_MODE: dict[str, str] = {
    "umi_ego": "canonical_c_e_star_20d",
    "umi": "canonical_inter_hand_e_star_20d",
}
EXPECTED_EMPTY_CAMERAS_BY_MODE: dict[str, int] = {
    "umi_ego": 0,
    "umi": 1,
}
REQUIRED_STAT_KEYS: tuple[str, ...] = (
    "min",
    "max",
    "mean",
    "std",
    "count",
    "q01",
    "q10",
    "q50",
    "q90",
    "q99",
)


@dataclass(frozen=True)
class SchemeAMetadataBundle:
    """经过 fail-fast 校验的方案 A 数据集契约与块锚定统计量。"""

    dataset_root: Path
    mode: str
    expected_state_format: str
    expected_empty_cameras: int
    chunk_size: int
    state_dim: int
    action_dim: int
    fps: float
    deploy_meta_path: Path
    chunk_stats_path: Path
    deploy_meta: dict[str, Any]
    chunk_stats_numpy: dict[str, dict[str, np.ndarray]]
    stats_meta: dict[str, Any]


def _convert_stats_feature_to_numpy(
    raw_feature_stats: Mapping[str, Any],
    *,
    feature_name: str,
    expected_dim: int,
) -> dict[str, np.ndarray]:
    if not isinstance(raw_feature_stats, Mapping):
        raise ValueError(f"Chunk stats for {feature_name!r} must be a mapping.")
    missing = [k for k in REQUIRED_STAT_KEYS if k not in raw_feature_stats]
    if missing:
        raise ValueError(f"Chunk stats for {feature_name!r} missing required keys: {missing}")

    out: dict[str, np.ndarray] = {}
    for key, val in raw_feature_stats.items():
        if key == "count":
            arr = np.asarray(val, dtype=np.int64).reshape(-1)
            if arr.shape != (1,) or int(arr[0]) <= 0:
                raise ValueError(f"Invalid count stat for {feature_name!r}: {val!r}")
            out[key] = arr
            continue
        arr = np.asarray(val, dtype=np.float64).reshape(-1)
        if arr.shape != (expected_dim,):
            raise ValueError(
                f"Stat {feature_name!r}.{key} expected shape ({expected_dim},), got {arr.shape}"
            )
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"Stat {feature_name!r}.{key} contains NaN/Inf.")
        out[key] = arr
    return out


def load_and_validate_scheme_a_metadata(
    dataset_root: Path | str,
    *,
    expected_chunk_size: int | None = None,
    domain_adapt_cfg: da.AutolifeDomainAdaptConfig | None = None,
) -> SchemeAMetadataBundle:
    """加载并严格校验方案 A 数据集的 deploy_meta、chunk_anchored 统计量与 info.json。"""
    root = Path(dataset_root).resolve()
    meta_dir = root / "meta"
    info_path = meta_dir / "info.json"
    deploy_meta_path = meta_dir / "autolife_deploy_meta.json"
    chunk_stats_path = meta_dir / "pi05_chunk_anchored_stats.json"

    for label, p in (
        ("meta/info.json", info_path),
        ("meta/autolife_deploy_meta.json", deploy_meta_path),
        ("meta/pi05_chunk_anchored_stats.json", chunk_stats_path),
    ):
        if not p.is_file():
            raise FileNotFoundError(f"Required Scheme A metadata file missing ({label}): {p}")

    info = json.loads(info_path.read_text(encoding="utf-8"))
    deploy_meta = json.loads(deploy_meta_path.read_text(encoding="utf-8"))
    raw_chunk_stats = json.loads(chunk_stats_path.read_text(encoding="utf-8"))

    if deploy_meta.get("action_semantics") != EXPECTED_ACTION_SEMANTICS:
        raise ValueError(
            f"Unsupported action_semantics={deploy_meta.get('action_semantics')!r}; "
            f"expected {EXPECTED_ACTION_SEMANTICS!r}."
        )
    if deploy_meta.get("action_chunk_representation") != EXPECTED_ACTION_CHUNK_REP:
        raise ValueError(
            f"Unsupported action_chunk_representation={deploy_meta.get('action_chunk_representation')!r}; "
            f"expected {EXPECTED_ACTION_CHUNK_REP!r}."
        )
    if deploy_meta.get("parquet_action_storage") != EXPECTED_PARQUET_STORAGE:
        raise ValueError(
            f"Unsupported parquet_action_storage={deploy_meta.get('parquet_action_storage')!r}; "
            f"expected {EXPECTED_PARQUET_STORAGE!r}."
        )
    if deploy_meta.get("rotation_6d_order") != EXPECTED_ROT6D_ORDER:
        raise ValueError(
            f"Unsupported rotation_6d_order={deploy_meta.get('rotation_6d_order')!r}; "
            f"expected {EXPECTED_ROT6D_ORDER!r}."
        )

    mode = str(deploy_meta.get("mode", ""))
    if mode not in EXPECTED_STATE_FORMAT_BY_MODE:
        raise ValueError(f"Unsupported dataset mode={mode!r}; expected one of {tuple(EXPECTED_STATE_FORMAT_BY_MODE)}.")
    expected_state_format = EXPECTED_STATE_FORMAT_BY_MODE[mode]
    if deploy_meta.get("expected_state_format") != expected_state_format:
        raise ValueError(
            f"expected_state_format={deploy_meta.get('expected_state_format')!r} "
            f"does not match mode={mode!r} ({expected_state_format!r})."
        )

    state_dim = int(deploy_meta.get("state_dim", -1))
    action_dim = int(deploy_meta.get("action_dim", -1))
    chunk_size = int(deploy_meta.get("chunk_size", -1))
    if state_dim != 20 or action_dim != 20:
        raise ValueError(f"Scheme A requires state_dim=20 and action_dim=20, got {state_dim}/{action_dim}.")
    if chunk_size <= 0:
        raise ValueError(f"Invalid chunk_size in autolife_deploy_meta.json: {chunk_size}")
    if expected_chunk_size is not None and chunk_size != int(expected_chunk_size):
        raise ValueError(
            f"Dataset chunk_size={chunk_size} mismatches expected_chunk_size={expected_chunk_size}."
        )

    stats_meta = raw_chunk_stats.get("_meta", {})
    if not isinstance(stats_meta, dict):
        raise ValueError("pi05_chunk_anchored_stats.json missing '_meta' object.")
    if stats_meta.get("schema") != EXPECTED_CHUNK_STATS_SCHEMA:
        raise ValueError(
            f"Unsupported chunk stats schema={stats_meta.get('schema')!r}; "
            f"expected {EXPECTED_CHUNK_STATS_SCHEMA!r}."
        )
    if int(stats_meta.get("chunk_size", -1)) != chunk_size:
        raise ValueError(
            f"Chunk stats chunk_size={stats_meta.get('chunk_size')} != deploy_meta chunk_size={chunk_size}."
        )
    if int(stats_meta.get("action_dim", -1)) != action_dim or int(stats_meta.get("state_dim", -1)) != state_dim:
        raise ValueError("Chunk stats state_dim/action_dim mismatch deploy_meta.")

    features = info.get("features", {})
    if features.get("observation.state", {}).get("shape") != [20]:
        raise ValueError(
            f"info.json observation.state shape={features.get('observation.state', {}).get('shape')}; expected [20]."
        )
    if features.get("action", {}).get("shape") != [20]:
        raise ValueError(f"info.json action shape={features.get('action', {}).get('shape')}; expected [20].")

    chunk_stats_numpy = {
        "observation.state": _convert_stats_feature_to_numpy(
            raw_chunk_stats.get("observation.state"),
            feature_name="observation.state",
            expected_dim=state_dim,
        ),
        "action": _convert_stats_feature_to_numpy(
            raw_chunk_stats.get("action"),
            feature_name="action",
            expected_dim=action_dim,
        ),
    }
    if domain_adapt_cfg is not None:
        chunk_stats_numpy["observation.state"] = da.expand_state_stats_for_domain_adapt(
            chunk_stats_numpy["observation.state"],
            domain_adapt_cfg,
            mode=mode,
        )

    return SchemeAMetadataBundle(
        dataset_root=root,
        mode=mode,
        expected_state_format=expected_state_format,
        expected_empty_cameras=EXPECTED_EMPTY_CAMERAS_BY_MODE[mode],
        chunk_size=chunk_size,
        state_dim=state_dim,
        action_dim=action_dim,
        fps=float(info.get("fps", deploy_meta.get("control_hz", 30.0))),
        deploy_meta_path=deploy_meta_path,
        chunk_stats_path=chunk_stats_path,
        deploy_meta=deploy_meta,
        chunk_stats_numpy=chunk_stats_numpy,
        stats_meta=stats_meta,
    )


def inject_chunk_anchored_stats(
    dataset_meta: Any,
    bundle: SchemeAMetadataBundle,
    *,
    state_parity_atol: float = 1e-4,
) -> None:
    """将 dataset.meta.stats['action']（及 observation.state）替换为方案 A 块锚定统计量。"""
    if getattr(dataset_meta, "stats", None) is None:
        dataset_meta.stats = {}
    existing_state = dataset_meta.stats.get("observation.state")
    if isinstance(existing_state, Mapping) and "min" in existing_state and "max" in existing_state:
        for k in ("min", "max", "mean"):
            if k in existing_state:
                diff = float(
                    np.max(
                        np.abs(
                            np.asarray(existing_state[k], dtype=np.float64)
                            - bundle.chunk_stats_numpy["observation.state"][k]
                        )
                    )
                )
                if diff > state_parity_atol:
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
) -> Any:
    """将单个 (H, 20) 或批量 (B, H, 20) 单步增量张量在 SE(3) 上实时连乘为块锚定增量。"""
    import torch

    is_tensor = isinstance(step_actions, torch.Tensor)
    if is_tensor:
        orig_device = step_actions.device
        orig_dtype = step_actions.dtype
        arr = step_actions.detach().cpu().numpy()
    else:
        orig_device = None
        orig_dtype = None
        arr = np.asarray(step_actions)

    if arr.ndim not in (2, 3) or arr.shape[-1] != 20:
        raise ValueError(
            f"Scheme A expects 2D (H, 20) or 3D (B, H, 20) action step_deltas, got shape {arr.shape}."
        )
    if expected_chunk_size is not None and arr.shape[-2] != int(expected_chunk_size):
        raise ValueError(
            f"Action chunk length {arr.shape[-2]} != expected_chunk_size {expected_chunk_size}."
        )
    if not np.all(np.isfinite(arr)):
        raise ValueError("Non-finite values found in action step_deltas before SE(3) composition.")

    composed = s3.compose_step_deltas_to_chunk_anchored(arr, clip_gripper=False).astype(np.float32, copy=False)
    if not is_tensor:
        return composed
    out = torch.from_numpy(np.ascontiguousarray(composed))
    if orig_dtype is not None and out.dtype != orig_dtype:
        out = out.to(dtype=orig_dtype)
    if orig_device is not None and orig_device.type != "cpu":
        out = out.to(device=orig_device)
    return out


class SchemeAChunkAnchoredDataset:
    """在 LeRobotDataset 读窗边界即时把 (H, 20) 单步增量连乘为方案 A 块锚定 SE(3) 标签的轻量包装器。"""

    def __init__(
        self,
        base_dataset: Any,
        bundle: SchemeAMetadataBundle,
        *,
        action_key: str = "action",
        domain_adapt_cfg: da.AutolifeDomainAdaptConfig | None = None,
        deterministic_eval: bool = False,
        da_seed: int = 2026,
    ) -> None:
        self.base_dataset = base_dataset
        self.bundle = bundle
        self.action_key = action_key
        self.domain_adapt_cfg = domain_adapt_cfg
        self.deterministic_eval = bool(deterministic_eval)
        self.da_seed = int(da_seed)
        self._worker_rng: np.random.Generator | None = None
        self._worker_rng_pid: int | None = None
        if hasattr(base_dataset, "meta"):
            inject_chunk_anchored_stats(base_dataset.meta, bundle)

    def _get_rng(self) -> np.random.Generator:
        pid = os.getpid()
        if self._worker_rng is None or self._worker_rng_pid != pid:
            import time
            import torch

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
        )
        # 返回浅拷贝避免原地修改底层缓存对象
        out = dict(item)
        out[self.action_key] = composed
        if self.domain_adapt_cfg is not None:
            out = da.apply_autolife_domain_adapt_sample(
                out,
                self.domain_adapt_cfg,
                rng=None if self.deterministic_eval else self._get_rng(),
                deterministic_eval=self.deterministic_eval,
                mode=self.bundle.mode,
            )
        return out

    def __getattr__(self, name: str) -> Any:
        # 避免 spawn DataLoader 反序列化时在 base_dataset 恢复前触发 __setstate__ 递归
        if name.startswith("__") and name.endswith("__"):
            raise AttributeError(name)
        base = self.__dict__.get("base_dataset")
        if base is None:
            raise AttributeError(name)
        return getattr(base, name)


def validate_train_pipeline_config(cfg: Any, bundle: SchemeAMetadataBundle) -> None:
    """在启动训练前强校验 TrainPipelineConfig 与方案 A 契约完全一致。"""
    policy_cfg = cfg.policy
    if policy_cfg is None:
        raise ValueError("TrainPipelineConfig.policy must be set (pi05) for Scheme A training.")
    if getattr(policy_cfg, "type", None) != "pi05":
        raise ValueError(f"Scheme A training wrapper targets policy.type='pi05', got {getattr(policy_cfg, 'type', None)!r}.")
    if bool(getattr(policy_cfg, "use_relative_actions", False)):
        raise ValueError(
            "policy.use_relative_actions MUST be False for Scheme A! "
            "Scheme A actions are already local SE(3) deltas in canonical fingertip frame E*; "
            "enabling LeRobot's additive RelativeActionsProcessorStep would corrupt SE(3) targets."
        )
    if int(getattr(policy_cfg, "chunk_size", -1)) != bundle.chunk_size:
        raise ValueError(
            f"policy.chunk_size={getattr(policy_cfg, 'chunk_size', None)} != "
            f"dataset chunk_size={bundle.chunk_size} (pi05_chunk_anchored_stats.json)."
        )
    empty_cams = int(getattr(policy_cfg, "empty_cameras", 0))
    if empty_cams != bundle.expected_empty_cameras:
        raise ValueError(
            f"policy.empty_cameras={empty_cams} mismatches dataset mode={bundle.mode!r} "
            f"(expected empty_cameras={bundle.expected_empty_cameras})."
        )
    if bool(getattr(cfg.dataset, "streaming", False)):
        raise ValueError(
            "dataset.streaming=true is not supported by SchemeAChunkAnchoredDataset; "
            "use local map-style LeRobotDataset (streaming=false)."
        )


def reset_stale_pretrained_input_features_if_needed(
    policy_cfg: Any,
    ds_meta: Any,
    *,
    is_resume: bool,
) -> bool:
    """从 32D pi05_base 微调 20D 数据集时清空陈旧的 input_features，让 make_policy 按数据集真实维度重建。"""
    if is_resume:
        return False
    input_feats = getattr(policy_cfg, "input_features", None)
    if not input_feats:
        return False
    ds_state_shape = tuple(ds_meta.features["observation.state"]["shape"])
    cfg_state = input_feats.get("observation.state")
    cfg_state_shape = tuple(cfg_state.shape) if cfg_state is not None else None
    ds_cam_keys = set(ds_meta.camera_keys)
    cfg_cam_keys = {k for k in input_feats if k.startswith("observation.images.") and ".empty_camera_" not in k}
    if cfg_state_shape != ds_state_shape or cfg_cam_keys != ds_cam_keys:
        _LOGGER.info(
            "Resetting pretrained input_features (state %s->%s, cams %s->%s) so make_policy adapts to Scheme A dataset.",
            cfg_state_shape,
            ds_state_shape,
            sorted(cfg_cam_keys),
            sorted(ds_cam_keys),
        )
        policy_cfg.input_features = {}
        return True
    return False


def save_scheme_a_checkpoint_metadata(
    checkpoint_dir: Path,
    bundle: SchemeAMetadataBundle,
    *,
    step: int | None = None,
    domain_adapt_cfg: da.AutolifeDomainAdaptConfig | None = None,
) -> list[Path]:
    """将 autolife_deploy_meta.json 与训练契约元信息写入 checkpoint 的 pretrained_model 目录。"""
    written: list[Path] = []
    train_meta = {
        "wrapper": "train_pi05_scheme_a_v1",
        "saved_at_utc": datetime.now(timezone.utc).isoformat(),
        "step": step,
        "dataset_root": str(bundle.dataset_root),
        "mode": bundle.mode,
        "expected_state_format": bundle.expected_state_format,
        "action_semantics": EXPECTED_ACTION_SEMANTICS,
        "action_chunk_representation": EXPECTED_ACTION_CHUNK_REP,
        "chunk_size": bundle.chunk_size,
        "state_dim": bundle.state_dim,
        "action_dim": bundle.action_dim,
        "calibration_fingerprint": bundle.deploy_meta.get("calibration_fingerprint"),
        "autolife_domain_adapt": asdict(domain_adapt_cfg) if domain_adapt_cfg is not None else None,
        "post_finetune_recheck_required": [
            "verify checkpoint config.json has observation.state=[20], action=[20], use_relative_actions=false",
            "verify policy_preprocessor/postprocessor quantile stats match pi05_chunk_anchored_stats.json",
            "verify inference/stage5_adapter.py uses expected_state_format and synced to AutoLife 310 before live rollout",
        ],
    }
    for sub in ("pretrained_model", "pretrained_model_ema"):
        target_dir = Path(checkpoint_dir) / sub
        if not target_dir.is_dir():
            continue
        dst_deploy = target_dir / "autolife_deploy_meta.json"
        shutil.copy2(bundle.deploy_meta_path, dst_deploy)
        dst_train = target_dir / "scheme_a_training_meta.json"
        dst_train.write_text(json.dumps(train_meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        written.extend([dst_deploy, dst_train])
    return written


@contextmanager
def patch_lerobot_train_for_scheme_a(
    bundle_holder: dict[str, Any],
    *,
    domain_adapt_cfg: da.AutolifeDomainAdaptConfig | None = None,
    da_seed: int = 2026,
) -> Iterator[None]:
    """在不改动上游 lerobot 源码的情况下，以作用域上下文为 lerobot_train 注入方案 A 钩子。"""
    from lerobot.scripts import lerobot_train

    orig_make_datasets = lerobot_train.make_train_eval_datasets
    orig_make_policy = lerobot_train.make_policy
    orig_save_checkpoint = lerobot_train.save_checkpoint
    orig_update_last_checkpoint = getattr(lerobot_train, "update_last_checkpoint", None)

    def _wrapped_make_train_eval_datasets(cfg: Any):
        if cfg.dataset.root is None:
            raise ValueError(
                "Scheme A training requires an explicit local --dataset.root pointing to the exported LeRobot V3 dir."
            )
        bundle = load_and_validate_scheme_a_metadata(
            cfg.dataset.root,
            expected_chunk_size=int(cfg.policy.chunk_size),
            domain_adapt_cfg=domain_adapt_cfg,
        )
        validate_train_pipeline_config(cfg, bundle)
        bundle_holder["bundle"] = bundle
        bundle_holder["cfg"] = cfg

        train_ds, eval_ds = orig_make_datasets(cfg)
        wrapped_train = SchemeAChunkAnchoredDataset(
            train_ds,
            bundle,
            domain_adapt_cfg=domain_adapt_cfg,
            deterministic_eval=False,
            da_seed=da_seed,
        )
        wrapped_eval = (
            SchemeAChunkAnchoredDataset(
                eval_ds,
                bundle,
                domain_adapt_cfg=domain_adapt_cfg,
                deterministic_eval=True,
                da_seed=da_seed,
            )
            if eval_ds is not None
            else None
        )
        _LOGGER.info(
            "Scheme A active: mode=%s state_format=%s chunk_size=%d train_frames=%d eval_frames=%s domain_adapt=%s",
            bundle.mode,
            bundle.expected_state_format,
            bundle.chunk_size,
            wrapped_train.num_frames,
            wrapped_eval.num_frames if wrapped_eval is not None else "none",
            domain_adapt_cfg is not None,
        )
        return wrapped_train, wrapped_eval

    def _wrapped_make_policy(*, cfg: Any, ds_meta: Any = None, **kwargs: Any):
        train_cfg = bundle_holder.get("cfg")
        is_resume = bool(getattr(train_cfg, "resume", False)) if train_cfg is not None else False
        if ds_meta is not None:
            reset_stale_pretrained_input_features_if_needed(cfg, ds_meta, is_resume=is_resume)

        # Fail-fast before loading: LeRobot 0.6.2's PI05Policy.from_pretrained silently swallows
        # missing/unreadable model.safetensors and returns randomly initialized weights!
        pre_path = getattr(cfg, "pretrained_path", None)
        if pre_path is not None and not is_resume:
            p_dir = Path(str(pre_path)).expanduser()
            if p_dir.exists():
                wf = p_dir / "model.safetensors"
                if not wf.is_file() or wf.stat().st_size == 0:
                    raise FileNotFoundError(
                        f"Refusing training from local pretrained_path without non-empty model.safetensors: {wf}"
                    )

        # 多卡 DDP/FSDP 下错峰逐 rank 加载 3.6B 权重并释放 CPU 内存，避免 30 GiB 主机内存并发峰值触发 OOM-Kill
        import gc
        import torch
        import torch.distributed as dist

        def _load_and_verify() -> Any:
            pol = orig_make_policy(cfg=cfg, ds_meta=ds_meta, **kwargs)
            if pre_path is not None and not is_resume:
                p_dir = Path(str(pre_path)).expanduser()
                wf = p_dir / "model.safetensors"
                if wf.is_file() and hasattr(pol, "_fix_pytorch_state_dict_keys"):
                    from safetensors import safe_open
                    # Verify a real weight tensor in memory matches the checkpoint on disk
                    # (catches LeRobot's silent catch if load_file or load_state_dict failed).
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
            return pol

        if dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1:
            rank = dist.get_rank()
            world = dist.get_world_size()
            policy = None
            for target_rank in range(world):
                if rank == target_rank:
                    _LOGGER.info(
                        "Staggered policy load: rank %d/%d loading pretrained weights...",
                        rank + 1,
                        world,
                    )
                    policy = _load_and_verify()
                    gc.collect()
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                dist.barrier()
            return policy
        return _load_and_verify()

    def _wrapped_save_checkpoint(checkpoint_dir: Path, step: int, *args: Any, **kwargs: Any):
        res = orig_save_checkpoint(checkpoint_dir, step, *args, **kwargs)
        bundle_holder["last_step"] = step  # type: ignore[assignment]
        bundle = bundle_holder.get("bundle")
        if bundle is not None and lerobot_train.is_main_process():
            save_scheme_a_checkpoint_metadata(
                Path(checkpoint_dir),
                bundle,
                step=step,
                domain_adapt_cfg=domain_adapt_cfg,
            )
        return res

    def _wrapped_update_last_checkpoint(checkpoint_dir: Path, *args: Any, **kwargs: Any):
        bundle = bundle_holder.get("bundle")
        if bundle is not None and lerobot_train.is_main_process():
            # Finalize metadata again AFTER lerobot_train creates pretrained_model_ema (P1-14).
            save_scheme_a_checkpoint_metadata(
                Path(checkpoint_dir),
                bundle,
                step=bundle_holder.get("last_step"),  # type: ignore[arg-type]
                domain_adapt_cfg=domain_adapt_cfg,
            )
        assert orig_update_last_checkpoint is not None
        return orig_update_last_checkpoint(checkpoint_dir, *args, **kwargs)

    lerobot_train.make_train_eval_datasets = _wrapped_make_train_eval_datasets
    lerobot_train.make_policy = _wrapped_make_policy
    lerobot_train.save_checkpoint = _wrapped_save_checkpoint
    if orig_update_last_checkpoint is not None:
        lerobot_train.update_last_checkpoint = _wrapped_update_last_checkpoint
    try:
        yield
    finally:
        lerobot_train.make_train_eval_datasets = orig_make_datasets
        lerobot_train.make_policy = orig_make_policy
        lerobot_train.save_checkpoint = orig_save_checkpoint
        if orig_update_last_checkpoint is not None:
            lerobot_train.update_last_checkpoint = orig_update_last_checkpoint


def run_dry_run_check(
    dataset_root: Path | str,
    *,
    pretrained_path: Path | str | None = None,
    chunk_size: int = 50,
    repo_id: str | None = None,
    domain_adapt_cfg: da.AutolifeDomainAdaptConfig | None = None,
) -> dict[str, Any]:
    """零 GPU 端到端预检：校验元数据、方案 A 实时连乘、尾帧补齐不变性与 20D pre/post processor 往返。"""
    import torch
    from lerobot.configs import FeatureType
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from lerobot.policies.factory import make_pre_post_processors
    from lerobot.policies.pi05.configuration_pi05 import PI05Config
    from lerobot.utils.constants import ACTION, OBS_STATE
    from lerobot.utils.feature_utils import dataset_to_policy_features

    bundle = load_and_validate_scheme_a_metadata(
        dataset_root,
        expected_chunk_size=chunk_size,
        domain_adapt_cfg=domain_adapt_cfg,
    )
    resolved_repo_id = repo_id or f"local/{bundle.dataset_root.name}"
    base_ds = LeRobotDataset(
        resolved_repo_id,
        root=bundle.dataset_root,
        delta_timestamps={"action": [i / bundle.fps for i in range(bundle.chunk_size)]},
        return_uint8=True,
    )
    wrapped = SchemeAChunkAnchoredDataset(
        base_ds,
        bundle,
        domain_adapt_cfg=domain_adapt_cfg,
        deterministic_eval=False,
    )

    sample_indices = [0]
    if len(wrapped) > 1:
        sample_indices.append(len(wrapped) - 1)

    sample_reports: list[dict[str, Any]] = []
    for idx in sample_indices:
        raw_item = base_ds[idx]
        comp_item = wrapped[idx]
        comp_np = comp_item[ACTION].detach().cpu().numpy()
        ref_np = s3.compose_step_deltas_to_chunk_anchored(
            raw_item[ACTION].detach().cpu().numpy(), clip_gripper=False
        ).astype(np.float32)
        parity_err = float(np.max(np.abs(comp_np - ref_np)))
        if parity_err > 1e-6:
            raise AssertionError(f"Sample {idx} compose parity error {parity_err} > 1e-6")

        # 核验尾帧 pad 段保持末端位姿恒定（I_4 连乘不变性）
        pad_mask = comp_item.get("action_is_pad")
        tail_hold_err = 0.0
        n_padded = 0
        if pad_mask is not None:
            pad_np = pad_mask.detach().cpu().numpy().astype(bool)
            n_padded = int(pad_np.sum())
            if n_padded >= 2:
                pad_actions = comp_np[pad_np]
                tail_hold_err = float(np.max(np.abs(pad_actions - pad_actions[0:1])))
                if tail_hold_err > 1e-5:
                    raise AssertionError(f"Tail-padded chunk drifted by {tail_hold_err}")

        # 核验每个旋转 6D 正交性
        max_ortho_err = 0.0
        for step_k in (0, bundle.chunk_size // 2, bundle.chunk_size - 1):
            for offset in (3, 13):
                R = s3.rot6d_col_major_to_rotmat(comp_np[step_k, offset : offset + 6])
                m = s3.so3_orthogonality_metrics(R)
                max_ortho_err = max(max_ortho_err, float(m["orthogonality_fro_err"]))

        sample_reports.append(
            {
                "index": idx,
                "action_shape": list(comp_np.shape),
                "n_padded": n_padded,
                "compose_parity_err": parity_err,
                "tail_hold_err": tail_hold_err,
                "max_so3_ortho_err": max_ortho_err,
                "action_min": round(float(comp_np.min()), 6),
                "action_max": round(float(comp_np.max()), 6),
            }
        )

    # 校验 20D PI05Config + pre/post processor 往返
    feats = dataset_to_policy_features(wrapped.meta.features)
    resolved_pre = None
    if pretrained_path is not None:
        resolved_pre = str(Path(pretrained_path).resolve())
        pi_cfg = PI05Config.from_pretrained(resolved_pre)
    elif DEFAULT_PI05_BASE_SNAPSHOT.is_dir():
        resolved_pre = str(DEFAULT_PI05_BASE_SNAPSHOT)
        pi_cfg = PI05Config.from_pretrained(resolved_pre)
    else:
        pi_cfg = PI05Config()

    pi_cfg.device = "cpu"
    pi_cfg.dtype = "bfloat16"
    pi_cfg.use_relative_actions = False
    pi_cfg.push_to_hub = False
    pi_cfg.chunk_size = bundle.chunk_size
    pi_cfg.n_action_steps = bundle.chunk_size
    pi_cfg.empty_cameras = bundle.expected_empty_cameras
    reset_stale_pretrained_input_features_if_needed(pi_cfg, wrapped.meta, is_resume=False)
    pi_cfg.output_features = {k: v for k, v in feats.items() if v.type is FeatureType.ACTION}
    if not pi_cfg.input_features:
        pi_cfg.input_features = {k: v for k, v in feats.items() if k not in pi_cfg.output_features}
    pi_cfg.validate_features()

    pre_overrides = (
        {
            "device_processor": {"device": "cpu"},
            "normalizer_processor": {
                "features": {**pi_cfg.input_features, **pi_cfg.output_features},
                "norm_map": pi_cfg.normalization_mapping,
                "stats": wrapped.meta.stats,
            },
            "rename_observations_processor": {"rename_map": {}},
        }
        if resolved_pre is not None
        else None
    )
    post_overrides = (
        {
            "unnormalizer_processor": {
                "features": pi_cfg.output_features,
                "norm_map": pi_cfg.normalization_mapping,
                "stats": wrapped.meta.stats,
            },
        }
        if resolved_pre is not None
        else None
    )
    pre, post = make_pre_post_processors(
        policy_cfg=pi_cfg,
        pretrained_path=resolved_pre,
        dataset_stats=wrapped.meta.stats,
        preprocessor_overrides=pre_overrides,
        postprocessor_overrides=post_overrides,
    )

    sample0 = wrapped[0]
    batch: dict[str, Any] = {
        OBS_STATE: sample0[OBS_STATE].unsqueeze(0),
        ACTION: sample0[ACTION].unsqueeze(0),
        "task": [sample0["task"]],
    }
    for cam_key in wrapped.meta.camera_keys:
        batch[cam_key] = sample0[cam_key].unsqueeze(0).to(dtype=torch.float32) / 255.0

    proc = pre(batch)
    unnorm = post(proc[ACTION])
    roundtrip_err = float((unnorm - batch[ACTION]).abs().max().item())
    if roundtrip_err > 1e-4:
        raise AssertionError(f"Processor normalize/unnormalize roundtrip error {roundtrip_err} > 1e-4")

    return {
        "status": "PASS",
        "dataset_root": str(bundle.dataset_root),
        "mode": bundle.mode,
        "expected_state_format": bundle.expected_state_format,
        "expected_empty_cameras": bundle.expected_empty_cameras,
        "chunk_size": bundle.chunk_size,
        "num_episodes": int(wrapped.num_episodes),
        "num_frames": int(wrapped.num_frames),
        "pretrained_processor_source": resolved_pre or "from_config",
        "policy_input_state_shape": list(pi_cfg.input_features[OBS_STATE].shape),
        "policy_output_action_shape": list(pi_cfg.output_features[ACTION].shape),
        "norm_state_range": [
            round(float(proc[OBS_STATE].min().item()), 4),
            round(float(proc[OBS_STATE].max().item()), 4),
        ],
        "norm_action_range": [
            round(float(proc[ACTION].min().item()), 4),
            round(float(proc[ACTION].max().item()), 4),
        ],
        "unnormalize_max_abs_err": roundtrip_err,
        "samples": sample_reports,
    }


def _strip_wrapper_flags(argv: list[str]) -> tuple[argparse.Namespace, list[str]]:
    parser = argparse.ArgumentParser(
        description="Scheme A pi0.5 fine-tuning wrapper (SE(3) chunk-anchored online composition + stats injection).",
        add_help=False,
    )
    parser.add_argument("--dry-run-check", action="store_true", help="零 GPU 预检数据集、块锚定连乘与 20D processor")
    parser.add_argument("--dataset-root", type=Path, default=None, help="--dry-run-check 使用的数据集目录")
    parser.add_argument("--pretrained-path", type=Path, default=None, help="--dry-run-check 使用的预训练模型目录")
    parser.add_argument("--chunk-size", type=int, default=50, help="--dry-run-check 期望 chunk_size（默认 50）")
    parser.add_argument("--allow-online", action="store_true", help="允许联网访问 HuggingFace Hub（默认强制离线）")
    parser.add_argument(
        "--autolife-domain-adapt",
        action="store_true",
        help="开启 AutoLife 310 光学视场角对齐 + 腕摄旋转/黑爪中和 + 相机系 SE(3) 状态域随机化",
    )
    parser.add_argument(
        "--autolife-da-preset",
        type=str,
        default="v1",
        choices=("v1", "v2_vis_servo"),
        help="域适应超参预设（v1 或 v2_vis_servo）",
    )
    parser.add_argument("--autolife-da-seed", type=int, default=2026, help="域随机化基础随机种子")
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
            "     python train/train_pi05_scheme_a.py --dry-run-check --dataset-root /path/to/lerobot_pi05\n"
            "  2) Launch Scheme A pi0.5 fine-tuning (passes remaining flags to lerobot_train):\n"
            "     python train/train_pi05_scheme_a.py \\\n"
            "       --dataset.repo_id=local/my_task --dataset.root=/path/to/lerobot_pi05 \\\n"
            f"       --policy.path={DEFAULT_PI05_BASE_SNAPSHOT} \\\n"
            "       --policy.device=cuda --policy.dtype=bfloat16 --policy.gradient_checkpointing=true \\\n"
            "       --policy.train_expert_only=true --policy.use_relative_actions=false --policy.push_to_hub=false \\\n"
            "       --batch_size=4 --steps=10000 --output_dir=/path/to/out\n"
        )
        return 0

    da_cfg = da.make_domain_adapt_config(ns.autolife_da_preset) if ns.autolife_domain_adapt else None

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
        with patch_lerobot_train_for_scheme_a(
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
