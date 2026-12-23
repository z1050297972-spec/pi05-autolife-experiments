"""工作站端 checkpoint 校验、相机特征键映射、归一化统计量提取与方案 A 部署契约校验。"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import numpy as np

from inference.shared.frame_header import CAMERA_NAMES
from relative_pose.contract_20d import (
    EXPECTED_ACTION_CHUNK_REPRESENTATION,
    EXPECTED_ACTION_SEMANTICS,
    EXPECTED_ROTATION_6D_ORDER,
    HEAD_CAM_KEY,
    LEFT_WRIST_CAM_KEY,
    RIGHT_WRIST_CAM_KEY,
)
DEFAULT_PI05_BASE_CHECKPOINT = (
    "/home/shawn/.cache/huggingface/hub/models--lerobot--pi05_base/"
    "snapshots/22c30e5b34f9e7ab738b1b34fc2fc5ecfe2d28f0"
)

_LOGGER = logging.getLogger("inference.server")


def parse_camera_key_map(spec: str | None) -> dict[str, str]:
    """解析 ``--camera-key-map head=key1,left_wrist=key2,right_wrist=key3``。"""
    if not spec:
        return {}
    mapping: dict[str, str] = {}
    for item in spec.split(","):
        item = item.strip()
        if not item:
            continue
        if "=" not in item:
            raise ValueError(f"Invalid camera key map entry {item!r}; expected cam=feature_key")
        cam, feat_key = (p.strip() for p in item.split("=", 1))
        if cam not in CAMERA_NAMES or not feat_key:
            raise ValueError(
                f"Camera map key must be one of {CAMERA_NAMES} with non-empty feature key, got {item!r}"
            )
        mapping[cam] = feat_key
    return mapping


def resolve_camera_feature_map(
    image_feature_keys: list[str],
    explicit_map: dict[str, str] | None = None,
) -> dict[str, str]:
    """将协议相机名映射到模型 ``observation.images.*`` 特征键，显式跳过 ``empty_camera_*``。"""
    real_image_keys = [k for k in image_feature_keys if "empty_camera" not in k.lower()]
    if not real_image_keys:
        raise ValueError(f"Model declares no real non-empty image features: {image_feature_keys}")

    if explicit_map:
        seen_dests: set[str] = set()
        resolved: dict[str, str] = {}
        for cam, key in explicit_map.items():
            if "empty_camera" in key.lower():
                raise ValueError(f"Explicit camera_key_map cannot map camera {cam!r} to empty slot {key!r}")
            if key not in real_image_keys:
                raise ValueError(
                    f"Explicit camera_key_map entry {cam}={key!r} is not in real model image_features {real_image_keys}"
                )
            if key in seen_dests:
                raise ValueError(f"Duplicate destination feature key {key!r} in camera_key_map")
            seen_dests.add(key)
            resolved[cam] = key
        missing_real = [k for k in real_image_keys if k not in seen_dests]
        if missing_real:
            raise ValueError(
                f"Explicit camera_key_map did not cover all real model image features; missing={missing_real}"
            )
        return resolved

    pi05_defaults = {
        "head": HEAD_CAM_KEY,
        "left_wrist": LEFT_WRIST_CAM_KEY,
        "right_wrist": RIGHT_WRIST_CAM_KEY,
    }
    if all(k in real_image_keys for k in pi05_defaults.values()):
        return dict(pi05_defaults)

    resolved = {}
    remaining = list(real_image_keys)

    def _pop_match(keywords: tuple[str, ...]) -> str | None:
        for key in list(remaining):
            low = key.lower()
            if any(kw in low for kw in keywords):
                remaining.remove(key)
                return key
        return None

    if left_key := _pop_match(("left_wrist", "wrist_l", "hand_left", "left")):
        resolved["left_wrist"] = left_key
    if right_key := _pop_match(("right_wrist", "wrist_r", "hand_right", "right", "image2")):
        resolved["right_wrist"] = right_key
    if head_key := _pop_match(("base_0", "head", "high", "top", "front", "ego", "image")):
        resolved["head"] = head_key
    for cam in CAMERA_NAMES:
        if cam not in resolved and remaining:
            resolved[cam] = remaining.pop(0)

    if not resolved or set(resolved.values()) != set(real_image_keys):
        raise ValueError(
            f"Could not map protocol cameras {CAMERA_NAMES} cleanly onto real features {real_image_keys}"
        )
    return resolved


def inspect_processor_has_step(checkpoint_dir: Path, filename: str, step_name: str) -> bool:
    cfg_path = checkpoint_dir / filename
    if not cfg_path.is_file():
        return False
    try:
        data = json.loads(cfg_path.read_text(encoding="utf-8"))
        return any(isinstance(step, dict) and step.get("registry_name") == step_name for step in data.get("steps", []))
    except Exception:
        return False


def detect_has_norm_stats(preprocessor: Any, postprocessor: Any) -> bool:
    """检测前后处理器是否同时带有真实的 ``observation.state`` 与 ``action`` 归一化统计量。"""
    has_state_stats = False
    has_action_stats = False
    for step in getattr(preprocessor, "steps", []):
        features = getattr(step, "features", None)
        tensor_stats = getattr(step, "_tensor_stats", None)
        if isinstance(features, dict) and isinstance(tensor_stats, dict):
            if "observation.state" in features and bool(tensor_stats.get("observation.state")):
                has_state_stats = True
    for step in getattr(postprocessor, "steps", []):
        features = getattr(step, "features", None)
        tensor_stats = getattr(step, "_tensor_stats", None)
        if isinstance(tensor_stats, dict):
            if bool(tensor_stats.get("action")) and (
                not isinstance(features, dict) or not features or "action" in features
            ):
                has_action_stats = True
    return has_state_stats and has_action_stats


def extract_state_quantiles(
    preprocessor: Any,
) -> tuple[tuple[float, ...] | None, tuple[float, ...] | None]:
    """从 LeRobot 预处理器提取 ``observation.state`` 的 ``(q01, q99)`` 分位数。"""
    for step in getattr(preprocessor, "steps", []):
        tensor_stats = getattr(step, "_tensor_stats", None)
        if not isinstance(tensor_stats, dict):
            continue
        st = tensor_stats.get("observation.state")
        if not isinstance(st, dict):
            continue
        q01_t, q99_t = st.get("q01"), st.get("q99")
        if q01_t is None or q99_t is None:
            continue
        try:
            q01_arr = (
                q01_t.detach().cpu().to(dtype=q01_t.dtype).float().numpy().reshape(-1)
                if hasattr(q01_t, "detach")
                else np.asarray(q01_t, dtype=np.float64).reshape(-1)
            )
            q99_arr = (
                q99_t.detach().cpu().to(dtype=q99_t.dtype).float().numpy().reshape(-1)
                if hasattr(q99_t, "detach")
                else np.asarray(q99_t, dtype=np.float64).reshape(-1)
            )
            if (
                q01_arr.size > 0
                and q01_arr.shape == q99_arr.shape
                and np.all(np.isfinite(q01_arr))
                and np.all(np.isfinite(q99_arr))
            ):
                return tuple(float(v) for v in q01_arr.tolist()), tuple(float(v) for v in q99_arr.tolist())
        except Exception:
            continue
    return None, None


def verify_and_strict_load_pi05_weights(policy: Any, ckpt_path: Path) -> int:
    """严格校验并 ``strict=True`` 加载 ``model.safetensors``，杜绝 LeRobot 静默吞错。"""
    weights_file = ckpt_path / "model.safetensors"
    if not weights_file.is_file() or weights_file.stat().st_size == 0:
        raise FileNotFoundError(
            f"Checkpoint directory is missing a non-empty model.safetensors file: {weights_file}"
        )
    from safetensors.torch import load_file

    original_sd = load_file(str(weights_file))
    if not original_sd:
        raise RuntimeError(f"Checkpoint model.safetensors contains zero tensors: {weights_file}")
    fixed_sd = policy._fix_pytorch_state_dict_keys(original_sd, policy.config)
    remapped_sd = {(k if k.startswith("model.") else f"model.{k}"): v for k, v in fixed_sd.items()}
    if hasattr(policy, "_prepare_pretrained_state_dict"):
        remapped_sd = policy._prepare_pretrained_state_dict(remapped_sd)
    policy.load_state_dict(remapped_sd, strict=True)
    return len(remapped_sd)


def assert_relative_actions_disabled(preprocessor: Any, postprocessor: Any) -> None:
    """确保前后处理器均未启用相对动作变换（Scheme A 动作本身已是 SE(3) 局部增量）。"""
    for label, pipe in (("preprocessor", preprocessor), ("postprocessor", postprocessor)):
        for step in getattr(pipe, "steps", []):
            name = type(step).__name__
            if name in ("RelativeActionsProcessorStep", "AbsoluteActionsProcessorStep") and bool(
                getattr(step, "enabled", False)
            ):
                raise RuntimeError(
                    f"Refusing {EXPECTED_ACTION_SEMANTICS} checkpoint with enabled {name} in {label} "
                    "(Scheme A actions are already SE(3) local deltas)."
                )


def load_deploy_metadata(ckpt_path: Path) -> tuple[dict[str, Any] | None, str | None, str | None]:
    """读取 checkpoint 中的部署/训练元数据。"""
    deploy_meta: dict[str, Any] | None = None
    expected_state_format: str | None = None
    calibration_fingerprint: str | None = None
    for meta_name in ("autolife_deploy_meta.json", "scheme_a_training_meta.json"):
        meta_path = ckpt_path / meta_name
        if not meta_path.is_file():
            continue
        try:
            dmeta = json.loads(meta_path.read_text(encoding="utf-8"))
            if meta_name == "autolife_deploy_meta.json":
                deploy_meta = dmeta
                _LOGGER.info(
                    "Detected autolife_deploy_meta.json | mode=%s expected_state_format=%s "
                    "action_semantics=%s calibration_fingerprint=%s",
                    dmeta.get("mode"),
                    dmeta.get("expected_state_format"),
                    dmeta.get("action_semantics"),
                    dmeta.get("calibration_fingerprint"),
                )
            if expected_state_format is None and dmeta.get("expected_state_format"):
                expected_state_format = str(dmeta["expected_state_format"])
            if calibration_fingerprint is None and dmeta.get("calibration_fingerprint"):
                calibration_fingerprint = str(dmeta["calibration_fingerprint"])
        except Exception as exc:  # noqa: BLE001
            _LOGGER.warning("Failed to parse %s: %s", meta_path, exc)
    return deploy_meta, expected_state_format, calibration_fingerprint


def validate_canonical_checkpoint_contract(
    *,
    ckpt_path: Path,
    has_norm_stats: bool,
    action_dim: int,
    preprocessor: Any,
    postprocessor: Any,
    deploy_meta: dict[str, Any] | None,
    allow_unverified_canonical: bool,
) -> None:
    """校验 ``canonical_e_star_20d`` 方案 A 部署契约与相对动作关闭红线。"""
    if not has_norm_stats or action_dim != 20:
        raise RuntimeError(
            f"{EXPECTED_ACTION_SEMANTICS} requires calibrated norm stats and action_dim=20 "
            f"(got has_norm_stats={has_norm_stats}, action_dim={action_dim})."
        )
    assert_relative_actions_disabled(preprocessor, postprocessor)
    if allow_unverified_canonical:
        return
    if deploy_meta is None:
        raise RuntimeError(
            f"{EXPECTED_ACTION_SEMANTICS} checkpoint lacks autolife_deploy_meta.json: {ckpt_path} "
            "(pass --allow-unverified-canonical only for controlled offline tests)."
        )
    if (
        deploy_meta.get("action_semantics") != EXPECTED_ACTION_SEMANTICS
        or deploy_meta.get("action_chunk_representation") != EXPECTED_ACTION_CHUNK_REPRESENTATION
        or deploy_meta.get("rotation_6d_order") != EXPECTED_ROTATION_6D_ORDER
        or not deploy_meta.get("expected_state_format")
    ):
        raise RuntimeError(
            f"Checkpoint autolife_deploy_meta.json failed Scheme A contract validation: {deploy_meta}"
        )


__all__ = [
    "DEFAULT_PI05_BASE_CHECKPOINT",
    "assert_relative_actions_disabled",
    "detect_has_norm_stats",
    "extract_state_quantiles",
    "inspect_processor_has_step",
    "load_deploy_metadata",
    "parse_camera_key_map",
    "resolve_camera_feature_map",
    "validate_canonical_checkpoint_contract",
    "verify_and_strict_load_pi05_weights",
]
