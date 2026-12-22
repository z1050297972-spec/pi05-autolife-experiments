"""Workstation GPU aiohttp.web inference server for pi0.5 (Contract C2).

Key features:
- Forces ``HF_HUB_OFFLINE=1`` and ``TRANSFORMERS_OFFLINE=1`` before importing
  ``transformers`` / ``lerobot`` so local cached weights never trigger network
  downloads or proxy traffic.
- Loads local ``lerobot/pi05_base`` with explicit ``dtype="bfloat16"``,
  ``device="cuda:0"``, ``num_inference_steps=10``, ``use_relative_actions=False``.
- Explicitly handles uncalibrated checkpoints lacking ``q01/q99`` normalization
  stats (clips input state to ``[-1, 1]`` for PaliGemma 256-bin discretization,
  emits ``has_norm_stats=False`` and ``action_semantics="base_uncalibrated_test"``),
  while automatically enabling full ``make_pre_post_processors`` when switching
  ``--checkpoint`` to a calibrated/fine-tuned model.
- Performs 1 dummy warmup pass on startup to eliminate cold-start latency spikes.
- Single-GPU serialized inference with non-blocking ``/health`` and fail-fast
  ``429 Too Many Requests`` backpressure protection (prevents queue buildup / OOM).
- Constant-time ``Authorization: Bearer <token>`` authentication on all endpoints.
- Supports ``--mock-model`` (zero GPU / zero torch) for fast protocol & CI tests.
"""

from __future__ import annotations

# Enforce offline HuggingFace / Transformers BEFORE any ML library is imported.
import os

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

import argparse
import asyncio
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import json
import logging
from pathlib import Path
import secrets
import sys
import time
from typing import Any, Protocol

from aiohttp import web
import numpy as np

# Allow running both as `python -m inference.workstation.server` and `python inference/workstation/server.py`.
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from inference.configs.loader import apply_config_defaults_to_parser  # type: ignore[no-redef]
    from inference.shared.protocol import (  # type: ignore[no-redef]
        CAMERA_NAMES,
        CONTENT_TYPE_INFER,
        MAX_PAYLOAD_BYTES,
        PROTOCOL_VERSION,
        VALID_ACTION_SEMANTICS,
        ActionSemantics,
        HealthResponse,
        InferRequest,
        InferResponse,
        ProtocolError,
        decode_infer_request,
        encode_infer_response,
        verify_bearer_token,
    )
else:
    from ..configs.loader import apply_config_defaults_to_parser
    from ..shared.protocol import (
        CAMERA_NAMES,
        CONTENT_TYPE_INFER,
        MAX_PAYLOAD_BYTES,
        PROTOCOL_VERSION,
        VALID_ACTION_SEMANTICS,
        ActionSemantics,
        HealthResponse,
        InferRequest,
        InferResponse,
        ProtocolError,
        decode_infer_request,
        encode_infer_response,
        verify_bearer_token,
    )

DEFAULT_PI05_BASE_CHECKPOINT = (
    "/home/shawn/.cache/huggingface/hub/"
    "models--lerobot--pi05_base/snapshots/"
    "22c30e5b34f9e7ab738b1b34fc2fc5ecfe2d28f0"
)
DEFAULT_TOKEN_ENV = "PI05_INFER_TOKEN"

_LOGGER = logging.getLogger("inference.server")


@dataclass(slots=True)
class EngineOutput:
    """Raw timing and chunk output produced by an inference engine."""

    chunk: np.ndarray  # (chunk_size, action_dim) float32
    preprocess_ms: float
    infer_ms: float
    postprocess_ms: float


class InferenceEngine(Protocol):
    """Protocol implemented by both ``PI05InferenceEngine`` and ``MockPI05Engine``."""

    model_id: str
    checkpoint: str
    device: str
    dtype: str
    chunk_size: int
    action_dim: int
    expected_state_dim: int
    has_norm_stats: bool
    action_semantics: ActionSemantics
    warmup_done: bool
    expected_state_format: str | None
    calibration_fingerprint: str | None
    state_q01: tuple[float, ...] | None
    state_q99: tuple[float, ...] | None
    num_inference_steps: int | None

    def warmup(self) -> float: ...
    def infer(self, req: InferRequest) -> EngineOutput: ...
    def close(self) -> None: ...


class MockPI05Engine:
    """Lightweight CPU-only deterministic mock engine (no torch/lerobot import)."""

    def __init__(
        self,
        *,
        model_id: str = "mock/pi05_base",
        checkpoint: str = "mock://pi05_base",
        device: str = "cpu",
        dtype: str = "float32",
        chunk_size: int = 50,
        action_dim: int = 32,
        expected_state_dim: int = 32,
        has_norm_stats: bool = False,
        action_semantics: ActionSemantics = "base_uncalibrated_test",
        latency_ms: float = 2.0,
        expected_state_format: str | None = None,
        calibration_fingerprint: str | None = None,
        state_q01: tuple[float, ...] | None = None,
        state_q99: tuple[float, ...] | None = None,
        num_inference_steps: int = 10,
    ) -> None:
        self.model_id = model_id
        self.checkpoint = checkpoint
        self.device = device
        self.dtype = dtype
        self.chunk_size = int(chunk_size)
        self.action_dim = int(action_dim)
        self.expected_state_dim = int(expected_state_dim)
        self.has_norm_stats = bool(has_norm_stats)
        self.action_semantics: ActionSemantics = action_semantics
        self.latency_ms = max(0.0, float(latency_ms))
        self.warmup_done = False
        self.expected_state_format = expected_state_format
        self.calibration_fingerprint = calibration_fingerprint
        self.state_q01 = None if state_q01 is None else tuple(float(v) for v in state_q01)
        self.state_q99 = None if state_q99 is None else tuple(float(v) for v in state_q99)
        self.num_inference_steps = int(num_inference_steps)

    def warmup(self) -> float:
        t0 = time.perf_counter()
        self.warmup_done = True
        return (time.perf_counter() - t0) * 1000.0

    def infer(self, req: InferRequest) -> EngineOutput:
        t0 = time.perf_counter()
        if self.has_norm_stats and req.state.shape[0] != self.expected_state_dim:
            raise ProtocolError(
                f"Calibrated model expects state dim {self.expected_state_dim}, "
                f"got {req.state.shape[0]}"
            )
        if not self.has_norm_stats and req.state.shape[0] > self.expected_state_dim:
            raise ProtocolError(
                f"State dim {req.state.shape[0]} exceeds max_state_dim {self.expected_state_dim}"
            )
        t_pre = (time.perf_counter() - t0) * 1000.0

        t1 = time.perf_counter()
        if self.latency_ms > 0.0:
            time.sleep(self.latency_ms / 1000.0)

        # Deterministic smooth low-amplitude test chunk tied to frame_seq and head brightness.
        head_mean = float(req.images["head"].mean()) / 255.0
        phase = float(req.frame_seq % 100) * 0.05 + head_mean
        if self.action_semantics == "canonical_e_star_20d" and self.action_dim == 20:
            chunk = np.zeros((self.chunk_size, 20), dtype=np.float32)
            t_steps = np.linspace(0.0, 1.0, self.chunk_size, dtype=np.float32)
            # Small smooth mm-level fingertip translation + identity rot6d + mid-open gripper
            chunk[:, 0] = 0.002 * np.sin(phase + t_steps * np.pi * 0.5)
            chunk[:, 3] = 1.0
            chunk[:, 7] = 1.0
            chunk[:, 9] = 0.5
            chunk[:, 10] = 0.002 * np.sin(phase + t_steps * np.pi * 0.5)
            chunk[:, 13] = 1.0
            chunk[:, 17] = 1.0
            chunk[:, 19] = 0.5
        else:
            steps = np.linspace(0.0, 1.0, self.chunk_size, dtype=np.float32)[:, None]
            dims = np.arange(self.action_dim, dtype=np.float32)[None, :]
            chunk = (0.25 * np.sin(phase + steps * np.pi * 0.5 + dims * 0.1)).astype(np.float32)
        t_inf = (time.perf_counter() - t1) * 1000.0

        return EngineOutput(
            chunk=chunk,
            preprocess_ms=t_pre,
            infer_ms=t_inf,
            postprocess_ms=0.05,
        )

    def close(self) -> None:
        return


def _parse_camera_key_map(spec: str | None) -> dict[str, str]:
    """Parse ``--camera-key-map head=key1,left_wrist=key2,right_wrist=key3``."""
    if not spec:
        return {}
    mapping: dict[str, str] = {}
    for item in spec.split(","):
        item = item.strip()
        if not item:
            continue
        if "=" not in item:
            raise ValueError(f"Invalid camera key map entry {item!r}; expected cam=feature_key")
        cam, feat_key = item.split("=", 1)
        cam = cam.strip()
        feat_key = feat_key.strip()
        if cam not in CAMERA_NAMES or not feat_key:
            raise ValueError(
                f"Camera map key must be one of {CAMERA_NAMES} with non-empty feature key, got {item!r}"
            )
        mapping[cam] = feat_key
    return mapping


def _resolve_camera_feature_map(
    image_feature_keys: list[str],
    explicit_map: dict[str, str] | None = None,
) -> dict[str, str]:
    """Map canonical protocol camera names to model ``observation.images.*`` feature keys.

    Explicitly excludes intentionally empty camera slots (``empty_camera_*``) so pure-UMI
    ablation checkpoints keep their zero-masked empty cameras unpopulated.
    """
    real_image_keys = [k for k in image_feature_keys if "empty_camera" not in k.lower()]
    if not real_image_keys:
        raise ValueError(f"Model declares no real non-empty image features: {image_feature_keys}")

    if explicit_map:
        seen_dests: set[str] = set()
        resolved: dict[str, str] = {}
        for cam, key in explicit_map.items():
            if "empty_camera" in key.lower():
                raise ValueError(
                    f"Explicit camera_key_map cannot map camera {cam!r} to empty slot {key!r}"
                )
            if key not in real_image_keys:
                raise ValueError(
                    f"Explicit camera_key_map entry {cam}={key!r} is not in real model image_features "
                    f"{real_image_keys}"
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

    # Standard pi05_base / OpenPI keys
    pi05_defaults = {
        "head": "observation.images.base_0_rgb",
        "left_wrist": "observation.images.left_wrist_0_rgb",
        "right_wrist": "observation.images.right_wrist_0_rgb",
    }
    if all(k in real_image_keys for k in pi05_defaults.values()):
        return dict(pi05_defaults)

    # Heuristic mapping for custom/fine-tuned LeRobot checkpoints (e.g. AutoLife or pure UMI)
    resolved = {}
    remaining = list(real_image_keys)

    def _pop_match(keywords: tuple[str, ...]) -> str | None:
        for key in list(remaining):
            low = key.lower()
            if any(kw in low for kw in keywords):
                remaining.remove(key)
                return key
        return None

    left_key = _pop_match(("left_wrist", "wrist_l", "hand_left", "left"))
    if left_key:
        resolved["left_wrist"] = left_key

    right_key = _pop_match(("right_wrist", "wrist_r", "hand_right", "right", "image2"))
    if right_key:
        resolved["right_wrist"] = right_key

    head_key = _pop_match(("base_0", "head", "high", "top", "front", "ego", "image"))
    if head_key:
        resolved["head"] = head_key

    # Assign any remaining unmapped real model keys deterministically
    for cam in CAMERA_NAMES:
        if cam not in resolved and remaining:
            resolved[cam] = remaining.pop(0)

    if not resolved or set(resolved.values()) != set(real_image_keys):
        raise ValueError(
            f"Could not map protocol cameras {CAMERA_NAMES} cleanly onto real features {real_image_keys}"
        )
    return resolved


def _inspect_processor_has_step(checkpoint_dir: Path, filename: str, step_name: str) -> bool:
    cfg_path = checkpoint_dir / filename
    if not cfg_path.is_file():
        return False
    try:
        data = json.loads(cfg_path.read_text(encoding="utf-8"))
        steps = data.get("steps", [])
        return any(
            isinstance(step, dict) and step.get("registry_name") == step_name
            for step in steps
        )
    except Exception:
        return False


def _detect_has_norm_stats(preprocessor: Any, postprocessor: Any) -> bool:
    """Detect whether loaded pre/post processors carry real normalization statistics.

    ``lerobot/pi05_base`` ships with ``normalizer_processor.features == {}`` and no
    ``q01/q99`` tensors, whereas calibrated/fine-tuned checkpoints populate both
    ``observation.state`` and ``action`` stats.
    """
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


def _extract_state_quantiles(
    preprocessor: Any,
) -> tuple[tuple[float, ...] | None, tuple[float, ...] | None]:
    """Extract ``(q01, q99)`` state quantiles from a loaded LeRobot preprocessor if present."""
    for step in getattr(preprocessor, "steps", []):
        tensor_stats = getattr(step, "_tensor_stats", None)
        if not isinstance(tensor_stats, dict):
            continue
        st = tensor_stats.get("observation.state")
        if not isinstance(st, dict):
            continue
        q01_t = st.get("q01")
        q99_t = st.get("q99")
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
                return (
                    tuple(float(v) for v in q01_arr.tolist()),
                    tuple(float(v) for v in q99_arr.tolist()),
                )
        except Exception:
            continue
    return None, None


def _verify_and_strict_load_pi05_weights(policy: Any, ckpt_path: Path) -> int:
    """Strictly verify & load ``model.safetensors`` into ``PI05Policy`` without swallowing errors.

    LeRobot 0.6.2's ``PI05Policy.from_pretrained`` catches missing/corrupt files and strict
    ``load_state_dict`` errors, returning an uninitialized model. This helper enforces
    exact weight presence, remapped key coverage, and strict tensor shape loading.
    """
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
    remapped_sd = {
        (k if k.startswith("model.") else f"model.{k}"): v for k, v in fixed_sd.items()
    }
    if hasattr(policy, "_prepare_pretrained_state_dict"):
        remapped_sd = policy._prepare_pretrained_state_dict(remapped_sd)

    # Strict load raises immediately on any missing/unexpected/shape-mismatched tensor.
    policy.load_state_dict(remapped_sd, strict=True)
    return len(remapped_sd)


def _assert_relative_actions_disabled(preprocessor: Any, postprocessor: Any) -> None:
    """Verify neither preprocessor nor postprocessor has active relative-action transforms."""
    for label, pipe in (("preprocessor", preprocessor), ("postprocessor", postprocessor)):
        for step in getattr(pipe, "steps", []):
            name = type(step).__name__
            if name in ("RelativeActionsProcessorStep", "AbsoluteActionsProcessorStep"):
                if bool(getattr(step, "enabled", False)):
                    raise RuntimeError(
                        f"Refusing canonical_e_star_20d checkpoint with enabled {name} in {label} "
                        "(Scheme A actions are already SE(3) local deltas)."
                    )


class PI05InferenceEngine:
    """Real GPU pi0.5 inference engine backed by local offline LeRobot weights."""

    def __init__(
        self,
        *,
        checkpoint: str = DEFAULT_PI05_BASE_CHECKPOINT,
        model_id: str | None = None,
        device: str = "cuda:0",
        dtype: str = "bfloat16",
        num_inference_steps: int = 10,
        action_semantics: ActionSemantics | None = None,
        camera_key_map: dict[str, str] | None = None,
        allow_unverified_canonical: bool = False,
    ) -> None:
        # Enforce offline env again in case server was imported as a library.
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"

        if isinstance(num_inference_steps, bool) or not isinstance(num_inference_steps, int):
            raise ValueError(f"num_inference_steps must be an int, got {num_inference_steps!r}")
        if not (1 <= num_inference_steps <= 100):
            raise ValueError(
                f"num_inference_steps must be in [1, 100], got {num_inference_steps}"
            )

        import torch
        from lerobot.configs.policies import PreTrainedConfig
        from lerobot.policies.factory import make_pre_post_processors
        from lerobot.policies.pi05 import PI05Policy
        from lerobot.utils.constants import ACTION, OBS_STATE

        self._torch = torch
        self._action_key = ACTION
        self._state_key = OBS_STATE

        ckpt_path = Path(checkpoint).expanduser()
        if not ckpt_path.exists():
            raise FileNotFoundError(
                f"Local checkpoint path does not exist (HF_HUB_OFFLINE=1): {ckpt_path}"
            )

        if device.startswith("cuda") and not torch.cuda.is_available():
            raise RuntimeError(f"Requested CUDA device {device!r} but CUDA is not available")
        if dtype not in ("bfloat16", "float32"):
            raise ValueError(f"Unsupported dtype {dtype!r}; expected 'bfloat16' or 'float32'")

        self.checkpoint = str(ckpt_path.resolve())
        self.device = device
        self.dtype = dtype
        self.num_inference_steps = int(num_inference_steps)
        self.model_id = model_id or self._infer_model_id(ckpt_path)

        _LOGGER.info(
            "Loading offline pi0.5 config from %s (device=%s, dtype=%s, steps=%d)",
            self.checkpoint,
            device,
            dtype,
            self.num_inference_steps,
        )
        config = PreTrainedConfig.from_pretrained(self.checkpoint, local_files_only=True)
        # Explicit overrides required for pi05_base (which defaults to float32 + mps).
        config.dtype = dtype
        config.device = device
        config.num_inference_steps = self.num_inference_steps
        config.use_relative_actions = False
        config.validate_features()

        # Construct policy and strictly verify/load weights (bypassing LeRobot's silent catch).
        self.policy = PI05Policy(config)
        loaded_tensors = _verify_and_strict_load_pi05_weights(self.policy, ckpt_path)
        self.policy.to(device=device)
        self.policy.eval()
        _LOGGER.info("Strictly verified & loaded %d weight tensors from %s", loaded_tensors, ckpt_path)

        # Build pre/post processors from local checkpoint files without network calls.
        pre_overrides: dict[str, Any] = {}
        post_overrides: dict[str, Any] = {}
        if _inspect_processor_has_step(ckpt_path, "policy_preprocessor.json", "device_processor"):
            pre_overrides["device_processor"] = {"device": device}
        if _inspect_processor_has_step(ckpt_path, "policy_postprocessor.json", "device_processor"):
            post_overrides["device_processor"] = {"device": "cpu"}

        has_local_processors = (ckpt_path / "policy_preprocessor.json").is_file() and (
            ckpt_path / "policy_postprocessor.json"
        ).is_file()
        if has_local_processors:
            self.preprocessor, self.postprocessor = make_pre_post_processors(
                policy_cfg=self.policy.config,
                pretrained_path=self.checkpoint,
                preprocessor_overrides=pre_overrides,
                postprocessor_overrides=post_overrides,
            )
        else:
            self.preprocessor, self.postprocessor = make_pre_post_processors(
                policy_cfg=self.policy.config,
                pretrained_path=None,
            )

        self.has_norm_stats = _detect_has_norm_stats(self.preprocessor, self.postprocessor)
        self.chunk_size = int(self.policy.config.chunk_size)
        self.action_dim = int(self.policy.config.output_features[ACTION].shape[0])
        self.expected_state_dim = int(self.policy.config.input_features[OBS_STATE].shape[0])
        self.max_state_dim = int(getattr(self.policy.config, "max_state_dim", self.expected_state_dim))

        if action_semantics is not None:
            if action_semantics not in VALID_ACTION_SEMANTICS:
                raise ValueError(f"Invalid action_semantics: {action_semantics!r}")
            self.action_semantics = action_semantics
        elif not self.has_norm_stats:
            self.action_semantics = "base_uncalibrated_test"
        elif self.action_dim == 20:
            self.action_semantics = "canonical_e_star_20d"
        elif self.action_dim == 7:
            self.action_semantics = "delta_eef_7d"
        else:
            self.action_semantics = "base_uncalibrated_test"

        image_feature_keys = list(self.policy.config.image_features.keys())
        self.camera_feature_map = _resolve_camera_feature_map(
            image_feature_keys, explicit_map=camera_key_map
        )
        self.warmup_done = False
        self.expected_state_format: str | None = None
        self.calibration_fingerprint: str | None = None
        self.state_q01, self.state_q99 = (
            _extract_state_quantiles(self.preprocessor) if self.has_norm_stats else (None, None)
        )

        deploy_meta: dict[str, Any] | None = None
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
                if self.expected_state_format is None and dmeta.get("expected_state_format"):
                    self.expected_state_format = str(dmeta["expected_state_format"])
                if self.calibration_fingerprint is None and dmeta.get("calibration_fingerprint"):
                    self.calibration_fingerprint = str(dmeta["calibration_fingerprint"])
            except Exception as exc:  # noqa: BLE001
                _LOGGER.warning("Failed to parse %s: %s", meta_path, exc)

        if self.action_semantics == "canonical_e_star_20d":
            if not self.has_norm_stats or self.action_dim != 20:
                raise RuntimeError(
                    f"canonical_e_star_20d requires calibrated norm stats and action_dim=20 "
                    f"(got has_norm_stats={self.has_norm_stats}, action_dim={self.action_dim})."
                )
            _assert_relative_actions_disabled(self.preprocessor, self.postprocessor)
            if not allow_unverified_canonical:
                if deploy_meta is None:
                    raise RuntimeError(
                        f"canonical_e_star_20d checkpoint lacks autolife_deploy_meta.json: {ckpt_path} "
                        "(pass --allow-unverified-canonical only for controlled offline tests)."
                    )
                if (
                    deploy_meta.get("action_semantics") != "canonical_e_star_20d"
                    or deploy_meta.get("action_chunk_representation") != "chunk_anchored_se3"
                    or deploy_meta.get("rotation_6d_order") != "column_major_r00_r10_r20_r01_r11_r21"
                    or not deploy_meta.get("expected_state_format")
                ):
                    raise RuntimeError(
                        f"Checkpoint autolife_deploy_meta.json failed Scheme A contract validation: {deploy_meta}"
                    )

        _LOGGER.info(
            "Loaded %s | device=%s dtype=%s chunk=(%d,%d) state_dim=%d "
            "has_norm_stats=%s action_semantics=%s cameras=%s",
            self.model_id,
            self.device,
            self.dtype,
            self.chunk_size,
            self.action_dim,
            self.expected_state_dim,
            self.has_norm_stats,
            self.action_semantics,
            self.camera_feature_map,
        )

    @staticmethod
    def _infer_model_id(ckpt_path: Path) -> str:
        parts = ckpt_path.parts
        for part in parts:
            if part.startswith("models--"):
                return part[len("models--") :].replace("--", "/")
        return ckpt_path.name

    def _cuda_sync(self) -> None:
        if self.device.startswith("cuda"):
            self._torch.cuda.synchronize(self.device)

    def _prepare_state(self, state: np.ndarray) -> Any:
        torch = self._torch
        arr = np.asarray(state, dtype=np.float32)
        if self.has_norm_stats:
            if arr.shape[0] != self.expected_state_dim:
                raise ProtocolError(
                    f"Calibrated model expects state dim {self.expected_state_dim}, "
                    f"got {arr.shape[0]}"
                )
            return torch.from_numpy(arr.copy())

        # Uncalibrated pi05_base baseline mode:
        # 1) Reject oversized state vectors.
        # 2) Clip to [-1.0, 1.0] so PaliGemma 256-bin discretization produces bins in [0, 255].
        # 3) Right zero-pad to expected_state_dim (32 for pi05_base).
        if arr.shape[0] > self.max_state_dim:
            raise ProtocolError(
                f"State dim {arr.shape[0]} exceeds max_state_dim {self.max_state_dim}"
            )
        clipped = np.clip(arr, -1.0, 1.0).astype(np.float32, copy=False)
        if clipped.shape[0] < self.expected_state_dim:
            padded = np.zeros((self.expected_state_dim,), dtype=np.float32)
            padded[: clipped.shape[0]] = clipped
            clipped = padded
        return torch.from_numpy(clipped.copy())

    def _build_observation(self, req: InferRequest) -> dict[str, Any]:
        torch = self._torch
        obs: dict[str, Any] = {
            self._state_key: self._prepare_state(req.state),
            "task": req.task,
        }
        for cam_name, feature_key in self.camera_feature_map.items():
            img_rgb = req.images[cam_name]  # (224, 224, 3) uint8
            # PI05Policy._preprocess_images expects float32 CHW in [0.0, 1.0]
            tensor = (
                torch.from_numpy(img_rgb)
                .permute(2, 0, 1)
                .contiguous()
                .to(dtype=torch.float32)
                .div_(255.0)
            )
            obs[feature_key] = tensor
        return obs

    def infer(self, req: InferRequest) -> EngineOutput:
        torch = self._torch

        t0 = time.perf_counter()
        raw_obs = self._build_observation(req)
        batch = self.preprocessor(raw_obs)
        t_pre = (time.perf_counter() - t0) * 1000.0

        self._cuda_sync()
        t1 = time.perf_counter()
        with torch.inference_mode():
            actions = self.policy.predict_action_chunk(batch)
        self._cuda_sync()
        t_inf = (time.perf_counter() - t1) * 1000.0

        t2 = time.perf_counter()
        # Always cast actions to float32 before unnormalization to eliminate any bfloat16 rounding drift.
        actions_f32 = actions.to(dtype=torch.float32) if isinstance(actions, torch.Tensor) else actions
        if self.has_norm_stats:
            actions_out = self.postprocessor(actions_f32)
        else:
            # In uncalibrated baseline mode, unnormalizer has empty features;
            # keep output explicitly as raw (chunk_size, action_dim) float32.
            actions_out = actions_f32.detach().to(device="cpu", dtype=torch.float32)

        if isinstance(actions_out, torch.Tensor):
            chunk_np = actions_out.detach().to(device="cpu", dtype=torch.float32).numpy()
        else:
            chunk_np = np.asarray(actions_out, dtype=np.float32)

        if chunk_np.ndim == 3 and chunk_np.shape[0] == 1:
            chunk_np = chunk_np[0]
        if chunk_np.ndim != 2:
            raise RuntimeError(f"Unexpected model output chunk shape: {chunk_np.shape}")
        if not np.all(np.isfinite(chunk_np)):
            raise RuntimeError("Model produced NaN or Inf values in action chunk")
        t_post = (time.perf_counter() - t2) * 1000.0

        return EngineOutput(
            chunk=np.ascontiguousarray(chunk_np, dtype=np.float32),
            preprocess_ms=t_pre,
            infer_ms=t_inf,
            postprocess_ms=t_post,
        )

    def warmup(self) -> float:
        _LOGGER.info("Running 1 dummy warmup pass on %s...", self.device)
        t0 = time.perf_counter()
        zero_img = np.zeros((224, 224, 3), dtype=np.uint8)
        dummy_req = InferRequest(
            request_id="warmup-0",
            frame_seq=0,
            client_ts_ns=time.time_ns(),
            image_encoding="raw_rgb224",
            task="warmup",
            state=np.zeros((self.expected_state_dim,), dtype=np.float32),
            images={cam: zero_img for cam in CAMERA_NAMES},
        )
        self.policy.reset()
        out = self.infer(dummy_req)
        self.policy.reset()
        self.warmup_done = True
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        _LOGGER.info(
            "Warmup complete in %.1f ms (infer=%.1f ms, chunk=%s)",
            elapsed_ms,
            out.infer_ms,
            tuple(out.chunk.shape),
        )
        return elapsed_ms

    def close(self) -> None:
        try:
            del self.policy
            del self.preprocessor
            del self.postprocessor
        except AttributeError:
            pass
        if self.device.startswith("cuda") and self._torch.cuda.is_available():
            self._torch.cuda.empty_cache()


class InferenceServerApp:
    """aiohttp.web wrapper adding auth, single-GPU lock, and backpressure control."""

    def __init__(
        self,
        engine: InferenceEngine,
        *,
        token: str,
        max_wait_ms: float = 0.0,
    ) -> None:
        if not token or not token.strip():
            raise ValueError("Server Bearer token must be non-empty")
        self.engine = engine
        self.token = token
        self.max_wait_s = max(0.0, float(max_wait_ms) / 1000.0)
        self._infer_lock = asyncio.Lock()
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="pi05-gpu")
        self._busy = False
        self._ready = False
        self._requests_served = 0
        self._server_generation_id = secrets.token_hex(8)

    def build_app(self) -> web.Application:
        app = web.Application(client_max_size=MAX_PAYLOAD_BYTES + 4096)
        app.router.add_get("/health", self.handle_health)
        app.router.add_post("/infer", self.handle_infer)
        app.on_startup.append(self._on_startup)
        app.on_cleanup.append(self._on_cleanup)
        return app

    async def _on_startup(self, _app: web.Application) -> None:
        loop = asyncio.get_running_loop()
        if not self.engine.warmup_done:
            await loop.run_in_executor(self._executor, self.engine.warmup)
        self._ready = True

    async def _on_cleanup(self, _app: web.Application) -> None:
        self._ready = False
        loop = asyncio.get_running_loop()
        try:
            await loop.run_in_executor(self._executor, self.engine.close)
        finally:
            self._executor.shutdown(wait=True, cancel_futures=False)

    def _check_auth(self, request: web.Request) -> web.Response | None:
        auth = request.headers.get("Authorization")
        if not verify_bearer_token(auth, self.token):
            return web.json_response(
                {"error": "Unauthorized: invalid or missing Bearer token", "code": "unauthorized"},
                status=401,
            )
        return None

    async def handle_health(self, request: web.Request) -> web.Response:
        auth_err = self._check_auth(request)
        if auth_err is not None:
            return auth_err

        health = HealthResponse(
            status="ok" if self._ready else "warming_up",
            ready=self._ready,
            busy=self._busy,
            model_id=self.engine.model_id,
            checkpoint=self.engine.checkpoint,
            device=self.engine.device,
            dtype=self.engine.dtype,
            chunk_size=self.engine.chunk_size,
            action_dim=self.engine.action_dim,
            expected_state_dim=self.engine.expected_state_dim,
            has_norm_stats=self.engine.has_norm_stats,
            action_semantics=self.engine.action_semantics,
            warmup_done=self.engine.warmup_done,
            requests_served=self._requests_served,
            server_ts_ns=time.time_ns(),
            expected_state_format=getattr(self.engine, "expected_state_format", None),
            calibration_fingerprint=getattr(self.engine, "calibration_fingerprint", None),
            state_q01=getattr(self.engine, "state_q01", None),
            state_q99=getattr(self.engine, "state_q99", None),
            num_inference_steps=getattr(self.engine, "num_inference_steps", None),
            server_generation_id=self._server_generation_id,
        )
        return web.json_response(health.to_dict(), status=200)

    async def handle_infer(self, request: web.Request) -> web.Response:
        t_start = time.perf_counter()
        auth_err = self._check_auth(request)
        if auth_err is not None:
            return auth_err

        if not self._ready:
            return web.json_response(
                {"error": "Model is still warming up", "code": "not_ready"},
                status=503,
            )

        content_length = request.content_length
        if content_length is not None and content_length > MAX_PAYLOAD_BYTES:
            return web.json_response(
                {
                    "error": f"Payload size {content_length} exceeds limit {MAX_PAYLOAD_BYTES}",
                    "code": "payload_too_large",
                },
                status=413,
            )

        try:
            raw_body = await request.read()
        except web.HTTPRequestEntityTooLarge:
            return web.json_response(
                {
                    "error": f"Payload exceeds max limit {MAX_PAYLOAD_BYTES}",
                    "code": "payload_too_large",
                },
                status=413,
            )

        try:
            infer_req = decode_infer_request(raw_body)
        except ProtocolError as exc:
            return web.json_response(
                {"error": str(exc), "code": "invalid_request"},
                status=exc.status_code,
            )

        # Single-GPU serialization + backpressure protection.
        acquired = False
        if self.max_wait_s <= 0.0:
            if self._infer_lock.locked():
                return web.json_response(
                    {
                        "error": "GPU inference engine is busy; retry after current step completes",
                        "code": "server_busy",
                    },
                    status=429,
                )
            await self._infer_lock.acquire()
            acquired = True
        else:
            try:
                await asyncio.wait_for(self._infer_lock.acquire(), timeout=self.max_wait_s)
                acquired = True
            except asyncio.TimeoutError:
                return web.json_response(
                    {
                        "error": f"GPU inference engine busy for > {self.max_wait_s * 1000.0:.1f} ms",
                        "code": "server_busy",
                    },
                    status=429,
                )

        self._busy = True
        loop = asyncio.get_running_loop()
        worker_fut = loop.run_in_executor(self._executor, self.engine.infer, infer_req)

        def _release_on_done(_fut: Any) -> None:
            self._busy = False
            if acquired and self._infer_lock.locked():
                self._infer_lock.release()

        worker_fut.add_done_callback(_release_on_done)
        try:
            out: EngineOutput = await asyncio.shield(worker_fut)
            self._requests_served += 1
        except ProtocolError as exc:
            return web.json_response(
                {"error": str(exc), "code": "invalid_request"},
                status=exc.status_code,
            )
        except asyncio.CancelledError:
            # Lock and busy flag stay held until the underlying GPU worker actually finishes.
            raise
        except Exception as exc:
            _LOGGER.exception("Inference failed for frame_seq=%s", infer_req.frame_seq)
            return web.json_response(
                {"error": f"Internal inference error: {exc}", "code": "inference_error"},
                status=500,
            )

        server_total_ms = (time.perf_counter() - t_start) * 1000.0
        resp = InferResponse(
            protocol_version=PROTOCOL_VERSION,
            request_id=infer_req.request_id,
            frame_seq=infer_req.frame_seq,
            server_ts_ns=time.time_ns(),
            chunk=out.chunk,
            infer_ms=out.infer_ms,
            decode_ms=infer_req.decode_ms,
            preprocess_ms=out.preprocess_ms,
            postprocess_ms=out.postprocess_ms,
            server_total_ms=server_total_ms,
            has_norm_stats=self.engine.has_norm_stats,
            action_semantics=self.engine.action_semantics,
            model_id=self.engine.model_id,
            device=self.engine.device,
            dtype=self.engine.dtype,
            server_generation_id=self._server_generation_id,
        )
        body = encode_infer_response(resp)
        return web.Response(body=body, status=200, content_type="application/json")


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="AutoLife 310 <-> Workstation pi0.5 offline GPU inference server (aiohttp)."
    )
    parser.add_argument(
        "--config",
        default=None,
        help="Path to workstation hyperparameter YAML/JSON (e.g. inference/configs/workstation_pi05.yaml); CLI flags override config values",
    )
    parser.add_argument(
        "--host",
        default="127.0.0.1",
        help="Bind host: '0.0.0.0' for same Wi-Fi LAN or '127.0.0.1' for ssh -R tunnel (default: 127.0.0.1)",
    )
    parser.add_argument("--port", type=int, default=8080, help="Bind port (default: 8080)")
    parser.add_argument(
        "--token",
        default=os.environ.get(DEFAULT_TOKEN_ENV, ""),
        help=f"Required Bearer token (or set env {DEFAULT_TOKEN_ENV})",
    )
    parser.add_argument(
        "--generate-ephemeral-token",
        action="store_true",
        help="Generate and print a random session Bearer token if --token is omitted",
    )
    parser.add_argument(
        "--checkpoint",
        default=DEFAULT_PI05_BASE_CHECKPOINT,
        help="Local checkpoint directory (default: cached lerobot/pi05_base snapshot)",
    )
    parser.add_argument("--model-id", default=None, help="Override reported model_id")
    parser.add_argument(
        "--device",
        default="cuda:0",
        help="PyTorch device, e.g. 'cuda:0' or 'cuda:1' for dual-GPU A/B testing",
    )
    parser.add_argument(
        "--dtype",
        choices=("bfloat16", "float32"),
        default="bfloat16",
        help="Model precision (default: bfloat16; overrides pi05_base float32)",
    )
    parser.add_argument(
        "--num-inference-steps",
        type=int,
        default=10,
        help="Flow-matching denoising steps (default: 10)",
    )
    parser.add_argument(
        "--action-semantics",
        choices=VALID_ACTION_SEMANTICS,
        default=None,
        help="Override action_semantics reported to client (auto-detected by default)",
    )
    parser.add_argument(
        "--allow-unverified-canonical",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Allow canonical_e_star_20d checkpoint without autolife_deploy_meta.json (offline testing only)",
    )
    parser.add_argument(
        "--camera-key-map",
        default=None,
        help="Optional comma-separated map e.g. head=observation.images.base_0_rgb,...",
    )
    parser.add_argument(
        "--max-wait-ms",
        type=float,
        default=0.0,
        help="Max ms to wait when GPU is busy before returning 429 (default: 0 = fail-fast)",
    )
    parser.add_argument(
        "--mock-model",
        action="store_true",
        help="Run lightweight CPU mock engine without loading GPU weights",
    )
    parser.add_argument("--mock-chunk-size", type=int, default=50)
    parser.add_argument("--mock-action-dim", type=int, default=32)
    parser.add_argument("--mock-latency-ms", type=float, default=2.0)
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=("DEBUG", "INFO", "WARNING", "ERROR"),
    )
    return parser


def parse_server_args(argv: list[str] | None = None) -> tuple[argparse.Namespace, Path | None]:
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    parser = build_arg_parser()
    cfg_path = apply_config_defaults_to_parser(
        parser,
        raw_argv,
        section_keys=frozenset({"server", "model"}),
        kv_map_keys=frozenset({"camera_key_map"}),
    )
    return parser.parse_args(raw_argv), cfg_path


def main(argv: list[str] | None = None) -> None:
    args, cfg_path = parse_server_args(argv)
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    if cfg_path is not None:
        _LOGGER.info("Loaded workstation inference hyperparameters from %s", cfg_path)

    token = args.token.strip()
    if not token:
        if args.generate_ephemeral_token:
            token = secrets.token_urlsafe(24)
            _LOGGER.warning("Generated ephemeral Bearer token: %s", token)
        else:
            raise SystemExit(
                f"ERROR: Bearer token is required (--token or {DEFAULT_TOKEN_ENV}) "
                "to protect the inference endpoint on shared Wi-Fi. "
                "Pass --generate-ephemeral-token for a one-off dev token."
            )

    if not (1 <= args.num_inference_steps <= 100):
        raise SystemExit(
            f"ERROR: --num-inference-steps must be in [1, 100], got {args.num_inference_steps}"
        )

    if args.mock_model:
        engine: InferenceEngine = MockPI05Engine(
            model_id=args.model_id or "mock/pi05_base",
            chunk_size=args.mock_chunk_size,
            action_dim=args.mock_action_dim,
            action_semantics=args.action_semantics or "base_uncalibrated_test",
            latency_ms=args.mock_latency_ms,
            num_inference_steps=args.num_inference_steps,
        )
    else:
        camera_map = _parse_camera_key_map(args.camera_key_map)
        engine = PI05InferenceEngine(
            checkpoint=args.checkpoint,
            model_id=args.model_id,
            device=args.device,
            dtype=args.dtype,
            num_inference_steps=args.num_inference_steps,
            action_semantics=args.action_semantics,
            camera_key_map=camera_map or None,
            allow_unverified_canonical=bool(args.allow_unverified_canonical),
        )

    server = InferenceServerApp(engine, token=token, max_wait_ms=args.max_wait_ms)
    app = server.build_app()
    _LOGGER.info(
        "Starting pi0.5 inference server on http://%s:%d (protocol=%s, content_type=%s)",
        args.host,
        args.port,
        PROTOCOL_VERSION,
        CONTENT_TYPE_INFER,
    )
    web.run_app(app, host=args.host, port=args.port, access_log=None)


if __name__ == "__main__":
    main()
