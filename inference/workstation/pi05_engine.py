"""工作站端 RTX 3090 本地离线 π0.5 GPU 推理引擎（``strict=True`` 权重加载与 float32 反归一化）。"""

from __future__ import annotations

import os

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

import logging
from pathlib import Path
import time
from typing import Any

import numpy as np

from inference.shared.frame_header import (
    CAMERA_NAMES,
    VALID_ACTION_SEMANTICS,
    ActionSemantics,
    ProtocolError,
)
from inference.shared.request_codec import InferRequest
from inference.workstation.checkpoint_validator import (
    DEFAULT_PI05_BASE_CHECKPOINT,
    detect_has_norm_stats,
    extract_state_quantiles,
    inspect_processor_has_step,
    load_deploy_metadata,
    resolve_camera_feature_map,
    validate_canonical_checkpoint_contract,
    verify_and_strict_load_pi05_weights,
)
from inference.workstation.mock_engine import EngineOutput

_LOGGER = logging.getLogger("inference.server")


class PI05InferenceEngine:
    """基于本地离线 LeRobot 权重的真机 GPU π0.5 推理引擎。"""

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
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"

        if isinstance(num_inference_steps, bool) or not isinstance(num_inference_steps, int):
            raise ValueError(f"num_inference_steps must be an int, got {num_inference_steps!r}")
        if not (1 <= num_inference_steps <= 100):
            raise ValueError(f"num_inference_steps must be in [1, 100], got {num_inference_steps}")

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
            raise FileNotFoundError(f"Local checkpoint path does not exist (HF_HUB_OFFLINE=1): {ckpt_path}")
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
            self.checkpoint, device, dtype, self.num_inference_steps,
        )
        config = PreTrainedConfig.from_pretrained(self.checkpoint, local_files_only=True)
        config.dtype = dtype
        config.device = device
        config.num_inference_steps = self.num_inference_steps
        config.use_relative_actions = False
        config.validate_features()

        self.policy = PI05Policy(config)
        loaded_tensors = verify_and_strict_load_pi05_weights(self.policy, ckpt_path)
        self.policy.to(device=device)
        self.policy.eval()
        _LOGGER.info("Strictly verified & loaded %d weight tensors from %s", loaded_tensors, ckpt_path)

        pre_overrides: dict[str, Any] = {}
        post_overrides: dict[str, Any] = {}
        if inspect_processor_has_step(ckpt_path, "policy_preprocessor.json", "device_processor"):
            pre_overrides["device_processor"] = {"device": device}
        if inspect_processor_has_step(ckpt_path, "policy_postprocessor.json", "device_processor"):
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
                policy_cfg=self.policy.config, pretrained_path=None
            )

        self.has_norm_stats = detect_has_norm_stats(self.preprocessor, self.postprocessor)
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

        self.camera_feature_map = resolve_camera_feature_map(
            list(self.policy.config.image_features.keys()), explicit_map=camera_key_map
        )
        self.warmup_done = False
        self.state_q01, self.state_q99 = (
            extract_state_quantiles(self.preprocessor) if self.has_norm_stats else (None, None)
        )
        deploy_meta, self.expected_state_format, self.calibration_fingerprint = load_deploy_metadata(ckpt_path)

        if self.action_semantics == "canonical_e_star_20d":
            validate_canonical_checkpoint_contract(
                ckpt_path=ckpt_path,
                has_norm_stats=self.has_norm_stats,
                action_dim=self.action_dim,
                preprocessor=self.preprocessor,
                postprocessor=self.postprocessor,
                deploy_meta=deploy_meta,
                allow_unverified_canonical=allow_unverified_canonical,
            )

        _LOGGER.info(
            "Loaded %s | device=%s dtype=%s chunk=(%d,%d) state_dim=%d "
            "has_norm_stats=%s action_semantics=%s cameras=%s",
            self.model_id, self.device, self.dtype, self.chunk_size, self.action_dim,
            self.expected_state_dim, self.has_norm_stats, self.action_semantics, self.camera_feature_map,
        )

    @staticmethod
    def _infer_model_id(ckpt_path: Path) -> str:
        for part in ckpt_path.parts:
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
                    f"Calibrated model expects state dim {self.expected_state_dim}, got {arr.shape[0]}"
                )
            return torch.from_numpy(arr.copy())
        if arr.shape[0] > self.max_state_dim:
            raise ProtocolError(f"State dim {arr.shape[0]} exceeds max_state_dim {self.max_state_dim}")
        clipped = np.clip(arr, -1.0, 1.0).astype(np.float32, copy=False)
        if clipped.shape[0] < self.expected_state_dim:
            padded = np.zeros((self.expected_state_dim,), dtype=np.float32)
            padded[: clipped.shape[0]] = clipped
            clipped = padded
        return torch.from_numpy(clipped.copy())

    def _build_observation(self, req: InferRequest) -> dict[str, Any]:
        torch = self._torch
        obs: dict[str, Any] = {self._state_key: self._prepare_state(req.state), "task": req.task}
        for cam_name, feature_key in self.camera_feature_map.items():
            tensor = (
                torch.from_numpy(req.images[cam_name])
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
        batch = self.preprocessor(self._build_observation(req))
        t_pre = (time.perf_counter() - t0) * 1000.0

        self._cuda_sync()
        t1 = time.perf_counter()
        with torch.inference_mode():
            actions = self.policy.predict_action_chunk(batch)
        self._cuda_sync()
        t_inf = (time.perf_counter() - t1) * 1000.0

        t2 = time.perf_counter()
        actions_f32 = actions.to(dtype=torch.float32) if isinstance(actions, torch.Tensor) else actions
        if self.has_norm_stats:
            actions_out = self.postprocessor(actions_f32)
        else:
            actions_out = actions_f32.detach().to(device="cpu", dtype=torch.float32)

        chunk_np = (
            actions_out.detach().to(device="cpu", dtype=torch.float32).numpy()
            if isinstance(actions_out, torch.Tensor)
            else np.asarray(actions_out, dtype=np.float32)
        )
        if chunk_np.ndim == 3 and chunk_np.shape[0] == 1:
            chunk_np = chunk_np[0]
        if chunk_np.ndim != 2:
            raise RuntimeError(f"Unexpected model output chunk shape: {chunk_np.shape}")
        if not np.all(np.isfinite(chunk_np)):
            raise RuntimeError("Model produced NaN or Inf values in action chunk")
        t_post = (time.perf_counter() - t2) * 1000.0
        return EngineOutput(chunk=np.ascontiguousarray(chunk_np, dtype=np.float32), preprocess_ms=t_pre, infer_ms=t_inf, postprocess_ms=t_post)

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
        _LOGGER.info("Warmup complete in %.1f ms (infer=%.1f ms, chunk=%s)", elapsed_ms, out.infer_ms, tuple(out.chunk.shape))
        return elapsed_ms

    def close(self) -> None:
        for attr in ("policy", "preprocessor", "postprocessor"):
            if hasattr(self, attr):
                delattr(self, attr)
        if self.device.startswith("cuda") and self._torch.cuda.is_available():
            self._torch.cuda.empty_cache()


__all__ = ["PI05InferenceEngine"]
