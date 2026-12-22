"""工作站端 π0.5 模型推理引擎（RTX 3090 本地离线推理 + CPU Mock 引擎）。

职责：
- 推理引擎协议 ``InferenceEngine`` 与输出载体 ``EngineOutput``；
- ``MockPI05Engine``：纯 CPU 确定性桩引擎（零 ``torch`` / ``lerobot`` 导入，供协议与联调测试）；
- ``PI05InferenceEngine``：强制 ``HF_HUB_OFFLINE=1`` / ``TRANSFORMERS_OFFLINE=1``，以
  ``strict=True`` 校验并加载本地 ``model.safetensors``，自动识别归一化统计量与 Scheme A
  部署契约（``autolife_deploy_meta.json``），反归一化前强制转 ``float32``；
- 相机特征键映射（自动跳过 ``empty_camera_*``）、统计量分位数提取与契约校验工具。
"""

from __future__ import annotations

# 在任何 ML 库被导入之前强制离线模式，杜绝联网下载或代理流量。
import os

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

from dataclasses import dataclass
import json
import logging
from pathlib import Path
import time
from typing import Any, Protocol

import numpy as np

from inference.shared.protocol import (
    CAMERA_NAMES,
    VALID_ACTION_SEMANTICS,
    ActionSemantics,
    InferRequest,
    ProtocolError,
)

__all__ = [
    "DEFAULT_PI05_BASE_CHECKPOINT",
    "EngineOutput",
    "InferenceEngine",
    "MockPI05Engine",
    "PI05InferenceEngine",
    "parse_camera_key_map",
    "resolve_camera_feature_map",
    "verify_and_strict_load_pi05_weights",
]

DEFAULT_PI05_BASE_CHECKPOINT = (
    "/home/shawn/.cache/huggingface/hub/"
    "models--lerobot--pi05_base/snapshots/"
    "22c30e5b34f9e7ab738b1b34fc2fc5ecfe2d28f0"
)

_LOGGER = logging.getLogger("inference.server")


@dataclass(slots=True)
class EngineOutput:
    """推理引擎单次调用返回的动作块与各阶段耗时（ms）。"""

    chunk: np.ndarray  # (chunk_size, action_dim) float32
    preprocess_ms: float
    infer_ms: float
    postprocess_ms: float


class InferenceEngine(Protocol):
    """``PI05InferenceEngine`` 与 ``MockPI05Engine`` 共同实现的引擎接口。"""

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
    """轻量级纯 CPU 确定性模拟引擎（零 ``torch`` / ``lerobot`` 导入）。"""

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

        # 生成与 frame_seq 和头摄亮度绑定的确定性小幅平滑测试轨迹。
        head_mean = float(req.images["head"].mean()) / 255.0
        phase = float(req.frame_seq % 100) * 0.05 + head_mean
        if self.action_semantics == "canonical_e_star_20d" and self.action_dim == 20:
            chunk = np.zeros((self.chunk_size, 20), dtype=np.float32)
            t_steps = np.linspace(0.0, 1.0, self.chunk_size, dtype=np.float32)
            # 毫米级平滑指尖位移 + 单位阵 rot6d + 半开夹爪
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
        cam, feat_key = item.split("=", 1)
        cam = cam.strip()
        feat_key = feat_key.strip()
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
    """将协议相机名映射到模型 ``observation.images.*`` 特征键。

    显式跳过 ``empty_camera_*`` 空占位槽，确保纯 UMI 消融权重保持空相机零掩码不被误填。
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

    # 标准 pi05_base / OpenPI 特征键
    pi05_defaults = {
        "head": "observation.images.base_0_rgb",
        "left_wrist": "observation.images.left_wrist_0_rgb",
        "right_wrist": "observation.images.right_wrist_0_rgb",
    }
    if all(k in real_image_keys for k in pi05_defaults.values()):
        return dict(pi05_defaults)

    # 自定义/微调 LeRobot 权重（AutoLife 或纯 UMI）启发式匹配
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

    # 剩余未匹配的非空特征键按标准相机顺序确定性补齐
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
    """检测前后处理器是否同时带有真实的 ``observation.state`` 与 ``action`` 归一化统计量。

    ``lerobot/pi05_base`` 的 ``normalizer_processor.features`` 为空且无 ``q01/q99`` 张量；
    微调/标定权重则同时填充状态与动作统计量。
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
    """从已加载的 LeRobot 预处理器提取 ``observation.state`` 的 ``(q01, q99)`` 分位数。"""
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


def verify_and_strict_load_pi05_weights(policy: Any, ckpt_path: Path) -> int:
    """严格校验并加载 ``model.safetensors`` 到 ``PI05Policy``，绝不静默吞错。

    LeRobot 0.6.2 的 ``PI05Policy.from_pretrained`` 会捕获缺失/损坏权重及 ``load_state_dict``
    错误并返回未初始化模型；本函数强制检查权重文件存在性、键名重映射覆盖及 ``strict=True`` 加载。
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

    # strict=True：任何缺失键、多余键或形状不匹配立即抛出异常。
    policy.load_state_dict(remapped_sd, strict=True)
    return len(remapped_sd)


def _assert_relative_actions_disabled(preprocessor: Any, postprocessor: Any) -> None:
    """确保前后处理器均未启用相对动作变换（Scheme A 动作本身已是 SE(3) 局部增量）。"""
    for label, pipe in (("preprocessor", preprocessor), ("postprocessor", postprocessor)):
        for step in getattr(pipe, "steps", []):
            name = type(step).__name__
            if name in ("RelativeActionsProcessorStep", "AbsoluteActionsProcessorStep"):
                if bool(getattr(step, "enabled", False)):
                    raise RuntimeError(
                        f"Refusing canonical_e_star_20d checkpoint with enabled {name} in {label} "
                        "(Scheme A actions are already SE(3) local deltas)."
                    )


def _load_deploy_metadata(
    ckpt_path: Path,
) -> tuple[dict[str, Any] | None, str | None, str | None]:
    """读取 checkpoint 中的部署/训练元数据，返回 ``(deploy_meta, expected_state_format, calibration_fingerprint)``。"""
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
        # 作为库被导入时再次确保离线环境变量生效。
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
        # 显式覆盖 pi05_base 默认的 float32 + mps 配置。
        config.dtype = dtype
        config.device = device
        config.num_inference_steps = self.num_inference_steps
        config.use_relative_actions = False
        config.validate_features()

        # 构造策略并严格加载权重（绕过 LeRobot from_pretrained 的静默异常捕获）。
        self.policy = PI05Policy(config)
        loaded_tensors = verify_and_strict_load_pi05_weights(self.policy, ckpt_path)
        self.policy.to(device=device)
        self.policy.eval()
        _LOGGER.info("Strictly verified & loaded %d weight tensors from %s", loaded_tensors, ckpt_path)

        # 纯离线构造前后处理器。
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
        self.camera_feature_map = resolve_camera_feature_map(
            image_feature_keys, explicit_map=camera_key_map
        )
        self.warmup_done = False
        self.state_q01, self.state_q99 = (
            _extract_state_quantiles(self.preprocessor) if self.has_norm_stats else (None, None)
        )

        deploy_meta, self.expected_state_format, self.calibration_fingerprint = (
            _load_deploy_metadata(ckpt_path)
        )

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
                    f"Calibrated model expects state dim {self.expected_state_dim}, "
                    f"got {arr.shape[0]}"
                )
            return torch.from_numpy(arr.copy())

        # 未标定 pi05_base 测试模式：裁剪至 [-1, 1] 适配 256 档离散化，再右补零至 expected_state_dim。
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
            # PI05Policy._preprocess_images 期望 [0.0, 1.0] 的 float32 CHW 张量。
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
        # 反归一化前强制转 float32，消除 bfloat16 舍入漂移。
        actions_f32 = actions.to(dtype=torch.float32) if isinstance(actions, torch.Tensor) else actions
        if self.has_norm_stats:
            actions_out = self.postprocessor(actions_f32)
        else:
            # 未标定基座模式 unnormalizer 无特征映射，显式保持原始 (chunk_size, action_dim) float32。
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


# 历史内部名兼容别名
_parse_camera_key_map = parse_camera_key_map
_resolve_camera_feature_map = resolve_camera_feature_map
_verify_and_strict_load_pi05_weights = verify_and_strict_load_pi05_weights
