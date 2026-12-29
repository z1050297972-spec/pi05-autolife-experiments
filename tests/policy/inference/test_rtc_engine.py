"""工作站同步推理兼容与原生 LeRobot RTC 的 CPU 回归。"""

import json

import numpy as np
import pytest

from inference.configs.loader import DEFAULT_WORKSTATION_CONFIG_PATH
from inference.shared.frame_header import CAMERA_NAMES, ProtocolError
from inference.shared.request_codec import InferRequest
from inference.workstation.server import MockPI05Engine, PI05InferenceEngine, main, parse_server_args
from policy_contract import (
    CANONICAL_20D_ACTION_FIELDS, CANONICAL_TABLE_STATE_FORMAT, HEAD_CAM_KEY, IDENTITY_POSE9D_F32, TABLE_AXES,
)

CHUNK_SIZE = 12


def request(prefix_steps=0, delay=0):
    state = np.tile(np.append(IDENTITY_POSE9D_F32, np.float32(0.04)), 2)
    return InferRequest(
        request_id="rtc", frame_seq=1, client_ts_ns=1, image_encoding="raw_rgb224",
        task="test", state=state, images={k: np.zeros((224, 224, 3), np.uint8) for k in CAMERA_NAMES},
        rtc_prefix=np.tile(state, (prefix_steps, 1)) if prefix_steps else None, rtc_delay=delay,
    )


def test_rtc_requires_explicit_opt_in_and_cli_overrides_config(tmp_path):
    assert parse_server_args([])[0].rtc_enabled is False
    default = ["--config", str(DEFAULT_WORKSTATION_CONFIG_PATH)]
    assert parse_server_args(default)[0].rtc_enabled is False
    assert parse_server_args([*default, "--rtc"])[0].rtc_enabled is True

    config = tmp_path / "server.json"
    config.write_text(json.dumps({"model": {"rtc_enabled": True}}))
    assert parse_server_args(["--config", str(config)])[0].rtc_enabled is True
    assert parse_server_args(["--config", str(config), "--no-rtc"])[0].rtc_enabled is False
    config.write_text(json.dumps({"model": {"rtc_enabled": "false"}}))
    with pytest.raises(ValueError, match="rtc_enabled"):
        parse_server_args(["--config", str(config)])


def test_mock_cannot_advertise_or_enable_rtc():
    assert MockPI05Engine().rtc_enabled is False
    with pytest.raises(SystemExit, match="--rtc"):
        main(["--mock-model", "--token", "test", "--rtc"])


def test_mock_rejects_a_prefix_instead_of_ignoring_it():
    engine = MockPI05Engine(latency_ms=0)
    assert engine.infer(request()).rtc_applied is False
    with pytest.raises(ProtocolError, match="RTC"):
        engine.infer(request(2))


@pytest.fixture
def checkpoint(tmp_path, monkeypatch):
    """只替换大模型和分词器，保留 PI05Policy、真实处理器、严格权重加载及 RTC 去噪。"""
    import torch
    from lerobot.configs import FeatureType, PolicyFeature
    from lerobot.policies.common.flow_matching import euler_integrate
    from lerobot.policies.pi05 import PI05Config, make_pi05_pre_post_processors, modeling_pi05
    from lerobot.utils.constants import ACTION, OBS_STATE
    from safetensors.torch import save_file
    from transformers import AutoTokenizer

    class Tokenizer:
        def __call__(self, *args, **kwargs):
            return {"input_ids": torch.zeros(1, 1, dtype=torch.long), "attention_mask": torch.ones(1, 1)}

        def save_pretrained(self, path):
            path.mkdir(exist_ok=True)

    class ZeroDenoiser(torch.nn.Module):
        def __init__(self, config, rtc_processor):
            super().__init__()
            self.config = config
            self.rtc_processor = rtc_processor
            self.noise = torch.nn.Parameter(torch.zeros(1, config.chunk_size, config.max_action_dim))

        def sample_actions(self, *args, states, state_masks, **kwargs):
            return euler_integrate(
                lambda x, t: torch.zeros_like(x), self.noise, self.config.num_inference_steps,
                rtc_processor=self.rtc_processor,
                rtc_enabled=self.config.rtc_config is not None and self.config.rtc_config.enabled,
                **kwargs,
            )

    monkeypatch.setattr(modeling_pi05, "PI05Pytorch", ZeroDenoiser)
    monkeypatch.setattr(AutoTokenizer, "from_pretrained", lambda *a, **kw: Tokenizer())
    config = PI05Config(
        device="cpu", chunk_size=CHUNK_SIZE, n_action_steps=CHUNK_SIZE,
        input_features={
            OBS_STATE: PolicyFeature(FeatureType.STATE, (20,)),
            HEAD_CAM_KEY: PolicyFeature(FeatureType.VISUAL, (3, 224, 224)),
        },
        output_features={ACTION: PolicyFeature(FeatureType.ACTION, (20,))},
    )
    config.save_pretrained(tmp_path)
    save_file({"model.noise": torch.zeros(1, CHUNK_SIZE, 32)}, tmp_path / "model.safetensors")
    center = torch.from_numpy(request().state)
    stats = {k: {"q01": center - 0.04, "q99": center + 0.04} for k in (OBS_STATE, ACTION)}
    for pipe in make_pi05_pre_post_processors(config, stats):
        pipe.save_pretrained(tmp_path)
    meta = {
        **CANONICAL_20D_ACTION_FIELDS, "mode": "umi_ego", "expected_state_format": CANONICAL_TABLE_STATE_FORMAT,
        "table_axes": list(TABLE_AXES), "table_fingerprint": "a" * 64, "calibration_fingerprint": "b" * 24,
        "state_dim": 20, "action_dim": 20, "chunk_size": CHUNK_SIZE,
    }
    (tmp_path / "autolife_deploy_meta.json").write_text(json.dumps(meta))
    return tmp_path


def test_disabled_pi05_is_synchronous_and_rejects_prefixes(checkpoint):
    engine = PI05InferenceEngine(checkpoint=str(checkpoint), device="cpu")
    assert engine.rtc_enabled is False
    first = engine.infer(request())
    assert first.rtc_applied is False
    np.testing.assert_allclose(first.chunk, np.tile(request().state, (CHUNK_SIZE, 1)), atol=1e-6)
    with pytest.raises(ProtocolError, match="RTC"):
        engine.infer(request(3, 1))


def test_native_rtc_normalizes_and_guides_only_the_requested_prefix(checkpoint):
    engine = PI05InferenceEngine(checkpoint=str(checkpoint), device="cpu", num_inference_steps=1, rtc_enabled=True)
    assert engine.rtc_enabled is True
    first = engine.infer(request())
    assert first.rtc_applied is False
    np.testing.assert_allclose(first.chunk, np.tile(request().state, (CHUNK_SIZE, 1)), atol=1e-6)

    req = request(3, 1)
    req.rtc_prefix[:, 9] = 0.041
    req.rtc_prefix[:, 19] = 0.039
    original = req.rtc_prefix.copy()
    guided = engine.infer(req)
    assert guided.rtc_applied is True
    assert guided.chunk.dtype == np.float32
    np.testing.assert_array_equal(req.rtc_prefix, original)
    # 单步零速度场下，前三步线性引导系数为 10 × (1, 2/3, 1/3)，其余步为零。
    np.testing.assert_allclose(guided.chunk[:3, 9], [0.05, 0.04666667, 0.04333333], atol=1e-6)
    np.testing.assert_allclose(guided.chunk[:3, 19], [0.03, 0.03333333, 0.03666667], atol=1e-6)
    np.testing.assert_array_equal(guided.chunk[3:], first.chunk[3:])
    np.testing.assert_array_equal(engine.infer(request()).chunk, first.chunk)

    # H 超过 LeRobot 的默认 10 步，末步仍应获得 1/12 权重。
    long_req = request(12, 1)
    long_req.rtc_prefix[-1, 9] = 0.041
    np.testing.assert_allclose(engine.infer(long_req).chunk[-1, 9], 0.04083333, atol=1e-6)


def test_rtc_rejects_prefix_beyond_model_horizon(checkpoint):
    engine = PI05InferenceEngine(checkpoint=str(checkpoint), device="cpu", rtc_enabled=True)
    with pytest.raises(ProtocolError, match="chunk_size"):
        engine.infer(request(CHUNK_SIZE + 1, 1))
    with pytest.raises(ProtocolError, match="rtc_delay"):
        engine.infer(request(3, 4))
    assert engine.infer(request(CHUNK_SIZE, CHUNK_SIZE)).rtc_applied is True


@pytest.mark.parametrize(("change", "error"), [
    ({"action_dim": 7}, "action_dim"),
    ({"chunk_size": 50}, "chunk_size"),
    ({"calibration_fingerprint": None}, "calibration_fingerprint"),
    ({"action_chunk_representation": "step_delta"}, "action_chunk_representation"),
])
def test_rtc_requires_matching_calibrated_deploy_metadata(checkpoint, change, error):
    path = checkpoint / "autolife_deploy_meta.json"
    path.write_text(json.dumps({**json.loads(path.read_text()), **change}))
    with pytest.raises((ValueError, RuntimeError), match=error):
        PI05InferenceEngine(checkpoint=str(checkpoint), device="cpu", rtc_enabled=True)


def test_rtc_rejects_action_semantics_override(checkpoint):
    with pytest.raises(RuntimeError, match="canonical_e_star_20d"):
        PI05InferenceEngine(
            checkpoint=str(checkpoint), device="cpu", rtc_enabled=True, action_semantics="base_uncalibrated_test",
        )


def test_rtc_refuses_unsupported_policy(checkpoint, monkeypatch):
    from lerobot.policies.pi05 import PI05Policy

    monkeypatch.setattr(PI05Policy, "supports_rtc", lambda self: False)
    with pytest.raises(RuntimeError, match="support RTC"):
        PI05InferenceEngine(checkpoint=str(checkpoint), device="cpu", rtc_enabled=True)


@pytest.mark.parametrize("defect", ["missing", "identity", "shape", "different", "nan"])
def test_rtc_refuses_unusable_action_normalization(checkpoint, defect):
    from safetensors.numpy import load_file, save_file

    path = checkpoint / "policy_preprocessor.json"
    config = json.loads(path.read_text())
    step = next(s for s in config["steps"] if s["registry_name"] == "normalizer_processor")
    stats_path = checkpoint / step["state_file"]
    stats = load_file(stats_path)
    if defect == "missing":
        stats = {k: v for k, v in stats.items() if not k.startswith("action.")}
    elif defect == "identity":
        step["config"]["norm_map"]["ACTION"] = "IDENTITY"
        path.write_text(json.dumps(config))
    elif defect == "shape":
        stats["action.q99"] = stats["action.q99"][:1]
    elif defect == "different":
        stats["action.q99"] = stats["action.q99"] + 0.001
    else:
        stats["action.q99"] = np.full((20,), np.nan, dtype=np.float32)
    save_file(stats, stats_path)
    with pytest.raises(RuntimeError, match="normalization"):
        PI05InferenceEngine(checkpoint=str(checkpoint), device="cpu", rtc_enabled=True)


def test_rtc_rejects_finite_prefix_that_overflows_during_normalization(checkpoint):
    engine = PI05InferenceEngine(checkpoint=str(checkpoint), device="cpu", rtc_enabled=True)
    req = request(2, 1)
    req.rtc_prefix[0, 0] = np.finfo(np.float32).max
    with pytest.raises(ProtocolError, match="normalization"):
        engine.infer(req)


def test_rtc_refuses_model_declaring_additional_relative_actions(checkpoint):
    path = checkpoint / "config.json"
    path.write_text(json.dumps({**json.loads(path.read_text()), "use_relative_actions": True}))
    with pytest.raises(RuntimeError, match="use_relative_actions"):
        PI05InferenceEngine(checkpoint=str(checkpoint), device="cpu", rtc_enabled=True)


@pytest.mark.parametrize(("pre_eps", "post_eps"), [
    (1e-8, 1e-4), (0, 0), (-1e-8, -1e-8), (1e-60, 1e-60),
    (1e40, 1e40), (float("inf"), float("inf")), (True, True),
])
def test_rtc_refuses_invalid_eps_for_constant_gripper_quantiles(checkpoint, pre_eps, post_eps):
    from safetensors.numpy import load_file, save_file

    for processor, eps in (("preprocessor", pre_eps), ("postprocessor", post_eps)):
        path = checkpoint / f"policy_{processor}.json"
        config = json.loads(path.read_text())
        step = next(s for s in config["steps"] if s["registry_name"].endswith("normalizer_processor"))
        step["config"]["eps"] = eps
        path.write_text(json.dumps(config))
        stats_path = checkpoint / step["state_file"]
        stats = load_file(stats_path)
        stats["action.q99"][9] = stats["action.q01"][9] = 0.0
        save_file(stats, stats_path)

    with pytest.raises(RuntimeError, match="eps"):
        PI05InferenceEngine(checkpoint=str(checkpoint), device="cpu", rtc_enabled=True)
