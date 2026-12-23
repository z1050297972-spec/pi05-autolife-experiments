"""工作站端 RTX 3090 π0.5 HTTP 推理服务端（协议 C2）—— 薄 CLI 入口与核心符号重导出。

启动命令（保持不变）::

    python inference/workstation/server.py --config inference/configs/workstation_pi05.yaml --token ...
"""

from __future__ import annotations

import os

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

import argparse
import logging
from pathlib import Path
import secrets
import sys

from aiohttp import web

if __package__ in (None, ""):  # 以脚本直接运行时，将实验根目录加入导入路径
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from inference.configs.loader import apply_config_defaults_to_parser
from inference.shared.frame_header import (
    CONTENT_TYPE_INFER,
    DEFAULT_TOKEN_ENV,
    PROTOCOL_VERSION,
    VALID_ACTION_SEMANTICS,
)
from inference.workstation.checkpoint_validator import (
    DEFAULT_PI05_BASE_CHECKPOINT,
    parse_camera_key_map,
)
from inference.workstation.http_app import InferenceServerApp
from inference.workstation.mock_engine import EngineOutput, InferenceEngine, MockPI05Engine
from inference.workstation.pi05_engine import PI05InferenceEngine

__all__ = [
    "DEFAULT_PI05_BASE_CHECKPOINT",
    "DEFAULT_TOKEN_ENV",
    "EngineOutput",
    "InferenceEngine",
    "InferenceServerApp",
    "MockPI05Engine",
    "PI05InferenceEngine",
    "build_arg_parser",
    "main",
    "parse_server_args",
]

_LOGGER = logging.getLogger("inference.server")


def build_arg_parser() -> argparse.ArgumentParser:
    """构建工作站端 CLI 参数解析器（支持 ``--config`` YAML 注入默认值，CLI 参数优先）。"""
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
    parser.add_argument("--log-level", default="INFO", choices=("DEBUG", "INFO", "WARNING", "ERROR"))
    return parser


def parse_server_args(argv: list[str] | None = None) -> tuple[argparse.Namespace, Path | None]:
    """解析服务端 CLI 参数：先注入 ``--config`` 超参默认值，再解析命令行。"""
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
    """CLI 主入口：解析参数、初始化引擎并启动 aiohttp 推理服务。"""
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
        raise SystemExit(f"ERROR: --num-inference-steps must be in [1, 100], got {args.num_inference_steps}")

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
        camera_map = parse_camera_key_map(args.camera_key_map)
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
        args.host, args.port, PROTOCOL_VERSION, CONTENT_TYPE_INFER,
    )
    web.run_app(app, host=args.host, port=args.port, access_log=None)


if __name__ == "__main__":
    main()
