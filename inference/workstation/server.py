"""工作站端 RTX 3090 π0.5 HTTP 推理服务端（协议 C2）—— aiohttp 服务端与 CLI 入口。

职责：
- 提供带常量时间 Bearer Token 鉴权的 ``GET /health`` 与 ``POST /infer`` 端点；
- 启动时执行 1 次预热推理消除冷启动抖动；
- 单卡互斥锁串行执行 GPU 推理，保持 ``/health`` 非阻塞，GPU 忙时按 ``max_wait_ms``
  快速返回 ``429 Too Many Requests`` 防止队头积压；
- 解析工作站超参 YAML（``--config``）与 CLI 覆盖参数并装配推理引擎（见 ``engine.py``）。

启动命令（保持不变）::

    python inference/workstation/server.py --config inference/configs/workstation_pi05.yaml --token ...
"""

from __future__ import annotations

# 在任何 ML 库被导入之前强制离线模式，杜绝联网下载或代理流量。
import os

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

import argparse
import asyncio
from concurrent.futures import ThreadPoolExecutor
import logging
from pathlib import Path
import secrets
import sys
import time
from typing import Any

from aiohttp import web

if __package__ in (None, ""):  # 以脚本直接运行时，将实验根目录加入导入路径
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from inference.configs.loader import apply_config_defaults_to_parser
from inference.shared.protocol import (
    CONTENT_TYPE_INFER,
    DEFAULT_TOKEN_ENV,
    MAX_PAYLOAD_BYTES,
    PROTOCOL_VERSION,
    VALID_ACTION_SEMANTICS,
    HealthResponse,
    InferResponse,
    ProtocolError,
    decode_infer_request,
    encode_infer_response,
    verify_bearer_token,
)
from inference.workstation.engine import (
    DEFAULT_PI05_BASE_CHECKPOINT,
    EngineOutput,
    InferenceEngine,
    MockPI05Engine,
    PI05InferenceEngine,
    parse_camera_key_map,
)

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


class InferenceServerApp:
    """``aiohttp.web`` 推理服务端封装：鉴权、单卡串行互斥与 429 背压保护。"""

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

        # 单卡串行化 + 背压保护。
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
            # 客户端取消连接时，锁与 busy 标志保持到 GPU 推理线程真正结束再释放。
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
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=("DEBUG", "INFO", "WARNING", "ERROR"),
    )
    return parser


def parse_server_args(argv: list[str] | None = None) -> tuple[argparse.Namespace, Path | None]:
    """解析服务端 CLI 参数：先注入 ``--config`` 超参默认值，再解析命令行；返回 ``(args, 配置路径)``。"""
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
        args.host,
        args.port,
        PROTOCOL_VERSION,
        CONTENT_TYPE_INFER,
    )
    web.run_app(app, host=args.host, port=args.port, access_log=None)


if __name__ == "__main__":
    main()
