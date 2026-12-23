"""工作站端 ``aiohttp.web`` HTTP C2 服务端封装：Bearer 鉴权、单卡并发推理锁与健康检查。"""

from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
import logging
import secrets
import time
from typing import Any

from aiohttp import web

from inference.shared.frame_header import MAX_PAYLOAD_BYTES, PROTOCOL_VERSION, ProtocolError, verify_bearer_token
from inference.shared.request_codec import decode_infer_request
from inference.shared.response_codec import HealthResponse, InferResponse, encode_infer_response, make_error_payload
from inference.workstation.mock_engine import EngineOutput, InferenceEngine

_LOGGER = logging.getLogger("inference.server")


class InferenceServerApp:
    """``aiohttp.web`` 推理服务端封装：常量时间鉴权、单卡串行互斥与 429 背压保护。"""

    def __init__(self, engine: InferenceEngine, *, token: str, max_wait_ms: float = 0.0) -> None:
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
        if not verify_bearer_token(request.headers.get("Authorization"), self.token):
            return web.json_response(
                make_error_payload("Unauthorized: invalid or missing Bearer token", code="unauthorized"),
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
            return web.json_response(make_error_payload("Model is still warming up", code="not_ready"), status=503)

        content_length = request.content_length
        if content_length is not None and content_length > MAX_PAYLOAD_BYTES:
            return web.json_response(
                make_error_payload(f"Payload size {content_length} exceeds limit {MAX_PAYLOAD_BYTES}", code="payload_too_large"),
                status=413,
            )
        try:
            raw_body = await request.read()
        except web.HTTPRequestEntityTooLarge:
            return web.json_response(
                make_error_payload(f"Payload exceeds max limit {MAX_PAYLOAD_BYTES}", code="payload_too_large"),
                status=413,
            )

        try:
            infer_req = decode_infer_request(raw_body)
        except ProtocolError as exc:
            return web.json_response(make_error_payload(str(exc), code="invalid_request"), status=exc.status_code)

        acquired = False
        if self.max_wait_s <= 0.0:
            if self._infer_lock.locked():
                return web.json_response(
                    make_error_payload("GPU inference engine is busy; retry after current step completes", code="server_busy"),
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
                    make_error_payload(f"GPU inference engine busy for > {self.max_wait_s * 1000.0:.1f} ms", code="server_busy"),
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
            return web.json_response(make_error_payload(str(exc), code="invalid_request"), status=exc.status_code)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            _LOGGER.exception("Inference failed for frame_seq=%s", infer_req.frame_seq)
            return web.json_response(
                make_error_payload(f"Internal inference error: {exc}", code="inference_error"),
                status=500,
            )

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
            server_total_ms=(time.perf_counter() - t_start) * 1000.0,
            has_norm_stats=self.engine.has_norm_stats,
            action_semantics=self.engine.action_semantics,
            model_id=self.engine.model_id,
            device=self.engine.device,
            dtype=self.engine.dtype,
            server_generation_id=self._server_generation_id,
        )
        return web.Response(body=encode_infer_response(resp), status=200, content_type="application/json")


__all__ = ["InferenceServerApp"]
