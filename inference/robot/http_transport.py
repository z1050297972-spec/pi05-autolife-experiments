"""零 aiohttp 标准库 HTTP C2 客户端传输封装（支持 ``GET /health`` 与二进制 ``POST /infer``）。

默认仅依赖 Python 标准库 ``http.client`` / ``urllib.parse``（天然绕过 ``HTTP_PROXY`` / Clash 代理，
支持 HTTP/1.1 长连接复用与分离式 connect/write/read 超时）；同时允许单测注入兼容 ``.get()`` /
``.post()`` 的自定义 ``http_client``（如 ``httpx.Client(transport=httpx.MockTransport(...))``）。
"""

from __future__ import annotations

import http.client
import json
import sys
import threading
import time
from typing import Any
from urllib.parse import urlsplit

from inference.shared.frame_header import CONTENT_TYPE_INFER, ProtocolError, make_auth_headers
from inference.shared.request_codec import InferRequest, encode_infer_request
from inference.shared.response_codec import HealthResponse, InferResponse, decode_infer_response


class HttpTransportError(RuntimeError):
    """HTTP 传输层连接断开、重置或底层 I/O 失败。"""


class HttpTimeoutError(HttpTransportError):
    """HTTP 连接、写入或读取超时。"""


def _is_injected_timeout(exc: BaseException) -> bool:
    if isinstance(exc, TimeoutError):
        return True
    httpx_mod = sys.modules.get("httpx")
    if httpx_mod is not None:
        t_cls = getattr(httpx_mod, "TimeoutException", None)
        if t_cls is not None and isinstance(exc, t_cls):
            return True
    return False


def _is_injected_transport(exc: BaseException) -> bool:
    if isinstance(exc, OSError):
        return True
    httpx_mod = sys.modules.get("httpx")
    if httpx_mod is not None:
        tr_cls = getattr(httpx_mod, "TransportError", None)
        if tr_cls is not None and isinstance(exc, tr_cls):
            return True
    return False


class C2HttpTransport:
    """工作站 ↔ AutoLife 310 同步 HTTP C2 传输客户端（零 aiohttp / 零代理干扰）。"""

    def __init__(
        self,
        *,
        server_url: str,
        token: str,
        connect_timeout_s: float = 1.5,
        read_timeout_s: float = 3.0,
        write_timeout_s: float = 2.0,
        health_timeout_s: float = 1.0,
        http_client: Any | None = None,
    ) -> None:
        self._base_url = server_url.rstrip("/")
        parsed = urlsplit(self._base_url)
        if parsed.scheme not in ("http", "https") or not parsed.hostname:
            raise ValueError(f"Invalid server_url {server_url!r}; expected http(s)://host[:port]")
        self._scheme = parsed.scheme
        self._host = parsed.hostname
        self._port = parsed.port or (443 if self._scheme == "https" else 80)
        self._base_path = parsed.path.rstrip("/")
        self._auth_headers = make_auth_headers(token)
        self._connect_timeout_s = float(connect_timeout_s)
        self._read_timeout_s = float(read_timeout_s)
        self._write_timeout_s = float(write_timeout_s)
        self._health_timeout_s = float(health_timeout_s)
        self._injected_client = http_client
        self._lock = threading.Lock()
        self._conn: http.client.HTTPConnection | None = None

    @property
    def base_url(self) -> str:
        return self._base_url

    @property
    def auth_headers(self) -> dict[str, str]:
        return dict(self._auth_headers)

    def _close_conn_locked(self) -> None:
        if self._conn is not None:
            try:
                self._conn.close()
            except Exception:
                pass
            self._conn = None

    def _ensure_conn_locked(self) -> http.client.HTTPConnection:
        if self._conn is None:
            if self._scheme == "https":
                self._conn = http.client.HTTPSConnection(self._host, self._port, timeout=self._connect_timeout_s)
            else:
                self._conn = http.client.HTTPConnection(self._host, self._port, timeout=self._connect_timeout_s)
        if self._conn.sock is None:
            self._conn.timeout = self._connect_timeout_s
            self._conn.connect()
        return self._conn

    def _send_stdlib(
        self,
        method: str,
        subpath: str,
        *,
        headers: dict[str, str],
        body: bytes | None,
        read_timeout_s: float,
        retry_stale_keepalive: bool = False,
    ) -> tuple[int, bytes]:
        path = f"{self._base_path}{subpath}"
        attempts = 2 if (retry_stale_keepalive and method.upper() == "GET") else 1
        with self._lock:
            for attempt in range(attempts):
                reused = self._conn is not None and self._conn.sock is not None
                try:
                    conn = self._ensure_conn_locked()
                    if conn.sock is not None:
                        conn.sock.settimeout(self._write_timeout_s)
                    conn.request(method, path, body=body, headers=headers)
                    if conn.sock is not None:
                        conn.sock.settimeout(read_timeout_s)
                    resp = conn.getresponse()
                    raw = resp.read()
                    status = int(resp.status)
                    if resp.will_close:
                        self._close_conn_locked()
                    return status, raw
                except TimeoutError as exc:
                    self._close_conn_locked()
                    raise HttpTimeoutError(f"HTTP {method} {path} timed out: {exc}") from exc
                except (http.client.RemoteDisconnected, BrokenPipeError, ConnectionResetError) as exc:
                    self._close_conn_locked()
                    if reused and attempt + 1 < attempts:
                        continue
                    raise HttpTransportError(f"HTTP {method} {path} connection dropped: {exc}") from exc
                except (OSError, http.client.HTTPException) as exc:
                    self._close_conn_locked()
                    raise HttpTransportError(f"HTTP {method} {path} transport error: {exc}") from exc
        raise HttpTransportError(f"HTTP {method} {path} failed after retries")

    def _send_injected(
        self,
        method: str,
        subpath: str,
        *,
        headers: dict[str, str],
        body: bytes | None,
        read_timeout_s: float,
    ) -> tuple[int, bytes]:
        url = f"{self._base_url}{subpath}"
        try:
            if method == "GET":
                resp = self._injected_client.get(url, headers=headers, timeout=read_timeout_s)
            else:
                resp = self._injected_client.post(url, content=body, headers=headers)
        except Exception as exc:
            if _is_injected_timeout(exc):
                raise HttpTimeoutError(f"HTTP {method} {url} timed out: {exc}") from exc
            if _is_injected_transport(exc):
                raise HttpTransportError(f"HTTP {method} {url} transport error: {exc}") from exc
            raise
        return int(resp.status_code), bytes(resp.content)

    def _request(
        self,
        method: str,
        subpath: str,
        *,
        headers: dict[str, str],
        body: bytes | None,
        read_timeout_s: float,
        retry_stale_keepalive: bool = False,
    ) -> tuple[int, bytes]:
        if self._injected_client is not None:
            return self._send_injected(method, subpath, headers=headers, body=body, read_timeout_s=read_timeout_s)
        return self._send_stdlib(
            method,
            subpath,
            headers=headers,
            body=body,
            read_timeout_s=read_timeout_s,
            retry_stale_keepalive=retry_stale_keepalive,
        )

    def check_health(self) -> HealthResponse:
        """带 Bearer 鉴权查询 ``GET /health`` 并校验服务就绪。"""
        status, raw = self._request(
            "GET",
            "/health",
            headers=self._auth_headers,
            body=None,
            read_timeout_s=self._health_timeout_s,
            retry_stale_keepalive=True,
        )
        if status == 401:
            raise ProtocolError("Server rejected Bearer token (HTTP 401)", status_code=401)
        if status != 200:
            text = raw.decode("utf-8", errors="replace")[:200]
            raise ProtocolError(f"Health check failed with HTTP {status}: {text}", status_code=status)
        try:
            payload = json.loads(raw.decode("utf-8"))
        except Exception as exc:
            raise ProtocolError(f"Invalid /health JSON response: {exc}") from exc
        health = HealthResponse.from_dict(payload)
        if not health.ready or health.status != "ok":
            raise ProtocolError(
                f"Inference server is not ready: status={health.status!r}, ready={health.ready}",
                status_code=503,
            )
        return health

    def request_inference(self, req: InferRequest) -> tuple[InferResponse, float, int]:
        """序列化 ``req`` 并 POST 到 ``/infer``，校验返回 chunk；返回 ``(响应, RTT ms, 负载字节数)``。"""
        payload = encode_infer_request(req)
        headers = {**self._auth_headers, "Content-Type": CONTENT_TYPE_INFER}
        t0 = time.perf_counter()
        status, raw = self._request(
            "POST",
            "/infer",
            headers=headers,
            body=payload,
            read_timeout_s=self._read_timeout_s,
            retry_stale_keepalive=False,
        )
        rtt_ms = (time.perf_counter() - t0) * 1000.0
        if status != 200:
            text = raw.decode("utf-8", errors="replace")[:300]
            raise ProtocolError(f"Server /infer returned HTTP {status}: {text}", status_code=status)
        infer_resp = decode_infer_response(
            raw,
            expected_request_id=req.request_id,
            expected_frame_seq=req.frame_seq,
        )
        return infer_resp, rtt_ms, len(payload)

    def close(self) -> None:
        with self._lock:
            self._close_conn_locked()


__all__ = ["C2HttpTransport", "HttpTimeoutError", "HttpTransportError"]
