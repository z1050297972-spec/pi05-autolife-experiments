"""后台 Wi-Fi 心跳看门狗：周期性 ``GET /health``，连续失败即触发 Fail-Closed 急停。"""

from __future__ import annotations

import logging
import threading
from typing import Callable

import httpx

from inference.shared.protocol import HealthResponse

_LOGGER = logging.getLogger("inference.client")


class HeartbeatWatchdog:
    """守护线程定期探测 ``/health``；连续 ``max_failures`` 次失败后回调 ``on_failure(reason)`` 并退出。"""

    def __init__(
        self,
        *,
        server_url: str,
        headers: dict[str, str],
        interval_s: float,
        timeout_s: float,
        max_failures: int,
        on_failure: Callable[[str], None],
    ) -> None:
        self._url = server_url.rstrip("/") + "/health"
        self._headers = dict(headers)
        self._interval_s = max(0.05, float(interval_s))
        self._timeout_s = max(0.1, float(timeout_s))
        self._max_failures = max(1, int(max_failures))
        self._on_failure = on_failure
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        if self._thread is not None:
            return
        self._thread = threading.Thread(
            target=self._run, name="pi05-heartbeat", daemon=True
        )
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=max(1.0, self._timeout_s + 0.5))
            self._thread = None

    def _run(self) -> None:
        failures = 0
        timeout = httpx.Timeout(
            connect=self._timeout_s,
            read=self._timeout_s,
            write=self._timeout_s,
            pool=self._timeout_s,
        )
        # trust_env=False 禁用环境代理，保证局域网/本机 Wi-Fi 流量绝不经过 Clash/SOCKS 代理。
        with httpx.Client(timeout=timeout, trust_env=False) as client:
            while not self._stop_event.wait(self._interval_s):
                try:
                    resp = client.get(self._url, headers=self._headers)
                    if resp.status_code != 200:
                        raise RuntimeError(f"HTTP {resp.status_code}")
                    health = HealthResponse.from_dict(resp.json())
                    if not health.ready or health.status != "ok":
                        raise RuntimeError(
                            f"server not ready (status={health.status}, ready={health.ready})"
                        )
                    failures = 0
                except Exception as exc:
                    failures += 1
                    _LOGGER.warning(
                        "Heartbeat failure %d/%d: %s", failures, self._max_failures, exc
                    )
                    if failures >= self._max_failures:
                        self._on_failure(f"wifi_heartbeat_lost:{type(exc).__name__}:{exc}")
                        return
