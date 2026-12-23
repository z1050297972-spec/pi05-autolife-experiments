"""后台 Wi-Fi 心跳看门狗：周期性 ``GET /health``，连续失败即触发 Fail-Closed 急停（零 aiohttp）。"""

from __future__ import annotations

import logging
import threading
from typing import Callable

from inference.robot.http_transport import C2HttpTransport

_LOGGER = logging.getLogger("inference.client")


class HeartbeatWatchdog:
    """守护线程定期探测 ``/health``；连续 ``max_failures`` 次失败后回调 ``on_failure(reason)`` 并退出。"""

    def __init__(
        self,
        *,
        server_url: str,
        token: str,
        interval_s: float,
        timeout_s: float,
        max_failures: int,
        on_failure: Callable[[str], None],
    ) -> None:
        self._server_url = server_url.rstrip("/")
        self._token = token
        self._interval_s = max(0.05, float(interval_s))
        self._timeout_s = max(0.1, float(timeout_s))
        self._max_failures = max(1, int(max_failures))
        self._on_failure = on_failure
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        if self._thread is not None:
            return
        self._thread = threading.Thread(target=self._run, name="pi05-heartbeat", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=max(1.0, self._timeout_s + 0.5))
            self._thread = None

    def _run(self) -> None:
        failures = 0
        transport = C2HttpTransport(
            server_url=self._server_url,
            token=self._token,
            connect_timeout_s=self._timeout_s,
            read_timeout_s=self._timeout_s,
            write_timeout_s=self._timeout_s,
            health_timeout_s=self._timeout_s,
        )
        try:
            while not self._stop_event.wait(self._interval_s):
                try:
                    transport.check_health()
                    failures = 0
                except Exception as exc:
                    failures += 1
                    _LOGGER.warning("Heartbeat failure %d/%d: %s", failures, self._max_failures, exc)
                    if failures >= self._max_failures:
                        self._on_failure(f"wifi_heartbeat_lost:{type(exc).__name__}:{exc}")
                        return
        finally:
            transport.close()


__all__ = ["HeartbeatWatchdog"]
