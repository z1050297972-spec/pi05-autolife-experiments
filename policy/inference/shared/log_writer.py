"""单写线程，队列满时由调用方决定保留哪类记录。"""

from __future__ import annotations

import logging
import re
import threading
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from typing import Any

SESSION_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,95}")


def request_id_for_frame(session_id: str, seq: int) -> str:
    return f"{session_id}-{seq:06d}"


class LogWriter:
    def __init__(self, name: str, capacity: int) -> None:
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix=name)
        self._slots = threading.BoundedSemaphore(capacity)
        self.written = self.failed = self.dropped = 0
        self.error: str | None = None

    def submit(self, write: Callable[..., None], *args: Any) -> bool:
        if not self._slots.acquire(blocking=False):
            self.dropped += 1
            return False
        self._pool.submit(self._write, write, args)
        return True

    def _write(self, write: Callable[..., None], args: tuple[Any, ...]) -> None:
        try:
            write(*args)
            self.written += 1
        except Exception as exc:
            self.failed += 1
            self.error = f"{type(exc).__name__}: {exc}"
            logging.getLogger(__name__).exception("Failed writing rollout data")
        finally:
            self._slots.release()

    def close(self) -> None:
        self._pool.shutdown(wait=True)
