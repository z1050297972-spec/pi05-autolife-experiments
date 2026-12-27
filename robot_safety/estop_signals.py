"""进程级无锁链式 ``SIGINT``/``SIGTERM`` 急停锁存调度器。

信号处理回调内严禁获取互斥锁：注册表采用 Copy-on-Write 不可变元组保存，
信号到达时仅无锁遍历快照并投递急停标记，再链式转发前序处理器。
"""

from __future__ import annotations

import signal
import threading
from typing import Any, Callable, Protocol


class _SignalEstopTarget(Protocol):
    def request_estop_from_signal(self, reason: str) -> None: ...


class _ProcessSignalDispatcher:
    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._guards: tuple[_SignalEstopTarget, ...] = ()
        self._prev: dict[int, Any] = {}
        self._ours: dict[int, Callable[[int, Any], None]] = {}
        self._installed = False

    def _is_main(self) -> bool:
        return threading.current_thread() is threading.main_thread()

    def install_from_main_thread(self) -> bool:
        with self._lock:
            return self._ensure_locked() if self._is_main() else False

    def restore_if_empty_from_main_thread(self) -> bool:
        with self._lock:
            if self._is_main() and not self._guards:
                self._restore_locked()
                return True
            return False

    def _ensure_locked(self) -> bool:
        if self._installed or not self._is_main():
            return self._installed
        try:
            for sig in (signal.SIGINT, signal.SIGTERM):
                prev = signal.getsignal(sig)
                handler = self._make_handler(prev)
                self._prev[sig], self._ours[sig] = prev, handler
                signal.signal(sig, handler)
            self._installed = True
            return True
        except (ValueError, OSError):
            self._restore_locked()
            return False

    def _restore_locked(self) -> None:
        if (not self._installed and not self._ours) or not self._is_main():
            return
        self._installed = False
        for sig, prev in list(self._prev.items()):
            try:
                if signal.getsignal(sig) is self._ours.get(sig):
                    signal.signal(sig, prev)
                self._ours.pop(sig, None)
                self._prev.pop(sig, None)
            except (ValueError, OSError):
                pass

    def register(self, guard: _SignalEstopTarget, *, fail_on_install_error: bool = False) -> None:
        with self._lock:
            if self._is_main() and not self._ensure_locked() and fail_on_install_error:
                raise RuntimeError("Failed to install SIGINT/SIGTERM handlers on main thread.")
            if guard not in self._guards:
                self._guards = self._guards + (guard,)

    def unregister(self, guard: _SignalEstopTarget) -> None:
        with self._lock:
            self._guards = tuple(g for g in self._guards if g is not guard)
            if not self._guards and self._is_main():
                self._restore_locked()

    def _make_handler(self, prev: Any) -> Callable[[int, Any], None]:
        def _handler(signum: int, frame: Any) -> None:
            name = (
                signal.Signals(signum).name
                if signum in signal.Signals._value2member_map_
                else str(signum)
            )
            guards = self._guards
            for g in guards:
                g.request_estop_from_signal(f"OS signal {name} ({signum})")
            if not guards:
                if prev is signal.SIG_DFL:
                    signal.signal(signum, signal.SIG_DFL)
                    signal.raise_signal(signum)
                elif prev is signal.default_int_handler:
                    raise KeyboardInterrupt
                elif callable(prev):
                    prev(signum, frame)
            elif signum == signal.SIGINT and prev is signal.default_int_handler:
                raise KeyboardInterrupt

        return _handler


_SIGNAL_DISPATCHER = _ProcessSignalDispatcher()
install_process_signal_handlers = _SIGNAL_DISPATCHER.install_from_main_thread
restore_process_signal_handlers = _SIGNAL_DISPATCHER.restore_if_empty_from_main_thread

__all__ = [
    "_ProcessSignalDispatcher",
    "_SIGNAL_DISPATCHER",
    "install_process_signal_handlers",
    "restore_process_signal_handlers",
]
