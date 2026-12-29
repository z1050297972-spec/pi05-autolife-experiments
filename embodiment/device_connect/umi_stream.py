"""UMI 单请求单应答管道，拒绝多帧积压与半包超时。"""

from __future__ import annotations

import json
import os
import select
import subprocess
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager

from device_connect.onboard_gripper_agent import drain_fd_lines


@contextmanager
def open_channel(
    argv: list[str], *, hint: str = "", ok_codes: tuple[int, ...] = (0,)
) -> Iterator[tuple[int, int]]:
    try:
        proc = subprocess.Popen(
            argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, bufsize=0
        )
    except OSError as exc:
        raise RuntimeError(f"{exc} {hint}".strip()) from exc
    with proc:
        assert proc.stdout is not None and proc.stdin is not None and proc.stderr is not None
        tail = bytearray()

        def drain_stderr() -> None:
            # 持续排空管道。进程退出后只读尾部，不能等继承 stderr 的后代关闭。
            while True:
                exited = proc.returncode is not None
                if select.select([proc.stderr], [], [], 0.05)[0]:
                    chunk = proc.stderr.read(65536)
                    if not chunk:
                        return
                    tail.extend(chunk)
                    del tail[:-2048]
                if exited:
                    return

        reader = threading.Thread(target=drain_stderr, daemon=True)
        reader.start()
        failure = None
        try:
            yield proc.stdout.fileno(), proc.stdin.fileno()
        except (EOFError, BrokenPipeError, TimeoutError) as exc:
            failure = exc
        finally:
            proc.stdin.close()
            try:
                proc.wait(timeout=1.5)
            except subprocess.TimeoutExpired:
                proc.terminate()
                try:
                    proc.wait(timeout=1.0)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
            reader.join()
        if failure is not None or proc.returncode not in ok_codes:
            detail = tail.decode("utf-8", errors="replace").strip()
            if failure is not None and not detail and proc.returncode in ok_codes:
                raise failure
            reason = detail or str(failure or "unexpected exit")
            raise RuntimeError(f"{argv[0]} (exit={proc.returncode}) {reason} {hint}".strip()) from failure


def read_packet(fd: int, timeout_s: float) -> dict:
    deadline = time.monotonic() + timeout_s
    buf = bytearray()
    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0 or not select.select([fd], [], [], remaining)[0]:
            raise TimeoutError("UMI response timeout")
        lines, eof = drain_fd_lines(fd, buf)
        if eof:
            raise EOFError("UMI peer disconnected")
        if not lines:
            if len(buf) > 8192:
                raise ValueError("UMI oversized packet")
            continue
        if len(lines) != 1 or buf:
            raise ValueError("UMI queued packets")
        obj = json.loads(lines[0])
        if not isinstance(obj, dict):
            raise TypeError("UMI expected a JSON object")
        return obj


def write_packet(fd: int, obj: dict) -> None:
    raw = (json.dumps(obj, allow_nan=False, separators=(",", ":")) + "\n").encode()
    if len(raw) > 4096 or os.write(fd, raw) != len(raw):
        raise OSError("UMI incomplete packet")
