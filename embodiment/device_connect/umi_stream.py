"""UMI 单请求单应答管道，拒绝多帧积压与半包超时。"""

from __future__ import annotations

import json
import os
import select
import subprocess
import time
from collections.abc import Iterator
from contextlib import contextmanager

from device_connect.onboard_gripper_agent import drain_fd_lines


@contextmanager
def open_channel(argv: list[str]) -> Iterator[tuple[int, int]]:
    with subprocess.Popen(argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE, bufsize=0) as proc:
        assert proc.stdout is not None and proc.stdin is not None
        try:
            yield proc.stdout.fileno(), proc.stdin.fileno()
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
