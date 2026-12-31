"""AutoLife 310 远端 SSH 三步连接预检与夹爪专属流式客户端（零业务模型耦合）。"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
import io
import json
import os
from pathlib import Path
import re
import select
import shlex
import subprocess
import tempfile
import threading
import time
from typing import Any, Callable, Literal, Protocol
import zipfile

from device_connect.autolife_ros2_protocol import (
    ALLOWED_GRIPPER_COMMAND_KEYS,
    FACTORY_GRIPPER_MAX_MOTOR_DEG,
    FACTORY_GRIPPER_MIN_MOTOR_DEG,
    validate_motor_window,
)
from device_connect.onboard_gripper_agent import build_validated_gripper_command
from device_connect.umi_stream import open_channel
from embodiment_specs import ArmSide

DEFAULT_ROBOT_HOST: str = "ubuntu@10.1.244.50"
DEFAULT_ROBOT_DIR: str = "/home/ubuntu/code/pi05_rollout"
DEFAULT_ROBOT_PYTHON: str = "/home/ubuntu/miniconda3/envs/robot_env/bin/python"
ONBOARD_AGENT_REL_PATH: str = "device_connect/onboard_gripper_agent.py"
AUTOLIFE_STALE_TIMEOUT_MS: float = 1500.0

_USER_HOST_RE = re.compile(r"^([A-Za-z_][A-Za-z0-9_.-]*)@([A-Za-z0-9][A-Za-z0-9.-]*)$")
_PING_RTT_RE = re.compile(r"time[=<]([0-9]+(?:\.[0-9]+)?)\s*ms", re.IGNORECASE)

_REMOTE_ROS_BOOT_SNIPPET = (
    'set -euo pipefail; set +u; '
    'for f in /opt/ros/*/setup.bash /home/ubuntu/ros2_ws/install/setup.bash; do [ -f "$f" ] && source "$f"; done; '
    'set -u; '
    'export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp ROS_DOMAIN_ID=0 ROBOT_ID=310; '
    'export CYCLONEDDS_URI="<CycloneDDS><Domain><General><NetworkInterfaceAddress>127.0.0.1</NetworkInterfaceAddress></General></Domain></CycloneDDS>"; '
    'cd "$1"; shift; PY_BIN="$1"; shift; '
    'if [ ! -x "$PY_BIN" ]; then PY_BIN="python3"; fi; exec "$PY_BIN" -u "$@"'
)


def parse_and_validate_user_host(raw: str) -> tuple[str, str, str]:
    """校验 ``username@ip_or_host``（拒绝前导 ``-`` 防 SSH/ping 选项注入），返回 ``(user_host, user, host)``。"""
    cleaned = raw.strip() or DEFAULT_ROBOT_HOST
    m = _USER_HOST_RE.match(cleaned)
    if not m:
        raise ValueError(f"机器人地址格式非法: {raw!r}，请输入 'username@ip' 格式（如 {DEFAULT_ROBOT_HOST}）。")
    user, host = m.group(1), m.group(2)
    if user.startswith("-") or host.startswith("-") or ".." in host:
        raise ValueError(f"机器人地址包含非法前缀或路径序列: {cleaned!r}")
    return f"{user}@{host}", user, host


def build_remote_ssh_cmdline(robot_dir: str, robot_python: str, agent_args: list[str]) -> str:
    argv = ["bash", "-lc", _REMOTE_ROS_BOOT_SNIPPET, "_", robot_dir, robot_python, ONBOARD_AGENT_REL_PATH, *agent_args]
    return " ".join(shlex.quote(x) for x in argv)


_UMI_BOOT = """
import io, os, runpy, sys, tempfile, zipfile
os.environ["OPENBLAS_NUM_THREADS"] = "1"
size = int(sys.argv[1])
with tempfile.TemporaryDirectory(prefix="pi05-umi-") as root:
    with zipfile.ZipFile(io.BytesIO(sys.stdin.buffer.read(size))) as archive:
        archive.extractall(root)
    sys.path.insert(0, root)
    sys.argv = sys.argv[2:]
    runpy.run_module(sys.argv[0], run_name="__main__", alter_sys=True)
"""


@contextmanager
def open_umi_agent(host: str, *, mode: str = "probe") -> Iterator[tuple[int, int]]:
    """只传已校验的机载白名单，临时会话不覆盖推理目录或原厂服务。"""
    user_host, _, _ = parse_and_validate_user_host(host)
    if mode not in ("probe", "dry-run", "live"):
        raise ValueError(f"Invalid UMI agent mode: {mode}")
    _root = next(
        (
            p
            for p in Path(__file__).resolve().parents
            if (p / "pyproject.toml").is_file() or (p / "config" / "virtual_camera.yaml").is_file()
        ),
        Path(__file__).resolve().parents[2],
    )
    manifest = _root / "scripts/sync_to_310.sh"
    payload = io.BytesIO()
    with tempfile.TemporaryDirectory() as stage:
        sync = subprocess.run(
            ["bash", str(manifest), "--host", user_host, "--local-dest", stage],
            stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
        )
        if sync.returncode:
            reason = sync.stderr[-2048:].decode("utf-8", errors="replace").strip()
            raise RuntimeError(f"310 机载文件打包失败 (exit={sync.returncode}) {reason}")
        with zipfile.ZipFile(payload, "w", compression=zipfile.ZIP_DEFLATED) as archive:
            for path in Path(stage).rglob("*"):
                if path.is_file():
                    archive.write(path, path.relative_to(stage))
    data = payload.getbuffer()
    cmd = shlex.join([
        "bash", "-lc", _REMOTE_ROS_BOOT_SNIPPET, "_", "/tmp", DEFAULT_ROBOT_PYTHON,
        "-B", "-c", _UMI_BOOT, str(len(data)), "robot_posture.umi_teleop.agent", "--mode", mode,
    ])
    with open_channel([
        "ssh", "-T", "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=yes", "-o", "ConnectTimeout=4",
        "-o", "ServerAliveInterval=2", "-o", "ServerAliveCountMax=2", "--", user_host, cmd,
    ], ok_codes=(0, 2) if mode == "probe" else (0,)) as (rx, tx):
        deadline = time.monotonic() + 8.
        os.set_blocking(tx, False)
        while data:
            if not select.select([], [tx], [], max(0., deadline - time.monotonic()))[1]:
                raise TimeoutError("UMI upload timeout")
            data = data[os.write(tx, data):]
        os.set_blocking(tx, True)
        yield rx, tx


@dataclass(frozen=True)
class PreflightStepResult:
    step: str
    status: Literal["PASS", "FAIL", "SKIP"]
    detail: str
    needs_sync: bool = False


def run_autolife_preflight(
    user_host: str,
    *,
    robot_dir: str = DEFAULT_ROBOT_DIR,
    robot_python: str = DEFAULT_ROBOT_PYTHON,
    node_id: str | None = None,
    min_motor_deg: float = FACTORY_GRIPPER_MIN_MOTOR_DEG,
    max_motor_deg: float = FACTORY_GRIPPER_MAX_MOTOR_DEG,
    overshoot_tol_deg: float = 5.0,
    run_cmd_fn: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run,
) -> tuple[bool, list[PreflightStepResult], dict[str, Any] | None]:
    """三步连接预检：1) Ping 物理连通  2) SSH 与统一机载目录核验  3) 夹爪 ROS 2 传感器试读。"""
    normalized, _, host = parse_and_validate_user_host(user_host)
    steps: list[PreflightStepResult] = []

    try:
        p_res = run_cmd_fn(["ping", "-c", "1", "-W", "1", "--", host], capture_output=True, text=True, timeout=2.5, check=False)
    except (OSError, subprocess.SubprocessError) as exc:
        return False, [
            PreflightStepResult("1/3 Ping 物理网络连通", "FAIL", f"执行 ping 失败: {exc}"),
            PreflightStepResult("2/3 SSH 免密与统一机载目录", "SKIP", "前置 Ping 未通过"),
            PreflightStepResult("3/3 AutoLife 夹爪 ROS 2 话题", "SKIP", "前置 Ping 未通过"),
        ], None

    if p_res.returncode != 0:
        return False, [
            PreflightStepResult("1/3 Ping 物理网络连通", "FAIL", f"无法 ping 通 {host}，请检查网线/Wi-Fi 或机器人电源"),
            PreflightStepResult("2/3 SSH 免密与统一机载目录", "SKIP", "前置 Ping 未通过"),
            PreflightStepResult("3/3 AutoLife 夹爪 ROS 2 话题", "SKIP", "前置 Ping 未通过"),
        ], None

    rtt_m = _PING_RTT_RE.search(p_res.stdout or "")
    steps.append(PreflightStepResult("1/3 Ping 物理网络连通", "PASS", f"{host} 连通 ({f'RTT={rtt_m.group(1)} ms' if rtt_m else 'ICMP 可达'})"))

    check_script = (
        f"if [ ! -d {shlex.quote(robot_dir)} ]; then echo MISSING_ROOT; exit 10; fi; "
        f"if [ ! -f {shlex.quote(robot_dir + '/' + ONBOARD_AGENT_REL_PATH)} ]; then echo MISSING_AGENT; exit 11; fi; echo READY"
    )
    try:
        s_res = run_cmd_fn(
            ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=3", "--", normalized, check_script],
            capture_output=True, text=True, timeout=5.0, check=False,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        steps.append(PreflightStepResult("2/3 SSH 免密与统一机载目录", "FAIL", f"SSH 调用异常: {exc}"))
        steps.append(PreflightStepResult("3/3 AutoLife 夹爪 ROS 2 话题", "SKIP", "前置 SSH 未通过"))
        return False, steps, None

    if s_res.returncode in (10, 11) or "MISSING_" in (s_res.stdout or ""):
        steps.append(
            PreflightStepResult(
                "2/3 SSH 免密与统一机载目录", "FAIL",
                f"SSH 已连通，但远端统一目录缺少 {robot_dir}/{ONBOARD_AGENT_REL_PATH}", needs_sync=True,
            )
        )
        steps.append(PreflightStepResult("3/3 AutoLife 夹爪 ROS 2 话题", "SKIP", "需先执行 sync_to_310.sh 同步"))
        return False, steps, None
    if s_res.returncode != 0:
        err_lines = (s_res.stderr or s_res.stdout or "").strip().splitlines()
        steps.append(
            PreflightStepResult(
                "2/3 SSH 免密与统一机载目录", "FAIL",
                f"SSH 登录 {normalized} 失败 ({err_lines[-1] if err_lines else f'exit={s_res.returncode}'})",
            )
        )
        steps.append(PreflightStepResult("3/3 AutoLife 夹爪 ROS 2 话题", "SKIP", "前置 SSH 未通过"))
        return False, steps, None

    steps.append(PreflightStepResult("2/3 SSH 免密与统一机载目录", "PASS", f"{normalized}:{robot_dir} 就绪"))

    probe_args = [
        "--probe-once",
        "--timeout-s",
        "2.5",
        "--min-motor-deg",
        f"{float(min_motor_deg):.6f}",
        "--max-motor-deg",
        f"{float(max_motor_deg):.6f}",
        "--overshoot-tol-deg",
        f"{float(overshoot_tol_deg):.6f}",
    ] + (["--node-id", node_id] if node_id else [])
    try:
        r_res = run_cmd_fn(
            ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=3", "--", normalized, build_remote_ssh_cmdline(robot_dir, robot_python, probe_args)],
            capture_output=True, text=True, timeout=6.0, check=False,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        steps.append(PreflightStepResult("3/3 AutoLife 夹爪 ROS 2 话题", "FAIL", f"远端 ROS 探针异常: {exc}"))
        return False, steps, None

    probe_json: dict[str, Any] | None = None
    for line in reversed((r_res.stdout or "").splitlines()):
        s_line = line.strip()
        if not s_line.startswith("{"):
            continue
        try:
            parsed = json.loads(s_line)
        except ValueError:
            continue
        if isinstance(parsed, dict):
            probe_json = parsed
            break

    if not isinstance(probe_json, dict) or not probe_json.get("ok"):
        err = (probe_json or {}).get("error") or (r_res.stderr or r_res.stdout or "").strip() or "未收到夹爪反馈"
        steps.append(PreflightStepResult("3/3 AutoLife 夹爪 ROS 2 话题", "FAIL", f"夹爪状态不可用: {err}"))
        return False, steps, probe_json

    try:
        l_deg, r_deg = float(probe_json["left"]["deg"]), float(probe_json["right"]["deg"])
    except (KeyError, TypeError, ValueError) as exc:
        steps.append(PreflightStepResult("3/3 AutoLife 夹爪 ROS 2 话题", "FAIL", f"远端反馈格式损坏: {exc}"))
        return False, steps, probe_json

    steps.append(
        PreflightStepResult(
            "3/3 AutoLife 夹爪 ROS 2 话题", "PASS",
            f"{probe_json.get('topic', 'joints_status')} 在线 (初始角 L={l_deg:.2f}°, R={r_deg:.2f}°)",
        )
    )
    return True, steps, probe_json


def format_preflight_report(user_host: str, all_ok: bool, steps: list[PreflightStepResult]) -> str:
    verdict = "READY (三项预检全绿)" if all_ok else "BLOCKED (预检未通过)"
    return "\n".join([f"\n=== AutoLife 310 连接预检 ({user_host}) -> {verdict} ===", *(f"  [{s.status:4s}] {s.step}: {s.detail}" for s in steps)])


@dataclass(frozen=True)
class AutolifeSideSnapshot:
    deg: float | None
    speed_dps: float
    torque: float
    comm_lost: bool


@dataclass(frozen=True)
class AutolifeDualSnapshot:
    left: AutolifeSideSnapshot
    right: AutolifeSideSnapshot
    age_ms: float | None
    connected: bool
    last_error: str | None = None


class AutolifeGripperClientProtocol(Protocol):
    def read_snapshot(self) -> AutolifeDualSnapshot: ...
    def send_target_deg(self, *, left_deg: float | None, right_deg: float | None) -> None: ...
    def close(self) -> None: ...


def _stream_targets(
    left_deg: float | None, right_deg: float | None, *,
    min_motor_deg: float = FACTORY_GRIPPER_MIN_MOTOR_DEG,
    max_motor_deg: float = FACTORY_GRIPPER_MAX_MOTOR_DEG,
) -> dict[str, float | None]:
    payload = build_validated_gripper_command(
        left_deg, right_deg, min_motor_deg=min_motor_deg, max_motor_deg=max_motor_deg,
    )
    return {
        field: payload[key][0] if key in payload else None
        for field, key in zip(("left_deg", "right_deg"), ALLOWED_GRIPPER_COMMAND_KEYS)
    }


class SshAutolifeGripperClient:
    """工作站侧通过单条 SSH 流与 310 机载 ``device_connect/onboard_gripper_agent.py`` 双向通信。"""

    def __init__(
        self,
        user_host: str,
        *,
        robot_dir: str = DEFAULT_ROBOT_DIR,
        robot_python: str = DEFAULT_ROBOT_PYTHON,
        node_id: str | None = None,
        rate_hz: float = 20.0,
        min_motor_deg: float = FACTORY_GRIPPER_MIN_MOTOR_DEG,
        max_motor_deg: float = FACTORY_GRIPPER_MAX_MOTOR_DEG,
        overshoot_tol_deg: float = 5.0,
    ) -> None:
        self._user_host, _, _ = parse_and_validate_user_host(user_host)
        self._robot_dir, self._robot_python, self._node_id, self._rate_hz = robot_dir, robot_python, node_id, rate_hz
        self._min_deg, self._max_deg, self._tol_deg = validate_motor_window(min_motor_deg, max_motor_deg, overshoot_tol_deg)
        self._lock = threading.Lock()
        self._stop_evt = threading.Event()
        self._proc: subprocess.Popen[str] | None = None
        self._threads: list[threading.Thread] = []
        self._left = AutolifeSideSnapshot(None, 0.0, 0.0, False)
        self._right = AutolifeSideSnapshot(None, 0.0, 0.0, False)
        self._last_mono_s: float | None = None
        self._last_err: str | None = None
        self._ready = False

    def start(self, timeout_s: float = 4.0) -> None:
        args = [
            "--stream",
            "--rate-hz",
            f"{self._rate_hz:.1f}",
            "--min-motor-deg",
            f"{self._min_deg:.6f}",
            "--max-motor-deg",
            f"{self._max_deg:.6f}",
            "--overshoot-tol-deg",
            f"{self._tol_deg:.6f}",
        ] + (["--node-id", self._node_id] if self._node_id else [])
        self._proc = subprocess.Popen(
            [
                "ssh",
                "-o",
                "BatchMode=yes",
                "-o",
                "ConnectTimeout=3",
                "-o",
                "ServerAliveInterval=2",
                "-o",
                "ServerAliveCountMax=2",
                "--",
                self._user_host,
                build_remote_ssh_cmdline(self._robot_dir, self._robot_python, args),
            ],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, bufsize=1,
        )
        for fn in (self._stdout_loop, self._stderr_loop):
            t = threading.Thread(target=fn, daemon=True)
            self._threads.append(t)
            t.start()

        deadline = time.monotonic() + max(0.5, timeout_s)
        while time.monotonic() < deadline:
            with self._lock:
                if self._ready and self._left.deg is not None and self._right.deg is not None:
                    return
                err_txt = self._last_err
            if self._proc.poll() is not None:
                self.close()
                raise RuntimeError(f"远端机载夹爪代理提前退出: {err_txt or 'SSH 连接中断'}")
            time.sleep(0.03)

        with self._lock:
            timeout_err = self._last_err
        self.close()
        raise TimeoutError(f"等待机载夹爪代理首帧超时 ({timeout_s:.1f}s): {timeout_err or '未收到 joints_status 反馈'}")

    def _stderr_loop(self) -> None:
        proc = self._proc
        if proc is None or proc.stderr is None:
            return
        try:
            for line in proc.stderr:
                if self._stop_evt.is_set():
                    break
                if stripped := line.strip():
                    with self._lock:
                        self._last_err = stripped
        except (OSError, ValueError):
            pass

    def _stdout_loop(self) -> None:
        proc = self._proc
        if proc is None or proc.stdout is None:
            return
        try:
            for raw_line in proc.stdout:
                if self._stop_evt.is_set():
                    break
                line = raw_line.strip()
                if not line.startswith("{"):
                    continue
                try:
                    msg = json.loads(line)
                except ValueError:
                    continue
                if not isinstance(msg, dict):
                    continue
                mtype = msg.get("type")
                now_s = time.monotonic()
                with self._lock:
                    if mtype == "ready":
                        self._ready = True
                    elif mtype == "state":
                        try:
                            l_d, r_d = msg["left"], msg["right"]
                            new_l = AutolifeSideSnapshot(float(l_d["deg"]), float(l_d.get("speed_dps", 0.0)), float(l_d.get("torque", 0.0)), bool(l_d.get("comm_lost", False)))
                            new_r = AutolifeSideSnapshot(float(r_d["deg"]), float(r_d.get("speed_dps", 0.0)), float(r_d.get("torque", 0.0)), bool(r_d.get("comm_lost", False)))
                        except (KeyError, TypeError, ValueError) as exc:
                            self._last_err = f"畸形 state 载荷: {exc}"
                            self._left = AutolifeSideSnapshot(None, 0.0, 0.0, False)
                            self._right = AutolifeSideSnapshot(None, 0.0, 0.0, False)
                        else:
                            self._left, self._right = new_l, new_r
                            self._last_mono_s, self._ready, self._last_err = now_s, True, None
                    elif mtype == "state_error":
                        err_s = str(msg.get("error", "state_error"))
                        is_lost = "communication_lost" in err_s
                        self._last_err = err_s
                        self._left = AutolifeSideSnapshot(None, 0.0, 0.0, is_lost)
                        self._right = AutolifeSideSnapshot(None, 0.0, 0.0, is_lost)
                    elif mtype == "cmd_error":
                        self._last_err = str(msg.get("error", "cmd_error"))
        except (OSError, ValueError):
            pass

    def read_snapshot(self) -> AutolifeDualSnapshot:
        now_s = time.monotonic()
        alive = self._proc is not None and self._proc.poll() is None
        with self._lock:
            age = None if self._last_mono_s is None else (now_s - self._last_mono_s) * 1000.0
            fresh = age is not None and age <= AUTOLIFE_STALE_TIMEOUT_MS
            left = self._left if (alive and fresh) else AutolifeSideSnapshot(None, 0.0, 0.0, self._left.comm_lost)
            right = self._right if (alive and fresh) else AutolifeSideSnapshot(None, 0.0, 0.0, self._right.comm_lost)
            return AutolifeDualSnapshot(left, right, age, alive and self._ready and fresh, self._last_err)

    def send_target_deg(self, *, left_deg: float | None, right_deg: float | None) -> None:
        if left_deg is None and right_deg is None:
            return
        if self._proc is None or self._proc.stdin is None or self._proc.poll() is not None:
            raise RuntimeError("SSH 机载夹爪代理连接已断开。")
        targets = _stream_targets(left_deg, right_deg, min_motor_deg=self._min_deg, max_motor_deg=self._max_deg)
        try:
            self._proc.stdin.write(json.dumps({"type": "cmd", **targets}) + "\n")
            self._proc.stdin.flush()
        except (BrokenPipeError, OSError) as exc:
            raise RuntimeError("SSH 管道已断开，停止发送。") from exc

    def close(self) -> None:
        self._stop_evt.set()
        proc = self._proc
        self._proc = None
        if proc is not None:
            if proc.stdin is not None:
                try:
                    if proc.poll() is None:
                        proc.stdin.write('{"type":"quit"}\n')
                        proc.stdin.flush()
                except OSError:
                    pass
                try:
                    proc.stdin.close()
                except OSError:
                    pass
            try:
                proc.terminate()
                proc.wait(timeout=1.0)
            except (OSError, subprocess.SubprocessError):
                try:
                    proc.kill()
                    proc.wait(timeout=1.0)
                except (OSError, subprocess.SubprocessError):
                    pass
            finally:
                for pipe in (proc.stdout, proc.stderr):
                    if pipe is not None:
                        try:
                            pipe.close()
                        except OSError:
                            pass
        for t in self._threads:
            t.join(timeout=0.3)
        self._threads.clear()


class MockAutolifeGripperClient:
    """无硬件演练与单元测试用 AutoLife 310 夹爪伺服替身。"""

    def __init__(self, initial_deg: dict[ArmSide, float] | None = None, *, steady_offset_deg: float = 0.0) -> None:
        init = initial_deg or {"left": 180.0, "right": 180.0}
        self._deg: dict[ArmSide, float] = {"left": float(init["left"]), "right": float(init["right"])}
        self._target: dict[ArmSide, float] = dict(self._deg)
        self._speed: dict[ArmSide, float] = {"left": 0.0, "right": 0.0}
        self._comm_lost: dict[ArmSide, bool] = {"left": False, "right": False}
        self._steady_offset_deg = float(steady_offset_deg)
        self.published_commands: list[dict[str, float | None]] = []
        self.closed = False

    def set_comm_lost(self, side: ArmSide, lost: bool) -> None:
        self._comm_lost[side] = bool(lost)

    def read_snapshot(self) -> AutolifeDualSnapshot:
        return AutolifeDualSnapshot(
            left=AutolifeSideSnapshot(self._deg["left"], self._speed["left"], 0.01, self._comm_lost["left"]),
            right=AutolifeSideSnapshot(self._deg["right"], self._speed["right"], 0.01, self._comm_lost["right"]),
            age_ms=5.0, connected=not self.closed,
        )

    def send_target_deg(self, *, left_deg: float | None, right_deg: float | None) -> None:
        if left_deg is None and right_deg is None:
            return
        targets = _stream_targets(left_deg, right_deg)
        self.published_commands.append(targets)
        for side, req in (("left", targets["left_deg"]), ("right", targets["right_deg"])):
            if req is not None and not self._comm_lost[side]:  # type: ignore[index]
                self._target[side] = float(req)  # type: ignore[index]
                goal = self._target[side] + self._steady_offset_deg  # type: ignore[index]
                self._speed[side] = (goal - self._deg[side]) * 10.0  # type: ignore[index]
                self._deg[side] = goal  # type: ignore[index]

    def close(self) -> None:
        self.closed = True
