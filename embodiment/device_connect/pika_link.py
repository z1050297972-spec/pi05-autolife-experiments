"""工作站侧 Pika 夹爪实时传感器连接（复用 Pika Studio 软链 + ``pyserial`` / ``fuser`` / ``JSONDecoder`` + 串口与 ROS 自动互斥）。"""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import subprocess
import threading
import time
from typing import Any, Literal, Protocol

from embodiment_specs import ArmSide
from se3_math.validators import as_finite_float, reject_booleans

PikaSourceMode = Literal["serial_direct", "pika_ros_docker", "mock", "unavailable"]

PIKA_SERIAL_BAUD: int = 460800
PIKA_MAX_ENCODER_RAD: float = 1.67
PIKA_STALE_TIMEOUT_MS: float = 1000.0
PIKA_LIVE_GRIPPER_TOPICS: dict[ArmSide, str] = {
    "left": "/gripper_l/data",
    "right": "/gripper_r/data",
}
_PIKA_LINK_ANGLE0_RAD: float = (180.0 - 43.99) / 180.0 * math.pi
_JSON_DECODER = json.JSONDecoder()


def _pika_half_width_m(angle_rad: float) -> float:
    """对齐 ``serial_gripper_imu.cpp::getDistance(angle)`` 的四连杆单侧宽度解析解（m）。"""
    theta = _PIKA_LINK_ANGLE0_RAD - angle_rad
    height = 0.0325 * math.sin(theta)
    width_d = 0.0325 * math.cos(theta)
    return math.sqrt(max(0.0, 0.058 * 0.058 - (height - 0.01456) ** 2)) + width_d


_PIKA_ZERO_HALF_WIDTH_M: float = _pika_half_width_m(0.0)


def pika_rad_to_distance_m(angle_rad: float) -> tuple[float, float, bool]:
    """将编码器弧度转换为开口米数，返回 ``(distance_m, clamped_rad, out_of_range_error)``。"""
    reject_booleans(angle_rad, "angle_rad")
    raw_rad = as_finite_float(angle_rad, "angle_rad")
    has_err = raw_rad < 0.0 or raw_rad > PIKA_MAX_ENCODER_RAD
    clamped_rad = max(0.0, min(PIKA_MAX_ENCODER_RAD, raw_rad))
    dist_m = max(0.0, 2.0 * (_pika_half_width_m(clamped_rad) - _PIKA_ZERO_HALF_WIDTH_M))
    return dist_m, clamped_rad, has_err


def _is_truncated_json_tail(buf: str, exc: json.JSONDecodeError) -> bool:
    if "\n" in buf[exc.pos :]:
        return False
    if exc.pos >= len(buf) - 1:
        return True
    if exc.msg.startswith("Unterminated string"):
        return True
    if exc.msg.startswith("Invalid \\uXXXX escape") and (len(buf) - exc.pos) <= 6:
        return True
    tail = buf[exc.pos :].strip()
    return any(lit.startswith(tail) for lit in ("true", "false", "null")) or bool(tail and tail[-1] in "-+.eE")


def extract_json_objects_from_buffer(buf: str) -> tuple[list[dict[str, Any]], str]:
    """复用标准库 ``json.JSONDecoder.raw_decode`` 流式提取完整 JSON 帧并保留尾部半帧。"""
    frames: list[dict[str, Any]] = []
    pos = 0
    while True:
        start = buf.find("{", pos)
        if start < 0:
            return frames, ""
        try:
            obj, end = _JSON_DECODER.raw_decode(buf, start)
        except json.JSONDecodeError as exc:
            if _is_truncated_json_tail(buf, exc):
                rem = buf[start:]
                return frames, ("" if len(rem) > 8192 else rem)
            pos = start + 1
            continue
        if isinstance(obj, dict):
            frames.append(obj)
        pos = end


def parse_pika_serial_json_frame(frame: dict[str, Any] | str) -> tuple[float, float, bool] | None:
    """解析单条 Pika 串口帧（兼容 ``AS5047.rad`` 与 ``motor.Position``），返回 ``(distance_m, rad, err)``。"""
    if isinstance(frame, str):
        try:
            loaded = json.loads(frame)
        except ValueError:
            return None
        if not isinstance(loaded, dict):
            return None
        root = loaded
    elif isinstance(frame, dict):
        root = frame
    else:
        return None

    as5047 = root.get("AS5047")
    if isinstance(as5047, dict) and "error" not in as5047 and "rad" in as5047:
        try:
            return pika_rad_to_distance_m(as5047["rad"])
        except (ValueError, TypeError):
            return None
    motor = root.get("motor")
    if isinstance(motor, dict) and "Position" in motor:
        try:
            return pika_rad_to_distance_m(motor["Position"])
        except (ValueError, TypeError):
            return None
    return None


@dataclass(frozen=True)
class PikaStudioBinding:
    profile_name: str
    serial_symlinks: dict[ArmSide, Path]
    resolved_devices: dict[ArmSide, Path | None]
    docker_container: str
    ros_domain_id: int
    config_found: bool


def discover_pika_studio_binding(config_dir: Path | None = None) -> PikaStudioBinding:
    """读取 ``~/.config/pika_studio`` 当前激活 Profile 的 udev 软链（回退 ``/dev/ttyUSB50/51``）。"""
    env_dir = os.environ.get("PIKA_STUDIO_CONFIG_DIR", "").strip()
    base = config_dir or (Path(env_dir).expanduser() if env_dir else Path.home() / ".config" / "pika_studio")
    symlinks: dict[ArmSide, Path] = {"left": Path("/dev/ttyUSB50"), "right": Path("/dev/ttyUSB51")}
    profile_name, container_name, ros_domain_id, found = "default", "pika_humble", 42, False

    try:
        import yaml

        cfg_file = base / "config.yaml"
        if cfg_file.is_file():
            raw_cfg = yaml.safe_load(cfg_file.read_text(encoding="utf-8"))
            if isinstance(raw_cfg, dict):
                found = True
                profile_name = str(raw_cfg.get("active_profile") or profile_name).strip() or profile_name
                container_name = str(raw_cfg.get("container_name") or container_name).strip() or container_name
                dom = raw_cfg.get("ros_domain_id")
                if isinstance(dom, int) and not isinstance(dom, bool):
                    ros_domain_id = dom

        prof_file = base / "profiles" / f"{profile_name}.yaml"
        if prof_file.is_file():
            raw_prof = yaml.safe_load(prof_file.read_text(encoding="utf-8"))
            if isinstance(raw_prof, dict) and isinstance(raw_prof.get("devices"), list):
                found = True
                for dev in raw_prof["devices"]:
                    if isinstance(dev, dict) and dev.get("role") in ("left", "right"):
                        link = str(dev.get("serial_symlink") or "").strip()
                        if link:
                            p = Path(link)
                            symlinks[dev["role"]] = p if p.is_absolute() else (Path("/dev") / p)
    except (OSError, ValueError, ImportError):
        pass
    except yaml.YAMLError as exc:
        raise ValueError(f"Pika Studio 配置解析失败，请检查 {base} 下的 YAML 文件。") from exc

    resolved: dict[ArmSide, Path | None] = {}
    for side in ("left", "right"):
        try:
            real_p = symlinks[side].resolve()
            resolved[side] = real_p if real_p.exists() else None
        except OSError:
            resolved[side] = None

    return PikaStudioBinding(profile_name, symlinks, resolved, container_name, ros_domain_id, found)


def detect_serial_holder(
    resolved_dev: Path | None,
    *,
    docker_container: str = "pika_humble",
    check_docker: bool = True,
) -> tuple[bool, str | None]:
    """优先检测容器内 ``serial_gripper_imu``（可安全切 ROS 订阅），再通过 ``fuser`` 检测宿主机其他进程占口。"""
    if check_docker and docker_container:
        try:
            d_res = subprocess.run(
                ["docker", "exec", docker_container, "sh", "-c", "pgrep -fa serial_gripper_imu || true"],
                capture_output=True,
                text=True,
                timeout=1.5,
                check=False,
            )
            if d_res.returncode == 0 and "serial_gripper_imu" in d_res.stdout:
                return True, f"docker:{docker_container}/serial_gripper_imu"
        except (OSError, subprocess.SubprocessError):
            pass

    if resolved_dev is not None:
        try:
            f_res = subprocess.run(
                ["fuser", str(resolved_dev)],
                capture_output=True,
                text=True,
                timeout=1.0,
                check=False,
            )
            pids = [tok for tok in (f_res.stdout or "").split() if tok.isdigit() and int(tok) != os.getpid()]
            if pids:
                return True, f"host_pid={','.join(pids)}"
        except (OSError, subprocess.SubprocessError):
            pass

    return False, None


@dataclass(frozen=True)
class PikaSideSnapshot:
    side: ArmSide
    port_label: str
    source_mode: PikaSourceMode
    serial_open_mm: float | None
    serial_angle_rad: float | None
    serial_note: str
    ros_open_mm: float | None
    ros_topic: str
    ros_note: str
    effective_open_m: float | None
    age_ms: float | None
    hz: float
    encoder_error: bool = False


class PikaReaderProtocol(Protocol):
    def read_snapshot(self) -> dict[ArmSide, PikaSideSnapshot]: ...
    def close(self) -> None: ...


class DirectSerialPikaReader:
    """复用 ``pyserial`` 以 ``460800 8N1`` 独占直读 Pika 左右串口。"""

    def __init__(self, ports: dict[ArmSide, tuple[str, Path]]) -> None:
        self._ports = dict(ports)
        self._lock = threading.Lock()
        self._stop_evt = threading.Event()
        self._serials: list[Any] = []
        self._threads: list[threading.Thread] = []
        self._state: dict[ArmSide, dict[str, Any]] = {
            side: {
                "dist_m": None,
                "rad": None,
                "err": False,
                "mono_s": None,
                "hz": 0.0,
                "port_label": ports[side][0] if side in ports else "未绑定",
                "note": "等待首帧..." if side in ports else "未连接",
            }
            for side in ("left", "right")
        }

    def start(self) -> None:
        import serial

        try:
            for side, (label, dev_path) in self._ports.items():
                ser = serial.Serial(port=str(dev_path), baudrate=PIKA_SERIAL_BAUD, timeout=0.05)
                ser.reset_input_buffer()
                self._serials.append(ser)
                t = threading.Thread(target=self._read_loop, args=(side, ser, label), daemon=True)
                self._threads.append(t)
                t.start()
        except Exception:
            self.close()
            raise

    def _read_loop(self, side: ArmSide, ser: Any, label: str) -> None:
        buf = ""
        last_s: float | None = None
        ema_hz = 0.0
        while not self._stop_evt.is_set():
            try:
                waiting = ser.in_waiting
                chunk = ser.read(max(1, min(2048, waiting)))
            except Exception as exc:
                with self._lock:
                    self._state[side].update(dist_m=None, rad=None, mono_s=None, hz=0.0, note=f"串口断开: {exc}")
                break
            if not chunk:
                continue
            buf += chunk.decode("utf-8", errors="ignore")
            frames, buf = extract_json_objects_from_buffer(buf)
            now_s = time.monotonic()
            for obj in frames:
                parsed = parse_pika_serial_json_frame(obj)
                if parsed is None:
                    continue
                dist_m, rad, has_err = parsed
                if last_s is not None and (now_s - last_s) > 1e-4:
                    inst_hz = 1.0 / (now_s - last_s)
                    ema_hz = inst_hz if ema_hz <= 0.0 else (0.2 * inst_hz + 0.8 * ema_hz)
                last_s = now_s
                with self._lock:
                    self._state[side].update(
                        dist_m=dist_m,
                        rad=rad,
                        err=has_err,
                        mono_s=now_s,
                        hz=ema_hz,
                        port_label=label,
                        note="串口独占直读正常" if not has_err else "编码器越界钳制",
                    )

    def read_snapshot(self) -> dict[ArmSide, PikaSideSnapshot]:
        now_s = time.monotonic()
        out: dict[ArmSide, PikaSideSnapshot] = {}
        with self._lock:
            for side, st in self._state.items():
                age_ms = None if st["mono_s"] is None else (now_s - st["mono_s"]) * 1000.0
                fresh = st["dist_m"] is not None and age_ms is not None and age_ms <= PIKA_STALE_TIMEOUT_MS
                eff_m = st["dist_m"] if fresh else None
                note = st["note"] if (fresh or st["dist_m"] is None) else f"串口超时无新帧 ({age_ms:.0f}ms)"
                out[side] = PikaSideSnapshot(
                    side=side,
                    port_label=st["port_label"],
                    source_mode="serial_direct" if side in self._ports else "unavailable",
                    serial_open_mm=None if eff_m is None else eff_m * 1000.0,
                    serial_angle_rad=st["rad"] if fresh else None,
                    serial_note=note,
                    ros_open_mm=None,
                    ros_topic=PIKA_LIVE_GRIPPER_TOPICS[side],
                    ros_note="未启动 (串口独占直读)",
                    effective_open_m=eff_m,
                    age_ms=age_ms,
                    hz=float(st["hz"]) if fresh else 0.0,
                    encoder_error=bool(st["err"]),
                )
        return out

    def close(self) -> None:
        self._stop_evt.set()
        for t in self._threads:
            t.join(timeout=0.3)
        self._threads.clear()
        for ser in self._serials:
            try:
                ser.close()
            except Exception:
                pass
        self._serials.clear()


_DOCKER_ROS_SUB_SNIPPET = """
import json, sys, rclpy
from rclpy.node import Node
rclpy.init()
node = Node("pika_gripper_tap")
def _cb(side, topic):
    def _h(m):
        if hasattr(m, "distance"):
            dist, ang = float(m.distance), float(m.angle)
        else:
            pos = list(getattr(m, "position", ()))
            if not pos:
                return
            dist, ang = float(pos[0]), None
        d = {"side": side, "topic": topic, "distance": dist, "angle": ang, "error": bool(getattr(m, "error", False))}
        sys.stdout.write(json.dumps(d) + "\\n"); sys.stdout.flush()
    return _h
try:
    from data_msgs.msg import Gripper as Msg
    topics = list(json.loads(sys.argv[1]).items()) + [("left", "/sensor/gripper/data")]
except ImportError:
    from sensor_msgs.msg import JointState as Msg
    topics = [("left", "/gripper_l/joint_state"), ("right", "/gripper_r/joint_state"), ("left", "/sensor/gripper/joint_state")]
for s, t in topics: node.create_subscription(Msg, t, _cb(s, t), 5)
try: rclpy.spin(node)
except KeyboardInterrupt: pass
finally: node.destroy_node(); rclpy.shutdown()
""".strip()


def pika_docker_command(binding: PikaStudioBinding, source: str, *args: str) -> list[str]:
    shell = (
        "set +u; source /opt/ros/humble/setup.bash; "
        'for f in $HOME/pika_ros/install/setup.bash /root/pika_ros/install/setup.bash; do [ -f "$f" ] && source "$f"; done; '
        f'export ROS_DOMAIN_ID={int(binding.ros_domain_id)}; exec python3 -B -u -c "$@"'
    )
    return ["docker", "exec", "-i", binding.docker_container, "bash", "-lc", shell, "_",
            source, json.dumps(PIKA_LIVE_GRIPPER_TOPICS), *args]


class DockerRosPikaReader:
    """串口被容器 ``pika_ros`` 占用时，不碰串口，通过容器订阅 ROS 话题并用原始 ``angle`` 本地重算四连杆同屏比对。"""

    def __init__(self, binding: PikaStudioBinding, holder_note: str) -> None:
        self._binding = binding
        self._holder_note = holder_note
        self._lock = threading.Lock()
        self._stop_evt = threading.Event()
        self._proc: subprocess.Popen[str] | None = None
        self._thread: threading.Thread | None = None
        self._state: dict[ArmSide, dict[str, Any]] = {
            side: {
                "ros_m": None,
                "rad": None,
                "rec_m": None,
                "err": False,
                "topic": PIKA_LIVE_GRIPPER_TOPICS[side],
                "mono_s": None,
                "hz": 0.0,
                "status_note": "等待话题首帧...",
            }
            for side in ("left", "right")
        }

    def start(self) -> None:
        self._proc = subprocess.Popen(
            pika_docker_command(self._binding, _DOCKER_ROS_SUB_SNIPPET),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            bufsize=1,
        )
        time.sleep(0.05)
        if self._proc.poll() is not None:
            rc = self._proc.returncode
            self.close()
            raise RuntimeError(f"无法在容器 {self._binding.docker_container!r} 内启动 ROS 订阅桥接 (exit={rc})。")
        self._thread = threading.Thread(target=self._stdout_loop, daemon=True)
        self._thread.start()

    def _stdout_loop(self) -> None:
        proc = self._proc
        if proc is None or proc.stdout is None:
            return
        last_s: dict[ArmSide, float | None] = {"left": None, "right": None}
        try:
            for raw_line in proc.stdout:
                if self._stop_evt.is_set():
                    break
                line = raw_line.strip()
                if not line.startswith("{"):
                    continue
                try:
                    msg = json.loads(line)
                    side = msg.get("side")
                    if side not in ("left", "right"):
                        continue
                    ros_m = as_finite_float(msg["distance"], "ros_distance")
                    raw_ang = msg.get("angle")
                    rec_m, ang_f, err = (None, None, bool(msg.get("error", False)))
                    if raw_ang is not None:
                        rec_m, ang_f, c_err = pika_rad_to_distance_m(raw_ang)
                        err = err or c_err
                except (ValueError, KeyError, TypeError):
                    continue
                now_s = time.monotonic()
                sk: ArmSide = side  # type: ignore[assignment]
                with self._lock:
                    st = self._state[sk]
                    if last_s[sk] is not None and (now_s - last_s[sk]) > 1e-4:  # type: ignore[operator]
                        inst = 1.0 / (now_s - last_s[sk])  # type: ignore[operator]
                        st["hz"] = inst if st["hz"] <= 0.0 else (0.2 * inst + 0.8 * st["hz"])
                    last_s[sk] = now_s
                    st.update(
                        ros_m=ros_m,
                        rad=ang_f,
                        rec_m=rec_m,
                        err=err,
                        topic=str(msg.get("topic") or st["topic"]),
                        mono_s=now_s,
                        status_note="pika_ros 订阅正常",
                    )
        except (OSError, ValueError):
            pass
        finally:
            if not self._stop_evt.is_set():
                with self._lock:
                    for side in ("left", "right"):
                        self._state[side].update(
                            ros_m=None,
                            rad=None,
                            rec_m=None,
                            mono_s=None,
                            hz=0.0,
                            status_note="容器 ROS 订阅已断开",
                        )

    def read_snapshot(self) -> dict[ArmSide, PikaSideSnapshot]:
        now_s = time.monotonic()
        out: dict[ArmSide, PikaSideSnapshot] = {}
        with self._lock:
            for side, st in self._state.items():
                age_ms = None if st["mono_s"] is None else (now_s - st["mono_s"]) * 1000.0
                fresh = st["ros_m"] is not None and age_ms is not None and age_ms <= PIKA_STALE_TIMEOUT_MS
                ros_m = st["ros_m"] if fresh else None
                rec_m = st["rec_m"] if fresh else None
                ros_note = st["status_note"] if (fresh or st["ros_m"] is None) else f"pika_ros 话题超时 ({age_ms:.0f}ms)"
                out[side] = PikaSideSnapshot(
                    side=side,
                    port_label=f"{self._binding.serial_symlinks[side]} ({self._holder_note})",
                    source_mode="pika_ros_docker",
                    serial_open_mm=None if rec_m is None else rec_m * 1000.0,
                    serial_angle_rad=st["rad"] if fresh else None,
                    serial_note="串口保护未抢占 (原始角本地重算)" if rec_m is not None else "串口保护未抢占",
                    ros_open_mm=None if ros_m is None else ros_m * 1000.0,
                    ros_topic=st["topic"],
                    ros_note=ros_note,
                    effective_open_m=ros_m,
                    age_ms=age_ms,
                    hz=float(st["hz"]) if fresh else 0.0,
                    encoder_error=bool(st["err"]),
                )
        return out

    def close(self) -> None:
        self._stop_evt.set()
        proc = self._proc
        self._proc = None
        if proc is not None:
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
                if proc.stdout is not None:
                    try:
                        proc.stdout.close()
                    except OSError:
                        pass
        if self._thread is not None:
            self._thread.join(timeout=0.3)
            self._thread = None


class MockPikaReader:
    """无硬件演练与单元测试用 Pika 传感器替身。"""

    def __init__(self, initial_open_m: dict[ArmSide, float] | None = None) -> None:
        init = initial_open_m or {"left": 0.0450, "right": 0.0450}
        self._open_m: dict[ArmSide, float] = {"left": float(init["left"]), "right": float(init["right"])}
        self.closed = False

    def set_opening_m(self, side: ArmSide, open_m: float) -> None:
        self._open_m[side] = as_finite_float(open_m, f"{side}_open_m")

    def read_snapshot(self) -> dict[ArmSide, PikaSideSnapshot]:
        return {
            side: PikaSideSnapshot(
                side=side,
                port_label=f"mock:{side}",
                source_mode="mock",
                serial_open_mm=dm * 1000.0,
                serial_angle_rad=0.80,
                serial_note="Mock 直读",
                ros_open_mm=dm * 1000.0,
                ros_topic=PIKA_LIVE_GRIPPER_TOPICS[side],
                ros_note="Mock 订阅",
                effective_open_m=dm,
                age_ms=2.0,
                hz=50.0,
            )
            for side, dm in self._open_m.items()
        }

    def close(self) -> None:
        self.closed = True


def open_best_pika_reader(
    required_sides: tuple[ArmSide, ...],
    *,
    binding: PikaStudioBinding | None = None,
) -> tuple[PikaReaderProtocol, PikaSourceMode, str]:
    """根据串口占用状态自动启用 ``pyserial`` 独占直读或 Docker ``pika_ros`` 订阅。"""
    b = discover_pika_studio_binding() if binding is None else binding
    for side in required_sides:
        busy, holder = detect_serial_holder(b.resolved_devices.get(side), docker_container=b.docker_container)
        if busy and holder is not None:
            if holder.startswith("docker:"):
                r_ros = DockerRosPikaReader(b, holder)
                r_ros.start()
                return r_ros, "pika_ros_docker", f"串口已由 {holder} 占用 -> 自动切换容器 ROS 订阅 + 本地四连杆重算"
            raise RuntimeError(
                f"Pika {side} 串口 ({b.serial_symlinks[side]}) 已被宿主机其他进程占用 ({holder}) 且并非容器内 pika_ros，请先关闭该占用进程。"
            )

    missing = [f"{s}={b.serial_symlinks[s]}" for s in required_sides if b.resolved_devices.get(s) is None]
    if missing:
        raise FileNotFoundError(
            f"未检测到 Pika 串口设备 ({', '.join(missing)})；请先插好 USB 并确认 Pika Studio 已完成设备绑定与体检。"
        )
    ports = {
        s: (f"{b.serial_symlinks[s]} -> {b.resolved_devices[s].name}", b.resolved_devices[s])  # type: ignore[union-attr]
        for s in required_sides
    }
    r_ser = DirectSerialPikaReader(ports)  # type: ignore[arg-type]
    r_ser.start()
    return r_ser, "serial_direct", "460800 8N1 独占串口直读 (" + ", ".join(f"{s}:{lbl}" for s, (lbl, _) in ports.items()) + ")"
