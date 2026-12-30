"""工作站 UMI 遥操入口，默认仅用模拟设备。"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys
import time
from collections.abc import Callable

if __package__ in (None, ""):
    _root = next(
        (
            p
            for p in Path(__file__).resolve().parents
            if (p / "pyproject.toml").is_file() or (p / "config" / "virtual_camera.yaml").is_file()
        ),
        Path(__file__).resolve().parents[3],
    )
    for _sub in ("robot_ops", "policy", "embodiment", "core", ""):
        _cand = _root / _sub if _sub else _root
        if _cand.is_dir() and str(_cand) not in sys.path:
            sys.path.insert(0, str(_cand))

from device_connect.autolife_ssh import DEFAULT_ROBOT_HOST, open_umi_agent
from device_connect.pika_ros2_capture import open_pika_hand_stream
from device_connect.umi_stream import read_packet, write_packet
from embodiment_specs import VALID_ARM_SIDES
from gripper_mapping import build_gripper_mapper
from robot_posture.umi_teleop import UmiSession
from robot_posture.umi_teleop.agent import PERIOD_S, feedback
from robot_posture.umi_teleop.panel import FullCloseGesture, OperatorPanel
from robot_posture.umi_teleop.session import MAX_INPUT_AGE_NS, sensor_stamps
from robot_safety import MockRobotBackend
from se3_math import as_finite_int

_ERRORS = (ValueError, RuntimeError, OSError, EOFError, KeyError, TypeError, subprocess.SubprocessError)
_MODES = {
    "demo": "离线模拟双手和机器人",
    "check": "双端只读预检",
    "preview": "真实 Pika + 模拟机器人",
    "dry-run": "真实双端只读预演",
    "live": "控制 310 真机",
}
_GESTURE_MODES = ("preview", "dry-run", "live")
_GESTURE_HELP = "双爪全闭 2 秒启停"


def demo() -> dict:
    robot = MockRobotBackend()
    with UmiSession(robot, live=True) as session:
        for i, clutch in enumerate((0, 1, 1, 1, 1, 1, 0)):
            stamp = time.time_ns()
            d = max(0, i - 2)
            hand = {
                "frame": "demo",
                "pose_ns": stamp,
                "grip_ns": stamp,
                "quat": [0.0, 0.0, 0.0, 1.0],
                "opening_m": 0.072 - d * 0.003,
            }
            hands = {
                "left": dict(hand, pos=[0.004 * d, 0.2, 0.0]),
                "right": dict(hand, pos=[0.0, -0.2 + 0.002 * d, 0.0]),
            }
            if i == 6:
                count = len(robot.published_eef_commands)
            tick = session.tick(hands, clutch=clutch, permit=lambda held=clutch: bool(held))
            time.sleep(PERIOD_S)
        output = feedback(session, tick)
        return {
            "mode": "demo",
            "mock_eef": len(robot.published_eef_commands),
            "mock_gripper": len(robot.published_gripper_commands),
            "after_release": len(robot.published_eef_commands) - count,
            "left_wrist_mm": output["left"]["xyz_mm"],
            "right_wrist_mm": output["right"]["xyz_mm"],
        }


def check_devices(host: str, *, output_fn=print) -> int:
    result = {}
    try:
        with (
            open_pika_hand_stream(max_open_m=build_gripper_mapper().pika.max_open_m) as sample,
            UmiSession(MockRobotBackend(read_only=True)) as session,
        ):
            peak = 0.0
            for i in range(40):
                hands = sample(5.0 if not i else 0.15)
                start = time.monotonic()
                now = time.time_ns()
                tick = session.tick(hands, clutch=0, sampled_ns=now)
                oldest = min(sensor_stamps(hands).values())
                peak = max(peak, (now - oldest) / 1e6)
                time.sleep(max(0.0, PERIOD_S - (time.monotonic() - start)))
            result["umi"] = {
                "samples": i + 1,
                "peak_age_ms": round(peak, 1),
                "steady": tick.ready,
                "gap_mm": {s: round(hands[s]["opening_m"] * 1000, 1) for s in VALID_ARM_SIDES},
            }
            if not tick.ready:
                result["umi"]["error"] = "定位不稳，保持双手静止并检查基站"
    except _ERRORS as exc:
        result["umi"] = {"error": str(exc)}
    try:
        with open_umi_agent(host, mode="probe") as (rx, _):
            probe = read_packet(rx, 10.0)
            if probe.get("type") != "probe" or probe.get("has_publishers") is not False:
                raise RuntimeError("Unexpected robot probe response")
            result["robot"] = probe
    except _ERRORS as exc:
        result["robot"] = {"issues": [str(exc)]}
    result["ready"] = "error" not in result["umi"] and result["robot"].get("issues") == []
    output_fn(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result["ready"] else 2


class OperatorLink:
    def __init__(
        self, panel: OperatorPanel, *, live: bool, sample: Callable[[float], dict],
        gesture: FullCloseGesture | None = None,
    ):
        self.panel, self.live, self.sample = panel, live, sample
        self.gesture = gesture
        self.seq = self._active = self._blocked = self._pending = 0

    def read_input(self, last: dict) -> tuple[dict, int]:
        hands = self.sample(0.12)
        if self.gesture is not None:
            self.gesture.update(hands, ready=last.get("ready") is True)
        if last:
            self.panel.show(last, hands)
        held = self.panel.poll()
        if not held or held != self._active:
            self._active = 0
        if held and held != self._blocked and not self._active:
            if last.get("ready") is True:
                self._active = held
            else:
                self._blocked = held
        return hands, self._active

    def exchange(self, rx: int, tx: int) -> None:
        request = read_packet(rx, 10.0 if not self.seq else 0.4)
        if request.get("type") == "probe":
            raise RuntimeError(" | ".join(request["issues"]) or "Unexpected probe")
        seq = as_finite_int(request["seq"], "seq", min_val=1)
        if request["type"] == "permit":
            if not self.live or not self._pending or seq != self.seq:
                raise ValueError("Unexpected UMI permit request")
            still_held = self.panel.poll() == self._pending
            write_packet(tx, {"seq": seq, "clutch": self._pending if still_held else 0})
            self._pending = 0
            return
        if request["type"] != "sample" or request["live"] is not self.live or seq != self.seq + 1:
            raise ValueError("Invalid UMI session mode or sequence")
        if not self.live and request["last"].get("published"):
            raise RuntimeError("Unexpected publication in read-only mode")
        hands, clutch = self.read_input(request["last"])
        self.seq, self._pending = seq, clutch
        write_packet(tx, {"seq": seq, "clutch": clutch, "sampled_ns": time.time_ns(), "hands": hands})


def run_panel(host: str, mode: str, *, gesture: bool = False) -> None:
    if gesture and mode not in _GESTURE_MODES:
        raise ValueError(f"{mode} 不支持手势启停")
    pika = build_gripper_mapper().pika
    switch = FullCloseGesture(pika.min_open_m) if gesture else None
    panel = OperatorPanel(mode, gesture=switch)
    try:
        with open_pika_hand_stream(max_open_m=pika.max_open_m, min_open_m=pika.min_open_m if gesture else None) as sample:
            sample(5.0)
            link = OperatorLink(panel, live=mode == "live", sample=sample, gesture=switch)
            if mode == "preview":
                last = {}
                with UmiSession(MockRobotBackend(), live=True) as session:
                    while True:
                        start = time.monotonic()
                        hands, clutch = link.read_input(last)
                        oldest = min(sensor_stamps(hands).values())
                        tick = session.tick(
                            hands,
                            clutch=clutch,
                            permit=lambda clutch=clutch, oldest=oldest: (
                                panel.poll() == clutch and time.time_ns() - oldest <= MAX_INPUT_AGE_NS
                            ),
                        )
                        last = feedback(session, tick)
                        last["age_ms"] = round((time.time_ns() - oldest) / 1e6, 1)
                        time.sleep(max(0.0, PERIOD_S - (time.monotonic() - start)))
            with open_umi_agent(host, mode=mode) as (rx, tx):
                while True:
                    link.exchange(rx, tx)
    finally:
        panel.close()


def run_interactive_session(*, input_fn=input, output_fn=print) -> int:
    output_fn("Pika UMI 双手遥操 AutoLife 310")
    entries = [(mode, False) for mode in _MODES] + [(mode, True) for mode in _GESTURE_MODES]
    choices = {str(i): entry for i, entry in enumerate(entries, 1)}
    for number, (mode, gesture) in choices.items():
        suffix = ""
        if mode in _GESTURE_MODES:
            suffix = f" · {_GESTURE_HELP}" if gesture else " · 按住空格跟随"
        output_fn(f"  {number}) {mode}  {_MODES[mode]}{suffix}")
    output_fn("手势模式下，停发前的 2 秒仍会跟随、夹紧。按空格可直接停发。")
    try:
        while True:
            answer = input_fn("选择编号或模式名（0 / q 返回）> ").strip().lower()
            if answer in ("q", "0"):
                return 0
            mode, gesture = choices.get(answer, (answer, False))
            if mode in _MODES:
                break
            output_fn("输入无效，请选择上面的编号或模式名。")
        argv = ["--mode", mode]
        if gesture:
            argv.append("--gesture")
        if mode in ("check", "dry-run", "live"):
            host = input_fn(f"310 用户名@地址 [{DEFAULT_ROBOT_HOST}]（0 / q 返回）> ").strip()
            if host.lower() in ("q", "0"):
                return 0
            if host:
                argv.append(f"--host={host}")
    except (EOFError, KeyboardInterrupt):
        return 0
    return main(argv, input_fn=input_fn, output_fn=output_fn)


def main(argv: list[str] | None = None, *, input_fn=input, output_fn=print) -> int:
    parser = argparse.ArgumentParser(description="Pika UMI 双手遥操 AutoLife 310", allow_abbrev=False)
    parser.add_argument(
        "--mode",
        choices=tuple(_MODES),
        default="demo",
        help="，".join(f"{mode} {label}" for mode, label in _MODES.items()),
    )
    parser.add_argument("--host", default=DEFAULT_ROBOT_HOST, help="310 SSH 用户名@地址")
    parser.add_argument(
        "--gesture", action="store_true",
        help=f"{_GESTURE_HELP}（{' / '.join(_GESTURE_MODES)}），停发前仍可能夹紧。默认按住空格跟随",
    )
    args = parser.parse_args(argv)
    if args.gesture and args.mode not in _GESTURE_MODES:
        parser.error(f"--gesture 仅支持 {' / '.join(_GESTURE_MODES)}")
    try:
        if args.mode == "demo":
            output_fn(json.dumps(demo(), ensure_ascii=False))
        elif args.mode == "check":
            return check_devices(args.host, output_fn=output_fn)
        elif args.gesture:
            run_panel(args.host, args.mode, gesture=True)
        else:
            run_panel(args.host, args.mode)
    except KeyboardInterrupt:
        print("已停止发送，未复位或自动松爪。", file=sys.stderr)
    except _ERRORS as exc:
        print(f"UMI 已停止，检查设备后重新启动。{exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
