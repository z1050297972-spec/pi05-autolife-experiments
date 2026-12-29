"""310 机载 UMI 安全执行入口。"""

from __future__ import annotations

import argparse
import importlib.util
import json
import socket
import sys
import time
from collections import defaultdict, deque
from collections.abc import Callable
from functools import partial
from pathlib import Path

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

from device_connect.autolife_ros2_protocol import teleop_monitor_topics
from device_connect.umi_stream import read_packet, write_packet
from embodiment_specs import VALID_ARM_SIDES
from gripper_mapping import build_gripper_mapper
from robot_posture import load_posture_config
from robot_posture.umi_teleop.session import (
    MAX_INPUT_AGE_NS,
    UmiSession,
    UmiTick,
    sensor_stamps,
)
from robot_safety import Ros2RobotBackend
from se3_math import as_finite_float, as_finite_int

PERIOD_S = 0.05


class FactoryInterlock:
    def __init__(self):
        self._status = None
        self._pending: dict[str, deque[str]] = defaultdict(lambda: deque(maxlen=10))
        self._conflict: str | None = None

    def update(self, status: dict) -> None:
        self._status = status

    def sending(self, topic: str, data: str) -> None:
        self._pending[topic].append(data)

    def received(self, topic: str, data: str) -> None:
        # 310 的 Jazzy 消息元数据不含发送者 GID，仅按顺序匹配自己尚未收到的原样回显。
        pending = self._pending[topic]
        if not pending or pending.popleft() != data:
            self._conflict = topic

    def reasons(self) -> list[str]:
        issues = []
        if self._conflict:
            issues.append(f"Other controller active: {self._conflict}")
        try:
            msg = self._status
            if not isinstance(msg, dict):
                raise TypeError("Missing robot state")
            if not -0.005 <= time.time() - as_finite_float(msg["timestamp"]) <= 0.2:
                issues.append("Stale robot state")
            if as_finite_int(msg["state"]) != 0:
                issues.append("Factory controller must be ASYNC")
            if as_finite_int(msg["self_collide"]) != 0:
                issues.append("Robot self-collision")
            p = msg["protection"]
            if p["protected"] is not False or p["state"] != "NORMAL":
                issues.append("Robot protection active")
            expected = as_finite_int(p["heartbeat_expected_mask"], min_val=1)
            ready = as_finite_int(p["heartbeat_ready_mask"], min_val=0)
            if (
                p["heartbeat_protection_armed"] is not True
                or ready & expected != expected
                or as_finite_int(p["heartbeat_lost_mask"]) != 0
            ):
                issues.append(f"Motor heartbeat not ready (mask {ready}/{expected})")
        except (KeyError, TypeError, ValueError) as exc:
            issues.append(f"Invalid factory state: {exc}")
        return issues


class UmiBackend(Ros2RobotBackend):
    # 100 Hz 反馈与其他订阅共用执行器，只消费各自最新帧，避免积压错配。
    feedback_depth = 1

    def connect(self) -> None:
        super().connect()
        self.gate = FactoryInterlock()
        state, commands = teleop_monitor_topics(self.node_id)
        self._node.create_subscription(self._str_cls, state, self._state_message, 1)
        for topic in commands:
            self._node.create_subscription(self._str_cls, topic, partial(self._command_message, topic), 10)

    def _state_message(self, msg) -> None:
        try:
            self.gate.update(json.loads(msg.data))
        except ValueError:
            self.gate.update({})

    def _command_message(self, topic, msg) -> None:
        self.gate.received(topic, msg.data)

    def _publish_string(self, publisher, data: str, before_publish: Callable[[], None] | None) -> None:
        issues = self.gate.reasons()
        if issues:
            raise RuntimeError(" | ".join(issues))
        self.gate.sending(publisher.topic_name, data)
        super()._publish_string(publisher, data, before_publish)

    def reasons(self) -> list[str]:
        for _ in range(12):
            self._spin_once(0.0)
        issues = self.gate.reasons()
        state, _ = teleop_monitor_topics(self.node_id)
        if self._node.count_publishers(state) != 1:
            issues.append("Expected one factory state publisher")
        for k in ("eef_move", "gripper_target"):
            if self._node.count_subscribers(self.topics[k]) < 2:
                issues.append(f"Missing factory subscriber for {k}")
        return issues

    def require_clear(self) -> None:
        issues = self.reasons()
        if issues:
            raise RuntimeError(" | ".join(issues))


def motor_windows() -> dict:
    import tomllib

    spec = importlib.util.find_spec("autolife_robot_arm")
    if spec is None or not spec.origin:
        raise RuntimeError("Missing factory arm package")
    with Path(spec.origin).with_name("settings.toml").open("rb") as f:
        settings = tomllib.load(f)["app_settings"]
    return {
        s: (settings[f"{s}_min_gripper_position"], settings[f"{s}_max_gripper_position"])
        for s in VALID_ARM_SIDES
    }


def feedback(session: UmiSession, tick: UmiTick) -> dict:
    obs, step = tick.observation, tick.step
    report = {
        "state": tick.state,
        "ready": tick.ready,
        "clamped": bool(step and step.clamped),
        "published": bool(step and step.published),
    }
    for side in VALID_ARM_SIDES:
        goal = getattr(step, side, None)
        pos, _ = obs.get_arm_pose(side)
        report[side] = {
            "xyz_mm": (pos * 1000).round(1).tolist(),
            "step_mm": (goal.clamped_delta_pos * 1000).round(1).tolist() if goal else [0.0, 0.0, 0.0],
            "turn_deg": round(goal.clamped_rot_deg, 2) if goal else 0.0,
            "gap_mm": round(session.mapper.autolife.gripper_01_to_opening_mm(obs.get_gripper_01(side)), 1),
            "grip": side in tick.gripping,
        }
    return report


def serve(session: UmiSession, *, rx: int, tx: int, check: Callable[[], None]) -> None:
    seq, last = 0, {}
    while True:
        start = time.monotonic_ns()
        seq += 1
        write_packet(tx, {"type": "sample", "seq": seq, "live": session.live, "last": last})
        msg = read_packet(rx, MAX_INPUT_AGE_NS / 1e9)
        if as_finite_int(msg["seq"]) != seq:
            raise ValueError("UMI out-of-order sample")
        hands = msg["hands"]
        clutch = as_finite_int(msg["clutch"], min_val=0)
        now_ns = as_finite_int(msg["sampled_ns"], min_val=1)
        # 两台机器时钟无需对齐。用机载往返耗时保守估计发送时传感器的剩余有效期。
        oldest = min(sensor_stamps(hands).values())
        deadline = start + MAX_INPUT_AGE_NS - max(0, now_ns - oldest)

        def permit(seq=seq, deadline=deadline, clutch=clutch) -> bool:
            write_packet(tx, {"type": "permit", "seq": seq})
            ack = read_packet(rx, (deadline - time.monotonic_ns()) / 1e9)
            if as_finite_int(ack["seq"]) != seq:
                raise ValueError("UMI out-of-order permit")
            if as_finite_int(ack["clutch"], min_val=0) != clutch:
                return False
            if time.monotonic_ns() > deadline:
                raise TimeoutError("UMI motion permit expired")
            return True

        if time.monotonic_ns() > deadline:
            raise TimeoutError("UMI input expired in transit")
        check()
        tick = session.tick(
            hands, clutch=clutch, sampled_ns=now_ns, permit=permit, requested_ns=start, post_permit_check=check
        )
        last = feedback(session, tick)
        last["age_ms"] = round((time.monotonic_ns() - start + max(0, now_ns - oldest)) / 1e6, 1)
        time.sleep(max(0.0, PERIOD_S - (time.monotonic_ns() - start) / 1e9))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="AutoLife 310 UMI agent (SSH stdio)")
    parser.add_argument("--mode", choices=("probe", "dry-run", "live"), default="probe")
    mode = parser.parse_args(argv).mode
    cfg = load_posture_config()
    node_id = cfg.initial_posture_solver.ros2.node_id
    live = mode == "live"
    backend = UmiBackend(
        node_id=node_id,
        node_name="umi_teleop_" + node_id,
        allow_publish=live,
        require_source_timestamps=True,
        obs_max_age_s=0.15,
        max_sync_skew_s=0.06,
        gripper_mapper=build_gripper_mapper(cfg),
    )
    try:
        with socket.socket(socket.AF_UNIX) as lock:
            if live:
                lock.bind("\0umi_teleop_" + node_id)
            backend.connect()
            with UmiSession(backend, cfg, live=live, motor_windows=motor_windows()) as session:
                # 预热订阅并排空历史帧，不能把 ROS 图上空闲的原厂发布者当作控制冲突。
                until = time.monotonic() + 0.6
                obs = backend.read_observation(timeout_s=2.0)
                while time.monotonic() < until:
                    obs = backend.read_observation(timeout_s=0.15)
                issues = backend.reasons()
                try:
                    session.check_pose(obs)
                except ValueError as exc:
                    issues.append(str(exc))
                if mode == "probe" or issues:
                    write_packet(
                        1,
                        {
                            "type": "probe",
                            "node": node_id,
                            "issues": issues,
                            "has_publishers": backend.has_publishers,
                            "feedback": feedback(session, UmiTick("idle", obs)),
                        },
                    )
                    return 2 if issues else 0
                serve(session, rx=0, tx=1, check=backend.require_clear)
        return 0
    finally:
        backend.close()


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (EOFError, BrokenPipeError, KeyboardInterrupt):
        sys.exit(0)
    except (OSError, ValueError, TypeError, KeyError, ImportError, RuntimeError) as exc:
        print(f"UMI stopped: {exc}", file=sys.stderr)
        sys.exit(1)
