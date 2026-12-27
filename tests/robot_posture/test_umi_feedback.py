"""传输替身只投递原厂 JSON，走真实 ROS 后端缓存、许可与安全执行器。"""

import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from robot_posture.umi_teleop import UmiSession
from robot_safety import Ros2RobotBackend


@pytest.mark.parametrize(
    "scenario",
    [
        "cached",
        "only_eef",
        "only_joints",
        "delayed_eef",
        "delayed_joints",
        "early_receive",
        "late_pickup",
        "timeout",
        "cached_then_fresh",
        "fresh",
    ],
)
def test_both_robot_streams_must_be_generated_and_received_after_permit(monkeypatch, scenario):
    root = Path(__file__).resolve().parents[2] / "assets/autolife_310"
    eef = json.loads((root / "live_snapshot_eef.json").read_text())
    joints = json.loads((root / "live_snapshot_joints.json").read_text())
    callbacks, sent = {}, []
    node = SimpleNamespace(
        create_subscription=lambda _, topic, cb, depth: callbacks.update({topic: cb}),
        create_publisher=lambda _, topic, depth: SimpleNamespace(publish=lambda m: sent.append(topic)),
        destroy_node=lambda: None,
    )

    def emit(key, data, stamp):
        callbacks[backend.topics[key]](SimpleNamespace(data=json.dumps(dict(data, timestamp=stamp))))

    def pair(stamp):
        emit("eef_current", eef, stamp)
        emit("joints_status", joints, stamp)

    granted = False
    delivered = False
    previous = None

    def spin(_, timeout_sec):
        nonlocal delivered
        if timeout_sec <= 0:
            return
        if not granted:
            pair(time.time() - 0.04)
        elif delivered and scenario == "cached_then_fresh":
            pair(time.time())
        elif delivered:
            time.sleep(timeout_sec)
        else:
            delivered = True
            now = time.time()
            if scenario == "late_pickup":
                joints["left_gripper_state"]["position"] = [80.0]
            if scenario == "timeout":
                time.sleep(0.13)
                pair(time.time())
            elif scenario in ("delayed_eef", "delayed_joints", "late_pickup", "fresh"):
                emit("eef_current", eef, previous if scenario == "delayed_eef" else now)
                emit("joints_status", joints, previous if scenario == "delayed_joints" else now)
            elif scenario == "only_eef":
                emit("eef_current", eef, now)
            elif scenario == "only_joints":
                emit("joints_status", joints, now)

    def permit():
        nonlocal granted, previous
        previous = time.time() - 0.01
        if scenario == "early_receive":
            pair(time.time() + 0.003)
        elif scenario in ("cached", "only_eef", "only_joints", "cached_then_fresh"):
            pair(previous)
        granted = True
        return True

    monkeypatch.setitem(
        sys.modules, "rclpy", SimpleNamespace(ok=lambda: True, create_node=lambda _: node, spin_once=spin)
    )
    monkeypatch.setitem(sys.modules, "std_msgs.msg", SimpleNamespace(String=SimpleNamespace))
    backend = Ros2RobotBackend(allow_publish=True, auto_connect=True)
    try:
        with UmiSession(backend, live=True) as session:

            def sample(i, clutch):
                t = 1_800_000_000_000_000_000 + i * 50_000_000
                hand = {
                    "frame": "test",
                    "pos": [0.4, 0.2, 0.1],
                    "quat": [0.0, 0.0, 0.0, 1.0],
                    "opening_m": 0.044,
                    "grip_ns": t,
                    "pose_ns": t,
                }
                return session.tick({"left": hand, "right": hand}, clutch=clutch, permit=permit, sampled_ns=t)

            for i in range(12):
                sample(i, 0)
            assert sample(12, 1).state == "anchored"
            if scenario in ("fresh", "cached_then_fresh"):
                assert sample(13, 1).step.published
                assert sent == [backend.topics["eef_move"], backend.topics["gripper_target"]]
            else:
                with pytest.raises(RuntimeError, match="pickup" if scenario == "late_pickup" else "timeout"):
                    sample(13, 1)
                assert not sent
                with pytest.raises(RuntimeError, match="stopped"):
                    sample(14, 1)
    finally:
        backend.close()
