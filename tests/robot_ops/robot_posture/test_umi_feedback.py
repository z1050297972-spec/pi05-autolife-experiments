"""传输替身只投递原厂 JSON，走真实 ROS 后端缓存、许可与安全执行器。"""

import json
import sys
import threading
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
        "moving",
        "excess_lag",
        "expired_at_wrist",
        "expired_at_gripper",
        "watchdog_delay",
    ],
)
def test_both_robot_streams_must_be_generated_and_received_after_permit(monkeypatch, scenario):
    root = Path(__file__).resolve().parents[3] / "assets/autolife_310"
    eef = json.loads((root / "live_snapshot_eef.json").read_text())
    joints = json.loads((root / "live_snapshot_joints.json").read_text())
    callbacks, sent = {}, []
    monotonic_ns = time.monotonic_ns
    delay_ns = 0
    monkeypatch.setattr(time, "monotonic_ns", lambda: monotonic_ns() + delay_ns)
    if scenario == "watchdog_delay":
        start = threading.Thread.start

        def slow_start(thread):
            nonlocal delay_ns
            delay_ns += 70_000_000
            start(thread)

        monkeypatch.setattr(threading.Thread, "start", slow_start)

    def ros_message():
        nonlocal delay_ns
        if scenario == "expired_at_wrist" or (scenario == "expired_at_gripper" and sent):
            delay_ns = 90_000_000
        return SimpleNamespace()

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
        nonlocal delivered, delay_ns
        if timeout_sec <= 0:
            return
        if not granted:
            pair(time.time() - 0.04)
        elif scenario == "watchdog_delay":
            delay_ns += 55_000_000
            pair(time.time())
        elif scenario in ("moving", "excess_lag") or (delivered and scenario == "cached_then_fresh"):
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
            elif scenario in (
                "delayed_eef", "delayed_joints", "late_pickup", "fresh", "expired_at_wrist", "expired_at_gripper"
            ):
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
    monkeypatch.setitem(sys.modules, "std_msgs.msg", SimpleNamespace(String=ros_message))
    backend = Ros2RobotBackend(allow_publish=True, auto_connect=True)
    try:
        with UmiSession(backend, live=True) as session:

            def sample(i, clutch, x=0.4, permit=permit, age_ns=0):
                t = 1_800_000_000_000_000_000 + i * 50_000_000
                hand = {
                    "frame": "test",
                    "pos": [x, 0.2, 0.1],
                    "quat": [0.0, 0.0, 0.0, 1.0],
                    "opening_m": 0.044,
                    "grip_ns": t,
                    "pose_ns": t,
                }
                return session.tick(
                    {"left": hand, "right": hand}, clutch=clutch, permit=permit, sampled_ns=t + age_ns
                )

            for i in range(12):
                sample(i, 0)
            assert sample(12, 1).state == "anchored"
            if scenario in ("fresh", "cached_then_fresh"):
                assert sample(13, 1).step.published
                assert sent == [backend.topics["eef_move"], backend.topics["gripper_target"]]
            elif scenario in ("expired_at_wrist", "expired_at_gripper"):
                with pytest.raises(RuntimeError, match="expired"):
                    sample(13, 1, age_ns=90_000_000)
                assert sent == ([] if scenario == "expired_at_wrist" else [backend.topics["eef_move"]])
            elif scenario in ("moving", "excess_lag"):
                first = sample(13, 1, x=0.435).step
                assert first.published
                pose = eef["left_eef_pose"]
                pose["position"] = first.left.target_pos.tolist()
                time.sleep(0.05)

                def move_during_permit():
                    # 许可前距目标 71 mm，反馈沿上一拍 8 mm 指令方向移动 ±10 mm。
                    scale = 1.25 if scenario == "moving" else -1.25
                    pose["position"] = (first.left.target_pos + scale * first.left.clamped_delta_pos).tolist()
                    return True

                if scenario == "moving":
                    assert sample(14, 1, x=0.479, permit=move_during_permit).step.published
                    assert sent == [backend.topics["eef_move"], backend.topics["gripper_target"]] * 2
                else:
                    with pytest.raises(ValueError, match="left tracking lag too large"):
                        sample(14, 1, x=0.479, permit=move_during_permit)
                    assert sent == [backend.topics["eef_move"], backend.topics["gripper_target"]]
            else:
                with pytest.raises(RuntimeError, match="pickup" if scenario == "late_pickup" else "timeout"):
                    sample(13, 1)
                assert not sent
                with pytest.raises(RuntimeError, match="stopped"):
                    sample(14, 1)
    finally:
        backend.close()
