import os
import sys

import pytest

from device_connect.pika_ros2_capture import open_pika_hand_stream, unpack_pika_sample
from device_connect.umi_stream import open_channel, read_packet, write_packet
from gripper_mapping import DEFAULT_PIKA_MAX_OPEN_M


def test_driver_endstop_must_agree_with_angle_and_distance():
    sample = {
        "left": {"frame": "base_link", "angle": 1.67, "error": True, "distance": 0.09670704},
        "right": {"frame": "base_link", "angle": 0.0, "error": True, "distance": 0.0},
    }
    hands = unpack_pika_sample(sample, max_open_m=DEFAULT_PIKA_MAX_OPEN_M)
    assert hands["left"]["opening_m"] == pytest.approx(0.0967)
    assert hands["right"]["opening_m"] == 0.0
    for updates in ({"angle": 1.1}, {"distance": 0.001}, {"error": "false"}, {"distance": float("nan")}):
        with pytest.raises(ValueError):
            unpack_pika_sample(
                {**sample, "left": {**sample["left"], **updates}}, max_open_m=DEFAULT_PIKA_MAX_OPEN_M
            )


def test_gesture_capture_rejects_a_rewound_grip_even_between_polls(tmp_path, monkeypatch):
    docker = tmp_path / "docker"
    docker.write_text(
        f"#!{sys.executable}\n"
        """
import sys
from types import SimpleNamespace as NS
class Gripper:
    pass
def subscribe(cls, topic, callback, qos):
    if cls is Gripper:
        for ms, closed in ((3000, False), (110, True), (3050, True)):
            data = Gripper()
            data.header = NS(stamp=NS(sec=ms // 1000, nanosec=(ms % 1000) * 1_000_000))
            data.distance, data.angle, data.error = (0., 0., False) if closed else (0.09670704, 1.67, False)
            callback(data)
        raise AssertionError("backdated closure was accepted")
node = NS(create_subscription=subscribe, destroy_node=lambda: None)
sys.modules["rclpy"] = NS(init=lambda **kw: None, create_node=lambda *a, **kw: node, shutdown=lambda: None)
sys.modules["rclpy.qos"] = NS(qos_profile_sensor_data=None)
sys.modules["data_msgs.msg"] = NS(Gripper=Gripper)
sys.modules["geometry_msgs.msg"] = NS(PoseStamped=type("PoseStamped", (), {}))
sys.argv = sys.argv[sys.argv.index("_") + 1:]
exec(sys.argv[0])
"""
    )
    docker.chmod(0o700)
    monkeypatch.setenv("PATH", str(tmp_path))
    monkeypatch.setenv("PIKA_STUDIO_CONFIG_DIR", str(tmp_path))
    with (
        pytest.raises(RuntimeError, match=r"grip_ns 时间戳重复或回退"),
        open_pika_hand_stream(max_open_m=DEFAULT_PIKA_MAX_OPEN_M, min_open_m=0.0) as sample,
    ):
        sample(1.0)


def test_pipe_rejects_extra_frames_partial_timeout_and_eof():
    rx, tx = os.pipe()
    try:
        os.write(tx, b'{"n":1}\n')
        assert read_packet(rx, 0.1) == {"n": 1}
        os.write(tx, b'{"n":2}\n{"n":3}\n')
        with pytest.raises(ValueError):
            read_packet(rx, 0.1)
        os.write(tx, b'{"n":')
        with pytest.raises(TimeoutError):
            read_packet(rx, 0.02)
    finally:
        os.close(tx)
        try:
            with pytest.raises(EOFError):
                read_packet(rx, 0.1)
        finally:
            os.close(rx)


@pytest.mark.parametrize("operation", ["eof", "write", "exit"])
def test_channel_bounds_stderr_and_reports_peer_failure(operation, capfd):
    source = (
        "import os, sys\n"
        "os.close(0)\n"
        "sys.stderr.buffer.write(b'x' * 200000 + b'\\nbridge failed\\n')\n"
        "sys.stderr.flush()\n"
        "sys.exit(7)\n"
    )
    with pytest.raises(RuntimeError, match="bridge failed") as error:
        with open_channel([sys.executable, "-c", source]) as (rx, tx):
            if operation == "eof":
                read_packet(rx, 2.0)
            elif operation == "write":
                assert os.read(rx, 1) == b""
                write_packet(tx, {})
    assert "7" in str(error.value) and len(str(error.value)) < 4096
    assert capfd.readouterr().err == ""
