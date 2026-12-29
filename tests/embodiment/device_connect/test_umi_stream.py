import os
import sys

import pytest

from device_connect.pika_ros2_capture import unpack_pika_sample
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
