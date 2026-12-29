"""C2 RTC interoperability, validated at the wire and authenticated HTTP endpoints."""

import numpy as np
import pytest

from inference.shared.protocol import (
    CAMERA_NAMES,
    InferRequest,
    ProtocolError,
    decode_infer_request,
    encode_infer_request,
    unpack_envelope_header,
)


def _request(**kwargs) -> InferRequest:
    return InferRequest(
        request_id="rtc-test", frame_seq=5, client_ts_ns=42,
        image_encoding="raw_rgb224", task="lift",
        state=np.zeros(20, dtype=np.float32),
        images={name: np.zeros((224, 224, 3), dtype=np.uint8) for name in CAMERA_NAMES},
        **kwargs,
    )


@pytest.mark.parametrize(("steps", "delay"), [(1, 0), (50, 50)])
def test_rtc_round_trip_preserves_local_actions_and_sync_payload(steps, delay):
    sync = encode_infer_request(_request())
    header, _, _ = unpack_envelope_header(sync)
    assert not any(name.startswith("rtc_") for name in header)
    old = decode_infer_request(sync)
    assert old.rtc_prefix is None and old.rtc_delay == 0

    actions = np.linspace(-0.1, 0.1, steps * 20, dtype=np.float32).reshape(steps, 20)
    wire = encode_infer_request(_request(rtc_prefix=actions, rtc_delay=delay))
    assert wire.endswith(actions.astype("<f4").tobytes())
    assert len(wire) <= len(sync) + actions.nbytes + 100
    decoded = decode_infer_request(wire)
    assert decoded.rtc_delay == delay
    assert decoded.rtc_prefix.dtype == np.float32
    np.testing.assert_array_equal(decoded.rtc_prefix, actions)


@pytest.mark.parametrize("prefix", [
    np.zeros(shape, np.float32) for shape in ((0, 20), (51, 20), (2, 19), (20,), (1, 1, 20))
] + [
    np.zeros((1, 20), np.float64), np.ones((1, 20), bool), [[1.0] * 20],
    np.ma.zeros((1, 20), dtype=np.float32), np.full((1, 20), np.inf, np.float32),
])
def test_reject_invalid_rtc_actions_before_encoding(prefix):
    with pytest.raises(ProtocolError):
        encode_infer_request(_request(rtc_prefix=prefix))


@pytest.mark.parametrize("delay", [-1, 2, True, 0.0, "1", None])
def test_reject_invalid_rtc_delay_before_encoding(delay):
    with pytest.raises(ProtocolError):
        encode_infer_request(_request(rtc_prefix=np.zeros((1, 20), np.float32), rtc_delay=delay))


def test_sync_request_rejects_nonzero_delay():
    with pytest.raises(ProtocolError):
        encode_infer_request(_request(rtc_delay=1))
