"""C2 RTC interoperability, validated at the wire and authenticated HTTP endpoints."""

import asyncio
import json
from types import SimpleNamespace

import numpy as np
import pytest
from aiohttp import test_utils

from inference.shared.protocol import (
    CAMERA_NAMES,
    HealthResponse,
    InferRequest,
    InferResponse,
    ProtocolError,
    decode_infer_request,
    decode_infer_response,
    encode_infer_request,
    encode_infer_response,
    make_auth_headers,
    pack_envelope_prefix,
    unpack_envelope_header,
)
from inference.workstation.http_app import InferenceServerApp
from inference.workstation.mock_engine import MockPI05Engine
from policy_contract import CANONICAL_TABLE_STATE_FORMAT, EXPECTED_ACTION_SEMANTICS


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


@pytest.mark.parametrize(("fields", "tail"), [
    ({"rtc_prefix_steps": 1}, bytes(80)),
    ({"rtc_prefix_steps": True, "rtc_delay": 0}, bytes(80)),
    ({"rtc_prefix_steps": 51, "rtc_delay": 0}, bytes(51 * 80)),
    ({"rtc_prefix_steps": 0, "rtc_delay": 0}, b""),
    ({"rtc_prefix_steps": 1, "rtc_delay": False}, bytes(80)),
    ({"rtc_prefix_steps": 1, "rtc_delay": 2}, bytes(80)),
    ({"rtc_prefix_steps": 1, "rtc_delay": 0}, bytes(79)),
    ({"rtc_prefix_steps": 1, "rtc_delay": 0}, bytes(81)),
    ({"rtc_prefix_steps": 1, "rtc_delay": 1}, np.full(20, np.nan, dtype="<f4").tobytes()),
    ({"rtc_delay": 1}, b""),
    ({"rtc_prefix": [[1] * 20], "rtc_delay": 0}, b""),
    ({}, bytes(80)),
])
def test_decoder_rejects_malformed_rtc_envelope(fields, tail):
    header, view, offset = unpack_envelope_header(encode_infer_request(_request()))
    raw = json.dumps(header | fields).encode()
    wire = pack_envelope_prefix(len(raw)) + raw + bytes(view[offset:]) + tail
    with pytest.raises(ProtocolError):
        decode_infer_request(wire)


def test_rtc_flags_are_strict_and_default_off_for_old_servers():
    shared = dict(model_id="cpu", has_norm_stats=True, action_semantics="canonical_e_star_20d", server_ts_ns=1)
    response = InferResponse(
        request_id="rtc-test", frame_seq=5, chunk=np.zeros((50, 20), np.float32),
        infer_ms=0.5, decode_ms=0.1, rtc_applied=True, **shared,
    )
    health = HealthResponse(
        status="ok", ready=True, busy=False, checkpoint="local", device="cpu", dtype="float32",
        chunk_size=50, action_dim=20, expected_state_dim=20, warmup_done=True, requests_served=1,
        rtc_enabled=True, **shared,
    )
    payload = json.loads(encode_infer_response(response))
    metadata = health.to_dict()
    assert decode_infer_response(payload).rtc_applied is True
    assert HealthResponse.from_dict(metadata).rtc_enabled is True
    del payload["rtc_applied"], metadata["rtc_enabled"]
    assert decode_infer_response(payload).rtc_applied is False
    assert HealthResponse.from_dict(metadata).rtc_enabled is False
    for invalid in (1, 0, None, "true", np.bool_(True)):
        with pytest.raises(ProtocolError, match="rtc_applied"):
            decode_infer_response(payload | {"rtc_applied": invalid})
        with pytest.raises(ProtocolError, match="rtc_enabled"):
            HealthResponse.from_dict(metadata | {"rtc_enabled": invalid})
        response.rtc_applied = health.rtc_enabled = invalid
        with pytest.raises(ProtocolError, match="rtc_applied"):
            encode_infer_response(response)
        with pytest.raises(ProtocolError, match="rtc_enabled"):
            health.to_dict()


@pytest.mark.parametrize("kind", ["health", "infer"])
def test_generation_id_preserves_strings_and_legacy_null_without_type_coercion(kind):
    shared = dict(model_id="local", server_ts_ns=1, has_norm_stats=True, action_semantics=EXPECTED_ACTION_SEMANTICS)
    if kind == "health":
        obj = HealthResponse(
            status="ok", ready=True, busy=False, checkpoint="local", device="cpu", dtype="float32",
            chunk_size=2, action_dim=20, expected_state_dim=20, warmup_done=True, requests_served=0,
            rtc_enabled=True, **shared,
        )
        decode = HealthResponse.from_dict
    else:
        obj = InferResponse(
            request_id="rtc", frame_seq=1, chunk=np.zeros((2, 20), np.float32), infer_ms=1.0, decode_ms=0.1,
            rtc_applied=True, **shared,
        )
        decode = decode_infer_response

    payload = obj.to_dict()
    assert "server_generation_id" not in payload
    assert decode(payload).server_generation_id is None
    assert decode(payload | {"server_generation_id": None}).server_generation_id is None
    obj.server_generation_id = "False"
    assert decode(obj.to_dict()).server_generation_id == "False"
    for invalid in (False, 1, 0.5, [], {}, "", "  "):
        with pytest.raises(ProtocolError, match="server_generation_id"):
            decode(payload | {"server_generation_id": invalid})
        obj.server_generation_id = invalid
        with pytest.raises(ProtocolError, match="server_generation_id"):
            obj.to_dict()


_AUTH = make_auth_headers("rtc-token")


def _client(engine):
    app = InferenceServerApp(engine, token="rtc-token").build_app()
    return test_utils.TestClient(test_utils.TestServer(app))


class _RtcEngine(MockPI05Engine):
    def __init__(self):
        super().__init__(
            action_semantics=EXPECTED_ACTION_SEMANTICS, action_dim=20, has_norm_stats=True,
            expected_state_dim=20, expected_state_format=CANONICAL_TABLE_STATE_FORMAT,
        )
        self.rtc_enabled = True

    def infer(self, req):
        if req.rtc_prefix is None:
            return super().infer(req)
        chunk = np.zeros((self.chunk_size, self.action_dim), np.float32)
        chunk[:req.rtc_delay] = req.rtc_prefix[:req.rtc_delay]
        return SimpleNamespace(
            chunk=chunk, preprocess_ms=0.1, infer_ms=1.5, postprocess_ms=0.2, rtc_applied=True,
        )


def test_http_forwards_rtc_prefix_and_delay_and_supports_sync():
    async def exercise():
        async with _client(_RtcEngine()) as client:
            meta = await client.get("/health", headers=_AUTH)
            assert HealthResponse.from_dict(await meta.json()).rtc_enabled is True
            actions = np.ones((3, 20), np.float32)
            wire = encode_infer_request(_request(rtc_prefix=actions, rtc_delay=2))
            assert (await client.post("/infer", data=wire)).status == 401
            reply = await client.post("/infer", data=wire, headers=_AUTH)
            assert reply.status == 200
            prediction = decode_infer_response(await reply.read())
            assert prediction.rtc_applied is True
            np.testing.assert_array_equal(prediction.chunk[:2], actions[:2])
            np.testing.assert_array_equal(prediction.chunk[2], np.zeros(20))

            sync = await client.post("/infer", data=encode_infer_request(_request()), headers=_AUTH)
            assert sync.status == 200
            assert decode_infer_response(await sync.read()).rtc_applied is False

    asyncio.run(exercise())


@pytest.mark.parametrize("override", [
    {"rtc_enabled": False},
    {"action_semantics": "delta_eef_7d"},
    {"action_dim": 32},
    {"expected_state_dim": 32},
    {"expected_state_format": None},
    {"has_norm_stats": False},
    {"chunk_size": 1},
])
def test_http_rejects_rtc_for_disabled_or_incompatible_engines(override):
    async def exercise():
        engine = _RtcEngine()
        for name, value in override.items():
            setattr(engine, name, value)
        async with _client(engine) as client:
            wire = encode_infer_request(_request(rtc_prefix=np.ones((2, 20), np.float32)))
            reply = await client.post("/infer", data=wire, headers=_AUTH)
            assert reply.status == 400
            assert (await reply.json())["code"] == "invalid_request"
            assert (await (await client.get("/health", headers=_AUTH)).json())["requests_served"] == 0

    asyncio.run(exercise())


def test_mock_http_defaults_to_sync_only():
    async def exercise():
        async with _client(MockPI05Engine()) as client:
            meta = await client.get("/health", headers=_AUTH)
            assert (await meta.json())["rtc_enabled"] is False
            wire = encode_infer_request(_request(rtc_prefix=np.ones((1, 20), np.float32)))
            assert (await client.post("/infer", data=wire, headers=_AUTH)).status == 400

    asyncio.run(exercise())


@pytest.mark.parametrize("ack", [None, False, 1, "true"])
def test_http_rejects_missing_or_invalid_rtc_acknowledgement(ack):
    class IgnoringEngine(_RtcEngine):
        def infer(self, req):
            out = super().infer(req)
            if ack is None:
                del out.rtc_applied
            else:
                out.rtc_applied = ack
            return out

    async def exercise():
        async with _client(IgnoringEngine()) as client:
            wire = encode_infer_request(_request(rtc_prefix=np.ones((2, 20), np.float32)))
            reply = await client.post("/infer", data=wire, headers=_AUTH)
            assert reply.status == 500
            assert (await reply.json())["code"] == "inference_error"
            meta = await client.get("/health", headers=_AUTH)
            assert (await meta.json())["requests_served"] == 0

    asyncio.run(exercise())
