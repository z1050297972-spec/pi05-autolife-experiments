"""Offline Pika template and start-of-episode checks."""

from math import radians

import pytest

from data_pipeline.capture_gate import PoseGate
from se3_math import rotmat_to_quat_xyzw, rpy_to_rotmat

LIMITS = {
    "hand_mm": 15,
    "hand_deg": 5,
    "opening_mm": 5,
    "head_warn_mm": 30,
    "head_warn_deg": 8,
    "head_stop_mm": 60,
    "head_stop_deg": 15,
    "hold_s": 0.5,
}


def sample(t, *, left=0, right=0, head=0, yaw=0, head_yaw=0, gap=0):
    def pose(mm, deg):
        q = rotmat_to_quat_xyzw(rpy_to_rotmat(0, 0, radians(deg)))
        return {
            "pos": [mm / 1000, 0, 0],
            "quat_xyzw": q.tolist(),
            "stamp": t,
            "frame_id": "base_link",
        }

    return {
        "poses": {
            "left": pose(left, yaw),
            "right": pose(right, 0),
            "head": pose(head, head_yaw),
        },
        "grippers": {
            side: {"distance": 0.08 + gap / 1000, "stamp": t}
            for side in ("left", "right")
        },
    }


def observe(gate, t, **changes):
    packet = dict(**sample(t, **changes), mono_s=t, ts_s=t)
    return gate.observe(packet)


def test_wait_is_explicit_cancellable_and_requires_a_new_complete_window():
    g = PoseGate(LIMITS, sample(0))
    for t in (0, 10, 20):
        assert not observe(g, t)["ready"]
    g.trigger()
    for i in range(10):
        assert not observe(g, i / 20)["ready"]
    g.cancel()
    assert not observe(g, 0.5)["ready"]
    g.trigger()
    assert not observe(g, 1000, left=50)["ready"]
    for i in range(10):
        assert not observe(g, 1001 + i / 20)["ready"]
    assert observe(g, 1001.5)["ready"]


@pytest.mark.parametrize(
    "changes,role",
    [
        ({"left": 15.1}, "left"),
        ({"right": -16}, "right"),
        ({"gap": -6}, "left"),
        ({"yaw": 5.1}, "left"),
        ({"head": 61}, "head"),
        ({"head_yaw": 15.1}, "head"),
    ],
)
def test_each_block_resets_hold(changes, role):
    g = PoseGate(LIMITS, sample(0))
    g.trigger()
    for i in range(10):
        observe(g, i / 20)
    r = observe(g, 0.5, **changes)
    assert not r["ready"] and r["errors"][role]["level"] == "stop"
    assert observe(g, 0.55)["elapsed"] == 0


def test_yaw_wrap_and_head_warning_do_not_move_hand_target():
    target = sample(0, yaw=179)
    g = PoseGate(LIMITS, target)
    g.trigger()
    for i in range(11):
        r = observe(g, i / 20, left=15, head=60, yaw=-179, gap=5)
    assert r["ready"] and r["errors"]["head"]["level"] == "warn"
    assert r["errors"]["left"]["rpy"][2] == pytest.approx(2)
    assert target == sample(0, yaw=179)


@pytest.mark.parametrize(
    "cause", ["gap", "frozen", "missing", "skew", "invalid", "late"]
)
def test_dropouts_break_continuity_but_do_not_disarm(cause):
    g = PoseGate(LIMITS, sample(0))
    g.trigger()
    for i in range(10):
        observe(g, i / 20)
    packet = dict(**sample(0.5), mono_s=0.5, ts_s=0.5)
    if cause == "gap":
        packet["mono_s"] = 2.0
    elif cause == "frozen":
        packet["poses"]["right"]["stamp"] = 0.45
    elif cause == "missing":
        del packet["grippers"]["left"]
    elif cause == "skew":
        packet["poses"]["head"]["stamp"] -= 0.09
    elif cause == "invalid":
        packet["poses"]["head"]["pos"][1] = float("nan")
    else:
        packet["ts_s"] = 1
    assert not g.observe(packet)["ready"]
    assert g.waiting
    assert observe(g, 3)["elapsed"] == 0
    for i in range(1, 11):
        r = observe(g, 3 + i / 20)
    assert r["ready"]


def test_teach_picks_real_frame_with_corresponding_images_and_resets_on_motion():
    g = PoseGate(LIMITS)
    g.trigger()
    for i in range(10):
        assert not observe(g, i / 20)["ready"]
    for i in range(21):
        t = 0.5 + i / 20
        r = g.observe(
            dict(**sample(t, left=40 + i % 3), mono_s=t, ts_s=t), images={"index": i}
        )
        assert r["ready"] == (i == 20)
    chosen, images = g.representative()
    idx = images["index"]
    assert chosen == sample(0.5 + idx / 20, left=40 + idx % 3)
    assert chosen["poses"]["left"]["pos"][0] == 0.041


def test_stale_sample_does_not_count_towards_recovery():
    g = PoseGate(LIMITS, sample(0))
    g.trigger()
    for i in range(4):
        observe(g, i / 20)
    packet = dict(**sample(0.2), mono_s=0.2, ts_s=0.2)
    packet["poses"]["left"]["stamp"] = 0.15
    assert not g.observe(packet)["ready"]
    for i in range(5, 15):
        assert not observe(g, i / 20)["ready"]
    assert observe(g, 0.75)["ready"]


def test_teaching_requires_the_same_frame_for_the_whole_window():
    g = PoseGate(LIMITS)
    g.trigger()
    for i in range(11):
        observe(g, i / 20)
    for i in range(11, 32):
        t = i / 20
        packet = dict(**sample(t), mono_s=t, ts_s=t)
        for pose in packet["poses"].values():
            pose["frame_id"] = "new_station"
        assert g.observe(packet)["ready"] == (i == 31)


@pytest.mark.parametrize("role,amplitude", [("head", 55), ("head", 21), ("right", 12)])
def test_teaching_checks_whole_motion_during_window(role, amplitude):
    gate = PoseGate(LIMITS)
    gate.trigger()
    observe(gate, 0)
    for i in range(1, 21):
        offset = amplitude if i <= 10 else -amplitude
        status = observe(gate, i / 20, **{role: offset})
        assert not status["ready"]
    for i in range(21, 42):
        status = observe(gate, i / 20, **{role: -amplitude})
        if status["ready"]:
            break
    assert status["ready"]
