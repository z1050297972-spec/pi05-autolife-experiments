#!/usr/bin/env python3
"""Focused contract & regression tests for data_filter.py."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from stage_1 import data_filter as mod


def _write_synthetic_episode(
    ep_dir: Path,
    *,
    n_frames: int = 30,
    fps: float = 30.0,
    cam_h_offset_ms: float = 2.0,
    cam_r_offset_ms: float = 8.0,
    drop_ref_idx: int | None = None,
    drop_cam_h_idx: int | None = None,
    drop_cam_r_idx: int | None = None,
    euler_wrap_hand: bool = False,
    head_jump_raw_indices: tuple[int, ...] = (),
    hand_jump_raw_indices: tuple[int, ...] = (),
    high_lead_ms: float = 10.0,
) -> None:
    """Create a minimal synthetic Pika episode directory with controllable anomalies."""
    t0 = 1_700_000_000.0
    dt = 1.0 / fps
    cam_l_ts = [t0 + i * dt for i in range(n_frames) if i != drop_ref_idx]
    cam_h_ts = [t0 + i * dt + cam_h_offset_ms / 1000.0 for i in range(n_frames) if i != drop_cam_h_idx]
    cam_r_ts = [t0 + i * dt + cam_r_offset_ms / 1000.0 for i in range(n_frames) if i != drop_cam_r_idx]

    for ch, stamps in (
        ("camera/color/pikaDepthCamera_h", cam_h_ts),
        ("camera/color/pikaDepthCamera_l", cam_l_ts),
        ("camera/color/pikaDepthCamera_r", cam_r_ts),
    ):
        d = ep_dir / ch
        d.mkdir(parents=True, exist_ok=True)
        for ts in stamps:
            (d / f"{ts:.6f}.jpg").write_bytes(b"")

    n_high = n_frames * 4 + 8
    high_ts = [t0 - high_lead_ms / 1000.0 + i * (dt / 4.0) for i in range(n_high)]
    for ch in ("gripper/encoder/pika_l", "gripper/encoder/pika_r"):
        d = ep_dir / ch
        d.mkdir(parents=True, exist_ok=True)
        for ts in high_ts:
            (d / f"{ts:.6f}.json").write_text('{"angle": 0.5, "distance": 0.05}\n', encoding="utf-8")

    for ch in ("localization/pose/pika_h", "localization/pose/pika_l", "localization/pose/pika_r"):
        d = ep_dir / ch
        d.mkdir(parents=True, exist_ok=True)
        for idx, ts in enumerate(high_ts):
            x = 0.001 * idx
            yaw = 0.0
            if euler_wrap_hand and ch == "localization/pose/pika_l":
                angle = math.pi - 0.05 + 0.01 * (idx - n_high // 2 + 5)
                yaw = (angle + math.pi) % (2.0 * math.pi) - math.pi
            if ch == "localization/pose/pika_h":
                x += 0.015 * sum(1 for j in head_jump_raw_indices if idx > j)
            if ch == "localization/pose/pika_l":
                x += 0.015 * sum(1 for j in hand_jump_raw_indices if idx > j)
            payload = {"x": x, "y": 0.0, "z": 0.5, "roll": 0.0, "pitch": 0.0, "yaw": yaw}
            (d / f"{ts:.6f}.json").write_text(json.dumps(payload), encoding="utf-8")


def test_nearest_tie_picks_earlier() -> None:
    ref = np.array([5_000_000], dtype=np.int64)
    target = np.array([0, 10_000_000], dtype=np.int64)
    assert mod.nearest_indices(ref, target).tolist() == [0]


def test_exact_cadence_40ms_boundary_at_30hz_20pct(tmp_path: Path) -> None:
    # Regression for re-check P1 #2: exactly 40.000 ms at 30 Hz with 20% tolerance must PASS (40ms <= 1.2/30s).
    min_ns, max_ns = mod.cadence_bounds_ns(30.0, 0.20)
    assert max_ns == 40_000_000
    assert min_ns == 26_666_667

    base_ns = mod.parse_timestamp_ns("1797558300.000000")
    n_frames = 90
    stamps = [base_ns + i * 40_000_000 for i in range(n_frames)]
    for ch in ("camera/color/pikaDepthCamera_h", "camera/color/pikaDepthCamera_l", "camera/color/pikaDepthCamera_r"):
        d = tmp_path / ch
        d.mkdir(parents=True)
        for ns in stamps:
            (d / f"{ns // 1_000_000_000}.{ns % 1_000_000_000 // 1000:06d}.jpg").write_bytes(b"")
    for ch in ("gripper/encoder/pika_l", "gripper/encoder/pika_r"):
        d = tmp_path / ch
        d.mkdir(parents=True)
        for ns in stamps:
            (d / f"{ns // 1_000_000_000}.{ns % 1_000_000_000 // 1000:06d}.json").write_text('{"angle":0.5,"distance":0.05}\n')
    for ch in ("localization/pose/pika_h", "localization/pose/pika_l", "localization/pose/pika_r"):
        d = tmp_path / ch
        d.mkdir(parents=True)
        for ns in stamps:
            (d / f"{ns // 1_000_000_000}.{ns % 1_000_000_000 // 1000:06d}.json").write_text(
                '{"x":0.0,"y":0.0,"z":0.5,"roll":0.0,"pitch":0.0,"yaw":0.0}\n'
            )

    plan = mod.align_and_filter_episode(tmp_path, mod.FilterConfig(target_fps=30.0, max_interval_error_ratio=0.20))
    assert plan.interval_breaks == []
    assert plan.kept_frames == 90
    assert plan.verdict == "PASS"


def test_exact_boundary_timestamp_precision_and_duplicate_rejection(tmp_path: Path) -> None:
    ep_boundary = tmp_path / "ep_boundary"
    base_ns = mod.parse_timestamp_ns("1797558300.761360")
    dt_ns = 33_333_333
    n_frames = 10
    ref_stamps = [base_ns + i * dt_ns for i in range(n_frames)]
    high_stamps = [base_ns + i * dt_ns + 10_000_000 for i in range(n_frames)]
    for ch in ("camera/color/pikaDepthCamera_h", "camera/color/pikaDepthCamera_l", "camera/color/pikaDepthCamera_r"):
        d = ep_boundary / ch
        d.mkdir(parents=True)
        for ns in ref_stamps:
            (d / f"{ns // 1_000_000_000}.{ns % 1_000_000_000 // 1000:06d}.jpg").write_bytes(b"")
    for ch in ("gripper/encoder/pika_l", "gripper/encoder/pika_r"):
        d = ep_boundary / ch
        d.mkdir(parents=True)
        for ns in high_stamps:
            (d / f"{ns // 1_000_000_000}.{ns % 1_000_000_000 // 1000:06d}.json").write_text('{"angle":0.5,"distance":0.05}\n')
    for ch in ("localization/pose/pika_h", "localization/pose/pika_l", "localization/pose/pika_r"):
        d = ep_boundary / ch
        d.mkdir(parents=True)
        for ns in high_stamps:
            (d / f"{ns // 1_000_000_000}.{ns % 1_000_000_000 // 1000:06d}.json").write_text(
                '{"x":0.0,"y":0.0,"z":0.5,"roll":0.0,"pitch":0.0,"yaw":0.0}\n'
            )
    plan = mod.align_and_filter_episode(
        ep_boundary, mod.FilterConfig(max_highrate_sync_delta_ms=10.0, min_segment_frames=5, num_groups=2)
    )
    assert plan.sync_bad_frames == []
    assert plan.kept_frames == n_frames

    dup_dir = tmp_path / "dup_ep"
    d = dup_dir / "camera/color/pikaDepthCamera_l"
    d.mkdir(parents=True)
    (d / "1797558300.100000.jpg").write_bytes(b"")
    (d / "1797558300.100000.png").write_bytes(b"")
    with pytest.raises(ValueError, match="Duplicate numeric timestamp"):
        mod.load_raw_channel(dup_dir, "camera/color/pikaDepthCamera_l")


def test_overlapping_camera_conflicts_dp_drops_only_shared_frame() -> None:
    # Regression for re-check P1 #1: cam_h conflicts on [89, 90] and cam_r conflicts on [90, 91].
    # Globally optimal DP drops ONLY frame 90 (keeping both 89 and 91 -> preserving a 90-frame segment!).
    n = 180
    m_h = np.arange(n, dtype=np.int64)
    m_h[90] = 89  # shares raw frame 89 across [89, 90]
    m_r = np.arange(n, dtype=np.int64)
    m_r[91] = 90  # shares raw frame 90 across [90, 91]
    # Even if frame 90 has lower individual cost than 89 and 91, dropping only 90 keeps 179 vs 178 frames!
    costs = np.full(n, 15_000_000, dtype=np.int64)
    costs[90] = 10_000_000
    sync_bad = np.zeros(n, dtype=bool)

    dup_bad, dup_counts = mod.resolve_duplicate_camera_matches({"cam_h": m_h, "cam_r": m_r}, costs, sync_bad)
    assert np.where(dup_bad)[0].tolist() == [90]
    assert dup_counts == {"cam_h": 1, "cam_r": 1}

    # Verify segments: [0, 90) has length 90 -> PASS (not REJECT!)
    ref_ns = np.arange(n, dtype=np.int64) * 33_333_333
    kept, short = mod.build_continuous_segments(ref_ns, dup_bad, set(), min_segment_frames=90)
    assert [(s.start, s.end, s.length) for s in kept] == [(0, 90, 90)]
    assert [(s.start, s.end, s.length) for s in short] == [(91, 180, 89)]


def test_pure_umi_ignores_millisecond_epoch_overflow_optional_channel(tmp_path: Path) -> None:
    # Regression for re-check P1 #3: millisecond-epoch filenames in an optional dir must raise ValueError (not OverflowError)
    # and never crash --mode umi.
    _write_synthetic_episode(tmp_path, n_frames=20)
    opt_dir = tmp_path / "imu/9axis/helmet_imu"
    opt_dir.mkdir(parents=True)
    (opt_dir / "1700000000000.0.json").write_text("{}\n", encoding="utf-8")
    (opt_dir / "1700000000010.0.json").write_text("{}\n", encoding="utf-8")

    with pytest.raises(ValueError, match="overflows int64"):
        mod.parse_timestamp_ns("1700000000000.0")

    plan = mod.align_and_filter_episode(tmp_path, mod.FilterConfig(mode="umi", min_segment_frames=5, num_groups=4))
    assert plan.verdict == "PASS"


def test_batch_isolation_on_null_pose_json(tmp_path: Path) -> None:
    # Regression for re-check P1 #4: pose JSON containing top-level null or field null must not abort batch CLI.
    ep0 = tmp_path / "episode0"
    _write_synthetic_episode(ep0, n_frames=10)
    ep1 = tmp_path / "episode1"
    _write_synthetic_episode(ep1, n_frames=10)
    first_pose = sorted((ep1 / "localization/pose/pika_l").iterdir())[0]
    first_pose.write_text("null\n", encoding="utf-8")

    out_json = tmp_path / "batch_plan.json"
    rc = mod.main([str(tmp_path), "--min-segment-frames", "5", "--num-groups", "4", "--output-plan", str(out_json)])
    assert rc == 1
    data = json.loads(out_json.read_text(encoding="utf-8"))
    assert data["summary"]["processed"] == 1
    assert data["summary"]["errors"] == 1
    assert data["errors"][0]["error_type"] == "TypeError"


def test_reject_verdict_preserves_all_independent_reasons(tmp_path: Path) -> None:
    # Regression for re-check P2 #5: REJECT (kept_frames == 0) must still report hand, head, and sync findings.
    _write_synthetic_episode(
        tmp_path,
        n_frames=20,
        drop_cam_r_idx=10,
        head_jump_raw_indices=(20,),
        hand_jump_raw_indices=(30,),
    )
    plan = mod.align_and_filter_episode(tmp_path, mod.FilterConfig(min_segment_frames=50, num_groups=4))
    assert plan.verdict == "REJECT"
    joined = " ".join(plan.verdict_reasons)
    assert "无满足最短长度" in joined
    assert "手部定位器" in joined
    assert "pika_h" in joined
    assert "同步超限帧" in joined


def test_sawtooth_diagnosis_uses_mapped_events_only(tmp_path: Path) -> None:
    # Regression for re-check P2 #6: 2 pre-alignment raw head jumps + 1 mapped jump must NOT trigger 3-jump sawtooth diagnosis.
    _write_synthetic_episode(
        tmp_path,
        n_frames=20,
        high_lead_ms=40.0,
        head_jump_raw_indices=(0, 1, 30),  # 0 and 1 are before ref frame 0; only 30 is mapped!
    )
    plan = mod.align_and_filter_episode(tmp_path, mod.FilterConfig(min_segment_frames=5, num_groups=4))
    head_rep = next(r for r in plan.pose_reports if r.channel == "localization/pose/pika_h")
    assert len(head_rep.jump_events) == 3  # raw has 3
    mapped_head = [b for b in plan.pose_jump_breaks if b["channel"] == "localization/pose/pika_h"]
    assert len(mapped_head) == 1  # only 1 inside aligned timeline
    joined = " ".join(plan.verdict_reasons)
    assert "锯齿拉回" not in joined
    assert "高频位姿突变" in joined


def test_euler_wrap_is_not_filtered_as_jump(tmp_path: Path) -> None:
    _write_synthetic_episode(tmp_path, n_frames=20, euler_wrap_hand=True)
    plan = mod.align_and_filter_episode(tmp_path, mod.FilterConfig(min_segment_frames=5, num_groups=4))
    pika_l_rep = next(r for r in plan.pose_reports if r.channel == "localization/pose/pika_l")
    assert pika_l_rep.euler_wrap_count == 1
    assert len(pika_l_rep.jump_events) == 0
    assert plan.kept_frames == plan.total_ref_frames
    assert plan.verdict == "PASS"


def test_reference_gap_and_peer_drop_split_without_stitching(tmp_path: Path) -> None:
    _write_synthetic_episode(tmp_path, n_frames=30, cam_r_offset_ms=8.0, drop_ref_idx=15, drop_cam_r_idx=7)
    plan = mod.align_and_filter_episode(tmp_path, mod.FilterConfig(min_segment_frames=5, num_groups=5))
    assert plan.sync_bad_frames == [7]
    assert len(plan.interval_breaks) == 1
    assert [(s.start, s.end, s.length) for s in plan.kept_segments] == [(0, 7, 7), (8, 15, 7), (15, 29, 14)]
    for ts_seg in plan.segment_ref_timestamps:
        assert np.max(np.diff(ts_seg)) * 1000.0 < 40.0


def test_invalid_config_fails_fast() -> None:
    with pytest.raises(ValueError):
        mod.FilterConfig(max_interval_error_ratio=1.0)
    with pytest.raises(ValueError):
        mod.FilterConfig(mode="umi", reference_channel="camera/color/pikaDepthCamera_h")
    with pytest.raises(ValueError):
        mod.FilterConfig(target_fps=float("nan"))


def test_real_episode0_overlap_consistency_and_smoke() -> None:
    ep0 = Path("/home/shawn/pika_datasets/test/episode0")
    if not ep0.is_dir():
        pytest.skip("episode0 not present")
    plan = mod.align_and_filter_episode(ep0, mod.FilterConfig())
    assert plan.total_ref_frames == 447
    assert [(s.start, s.end, s.length) for s in plan.kept_segments] == [(1, 166, 165), (167, 297, 130), (297, 435, 138)]
    assert plan.kept_frames == 433
    assert plan.verdict == "WARN"
    pika_l_delta = next(d for d in plan.peer_delta_group_stats if d.channel == "localization/pose/pika_l")
    assert pika_l_delta.overlap_max_ms is not None and pika_l_delta.overlap_max_ms < 3.5
    assert pika_l_delta.overlap_exceed_count == 0
    assert pika_l_delta.out_of_overlap_exceed_count == 1


def test_exact_pose_5mm_and_2deg_boundaries_do_not_split(tmp_path: Path) -> None:
    # Regression: exact 5.0 mm (0.250 -> 0.255 m) and exact 2.0 deg (1 -> 3 deg) must NOT split due to float noise.
    _write_synthetic_episode(tmp_path, n_frames=90)
    pika_l_dir = tmp_path / "localization/pose/pika_l"
    files = sorted(pika_l_dir.iterdir())
    mid = len(files) // 2
    for i, f in enumerate(files):
        x = 0.250 if i < mid else 0.255  # exact 5.0 mm step at mid
        yaw = math.radians(1.0 if i < mid + 5 else 3.0)  # exact 2.0 deg step at mid+5
        f.write_text(json.dumps({"x": x, "y": 0.0, "z": 0.5, "roll": 0.0, "pitch": 0.0, "yaw": yaw}), encoding="utf-8")

    plan = mod.align_and_filter_episode(tmp_path, mod.FilterConfig(min_segment_frames=90))
    pika_l_rep = next(r for r in plan.pose_reports if r.channel == "localization/pose/pika_l")
    assert pika_l_rep.jump_events == []
    assert plan.kept_frames == 90
    assert plan.verdict == "PASS"


def test_permission_error_isolated_for_optional_and_batch(tmp_path: Path) -> None:
    # Regression: unreadable optional dir must not crash --mode umi; unreadable core file in ep0 must not abort ep1.
    ep0 = tmp_path / "episode0"
    _write_synthetic_episode(ep0, n_frames=10)
    opt_head = ep0 / "camera/color/pikaDepthCamera_h"
    opt_head.chmod(0o000)
    try:
        plan_umi = mod.align_and_filter_episode(ep0, mod.FilterConfig(mode="umi", min_segment_frames=5, num_groups=4))
        assert plan_umi.verdict == "PASS"
        assert any("pikaDepthCamera_h" in w for w in plan_umi.optional_channel_warnings)
    finally:
        opt_head.chmod(0o755)

    ep1 = tmp_path / "episode1"
    _write_synthetic_episode(ep1, n_frames=10)
    core_pose = sorted((ep0 / "localization/pose/pika_l").iterdir())[0]
    core_pose.chmod(0o000)
    out_json = tmp_path / "perm_batch.json"
    try:
        rc = mod.main([str(tmp_path), "--min-segment-frames", "5", "--num-groups", "4", "--output-plan", str(out_json)])
    finally:
        core_pose.chmod(0o644)
    assert rc == 1
    data = json.loads(out_json.read_text(encoding="utf-8"))
    assert data["summary"]["processed"] == 1
    assert data["summary"]["errors"] == 1
    assert data["errors"][0]["error_type"] == "PermissionError"


def test_geodesic_angle_deg_compat_alias() -> None:
    assert "geodesic_angle_deg" in mod.__all__
    R0 = np.eye(3, dtype=np.float64)[None, :, :]
    R90 = mod.rpy_to_rotmats(np.array([[0.0, 0.0, math.pi / 2.0]], dtype=np.float64))
    ang_pos = mod.geodesic_angle_deg(R0, R90)
    ang_kw = mod.geodesic_angle_deg(rot_a=R0, rot_b=R90)
    ang_batch = mod.geodesic_angle_deg_batch(R0, R90)
    assert float(ang_pos[0]) == pytest.approx(90.0, abs=1e-9)
    assert float(ang_kw[0]) == pytest.approx(90.0, abs=1e-9)
    assert np.allclose(ang_kw, ang_batch, atol=1e-12)
