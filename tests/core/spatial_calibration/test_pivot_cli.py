"""``spatial_calibration/pivot_cli.py`` 独立 CLI 单元测试（``--self-test``、``--pose-dir``、``--pose-json``、``--live`` 与退出码）。"""

from __future__ import annotations

import json
import math
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from embodiment_specs.pika import THREE_LOCATOR_BAKED_RPY_DEG, THREE_LOCATOR_BAKED_TRANS_M
import se3_math as sm
import spatial_calibration as sc
from spatial_calibration import pivot_cli

REPO_ROOT = Path(__file__).resolve().parents[3]
CLI_PATH = REPO_ROOT / "core" / "spatial_calibration" / "pivot_cli.py"


def test_pivot_cli_self_test_report_and_exit_code(tmp_path: Path) -> None:
    out_json = tmp_path / "self_test_report.json"
    proc = subprocess.run(
        [sys.executable, str(CLI_PATH), "--self-test", "--out-json", str(out_json)],
        cwd=str(tmp_path),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr + proc.stdout
    assert "Pika Pivot Self-Test" in proc.stdout

    rep = json.loads(out_json.read_text(encoding="utf-8"))
    assert rep["status"] == "PASS"
    assert float(rep["estimation_error_mm"]) < 1.0
    assert rep["reference_name"] == "pad_bbox_center"
    assert rep["setback_m"] == pytest.approx(0.0125)


def test_pivot_cli_pose_dir_pose_json_roundtrip_and_exit_codes(tmp_path: Path) -> None:
    t_true = np.array([0.015, -0.003, 0.006], dtype=np.float64)
    p_pivot = np.array([0.5, 0.1, 0.9], dtype=np.float64)
    pose_dir = tmp_path / "pika_l"
    pose_dir.mkdir()
    json_records = []
    for i in range(60):
        tau = i * 0.05
        r = 0.5 * math.sin(1.2 * tau)
        p = 0.45 * math.cos(0.9 * tau)
        y = 0.6 * math.sin(0.7 * tau + 0.4)
        R = sm.rpy_to_rotmat(r, p, y)
        pos = p_pivot - R @ t_true
        t_stamp = 1797600000.0 + tau
        (pose_dir / f"{t_stamp:.6f}.json").write_text(
            json.dumps({"x": pos[0], "y": pos[1], "z": pos[2], "roll": r, "pitch": p, "yaw": y}),
            encoding="utf-8",
        )
        json_records.append(
            {"t": t_stamp, "position": pos.tolist(), "quat_xyzw": sm.strict_rotmat_to_quat_xyzw(R).tolist()}
        )

    # 1) --pose-dir default distal_tip -> pad_bbox_center (12.5 mm setback)
    out_dir_json = tmp_path / "out_dir.json"
    r_dir = subprocess.run(
        [sys.executable, str(CLI_PATH), "--side", "left", "--pose-dir", str(pose_dir), "--out-json", str(out_dir_json)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert r_dir.returncode == 0, r_dir.stderr + r_dir.stdout
    d_dir = json.loads(out_dir_json.read_text(encoding="utf-8"))
    assert d_dir["status"] == "PASS" and d_dir["side"] == "left"
    assert d_dir["pivot_point_name"] == "distal_tip"
    assert d_dir["reference_name"] == "pad_bbox_center"
    assert d_dir["setback_m"] == pytest.approx(0.0125)
    assert d_dir["tip_to_canonical_setback_m"] == pytest.approx(0.0125)
    expected_can = t_true - np.array([0.0125, 0.0, 0.0])
    assert np.allclose(d_dir["t_pika_from_pivot_point_m"], t_true, atol=1e-9)
    assert np.allclose(d_dir["t_pika_from_canonical_m"], expected_can, atol=1e-9)
    assert np.allclose(d_dir["t_tracker_total_to_canonical_m"], THREE_LOCATOR_BAKED_TRANS_M + expected_can, atol=1e-9)
    assert d_dir["three_locator_baked_rpy_deg"] == list(THREE_LOCATOR_BAKED_RPY_DEG)

    # Output JSON must load cleanly through spatial_calibration.load_calibrated_pivot_translation
    t_loaded_left = sc.load_calibrated_pivot_translation(
        out_dir_json,
        "left",
        expected_reference="pad_bbox_center",
        expected_setback_m=0.0125,
    )
    assert np.allclose(t_loaded_left, expected_can, atol=1e-9)

    # 2) --pose-json with metadata side=right, pivot_point=pad_bbox_center -> 0.0 setback
    cap_json = tmp_path / "capture_pad_right.json"
    cap_json.write_text(
        json.dumps({"side": "right", "pivot_point": "pad_bbox_center", "poses": json_records}),
        encoding="utf-8",
    )
    out_cap_json = tmp_path / "out_cap.json"
    r_cap = subprocess.run(
        [sys.executable, str(CLI_PATH), "--side", "right", "--pose-json", str(cap_json), "--out-json", str(out_cap_json)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert r_cap.returncode == 0, r_cap.stderr + r_cap.stdout
    d_cap = json.loads(out_cap_json.read_text(encoding="utf-8"))
    assert d_cap["pivot_point_name"] == "pad_bbox_center"
    assert d_cap["tip_to_canonical_setback_m"] == 0.0
    assert np.allclose(d_cap["t_pika_from_canonical_m"], t_true, atol=1e-9)
    assert np.allclose(
        sc.load_calibrated_pivot_translation(
            out_cap_json,
            "right",
            expected_reference="pad_bbox_center",
            expected_setback_m=0.0,
        ),
        t_true,
        atol=1e-9,
    )

    # 3) Mismatch & invalid argument guards
    for bad_args in (
        ["--pose-json", str(cap_json)],  # missing --side
        ["--side", "left", "--pose-json", str(cap_json)],  # side mismatch
        ["--side", "right", "--pose-json", str(cap_json), "--pivot-point", "distal_tip"],  # pivot_point mismatch
        ["--side", "left", "--live", "--duration", "inf"],
        ["--side", "left", "--live", "--duration", "-2"],
        ["--side", "right", "--pose-json", str(cap_json), "--setback-mm", "nan"],
    ):
        rb = subprocess.run([sys.executable, str(CLI_PATH), *bad_args], capture_output=True, text=True, check=False)
        assert rb.returncode != 0

    # 4) Degenerate 1-axis trajectory -> status == FAIL and exit code == 1
    bad_records = [
        {"t": i * 0.05, "position": [0.1, 0.2, 0.3], "rpy_rad": [0.0, 0.0, 0.5 * math.sin(i * 0.1)]}
        for i in range(40)
    ]
    bad_json = tmp_path / "degenerate.json"
    bad_out = tmp_path / "degenerate_out.json"
    bad_json.write_text(json.dumps({"poses": bad_records}), encoding="utf-8")
    r_fail = subprocess.run(
        [sys.executable, str(CLI_PATH), "--side", "left", "--pose-json", str(bad_json), "--out-json", str(bad_out)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert r_fail.returncode == 1
    assert json.loads(bad_out.read_text(encoding="utf-8"))["status"] == "FAIL"


def test_pivot_cli_live_mode_delegates_to_device_connect_capture(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    t_true = np.array([0.012, -0.002, 0.005], dtype=np.float64)
    p_pivot = np.array([0.3, 0.4, 0.9], dtype=np.float64)
    recs = []
    for i in range(60):
        tau = i * 0.05
        R = sm.rpy_to_rotmat(0.5 * math.sin(1.2 * tau), 0.45 * math.cos(0.9 * tau), 0.6 * math.sin(0.7 * tau))
        recs.append(
            {
                "t": 1797600000.0 + tau,
                "position": (p_pivot - R @ t_true).tolist(),
                "quat_xyzw": sm.strict_rotmat_to_quat_xyzw(R).tolist(),
            }
        )

    captured_call: dict[str, object] = {}

    def _fake_capture(
        topic: str | None = None,
        duration_sec: float = 15.0,
        *,
        side: str = "left",
        countdown_sec: int = 3,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[dict[str, object]]]:
        captured_call.update(topic=topic, duration_sec=duration_sec, side=side, countdown_sec=countdown_sec)
        return (
            np.array([r["t"] for r in recs], dtype=np.float64),
            np.array([r["position"] for r in recs], dtype=np.float64),
            np.array([sm.quat_xyzw_to_rotmat(r["quat_xyzw"], norm_metric="l2") for r in recs], dtype=np.float64),
            recs,
        )

    monkeypatch.setattr("device_connect.pika_ros2_capture.capture_live_pika_poses", _fake_capture)
    saved_raw = tmp_path / "live_raw.json"
    out_live = tmp_path / "live_report.json"

    with pytest.raises(SystemExit) as exc_info:
        pivot_cli.main(
            [
                "--side",
                "right",
                "--live",
                "--duration",
                "5",
                "--countdown",
                "0",
                "--pivot-point",
                "pad_bbox_center",
                "--save-raw",
                str(saved_raw),
                "--out-json",
                str(out_live),
            ]
        )
    assert exc_info.value.code == 0
    assert captured_call == {
        "topic": "/pika_pose_r",
        "duration_sec": 5.0,
        "side": "right",
        "countdown_sec": 0,
    }
    raw_obj = json.loads(saved_raw.read_text(encoding="utf-8"))
    assert raw_obj["side"] == "right" and raw_obj["pivot_point"] == "pad_bbox_center" and raw_obj["topic"] == "/pika_pose_r"

    # Saved raw capture must replay seamlessly via --pose-json
    out_replay = tmp_path / "replay_report.json"
    with pytest.raises(SystemExit) as replay_exc:
        pivot_cli.main(["--side", "right", "--pose-json", str(saved_raw), "--out-json", str(out_replay)])
    assert replay_exc.value.code == 0
    rep = json.loads(out_replay.read_text(encoding="utf-8"))
    assert np.allclose(rep["t_pika_from_canonical_m"], t_true, atol=1e-9)
