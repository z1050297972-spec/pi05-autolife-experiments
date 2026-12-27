"""Unit and architecture hygiene tests for the L0 ``spatial_calibration`` package."""

from __future__ import annotations

import ast
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys

import numpy as np
import pytest

import se3_math as sm
import spatial_calibration as sc


def test_pivot_solver_exact_recovery_setback_and_custom_axis() -> None:
    t_true = np.array([0.0213, -0.0047, 0.0089], dtype=np.float64)
    p_pivot = np.array([-0.32, 0.61, 1.12], dtype=np.float64)
    ts = np.linspace(0.0, 6.0, 120)
    rots = np.array(
        [
            sm.rpy_to_rotmat(
                math.radians(30.0 * math.sin(1.1 * t)),
                math.radians(25.0 * math.cos(0.8 * t)),
                math.radians(35.0 * math.sin(0.6 * t + 0.5)),
            )
            for t in ts
        ],
        dtype=np.float64,
    )
    pos = np.array([p_pivot - R @ t_true for R in rots], dtype=np.float64)

    res = sc.solve_pivot_calibration(
        pos,
        rots,
        timestamps=ts,
        setback_m=0.0125,
        reference_name="pad_center",
    )
    assert res["status"] == "PASS"
    assert res["observable_3axis"] is True
    assert res["reference_name"] == "pad_center"
    assert res["setback_m"] == pytest.approx(0.0125)
    assert np.allclose(res["setback_axis"], [-1.0, 0.0, 0.0], atol=1e-15)
    assert np.allclose(res["t_body_from_pivot_m"], t_true, atol=1e-12)
    assert np.allclose(res["t_body_from_reference_m"], t_true - np.array([0.0125, 0.0, 0.0]), atol=1e-12)
    assert np.allclose(res["p_pivot_world_m"], p_pivot, atol=1e-12)
    assert res["residuals_mm"]["rms"] < 1e-9
    assert res["stability_mm"]["chronological_pivot_slip"] < 1e-9
    assert res["duration_s"] == pytest.approx(6.0)

    # Custom non-unit setback axis must be normalized before applying setback_m
    res_axis = sc.solve_pivot_calibration(
        pos,
        rots,
        setback_m=0.020,
        setback_axis=(0.0, 3.0, -4.0),
        reference_name="custom_ref",
    )
    assert np.allclose(res_axis["setback_axis"], [0.0, 0.6, -0.8], atol=1e-15)
    assert np.allclose(
        res_axis["t_body_from_reference_m"],
        t_true + np.array([0.0, 0.012, -0.016]),
        atol=1e-12,
    )
    assert res_axis["duration_s"] is None

    # Strict input rejections
    with pytest.raises(ValueError):
        sc.solve_pivot_calibration(pos[:5], rots[:5])
    bad_rot = rots.copy()
    bad_rot[0] = np.diag([1.0, 1.0, -1.0])
    with pytest.raises(ValueError):
        sc.solve_pivot_calibration(pos, bad_rot)
    bad_pos = pos.copy()
    bad_pos[2, 0] = float("nan")
    with pytest.raises(ValueError):
        sc.solve_pivot_calibration(bad_pos, rots)
    with pytest.raises(ValueError):
        sc.solve_pivot_calibration(np.zeros((20, 3), dtype=bool), rots[:20])
    ts_backwards = ts.copy()
    ts_backwards[10] = ts_backwards[9] - 0.01
    with pytest.raises(ValueError):
        sc.solve_pivot_calibration(pos, rots, timestamps=ts_backwards)
    with pytest.raises(ValueError):
        sc.solve_pivot_calibration(pos, rots, setback_m=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        sc.solve_pivot_calibration(pos, rots, setback_axis=(0.0, 0.0, 0.0))
    with pytest.raises(ValueError):
        sc.solve_pivot_calibration(pos, rots, reference_name="   ")
    with pytest.raises(ValueError):
        sc.solve_pivot_calibration(pos, rots, max_pass_rms_mm=4.0, max_warn_rms_mm=2.0)


def test_pivot_synthetic_benchmark_and_outlier_slip_degeneracy_gates() -> None:
    res_default, pos_syn, rot_syn = sc.run_synthetic_pivot_benchmark()
    assert pos_syn.shape == (360, 3) and rot_syn.shape == (360, 3, 3)
    assert res_default["status"] == "PASS"
    assert res_default["estimation_error_mm"] < 1.0

    # 25% gross jump outliers -> RANSAC + Huber IRLS keeps error < 0.5 mm
    res_heavy, _, _ = sc.run_synthetic_pivot_benchmark(
        true_residual_m=(0.0185, -0.0024, -0.0072),
        n_frames=320,
        pos_noise_std_m=0.0004,
        rot_noise_std_deg=0.15,
        outlier_fraction=0.25,
        seed=7,
    )
    assert res_heavy["estimation_error_mm"] < 0.5
    assert res_heavy["residuals_mm"]["rms"] < 1.5
    assert 0.70 <= res_heavy["inlier_ratio"] <= 0.78
    assert res_heavy["raw_origin_scatter_mm"]["reduction_factor"] > 5.0

    # 1-axis degeneracy -> FAIL and strict JSON serializability (no Infinity/NaN)
    t_true = np.array([0.020, 0.005, -0.010], dtype=np.float64)
    p_pivot = np.array([0.4, 0.2, 0.8], dtype=np.float64)
    ts = np.linspace(0.0, 5.0, 100)
    rots_1d = np.array([sm.rpy_to_rotmat(0.0, 0.0, math.radians(40.0 * math.sin(t))) for t in ts])
    pos_1d = np.array([p_pivot - R @ t_true for R in rots_1d])
    res_1d = sc.solve_pivot_calibration(pos_1d, rots_1d, timestamps=ts)
    assert res_1d["observable_3axis"] is False
    assert res_1d["excitation_eigvals"][2] < 1e-9
    assert res_1d["status"] == "FAIL"
    assert json.loads(json.dumps(res_1d, allow_nan=False))["status"] == "FAIL"

    # Mid-capture 8 mm pivot slip -> FAIL
    rots_3d = np.array(
        [
            sm.rpy_to_rotmat(
                math.radians(30.0 * math.sin(1.2 * t)),
                math.radians(25.0 * math.cos(0.9 * t)),
                math.radians(35.0 * math.sin(0.7 * t)),
            )
            for t in ts
        ]
    )
    pos_slip = np.array(
        [
            (p_pivot if i < 50 else p_pivot + np.array([0.008, 0.0, 0.0])) - R @ t_true
            for i, R in enumerate(rots_3d)
        ]
    )
    res_slip = sc.solve_pivot_calibration(pos_slip, rots_3d, timestamps=ts)
    assert res_slip["stability_mm"]["chronological_pivot_slip"] > 4.0
    assert res_slip["status"] == "FAIL"

    # Mild 2.0 mm slip falls into WARN band (between 1.5 mm and 2.5 mm)
    pos_mild_slip = np.array(
        [
            (p_pivot if i < 50 else p_pivot + np.array([0.0020, 0.0, 0.0])) - R @ t_true
            for i, R in enumerate(rots_3d)
        ]
    )
    res_warn = sc.solve_pivot_calibration(pos_mild_slip, rots_3d, timestamps=ts)
    assert res_warn["status"] == "WARN"
    assert len(res_warn["reasons"]) >= 1


def test_park_martin_and_axxb_rotation_pairs_observability_and_split_half() -> None:
    perms = sc.octahedral_signed_permutations()
    assert len(perms) == 24
    names = {nm for nm, _ in perms}
    assert len(names) == 24 and "+X,+Y,+Z" in names
    for _, M in perms:
        sm.validate_rotation_matrix(M, atol=1e-12)

    X_true = sm.R_FLU_FROM_OPTICAL_ZERO
    rng = np.random.default_rng(2026)
    R_b_seq = [np.eye(3, dtype=np.float64)]
    for _ in range(24):
        axis = rng.normal(size=3)
        ang = math.radians(float(rng.uniform(12.0, 28.0)))
        R_b_seq.append(R_b_seq[-1] @ sm.axis_angle_to_rotmat(axis, ang))
    R_a_seq = [X_true @ Rb @ X_true.T for Rb in R_b_seq]

    pairs = sc.select_axxb_rotation_pairs(R_a_seq, R_b_seq, max_pair_gap=4, min_rot_deg=8.0, max_rot_deg=50.0)
    assert len(pairs) >= 12

    res_pairs = sc.solve_axxb_rotation_pairs(pairs)
    assert res_pairs["status"] == "PASS"
    assert res_pairs["observable_2axis"] is True
    assert res_pairs["nominal_error_deg"] < 1e-9
    assert res_pairs["best_signed_axis_perm"] == "+X,+Y,+Z"
    assert res_pairs["margin_to_second_perm_deg"] > 80.0
    assert np.allclose(res_pairs["measured_R_mount_from_optical"], X_true, atol=1e-12)

    rot_a_rel = [ra for ra, _ in pairs]
    rot_b_rel = [rb for _, rb in pairs]
    res_kw = sc.solve_axxb_rotation_pairs(rot_a=rot_a_rel, rot_b=rot_b_rel)
    assert res_kw["status"] == "PASS" and res_kw["nominal_error_deg"] < 1e-9

    resids = sc.evaluate_axxb_residuals(pairs, res_kw["measured_R_mount_from_optical"])
    assert float(np.max(resids)) < 1e-10

    # Direct Park-Martin solver check + invalid input guards
    WA = np.array([sm.rotmat_to_rotvec(ra, canonicalize_pi_axis=False) for ra, _ in pairs])
    WB = np.array([sm.rotmat_to_rotvec(rb, canonicalize_pi_axis=False) for _, rb in pairs])
    X_hat = sc.solve_park_martin_rotation(WA, WB)
    assert sm.geodesic_angle_deg(X_hat, X_true) < 1e-12
    with pytest.raises(ValueError):
        sc.solve_park_martin_rotation(WA[:1], WB[:1])
    with pytest.raises(ValueError):
        sc.solve_park_martin_rotation(np.ones((4, 3), dtype=bool), WB[:4])

    # Custom tilted nominal mount-from-optical rotation: 12 deg pitch offset -> WARN, 90 deg swap -> FAIL
    R_tilted_nom = sm.rpy_to_rotmat(0.0, math.radians(12.0), 0.0) @ X_true
    res_nom_warn = sc.solve_axxb_rotation_pairs(pairs, nominal_R_mount_from_optical=R_tilted_nom)
    assert res_nom_warn["status"] == "WARN"
    assert res_nom_warn["nominal_error_deg"] == pytest.approx(12.0, abs=0.05)

    R_swapped_nom = sm.rpy_to_rotmat(0.0, 0.0, math.radians(90.0)) @ X_true
    res_axis_fail = sc.solve_axxb_rotation_pairs(pairs, nominal_R_mount_from_optical=R_swapped_nom)
    assert res_axis_fail["best_signed_axis_perm"] != "+X,+Y,+Z"
    assert res_axis_fail["status"] == "FAIL"

    # 1-axis degeneracy with B-side jitter -> observable_2axis False -> FAIL
    rng_1d = np.random.default_rng(13)
    one_axis_pairs = []
    for deg in np.linspace(15.0, 40.0, 80):
        RA = sm.axis_angle_to_rotmat((0.0, 1.0, 1.0), math.radians(float(deg)))
        RB_exact = X_true.T @ RA @ X_true
        jitter = sm.axis_angle_to_rotmat(rng_1d.normal(size=3), math.radians(2.0))
        one_axis_pairs.append((RA, jitter @ RB_exact))
    res_1d = sc.solve_axxb_rotation_pairs(one_axis_pairs)
    assert res_1d["observable_2axis"] is False and res_1d["status"] == "FAIL"

    # Chronological 10 deg drift -> split-half instability caught
    X_shifted = sm.axis_angle_to_rotmat((0.0, 0.0, 1.0), math.radians(10.0)) @ X_true
    drift_pairs = []
    for X_cur in (X_true, X_shifted):
        for axis in ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0)):
            for deg in (20.0, 25.0):
                RB = sm.axis_angle_to_rotmat(axis, math.radians(deg))
                drift_pairs.append((X_cur @ RB @ X_cur.T, RB))
    res_drift = sc.solve_axxb_rotation_pairs(drift_pairs)
    assert res_drift["split_half_even_odd_deg"] is not None and res_drift["split_half_even_odd_deg"] < 1.0
    assert res_drift["split_half_chronological_deg"] is not None and res_drift["split_half_chronological_deg"] > 9.0
    assert res_drift["stability_ok"] is False and res_drift["status"] != "PASS"

    # High-noise inconsistent pairs -> fit_quality_ok False -> FAIL
    noisy_pairs = []
    for axis in ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)):
        for deg in (20.0, 35.0):
            RB = sm.axis_angle_to_rotmat(axis, math.radians(deg))
            noise = sm.axis_angle_to_rotmat(rng.normal(size=3), math.radians(13.0))
            noisy_pairs.append((noise @ (X_true @ RB @ X_true.T), RB))
    res_noisy = sc.solve_axxb_rotation_pairs(noisy_pairs)
    assert res_noisy["fit_quality_ok"] is False and res_noisy["status"] == "FAIL"

    with pytest.raises(ValueError):
        sc.solve_axxb_rotation_pairs(pairs, rot_a=rot_a_rel, rot_b=rot_b_rel)
    with pytest.raises(ValueError):
        sc.solve_axxb_rotation_pairs()
    with pytest.raises(ValueError):
        sc.solve_axxb_rotation_pairs(pairs[:3])


def test_load_pose_json_se3_and_load_pose_dir(tmp_path: Path) -> None:
    R_true = sm.rpy_to_rotmat(0.25, -0.40, 1.10)
    t_true = np.array([0.12, -0.34, 0.56], dtype=np.float64)
    T_expected = sm.make_validated_se3(R_true, t_true)
    q_true = sm.strict_rotmat_to_quat_xyzw(R_true)

    quat_file = tmp_path / "pose_quat.json"
    quat_file.write_text(
        json.dumps(
            {
                "x": t_true[0],
                "y": t_true[1],
                "z": t_true[2],
                "qx": q_true[0],
                "qy": q_true[1],
                "qz": q_true[2],
                "qw": q_true[3],
            }
        ),
        encoding="utf-8",
    )
    T_q = sc.load_pose_json_se3(quat_file)
    assert sm.se3_error(T_q, T_expected)["pos_err_m"] < 1e-14
    assert sm.se3_error(T_q, T_expected)["rot_err_deg"] < 1e-11

    rpy_file = tmp_path / "pose_rpy.json"
    rpy_file.write_text(
        json.dumps({"x": t_true[0], "y": t_true[1], "z": t_true[2], "roll": 0.25, "pitch": -0.40, "yaw": 1.10}),
        encoding="utf-8",
    )
    T_rpy = sc.load_pose_json_se3(rpy_file)
    assert sm.se3_error(T_rpy, T_expected)["pos_err_m"] < 1e-14
    assert sm.se3_error(T_rpy, T_expected)["rot_err_deg"] < 1e-12

    # Euclidean L2 quaternion zero-norm boundary (1.2e-12 accepted, 1.0e-12 rejected)
    q_acc = [6e-13, 6e-13, 6e-13, 6e-13]
    q_acc_file = tmp_path / "q_acc.json"
    q_acc_file.write_text(
        json.dumps({"x": 0.0, "y": 0.0, "z": 0.0, "qx": q_acc[0], "qy": q_acc[1], "qz": q_acc[2], "qw": q_acc[3]}),
        encoding="utf-8",
    )
    assert np.allclose(
        sc.load_pose_json_se3(q_acc_file)[:3, :3],
        sm.quat_xyzw_to_rotmat(q_acc, norm_metric="l2"),
        atol=1e-15,
    )

    q_rej_file = tmp_path / "q_rej.json"
    q_rej_file.write_text(
        json.dumps({"x": 0.0, "y": 0.0, "z": 0.0, "qx": 1e-12, "qy": 0.0, "qz": 0.0, "qw": 0.0}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError):
        sc.load_pose_json_se3(q_rej_file)

    with pytest.raises(FileNotFoundError):
        sc.load_pose_json_se3(tmp_path / "missing.json")

    for idx, bad_payload in enumerate(
        [
            {"x": True, "y": 0.0, "z": 0.0, "roll": 0.0, "pitch": 0.0, "yaw": 0.0},
            {"x": 0.0, "y": 0.0, "z": 0.0, "roll": False, "pitch": 0.0, "yaw": 0.0},
            {"x": 0.0, "y": 0.0, "z": 0.0, "qx": False, "qy": 0.0, "qz": 0.0, "qw": 1.0},
            {"x": 0.0, "y": 0.0, "z": 0.0, "qx": 0.0, "qy": 0.0, "qz": 0.0, "roll": 0.0, "pitch": 0.0, "yaw": 0.0},
            {"x": 0.0, "y": 0.0, "z": 0.0},
            {"x": "0.1", "y": 0.0, "z": 0.0, "roll": 0.0, "pitch": 0.0, "yaw": 0.0},
        ]
    ):
        bp = tmp_path / f"bad_pose_{idx}.json"
        bp.write_text(json.dumps(bad_payload), encoding="utf-8")
        with pytest.raises(ValueError):
            sc.load_pose_json_se3(bp)

    nan_file = tmp_path / "nan_pose.json"
    nan_file.write_text('{"x": NaN, "y": 0.0, "z": 0.0, "roll": 0.0, "pitch": 0.0, "yaw": 0.0}', encoding="utf-8")
    with pytest.raises(ValueError):
        sc.load_pose_json_se3(nan_file)

    # load_pose_dir numeric timestamp sorting + quaternion/RPY support
    pose_dir = tmp_path / "poses"
    pose_dir.mkdir()
    t_offset = np.array([0.015, -0.003, 0.006], dtype=np.float64)
    p_pivot = np.array([0.5, 0.1, 0.9], dtype=np.float64)
    stamps = [9.5 + i * 0.1 for i in range(60)]
    for i, ts_val in enumerate(stamps):
        r, p_ang, y = 0.5 * math.sin(1.2 * ts_val), 0.45 * math.cos(0.9 * ts_val), 0.6 * math.sin(0.7 * ts_val)
        R = sm.rpy_to_rotmat(r, p_ang, y)
        pos = p_pivot - R @ t_offset
        if i % 2 == 0:
            body = {"x": pos[0], "y": pos[1], "z": pos[2], "roll": r, "pitch": p_ang, "yaw": y}
        else:
            q = sm.strict_rotmat_to_quat_xyzw(R)
            body = {"x": pos[0], "y": pos[1], "z": pos[2], "qx": q[0], "qy": q[1], "qz": q[2], "qw": q[3]}
        (pose_dir / f"{ts_val:.3f}.json").write_text(json.dumps(body), encoding="utf-8")

    ts_d, pos_d, rot_d = sc.load_pose_dir(pose_dir)
    assert ts_d.shape == (60,) and pos_d.shape == (60, 3) and rot_d.shape == (60, 3, 3)
    assert np.all(np.diff(ts_d) > 0.0)
    assert ts_d[0] == pytest.approx(9.5) and ts_d[-1] == pytest.approx(9.5 + 59 * 0.1)

    piv_res = sc.solve_pivot_calibration(pos_d, rot_d, timestamps=ts_d)
    assert piv_res["status"] == "PASS"
    assert np.allclose(piv_res["t_body_from_pivot_m"], t_offset, atol=1e-12)

    empty_dir = tmp_path / "empty_poses"
    empty_dir.mkdir()
    with pytest.raises(ValueError):
        sc.load_pose_dir(empty_dir)
    with pytest.raises(FileNotFoundError):
        sc.load_pose_dir(tmp_path / "no_such_dir")


def test_pivot_capture_and_calibrated_translation_mismatch_guards(tmp_path: Path) -> None:
    records = [
        {"t": 0.0, "position": [0.1, 0.2, 0.3], "quat_xyzw": [6e-13, 6e-13, 6e-13, 6e-13]},
        {"position": [0.15, 0.25, 0.35], "rpy_rad": [0.1, -0.2, 0.3]},
    ]
    cap_path = tmp_path / "capture_right.json"
    cap_path.write_text(
        json.dumps({"side": "right", "reference_name": "pad_center", "poses": records}),
        encoding="utf-8",
    )

    ts, pos, rot, meta = sc.load_pivot_capture_with_metadata(
        cap_path,
        expected_side="right",
        allowed_references=("tip", "pad_center"),
    )
    assert len(ts) == 2 and pos.shape == (2, 3) and rot.shape == (2, 3, 3)
    assert meta["side"] == "right" and meta["reference_name"] == "pad_center"
    assert np.allclose(sc.load_pivot_capture_json(cap_path, expected_side="right")[1], pos)

    with pytest.raises(ValueError, match="side"):
        sc.load_pivot_capture_json(cap_path, expected_side="left")
    with pytest.raises(ValueError, match="allowed"):
        sc.load_pivot_capture_with_metadata(cap_path, allowed_references=("tip",))
    with pytest.raises(ValueError, match="bare string"):
        sc.load_pivot_capture_with_metadata(cap_path, allowed_references="pad_center")  # type: ignore[arg-type]

    for idx, bad_cap in enumerate(
        [
            {"poses": [{"t": True, "position": [0.0, 0.0, 0.0], "quat_xyzw": [0.0, 0.0, 0.0, 1.0]}]},
            {"poses": [{"t": 0.0, "position": [False, 0.0, 0.0], "quat_xyzw": [0.0, 0.0, 0.0, 1.0]}]},
            {"poses": [{"t": 0.0, "position": [0.0, 0.0, 0.0], "quat_xyzw": [1e-12, 0.0, 0.0, 0.0]}]},
            {"side": "right", "reference_name": "tip", "pivot_point": "pad", "poses": records},
        ]
    ):
        p = tmp_path / f"bad_cap_{idx}.json"
        p.write_text(json.dumps(bad_cap), encoding="utf-8")
        with pytest.raises(ValueError):
            sc.load_pivot_capture_with_metadata(p)

    # Single-arm calibrated pivot report round-trip & mismatch guards
    single_rep, _, _ = sc.run_synthetic_pivot_benchmark(setback_m=0.0125, reference_name="pad_center")
    single_rep["side"] = "left"
    single_json = tmp_path / "pivot_left.json"
    single_json.write_text(json.dumps(single_rep, allow_nan=False), encoding="utf-8")

    t_loaded = sc.load_calibrated_pivot_translation(
        single_json,
        "left",
        expected_reference="pad_center",
        expected_setback_m=0.0125,
    )
    assert t_loaded.shape == (3,) and t_loaded.dtype == np.float64
    assert np.allclose(t_loaded, single_rep["t_body_from_reference_m"], atol=1e-15)

    with pytest.raises(ValueError, match="side mismatch"):
        sc.load_calibrated_pivot_translation(single_json, "right")
    with pytest.raises(ValueError, match="reference mismatch"):
        sc.load_calibrated_pivot_translation(single_json, "left", expected_reference="tip")
    with pytest.raises(ValueError, match="setback mismatch"):
        sc.load_calibrated_pivot_translation(single_json, "left", expected_setback_m=0.0)

    # Combined bimanual report with PENDING left and WARN right
    combined_json = tmp_path / "pivot_combined.json"
    combined_json.write_text(
        json.dumps(
            {
                "pivot_calibration": {
                    "left": {"status": "PENDING_CAPTURE"},
                    "right": {
                        "side": "right",
                        "status": "WARN",
                        "reference_name": "pad_center",
                        "setback_m": 0.0125,
                        "t_body_from_reference_m": [-0.010, 0.003, 0.004],
                    },
                }
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="PENDING_CAPTURE"):
        sc.load_calibrated_pivot_translation(combined_json, "left")
    with pytest.raises(ValueError, match="WARN"):
        sc.load_calibrated_pivot_translation(combined_json, "right")
    with pytest.raises(ValueError):
        sc.load_calibrated_pivot_translation(combined_json, "right", allow_warn=1)  # type: ignore[arg-type]

    t_warn = sc.load_calibrated_pivot_translation(
        combined_json,
        "right",
        expected_reference="pad_center",
        expected_setback_m=0.0125,
        allow_warn=True,
    )
    assert np.allclose(t_warn, [-0.010, 0.003, 0.004], atol=1e-15)


def test_spatial_calibration_ast_hygiene_zero_hardware_and_zero_reinvention() -> None:
    repo_root = Path(__file__).resolve().parents[3]
    pkg_dir = repo_root / "core" / "spatial_calibration"
    l0_core_files = {"__init__.py", "handeye_axxb.py", "pivot_solver.py", "pose_capture_io.py"}
    l1_cli_files = {"pivot_cli.py", "interactive_cli.py"}
    expected_files = l0_core_files | l1_cli_files
    py_files = sorted(pkg_dir.glob("*.py"))
    assert {p.name for p in py_files} == expected_files

    allowed_top_imports = {
        "__future__",
        "itertools",
        "json",
        "math",
        "pathlib",
        "typing",
        "numpy",
        "se3_math",
        "spatial_calibration",
    }
    forbidden_vocab_re = re.compile(
        r"(pika|autolife|lerobot|(?<![a-z0-9_])c1(?![a-z0-9_])|stage|310|urdf|umi|rclpy|opencv|cv2|link_|joint_|d405|vive|three_locator)",
        re.IGNORECASE,
    )
    banned_defs = {
        "slerp_rotmat",
        "_slerp_rotmat",
        "_parse_numeric_vector",
        "_strict_bool",
        "_req_finite_float",
        "_frozen_vec",
        "_bound",
    }
    banned_names = {"R_CANONICAL_FROM_WRIST_OPTICAL", "REFERENCE_SETBACK_M"}

    submodule_exports: set[str] = set()
    for py_file in (p for p in py_files if p.name in l0_core_files):
        src = py_file.read_text(encoding="utf-8")
        match = forbidden_vocab_re.search(src)
        assert match is None, f"Forbidden hardware/stage term {match.group(0)!r} in {py_file.name}"

        tree = ast.parse(src, filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".")[0]
                    assert top in allowed_top_imports, f"Disallowed import {alias.name} in {py_file.name}"
            elif isinstance(node, ast.ImportFrom) and node.module:
                top = node.module.split(".")[0]
                assert top in allowed_top_imports, f"Disallowed import {node.module} in {py_file.name}"
            elif isinstance(node, ast.FunctionDef):
                assert node.name not in banned_defs, f"Reinvented helper {node.name} in {py_file.name}"
            elif isinstance(node, ast.Name):
                assert node.id not in banned_names, f"Banned hardware constant {node.id} in {py_file.name}"

        if py_file.name != "__init__.py":
            mod = __import__(f"spatial_calibration.{py_file.stem}", fromlist=["__all__"])
            submodule_exports.update(mod.__all__)

    # pivot_cli.py & interactive_cli.py are offline CLI entrypoints: verify strict forward-only DAG and zero direct rclpy
    allowed_cli_imports = {
        "__future__",
        "argparse",
        "builtins",
        "dataclasses",
        "json",
        "math",
        "pathlib",
        "sys",
        "typing",
        "numpy",
        "se3_math",
        "spatial_calibration",
        "embodiment_specs",
        "device_connect",
    }
    for cli_name in sorted(l1_cli_files):
        cli_tree = ast.parse((pkg_dir / cli_name).read_text(encoding="utf-8"), filename=cli_name)
        for node in ast.walk(cli_tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".")[0]
                    assert top in allowed_cli_imports, f"Disallowed import {alias.name} in {cli_name}"
            elif isinstance(node, ast.ImportFrom) and node.module:
                top = node.module.split(".")[0]
                assert top in allowed_cli_imports, f"Disallowed import {node.module} in {cli_name}"
            elif isinstance(node, ast.FunctionDef):
                assert node.name not in banned_defs, f"Reinvented helper {node.name} in {cli_name}"

    # Verify load_pose_dir delegates directly to load_pose_json_se3
    io_tree = ast.parse((pkg_dir / "pose_capture_io.py").read_text(encoding="utf-8"))
    pose_dir_fn = next(
        node for node in io_tree.body if isinstance(node, ast.FunctionDef) and node.name == "load_pose_dir"
    )
    called_in_load_pose_dir = {
        node.func.id
        for node in ast.walk(pose_dir_fn)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
    }
    assert "load_pose_json_se3" in called_in_load_pose_dir

    # Fresh interpreter check: importing spatial_calibration pulls zero heavy or L1/L2 modules (and not L1 CLIs)
    probe = (
        "import json, sys, spatial_calibration\n"
        "banned = ('yaml', 'rclpy', 'cv2', 'scipy', 'torch', 'lerobot', 'rigid_body', "
        "'embodiment_specs', 'device_connect', 'spatial_calibration.pivot_cli', 'spatial_calibration.interactive_cli')\n"
        "print(json.dumps([m for m in banned if m in sys.modules]))\n"
    )
    sub_env = {
        **os.environ,
        "PYTHONPATH": os.pathsep.join(
            str(repo_root / s) if s else str(repo_root)
            for s in ("", "core", "embodiment", "policy", "robot_ops")
        ),
        "PYTHONDONTWRITEBYTECODE": "1",
    }
    proc = subprocess.run(
        [sys.executable, "-c", probe],
        cwd=str(repo_root),
        env=sub_env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert json.loads(proc.stdout) == []

    assert list(sc.__all__) == sorted(sc.__all__)
    assert set(sc.__all__) == submodule_exports
    for sym in sc.__all__:
        assert hasattr(sc, sym), f"Missing exported symbol {sym}"
