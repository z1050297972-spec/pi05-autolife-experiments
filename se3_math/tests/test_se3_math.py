"""Unit tests for the pure-NumPy ``se3_math`` atomic package."""

from __future__ import annotations

import ast
import math
from pathlib import Path

import numpy as np
import pytest

import se3_math as sm


def _random_so3(rng: np.random.Generator) -> np.ndarray:
    axis = rng.normal(size=3)
    while float(np.linalg.norm(axis)) < 1e-6:
        axis = rng.normal(size=3)
    angle = float(rng.uniform(-math.pi, math.pi))
    return sm.axis_angle_to_rotmat(axis, angle)


def _random_se3(rng: np.random.Generator) -> np.ndarray:
    return sm.make_validated_se3(_random_so3(rng), rng.uniform(-2.0, 2.0, size=3))


def test_validators_reject_booleans_masked_strings_complex_and_non_finite() -> None:
    for bad_bool in (
        True,
        False,
        np.bool_(True),
        np.array([True, False]),
        np.array([1.0, False], dtype=object),
        [1.0, [True]],
        (0.0, (np.bool_(False),)),
    ):
        with pytest.raises(ValueError):
            sm.reject_booleans(bad_bool, "x")
    sm.reject_booleans([1, 2.5, np.int64(3), np.array([4.0, 5.0])], "ok")

    assert sm.as_finite_float(3, "a") == 3.0
    assert sm.as_finite_float(np.float32(1.5), "a") == pytest.approx(1.5)
    assert sm.as_finite_float(np.array(2.25), "a") == pytest.approx(2.25)
    for bad_f in (
        True,
        np.bool_(False),
        np.timedelta64(1, "s"),
        np.datetime64("2026-01-01"),
        1 + 0j,
        np.complex128(1 + 2j),
        "1.0",
        b"1.0",
        np.ma.masked,
        np.ma.array(1.0, mask=False),
        np.array([1.0]),
        np.array(True),
        float("nan"),
        float("inf"),
        float("-inf"),
        None,
    ):
        with pytest.raises(ValueError):
            sm.as_finite_float(bad_f, "bad_f")

    assert sm.as_finite_int(7, "i") == 7
    assert sm.as_finite_int(np.int32(-4), "i") == -4
    for bad_i in (True, np.bool_(True), 1.0, np.float64(2.0), "3", 1 + 0j, np.array(1), np.ma.masked, None):
        with pytest.raises(ValueError):
            sm.as_finite_int(bad_i, "bad_i")

    v = sm.as_finite_vec([1, 2.5, -3], 3, "v")
    assert v.dtype == np.float64 and np.allclose(v, [1.0, 2.5, -3.0])
    for bad_v in (
        np.ma.masked_array([1.0, 2.0, 3.0], mask=[0, 0, 0]),
        [True, 0.0, 0.0],
        np.array([True, False, False]),
        [[1.0, 2.0, 3.0]],
        [1.0, 2.0],
        ["1", "2", "3"],
        np.array([1.0 + 0j, 2.0, 3.0]),
        [1.0, float("nan"), 3.0],
        [1.0, float("inf"), 3.0],
    ):
        with pytest.raises(ValueError):
            sm.as_finite_vec(bad_v, 3, "bad_v")

    arr = sm.as_float_array(np.array([[1, 2], [3, 4]], dtype=object), (2, 2), "arr")
    assert arr.shape == (2, 2) and arr.dtype == np.float64
    for bad_arr in (
        np.ma.masked_array(np.eye(3), mask=np.zeros((3, 3), dtype=bool)),
        [[True, 0.0], [0.0, 1.0]],
        [["1", "0"], ["0", "1"]],
        np.array([[1 + 0j, 0], [0, 1]]),
        np.array([[1.0, float("nan")], [0.0, 1.0]]),
        [1.0, 2.0, 3.0],
    ):
        with pytest.raises(ValueError):
            sm.as_float_array(bad_arr, (2, 2), "bad_arr")


def test_rotation_matrix_validation_metrics_and_geodesic_angles() -> None:
    R = sm.rpy_to_rotmat(0.3, -0.4, 0.8)
    Rc = sm.validate_rotation_matrix(R)
    assert np.allclose(Rc, R, atol=1e-15)
    Rc[0, 0] = 999.0
    assert R[0, 0] != 999.0  # returned copy

    for bad_R in (
        np.zeros((3, 3), dtype=np.float64),
        np.diag([1.0, 1.0, -1.0]),
        np.diag([1.0, 2.0, 3.0]),
        np.eye(3, dtype=bool),
        [[True, False, False], [False, True, False], [False, False, True]],
        np.ma.masked_array(np.eye(3), mask=np.zeros((3, 3), dtype=bool)),
        [["1", "0", "0"], ["0", "1", "0"], ["0", "0", "1"]],
        np.eye(3, dtype=np.complex128),
        np.array([[1.0, 0.0, 0.0], [0.0, float("nan"), 0.0], [0.0, 0.0, 1.0]]),
        np.eye(4),
    ):
        with pytest.raises(ValueError):
            sm.validate_rotation_matrix(bad_R)

    metrics = sm.so3_orthogonality_metrics(R)
    assert metrics["orthogonality_fro_err"] < 1e-14
    assert metrics["det"] == pytest.approx(1.0, abs=1e-14)
    assert metrics["det_err"] < 1e-14

    assert sm.geodesic_angle_deg(R, R) == pytest.approx(0.0, abs=1e-12)
    R_tiny = sm.axis_angle_to_rotmat([0.0, 0.0, 1.0], 1e-7)
    assert sm.geodesic_angle_deg(np.eye(3), R_tiny) == pytest.approx(math.degrees(1e-7), rel=1e-9)
    assert sm.geodesic_angle_deg_unchecked(np.eye(3), R_tiny) == pytest.approx(math.degrees(1e-7), rel=1e-9)
    R_pi = sm.axis_angle_to_rotmat([1.0, 0.0, 0.0], math.pi)
    assert sm.geodesic_angle_deg(np.eye(3), R_pi) == pytest.approx(180.0, abs=1e-12)

    batch_a = np.stack([np.eye(3), R, np.eye(3)], axis=0)
    batch_b = np.stack([R_tiny, R, R_pi], axis=0)
    angles = sm.geodesic_angle_deg_batch(batch_a, batch_b)
    assert angles.shape == (3,)
    assert angles[0] == pytest.approx(math.degrees(1e-7), rel=1e-9)
    assert angles[1] == pytest.approx(0.0, abs=1e-12)
    assert angles[2] == pytest.approx(180.0, abs=1e-12)
    assert float(sm.geodesic_angle_deg_batch(np.eye(3), R_pi)) == pytest.approx(180.0, abs=1e-12)


def test_euler_rpy_and_axis_angle_including_pi_branch_differences() -> None:
    rng = np.random.default_rng(7)
    for _ in range(25):
        r, p, y = rng.uniform([-math.pi, -1.4, -math.pi], [math.pi, 1.4, math.pi])
        R = sm.rpy_to_rotmat(r, p, y)
        rr, pp, yy = sm.rotmat_to_rpy_deg(R)
        R_back = sm.rpy_to_rotmat(math.radians(rr), math.radians(pp), math.radians(yy))
        assert sm.geodesic_angle_deg(R, R_back) < 1e-11

    # Gimbal lock at pitch = ±90 deg
    for pitch_deg in (-90.0, 90.0):
        R_gl = sm.rpy_to_rotmat(0.0, math.radians(pitch_deg), math.radians(37.0))
        rr, pp, yy = sm.rotmat_to_rpy_deg(R_gl)
        assert sm.geodesic_angle_deg(R_gl, sm.rpy_to_rotmat(math.radians(rr), math.radians(pp), math.radians(yy))) < 1e-11

    with pytest.raises(ValueError):
        sm.rpy_to_rotmat(True, 0.0, 0.0)  # type: ignore[arg-type]

    # axis_angle_to_rotmat zero-angle vs invalid axis
    assert np.allclose(sm.axis_angle_to_rotmat([0.0, 0.0, 0.0], 0.0), np.eye(3), atol=1e-15)
    with pytest.raises(ValueError):
        sm.axis_angle_to_rotmat([0.0, 0.0, 0.0], 0.1)
    with pytest.raises(ValueError):
        sm.axis_angle_to_rotmat([True, 0.0, 0.0], 0.0)  # type: ignore[list-item]
    with pytest.raises(ValueError):
        sm.axis_angle_to_rotmat([float("nan"), 0.0, 0.0], 0.0)
    with pytest.raises(ValueError):
        sm.axis_angle_to_rotmat([0.0, 0.0, 1.0], True)  # type: ignore[arg-type]

    # 180 deg mixed-sign axis: canonicalize_pi_axis=True vs False contract
    R_pi_mixed = np.array([[-0.6, -0.8, 0.0], [-0.8, 0.6, 0.0], [0.0, 0.0, -1.0]], dtype=np.float64)
    axis_stage2 = np.array([-1.0, 2.0, 0.0], dtype=np.float64) / math.sqrt(5.0)
    axis_c1 = -axis_stage2  # first non-zero component is positive
    rv_false = sm.rotmat_to_rotvec(R_pi_mixed, canonicalize_pi_axis=False)
    rv_true = sm.rotmat_to_rotvec(R_pi_mixed, canonicalize_pi_axis=True)
    assert np.allclose(rv_false, math.pi * axis_stage2, atol=1e-12)
    assert np.allclose(rv_true, math.pi * axis_c1, atol=1e-12)
    assert np.allclose(rv_true, -rv_false, atol=1e-12)
    assert sm.geodesic_angle_deg(sm.axis_angle_to_rotmat(rv_true, float(np.linalg.norm(rv_true))), R_pi_mixed) < 1e-12


def test_quaternion_dual_boundaries_shepperd_strict_and_slerp() -> None:
    # GPT P0-02 dual boundary: C1 max(|q|) < 1e-12 vs offline Euclidean ||q||_2 <= 1e-12
    q_edge_linf = [1e-12, 0.0, 0.0, 0.0]
    q_edge_l2 = [6e-13, 6e-13, 6e-13, 6e-13]

    assert np.allclose(sm.normalize_quat_xyzw(q_edge_linf), [1.0, 0.0, 0.0, 0.0], atol=1e-15)
    assert np.allclose(sm.quat_xyzw_to_rotmat(q_edge_linf), np.diag([1.0, -1.0, -1.0]), atol=1e-12)
    with pytest.raises(ValueError, match="near-zero norm"):
        sm.normalize_quat_xyzw(q_edge_l2)
    with pytest.raises(ValueError):
        sm.quat_xyzw_to_rotmat(q_edge_l2)

    with pytest.raises(ValueError):
        sm.normalize_quat_euclidean_xyzw(q_edge_linf)
    with pytest.raises(ValueError):
        sm.quat_xyzw_to_rotmat_euclidean(q_edge_linf)
    assert np.allclose(sm.normalize_quat_euclidean_xyzw(q_edge_l2), [0.5, 0.5, 0.5, 0.5], atol=1e-15)
    assert np.allclose(
        sm.quat_xyzw_to_rotmat_euclidean(q_edge_l2),
        sm.quat_xyzw_to_rotmat([0.5, 0.5, 0.5, 0.5]),
        atol=1e-12,
    )

    # Overflow protection on C1 normalize_quat_xyzw
    q_huge = sm.normalize_quat_xyzw([0.0, 0.0, 1e200, 1e200])
    assert abs(float(np.linalg.norm(q_huge)) - 1.0) < 1e-12

    # GPT P1-03: strict_rotmat_to_quat_xyzw preserves keyword parameter name R and rejects invalid matrices
    assert np.allclose(sm.strict_rotmat_to_quat_xyzw(R=np.eye(3)), [0.0, 0.0, 0.0, 1.0], atol=1e-12)
    for bad_R in (
        np.zeros((3, 3), dtype=np.float64),
        np.diag([1.0, 1.0, -1.0]),
        np.diag([1.0, 2.0, 3.0]),
    ):
        with pytest.raises(ValueError):
            sm.strict_rotmat_to_quat_xyzw(bad_R)

    # All 4 Shepperd branches + random roundtrips
    rng = np.random.default_rng(11)
    special_rots = [
        np.eye(3),
        np.diag([1.0, -1.0, -1.0]),
        np.diag([-1.0, 1.0, -1.0]),
        np.diag([-1.0, -1.0, 1.0]),
        *[_random_so3(rng) for _ in range(20)],
    ]
    for R in special_rots:
        q = sm.strict_rotmat_to_quat_xyzw(R)
        assert abs(float(np.linalg.norm(q)) - 1.0) < 1e-12
        assert sm.geodesic_angle_deg(R, sm.quat_xyzw_to_rotmat(q)) < 1e-11

    # Hemisphere, multiplication, geodesic angle, SLERP including 180 deg singularity
    q0 = np.array([0.0, 0.0, 0.0, 1.0])
    q_neg, flipped = sm.align_quat_hemisphere(q0, -q0)
    assert flipped is True and np.allclose(q_neg, q0, atol=1e-15)
    q90 = sm.rotvec_to_quat_xyzw([0.0, 0.0, math.pi / 2.0])
    q180 = sm.rotvec_to_quat_xyzw([0.0, 0.0, math.pi])
    assert sm.quat_geodesic_angle_deg(q0, q90) == pytest.approx(90.0, abs=1e-9)
    assert sm.quat_geodesic_angle_deg(sm.quat_mul_xyzw(q90, q90), q180) < 1e-9
    q_mid = sm.quat_slerp_xyzw(q0, q180, 0.5)
    assert sm.quat_geodesic_angle_deg(q0, q_mid) == pytest.approx(90.0, abs=1e-9)
    assert sm.quat_geodesic_angle_deg(q_mid, q180) == pytest.approx(90.0, abs=1e-9)
    with pytest.raises(ValueError):
        sm.quat_slerp_xyzw(q0, q90, 1.5)


def test_rot6d_dual_threshold_and_batch() -> None:
    # GPT P0-01 / P1-01 dual threshold: norm_eps=1e-8 accepts 1e-7 orthogonal col, collinear_eps=1e-6 rejects near-collinear
    R_ok = sm.rot6d_col_major_to_rotmat([1e-7, 0.0, 0.0, 0.0, 1.0, 0.0], norm_eps=1e-8, collinear_eps=1e-6)
    assert np.allclose(R_ok, np.eye(3), atol=1e-12)

    for bad_rot6d in (
        [1.0, 0.0, 0.0, 1.0, 1e-7, 0.0],
        [1.0, 0.0, 0.0, 1.0, -1e-7, 0.0],
        [1.0, 0.0, 0.0, 2.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, 1.0, 0.0],
        ["1", "0", "0", "0", "1", "0"],
        np.ma.masked_array([1.0, 0.0, 0.0, 0.0, 1.0, 0.0], mask=[0, 0, 0, 0, 0, 0]),
        np.array([1.0 + 1j, 0.0, 0.0, 0.0, 1.0, 0.0]),
        [True, 0.0, 0.0, 0.0, 1.0, 0.0],
    ):
        with pytest.raises(ValueError):
            sm.rot6d_col_major_to_rotmat(bad_rot6d, norm_eps=1e-8, collinear_eps=1e-6)

    rng = np.random.default_rng(19)
    Rs = np.stack([_random_so3(rng) for _ in range(12)], axis=0)
    r6 = np.stack([sm.rotmat_to_rot6d_col_major(R) for R in Rs], axis=0)
    Rs_back = sm.rot6d_col_major_to_rotmat_batch(r6)
    assert np.max(sm.geodesic_angle_deg_batch(Rs, Rs_back)) < 1e-11
    with pytest.raises(ValueError):
        sm.rot6d_col_major_to_rotmat_batch(r6 * 1.1, input_ortho_tol=1e-3)


def test_se3_transforms_pose9d_and_errors() -> None:
    rng = np.random.default_rng(23)
    T = _random_se3(rng)
    T_inv = sm.invert_validated_se3(T)
    assert np.allclose(T @ T_inv, np.eye(4), atol=1e-12)
    assert np.allclose(sm.invert_se3(T), T_inv, atol=1e-15)

    p9 = sm.se3_to_pose9d_col_major(T)
    T_back = sm.pose9d_col_major_to_se3(p9)
    err = sm.se3_error(T, T_back)
    assert err["pos_err_m"] < 1e-14 and err["pos_err_mm"] < 1e-11 and err["rot_err_deg"] < 1e-11

    # Pass-through of dual thresholds in pose9d_col_major_to_se3
    with pytest.raises(ValueError):
        sm.pose9d_col_major_to_se3([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1e-7, 0.0], norm_eps=1e-8, collinear_eps=1e-6)

    dT = sm.delta_se3_from_axis_angle([0.0, 1.0, 0.0], 30.0, [0.1, -0.2, 0.3])
    e2 = sm.se3_error(np.eye(4), dT)
    assert e2["rot_err_deg"] == pytest.approx(30.0, abs=1e-11)
    assert e2["pos_err_m"] == pytest.approx(math.sqrt(0.01 + 0.04 + 0.09), abs=1e-12)

    q = sm.strict_rotmat_to_quat_xyzw(T[:3, :3])
    T_pose = sm.pose_to_se3(T[:3, 3], q)
    assert sm.se3_error(T, T_pose)["rot_err_deg"] < 1e-11

    bad_bottom = T.copy()
    bad_bottom[3, 3] = 2.0
    with pytest.raises(ValueError):
        sm.validate_se3(bad_bottom)
    bad_refl = np.eye(4)
    bad_refl[2, 2] = -1.0
    with pytest.raises(ValueError):
        sm.validate_se3(bad_refl)


def test_se3_math_zero_heavy_dependencies_ast() -> None:
    pkg_dir = Path(__file__).resolve().parents[1]
    banned = {"torch", "lerobot", "scipy", "cv2", "yaml", "rclpy", "aiohttp", "pickle", "verification", "common"}
    for py_file in sorted(pkg_dir.glob("*.py")):
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name.split(".")[0] not in banned, f"Banned import {alias.name} in {py_file}"
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert node.module.split(".")[0] not in banned, f"Banned import {node.module} in {py_file}"
