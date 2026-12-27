"""Unit tests for the pure-NumPy L0 ``se3_math`` package."""

from __future__ import annotations

import ast
from dataclasses import FrozenInstanceError
import math
from pathlib import Path
import re

import numpy as np
import pytest

import se3_math as sm
import se3_math.quaternion as sm_quat


def _random_so3(rng: np.random.Generator) -> np.ndarray:
    axis = rng.normal(size=3)
    while float(np.linalg.norm(axis)) < 1e-6:
        axis = rng.normal(size=3)
    angle = float(rng.uniform(-math.pi, math.pi))
    return sm.axis_angle_to_rotmat(axis, angle)


def _random_se3(rng: np.random.Generator) -> np.ndarray:
    return sm.make_validated_se3(_random_so3(rng), rng.uniform(-2.0, 2.0, size=3))


def test_validators_booleans_scalars_bounds_and_arrays() -> None:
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
    sm.reject_booleans([1, 2.5, np.int64(3), np.array([4.0, 5.0])])

    assert sm.as_strict_bool(True) is True
    assert sm.as_strict_bool(False, "flag") is False
    for not_strict_bool in (0, 1, 1.0, "true", None, np.bool_(True), np.bool_(False), np.array(True)):
        with pytest.raises(ValueError):
            sm.as_strict_bool(not_strict_bool, "flag")

    assert sm.as_finite_float(3) == 3.0
    assert sm.as_finite_float(np.float32(1.5), "a") == pytest.approx(1.5)
    assert sm.as_finite_float(np.array(2.25), "a") == pytest.approx(2.25)
    assert sm.as_finite_float(2.0, "a", min_val=2.0, max_val=2.0) == 2.0
    with pytest.raises(ValueError):
        sm.as_finite_float(1.99, "a", min_val=2.0)
    with pytest.raises(ValueError):
        sm.as_finite_float(2.01, "a", max_val=2.0)
    with pytest.raises(ValueError):
        sm.as_finite_float(2.0, "a", min_val=3.0, max_val=1.0)
    with pytest.raises(ValueError):
        sm.as_finite_float(2.0, "a", min_val=True)  # type: ignore[arg-type]

    for bad_f in (
        True,
        np.bool_(False),
        np.timedelta64(1, "s"),
        np.datetime64("2026-01-01"),
        1 + 0j,
        np.complex128(1 + 2j),
        "1.0",
        b"1.0",
        bytearray(b"1.0"),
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

    assert sm.as_finite_int(7) == 7
    assert sm.as_finite_int(np.int32(-4), "i", min_val=-4, max_val=0) == -4
    assert sm.as_positive_int(1) == 1
    assert sm.as_positive_int(np.int64(42), "count") == 42
    for non_pos in (0, -1, -100):
        with pytest.raises(ValueError):
            sm.as_positive_int(non_pos, "count")
    with pytest.raises(ValueError):
        sm.as_finite_int(5, "i", min_val=6)
    with pytest.raises(ValueError):
        sm.as_finite_int(5, "i", max_val=4)
    with pytest.raises(ValueError):
        sm.as_finite_int(5, "i", min_val=6, max_val=4)
    for bad_i in (True, np.bool_(True), 1.0, np.float64(2.0), "3", 1 + 0j, np.array(1), np.ma.masked, None):
        with pytest.raises(ValueError):
            sm.as_finite_int(bad_i, "bad_i")

    assert sm.bound_scalar(0.5, 0.0, 1.0) == 0.5
    assert sm.bound_scalar(-2.0, 0.0, 1.0, clip=True) == 0.0
    assert sm.bound_scalar(5.0, 0.0, 1.0, clip=True) == 1.0
    assert sm.bound_scalar(1.0, 1.0, 1.0, clip=False) == 1.0
    with pytest.raises(ValueError):
        sm.bound_scalar(1.01, 0.0, 1.0, clip=False)
    with pytest.raises(ValueError):
        sm.bound_scalar(0.5, 2.0, 1.0, clip=True)
    with pytest.raises(ValueError):
        sm.bound_scalar(0.5, 0.0, 1.0, clip=1)  # type: ignore[arg-type]

    v = sm.as_finite_vec([1, 2.5, -3], 3, "v")
    assert v.dtype == np.float64 and v.flags.writeable and np.allclose(v, [1.0, 2.5, -3.0])
    v_ro = sm.as_finite_vec(v, 3, "v_ro", read_only=True)
    assert not v_ro.flags.writeable
    assert v.flags.writeable
    with pytest.raises(ValueError):
        v_ro[0] = 9.0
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

    arr = sm.as_float_array(np.array([[1, 2], [3, 4]], dtype=object), (2, 2), "arr", read_only=True)
    assert arr.shape == (2, 2) and arr.dtype == np.float64 and not arr.flags.writeable
    for bad_arr in (
        np.ma.masked_array(np.eye(2), mask=np.zeros((2, 2), dtype=bool)),
        [[True, 0.0], [0.0, 1.0]],
        [["1", "0"], ["0", "1"]],
        np.array([[1 + 0j, 0], [0, 1]]),
        np.array([[1.0, float("nan")], [0.0, 1.0]]),
        [1.0, 2.0, 3.0],
    ):
        with pytest.raises(ValueError):
            sm.as_float_array(bad_arr, (2, 2), "bad_arr")


def test_real_numeric_array_and_freeze_array() -> None:
    src = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float64)
    view = sm.as_real_numeric_array(src, "src", ndim=2, dtype=np.float64, copy=False, read_only=False)
    assert view is src and view.flags.writeable

    ro = sm.as_real_numeric_array(src, "src", ndim=2, dtype=np.float64, copy=False, read_only=True)
    assert not ro.flags.writeable
    assert src.flags.writeable
    src_orig_00 = float(src[0, 0])
    src[0, 0] = 99.0
    assert ro[0, 0] == src_orig_00
    src[0, 0] = src_orig_00

    u8 = np.zeros((4, 4, 3), dtype=np.uint8)
    kept = sm.as_real_numeric_array(u8, "img", ndim=3, dtype=None)
    assert kept.dtype == np.uint8

    frozen_f32 = sm.freeze_array([1, 2, 3], dtype=np.float32)
    assert frozen_f32.dtype == np.float32 and not frozen_f32.flags.writeable
    with pytest.raises(ValueError):
        frozen_f32[0] = 0.0

    with pytest.raises(ValueError):
        sm.as_real_numeric_array(src, "src", ndim=3)
    # NaN in float input must not silently cast to 0 when target dtype is integer
    with pytest.raises(ValueError):
        sm.as_real_numeric_array(np.array([1.0, float("nan")]), "nan_to_int", dtype=np.int64)
    # Overflow during float64 -> float32 downcast must fail closed
    with pytest.raises(ValueError):
        sm.as_real_numeric_array(np.array([1e100], dtype=np.float64), "overflow_f32", dtype=np.float32)

    for bad in (
        True,
        np.array([True, False]),
        np.ma.masked_array([1.0, 2.0], mask=[False, True]),
        [np.ma.masked_array([1.0], mask=[True])],
        np.array([1.0, 2.0], dtype=object),
        np.array([1.0 + 2.0j]),
        ["1.0", "2.0"],
        [[1.0, 2.0], [3.0]],
        np.array([1.0, float("inf")]),
    ):
        with pytest.raises(ValueError):
            sm.as_real_numeric_array(bad, "bad")


def test_monotonic_piecewise_linear_1d_increasing_and_decreasing() -> None:
    inc = sm.MonotonicPiecewiseLinear1D.from_knots(
        [(0.0, 10.0), (5.0, 20.0), (10.0, 50.0)],
        name="inc_curve",
        x_bounds=(-1.0, 12.0),
        min_y=0.0,
    )
    assert not inc.decreasing
    assert (inc.x_min, inc.x_max, inc.y_min, inc.y_max, inc.y_span) == (0.0, 10.0, 10.0, 50.0, 40.0)
    assert inc.eval_y(2.5) == pytest.approx(15.0)
    assert inc.eval_x(35.0) == pytest.approx(7.5)
    assert inc.eval_normalized_01(0.0) == 0.0
    assert inc.eval_normalized_01(10.0) == 1.0
    assert inc.eval_normalized_01(5.0) == pytest.approx(0.25)
    assert inc.eval_x_from_normalized_01(0.0) == 0.0
    assert inc.eval_x_from_normalized_01(1.0) == 10.0
    assert inc.eval_x_from_normalized_01(0.25) == pytest.approx(5.0)
    for x_sample in np.linspace(0.0, 10.0, 41):
        u = inc.eval_normalized_01(float(x_sample))
        assert inc.eval_x_from_normalized_01(u) == pytest.approx(float(x_sample), abs=1e-12)
        assert inc.eval_x(inc.eval_y(float(x_sample))) == pytest.approx(float(x_sample), abs=1e-12)

    dec = sm.MonotonicPiecewiseLinear1D.from_knots(
        ((0.0, 0.0900), (150.0, 0.0525), (250.0, 0.0225), (360.0, 0.0000)),
        name="dec_curve",
        x_bounds=(0.0, 360.0),
        min_y=0.0,
    )
    assert dec.decreasing
    assert (dec.x_min, dec.x_max, dec.y_min, dec.y_max, dec.y_span) == (0.0, 360.0, 0.0, 0.09, 0.09)
    assert dec.eval_y(0.0) == 0.09
    assert dec.eval_y(360.0) == 0.0
    assert dec.eval_y(150.0) == pytest.approx(0.0525)
    assert dec.eval_y(-3.0, tol=5.0) == 0.09
    assert dec.eval_y(364.0, tol=5.0) == 0.0
    assert dec.eval_y(-50.0, clip=True) == 0.09
    assert dec.eval_y(500.0, clip=True) == 0.0
    with pytest.raises(ValueError):
        dec.eval_y(-5.1, tol=5.0)
    with pytest.raises(ValueError):
        dec.eval_y(365.1, tol=5.0)

    assert dec.eval_normalized_01(0.0) == 1.0
    assert dec.eval_normalized_01(360.0) == 0.0
    assert dec.eval_normalized_01(-2.0, tol=5.0) == 1.0
    assert dec.eval_normalized_01(362.0, tol=5.0) == 0.0
    assert dec.eval_x(0.0) == 360.0
    assert dec.eval_x(0.09) == 0.0
    assert dec.eval_x(0.0525) == pytest.approx(150.0)
    assert dec.eval_x(-0.1, clip=True) == 360.0
    assert dec.eval_x(0.5, clip=True) == 0.0
    assert dec.eval_x_from_normalized_01(0.0) == 360.0
    assert dec.eval_x_from_normalized_01(1.0) == 0.0
    assert dec.eval_x_from_normalized_01(0.25) == pytest.approx(250.0)
    assert dec.eval_x_from_normalized_01(-0.5, clip=True) == 360.0
    assert dec.eval_x_from_normalized_01(1.5, clip=True) == 0.0
    with pytest.raises(ValueError):
        dec.eval_x_from_normalized_01(1.01, clip=False)
    for x_sample in np.linspace(0.0, 360.0, 73):
        u = dec.eval_normalized_01(float(x_sample))
        assert dec.eval_x_from_normalized_01(u) == pytest.approx(float(x_sample), abs=1e-11)
        assert dec.eval_x(dec.eval_y(float(x_sample))) == pytest.approx(float(x_sample), abs=1e-11)

    # Exact endpoint pinning on non-dyadic rational y values + immutability / hashing
    tricky = sm.MonotonicPiecewiseLinear1D(np.array([[0.0, 0.1], [1.0, 0.2], [3.0, 0.7]], dtype=np.float64))
    assert tricky.eval_normalized_01(0.0) == 0.0
    assert tricky.eval_normalized_01(3.0) == 1.0
    assert hash(tricky) == hash(sm.MonotonicPiecewiseLinear1D.from_knots([(0.0, 0.1), (1.0, 0.2), (3.0, 0.7)]))
    with pytest.raises(FrozenInstanceError):
        tricky.x_min = -1.0  # type: ignore[misc]

    for bad_knots in (
        [(0.0, 1.0)],
        [(0.0, 1.0), (0.0, 2.0)],
        [(1.0, 1.0), (0.0, 2.0)],
        [(0.0, 1.0), (1.0, 1.0)],
        [(0.0, 1.0), (1.0, 3.0), (2.0, 2.0)],
        [(0.0, 3.0), (1.0, 1.0), (2.0, 2.0)],
        [(True, 1.0), (2.0, 3.0)],
    ):
        with pytest.raises(ValueError):
            sm.MonotonicPiecewiseLinear1D.from_knots(bad_knots)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        sm.MonotonicPiecewiseLinear1D.from_knots([(0.0, 1.0), (5.0, 2.0)], x_bounds=(0.0, 4.0))
    with pytest.raises(ValueError):
        sm.MonotonicPiecewiseLinear1D.from_knots([(0.0, -0.1), (5.0, 2.0)], min_y=0.0)


def test_optical_frames_conversions_and_gimbal_poles() -> None:
    assert not sm.R_FLU_FROM_OPTICAL_ZERO.flags.writeable
    # +Z_opt -> +X_flu, +X_opt -> -Y_flu, +Y_opt -> -Z_flu
    assert np.allclose(sm.R_FLU_FROM_OPTICAL_ZERO @ [0.0, 0.0, 1.0], [1.0, 0.0, 0.0])
    assert np.allclose(sm.R_FLU_FROM_OPTICAL_ZERO @ [1.0, 0.0, 0.0], [0.0, -1.0, 0.0])
    assert np.allclose(sm.R_FLU_FROM_OPTICAL_ZERO @ [0.0, 1.0, 0.0], [0.0, 0.0, -1.0])
    assert np.allclose(sm.optical_angles_to_rotmat(0.0, 0.0, 0.0), sm.R_FLU_FROM_OPTICAL_ZERO, atol=1e-15)

    # Negative elevation looks downward (-Z_flu); positive yaw swings +Z_opt left (+Y_flu)
    R_down = sm.optical_angles_to_rotmat(-30.0, 20.0, 0.0)
    z_opt_in_flu = R_down[:, 2]
    assert z_opt_in_flu[2] == pytest.approx(-0.5, abs=1e-12)
    assert z_opt_in_flu[1] > 0.0

    rng = np.random.default_rng(31)
    for _ in range(30):
        el = float(rng.uniform(-85.0, 85.0))
        yaw = float(rng.uniform(-179.0, 179.0))
        roll = float(rng.uniform(-179.0, 179.0))
        R = sm.optical_angles_to_rotmat(el, yaw, roll)
        el_b, yaw_b, roll_b = sm.rotmat_to_optical_angles_deg(R)
        assert el_b == pytest.approx(el, abs=1e-11)
        assert yaw_b == pytest.approx(yaw, abs=1e-11)
        assert roll_b == pytest.approx(roll, abs=1e-11)
        assert sm.geodesic_angle_deg(R, sm.optical_angles_to_rotmat(el_b, yaw_b, roll_b)) < 1e-11

    for pole_el in (-90.0, 90.0):
        for roll in (0.0, 27.5):
            R_pole = sm.optical_angles_to_rotmat(pole_el, -42.0, roll)
            el_b, yaw_b, roll_b = sm.rotmat_to_optical_angles_deg(R_pole)
            assert el_b == pytest.approx(pole_el, abs=1e-11)
            assert sm.geodesic_angle_deg(R_pole, sm.optical_angles_to_rotmat(el_b, yaw_b, roll_b)) < 1e-11

    with pytest.raises(ValueError):
        sm.optical_angles_to_rotmat(True, 0.0, 0.0)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        sm.rotmat_to_optical_angles_deg(np.diag([1.0, 1.0, -1.0]))


def test_rotation_matrix_validation_projection_slerp_and_geodesic() -> None:
    R = sm.rpy_to_rotmat(0.3, -0.4, 0.8)
    Rc = sm.validate_rotation_matrix(R)
    assert np.allclose(Rc, R, atol=1e-15)
    Rc[0, 0] = 999.0
    assert R[0, 0] != 999.0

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

    rng = np.random.default_rng(17)
    noisy = 1.15 * R + rng.normal(scale=0.02, size=(3, 3))
    R_proj = sm.project_to_so3(noisy)
    sm.validate_rotation_matrix(R_proj, atol=1e-12)
    dist_proj = float(np.linalg.norm(noisy - R_proj, ord="fro"))
    for _ in range(20):
        R_pert = R_proj @ sm.axis_angle_to_rotmat(rng.normal(size=3), 0.05)
        assert dist_proj <= float(np.linalg.norm(noisy - R_pert, ord="fro")) + 1e-12

    # Reflection matrix & rank-2 cross-covariance matrix both project to proper det=+1 SO(3)
    R_from_refl = sm.project_to_so3(np.diag([2.0, 1.5, -0.5]))
    assert np.allclose(R_from_refl, np.eye(3), atol=1e-12)
    b1, b2 = np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0])
    M_rank2 = np.outer(R @ b1, b1) + np.outer(R @ b2, b2)
    assert np.allclose(sm.project_to_so3(M_rank2), R, atol=1e-12)

    # slerp_rotmat endpoints, midpoint, small-angle copy, and 180-deg antipodal branch
    R0 = _random_so3(rng)
    R1 = R0 @ sm.axis_angle_to_rotmat([1.0, -2.0, 0.5], math.radians(80.0))
    R_s0 = sm.slerp_rotmat(R0, R1, 0.0)
    R_s1 = sm.slerp_rotmat(R0, R1, 1.0)
    R_mid = sm.slerp_rotmat(R0, R1, 0.5)
    assert R_s0 is not R0 and np.allclose(R_s0, R0, atol=1e-14)
    assert np.allclose(R_s1, R1, atol=1e-12)
    assert sm.geodesic_angle_deg(R0, R_mid) == pytest.approx(40.0, abs=1e-10)
    assert sm.geodesic_angle_deg(R_mid, R1) == pytest.approx(40.0, abs=1e-10)
    R_same = sm.slerp_rotmat(R0, R0, 0.5)
    assert R_same is not R0 and np.allclose(R_same, R0, atol=1e-15)

    R_pi_mixed = np.array([[-0.6, -0.8, 0.0], [-0.8, 0.6, 0.0], [0.0, 0.0, -1.0]], dtype=np.float64)
    R_half_raw = sm.slerp_rotmat(np.eye(3), R_pi_mixed, 0.5, canonicalize_pi_axis=False)
    R_half_canon = sm.slerp_rotmat(np.eye(3), R_pi_mixed, 0.5, canonicalize_pi_axis=True)
    assert sm.geodesic_angle_deg(np.eye(3), R_half_raw) == pytest.approx(90.0, abs=1e-11)
    assert sm.geodesic_angle_deg(R_half_raw @ R_half_raw, R_pi_mixed) < 1e-11
    assert sm.geodesic_angle_deg(R_half_canon @ R_half_canon, R_pi_mixed) < 1e-11
    assert np.allclose(R_half_canon, R_half_raw.T, atol=1e-12)

    metrics = sm.so3_orthogonality_metrics(R)
    assert metrics["orthogonality_fro_err"] < 1e-14
    assert metrics["det"] == pytest.approx(1.0, abs=1e-14)
    assert metrics["det_err"] < 1e-14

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


def test_batch_rpy_agrees_with_individual_rotations() -> None:
    angles = np.random.default_rng(23).uniform(-np.pi, np.pi, size=(64, 3))
    np.testing.assert_allclose(sm.rpy_to_rotmats(angles), [sm.rpy_to_rotmat(*row) for row in angles], atol=1e-14)
    assert sm.rpy_to_rotmats(angles[:0]).shape == (0, 3, 3)
    for invalid in ([[True, 1, 2]], [[0, 0, np.inf]], [[1, 2]], [0, 1, 2]):
        with pytest.raises(ValueError):
            sm.rpy_to_rotmats(invalid)


def test_euler_rpy_and_axis_angle_pi_hemisphere_canonicalization() -> None:
    rng = np.random.default_rng(7)
    for _ in range(25):
        r, p, y = rng.uniform([-math.pi, -1.4, -math.pi], [math.pi, 1.4, math.pi])
        R = sm.rpy_to_rotmat(r, p, y)
        rr, pp, yy = sm.rotmat_to_rpy_deg(R)
        R_back = sm.rpy_to_rotmat(math.radians(rr), math.radians(pp), math.radians(yy))
        assert sm.geodesic_angle_deg(R, R_back) < 1e-11

    for pitch_deg in (-90.0, 90.0):
        R_gl = sm.rpy_to_rotmat(0.0, math.radians(pitch_deg), math.radians(37.0))
        rr, pp, yy = sm.rotmat_to_rpy_deg(R_gl)
        assert sm.geodesic_angle_deg(R_gl, sm.rpy_to_rotmat(math.radians(rr), math.radians(pp), math.radians(yy))) < 1e-11

    assert np.allclose(sm.axis_angle_to_rotmat([0.0, 0.0, 0.0], 0.0), np.eye(3), atol=1e-15)
    with pytest.raises(ValueError):
        sm.axis_angle_to_rotmat([0.0, 0.0, 0.0], 0.1)

    R_pi_mixed = np.array([[-0.6, -0.8, 0.0], [-0.8, 0.6, 0.0], [0.0, 0.0, -1.0]], dtype=np.float64)
    axis_raw = np.array([-1.0, 2.0, 0.0], dtype=np.float64) / math.sqrt(5.0)
    rv_false = sm.rotmat_to_rotvec(R_pi_mixed, canonicalize_pi_axis=False)
    rv_true = sm.rotmat_to_rotvec(R_pi_mixed, canonicalize_pi_axis=True)
    assert np.allclose(rv_false, math.pi * axis_raw, atol=1e-12)
    assert np.allclose(rv_true, -math.pi * axis_raw, atol=1e-12)
    assert sm.geodesic_angle_deg(sm.axis_angle_to_rotmat(rv_true, float(np.linalg.norm(rv_true))), R_pi_mixed) < 1e-12


def test_quaternion_unified_norm_metrics_shepperd_and_slerp() -> None:
    assert not hasattr(sm, "normalize_quat_euclidean_xyzw")
    assert not hasattr(sm, "quat_xyzw_to_rotmat_euclidean")
    assert not hasattr(sm_quat, "normalize_quat_euclidean_xyzw")
    assert not hasattr(sm_quat, "quat_xyzw_to_rotmat_euclidean")

    q_edge_linf = [1e-12, 0.0, 0.0, 0.0]
    q_edge_l2 = [6e-13, 6e-13, 6e-13, 6e-13]

    # Default norm_metric="linf": rejects max(|q|) < zero_tol
    assert np.allclose(sm.normalize_quat_xyzw(q_edge_linf), [1.0, 0.0, 0.0, 0.0], atol=1e-15)
    assert np.allclose(sm.quat_xyzw_to_rotmat(q_edge_linf), np.diag([1.0, -1.0, -1.0]), atol=1e-12)
    with pytest.raises(ValueError, match="near-zero norm"):
        sm.normalize_quat_xyzw(q_edge_l2)
    with pytest.raises(ValueError):
        sm.quat_xyzw_to_rotmat(q_edge_l2)

    # norm_metric="l2": rejects ||q||_2 <= zero_tol
    with pytest.raises(ValueError, match="near-zero norm"):
        sm.normalize_quat_xyzw(q_edge_linf, norm_metric="l2")
    with pytest.raises(ValueError):
        sm.quat_xyzw_to_rotmat(q_edge_linf, norm_metric="l2")
    assert np.allclose(sm.normalize_quat_xyzw(q_edge_l2, norm_metric="l2"), [0.5, 0.5, 0.5, 0.5], atol=1e-15)
    assert np.allclose(
        sm.quat_xyzw_to_rotmat(q_edge_l2, norm_metric="l2"),
        sm.quat_xyzw_to_rotmat([0.5, 0.5, 0.5, 0.5]),
        atol=1e-12,
    )

    with pytest.raises(ValueError):
        sm.normalize_quat_xyzw([0.0, 0.0, 0.0, 1.0], norm_metric="l1")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        sm.normalize_quat_xyzw([0.0, 0.0, 0.0, 1.0], zero_tol=0.0)

    q_huge = sm.normalize_quat_xyzw([0.0, 0.0, 1e200, 1e200])
    assert abs(float(np.linalg.norm(q_huge)) - 1.0) < 1e-12

    assert np.allclose(sm.strict_rotmat_to_quat_xyzw(R=np.eye(3)), [0.0, 0.0, 0.0, 1.0], atol=1e-12)
    for bad_R in (
        np.zeros((3, 3), dtype=np.float64),
        np.diag([1.0, 1.0, -1.0]),
        np.diag([1.0, 2.0, 3.0]),
    ):
        with pytest.raises(ValueError):
            sm.strict_rotmat_to_quat_xyzw(bad_R)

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


def test_se3_math_zero_external_deps_zero_business_vocab_and_complete_exports() -> None:
    pkg_dir = Path(__file__).resolve().parents[3] / "core" / "se3_math"
    allowed_top_imports = {
        "__future__",
        "dataclasses",
        "math",
        "typing",
        "numpy",
        "se3_math",
    }
    forbidden_vocab_re = re.compile(
        r"(pika|autolife|lerobot|(?<![a-z0-9_])c1(?![a-z0-9_])|stage|310|urdf|umi|rclpy|opencv|cv2|link_|joint_)",
        re.IGNORECASE,
    )

    submodule_exports: set[str] = set()
    py_files = sorted(pkg_dir.glob("*.py"))
    assert len(py_files) == 10

    for py_file in py_files:
        src = py_file.read_text(encoding="utf-8")
        match = forbidden_vocab_re.search(src)
        assert match is None, f"Forbidden hardware/business term {match.group(0)!r} in {py_file.name}"

        tree = ast.parse(src, filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".")[0]
                    assert top in allowed_top_imports, f"Disallowed import {alias.name} in {py_file.name}"
            elif isinstance(node, ast.ImportFrom) and node.module:
                top = node.module.split(".")[0]
                assert top in allowed_top_imports, f"Disallowed import {node.module} in {py_file.name}"

        if py_file.name != "__init__.py":
            mod_name = f"se3_math.{py_file.stem}"
            mod = __import__(mod_name, fromlist=["__all__"])
            submodule_exports.update(mod.__all__)

    assert list(sm.__all__) == sorted(sm.__all__)
    assert set(sm.__all__) == submodule_exports
    for sym in sm.__all__:
        assert hasattr(sm, sym), f"Missing exported symbol {sym}"


def test_mean_se3_projects_rotation_and_averages_translation() -> None:
    poses = [
        sm.delta_se3_from_axis_angle([0, 0, 1], 170, [1, 2, 3]),
        sm.delta_se3_from_axis_angle([0, 0, 1], -170, [3, 0, 1]),
    ]
    expected = sm.delta_se3_from_axis_angle([0, 0, 1], 180, [2, 1, 2])
    np.testing.assert_allclose(sm.mean_se3(poses), expected, atol=1e-12)
    for invalid in ([], [np.zeros((4, 4))], [np.eye(4), expected]):
        with pytest.raises(ValueError):
            sm.mean_se3(invalid)
