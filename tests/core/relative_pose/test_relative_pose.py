"""Unit tests for pure L0 ``relative_pose`` geometric operators and dependency/vocabulary hygiene."""

from __future__ import annotations

import ast
import math
from pathlib import Path
import sys

import numpy as np
import pytest

import relative_pose as rp
import rigid_body as rb
import se3_math as sm

EXP_ROOT = Path(__file__).resolve().parents[3]


def _random_so3(rng: np.random.Generator) -> np.ndarray:
    axis = rng.normal(size=3)
    while float(np.linalg.norm(axis)) < 1e-6:
        axis = rng.normal(size=3)
    return sm.axis_angle_to_rotmat(axis, float(rng.uniform(-math.pi, math.pi)))


def _random_se3(rng: np.random.Generator) -> np.ndarray:
    return sm.make_validated_se3(_random_so3(rng), rng.uniform(-1.5, 1.5, size=3))


def _pack_bimanual_20d(
    pose9d_left: np.ndarray,
    scalars_left: np.ndarray,
    pose9d_right: np.ndarray,
    scalars_right: np.ndarray,
) -> np.ndarray:
    n = pose9d_left.shape[0]
    out = np.empty((n, 20), dtype=np.float64)
    out[:, 0:9] = pose9d_left
    out[:, 9] = scalars_left
    out[:, 10:19] = pose9d_right
    out[:, 19] = scalars_right
    return out


def test_pose_delta_world_invariance_and_terminal_padding() -> None:
    rng = np.random.default_rng(201)
    assert rp.IDENTITY_POSE9D_F32.dtype == np.float32
    assert rp.IDENTITY_POSE9D_F64.dtype == np.float64
    assert rp.IDENTITY_POSE9D_F32.shape == (9,) and not rp.IDENTITY_POSE9D_F32.flags.writeable
    assert rp.IDENTITY_POSE9D_F64.shape == (9,) and not rp.IDENTITY_POSE9D_F64.flags.writeable

    T0 = _random_se3(rng)
    T1 = _random_se3(rng)
    assert np.array_equal(rp.compute_local_delta_se3(T0, T0), np.eye(4, dtype=np.float64))

    dT = rp.compute_local_delta_se3(T0, T1)
    err = sm.se3_error(T0 @ dT, T1)
    assert err["pos_err_m"] < 1e-13 and err["rot_err_deg"] < 1e-11

    T_world_shift = _random_se3(rng)
    dT_shifted = rp.compute_local_delta_se3(T_world_shift @ T0, T_world_shift @ T1)
    err_inv = sm.se3_error(dT, dT_shifted)
    assert err_inv["pos_err_m"] < 1e-13 and err_inv["rot_err_deg"] < 1e-11

    L = 14
    traj = [_random_se3(rng) for _ in range(L)]
    traj_shifted = [T_world_shift @ T for T in traj]

    step_9d = rp.encode_step_deltas_pose9d(traj)
    step_9d_arr = rp.encode_step_deltas_pose9d(np.stack(traj, axis=0))
    step_9d_shifted = rp.encode_step_deltas_pose9d(traj_shifted)
    assert step_9d.shape == (L, 9) and step_9d.dtype == np.float64
    assert np.array_equal(step_9d, step_9d_arr)
    assert np.array_equal(step_9d[-1], rp.IDENTITY_POSE9D_F64)
    assert np.allclose(step_9d, step_9d_shifted, atol=1e-12)

    chunk_9d = rp.encode_chunk_anchored_deltas_pose9d(traj, start_idx=4, chunk_size=18)
    chunk_9d_shifted = rp.encode_chunk_anchored_deltas_pose9d(traj_shifted, start_idx=4, chunk_size=18)
    assert chunk_9d.shape == (18, 9) and chunk_9d.dtype == np.float64
    assert np.allclose(chunk_9d, chunk_9d_shifted, atol=1e-12)
    for k in range(L - 1 - 4, 18):
        assert np.array_equal(chunk_9d[k], chunk_9d[L - 1 - 4])

    terminal_chunk = rp.encode_chunk_anchored_deltas_pose9d(traj, start_idx=L - 1, chunk_size=5)
    assert np.array_equal(terminal_chunk, np.broadcast_to(rp.IDENTITY_POSE9D_F64, (5, 9)))

    with pytest.raises(ValueError):
        rp.encode_step_deltas_pose9d([T0])
    with pytest.raises(ValueError):
        rp.encode_step_deltas_pose9d(T0)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        rp.encode_step_deltas_pose9d(np.ma.masked_array(np.stack(traj, axis=0)))
    with pytest.raises(ValueError):
        rp.encode_chunk_anchored_deltas_pose9d(traj, start_idx=-1, chunk_size=4)
    with pytest.raises(ValueError):
        rp.encode_chunk_anchored_deltas_pose9d(traj, start_idx=L, chunk_size=4)
    with pytest.raises(ValueError):
        rp.encode_chunk_anchored_deltas_pose9d(traj, start_idx=True, chunk_size=4)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        rp.encode_chunk_anchored_deltas_pose9d(traj, start_idx=0, chunk_size=0)


def test_chunk_composition_2d_3d_roundtrip_and_unbounded_scalars() -> None:
    rng = np.random.default_rng(202)
    L = 16
    Tl = [_random_se3(rng) for _ in range(L)]
    Tr = [_random_se3(rng) for _ in range(L)]
    # Arbitrary unbounded signed scalars verify zero hardware range clamp coupling
    sl = np.linspace(-15.25, 42.75, L, dtype=np.float64)
    sr = np.linspace(108.0, -3.5, L, dtype=np.float64)

    step_l = rp.encode_step_deltas_pose9d(Tl)
    step_r = rp.encode_step_deltas_pose9d(Tr)
    target_sl = np.array([sl[min(t + 1, L - 1)] for t in range(L)], dtype=np.float64)
    target_sr = np.array([sr[min(t + 1, L - 1)] for t in range(L)], dtype=np.float64)
    steps_20d = _pack_bimanual_20d(step_l, target_sl, step_r, target_sr)

    start_idx, chunk_size = 3, 22
    direct_chunk = _pack_bimanual_20d(
        rp.encode_chunk_anchored_deltas_pose9d(Tl, start_idx=start_idx, chunk_size=chunk_size),
        np.array([sl[min(start_idx + k + 1, L - 1)] for k in range(chunk_size)], dtype=np.float64),
        rp.encode_chunk_anchored_deltas_pose9d(Tr, start_idx=start_idx, chunk_size=chunk_size),
        np.array([sr[min(start_idx + k + 1, L - 1)] for k in range(chunk_size)], dtype=np.float64),
    )

    padded_steps = np.stack([steps_20d[min(start_idx + k, L - 1)] for k in range(chunk_size)], axis=0)
    composed = rp.compose_bimanual_20d_step_to_chunk_anchored(padded_steps)
    assert composed.shape == (chunk_size, 20) and composed.dtype == np.float64
    assert np.allclose(composed, direct_chunk, atol=1e-12)
    assert np.array_equal(composed[:, 9], padded_steps[:, 9])
    assert np.array_equal(composed[:, 19], padded_steps[:, 19])

    decomposed = rp.decompose_bimanual_20d_chunk_to_step_deltas(composed)
    assert decomposed.shape == (chunk_size, 20) and decomposed.dtype == np.float64
    assert np.allclose(decomposed, padded_steps, atol=1e-12)
    assert np.array_equal(decomposed[:, 9], composed[:, 9])
    assert np.array_equal(decomposed[:, 19], composed[:, 19])

    # 3D batch roundtrip (B, K, 20)
    padded_steps_b2 = np.stack([steps_20d[min(1 + k, L - 1)] for k in range(chunk_size)], axis=0)
    batch_steps = np.stack([padded_steps, padded_steps_b2], axis=0)
    batch_composed = rp.compose_bimanual_20d_step_to_chunk_anchored(batch_steps)
    assert batch_composed.shape == (2, chunk_size, 20)
    assert np.allclose(batch_composed[0], composed, atol=1e-15)
    assert np.allclose(batch_composed[1], rp.compose_bimanual_20d_step_to_chunk_anchored(padded_steps_b2), atol=1e-15)

    batch_decomposed = rp.decompose_bimanual_20d_chunk_to_step_deltas(batch_composed)
    assert batch_decomposed.shape == (2, chunk_size, 20)
    assert np.allclose(batch_decomposed, batch_steps, atol=1e-12)

    for fn in (rp.compose_bimanual_20d_step_to_chunk_anchored, rp.decompose_bimanual_20d_chunk_to_step_deltas):
        with pytest.raises(ValueError):
            fn(np.zeros((0, 20), dtype=np.float64))
        with pytest.raises(ValueError):
            fn(np.zeros((4, 19), dtype=np.float64))
        with pytest.raises(ValueError):
            fn(np.ones((2, 20), dtype=bool))
        with pytest.raises(ValueError):
            fn(np.ma.masked_array(padded_steps, mask=np.zeros_like(padded_steps, dtype=bool)))
        bad_nan = padded_steps.copy()
        bad_nan[0, 9] = float("nan")
        with pytest.raises(ValueError):
            fn(bad_nan)


def test_frame_projection_and_inter_hand_reference_cancellation() -> None:
    rng = np.random.default_rng(203)
    T_ref = _random_se3(rng)
    T_tgt = _random_se3(rng)
    T_shift = _random_se3(rng)

    assert np.array_equal(rp.express_pose_in_reference(T_ref, T_ref), np.eye(4, dtype=np.float64))
    T_local = rp.express_pose_in_reference(T_ref, T_tgt)
    T_local_shifted = rp.express_pose_in_reference(T_shift @ T_ref, T_shift @ T_tgt)
    assert sm.se3_error(T_local, T_local_shifted)["pos_err_m"] < 1e-13
    T_world_back = rp.map_reference_pose_to_world(T_ref, T_local)
    err_rt = sm.se3_error(T_world_back, T_tgt)
    assert err_rt["pos_err_m"] < 1e-13 and err_rt["rot_err_deg"] < 1e-11

    I_left, T_lr = rp.express_bimanual_in_inter_hand_frame(T_ref, T_tgt)
    assert np.array_equal(I_left, np.eye(4, dtype=np.float64))
    _, T_lr_shifted = rp.express_bimanual_in_inter_hand_frame(T_shift @ T_ref, T_shift @ T_tgt)
    assert sm.se3_error(T_lr, T_lr_shifted)["pos_err_m"] < 1e-13

    # Initial-anchored trajectory projection + world frame cancellation + step-delta closure
    N = 15
    Tl = [_random_se3(rng) for _ in range(N)]
    Tr = [_random_se3(rng) for _ in range(N)]
    rel_l = rp.express_trajectory_from_initial(Tl)
    rel_l_shifted = rp.express_trajectory_from_initial([T_shift @ T for T in Tl])
    assert len(rel_l) == N
    assert np.array_equal(rel_l[0], np.eye(4, dtype=np.float64))
    assert len(rp.express_trajectory_from_initial([Tl[0]])) == 1
    step_l_9d = rp.encode_step_deltas_pose9d(Tl)
    for t in range(N):
        assert sm.se3_error(rel_l[t], rel_l_shifted[t])["pos_err_m"] < 1e-13
        if t < N - 1:
            dT_t = sm.pose9d_col_major_to_se3(step_l_9d[t])
            err_close = sm.se3_error(rel_l[t] @ dT_t, rel_l[t + 1])
            assert err_close["pos_err_m"] < 1e-12 and err_close["rot_err_deg"] < 1e-10

    # Batch 20D inter-hand algebraic elimination: two arbitrary time-varying reference frames cancel
    sl = rng.uniform(-5.0, 5.0, size=N)
    sr = rng.uniform(-10.0, 10.0, size=N)
    states_ref_a = np.empty((N, 20), dtype=np.float64)
    states_ref_b = np.empty((N, 20), dtype=np.float64)
    for t in range(N):
        ref_a = _random_se3(rng)
        ref_b = _random_se3(rng)
        states_ref_a[t, 0:9] = sm.se3_to_pose9d_col_major(rp.express_pose_in_reference(ref_a, Tl[t]))
        states_ref_a[t, 9] = sl[t]
        states_ref_a[t, 10:19] = sm.se3_to_pose9d_col_major(rp.express_pose_in_reference(ref_a, Tr[t]))
        states_ref_a[t, 19] = sr[t]

        states_ref_b[t, 0:9] = sm.se3_to_pose9d_col_major(rp.express_pose_in_reference(ref_b, Tl[t]))
        states_ref_b[t, 9] = sl[t]
        states_ref_b[t, 10:19] = sm.se3_to_pose9d_col_major(rp.express_pose_in_reference(ref_b, Tr[t]))
        states_ref_b[t, 19] = sr[t]

    inter_f32_a = rp.transform_bimanual_20d_to_inter_hand(states_ref_a.astype(np.float32))
    inter_f32_b = rp.transform_bimanual_20d_to_inter_hand(states_ref_b.astype(np.float32))
    assert inter_f32_a.dtype == np.float32 and inter_f32_a.shape == (N, 20)
    assert np.array_equal(inter_f32_a[:, 0:9], np.broadcast_to(rp.IDENTITY_POSE9D_F32, (N, 9)))
    assert np.array_equal(inter_f32_a[:, 9], sl.astype(np.float32))
    assert np.array_equal(inter_f32_a[:, 19], sr.astype(np.float32))
    assert np.allclose(inter_f32_a, inter_f32_b, atol=1e-5)

    inter_f64_a = rp.transform_bimanual_20d_to_inter_hand(states_ref_a, dtype=np.float64)
    inter_f64_b = rp.transform_bimanual_20d_to_inter_hand(states_ref_b, dtype=np.float64)
    assert inter_f64_a.dtype == np.float64
    assert np.array_equal(inter_f64_a[:, 0:9], np.broadcast_to(rp.IDENTITY_POSE9D_F64, (N, 9)))
    assert np.array_equal(inter_f64_a[:, 9], sl)
    assert np.array_equal(inter_f64_a[:, 19], sr)
    assert np.allclose(inter_f64_a, inter_f64_b, atol=1e-12)

    # Inter-hand SE(3) step closure: H_{t+1} == inv(dT_L(t)) @ H_t @ dT_R(t)
    step_r_9d = rp.encode_step_deltas_pose9d(Tr)
    for t in range(N - 1):
        H_t = sm.pose9d_col_major_to_se3(inter_f64_a[t, 10:19])
        H_next = sm.pose9d_col_major_to_se3(inter_f64_a[t + 1, 10:19])
        dL = sm.pose9d_col_major_to_se3(step_l_9d[t])
        dR = sm.pose9d_col_major_to_se3(step_r_9d[t])
        err_h = sm.se3_error(sm.invert_validated_se3(dL) @ H_t @ dR, H_next)
        assert err_h["pos_err_m"] < 1e-12 and err_h["rot_err_deg"] < 1e-10

    with pytest.raises(ValueError):
        rp.transform_bimanual_20d_to_inter_hand(np.zeros((0, 20), dtype=np.float32))
    with pytest.raises(ValueError):
        rp.transform_bimanual_20d_to_inter_hand(states_ref_a, dtype=np.int32)


def test_trajectory_rollout_anchored_vs_step_delta_parity() -> None:
    rng = np.random.default_rng(204)
    T_bt_l = _random_se3(rng)
    T_bt_r = _random_se3(rng)

    # Single-step pure tool rotation leaves tool origin invariant while orbiting body frame
    T_body_0 = _random_se3(rng)
    T_tool_0 = rb.attach_distal_frame(T_body_0, T_bt_l)
    dT_pure_rot = sm.delta_se3_from_axis_angle([0.3, -0.5, 0.8], 42.0, (0.0, 0.0, 0.0))
    single = rp.apply_tool_delta_to_body(T_body_0, dT_pure_rot, T_bt_l)
    assert float(np.linalg.norm(single["T_base_tool_cmd"][:3, 3] - T_tool_0[:3, 3])) < 1e-13
    assert single["so3_metrics"]["orthogonality_fro_err"] < 1e-14
    assert single["so3_metrics"]["det_err"] < 1e-14

    # Multi-step rollout: anchored vs step-delta reproduce ground-truth tool trajectory
    L = 18
    tool_l_gt = [_random_se3(rng) for _ in range(L)]
    tool_r_gt = [_random_se3(rng) for _ in range(L)]
    start_idx, K = 2, 20

    T_body_l0 = rb.detach_distal_frame(tool_l_gt[start_idx], T_bt_l)
    T_body_r0 = rb.detach_distal_frame(tool_r_gt[start_idx], T_bt_r)

    chunk_l_9d = rp.encode_chunk_anchored_deltas_pose9d(tool_l_gt, start_idx=start_idx, chunk_size=K)
    chunk_r_9d = rp.encode_chunk_anchored_deltas_pose9d(tool_r_gt, start_idx=start_idx, chunk_size=K)
    step_l_all = rp.encode_step_deltas_pose9d(tool_l_gt)
    step_r_all = rp.encode_step_deltas_pose9d(tool_r_gt)

    dT_chunk_l = [sm.pose9d_col_major_to_se3(chunk_l_9d[k]) for k in range(K)]
    dT_chunk_r = [sm.pose9d_col_major_to_se3(chunk_r_9d[k]) for k in range(K)]
    dT_step_l = [sm.pose9d_col_major_to_se3(step_l_all[min(start_idx + k, L - 1)]) for k in range(K)]
    dT_step_r = [sm.pose9d_col_major_to_se3(step_r_all[min(start_idx + k, L - 1)]) for k in range(K)]

    ro_anchored = rp.rollout_bimanual_tool_deltas(
        T_body_l0,
        T_body_r0,
        dT_chunk_l,
        dT_chunk_r,
        T_body_from_tool_left=T_bt_l,
        T_body_from_tool_right=T_bt_r,
        anchored=True,
    )
    ro_step = rp.rollout_bimanual_tool_deltas(
        T_body_l0,
        T_body_r0,
        dT_step_l,
        dT_step_r,
        T_body_from_tool_left=T_bt_l,
        T_body_from_tool_right=T_bt_r,
        anchored=False,
    )

    for side, gt_seq in (("left", tool_l_gt), ("right", tool_r_gt)):
        assert len(ro_anchored[side]["T_base_body"]) == K + 1
        assert len(ro_anchored[side]["T_base_tool"]) == K + 1
        assert ro_anchored[side]["max_orth_err"] < 1e-12
        assert ro_anchored[side]["max_det_err"] < 1e-12
        for k in range(K):
            e_body = sm.se3_error(ro_anchored[side]["T_base_body"][k + 1], ro_step[side]["T_base_body"][k + 1])
            assert e_body["pos_err_m"] < 1e-12 and e_body["rot_err_deg"] < 1e-10
            e_gt = sm.se3_error(ro_anchored[side]["T_base_tool"][k + 1], gt_seq[min(start_idx + k + 1, L - 1)])
            assert e_gt["pos_err_m"] < 1e-12 and e_gt["rot_err_deg"] < 1e-10

    with pytest.raises(ValueError):
        rp.rollout_bimanual_tool_deltas(
            T_body_l0,
            T_body_r0,
            dT_chunk_l,
            dT_chunk_r,
            T_body_from_tool_left=T_bt_l,
            T_body_from_tool_right=T_bt_r,
            anchored=1,  # type: ignore[arg-type]
        )
    with pytest.raises(ValueError):
        rp.rollout_bimanual_tool_deltas(
            T_body_l0,
            T_body_r0,
            dT_chunk_l,
            dT_chunk_r[:-1],
            T_body_from_tool_left=T_bt_l,
            T_body_from_tool_right=T_bt_r,
        )


def test_geodesic_subdivider_bounds_collinearity_and_rollout_closure() -> None:
    rng = np.random.default_rng(205)
    T_bl_0 = _random_se3(rng)
    T_br_0 = _random_se3(rng)
    T_bt_l = sm.make_validated_se3(_random_so3(rng), np.array([0.02, -0.22, 0.08], dtype=np.float64))
    T_bt_r = sm.make_validated_se3(_random_so3(rng), np.array([-0.01, -0.24, 0.06], dtype=np.float64))

    # Case 0: Zero-motion identity subdivision collapses to a single exact substep
    traj_idle = rp.subdivide_bimanual_tool_delta(
        T_bl_0,
        T_br_0,
        1.25,
        -0.75,
        T_body_from_tool_left=T_bt_l,
        T_body_from_tool_right=T_bt_r,
    )
    assert traj_idle.num_substeps == 1
    assert traj_idle.max_body_step_m < 1e-13
    assert traj_idle.max_body_rot_deg < 1e-11
    assert traj_idle.max_scalar_step == 0.0
    assert np.array_equal(traj_idle.chunk_anchored_20d[0, 0:9], rp.IDENTITY_POSE9D_F64)
    assert np.array_equal(traj_idle.chunk_anchored_20d[0, 10:19], rp.IDENTITY_POSE9D_F64)

    # Case 1: Pure 90 deg tool rotation on right side -> stationary tool origin, circular body arc
    dT_rot90 = sm.delta_se3_from_axis_angle([0.0, 0.0, 1.0], 90.0, (0.0, 0.0, 0.0))
    traj_pivot = rp.subdivide_bimanual_tool_delta(
        T_bl_0,
        T_br_0,
        -1.2,
        0.5,
        T_body_from_tool_left=T_bt_l,
        T_body_from_tool_right=T_bt_r,
        dT_tool_right=dT_rot90,
        scalar_left_target=-1.2,
        scalar_right_target=2.3,
        max_body_substep_m=0.008,
        max_rot_substep_deg=2.5,
        max_scalar_substep=0.15,
    )
    assert traj_pivot.num_substeps >= 36
    assert traj_pivot.max_body_step_m <= 0.008 + 1e-9
    assert traj_pivot.max_body_rot_deg <= 2.5 + 1e-9
    assert traj_pivot.max_scalar_step <= 0.15 + 1e-9
    assert traj_pivot.total_body_chord_m["right"] > 0.30
    assert traj_pivot.total_body_arc_m["right"] > traj_pivot.total_body_chord_m["right"]
    assert traj_pivot.total_tool_chord_m["right"] < 1e-12
    assert traj_pivot.max_tool_line_deviation_m["right"] < 1e-12

    # Case 2: Coupled 3D translation + rotation with explicit 180 deg rotvec disambiguation
    rv_l = np.array([0.0, 0.0, math.pi], dtype=np.float64)
    dT_l = sm.make_validated_se3(sm.axis_angle_to_rotmat([0.0, 0.0, 1.0], math.pi), [0.12, -0.09, 0.06])
    dT_r = sm.delta_se3_from_axis_angle([0.5, -0.2, 0.8], -65.0, (-0.08, 0.11, -0.05))
    traj = rp.subdivide_bimanual_tool_delta(
        T_bl_0,
        T_br_0,
        10.0,
        -20.0,
        T_body_from_tool_left=T_bt_l,
        T_body_from_tool_right=T_bt_r,
        dT_tool_left=dT_l,
        rotvec_tool_left=rv_l,
        dT_tool_right=dT_r,
        scalar_left_target=14.0,
        scalar_right_target=-25.0,
        max_body_substep_m=0.010,
        max_rot_substep_deg=3.0,
        max_scalar_substep=0.25,
    )
    K = traj.num_substeps
    assert traj.max_body_step_m <= 0.010 + 1e-9
    assert traj.max_body_rot_deg <= 3.0 + 1e-9
    assert traj.max_scalar_step <= 0.25 + 1e-9
    assert traj.max_tool_line_deviation_m["left"] < 1e-13
    assert traj.max_tool_line_deviation_m["right"] < 1e-13
    assert not traj.alphas.flags.writeable
    assert not traj.chunk_anchored_20d.flags.writeable
    assert not traj.step_deltas_20d.flags.writeable
    assert not traj.scalar_targets["left"].flags.writeable
    assert not traj.scalar_targets["right"].flags.writeable

    # Step deltas compose back to chunk_anchored_20d
    recomposed = rp.compose_bimanual_20d_step_to_chunk_anchored(traj.step_deltas_20d)
    assert np.allclose(recomposed, traj.chunk_anchored_20d, atol=1e-12)

    # Rollout closure against subdivided body/tool target sequences
    ro = rp.rollout_bimanual_tool_deltas(
        T_bl_0,
        T_br_0,
        [sm.pose9d_col_major_to_se3(traj.step_deltas_20d[k, 0:9]) for k in range(K)],
        [sm.pose9d_col_major_to_se3(traj.step_deltas_20d[k, 10:19]) for k in range(K)],
        T_body_from_tool_left=T_bt_l,
        T_body_from_tool_right=T_bt_r,
        anchored=False,
    )
    for side in ("left", "right"):
        for k in range(K + 1):
            eb = sm.se3_error(ro[side]["T_base_body"][k], traj.body_targets_se3[side][k])
            et = sm.se3_error(ro[side]["T_base_tool"][k], traj.tool_targets_se3[side][k])
            assert eb["pos_err_m"] < 1e-12 and eb["rot_err_deg"] < 1e-10
            assert et["pos_err_m"] < 1e-12 and et["rot_err_deg"] < 1e-10

    # Fail-closed checks
    with pytest.raises(ValueError):
        rp.subdivide_bimanual_tool_delta(
            T_bl_0,
            T_br_0,
            T_body_from_tool_left=T_bt_l,
            T_body_from_tool_right=T_bt_r,
            dT_tool_left=dT_rot90,
            rotvec_tool_left=[1.0, 0.0, 0.0],
        )
    with pytest.raises(ValueError):
        rp.subdivide_bimanual_tool_delta(
            T_bl_0,
            T_br_0,
            T_body_from_tool_left=T_bt_l,
            T_body_from_tool_right=T_bt_r,
            max_body_substep_m=0.0,
        )
    with pytest.raises(ValueError):
        rp.subdivide_bimanual_tool_delta(
            T_bl_0,
            T_br_0,
            True,  # type: ignore[arg-type]
            0.0,
            T_body_from_tool_left=T_bt_l,
            T_body_from_tool_right=T_bt_r,
        )


def test_l0_purity_ast_dependencies_and_zero_hardware_vocabulary() -> None:
    pkg_dir = EXP_ROOT / "core" / "relative_pose"
    py_files = sorted(p.name for p in pkg_dir.glob("*.py"))
    expected_files = [
        "__init__.py",
        "chunk_composition.py",
        "frame_projection.py",
        "geodesic_subdivider.py",
        "pose_delta.py",
        "trajectory_rollout.py",
    ]
    assert py_files == expected_files

    expected_exports = {
        "IDENTITY_POSE9D_F32",
        "IDENTITY_POSE9D_F64",
        "SubdividedBimanualTrajectory",
        "apply_tool_delta_to_body",
        "compose_bimanual_20d_step_to_chunk_anchored",
        "compute_local_delta_se3",
        "decompose_bimanual_20d_chunk_to_step_deltas",
        "encode_chunk_anchored_deltas_pose9d",
        "encode_step_deltas_pose9d",
        "express_bimanual_in_inter_hand_frame",
        "express_pose_in_reference",
        "express_trajectory_from_initial",
        "map_reference_pose_to_world",
        "rollout_bimanual_tool_deltas",
        "subdivide_bimanual_tool_delta",
        "transform_bimanual_20d_to_inter_hand",
    }
    assert set(rp.__all__) == expected_exports
    for sym in expected_exports:
        assert hasattr(rp, sym), f"Missing exported symbol {sym} on relative_pose"

    allowed_top_imports = set(sys.stdlib_module_names) | {
        "numpy",
        "se3_math",
        "rigid_body",
        "relative_pose",
    }
    forbidden_terms = (
        "pika",
        "autolife",
        "umi",
        "lerobot",
        "gripper",
        "camera/color",
        "camera",
        "link_",
        "robotobservation",
        "c1",
        "stage",
        "0.0967",
        "0.0900",
        "e_star",
        "e*",
        "wrist",
        "chest",
        "parquet",
        "310",
        "urdf",
        "rclpy",
    )

    for fname in expected_files:
        fpath = pkg_dir / fname
        src = fpath.read_text(encoding="utf-8")
        assert "sys.path" not in src, f"Forbidden sys.path manipulation in {fpath}"
        lower_src = src.lower()
        for term in forbidden_terms:
            assert term not in lower_src, f"Forbidden hardware/schema term {term!r} found in {fpath}"

        tree = ast.parse(src, filename=str(fpath))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".", 1)[0]
                    assert top in allowed_top_imports, f"Disallowed import {alias.name!r} in {fpath}"
            elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
                top = node.module.split(".", 1)[0]
                assert top in allowed_top_imports, f"Disallowed from-import {node.module!r} in {fpath}"
