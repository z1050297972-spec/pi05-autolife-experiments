"""Unit tests for L2 ``policy_contract`` 20D schema, cross-embodiment codec, and dependency isolation."""

from __future__ import annotations

import ast
import json
import math
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

import embodiment_specs as es
import gripper_mapping as gm
import policy_contract as pc
from policy_contract import codec_20d, schema_20d
import relative_pose as rp
import se3_math as sm

EXP_ROOT = Path(__file__).resolve().parents[3]
PKG_DIR = EXP_ROOT / "policy" / "policy_contract"


def _random_so3(rng: np.random.Generator) -> np.ndarray:
    axis = rng.normal(size=3)
    while float(np.linalg.norm(axis)) < 1e-6:
        axis = rng.normal(size=3)
    return sm.axis_angle_to_rotmat(axis, float(rng.uniform(-math.pi, math.pi)))


def _random_se3(rng: np.random.Generator) -> np.ndarray:
    return sm.make_validated_se3(_random_so3(rng), rng.uniform(-1.2, 1.2, size=3))


def test_schema_20d_constants_exports_and_format_resolution() -> None:
    assert set(pc.__all__) == set(schema_20d.__all__) | set(codec_20d.__all__)
    assert len(schema_20d.__all__) + len(codec_20d.__all__) == len(pc.__all__)
    assert not hasattr(pc, "encode_robot_observation_state_20d")
    assert not hasattr(codec_20d, "encode_robot_observation_state_20d")
    assert not hasattr(schema_20d, "encode_robot_observation_state_20d")

    assert pc.ARM_OFFSETS == (0, 10)
    assert pc.VALID_STATE_MODES == ("umi_ego", "umi")
    assert len(pc.STATE_20D_NAMES) == 20
    assert len(pc.ACTION_20D_NAMES) == 20
    assert pc.STATE_20D_SHORT_NAMES == (
        "Lx",
        "Ly",
        "Lz",
        "Lr0",
        "Lr1",
        "Lr2",
        "Lr3",
        "Lr4",
        "Lr5",
        "Lg",
        "Rx",
        "Ry",
        "Rz",
        "Rr0",
        "Rr1",
        "Rr2",
        "Rr3",
        "Rr4",
        "Rr5",
        "Rg",
    )
    assert pc.EXPECTED_GRIPPER_UNIT == "m"
    assert pc.EXPECTED_ACTION_SEMANTICS == "canonical_e_star_20d"
    assert pc.EXPECTED_ACTION_CHUNK_REPRESENTATION == "chunk_anchored_se3"
    assert pc.EXPECTED_PARQUET_ACTION_STORAGE == "step_delta_e_star_20d_composable_to_chunk_anchored"
    assert pc.EXPECTED_ROTATION_6D_ORDER == "column_major_r00_r10_r20_r01_r11_r21"
    assert pc.EXPECTED_CHUNK_STATS_SCHEMA == "pika_pi05_chunk_anchored_stats_v1"

    assert pc.CANONICAL_TABLE_STATE_FORMAT == "canonical_table_e_star_20d"
    assert pc.EXPECTED_STATE_FORMAT_BY_MODE == {m: pc.CANONICAL_TABLE_STATE_FORMAT for m in pc.VALID_STATE_MODES}
    assert pc.TABLE_AXES == ("into_table", "left", "up")
    assert pc.EXPECTED_EMPTY_CAMERAS_BY_MODE == {"umi_ego": 0, "umi": 1}
    assert pc.ALL_CANONICAL_STATE_FORMATS == (pc.CANONICAL_TABLE_STATE_FORMAT,)

    assert pc.EXPECTED_CAMERA_FEATURE_MAP_BY_MODE == {
        "umi_ego": {
            es.HEAD_RAW_CHANNEL: pc.HEAD_CAM_KEY,
            es.LEFT_RAW_CHANNEL: pc.LEFT_WRIST_CAM_KEY,
            es.RIGHT_RAW_CHANNEL: pc.RIGHT_WRIST_CAM_KEY,
        },
        "umi": {
            es.LEFT_RAW_CHANNEL: pc.LEFT_WRIST_CAM_KEY,
            es.RIGHT_RAW_CHANNEL: pc.RIGHT_WRIST_CAM_KEY,
        },
    }

    assert pc.IDENTITY_POSE9D_F32 is rp.IDENTITY_POSE9D_F32
    assert pc.IDENTITY_POSE9D_F64 is rp.IDENTITY_POSE9D_F64
    assert not pc.IDENTITY_POSE9D_F32.flags.writeable
    assert not pc.IDENTITY_POSE9D_F64.flags.writeable

    for m in ("umi_ego", "umi"):
        assert pc.validate_state_mode(m) == m
    for bad_mode in ("ego", "", None, True, 123, ["umi"]):
        with pytest.raises(ValueError):
            pc.validate_state_mode(bad_mode)  # type: ignore[arg-type]

    for m in pc.VALID_STATE_MODES:
        assert pc.resolve_effective_state_format(m) == pc.CANONICAL_TABLE_STATE_FORMAT
        assert pc.resolve_effective_state_format(m, pc.CANONICAL_TABLE_STATE_FORMAT) == pc.CANONICAL_TABLE_STATE_FORMAT
        for disallowed in ("unrecognized_20d", "eef20d", 42):
            with pytest.raises(ValueError, match="unit_test_caller"):
                pc.resolve_effective_state_format(m, disallowed, caller="unit_test_caller")
    with pytest.raises(ValueError, match="bad_mode_caller"):
        pc.resolve_effective_state_format("invalid_mode", None, caller="bad_mode_caller")


def test_pack_unpack_state_and_action_roundtrip_and_gripper_bounds() -> None:
    rng = np.random.default_rng(701)
    for _ in range(20):
        Tl = _random_se3(rng)
        Tr = _random_se3(rng)
        gl = float(rng.uniform(0.0, gm.DEFAULT_PIKA_MAX_OPEN_M))
        gr = float(rng.uniform(0.0, gm.DEFAULT_PIKA_MAX_OPEN_M))

        st = pc.pack_state_20d_from_se3(Tl, gl, Tr, gr)
        assert st.shape == (20,) and st.dtype == np.float64
        unpacked_st = pc.unpack_state_20d(st)
        err_l = sm.se3_error(unpacked_st["left"][0], Tl)
        err_r = sm.se3_error(unpacked_st["right"][0], Tr)
        assert err_l["pos_err_m"] < 1e-13 and err_l["rot_err_deg"] < 1e-11
        assert err_r["pos_err_m"] < 1e-13 and err_r["rot_err_deg"] < 1e-11
        assert abs(unpacked_st["left"][1] - gl) < 1e-15
        assert abs(unpacked_st["right"][1] - gr) < 1e-15

        act = pc.pack_bimanual_action_20d(Tl, gl, Tr, gr)
        assert act.shape == (20,) and act.dtype == np.float64
        unpacked_act = pc.unpack_bimanual_action_20d(act)
        a_err_l = sm.se3_error(unpacked_act["left"][0], Tl)
        a_err_r = sm.se3_error(unpacked_act["right"][0], Tr)
        assert a_err_l["pos_err_m"] < 1e-13 and a_err_l["rot_err_deg"] < 1e-11
        assert a_err_r["pos_err_m"] < 1e-13 and a_err_r["rot_err_deg"] < 1e-11
        assert abs(unpacked_act["left"][1] - gl) < 1e-15
        assert abs(unpacked_act["right"][1] - gr) < 1e-15

    # Float32 single-ULP tolerance window (F32_BOUND_TOL_M = 1e-7 m) absorbed without clip_gripper
    ulp_hi = gm.DEFAULT_PIKA_MAX_OPEN_M + 5e-8
    ulp_lo = -5e-8
    st_ulp = pc.pack_state_20d_from_se3(np.eye(4), ulp_hi, np.eye(4), ulp_lo, clip_gripper=False)
    assert st_ulp[9] == gm.DEFAULT_PIKA_MAX_OPEN_M
    assert st_ulp[19] == 0.0

    # Out-of-bounds gripper rejected when clip_gripper=False, clamped when clip_gripper=True
    for bad_g in (-0.002, gm.DEFAULT_PIKA_MAX_OPEN_M + 0.002, True, float("nan")):
        with pytest.raises(ValueError):
            pc.pack_state_20d_from_se3(np.eye(4), bad_g, np.eye(4), 0.02, clip_gripper=False)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            pc.pack_bimanual_action_20d(np.eye(4), 0.02, np.eye(4), bad_g, clip_gripper=False)  # type: ignore[arg-type]

    clamped_act = pc.pack_bimanual_action_20d(np.eye(4), -0.05, np.eye(4), 0.25, clip_gripper=True)
    assert clamped_act[9] == 0.0 and clamped_act[19] == gm.DEFAULT_PIKA_MAX_OPEN_M

    raw_over = clamped_act.copy()
    raw_over[9] = -0.01
    with pytest.raises(ValueError):
        pc.unpack_bimanual_action_20d(raw_over, clip_gripper=False)
    with pytest.raises(ValueError):
        pc.unpack_state_20d(raw_over, clip_gripper=False)
    assert pc.unpack_bimanual_action_20d(raw_over, clip_gripper=True)["left"][1] == 0.0
    assert pc.unpack_state_20d(raw_over, clip_gripper=True)["left"][1] == 0.0

    # Degenerate collinear rot6d rejected
    bad_rot = clamped_act.copy()
    bad_rot[3:9] = [1.0, 0.0, 0.0, 2.0, 0.0, 0.0]
    with pytest.raises(ValueError):
        pc.unpack_bimanual_action_20d(bad_rot)


def test_trajectory_encoding_and_2d_3d_chunk_composition_with_gripper_guards() -> None:
    rng = np.random.default_rng(702)
    L = 18
    Tl = [_random_se3(rng) for _ in range(L)]
    Tr = [_random_se3(rng) for _ in range(L)]
    gl = rng.uniform(0.0, gm.DEFAULT_PIKA_MAX_OPEN_M, size=L)
    gr = rng.uniform(0.0, gm.DEFAULT_PIKA_MAX_OPEN_M, size=L)
    T_shift = _random_se3(rng)

    steps = pc.encode_trajectory_step_actions_20d(Tl, gl, Tr, gr)
    steps_shifted = pc.encode_trajectory_step_actions_20d(
        np.stack([T_shift @ T for T in Tl], axis=0),
        gl.tolist(),
        np.stack([T_shift @ T for T in Tr], axis=0),
        gr.tolist(),
    )
    assert steps.shape == (L, 20) and steps.dtype == np.float64
    assert np.allclose(steps, steps_shifted, atol=1e-12)
    assert np.array_equal(steps[-1, 0:9], pc.IDENTITY_POSE9D_F64)
    assert np.array_equal(steps[-1, 10:19], pc.IDENTITY_POSE9D_F64)
    assert steps[-1, 9] == pytest.approx(gl[-1])
    assert steps[-1, 19] == pytest.approx(gr[-1])

    start_idx, chunk_size = 4, 24
    direct_chunk = pc.encode_chunk_anchored_actions_20d(
        Tl, gl, Tr, gr, start_idx=start_idx, chunk_size=chunk_size
    )
    direct_chunk_shifted = pc.encode_chunk_anchored_actions_20d(
        [T_shift @ T for T in Tl],
        gl,
        [T_shift @ T for T in Tr],
        gr,
        start_idx=start_idx,
        chunk_size=chunk_size,
    )
    assert direct_chunk.shape == (chunk_size, 20)
    assert np.allclose(direct_chunk, direct_chunk_shifted, atol=1e-12)

    padded_steps = np.stack([steps[min(start_idx + k, L - 1)] for k in range(chunk_size)], axis=0)
    composed_2d = pc.compose_step_deltas_to_chunk_anchored(padded_steps)
    assert np.allclose(composed_2d, direct_chunk, atol=1e-12)

    decomposed_2d = pc.decompose_chunk_anchored_to_step_deltas(composed_2d)
    assert np.allclose(decomposed_2d, padded_steps, atol=1e-12)

    # 3D batch (B, K, 20) composition & decomposition + float32 ULP absorption
    padded_steps_b2 = np.stack([steps[min(2 + k, L - 1)] for k in range(chunk_size)], axis=0)
    batch_steps = np.stack([padded_steps, padded_steps_b2], axis=0)
    batch_steps[0, 0, 9] = gm.DEFAULT_PIKA_MAX_OPEN_M + 5e-8
    batch_composed = pc.compose_step_deltas_to_chunk_anchored(batch_steps, clip_gripper=False)
    assert batch_composed.shape == (2, chunk_size, 20)
    assert batch_composed[0, 0, 9] == gm.DEFAULT_PIKA_MAX_OPEN_M
    batch_decomposed = pc.decompose_chunk_anchored_to_step_deltas(batch_composed, clip_gripper=False)
    assert batch_decomposed.shape == (2, chunk_size, 20)
    assert np.allclose(batch_decomposed[1], padded_steps_b2, atol=1e-12)

    # Gripper out-of-bounds intercepted on both 2D and 3D unless clip_gripper=True
    bad_2d = padded_steps.copy()
    bad_2d[3, 19] = gm.DEFAULT_PIKA_MAX_OPEN_M + 0.01
    with pytest.raises(ValueError):
        pc.compose_step_deltas_to_chunk_anchored(bad_2d, clip_gripper=False)
    with pytest.raises(ValueError):
        pc.decompose_chunk_anchored_to_step_deltas(bad_2d, clip_gripper=False)
    clipped_2d = pc.compose_step_deltas_to_chunk_anchored(bad_2d, clip_gripper=True)
    assert clipped_2d[3, 19] == gm.DEFAULT_PIKA_MAX_OPEN_M

    bad_3d = batch_steps.copy()
    bad_3d[1, 5, 9] = -0.02
    with pytest.raises(ValueError):
        pc.compose_step_deltas_to_chunk_anchored(bad_3d, clip_gripper=False)
    with pytest.raises(ValueError):
        pc.decompose_chunk_anchored_to_step_deltas(bad_3d, clip_gripper=False)
    clipped_3d = pc.compose_step_deltas_to_chunk_anchored(bad_3d, clip_gripper=True)
    assert clipped_3d[1, 5, 9] == 0.0

    # Length mismatch & invalid trajectory inputs
    with pytest.raises(ValueError):
        pc.encode_trajectory_step_actions_20d(Tl[:1], gl[:1], Tr[:1], gr[:1])
    with pytest.raises(ValueError):
        pc.encode_trajectory_step_actions_20d(Tl, gl[:-1], Tr, gr)
    with pytest.raises(ValueError):
        pc.encode_chunk_anchored_actions_20d(Tl, gl, Tr[:-1], gr, start_idx=0, chunk_size=4)
    bad_gl = gl.copy()
    bad_gl[2] = 0.20
    with pytest.raises(ValueError):
        pc.encode_trajectory_step_actions_20d(Tl, bad_gl, Tr, gr, clip_gripper=False)
    with pytest.raises(ValueError):
        pc.encode_chunk_anchored_actions_20d(Tl, bad_gl, Tr, gr, start_idx=0, chunk_size=5, clip_gripper=False)


def test_chunk_sample_requires_independent_parity_and_tail_hold() -> None:
    arm = np.r_[pc.IDENTITY_POSE9D_F32, 0.05]
    chunk = np.tile(arm, (4, 2))
    params = dict(index=1, chunk_size=4, pad_mask=np.array([False, False, True, True]))
    report = pc.validate_chunk_anchored_sample(chunk, chunk, **params)
    assert report["n_padded"] == 2 and report["tail_hold_err"] == 0.0
    drift = chunk.copy()
    drift[-1, 0] += 0.01
    with pytest.raises(AssertionError, match="compose parity error"):
        pc.validate_chunk_anchored_sample(drift, chunk, **params)
    with pytest.raises(AssertionError, match="Tail-padded"):
        pc.validate_chunk_anchored_sample(drift, drift, **params)
    with pytest.raises(ValueError, match="shape"):
        pc.validate_chunk_anchored_sample(chunk, chunk[:1], **params)


def test_table_state_uses_both_origins_and_tracks_common_motion() -> None:
    # 桌面 +X 在世界系朝 +Y，桌面原点位于 (2,3,1)。
    world_table = np.array([[0., -1., 0., 2.], [1., 0., 0., 3.], [0., 0., 1., 1.], [0., 0., 0., 1.]])
    left, right = world_table.copy(), world_table.copy()
    left[:3, 3], right[:3, 3] = [1.8, 3.1, 1.05], [2.2, 3.3, 1.07]
    state = pc.encode_pika_state_20d(left, .04, right, .08, T_world_from_table=world_table)
    np.testing.assert_allclose(state, [.1, .2, .05, 1, 0, 0, 0, 1, 0, .04, .3, -.2, .07, 1, 0, 0, 0, 1, 0, .08],
                               atol=1e-12, rtol=0)
    left[2, 3] += .10
    right[2, 3] += .10
    moved = pc.encode_pika_state_20d(left, .04, right, .08, T_world_from_table=world_table)
    state[[2, 12]] += .10
    np.testing.assert_allclose(moved, state, atol=1e-12, rtol=0)


def test_cross_embodiment_two_calibrations_same_table_scene() -> None:
    rng = np.random.default_rng(703)
    for ref in es.VALID_GRIPPER_REFS:
        for _ in range(12):
            world_table, base_table = _random_se3(rng), _random_se3(rng)
            left, right = _random_se3(rng), _random_se3(rng)
            gl = float(rng.uniform(0.0, 0.095))
            gr = float(rng.uniform(0.0, 0.088))
            wl = es.canonical_to_autolife_wrist(base_table @ left, "left", reference=ref)
            wr = es.canonical_to_autolife_wrist(base_table @ right, "right", reference=ref)
            demo = pc.encode_pika_state_20d(
                world_table @ left, gl, world_table @ right, gr, T_world_from_table=world_table
            )
            auto = pc.encode_autolife_state_20d(wl, gl, wr, gr, reference=ref, T_base_from_table=base_table)
            expected = pc.pack_state_20d_from_se3(left, gl, right, gr)
            np.testing.assert_allclose(demo, expected, atol=1e-12, rtol=0)
            np.testing.assert_allclose(auto, expected, atol=1e-12, rtol=0)
            unpacked = pc.unpack_state_20d(auto)
            np.testing.assert_allclose(
                sm.invert_se3(unpacked["left"][0]) @ unpacked["right"][0],
                sm.invert_se3(left) @ right, atol=1e-12, rtol=0,
            )


@pytest.mark.parametrize("mode", pc.VALID_STATE_MODES)
def test_capture_mode_does_not_change_default_state(mode: str) -> None:
    assert pc.resolve_effective_state_format(mode) == "canonical_table_e_star_20d"
    with pytest.raises(ValueError, match="Unsupported state_format"):
        pc.resolve_effective_state_format(mode, "unknown_e_star_20d")


@pytest.mark.parametrize("encode,frame", [
    (pc.encode_pika_state_20d, "T_world_from_table"), (pc.encode_autolife_state_20d, "T_base_from_table")
])
def test_state_encoder_requires_valid_calibration(encode, frame) -> None:
    with pytest.raises(TypeError, match=frame):
        encode(np.eye(4), 0.02, np.eye(4), 0.05)
    for invalid in (None, np.eye(3), np.zeros((4, 4)), np.full((4, 4), np.nan), np.diag([-1, 1, 1, 1])):
        with pytest.raises((ValueError, TypeError)):
            encode(np.eye(4), 0.02, np.eye(4), 0.05, **{frame: invalid})
    kw = {frame: np.eye(4)}
    with pytest.raises(ValueError):
        encode(np.eye(3), 0.02, np.eye(4), 0.05, **kw)
    with pytest.raises(ValueError):
        encode(np.eye(4), 0.02, np.eye(3), 0.05, **kw)
    with pytest.raises(ValueError):
        encode(np.eye(4), 1.2, np.eye(4), 0.05, **kw)
    with pytest.raises((ValueError, TypeError)):
        encode(np.eye(4), True, np.eye(4), 0.05, **kw)
    clipped = encode(np.eye(4), 1.2, np.eye(4), -0.3, clip_gripper=True, **kw)
    assert clipped[9] == gm.DEFAULT_PIKA_MAX_OPEN_M
    assert clipped[19] == 0.0


def test_autolife_wrist_single_step_and_chunk_rollout() -> None:
    rng = np.random.default_rng(705)
    K = 14
    T_wl_traj = [_random_se3(rng) for _ in range(K + 1)]
    T_wr_traj = [_random_se3(rng) for _ in range(K + 1)]
    T_El_traj = [es.autolife_wrist_to_canonical(T, "left") for T in T_wl_traj]
    T_Er_traj = [es.autolife_wrist_to_canonical(T, "right") for T in T_wr_traj]
    gl_traj = [0.0] + [float(rng.uniform(0.0, gm.DEFAULT_PIKA_MAX_OPEN_M)) for _ in range(K)]
    gr_traj = [0.0] + [float(rng.uniform(0.0, gm.DEFAULT_PIKA_MAX_OPEN_M)) for _ in range(K)]
    gl_traj[1] = 0.095  # Exceeds AutoLife 0.0900 m stroke -> gripper_01 saturates to 1.0

    step_actions_full = pc.encode_trajectory_step_actions_20d(T_El_traj, gl_traj, T_Er_traj, gr_traj)
    step_actions = step_actions_full[:K]
    chunk_actions = pc.encode_chunk_anchored_actions_20d(
        T_El_traj, gl_traj, T_Er_traj, gr_traj, start_idx=0, chunk_size=K
    )

    # Single-step application
    single = pc.apply_action_20d_to_autolife_wrists(T_wl_traj[0], T_wr_traj[0], step_actions[0])
    assert sm.se3_error(single["left"]["T_B_robot_cmd"], T_wl_traj[1])["pos_err_m"] < 1e-12
    assert sm.se3_error(single["right"]["T_B_robot_cmd"], T_wr_traj[1])["pos_err_m"] < 1e-12
    assert sm.se3_error(single["left"]["T_B_E_cmd"], T_El_traj[1])["pos_err_m"] < 1e-12
    assert single["left"]["gripper_m"] == pytest.approx(0.095)
    assert single["left"]["gripper_01"] == pytest.approx(1.0)
    assert single["left"]["so3_metrics"]["orthogonality_fro_err"] < 1e-14
    assert single["left"]["so3_metrics"]["det_err"] < 1e-14

    # Multi-step rollout equivalence under both representations
    ro_anchored = pc.rollout_action_chunk_on_autolife(
        T_wl_traj[0], T_wr_traj[0], chunk_actions, representation="chunk_anchored"
    )
    ro_step = pc.rollout_action_chunk_on_autolife(
        T_wl_traj[0], T_wr_traj[0], step_actions, representation="step_delta"
    )

    for ro in (ro_anchored, ro_step):
        for side, w_gt, e_gt, g_gt in (
            ("left", T_wl_traj, T_El_traj, gl_traj[1:]),
            ("right", T_wr_traj, T_Er_traj, gr_traj[1:]),
        ):
            assert len(ro[side]["T_B_robot"]) == K + 1
            assert len(ro[side]["T_B_E"]) == K + 1
            assert len(ro[side]["gripper_m"]) == K
            assert len(ro[side]["gripper_01"]) == K
            assert ro[side]["max_orth_err"] < 1e-13
            assert ro[side]["max_det_err"] < 1e-13
            assert np.allclose(ro[side]["gripper_m"], g_gt, atol=1e-15)
            expected_01 = [min(1.0, g / gm.DEFAULT_AUTOLIFE_MAX_OPEN_M) for g in g_gt]
            assert np.allclose(ro[side]["gripper_01"], expected_01, atol=1e-15)
            for k in range(K + 1):
                err_w = sm.se3_error(ro[side]["T_B_robot"][k], w_gt[k])
                err_e = sm.se3_error(ro[side]["T_B_E"][k], e_gt[k])
                assert err_w["pos_err_m"] < 1e-12 and err_w["rot_err_deg"] < 1e-10
                assert err_e["pos_err_m"] < 1e-12 and err_e["rot_err_deg"] < 1e-10

    with pytest.raises(ValueError, match="Unsupported representation"):
        pc.rollout_action_chunk_on_autolife(
            T_wl_traj[0], T_wr_traj[0], chunk_actions, representation="bad_mode"  # type: ignore[arg-type]
        )
    with pytest.raises(ValueError):
        pc.rollout_action_chunk_on_autolife(T_wl_traj[0], T_wr_traj[0], np.zeros((0, 20)))
    bad_chunk = chunk_actions.copy()
    bad_chunk[0, 9] = -0.05
    with pytest.raises(ValueError):
        pc.rollout_action_chunk_on_autolife(
            T_wl_traj[0], T_wr_traj[0], bad_chunk, clip_gripper=False
        )


def test_dynamic_e_inverse_preserves_anchored_and_incremental_tool_trajectories() -> None:
    rng = np.random.default_rng(310)
    initial = (_random_se3(rng), _random_se3(rng))
    gaps = (.090, .045)
    steps = np.stack([
        pc.pack_bimanual_action_20d(_random_se3(rng), l, _random_se3(rng), r)
        for l, r in ((.073, .052), (.065, .074), (.065, .0967))
    ])
    chunk = rp.compose_bimanual_20d_step_to_chunk_anchored(steps)
    anchored = pc.rollout_action_chunk_on_autolife(*initial, chunk, anchor_openings_m=gaps)
    incremental = pc.rollout_action_chunk_on_autolife(
        *initial, steps, representation="step_delta", anchor_openings_m=gaps,
    )
    for i, row in enumerate(chunk, start=1):
        single = pc.apply_action_20d_to_autolife_wrists(*initial, row, anchor_openings_m=gaps)
        for j, side in enumerate(es.VALID_ARM_SIDES):
            start = es.autolife_wrist_to_canonical(initial[j], side, opening_m=gaps[j])
            delta, _ = pc.unpack_bimanual_action_20d(row)[side]
            expected = start @ delta
            gap = anchored[side]["gripper_m"][i - 1]
            wrist = anchored[side]["T_B_robot"][i]
            np.testing.assert_allclose(anchored[side]["T_B_E"][i], expected, atol=1e-12)
            np.testing.assert_allclose(incremental[side]["T_B_robot"][i], wrist, atol=1e-12)
            np.testing.assert_allclose(single[side]["T_B_robot_cmd"], wrist, atol=1e-12)
            np.testing.assert_allclose(es.autolife_wrist_to_canonical(wrist, side, opening_m=gap), expected, atol=1e-12)
    assert anchored["right"]["gripper_m"][-1] == pytest.approx(.0875)
    assert pc.rollout_action_chunk_on_autolife(*initial, chunk)["right"]["gripper_m"][-1] == pytest.approx(.0967)


def test_ast_dependency_whitelist_zero_io_and_subprocess_isolation() -> None:
    expected_files = {"__init__.py", "schema_20d.py", "codec_20d.py"}
    actual_files = {p.name for p in PKG_DIR.glob("*.py")}
    assert actual_files == expected_files

    allowed_top_imports = {
        "__future__",
        "collections",
        "typing",
        "numpy",
        "se3_math",
        "rigid_body",
        "relative_pose",
        "embodiment_specs",
        "gripper_mapping",
        "policy_contract",
    }
    forbidden_calls = {"open", "exec", "eval", "__import__"}
    forbidden_fs_attrs = {
        "exists",
        "expanduser",
        "glob",
        "is_dir",
        "is_file",
        "is_symlink",
        "iterdir",
        "lstat",
        "mkdir",
        "open",
        "read_bytes",
        "read_text",
        "rename",
        "replace",
        "resolve",
        "rglob",
        "stat",
        "unlink",
        "write_bytes",
        "write_text",
    }
    forbidden_func_defs = {
        "_as_strict_bool",
        "_bound",
        "_freeze",
        "_frozen_vec",
        "_parse_actions_array",
        "_req_finite_float",
        "_strict_bool",
        "encode_robot_observation_state_20d",
    }

    for fname in sorted(expected_files):
        py_path = PKG_DIR / fname
        src = py_path.read_text(encoding="utf-8")
        assert "RobotObservation" not in src, f"RobotObservation coupling leaked into {fname}"
        assert "encode_robot_observation_state_20d" not in src, f"Legacy obs encoder leaked into {fname}"
        tree = ast.parse(src, filename=str(py_path))

        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".")[0]
                    assert top in allowed_top_imports, f"Disallowed import {alias.name} in {fname}"
            elif isinstance(node, ast.ImportFrom) and node.module:
                top = node.module.split(".")[0]
                assert top in allowed_top_imports, f"Disallowed import {node.module} in {fname}"
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                assert node.name not in forbidden_func_defs, f"Forbidden function {node.name} in {fname}"
            elif isinstance(node, ast.Call):
                if isinstance(node.func, ast.Name):
                    assert node.func.id not in forbidden_calls, f"Forbidden call {node.func.id} in {fname}"
                elif isinstance(node.func, ast.Attribute):
                    assert node.func.attr not in forbidden_fs_attrs, (
                        f"Forbidden filesystem method .{node.func.attr}() in {fname}"
                    )

    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(
        str(EXP_ROOT / s) if s else str(EXP_ROOT)
        for s in ("", "core", "embodiment", "policy", "robot_ops")
    )
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    probe_code = (
        "import json, sys\n"
        "baseline = set(sys.modules)\n"
        "import policy_contract as pc\n"
        "added = set(sys.modules) - baseline\n"
        "pc_mods = sorted(m for m in sys.modules if m == 'policy_contract' or m.startswith('policy_contract.'))\n"
        "stdlib = set(sys.stdlib_module_names) | set(sys.builtin_module_names)\n"
        "added_non_stdlib_tops = sorted({\n"
        "    m.split('.')[0] for m in added\n"
        "    if m.split('.')[0] and not m.startswith('_') and m.split('.')[0] not in stdlib\n"
        "})\n"
        "for bad in ('yaml', 'torch', 'lerobot', 'scipy', 'cv2', 'rerun', 'rclpy', 'robot_safety',\n"
        "            'virtual_camera', 'device_connect', 'robot_posture', 'robot_kinematics', 'spatial_calibration'):\n"
        "    assert bad not in sys.modules, f'Forbidden module loaded: {bad}'\n"
        "print(json.dumps({'pc_mods': pc_mods, 'added_non_stdlib_tops': added_non_stdlib_tops}))\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", probe_code],
        cwd=str(EXP_ROOT),
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    report = json.loads(proc.stdout)
    assert report["pc_mods"] == [
        "policy_contract",
        "policy_contract.codec_20d",
        "policy_contract.schema_20d",
    ]
    assert set(report["added_non_stdlib_tops"]) == {
        "policy_contract",
        "gripper_mapping",
        "embodiment_specs",
        "relative_pose",
        "rigid_body",
        "se3_math",
        "numpy",
    }
