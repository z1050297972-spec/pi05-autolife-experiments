"""Unit tests and AST architecture checks for L1 ``embodiment_specs``."""

from __future__ import annotations

import ast
import importlib
import importlib.util
import json
import math
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

import embodiment_specs as es
from embodiment_specs import autolife as es_autolife
from embodiment_specs import pika as es_pika
from embodiment_specs import types as es_types
import rigid_body as rb
import se3_math as sm

REPO_ROOT = Path(__file__).resolve().parents[3]
PKG_DIR = REPO_ROOT / "embodiment" / "embodiment_specs"
URDF_PATH = REPO_ROOT / es.AUTOLIFE_URDF_REL_PATH


def _random_so3(rng: np.random.Generator) -> np.ndarray:
    axis = rng.normal(size=3)
    while float(np.linalg.norm(axis)) < 1e-6:
        axis = rng.normal(size=3)
    angle = float(rng.uniform(-math.pi, math.pi))
    return sm.axis_angle_to_rotmat(axis, angle)


def _random_se3(rng: np.random.Generator) -> np.ndarray:
    return sm.make_validated_se3(_random_so3(rng), rng.uniform(-1.0, 1.0, size=3))


def _reference_autolife_head_fk_manual(
    neck_deg: tuple[float, float, float],
    leg_waist_deg: tuple[float, float, float, float],
    *,
    include_camera_optical: bool,
) -> np.ndarray:
    raw_chain = (
        ("Joint_Ground_Vehicle_Base", "fixed", (0.0, -0.06845, 0.2863), (0.0, -1.5708, 1.5708), (0.0, 0.0, 0.0)),
        ("Joint_Ankle", "revolute", (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), (0.0, 0.0, -1.0)),
        ("Joint_Knee", "revolute", (0.3495, 0.0, 0.0), (0.0, 0.0, 0.0), (0.0, 0.0, 1.0)),
        ("Joint_Waist_Pitch", "revolute", (0.3705, 0.0, -0.0006), (0.0, 0.0, 0.0), (0.0, 0.0, -1.0)),
        ("Joint_Waist_Yaw", "revolute", (0.06793, 0.0, -0.0685), (1.5708, 0.0, -1.5708), (0.0, 0.0, -1.0)),
        ("Joint_Neck_Roll", "revolute", (-0.045134, 0.00013407, -0.3851), (3.1415, 1.5708, 0.0), (0.0, 0.0, 1.0)),
        ("Joint_Neck_Pitch", "revolute", (0.0, 0.0265, -0.0362), (-1.5708, 0.0, 0.0), (0.0, 0.0, -1.0)),
        ("Joint_Neck_Yaw", "revolute", (0.0531, 0.0, -0.0265), (-1.5708, -8.1943e-05, 1.5708), (0.0, 0.0, -1.0)),
        (
            "Joint_Camera_Head_Forehead",
            "fixed",
            (0.0830747060494238, 0.00195680933216019, -0.105643949161787),
            (0.0, 1.18682389135591, 8.19235393347809e-05),
            (0.0, 0.0, 0.0),
        ),
    )
    active_chain = raw_chain if include_camera_optical else raw_chain[:-1]
    q_rad = {
        jname: math.radians(float(val))
        for jname, val in zip(
            es.AUTOLIFE_LEG_WAIST_JOINTS + es.AUTOLIFE_NECK_JOINTS,
            (*leg_waist_deg, *neck_deg),
        )
    }
    T = np.eye(4, dtype=np.float64)
    for jname, jtype, xyz, rpy, axis in active_chain:
        T = T @ sm.make_se3(sm.rpy_to_rotmat(*rpy), xyz)
        if jtype == "revolute":
            T = T @ sm.make_se3(sm.axis_angle_to_rotmat(axis, q_rad[jname]), (0.0, 0.0, 0.0))
    if include_camera_optical:
        T = T @ sm.make_se3(es.AUTOLIFE_R_LINK_FROM_OPTICAL, (0.0, 0.0, 0.0))
    return T


def test_types_validation_and_package_exports() -> None:
    assert es.VALID_ARM_SIDES == ("left", "right")
    assert es.VALID_GRIPPER_REFS == ("pad_bbox_center", "pad_area_centroid", "distal_tip")

    for s in es.VALID_ARM_SIDES:
        assert es.validate_side(s) == s
    for bad_side in ("center", "LEFT", "", None, 0, True, ["left"], {"side": "left"}):
        with pytest.raises(ValueError):
            es.validate_side(bad_side)  # type: ignore[arg-type]

    for ref in es.VALID_GRIPPER_REFS:
        assert es.validate_gripper_ref(ref) == ref
    for bad_ref in ("wrist", "PAD_BBOX_CENTER", "", None, 1, False, ["distal_tip"]):
        with pytest.raises(ValueError):
            es.validate_gripper_ref(bad_ref)  # type: ignore[arg-type]

    sub_exports = [*es_types.__all__, *es_pika.__all__, *es_autolife.__all__]
    assert len(sub_exports) == len(set(sub_exports))
    assert list(es.__all__) == sorted(sub_exports)
    for sym in es.__all__:
        assert hasattr(es, sym), f"Missing top-level export {sym}"


def test_dynamic_e_matches_both_contact_models_and_preserves_closed_frames() -> None:
    from robot_kinematics import ParallelGripperSpec, extract_parallel_gripper_translation_offsets

    gaps = (0., 3.2, 6.4, 10., 22.5, 45., 52.5, 64.58, 73.214, 87., 87.5, 90.)
    model = extract_parallel_gripper_translation_offsets(
        ParallelGripperSpec(**es.make_autolife_gripper_geom_spec_kwargs()), curve_gaps_mm=gaps,
    )
    assert model["sha256_all_matched"]
    for side, arm in model["arms"].items():
        for reference in es.VALID_GRIPPER_REFS:
            fixed = es.get_autolife_T_robot_from_e_star(side, reference=reference)
            original = fixed.copy()
            for row in arm["opening_curve"]:
                dynamic = es.autolife_dynamic_e_transform(fixed, row["gap_m"])
                expected = original.copy()
                expected[0, 3] += row["x_retraction_from_closed_mm"] / 1000
                np.testing.assert_allclose(dynamic, expected, atol=3e-6, rtol=0.)
                np.testing.assert_array_equal(dynamic[:3, :3], original[:3, :3])
            np.testing.assert_array_equal(es.autolife_dynamic_e_transform(fixed, 0.), original)
            np.testing.assert_array_equal(fixed, original)
    for bad in (-1e-3, .091, 64., False, np.nan, np.inf):
        with pytest.raises(ValueError):
            es.autolife_dynamic_e_transform(np.eye(4), bad)


def test_readonly_arrays_and_exact_hardware_constants() -> None:
    readonly_arrays = (
        es.THREE_LOCATOR_BAKED_TRANS_M,
        es.R_PIKA_FROM_CANONICAL,
        es.AUTOLIFE_R_ROBOT_FROM_E_STAR,
        es.AUTOLIFE_R_LINK_FROM_OPTICAL,
        es.AUTOLIFE_T_HEAD_LINK_TO_OPTICAL,
    )
    for arr in readonly_arrays:
        assert isinstance(arr, np.ndarray)
        assert arr.dtype == np.float64
        assert not arr.flags.writeable
        with pytest.raises(ValueError):
            arr.flat[0] = 123.0

    # Writable copies from rotation getters must never mutate module-level constants
    R_pika_copy = es.get_pika_canonical_rotation("left")
    assert R_pika_copy.flags.writeable
    R_pika_copy[0, 0] = -99.0
    assert np.array_equal(es.R_PIKA_FROM_CANONICAL, np.eye(3))

    R_auto_copy = es.get_autolife_canonical_rotation("right")
    assert R_auto_copy.flags.writeable
    R_auto_copy[0, 0] = -99.0
    assert np.allclose(es.AUTOLIFE_R_ROBOT_FROM_E_STAR, sm.rpy_to_rotmat(math.pi / 2.0, 0.0, 0.0), atol=1e-15)

    # Pika constants
    assert es.THREE_LOCATOR_BAKED_RPY_DEG == (0.0, 70.0, 180.0)
    assert np.array_equal(es.THREE_LOCATOR_BAKED_TRANS_M, np.array([0.172, 0.0, -0.076]))
    assert es.DEFAULT_PAD_CENTER_SETBACK_M == 0.0125
    assert es.REFERENCE_SETBACK_M == {
        "distal_tip": 0.0,
        "pad_bbox_center": 0.0125,
        "pad_area_centroid": 0.014617,
    }
    assert es.HEAD_RAW_CHANNEL == "camera/color/pikaDepthCamera_h"
    assert es.LEFT_RAW_CHANNEL == "camera/color/pikaDepthCamera_l"
    assert es.RIGHT_RAW_CHANNEL == "camera/color/pikaDepthCamera_r"
    assert es.HEAD_POSE_CHANNEL == "localization/pose/pika_h"
    assert es.LEFT_POSE_CHANNEL == "localization/pose/pika_l"
    assert es.RIGHT_POSE_CHANNEL == "localization/pose/pika_r"
    assert es.LEFT_GRIPPER_CHANNEL == "gripper/encoder/pika_l"
    assert es.RIGHT_GRIPPER_CHANNEL == "gripper/encoder/pika_r"
    assert es.PIKA_LIVE_POSE_TOPICS == {"left": "/pika_pose_l", "right": "/pika_pose_r"}

    # AutoLife topology & workspace constants
    assert es.DEFAULT_NODE_ID == "0_310"
    assert es.DEFAULT_BASE_LINK == "Link_Zero_Point"
    assert es.DEFAULT_HEAD_LINK == "Link_Neck_Yaw_to_Head"
    assert es.DEFAULT_CAMERA_LINK == "Link_Camera_Head_Forehead"
    assert es.AUTOLIFE_WRIST_LINKS == {
        "left": "Link_Left_Wrist_Lower_to_Gripper",
        "right": "Link_Right_Wrist_Lower_to_Gripper",
    }
    assert es.AUTOLIFE_LEG_WAIST_JOINTS == (
        "Joint_Ankle",
        "Joint_Knee",
        "Joint_Waist_Pitch",
        "Joint_Waist_Yaw",
    )
    assert es.AUTOLIFE_NECK_JOINTS == ("Joint_Neck_Roll", "Joint_Neck_Pitch", "Joint_Neck_Yaw")
    assert len(es.AUTOLIFE_ARM_JOINT_SUFFIXES) == 7
    assert len(es.AUTOLIFE_ARM_JOINT_NAMES["left"]) == 7
    assert len(es.AUTOLIFE_ARM_JOINT_NAMES["right"]) == 7
    assert len(es.AUTOLIFE_GRIPPER_MIMICS) == 6
    assert es.DEFAULT_ERGONOMIC_NECK_DEG == (0.0, -25.0, 0.0)
    assert es.DEFAULT_MODEL_ARM_REST_DEG == {
        "left": (-15.0, -5.0, 30.0, 90.0, 0.0, -15.0, 0.0),
        "right": (15.0, 5.0, -30.0, -90.0, 0.0, 15.0, 0.0),
    }
    assert es.FACTORY_EEF_WS_MIN_M == (0.05, -0.75, 0.25)
    assert es.FACTORY_EEF_WS_MAX_M == (0.80, 0.75, 1.45)
    assert es.FACTORY_EEF_MAX_STEP_M == 0.05
    assert es.DEFAULT_SAFE_WS_MIN_M == (0.15, -0.60, 0.45)
    assert es.DEFAULT_SAFE_WS_MAX_M == (0.70, 0.60, 1.30)
    assert es.DEFAULT_MIN_BIMANUAL_TIP_SEP_M == 0.025
    assert es.AUTOLIFE_URDF_REL_PATH == Path("assets/autolife_s2_urdf/descriptions/urdfs/robot_v2_2.urdf")
    assert es.AUTOLIFE_INIT_POSE_JSON_REL_PATH == Path("assets/autolife_310/rollout_init_pose.json")
    assert not es.AUTOLIFE_URDF_REL_PATH.is_absolute()
    assert not es.AUTOLIFE_INIT_POSE_JSON_REL_PATH.is_absolute()
    assert len(es.ONBOARD_310_SDK_SHA256) == 5

    expected_translations = {
        "left": {
            "pad_bbox_center": (0.22907424175898206, -0.00015571863955842532, -0.030346590809375563),
            "pad_area_centroid": (0.2269606598535814, -0.00016311606529709286, -0.030346619606097233),
            "distal_tip": (0.24157912753873617, -0.00015571863955842532, -0.0303464163866801),
        },
        "right": {
            "pad_bbox_center": (0.22907953667163328, 3.4392409222535475e-07, -0.030349602039538143),
            "pad_area_centroid": (0.2269621659939862, 3.8777724394155214e-07, -0.03034960949103057),
            "distal_tip": (0.2415795779260545, 3.4392409222535475e-07, -0.030349556124463405),
        },
    }
    assert es.AUTOLIFE_CANONICAL_TRANSLATION_M == expected_translations

    assert len(es.AUTOLIFE_HEAD_FK_CHAIN_TO_HEAD_LINK) == 8
    assert isinstance(es.AUTOLIFE_CAMERA_FIXED_JOINT, rb.SerialJointSpec)
    assert len(es.AUTOLIFE_HEAD_FK_CHAIN) == 9
    assert es.AUTOLIFE_HEAD_FK_CHAIN[:8] == es.AUTOLIFE_HEAD_FK_CHAIN_TO_HEAD_LINK
    assert es.AUTOLIFE_HEAD_FK_CHAIN[8] == es.AUTOLIFE_CAMERA_FIXED_JOINT


def test_pika_and_autolife_canonical_roundtrip_and_conjugate_deltas() -> None:
    rng = np.random.default_rng(2026)

    for side in es.VALID_ARM_SIDES:
        assert np.array_equal(es.get_nominal_pika_canonical_transform(side), np.eye(4))
        T_pe_custom = es.get_nominal_pika_canonical_transform(side, t_override_m=[0.015, -0.008, 0.004])
        assert np.allclose(T_pe_custom[:3, 3], [0.015, -0.008, 0.004], atol=1e-15)

        for _ in range(15):
            R_wp = _random_so3(rng)
            R_we = es.pika_rot_to_canonical(R_wp, side)
            assert sm.geodesic_angle_deg(es.canonical_rot_to_pika(R_we, side), R_wp) < 1e-12

            T_wp = _random_se3(rng)
            for T_pe in (None, T_pe_custom):
                T_we = es.pika_pose_to_canonical(T_wp, side, T_pika_E=T_pe)
                T_wp_back = es.canonical_pose_to_pika(T_we, side, T_pika_E=T_pe)
                err = sm.se3_error(T_wp_back, T_wp)
                assert err["pos_err_m"] < 1e-14 and err["rot_err_deg"] < 1e-12

            R_br = _random_so3(rng)
            R_be = es.autolife_rot_to_canonical(R_br, side)
            assert sm.geodesic_angle_deg(es.canonical_rot_to_autolife(R_be, side), R_br) < 1e-12

            dR = _random_so3(rng)
            R_br_cmd = es.apply_canonical_delta_rotation(R_br, dR, side)
            assert sm.geodesic_angle_deg(es.autolife_rot_to_canonical(R_br_cmd, side), R_be @ dR) < 1e-11

            T_br = _random_se3(rng)
            dT1 = _random_se3(rng)
            dT2 = _random_se3(rng)
            for ref in es.VALID_GRIPPER_REFS:
                T_be = es.autolife_wrist_to_canonical(T_br, side, reference=ref)
                T_br_back = es.canonical_to_autolife_wrist(T_be, side, reference=ref)
                err_rt = sm.se3_error(T_br_back, T_br)
                assert err_rt["pos_err_m"] < 1e-13 and err_rt["rot_err_deg"] < 1e-11

                T_br_cmd = es.apply_canonical_delta_to_autolife_wrist(T_br, dT1, side, reference=ref)
                T_be_cmd = es.autolife_wrist_to_canonical(T_br_cmd, side, reference=ref)
                err_conj = sm.se3_error(T_be_cmd, T_be @ dT1)
                assert err_conj["pos_err_m"] < 1e-13 and err_conj["rot_err_deg"] < 1e-11

                # Group homomorphism: sequential delta equals composed delta
                T_seq = es.apply_canonical_delta_to_autolife_wrist(T_br_cmd, dT2, side, reference=ref)
                T_comp = es.apply_canonical_delta_to_autolife_wrist(T_br, dT1 @ dT2, side, reference=ref)
                err_hom = sm.se3_error(T_seq, T_comp)
                assert err_hom["pos_err_m"] < 1e-13 and err_hom["rot_err_deg"] < 1e-11

                # Cross-embodiment delta transfer from Pika to AutoLife
                T_we_next = T_we @ dT1
                T_wp_next = es.canonical_pose_to_pika(T_we_next, side, T_pika_E=T_pe_custom)
                dT_from_pika = sm.invert_se3(
                    es.pika_pose_to_canonical(T_wp, side, T_pika_E=T_pe_custom)
                ) @ es.pika_pose_to_canonical(T_wp_next, side, T_pika_E=T_pe_custom)
                T_auto_from_pika = es.apply_canonical_delta_to_autolife_wrist(
                    T_br, dT_from_pika, side, reference=ref
                )
                dT_auto = sm.invert_se3(T_be) @ es.autolife_wrist_to_canonical(
                    T_auto_from_pika, side, reference=ref
                )
                err_cross = sm.se3_error(dT_auto, dT1)
                assert err_cross["pos_err_m"] < 1e-13 and err_cross["rot_err_deg"] < 1e-11

        # In-place fingertip rotation preserves E* position while moving wrist along lever-arm arc
        T_br_init = sm.make_validated_se3(sm.rpy_to_rotmat(0.3, -0.4, 0.7), [0.42, 0.18, 0.88])
        dT_pure_rot = sm.make_validated_se3(sm.axis_angle_to_rotmat([0.0, 0.0, 1.0], math.pi / 2.0), [0.0, 0.0, 0.0])
        T_br_rot = es.apply_canonical_delta_to_autolife_wrist(T_br_init, dT_pure_rot, side)
        assert float(np.linalg.norm(T_br_rot[:3, 3] - T_br_init[:3, 3])) > 0.25
        assert np.allclose(
            es.autolife_wrist_to_canonical(T_br_rot, side)[:3, 3],
            es.autolife_wrist_to_canonical(T_br_init, side)[:3, 3],
            atol=1e-14,
        )

    for bad_t in ([1.0, 2.0], [True, 0.0, 0.0], [float("nan"), 0.0, 0.0]):
        with pytest.raises(ValueError):
            es.get_nominal_pika_canonical_transform("left", t_override_m=bad_t)
        with pytest.raises(ValueError):
            es.get_autolife_T_robot_from_e_star("left", t_override_m=bad_t)


def test_autolife_head_fk_parity_unclipped_pitch_and_mapping_inputs() -> None:
    legacy_mod = None
    if (REPO_ROOT / "core" / "rigid_body" / "autolife_extrinsics.py").is_file():
        legacy_mod = importlib.import_module("rigid_body.autolife_extrinsics")
        assert np.allclose(es.AUTOLIFE_T_HEAD_LINK_TO_OPTICAL, legacy_mod.AUTOLIFE_T_HEAD_LINK_TO_OPTICAL, atol=1e-15)

    urdf_kin = None
    urdf_cam_fn = None
    if URDF_PATH.is_file() and importlib.util.find_spec("robot_kinematics.urdf_loader") is not None:
        urdf_loader = importlib.import_module("robot_kinematics.urdf_loader")
        urdf_kin = urdf_loader.load_urdf_kinematics(URDF_PATH)
        urdf_cam_fn = urdf_loader.compute_urdf_camera_optical_pose

    rng = np.random.default_rng(310)
    samples: list[tuple[tuple[float, float, float], tuple[float, float, float, float]]] = [
        ((0.0, 0.0, 0.0), (0.0, 0.0, 0.0, 0.0)),
        (es.DEFAULT_ERGONOMIC_NECK_DEG, (0.0, 0.0, 0.0, 0.0)),
        # Real-robot deep pitch (-46.763 deg) exceeds URDF soft limit (-44.5 deg) and MUST NOT be clipped
        ((1.25, -46.763, -3.4), (18.5, 42.0, 21.0, -7.5)),
        ((-15.0, -68.0, 45.0), (-25.0, 95.0, -35.0, 50.0)),
    ]
    for _ in range(15):
        nk = tuple(float(x) for x in rng.uniform(-60.0, 60.0, size=3))
        lw = tuple(float(x) for x in rng.uniform(-50.0, 80.0, size=4))
        samples.append((nk, lw))  # type: ignore[arg-type]

    # Verify -46.763 deg differs strictly from clipped -44.5 deg
    T_unclipped = es.compute_autolife_head_camera_pose((0.0, -46.763, 0.0))
    T_clipped_445 = es.compute_autolife_head_camera_pose((0.0, -44.5, 0.0))
    assert sm.geodesic_angle_deg(T_unclipped[:3, :3], T_clipped_445[:3, :3]) > 2.2

    for nk_tuple, lw_tuple in samples:
        T_cam = es.compute_autolife_head_camera_pose(nk_tuple, leg_waist_deg=lw_tuple)
        T_head = es.compute_autolife_head_link_pose(nk_tuple, leg_waist_deg=lw_tuple)

        T_cam_ref = _reference_autolife_head_fk_manual(nk_tuple, lw_tuple, include_camera_optical=True)
        T_head_ref = _reference_autolife_head_fk_manual(nk_tuple, lw_tuple, include_camera_optical=False)
        assert float(np.max(np.abs(T_cam - T_cam_ref))) < 1e-12
        assert float(np.max(np.abs(T_head - T_head_ref))) < 1e-12
        assert float(np.max(np.abs(T_head @ es.AUTOLIFE_T_HEAD_LINK_TO_OPTICAL - T_cam))) < 1e-12

        if legacy_mod is not None:
            T_legacy = legacy_mod.compute_autolife_head_camera_pose(nk_tuple, leg_waist_deg=lw_tuple)
            assert float(np.max(np.abs(T_cam - T_legacy))) < 1e-12

        if urdf_kin is not None and urdf_cam_fn is not None:
            jmap = {
                **dict(zip(es.AUTOLIFE_LEG_WAIST_JOINTS, lw_tuple)),
                **dict(zip(es.AUTOLIFE_NECK_JOINTS, nk_tuple)),
            }
            T_urdf_cam = urdf_cam_fn(
                urdf_kin,
                jmap,
                camera_link=es.DEFAULT_CAMERA_LINK,
                base_link=es.DEFAULT_BASE_LINK,
                R_link_from_optical=es.AUTOLIFE_R_LINK_FROM_OPTICAL,
            )
            assert float(np.max(np.abs(T_cam - T_urdf_cam))) < 1e-12

        # Reversed key order + extra unrelated keys in Mapping[str, float] must match sequence input bit-for-bit
        lw_map = {
            "Joint_Extra_Ignored": 123.0,
            **{k: lw_tuple[i] for i, k in reversed(list(enumerate(es.AUTOLIFE_LEG_WAIST_JOINTS)))},
        }
        nk_map = {k: nk_tuple[i] for i, k in reversed(list(enumerate(es.AUTOLIFE_NECK_JOINTS)))}
        assert np.allclose(
            es.compute_autolife_head_camera_pose(nk_tuple, leg_waist_deg=lw_map),
            T_cam,
            atol=1e-15,
        )
        assert np.allclose(
            es.compute_autolife_head_link_pose(nk_map, leg_waist_deg=lw_map),
            T_head,
            atol=1e-15,
        )

    # Strict input validation for sequence & mapping forms
    with pytest.raises(ValueError, match="missing required joint keys"):
        es.compute_autolife_head_camera_pose((0.0, 0.0, 0.0), leg_waist_deg={"Joint_Ankle": 0.0})
    for bad_lw in ((0.0, 0.0, 0.0), (True, 0.0, 0.0, 0.0), {"Joint_Ankle": True, "Joint_Knee": 0.0, "Joint_Waist_Pitch": 0.0, "Joint_Waist_Yaw": 0.0}):
        with pytest.raises(ValueError):
            es.compute_autolife_head_camera_pose((0.0, 0.0, 0.0), leg_waist_deg=bad_lw)
    for bad_nk in ((0.0, 0.0), (0.0, float("nan"), 0.0), (False, 0.0, 0.0)):
        with pytest.raises(ValueError):
            es.compute_autolife_head_link_pose(bad_nk)


def test_compute_autolife_body_joint_origin_pos() -> None:
    lw_seq = (22.5, 48.0, 19.0, -12.0)
    lw_map = dict(zip(es.AUTOLIFE_LEG_WAIST_JOINTS, lw_seq))

    # Analytical reference for Joint_Knee origin: Joint_Ground_Vehicle_Base -> Joint_Ankle(q0) -> Joint_Knee fixed origin
    T_gvb = sm.make_se3(sm.rpy_to_rotmat(0.0, -1.5708, 1.5708), (0.0, -0.06845, 0.2863))
    T_ankle = sm.make_se3(sm.axis_angle_to_rotmat((0.0, 0.0, -1.0), math.radians(lw_seq[0])), (0.0, 0.0, 0.0))
    T_knee_origin_expected = T_gvb @ T_ankle @ sm.make_se3(np.eye(3), (0.3495, 0.0, 0.0))

    p_knee_seq = es.compute_autolife_body_joint_origin_pos("Joint_Knee", leg_waist_deg=lw_seq)
    p_knee_map = es.compute_autolife_body_joint_origin_pos("Joint_Knee", leg_waist_deg=lw_map)
    assert p_knee_seq.shape == (3,)
    assert p_knee_seq.flags.writeable
    assert np.allclose(p_knee_seq, T_knee_origin_expected[:3, 3], atol=1e-14)
    assert np.allclose(p_knee_map, p_knee_seq, atol=1e-15)

    # Joint_Knee origin depends only on Joint_Ankle, invariant to downstream knee/waist/neck angles
    p_knee_downstream_varied = es.compute_autolife_body_joint_origin_pos(
        "Joint_Knee",
        leg_waist_deg=(lw_seq[0], 110.0, -30.0, 40.0),
        neck_deg=(15.0, -40.0, 25.0),
    )
    assert np.allclose(p_knee_downstream_varied, p_knee_seq, atol=1e-15)

    # Every joint in the 9-segment chain resolves cleanly; camera fixed joint origin matches head_link @ camera_fixed
    for spec in es.AUTOLIFE_HEAD_FK_CHAIN:
        pos = es.compute_autolife_body_joint_origin_pos(
            spec.name,
            leg_waist_deg=lw_seq,
            neck_deg=(5.0, -20.0, 10.0),
        )
        assert pos.shape == (3,) and np.all(np.isfinite(pos))

    T_head = es.compute_autolife_head_link_pose((5.0, -20.0, 10.0), leg_waist_deg=lw_seq)
    T_cam_joint_origin = T_head @ sm.make_se3(
        sm.rpy_to_rotmat(*es.AUTOLIFE_CAMERA_FIXED_JOINT.rpy_rad),
        es.AUTOLIFE_CAMERA_FIXED_JOINT.xyz_m,
    )
    p_cam_origin = es.compute_autolife_body_joint_origin_pos(
        "Joint_Camera_Head_Forehead",
        leg_waist_deg=lw_seq,
        neck_deg=(5.0, -20.0, 10.0),
    )
    assert np.allclose(p_cam_origin, T_cam_joint_origin[:3, 3], atol=1e-14)

    for bad_joint in ("Joint_NonExistent", "", "   "):
        with pytest.raises(ValueError):
            es.compute_autolife_body_joint_origin_pos(bad_joint)


def test_offline_kinematics_spec_kwargs_builders() -> None:
    ik_kwargs = es.make_autolife_bimanual_ik_spec_kwargs()
    expected_ik_keys = {
        "urdf_path",
        "base_link",
        "wrist_links",
        "arm_joint_names",
        "neck_joint_names",
        "default_neck_deg",
        "camera_link",
        "R_camera_link_from_optical",
        "default_rest_deg",
    }
    assert set(ik_kwargs.keys()) == expected_ik_keys
    assert ik_kwargs["urdf_path"] == REPO_ROOT / es.AUTOLIFE_URDF_REL_PATH

    grip_kwargs = es.make_autolife_gripper_geom_spec_kwargs("/tmp/mock_repo_root")
    expected_grip_keys = {
        "urdf_path",
        "wrist_link_template",
        "master_joint_template",
        "left_finger_link_template",
        "right_finger_link_template",
        "mimic_multipliers",
        "R_wrist_from_tool",
        "expected_sha256",
    }
    assert set(grip_kwargs.keys()) == expected_grip_keys
    assert grip_kwargs["urdf_path"] == Path("/tmp/mock_repo_root") / es.AUTOLIFE_URDF_REL_PATH

    # Mutating returned dicts must not pollute module-level constants
    ik_kwargs["wrist_links"]["left"] = "Mutated"
    grip_kwargs["expected_sha256"]["urdfs/robot_v2_2.urdf"] = "0000"
    assert es.AUTOLIFE_WRIST_LINKS["left"] == "Link_Left_Wrist_Lower_to_Gripper"
    assert es.ONBOARD_310_SDK_SHA256["urdfs/robot_v2_2.urdf"].startswith("0a2c883e")

    for bad_root in ("", "   ", 123, True):
        with pytest.raises(ValueError):
            es.make_autolife_bimanual_ik_spec_kwargs(bad_root)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            es.make_autolife_gripper_geom_spec_kwargs(bad_root)  # type: ignore[arg-type]

    if importlib.util.find_spec("robot_kinematics") is not None:
        rk = importlib.import_module("robot_kinematics")
        arm_spec = rk.Bimanual7DofArmSpec(**es.make_autolife_bimanual_ik_spec_kwargs(REPO_ROOT))
        grip_spec = rk.ParallelGripperSpec(**es.make_autolife_gripper_geom_spec_kwargs(REPO_ROOT))
        assert arm_spec.base_link == es.DEFAULT_BASE_LINK
        assert grip_spec.wrist_link_template == "Link_{Side}_Wrist_Lower_to_Gripper"
        if URDF_PATH.is_file():
            ik_solver = rk.Bimanual7DofArmIK(arm_spec)
            assert np.allclose(
                ik_solver.head_camera_pose(),
                es.compute_autolife_head_camera_pose(es.DEFAULT_ERGONOMIC_NECK_DEG),
                atol=1e-12,
            )
            offsets = rk.extract_parallel_gripper_translation_offsets(grip_spec)
            assert all(v["matches_expected"] is True for v in offsets["sha256_checks"].values())
            for side in es.VALID_ARM_SIDES:
                for ref in es.VALID_GRIPPER_REFS:
                    extracted = offsets["arms"][side]["references"][ref]["t_wrist_from_tool_m"]
                    assert np.allclose(
                        extracted,
                        es.AUTOLIFE_CANONICAL_TRANSLATION_M[side][ref],
                        atol=1e-12,
                    )


def test_ast_zero_disk_io_zero_reinvention_and_dependency_isolation() -> None:
    expected_files = {"__init__.py", "types.py", "pika.py", "autolife.py"}
    actual_files = {p.name for p in PKG_DIR.glob("*.py")}
    assert actual_files == expected_files

    allowed_top_imports = {
        "__future__",
        "math",
        "pathlib",
        "typing",
        "numpy",
        "se3_math",
        "rigid_body",
        "embodiment_specs",
    }
    forbidden_calls = {"open", "exec", "eval", "__import__"}
    forbidden_path_attrs = {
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
    forbidden_private_helpers = {
        "_as_strict_bool",
        "_bound",
        "_freeze",
        "_frozen",
        "_frozen_vec",
        "_parse_finite_vec",
        "_req_finite_float",
        "_strict_bool",
    }

    for fname in sorted(expected_files):
        py_path = PKG_DIR / fname
        src = py_path.read_text(encoding="utf-8")
        tree = ast.parse(src, filename=str(py_path))

        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".")[0]
                    assert top in allowed_top_imports, f"Disallowed import {alias.name} in {fname}"
            elif isinstance(node, ast.ImportFrom) and node.module:
                top = node.module.split(".")[0]
                assert top in allowed_top_imports, f"Disallowed import {node.module} in {fname}"
            elif isinstance(node, ast.For):
                raise AssertionError(f"Manual for-loop found in {fname}; delegate chain loops to rigid_body")
            elif isinstance(node, ast.FunctionDef):
                assert node.name not in forbidden_private_helpers, (
                    f"Reinvented validator helper {node.name} in {fname}"
                )
            elif isinstance(node, ast.Call):
                if isinstance(node.func, ast.Name):
                    assert node.func.id not in forbidden_calls, (
                        f"Forbidden I/O or dynamic call {node.func.id} in {fname}"
                    )
                elif isinstance(node.func, ast.Attribute):
                    assert node.func.attr not in forbidden_path_attrs, (
                        f"Forbidden filesystem method .{node.func.attr}() in {fname}"
                    )

    # Isolated subprocess import check: zero heavy/offline dependencies loaded
    probe_code = (
        "import json, sys\n"
        "baseline = set(sys.modules)\n"
        "import embodiment_specs\n"
        "added = set(sys.modules) - baseline\n"
        "es_mods = sorted(m for m in sys.modules if m == 'embodiment_specs' or m.startswith('embodiment_specs.'))\n"
        "stdlib = set(sys.stdlib_module_names) | set(sys.builtin_module_names)\n"
        "added_non_stdlib_tops = sorted({\n"
        "    m.split('.')[0] for m in added\n"
        "    if m.split('.')[0] and not m.startswith('_') and m.split('.')[0] not in stdlib\n"
        "})\n"
        "print(json.dumps({'es_mods': es_mods, 'added_non_stdlib_tops': added_non_stdlib_tops}))\n"
    )
    sub_env = {
        **os.environ,
        "PYTHONPATH": os.pathsep.join(
            str(REPO_ROOT / s) if s else str(REPO_ROOT)
            for s in ("", "core", "embodiment", "policy", "robot_ops")
        ),
        "PYTHONDONTWRITEBYTECODE": "1",
    }
    proc = subprocess.run(
        [sys.executable, "-c", probe_code],
        cwd=str(REPO_ROOT),
        env=sub_env,
        capture_output=True,
        text=True,
        check=True,
    )
    report = json.loads(proc.stdout)
    assert report["es_mods"] == [
        "embodiment_specs",
        "embodiment_specs.autolife",
        "embodiment_specs.pika",
        "embodiment_specs.types",
    ]
    assert set(report["added_non_stdlib_tops"]) == {
        "embodiment_specs",
        "rigid_body",
        "se3_math",
        "numpy",
    }
