"""Unit tests for the pure-NumPy L0 ``rigid_body`` package."""

from __future__ import annotations

import ast
from dataclasses import FrozenInstanceError
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys

import numpy as np
import pytest

import rigid_body as rb
import se3_math as sm

REPO_ROOT = Path(__file__).resolve().parents[3]
RIGID_BODY_CORE_FILES = ("__init__.py", "attachment.py", "serial_chain.py")


def _random_so3(rng: np.random.Generator) -> np.ndarray:
    axis = rng.normal(size=3)
    while float(np.linalg.norm(axis)) < 1e-6:
        axis = rng.normal(size=3)
    angle = float(rng.uniform(-math.pi, math.pi))
    return sm.axis_angle_to_rotmat(axis, angle)


def _random_se3(rng: np.random.Generator) -> np.ndarray:
    return sm.make_validated_se3(_random_so3(rng), rng.uniform(-1.5, 1.5, size=3))


def test_parallel_linkage_retraction_is_signed_and_rejects_impossible_geometry() -> None:
    # 3-4-5 三角形，初始轴向投影为 4，越过死点前先伸出再回缩。
    assert rb.parallel_linkage_retraction(0., length=5., offset=3.) == 0.
    assert rb.parallel_linkage_retraction(6., length=5., offset=3.) == -1.
    assert rb.parallel_linkage_retraction(14., length=5., offset=3.) == 1.
    for gap in (-1., 17., True, np.nan, np.inf):
        with pytest.raises(ValueError):
            rb.parallel_linkage_retraction(gap, length=5., offset=3.)
    with pytest.raises(ValueError):
        rb.parallel_linkage_retraction(0., length=1., offset=2.)


def test_attach_and_detach_distal_frame_roundtrip_and_rejections() -> None:
    rng = np.random.default_rng(42)
    for _ in range(25):
        T_rb = _random_se3(rng)
        T_bd = _random_se3(rng)
        T_rd = rb.attach_distal_frame(T_rb, T_bd)
        assert np.allclose(T_rd, T_rb @ T_bd, atol=1e-13)

        T_rb_back = rb.detach_distal_frame(T_rd, T_bd)
        err_rb = sm.se3_error(T_rb_back, T_rb)
        assert err_rb["pos_err_m"] < 1e-13 and err_rb["rot_err_deg"] < 1e-11

        T_rd_back = rb.attach_distal_frame(rb.detach_distal_frame(T_rd, T_bd), T_bd)
        err_rd = sm.se3_error(T_rd_back, T_rd)
        assert err_rd["pos_err_m"] < 1e-13 and err_rd["rot_err_deg"] < 1e-11

    T_in = _random_se3(rng)
    T_id = rb.attach_distal_frame(T_in, np.eye(4))
    assert np.allclose(T_id, T_in, atol=1e-15) and T_id is not T_in

    bad_bottom = np.eye(4)
    bad_bottom[3, 3] = 2.0
    bad_refl = np.diag([1.0, 1.0, -1.0, 1.0])
    bad_nan = np.eye(4)
    bad_nan[0, 3] = float("nan")
    for bad in (bad_bottom, bad_refl, bad_nan, np.eye(3), np.ones((4, 4), dtype=bool), "invalid"):
        with pytest.raises(ValueError):
            rb.attach_distal_frame(bad, np.eye(4))
        with pytest.raises(ValueError):
            rb.attach_distal_frame(np.eye(4), bad)
        with pytest.raises(ValueError):
            rb.detach_distal_frame(bad, np.eye(4))
        with pytest.raises(ValueError):
            rb.detach_distal_frame(np.eye(4), bad)


def test_conjugate_rigid_delta_se3_and_rot_identities() -> None:
    rng = np.random.default_rng(107)
    for _ in range(25):
        T_rb = _random_se3(rng)
        T_bd = _random_se3(rng)
        dT1 = _random_se3(rng)
        dT2 = _random_se3(rng)

        T_rb_cmd = rb.conjugate_rigid_delta_se3(
            T_ref_body=T_rb,
            delta_T_distal=dT1,
            T_body_distal=T_bd,
        )
        T_rd_start = rb.attach_distal_frame(T_rb, T_bd)
        T_rd_expected = T_rd_start @ dT1
        T_rd_actual = rb.attach_distal_frame(T_rb_cmd, T_bd)
        err = sm.se3_error(T_rd_actual, T_rd_expected)
        assert err["pos_err_m"] < 1e-13 and err["rot_err_deg"] < 1e-11

        # Group homomorphism: sequential application equals composed distal delta
        T_seq = rb.conjugate_rigid_delta_se3(T_rb_cmd, dT2, T_bd)
        T_comp = rb.conjugate_rigid_delta_se3(T_rb, dT1 @ dT2, T_bd)
        err_seq = sm.se3_error(T_seq, T_comp)
        assert err_seq["pos_err_m"] < 1e-13 and err_seq["rot_err_deg"] < 1e-11

        # SO(3) conjugate rotation matches the 3x3 rotation block of SE(3) conjugation
        R_rb_cmd = rb.conjugate_rigid_delta_rot(
            R_ref_body=T_rb[:3, :3],
            delta_R_distal=dT1[:3, :3],
            R_body_distal=T_bd[:3, :3],
        )
        assert sm.geodesic_angle_deg(R_rb_cmd, T_rb_cmd[:3, :3]) < 1e-11

    # Pure distal rotation with non-zero lever arm keeps distal position invariant while translating body
    T_rb0 = sm.make_validated_se3(sm.rpy_to_rotmat(0.2, -0.3, 0.5), [0.4, -0.1, 0.8])
    T_lever = sm.make_validated_se3(sm.rpy_to_rotmat(math.pi / 2.0, 0.0, 0.0), [0.23, 0.0, -0.03])
    dT_pure_rot = sm.make_validated_se3(sm.axis_angle_to_rotmat([0.0, 0.0, 1.0], 0.4), [0.0, 0.0, 0.0])
    T_rb_rot = rb.conjugate_rigid_delta_se3(T_rb0, dT_pure_rot, T_lever)
    assert float(np.linalg.norm(T_rb_rot[:3, 3] - T_rb0[:3, 3])) > 0.05
    assert np.allclose(
        rb.attach_distal_frame(T_rb_rot, T_lever)[:3, 3],
        rb.attach_distal_frame(T_rb0, T_lever)[:3, 3],
        atol=1e-14,
    )

    bad_R = np.diag([1.0, 1.0, -1.0])
    bad_T = np.diag([1.0, 1.0, -1.0, 1.0])
    with pytest.raises(ValueError):
        rb.conjugate_rigid_delta_se3(bad_T, np.eye(4), np.eye(4))
    with pytest.raises(ValueError):
        rb.conjugate_rigid_delta_se3(np.eye(4), bad_T, np.eye(4))
    with pytest.raises(ValueError):
        rb.conjugate_rigid_delta_se3(np.eye(4), np.eye(4), bad_T)
    with pytest.raises(ValueError):
        rb.conjugate_rigid_delta_rot(bad_R, np.eye(3), np.eye(3))
    with pytest.raises(ValueError):
        rb.conjugate_rigid_delta_rot(np.eye(3), bad_R, np.eye(3))
    with pytest.raises(ValueError):
        rb.conjugate_rigid_delta_rot(np.eye(3), np.eye(3), bad_R)


def test_serial_joint_spec_validation_and_immutability() -> None:
    fixed = rb.SerialJointSpec("mount_a", "fixed", [0.1, -0.2, 0.3], np.array([0.0, 0.5, -0.5]))
    assert fixed.axis == (0.0, 0.0, 0.0)
    assert isinstance(fixed.xyz_m, tuple) and isinstance(fixed.rpy_rad, tuple) and isinstance(fixed.axis, tuple)
    assert isinstance(hash(fixed), int)
    with pytest.raises(FrozenInstanceError):
        fixed.name = "mutated"  # type: ignore[misc]

    rev = rb.SerialJointSpec("hinge_1", "revolute", (0.0, 0.0, 0.2), (0.1, 0.0, 0.0), axis=[0.0, 0.0, -1.0])
    pris = rb.SerialJointSpec("slide_1", "prismatic", (0.05, 0.0, 0.0), (0.0, 0.0, 0.0), axis=(3.0, 4.0, 0.0))
    assert rev.axis == (0.0, 0.0, -1.0)
    assert pris.axis == (3.0, 4.0, 0.0)

    for bad_name in ("", "   ", None, 123, True):
        with pytest.raises(ValueError):
            rb.SerialJointSpec(bad_name, "fixed", (0.0, 0.0, 0.0), (0.0, 0.0, 0.0))  # type: ignore[arg-type]

    for bad_kind in ("continuous", "planar", "floating", "", None, True):
        with pytest.raises(ValueError):
            rb.SerialJointSpec("j0", bad_kind, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0))  # type: ignore[arg-type]

    for bad_vec in (
        (0.0, 1.0),
        (0.0, 1.0, 2.0, 3.0),
        np.zeros((1, 3)),
        (True, 0.0, 0.0),
        (float("nan"), 0.0, 0.0),
        (0.0, float("inf"), 0.0),
        np.ma.array([0.0, 0.0, 1.0], mask=[0, 0, 0]),
        "012",
    ):
        with pytest.raises(ValueError):
            rb.SerialJointSpec("j0", "fixed", bad_vec, (0.0, 0.0, 0.0))  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            rb.SerialJointSpec("j0", "fixed", (0.0, 0.0, 0.0), bad_vec)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            rb.SerialJointSpec("j0", "fixed", (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), axis=bad_vec)  # type: ignore[arg-type]

    for active_kind in ("revolute", "prismatic"):
        for zero_axis in ((0.0, 0.0, 0.0), (1e-15, -1e-15, 0.0)):
            with pytest.raises(ValueError):
                rb.SerialJointSpec("j_active", active_kind, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), axis=zero_axis)


def test_forward_kinematics_serial_chain_mixed_joints_transforms_and_early_stop() -> None:
    j_base_fixed = rb.SerialJointSpec("j_mount", "fixed", (0.1, -0.05, 0.25), (0.0, -math.pi / 2.0, math.pi / 2.0))
    j_rev_1 = rb.SerialJointSpec("j_rot_1", "revolute", (0.35, 0.0, 0.0), (0.0, 0.0, 0.0), (0.0, 0.0, -2.0))
    j_pris = rb.SerialJointSpec("j_slide", "prismatic", (0.0, 0.12, -0.04), (0.2, -0.1, 0.3), (3.0, 4.0, 0.0))
    j_rev_2 = rb.SerialJointSpec("j_rot_2", "revolute", (0.05, 0.0, -0.02), (-math.pi / 2.0, 0.0, 0.0), (0.0, 1.0, 0.0))
    j_tip_fixed = rb.SerialJointSpec("j_sensor", "fixed", (0.08, 0.002, -0.10), (0.0, 1.18, 0.0))
    chain = (j_base_fixed, j_rev_1, j_pris, j_rev_2, j_tip_fixed)

    q_map = {
        "j_rot_1": 0.45,
        "j_slide": -0.18,
        "j_rot_2": -0.72,
    }
    T_base = sm.make_validated_se3(sm.rpy_to_rotmat(0.1, -0.2, 0.4), [1.0, -0.5, 0.2])
    T_tip = sm.make_validated_se3(sm.rpy_to_rotmat(0.0, 0.0, math.pi / 2.0), [0.01, -0.02, 0.03])

    # Step-by-step analytical reference
    T0 = sm.make_se3(sm.rpy_to_rotmat(*j_base_fixed.rpy_rad), j_base_fixed.xyz_m)
    T1_orig = T0 @ sm.make_se3(sm.rpy_to_rotmat(*j_rev_1.rpy_rad), j_rev_1.xyz_m)
    T1 = T1_orig @ sm.make_se3(sm.axis_angle_to_rotmat((0.0, 0.0, -1.0), q_map["j_rot_1"]), (0.0, 0.0, 0.0))
    T2_orig = T1 @ sm.make_se3(sm.rpy_to_rotmat(*j_pris.rpy_rad), j_pris.xyz_m)
    T2 = T2_orig @ sm.make_se3(np.eye(3), np.array([0.6, 0.8, 0.0]) * q_map["j_slide"])
    T3_orig = T2 @ sm.make_se3(sm.rpy_to_rotmat(*j_rev_2.rpy_rad), j_rev_2.xyz_m)
    T3 = T3_orig @ sm.make_se3(sm.axis_angle_to_rotmat((0.0, 1.0, 0.0), q_map["j_rot_2"]), (0.0, 0.0, 0.0))
    T4_orig = T3 @ sm.make_se3(sm.rpy_to_rotmat(*j_tip_fixed.rpy_rad), j_tip_fixed.xyz_m)

    T_fk = rb.forward_kinematics_serial_chain(chain, q_map)
    assert np.allclose(T_fk, T4_orig, atol=1e-14)

    T_fk_full = rb.forward_kinematics_serial_chain(
        chain,
        q_map,
        base_transform=T_base,
        tip_transform=T_tip,
    )
    assert np.allclose(T_fk_full, T_base @ T4_orig @ T_tip, atol=1e-14)

    # Purely fixed chain and empty chain work without joint_positions
    assert np.allclose(rb.forward_kinematics_serial_chain((j_base_fixed, j_tip_fixed)), T0 @ sm.make_se3(sm.rpy_to_rotmat(*j_tip_fixed.rpy_rad), j_tip_fixed.xyz_m), atol=1e-15)
    assert np.allclose(rb.forward_kinematics_serial_chain((), base_transform=T_base, tip_transform=T_tip), T_base @ T_tip, atol=1e-15)

    # stop_at_joint_origin returns joint origin BEFORE that joint's motion and without tip_transform,
    # and does NOT require joint_positions for that joint or downstream joints
    T_stop_first = rb.forward_kinematics_serial_chain(
        chain,
        joint_positions=None,
        base_transform=T_base,
        tip_transform=T_tip,
        stop_at_joint_origin="j_rot_1",
    )
    assert np.allclose(T_stop_first, T_base @ T1_orig, atol=1e-14)

    T_stop_mid = rb.forward_kinematics_serial_chain(
        chain,
        {"j_rot_1": q_map["j_rot_1"]},
        tip_transform=T_tip,
        stop_at_joint_origin="j_slide",
    )
    assert np.allclose(T_stop_mid, T2_orig, atol=1e-14)

    T_stop_last = rb.forward_kinematics_serial_chain(
        chain,
        q_map,
        tip_transform=T_tip,
        stop_at_joint_origin="j_sensor",
    )
    assert np.allclose(T_stop_last, T4_orig, atol=1e-14)

    # Missing stop_at_joint_origin must raise ValueError
    with pytest.raises(ValueError, match="not found"):
        rb.forward_kinematics_serial_chain(chain, q_map, stop_at_joint_origin="unknown_joint")
    with pytest.raises(ValueError, match="not found"):
        rb.forward_kinematics_serial_chain((), stop_at_joint_origin="j_mount")
    for bad_stop in ("", "  ", 123):
        with pytest.raises(ValueError):
            rb.forward_kinematics_serial_chain(chain, q_map, stop_at_joint_origin=bad_stop)  # type: ignore[arg-type]

    # Missing active joint in joint_positions must fail closed (never silently guess 0)
    with pytest.raises((KeyError, ValueError)):
        rb.forward_kinematics_serial_chain(chain, {"j_rot_1": 0.1, "j_slide": 0.0})
    with pytest.raises((KeyError, ValueError)):
        rb.forward_kinematics_serial_chain(chain, None)
    with pytest.raises((KeyError, ValueError)):
        rb.forward_kinematics_serial_chain(chain, None, stop_at_joint_origin="j_slide")

    # Invalid joint_positions, chain, base_transform, tip_transform
    for bad_q in (True, float("nan"), float("inf"), "0.1", np.array([0.1])):
        with pytest.raises(ValueError):
            rb.forward_kinematics_serial_chain((j_rev_1,), {"j_rot_1": bad_q})  # type: ignore[dict-item]
    with pytest.raises(ValueError):
        rb.forward_kinematics_serial_chain((j_rev_1,), [0.1])  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        rb.forward_kinematics_serial_chain("not_a_chain")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        rb.forward_kinematics_serial_chain([j_base_fixed, "bad_item"])  # type: ignore[list-item]
    with pytest.raises(ValueError):
        rb.forward_kinematics_serial_chain((), base_transform=np.eye(3))
    with pytest.raises(ValueError):
        rb.forward_kinematics_serial_chain((), tip_transform=np.diag([1.0, 1.0, -1.0, 1.0]))


def test_rigid_body_ast_hygiene_zero_hardware_vocab_and_isolated_import() -> None:
    pkg_dir = REPO_ROOT / "core" / "rigid_body"
    allowed_top_imports = {
        "__future__",
        "dataclasses",
        "math",
        "typing",
        "numpy",
        "se3_math",
        "rigid_body",
    }
    allowed_rigid_body_submodules = {"rigid_body.attachment", "rigid_body.serial_chain"}
    forbidden_vocab_re = re.compile(
        r"(pika|autolife|lerobot|(?<![a-z0-9_])c1(?![a-z0-9_])|stage|310|urdf|umi|rclpy|opencv|cv2|"
        r"e_star|three_locator|link_|ankle|knee|waist|neck|wrist|forehead|gripper)",
        re.IGNORECASE,
    )

    submodule_exports: set[str] = set()
    for fname in RIGID_BODY_CORE_FILES:
        py_file = pkg_dir / fname
        assert py_file.is_file(), f"Missing expected core file {py_file}"
        src = py_file.read_text(encoding="utf-8")

        match = forbidden_vocab_re.search(src)
        assert match is None, f"Forbidden hardware/business term {match.group(0)!r} in {fname}"
        assert re.search(r"Joint_[A-Z]", src) is None, f"Forbidden concrete joint name in {fname}"

        tree = ast.parse(src, filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".")[0]
                    assert top in allowed_top_imports, f"Disallowed import {alias.name} in {fname}"
                    if top == "rigid_body":
                        assert alias.name in allowed_rigid_body_submodules
            elif isinstance(node, ast.ImportFrom) and node.module:
                top = node.module.split(".")[0]
                assert top in allowed_top_imports, f"Disallowed import {node.module} in {fname}"
                if top == "rigid_body":
                    assert node.module in allowed_rigid_body_submodules, (
                        f"Disallowed internal import {node.module} in {fname}"
                    )

        if fname != "__init__.py":
            mod = __import__(f"rigid_body.{py_file.stem}", fromlist=["__all__"])
            submodule_exports.update(mod.__all__)

    expected_exports = [
        "JointKind",
        "SerialJointSpec",
        "attach_distal_frame",
        "conjugate_rigid_delta_rot",
        "conjugate_rigid_delta_se3",
        "detach_distal_frame",
        "forward_kinematics_serial_chain",
        "parallel_linkage_retraction",
    ]
    assert list(rb.__all__) == expected_exports
    assert list(rb.__all__) == sorted(rb.__all__)
    assert set(rb.__all__) == submodule_exports
    for sym in rb.__all__:
        assert hasattr(rb, sym), f"Missing exported symbol {sym}"

    # Fresh subprocess check: importing rigid_body loads ONLY core submodules, numpy, se3_math, and stdlib
    probe_code = (
        "import json, sys\n"
        "baseline = set(sys.modules)\n"
        "import rigid_body\n"
        "added = set(sys.modules) - baseline\n"
        "rb_mods = sorted(m for m in sys.modules if m == 'rigid_body' or m.startswith('rigid_body.'))\n"
        "stdlib = set(sys.stdlib_module_names) | set(sys.builtin_module_names)\n"
        "added_non_stdlib_tops = sorted({\n"
        "    m.split('.')[0] for m in added\n"
        "    if m.split('.')[0] and not m.startswith('_') and m.split('.')[0] not in stdlib\n"
        "})\n"
        "print(json.dumps({'rb_mods': rb_mods, 'added_non_stdlib_tops': added_non_stdlib_tops}))\n"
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
    assert report["rb_mods"] == ["rigid_body", "rigid_body.attachment", "rigid_body.serial_chain"]
    assert set(report["added_non_stdlib_tops"]) == {"rigid_body", "se3_math", "numpy"}
