"""Unit tests for ``rigid_body`` (onboard core) and ``relative_pose`` atomic packages."""

from __future__ import annotations

import ast
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import relative_pose as rp
import rigid_body as rb
import se3_math as sm


def _random_so3(rng: np.random.Generator) -> np.ndarray:
    axis = rng.normal(size=3)
    while float(np.linalg.norm(axis)) < 1e-6:
        axis = rng.normal(size=3)
    return sm.axis_angle_to_rotmat(axis, float(rng.uniform(-math.pi, math.pi)))


def _random_se3(rng: np.random.Generator) -> np.ndarray:
    return sm.make_validated_se3(_random_so3(rng), rng.uniform(-1.5, 1.5, size=3))


def test_rigid_attachment_similarity_transform_and_distal_invariance() -> None:
    rng = np.random.default_rng(101)
    T_rb = _random_se3(rng)
    T_bd = _random_se3(rng)
    dT = _random_se3(rng)

    T_rd = rb.attach_distal_frame(T_rb, T_bd)
    T_rb_back = rb.detach_distal_frame(T_rd, T_bd)
    err = sm.se3_error(T_rb, T_rb_back)
    assert err["pos_err_m"] < 1e-13 and err["rot_err_deg"] < 1e-11

    T_rb_cmd = rb.conjugate_rigid_delta_se3(T_rb, dT, T_bd)
    T_rd_cmd = rb.attach_distal_frame(T_rb_cmd, T_bd)
    err_cmd = sm.se3_error(T_rd_cmd, T_rd @ dT)
    assert err_cmd["pos_err_m"] < 1e-13 and err_cmd["rot_err_deg"] < 1e-11

    # Pure rotation about distal origin keeps distal origin stationary (< 1e-13 m)
    dT_pure_rot = sm.delta_se3_from_axis_angle([0.0, 0.0, 1.0], 35.0, (0.0, 0.0, 0.0))
    T_rb_rot_cmd = rb.conjugate_rigid_delta_se3(T_rb, dT_pure_rot, T_bd)
    T_rd_rot_cmd = rb.attach_distal_frame(T_rb_rot_cmd, T_bd)
    assert float(np.linalg.norm(T_rd_rot_cmd[:3, 3] - T_rd[:3, 3])) < 1e-13

    # Pure rotation conjugation
    R_rb_cmd = rb.conjugate_rigid_delta_rot(T_rb[:3, :3], dT[:3, :3], T_bd[:3, :3])
    assert sm.geodesic_angle_deg(R_rb_cmd @ T_bd[:3, :3], (T_rb[:3, :3] @ T_bd[:3, :3]) @ dT[:3, :3]) < 1e-11


def test_autolife_extrinsics_constants_and_unclipped_head_fk() -> None:
    assert not rb.AUTOLIFE_R_ROBOT_FROM_E_STAR.flags.writeable
    assert not rb.AUTOLIFE_R_LINK_FROM_OPTICAL.flags.writeable
    assert not rb.AUTOLIFE_T_HEAD_LINK_TO_OPTICAL.flags.writeable
    assert rb.compute_autolife_head_camera_pose_analytic is rb.compute_autolife_head_camera_pose

    for side in ("left", "right"):
        for ref in rb.VALID_GRIPPER_REFS:
            T_re = rb.get_autolife_T_robot_from_e_star(side, reference=ref)
            sm.validate_se3(T_re, atol=1e-12)
            assert np.allclose(T_re[:3, :3], rb.AUTOLIFE_R_ROBOT_FROM_E_STAR, atol=1e-15)
        T_ovr = rb.get_autolife_T_robot_from_e_star(side, t_override_m=[0.1, 0.2, 0.3])
        assert np.allclose(T_ovr[:3, 3], [0.1, 0.2, 0.3], atol=1e-15)

    with pytest.raises(ValueError):
        rb.get_autolife_T_robot_from_e_star("center")
    with pytest.raises(ValueError):
        rb.get_autolife_T_robot_from_e_star("left", reference="unknown")

    # Neck pitch -46.763 deg exceeds URDF -45 deg soft limit and MUST NOT be clipped
    T_m45 = rb.compute_autolife_head_camera_pose((0.0, -45.0, 0.0))
    T_m46 = rb.compute_autolife_head_camera_pose((0.0, -46.763, 0.0))
    sm.validate_se3(T_m45, atol=1e-12)
    sm.validate_se3(T_m46, atol=1e-12)
    assert sm.geodesic_angle_deg(T_m45[:3, :3], T_m46[:3, :3]) == pytest.approx(1.763, abs=1e-3)

    T_waist = rb.compute_autolife_head_camera_pose((0.0, -25.0, 0.0), leg_waist_deg=(5.0, -10.0, 8.0, 15.0))
    sm.validate_se3(T_waist, atol=1e-12)
    with pytest.raises(ValueError):
        rb.compute_autolife_head_camera_pose((True, 0.0, 0.0))  # type: ignore[arg-type]


def test_canonical_frame_and_gripper_norm() -> None:
    rng = np.random.default_rng(102)
    assert not rp.R_PIKA_FROM_CANONICAL.flags.writeable
    assert not rp.R_AUTOLIFE_FROM_CANONICAL.flags.writeable
    assert len(rp.STATE_20D_NAMES) == 20 and len(rp.ACTION_20D_NAMES) == 20

    for side in ("left", "right"):
        T = _random_se3(rng)
        assert sm.se3_error(rp.canonical_pose_to_pika(rp.pika_pose_to_canonical(T, side), side), T)["pos_err_m"] < 1e-13
        assert sm.se3_error(rp.canonical_to_autolife_wrist(rp.autolife_wrist_to_canonical(T, side), side), T)["pos_err_m"] < 1e-13
        R = T[:3, :3]
        assert sm.geodesic_angle_deg(rp.canonical_rot_to_pika(rp.pika_rot_to_canonical(R, side), side), R) < 1e-12
        assert sm.geodesic_angle_deg(rp.canonical_rot_to_autolife(rp.autolife_rot_to_canonical(R, side), side), R) < 1e-12

        dR = _random_so3(rng)
        R_cmd = rp.apply_canonical_delta_rotation(R, dR, side)
        assert sm.geodesic_angle_deg(rp.autolife_rot_to_canonical(R_cmd, side), rp.autolife_rot_to_canonical(R, side) @ dR) < 1e-11

    T_pika_nom = rp.get_nominal_pika_canonical_transform(t_override_m=[0.01, -0.02, 0.03])
    assert np.allclose(T_pika_nom[:3, 3], [0.01, -0.02, 0.03], atol=1e-15)

    assert rp.parse_gripper_01(0.4, "g") == (0.4, False)
    assert rp.parse_gripper_01(1.3, "g", clip=True) == (1.0, True)
    with pytest.raises(ValueError):
        rp.parse_gripper_01(1.3, "g", clip=False)
    with pytest.raises(ValueError):
        rp.parse_gripper_01(True, "g")
    assert rp.normalize_gripper_01(rp.DEFAULT_PIKA_MAX_OPEN_M / 2.0) == pytest.approx(0.5, abs=1e-12)


def test_world_invariance_step_chunk_roundtrip_and_autolife_rollout() -> None:
    rng = np.random.default_rng(103)
    L = 16
    Tl = [_random_se3(rng) for _ in range(L)]
    Tr = [_random_se3(rng) for _ in range(L)]
    gl = rng.uniform(0.05, 0.95, size=L).tolist()
    gr = rng.uniform(0.05, 0.95, size=L).tolist()

    steps = rp.encode_trajectory_step_actions_20d(Tl, gl, Tr, gr)
    assert steps.shape == (L, 20)

    # World-frame rotation + translation invariance
    T_world_shift = _random_se3(rng)
    Tl_shifted = [T_world_shift @ T for T in Tl]
    Tr_shifted = [T_world_shift @ T for T in Tr]
    steps_shifted = rp.encode_trajectory_step_actions_20d(Tl_shifted, gl, Tr_shifted, gr)
    assert np.allclose(steps, steps_shifted, atol=1e-12)

    # Step <-> chunk-anchored exact roundtrip + terminal padding parity
    start_idx, chunk_size = 3, 20
    direct_chunk = rp.encode_chunk_anchored_actions_20d(Tl, gl, Tr, gr, start_idx=start_idx, chunk_size=chunk_size)
    direct_chunk_shifted = rp.encode_chunk_anchored_actions_20d(
        Tl_shifted, gl, Tr_shifted, gr, start_idx=start_idx, chunk_size=chunk_size
    )
    assert np.allclose(direct_chunk, direct_chunk_shifted, atol=1e-12)

    padded_steps = np.stack([steps[min(start_idx + k, L - 1)] for k in range(chunk_size)], axis=0)
    composed = rp.compose_step_deltas_to_chunk_anchored(padded_steps)
    assert np.allclose(composed, direct_chunk, atol=1e-12)

    decomposed = rp.decompose_chunk_anchored_to_step_deltas(composed)
    assert np.allclose(decomposed, padded_steps, atol=1e-12)

    # 3D batch composition matches 2D
    batch_comp = rp.compose_step_deltas_to_chunk_anchored(np.stack([padded_steps, padded_steps], axis=0))
    assert batch_comp.shape == (2, chunk_size, 20)
    assert np.allclose(batch_comp[0], composed, atol=1e-15)
    assert np.allclose(batch_comp[1], composed, atol=1e-15)

    # Dual-threshold pass-through in unpack_bimanual_action_20d
    act_edge = steps[0].copy()
    act_edge[3:9] = [1e-7, 0.0, 0.0, 0.0, 1.0, 0.0]
    unpacked_ok = rp.unpack_bimanual_action_20d(act_edge, norm_eps=1e-8, collinear_eps=1e-6)
    assert np.allclose(unpacked_ok["left"][0][:3, :3], np.eye(3), atol=1e-12)
    act_col = steps[0].copy()
    act_col[3:9] = [1.0, 0.0, 0.0, 1.0, 1e-7, 0.0]
    with pytest.raises(ValueError):
        rp.unpack_bimanual_action_20d(act_col, norm_eps=1e-8, collinear_eps=1e-6)

    # AutoLife rollout: chunk_anchored vs step_delta agree and reproduce E* trajectory
    T_wl0 = rp.canonical_to_autolife_wrist(Tl[start_idx], "left")
    T_wr0 = rp.canonical_to_autolife_wrist(Tr[start_idx], "right")
    ro_chunk = rp.rollout_action_chunk_on_autolife(T_wl0, T_wr0, composed, representation="chunk_anchored")
    ro_step = rp.rollout_action_chunk_on_autolife(T_wl0, T_wr0, padded_steps, representation="step_delta")
    for side, T_gt_list in (("left", Tl), ("right", Tr)):
        assert len(ro_chunk[side]["T_B_E"]) == chunk_size + 1
        assert ro_chunk[side]["max_orth_err"] < 1e-12
        assert ro_chunk[side]["max_det_err"] < 1e-12
        for k in range(chunk_size):
            e_cs = sm.se3_error(ro_chunk[side]["T_B_robot"][k + 1], ro_step[side]["T_B_robot"][k + 1])
            assert e_cs["pos_err_m"] < 1e-12 and e_cs["rot_err_deg"] < 1e-10
            e_gt = sm.se3_error(ro_chunk[side]["T_B_E"][k + 1], T_gt_list[min(start_idx + k + 1, L - 1)])
            assert e_gt["pos_err_m"] < 1e-12 and e_gt["rot_err_deg"] < 1e-10


def test_camera_relative_state_zero_urdf_kin_override_and_chest_roundtrip() -> None:
    rng = np.random.default_rng(104)
    T_wl = _random_se3(rng)
    T_wr = _random_se3(rng)
    neck = (2.0, -25.0, -3.5)
    lw = (4.0, -8.0, 5.0, -6.0)
    extra_lw = dict(zip(rb.AUTOLIFE_LEG_WAIST_JOINTS, lw))

    # Zero-URDF analytic FK path matches explicit T_B_C_robot
    T_BC_expected = rb.compute_autolife_head_camera_pose(neck, leg_waist_deg=lw)
    s_explicit = rp.encode_autolife_state_20d(T_wl, 0.3, T_wr, 0.7, mode="umi_ego", T_B_C_robot=T_BC_expected)
    s_analytic = rp.encode_autolife_state_20d(T_wl, 0.3, T_wr, 0.7, mode="umi_ego", neck_deg=neck, leg_waist_deg=lw)
    s_extra = rp.encode_autolife_state_20d(T_wl, 0.3, T_wr, 0.7, mode="umi_ego", neck_deg=neck, extra_joints_deg=extra_lw)
    assert np.allclose(s_explicit, s_analytic, atol=1e-12)
    assert np.allclose(s_explicit, s_extra, atol=1e-12)

    # Custom kin.fk(...) hook path (compatible with Stage 4 URDF / monkeypatch)
    T_link_mock = _random_se3(rng)
    recorded_calls: list[tuple[str, dict[str, float], str]] = []

    class _MockKin:
        def fk(self, link_name: str, q_map: dict[str, float], *, base_link: str = "Link_Zero_Point") -> np.ndarray:
            recorded_calls.append((link_name, dict(q_map), base_link))
            return T_link_mock

    s_kin = rp.encode_autolife_state_20d(T_wl, 0.3, T_wr, 0.7, mode="umi_ego", neck_deg=neck, kin=_MockKin())
    T_BC_mock = T_link_mock @ sm.make_se3(rb.AUTOLIFE_R_LINK_FROM_OPTICAL, (0.0, 0.0, 0.0))
    s_mock_direct = rp.encode_autolife_state_20d(T_wl, 0.3, T_wr, 0.7, mode="umi_ego", T_B_C_robot=T_BC_mock)
    assert len(recorded_calls) == 1
    assert recorded_calls[0][0] == rp.DEFAULT_CAMERA_LINK
    assert recorded_calls[0][1]["Joint_Neck_Pitch"] == pytest.approx(-25.0)
    assert np.allclose(s_kin, s_mock_direct, atol=1e-12)

    # Chest mapping roundtrip via both explicit T_B_C_robot and zero-URDF neck_deg
    mapped_explicit = rp.map_camera_state_to_autolife_chest(s_analytic, T_B_C_robot=T_BC_expected)
    mapped_neck = rp.map_camera_state_to_autolife_chest(s_analytic, neck_deg=neck, leg_waist_deg=lw)
    for side, T_w_gt in (("left", T_wl), ("right", T_wr)):
        assert sm.se3_error(mapped_explicit[side]["T_B_robot_mapped"], T_w_gt)["pos_err_m"] < 1e-12
        assert sm.se3_error(mapped_neck[side]["T_B_robot_mapped"], T_w_gt)["pos_err_m"] < 1e-12

    # RobotObservation encoding
    obs = SimpleNamespace(
        left_pos=T_wl[:3, 3],
        left_quat_xyzw=sm.strict_rotmat_to_quat_xyzw(T_wl[:3, :3]),
        right_pos=T_wr[:3, 3],
        right_quat_xyzw=sm.strict_rotmat_to_quat_xyzw(T_wr[:3, :3]),
        left_gripper_01=0.3,
        right_gripper_01=0.7,
        neck_deg=np.array(neck, dtype=np.float64),
    )
    s_obs = rp.encode_robot_observation_state_20d(obs, mode="umi_ego", leg_waist_deg=lw)
    assert np.allclose(s_obs, s_analytic, atol=1e-12)

    # Fail-closed validation
    with pytest.raises(ValueError):
        rp.encode_autolife_state_20d(T_wl, 0.3, T_wr, 0.7, mode="umi_ego")
    with pytest.raises(ValueError):
        rp.encode_autolife_state_20d(T_wl, 0.3, T_wr, 0.7, mode="umi_ego", T_B_C_robot=T_BC_expected, neck_deg=neck)
    with pytest.raises(ValueError):
        rp.encode_autolife_state_20d(T_wl, False, T_wr, 0.7, mode="umi")  # type: ignore[arg-type]


def test_inter_hand_umi_ego_to_umi_extrinsics_cancellation_and_se3_closure() -> None:
    rng = np.random.default_rng(105)
    N = 20
    Tl = [_random_se3(rng) for _ in range(N)]
    Tr = [_random_se3(rng) for _ in range(N)]
    gl = rng.uniform(0.0, 1.0, size=N).astype(np.float32)
    gr = rng.uniform(0.0, 1.0, size=N).astype(np.float32)

    # Encode with two completely different, time-varying head poses & hand-eye extrinsics
    states_ego_a = np.empty((N, 20), dtype=np.float32)
    states_ego_b = np.empty((N, 20), dtype=np.float32)
    for t in range(N):
        states_ego_a[t] = rp.encode_pika_state_20d(
            Tl[t], float(gl[t]), Tr[t], float(gr[t]),
            mode="umi_ego", T_W_head=_random_se3(rng), T_head_C=_random_se3(rng),
        ).astype(np.float32)
        states_ego_b[t] = rp.encode_pika_state_20d(
            Tl[t], float(gl[t]), Tr[t], float(gr[t]),
            mode="umi_ego", T_W_head=_random_se3(rng), T_head_C=_random_se3(rng),
        ).astype(np.float32)

    umi_a = rp.transform_state_umi_ego_to_umi(states_ego_a)
    umi_b = rp.transform_state_umi_ego_to_umi(states_ego_b)

    # Exact identity on left arm + exact head-camera extrinsics cancellation
    assert np.array_equal(umi_a[:, 0:9], np.broadcast_to(rp.IDENTITY_POSE9D_F32, (N, 9)))
    assert np.array_equal(umi_a[:, 9], gl) and np.array_equal(umi_a[:, 19], gr)
    assert np.allclose(umi_a, umi_b, atol=1e-5)

    # Inter-hand SE(3) closure: H_{t+1} == inv(Delta_L(t)) @ H_t @ Delta_R(t)
    actions = rp.encode_trajectory_step_actions_20d(Tl, gl.tolist(), Tr, gr.tolist())
    for t in range(N - 1):
        H_t = rp.unpack_state_20d(umi_a[t])["right"][0]
        H_next = rp.unpack_state_20d(umi_a[t + 1])["right"][0]
        act_t = rp.unpack_bimanual_action_20d(actions[t])
        dL, dR = act_t["left"][0], act_t["right"][0]
        H_pred = sm.invert_validated_se3(dL) @ H_t @ dR
        err = sm.se3_error(H_pred, H_next)
        assert err["pos_err_m"] < 1e-5 and err["rot_err_deg"] < 1e-3

    # Fail-closed on MaskedArray / bool / empty
    with pytest.raises(ValueError):
        rp.transform_state_umi_ego_to_umi(np.ma.masked_array(states_ego_a, mask=np.zeros_like(states_ego_a, dtype=bool)))
    with pytest.raises(ValueError):
        rp.transform_state_umi_ego_to_umi(np.zeros((0, 20), dtype=np.float32))


def test_onboard_packages_zero_heavy_dependencies_and_no_sys_path_ast() -> None:
    exp_root = Path(__file__).resolve().parents[2]
    banned = {
        "torch", "lerobot", "scipy", "cv2", "yaml", "rclpy", "aiohttp", "pickle",
        "verification", "common", "stage_1", "stage_2", "stage_3", "stage_4", "stage_5",
        "e2e", "data_tools", "train", "inference",
    }
    target_files = [
        *sorted((exp_root / "se3_math").glob("*.py")),
        exp_root / "rigid_body" / "__init__.py",
        exp_root / "rigid_body" / "rigid_attachment.py",
        exp_root / "rigid_body" / "autolife_extrinsics.py",
        *sorted((exp_root / "relative_pose").glob("*.py")),
    ]
    assert len(target_files) == 20
    for py_file in target_files:
        src = py_file.read_text(encoding="utf-8")
        assert "sys.path" not in src, f"Forbidden sys.path injection in {py_file}"
        tree = ast.parse(src, filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name.split(".")[0] not in banned, f"Banned import {alias.name} in {py_file}"
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert node.module.split(".")[0] not in banned, f"Banned import {node.module} in {py_file}"


def test_top_level_eight_packages_strict_dag_zero_cycles() -> None:
    """P2-7: AST-scan all 8 top-level packages (excluding tests/) and enforce a strict cycle-free DAG."""
    from collections import deque

    exp_root = Path(__file__).resolve().parents[2]
    packages = (
        "se3_math",
        "rigid_body",
        "relative_pose",
        "robot_safety",
        "data_pipeline",
        "train",
        "inference",
        "verification",
    )
    pkg_set = set(packages)
    edges: dict[str, set[str]] = {pkg: set() for pkg in packages}
    self_loops: list[tuple[str, str]] = []

    for pkg in packages:
        for py_file in sorted((exp_root / pkg).rglob("*.py")):
            if any(part in ("tests", "outputs", "rollouts", "artifacts", "__pycache__") for part in py_file.parts):
                continue
            tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
            for node in ast.walk(tree):
                imported_tops: list[str] = []
                if isinstance(node, ast.Import):
                    imported_tops.extend(alias.name.split(".", 1)[0] for alias in node.names)
                elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
                    imported_tops.append(node.module.split(".", 1)[0])
                for top in imported_tops:
                    if top in pkg_set and top != pkg:
                        edges[pkg].add(top)
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        if alias.name == pkg:
                            self_loops.append((str(py_file.relative_to(exp_root)), alias.name))

    assert self_loops == [], f"Unexpected package self-imports: {self_loops}"
    assert "relative_pose" not in edges["rigid_body"], f"Reverse edge rigid_body -> relative_pose detected: {edges}"
    assert edges["rigid_body"] <= {"se3_math"}, f"Unexpected dependencies for rigid_body: {edges['rigid_body']}"

    # Kahn topological sort on dependency DAG (edge u -> v means u depends on v)
    in_degree = {pkg: 0 for pkg in packages}
    rev_adj: dict[str, list[str]] = {pkg: [] for pkg in packages}
    for u, deps in edges.items():
        in_degree[u] = len(deps)
        for dep in deps:
            rev_adj[dep].append(u)

    queue = deque(sorted(pkg for pkg, deg in in_degree.items() if deg == 0))
    topo_order: list[str] = []
    while queue:
        cur = queue.popleft()
        topo_order.append(cur)
        for nxt in sorted(rev_adj[cur]):
            in_degree[nxt] -= 1
            if in_degree[nxt] == 0:
                queue.append(nxt)

    assert len(topo_order) == len(packages), f"Package dependency cycle detected! edges={edges}, topo={topo_order}"
    assert topo_order.index("se3_math") < topo_order.index("rigid_body") < topo_order.index("relative_pose")

    # Verify relative_pose keeps 100% public API re-exports intact
    import relative_pose as rp
    import rigid_body as rb

    assert rp.ArmSide == rb.ArmSide
    assert rp.validate_side is rb.validate_side
    assert rp.validate_gripper_ref is rb.validate_gripper_ref
    assert rp.R_PIKA_FROM_CANONICAL is rb.R_PIKA_FROM_CANONICAL
    assert rp.THREE_LOCATOR_BAKED_RPY_DEG == rb.THREE_LOCATOR_BAKED_RPY_DEG
    assert rp.THREE_LOCATOR_BAKED_TRANS_M == rb.THREE_LOCATOR_BAKED_TRANS_M
    assert rp.get_pika_canonical_rotation is rb.get_pika_canonical_rotation
