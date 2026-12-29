"""AutoLife 固定双腕、离线模型核验与 ROS 2 安全执行回归。"""

from __future__ import annotations

import json
import math
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import yaml

from gripper_mapping import (
    DEFAULT_UNIFIED_GRIPPER_MAPPER,
    AutolifeGripperRangeMapper,
    build_gripper_mapper,
)
from robot_posture import (
    DEFAULT_ROBOT_POSTURE_CONFIG_PATH,
    execute_ros2_initial_wrist_pose,
    load_posture_config,
    resolve_head_link_pose_from_obs,
    ros2_prepare_cli,
)
from robot_posture.rollout_init_pose import (
    DEFAULT_INIT_POSE_JSON,
    export_urdf_model_rollout_init_pose_dict,
    load_exported_urdf_model_init_pose_json,
    load_rollout_init_pose_json,
    load_rollout_observation,
)
from robot_posture.urdf_posture import solve_urdf_model_posture
from robot_safety import (
    SafeMotionExecutor,
    make_default_safe_observation,
    validate_eef_command_payload,
    validate_gripper_command_payload,
)
from se3_math import (
    pose_to_se3,
    quat_mul_xyzw,
    rotmat_to_quat_xyzw,
    rotvec_to_quat_xyzw,
    rpy_to_rotmat,
    se3_error,
)


def _recorded_standby():
    """固定旧工位的头摄、腕高和踝角回归样本，生产预设可以独立更新。"""
    from robot_safety import combine_feedback_to_observation
    from verification.paths import LIVE_SNAPSHOT_EEF_JSON, LIVE_SNAPSHOT_JOINTS_JSON

    measured = combine_feedback_to_observation(
        json.loads(LIVE_SNAPSHOT_EEF_JSON.read_text(encoding="utf-8")),
        json.loads(LIVE_SNAPSHOT_JOINTS_JSON.read_text(encoding="utf-8")),
        wall_ns=0,
    )
    return replace(measured, left_gripper_01=1.0, right_gripper_01=1.0)


def test_planned_rollout_preset_matches_table_and_fk():
    from embodiment_specs import autolife_wrist_to_canonical
    from se3_math import validate_se3
    from verification.e2e_sim import make_autolife_arm_ik
    from verification.e2e_sim.upstream_gates import verify_init_pose_fk

    data = json.loads(DEFAULT_INIT_POSE_JSON.read_text(encoding="utf-8"))
    assert data["model_only"] is True and data["motion_authorized"] is False
    assert data["pika_layout_fingerprint"] and data["calibration_source"]
    snap = load_rollout_init_pose_json()
    ik = make_autolife_arm_ik(
        neck_deg=snap["neck_deg"], base_body_joints_deg=snap["leg_waist_deg"], arm_rest_deg=snap["arm_rest_deg"]
    )
    dp, dr, hp, hr = verify_init_pose_fk(ik, snap)
    assert max(dp, hp) < 0.05 and max(dr, hr) < 0.01
    table = validate_se3(data["T_base_from_table"])
    for side in ("left", "right"):
        tip = autolife_wrist_to_canonical(snap["measured_T_wrist"][side], side)
        np.testing.assert_allclose(tip, table @ validate_se3(data["T_table_from_E"][side]), atol=1e-8, rtol=0)


def test_posture_config_needs_no_human_sample(tmp_path: Path) -> None:
    data = yaml.safe_load(DEFAULT_ROBOT_POSTURE_CONFIG_PATH.read_text(encoding="utf-8"))
    data.pop("pika", None)
    path = tmp_path / "robot_posture.yaml"
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    cfg = load_posture_config(path)
    assert not hasattr(cfg, "pika_initial_in_base_link")
    assert not hasattr(cfg, "pika_initial_gripper_01")
    assert not hasattr(cfg.initial_posture_solver, "head_hand_coupling_mode")
    assert "pika" not in yaml.safe_load(DEFAULT_ROBOT_POSTURE_CONFIG_PATH.read_text(encoding="utf-8"))


def test_fixed_wrist_targets_independent_of_head_pose() -> None:
    cfg = load_posture_config()
    target = load_rollout_observation(DEFAULT_INIT_POSE_JSON)
    moved = target.copy()
    moved.head_pos[1] += 0.02
    moved.neck_deg[1] += 5.0
    base = solve_urdf_model_posture(cfg, target)
    changed = solve_urdf_model_posture(cfg, moved)
    assert se3_error(base.T_B_Ch, changed.T_B_Ch)["rot_err_deg"] > 4.9
    assert np.array_equal(base.leg_waist_vec_deg, changed.leg_waist_vec_deg)
    for side in ("left", "right"):
        expected = pose_to_se3(*target.get_arm_pose(side))
        np.testing.assert_allclose(base.T_B_wrist_target[side], expected, rtol=0, atol=1e-12)
        np.testing.assert_array_equal(base.T_B_wrist_target[side], changed.T_B_wrist_target[side])
        np.testing.assert_allclose(base.arm_joints_deg[side], changed.arm_joints_deg[side], rtol=0, atol=1e-11)
        np.testing.assert_allclose(base.T_B_E[side], changed.T_B_E[side], rtol=0, atol=1e-11)


def test_exact_tabletop_clearance_and_interhand_geometry() -> None:
    cfg = load_posture_config()
    ak, ip = cfg.autolife_kinematics, cfg.initial_posture_solver
    target = load_rollout_observation(DEFAULT_INIT_POSE_JSON)
    expected = {s: pose_to_se3(*target.get_arm_pose(s)) @ cfg.T_wrist_from_e_star(s) for s in ("left", "right")}
    model = solve_urdf_model_posture(cfg, target)
    assert model.collision_free is True
    assert model.collision_warnings == ()
    assert model.knee_front_clearance_to_table_m >= 0.0
    assert model.within_workspace and model.clears_table and model.clears_bimanual_sep
    assert abs(model.mean_fingertip_floor_z_m - np.mean([t[2, 3] for t in expected.values()])) < 2e-4
    assert model.min_fingertip_table_clearance_m == pytest.approx(
        min(t[2, 3] for t in expected.values()) - ip.table_height_m, abs=2e-4
    )
    assert model.bimanual_tip_sep_m >= ak.min_bimanual_tip_sep_m
    assert model.bimanual_wrist_sep_m >= ak.min_bimanual_tip_sep_m
    for side in ("left", "right"):
        assert model.elbow_table_clearance_m[side] >= ip.min_elbow_table_clearance_m
        assert model.elbow_bend_deg[side] <= ip.max_elbow_bend_deg
        assert np.all(model.T_B_wrist_achieved[side][:3, 3] >= ak.ws_min_m)
        assert np.all(model.T_B_wrist_achieved[side][:3, 3] <= ak.ws_max_m)
    inter_err = se3_error(
        np.linalg.inv(expected["left"]) @ expected["right"],
        np.linalg.inv(model.T_B_E["left"]) @ model.T_B_E["right"],
    )
    assert inter_err["pos_err_mm"] < 0.05 and inter_err["rot_err_deg"] < 0.01
    high_table = replace(cfg, initial_posture_solver=replace(ip, table_height_m=0.90, table_front_x_m=0.20))
    blocked = solve_urdf_model_posture(high_table, target)
    assert not blocked.collision_free and not blocked.clears_table
    assert any("knee_under_table" in reason for reason in blocked.collision_warnings)


def test_real_vs_model_strict_decoupling_and_round_trip(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    cfg = load_posture_config()

    import robot_kinematics as rk_mod
    import robot_kinematics.serial_arm_ik as arm_ik_mod
    import robot_kinematics.urdf_loader as urdf_mod

    def _forbid_urdf(*args, **kwargs):
        raise AssertionError("Real-robot solver must NEVER instantiate Bimanual7DofArmIK or load URDF!")

    monkeypatch.setattr(rk_mod, "Bimanual7DofArmIK", _forbid_urdf)
    monkeypatch.setattr(arm_ik_mod, "Bimanual7DofArmIK", _forbid_urdf)
    monkeypatch.setattr(rk_mod, "load_urdf_kinematics", _forbid_urdf)
    monkeypatch.setattr(urdf_mod, "load_urdf_kinematics", _forbid_urdf)
    target = _recorded_standby()
    safety_gm = build_gripper_mapper(cfg).autolife
    assert isinstance(safety_gm, AutolifeGripperRangeMapper)
    assert execute_ros2_initial_wrist_pose(target, cfg)["converged"]
    assert cfg.autolife_real_extrinsic_preset == "live_ba"
    head, source = resolve_head_link_pose_from_obs(target, cfg)
    assert source == "obs.head_pose"
    from_joints = replace(target, head_pos=None, head_quat_xyzw=None)
    fk, source = resolve_head_link_pose_from_obs(from_joints, cfg)
    assert source == "obs.joints_fk"
    assert se3_error(head, fk)["pos_err_mm"] < 1e-6
    assert se3_error(head, fk)["rot_err_deg"] < 1e-6
    from_joints.neck_deg = from_joints.neck_deg + np.array([0.0, 2.0, 0.0])
    shifted, _ = resolve_head_link_pose_from_obs(from_joints, cfg)
    assert se3_error(head, shifted)["rot_err_deg"] == pytest.approx(2.0, abs=0.05)
    live_camera = head @ cfg.active_autolife_real_extrinsics["head"].T_parent_from_optical
    assert abs(float(live_camera[1, 3]) - 0.047) < 0.005

    monkeypatch.undo()
    model = solve_urdf_model_posture(cfg, target)
    assert model.extrinsic_preset == "urdf_cad"
    assert abs(float(model.T_B_Ch[1, 3]) - (-0.002)) < 0.005
    assert abs(float(live_camera[1, 3]) - float(model.T_B_Ch[1, 3])) > 0.04
    assert model.urdf_head_cam_fk_parity_pos_mm < 0.05
    assert model.urdf_head_cam_fk_parity_rot_deg < 0.001
    for side in ("left", "right"):
        assert model.arm_joints_deg[side].shape == (7,)
        assert model.arm_ik_pos_err_mm[side] < 0.05
        assert model.arm_ik_rot_err_deg[side] < 0.01

    exported = export_urdf_model_rollout_init_pose_dict(model, cfg)
    pose_path = tmp_path / "model_rollout_init_pose.json"
    pose_path.write_text(json.dumps(exported, indent=2), encoding="utf-8")
    loaded = load_rollout_init_pose_json(pose_path, gripper_mapper=safety_gm)
    assert loaded["node_id"] == cfg.initial_posture_solver.ros2.node_id
    assert np.allclose(loaded["neck_deg"], model.neck_deg, atol=1e-9)
    for side in ("left", "right"):
        assert np.allclose(loaded["arm_rest_deg"][side], model.arm_joints_deg[side], atol=1e-9)
        assert loaded["initial_gripper_01"][side] == pytest.approx(model.gripper_01[side], abs=1e-9)
        assert se3_error(loaded["measured_T_wrist"][side], model.T_B_wrist_achieved[side])["pos_err_mm"] < 1e-6
        assert se3_error(loaded["raw_T_wrist"][side], model.T_B_wrist_achieved[side])["pos_err_mm"] < 1e-6
    assert se3_error(loaded["measured_T_head"], model.T_B_head_link)["pos_err_mm"] < 1e-6


def test_changing_table_height_and_base_offset_never_moves_wrists() -> None:
    cfg = load_posture_config()
    target = load_rollout_observation(DEFAULT_INIT_POSE_JSON)
    base = solve_urdf_model_posture(cfg, target)
    for field, delta in (("table_height_m", 0.04), ("real_ground_z_offset_m", 0.0163)):
        if field == "table_height_m":
            changed = replace(cfg, initial_posture_solver=replace(cfg.initial_posture_solver, table_height_m=0.80))
            clearance_delta = -delta
        else:
            changed = replace(cfg, autolife_kinematics=replace(cfg.autolife_kinematics, real_ground_z_offset_m=delta))
            clearance_delta = delta
        new = solve_urdf_model_posture(changed, target)
        # 桌面变高可能换肘部 IK 解，达成指尖与目标间存在微小残差。
        actual_tip_delta = min(t[2, 3] for t in new.T_B_E.values()) - min(t[2, 3] for t in base.T_B_E.values())
        assert new.min_fingertip_table_clearance_m - base.min_fingertip_table_clearance_m == pytest.approx(
            clearance_delta + actual_tip_delta, abs=1e-9
        )
        assert abs(actual_tip_delta) < 0.00005
        if field == "table_height_m":
            assert not new.collision_free
            assert any("elbow_low" in msg for msg in new.collision_warnings)
        np.testing.assert_array_equal(base.T_B_Ch, new.T_B_Ch)
        for side in ("left", "right"):
            np.testing.assert_array_equal(base.T_B_wrist_target[side], new.T_B_wrist_target[side])


def test_head_based_cli_and_implicit_hardware_targets_are_gone(monkeypatch) -> None:
    def forbid_connect(*args, **kwargs):
        pytest.fail("a legacy option or missing target must fail before any ROS connection")

    monkeypatch.setattr(SafeMotionExecutor, "from_ros2", forbid_connect)
    for args in (["--pose-source", "live_obs_head"], ["--pose-source", "solved_head"],
                 ["--head-rectified-to-shell"], ["--ros2-mode", "closed_loop_safe"], []):
        with pytest.raises(SystemExit) as error:
            ros2_prepare_cli.main(args)
        assert error.value.code == 2


def test_offline_check_cannot_overwrite_input_snapshot(tmp_path: Path) -> None:
    source = tmp_path / "rollout_init_pose.json"
    source.write_bytes(DEFAULT_INIT_POSE_JSON.read_bytes())
    for option in ("--export-json", "--export-model-init-pose", "--export-rrd"):
        with pytest.raises(SystemExit) as error:
            ros2_prepare_cli.main(["--init-pose", str(source), option, str(source)])
        assert error.value.code == 2
        assert source.read_bytes() == DEFAULT_INIT_POSE_JSON.read_bytes()


def test_missing_or_station_only_snapshot_does_not_touch_report(tmp_path: Path, capsys) -> None:
    source = tmp_path / "init_pose.json"
    report = tmp_path / "report.json"
    report.write_text("existing")
    for data in (None, {"scope": "station_only"}):
        if data:
            source.write_text(json.dumps(data))
        with pytest.raises(SystemExit) as error:
            ros2_prepare_cli.main(["--init-pose", str(source), "--export-json", str(report)])
        assert error.value.code == 2
        assert "rollout_init_pose.json" in capsys.readouterr().err
        assert report.read_text() == "existing"


def test_wrist_only_mock_target_does_not_supply_head_feedback(monkeypatch) -> None:
    cfg = load_posture_config()
    target = replace(make_default_safe_observation(), neck_deg=None)
    result = execute_ros2_initial_wrist_pose(target, cfg)
    assert result["converged"] and result["steps_executed"] > 0
    assert target.head_pos is None and target.neck_deg is None and target.leg_waist_deg is None

    def no_head_feedback(cls, safety_cfg, *, node_id, **kwargs):
        return SafeMotionExecutor.from_mock(safety_cfg, initial_obs=target, **kwargs)

    monkeypatch.setattr(SafeMotionExecutor, "from_ros2", classmethod(no_head_feedback))
    stopped = execute_ros2_initial_wrist_pose(target, cfg, ros2_mode="closed_loop_safe")
    assert not stopped["converged"]
    assert stopped["steps_executed"] == stopped["published_steps"] == 0
    assert "head pose" in stopped["abort_reason"]


def test_head_observation_does_not_change_wrist_commands(monkeypatch) -> None:
    cfg = load_posture_config()
    target = load_rollout_observation(DEFAULT_INIT_POSE_JSON)
    original_mock = SafeMotionExecutor.from_mock
    commands = []

    def capture(cls, config, **kwargs):
        seed = kwargs["initial_obs"]
        seed.head_pos = target.head_pos.copy()
        seed.head_quat_xyzw = target.head_quat_xyzw.copy()
        if commands:
            seed.head_pos[1] += 0.02
            seed.head_quat_xyzw = quat_mul_xyzw(rotvec_to_quat_xyzw([0, 0.2, 0]), seed.head_quat_xyzw)
        executor = original_mock(config, **kwargs)
        commands.append(executor.backend)
        return executor

    monkeypatch.setattr(SafeMotionExecutor, "from_mock", classmethod(capture))
    for _ in range(2):
        report = execute_ros2_initial_wrist_pose(target, cfg, ros2_mode="mock")
        assert report["converged"] and not report["estop_active"]
    assert commands[0].published_eef_commands
    assert commands[0].published_eef_commands == commands[1].published_eef_commands
    assert commands[0].published_gripper_commands == commands[1].published_gripper_commands
    for payload in commands[0].published_eef_commands:
        validate_eef_command_payload(payload)
    for payload in commands[0].published_gripper_commands:
        validate_gripper_command_payload(payload, gripper_mapper=build_gripper_mapper(cfg).autolife)


def test_cli_and_mock_ros2_end_to_end(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    out_plan = tmp_path / "plan_summary.json"
    out_model = tmp_path / "model_init_pose.json"

    rc = ros2_prepare_cli.main(
        [
            "--ros2-mode",
            "mock",
            "--init-pose",
            str(DEFAULT_INIT_POSE_JSON),
            "--export-json",
            str(out_plan),
            "--export-model-init-pose",
            str(out_model),
        ]
    )
    assert rc == 0
    assert out_plan.is_file()
    assert out_model.is_file()

    summary = json.loads(out_plan.read_text(encoding="utf-8"))
    r2 = summary["ros2_execution"]
    assert r2["ros2_mode"] == "mock"
    assert r2["pose_source"] == "fixed_base"
    assert r2["converged"] is True
    assert r2["estop_active"] is False
    assert r2["abort_reason"] is None
    assert r2["steps_executed"] >= 1
    assert r2["published_steps"] == r2["steps_executed"]
    assert r2["final_max_pos_err_m"] <= r2["tolerances"]["pos_tol_m"]
    assert r2["final_max_rot_err_deg"] <= r2["tolerances"]["rot_tol_deg"]
    assert r2["final_max_gripper_err_01"] <= r2["tolerances"]["gripper_tol_01"]

    loaded_model = load_rollout_init_pose_json(out_model)
    assert loaded_model["node_id"] == "0_310"

    cfg = load_posture_config()
    target = load_rollout_observation(DEFAULT_INIT_POSE_JSON)
    live_report = execute_ros2_initial_wrist_pose(target, cfg, ros2_mode="mock")
    assert live_report["converged"] is True
    assert live_report["estop_active"] is False
    assert live_report["pose_source"] == "fixed_base"

    def _mock_dry_run_from_ros2(safety_cfg, *, node_id=None, gripper_mapper=None, confirm_fn=None, adapters=None):
        seed = ros2_prepare_cli._build_mock_seed_observation(target, safety_cfg)
        return SafeMotionExecutor.from_mock(
            safety_cfg,
            initial_obs=seed,
            gripper_mapper=gripper_mapper,
            confirm_fn=confirm_fn,
            adapters=adapters,
        )

    monkeypatch.setattr(SafeMotionExecutor, "from_ros2", classmethod(lambda cls, *a, **kw: _mock_dry_run_from_ros2(*a, **kw)))
    dry_report = execute_ros2_initial_wrist_pose(target, cfg, ros2_mode="dry_run")
    assert dry_report["pose_source"] == "fixed_base"
    assert dry_report["converged"] is True
    assert dry_report["published_steps"] == 0
    assert dry_report["steps_executed"] >= 1
    assert dry_report["estop_active"] is False


def test_low_table_clearance_matches_safety_config_no_clamping() -> None:
    """回归测试 #1：低悬空高度 (0.01 m) 下腕部 Z < table+0.05m 不应被 SafetyConfig 隐式截断导致无法收敛。"""
    cfg = load_posture_config()
    target = _recorded_standby()
    for side in ("left", "right"):
        wrist = pose_to_se3(*target.get_arm_pose(side))
        tip = wrist @ cfg.T_wrist_from_e_star(side)
        pos = getattr(target, f"{side}_pos")
        pos[2] += 0.77 - tip[2, 3]
        assert 0.76 < pos[2] < 0.81
    report = execute_ros2_initial_wrist_pose(target, cfg, ros2_mode="mock")
    assert report["converged"] is True
    assert report["estop_active"] is False
    assert report["final_max_pos_err_m"] <= report["tolerances"]["pos_tol_m"]

    target.left_pos[2] -= 0.50
    with pytest.raises(ValueError, match="violates SafetyConfig workspace"):
        execute_ros2_initial_wrist_pose(target, cfg)


def test_model_and_executor_reject_distal_contact_with_tip_above_table() -> None:
    cfg = load_posture_config()
    target = load_rollout_observation(DEFAULT_INIT_POSE_JSON)
    wrist = pose_to_se3(*target.get_arm_pose("left"))
    wrist[:3, :3] = rpy_to_rotmat(0, math.radians(15), 0) @ wrist[:3, :3]
    target.left_quat_xyzw = rotmat_to_quat_xyzw(wrist[:3, :3])
    table = cfg.initial_posture_solver.table_height_m
    target.left_pos[2] += table + 0.001 - (wrist @ cfg.T_wrist_from_e_star("left"))[2, 3]
    model = solve_urdf_model_posture(cfg, target)
    assert model.T_B_E["left"][2, 3] - table == pytest.approx(0.001, abs=1e-5)
    assert not model.clears_table and not model.collision_free
    assert any("left_distal" in msg for msg in model.collision_warnings)
    with pytest.raises(ValueError, match="fingertip/distal Z"):
        execute_ros2_initial_wrist_pose(target, cfg)


def test_urdf_model_rejects_unconverged_ik_and_uses_achieved_fk(monkeypatch: pytest.MonkeyPatch) -> None:
    """回归测试 #2：URDF 7-DOF IK 不收敛须立即报错，且模型安全指标与指尖位姿严格按达成 FK 计算。"""
    import robot_kinematics.serial_arm_ik as arm_ik_mod

    cfg = load_posture_config()
    target = load_rollout_observation(DEFAULT_INIT_POSE_JSON)
    orig_solve = arm_ik_mod.Bimanual7DofArmIK.solve_initial

    def _unconverged(self, side, T_target):
        q, T_ach, _, re = orig_solve(self, side, T_target)
        return q, T_ach, 2.5, re

    monkeypatch.setattr(arm_ik_mod.Bimanual7DofArmIK, "solve_initial", _unconverged)
    with pytest.raises(ValueError, match="URDF 7-DOF IK failed to converge"):
        solve_urdf_model_posture(cfg, target)

    def _shifted_ach(self, side, T_target):
        q, T_ach, _, _ = orig_solve(self, side, T_target)
        T_mod = T_ach.copy()
        T_mod[2, 3] += 0.0008
        return q, T_mod, 0.8, 0.01

    monkeypatch.setattr(arm_ik_mod.Bimanual7DofArmIK, "solve_initial", _shifted_ach)
    model_shifted = solve_urdf_model_posture(cfg, target)
    base_z = np.mean([(pose_to_se3(*target.get_arm_pose(s)) @ cfg.T_wrist_from_e_star(s))[2, 3]
                      for s in ("left", "right")])
    assert model_shifted.mean_fingertip_floor_z_m == pytest.approx(base_z + 0.0008, abs=5e-5)
    for side in ("left", "right"):
        T_E_expected = model_shifted.T_B_wrist_achieved[side] @ cfg.autolife_kinematics.T_wrist_from_e_star(
            side, cfg.gripper_reference
        )
        assert np.allclose(model_shifted.T_B_E[side], T_E_expected, atol=1e-12)


def test_fixed_target_aborts_on_mid_motion_head_drift(monkeypatch: pytest.MonkeyPatch) -> None:
    """回归测试 #3：若执行中途头部俯仰发生明显漂移 (>5 deg)，须立即中止。"""
    cfg = load_posture_config()
    target = load_rollout_observation(DEFAULT_INIT_POSE_JSON)
    orig_from_mock = SafeMotionExecutor.from_mock
    drift_applied = {"done": False}

    def _from_mock_with_drift(cls, safety_cfg, **kwargs):
        seed = kwargs["initial_obs"]
        seed.head_pos = target.head_pos.copy()
        seed.head_quat_xyzw = target.head_quat_xyzw.copy()
        ex = orig_from_mock(safety_cfg, **kwargs)
        backend = ex._backend
        orig_pub = backend.publish_eef_pose

        def _pub_and_drift(payload):
            orig_pub(payload)
            if not drift_applied["done"]:
                drift_applied["done"] = True
                obs = backend._obs.copy()
                dq = rotvec_to_quat_xyzw(np.array([0.0, math.radians(8.0), 0.0], dtype=np.float64))
                obs.head_quat_xyzw = quat_mul_xyzw(dq, obs.head_quat_xyzw)
                backend.set_state(obs)

        backend.publish_eef_pose = _pub_and_drift
        return ex

    monkeypatch.setattr(SafeMotionExecutor, "from_mock", classmethod(_from_mock_with_drift))
    report = execute_ros2_initial_wrist_pose(target, cfg, ros2_mode="mock")
    assert report["converged"] is False
    assert 1 <= report["steps_executed"] <= 4
    assert report["abort_reason"] is not None and "drifted" in report["abort_reason"]


def test_custom_gripper_knots_export_and_load_round_trip(tmp_path: Path) -> None:
    """回归测试 #4：自定义 YAML 夹爪标定表导出 JSON 经 load_exported_urdf_model_init_pose_json 无损往返。"""
    cfg = load_posture_config()
    custom_grip = replace(
        cfg.autolife_gripper,
        calibration_knots_deg_m=((0.0, 0.100), (180.0, 0.040), (360.0, 0.000)),
    )
    cfg_custom = replace(cfg, autolife_gripper=custom_grip)
    target = load_rollout_observation(DEFAULT_INIT_POSE_JSON)
    target.left_gripper_01, target.right_gripper_01 = 0.5, 0.25
    model = solve_urdf_model_posture(cfg_custom, target)
    exported = export_urdf_model_rollout_init_pose_dict(model, cfg_custom)
    assert exported["gripper_calibration_knots_deg_cm"] == [[0.0, 10.0], [180.0, 4.0], [360.0, 0.0]]

    pose_path = tmp_path / "custom_knots_init_pose.json"
    pose_path.write_text(json.dumps(exported, indent=2), encoding="utf-8")

    with pytest.raises(ValueError, match="mismatch between stage5_observation"):
        load_rollout_init_pose_json(pose_path)
    loaded = load_exported_urdf_model_init_pose_json(pose_path)
    assert loaded["initial_gripper_01"]["left"] == pytest.approx(0.5, abs=1e-9)
    assert loaded["initial_gripper_01"]["right"] == pytest.approx(0.25, abs=1e-9)


def test_ros2_read_count_reduction_and_fuse_exception_caught(monkeypatch: pytest.MonkeyPatch) -> None:
    """回归测试 #5：斜坡阶段避免每步重复读观测，且读观测熔断/异常被捕获为结构化报告而非崩溃。"""
    cfg = load_posture_config()
    cfg_slow = replace(
        cfg,
        initial_posture_solver=replace(
            cfg.initial_posture_solver,
            ros2=replace(cfg.initial_posture_solver.ros2, max_step_m=0.006, pos_tol_m=0.005),
        ),
    )
    target = load_rollout_observation(DEFAULT_INIT_POSE_JSON)
    orig_from_mock = SafeMotionExecutor.from_mock
    captured_backend: dict[str, object] = {}

    def _capture_from_mock(cls, safety_cfg, **kwargs):
        ex = orig_from_mock(safety_cfg, **kwargs)
        captured_backend["backend"] = ex._backend
        return ex

    monkeypatch.setattr(SafeMotionExecutor, "from_mock", classmethod(_capture_from_mock))
    report = execute_ros2_initial_wrist_pose(target, cfg_slow, ros2_mode="mock")
    assert report["converged"] is True
    assert report["steps_executed"] >= 5
    read_count = captured_backend["backend"].read_count
    assert read_count <= report["steps_executed"] + 2
    assert read_count < 2 * report["steps_executed"] + 1

    joints_only = replace(target, head_pos=None, head_quat_xyzw=None)
    report_live = execute_ros2_initial_wrist_pose(joints_only, cfg_slow, ros2_mode="mock")
    assert report_live["converged"] is True
    assert report_live["steps_executed"] >= 5
    live_read_count = captured_backend["backend"].read_count
    assert live_read_count < 2 * report_live["steps_executed"] + 1

    distal = target.copy()
    tip = pose_to_se3(*distal.get_arm_pose("left")) @ cfg.T_wrist_from_e_star("left")
    distal.left_pos[2] += cfg.initial_posture_solver.table_height_m + 0.001 - tip[2, 3]
    with pytest.raises(ValueError, match="fingertip/distal Z"):
        execute_ros2_initial_wrist_pose(distal, cfg_slow)

    def _from_mock_inject_err(cls, safety_cfg, **kwargs):
        ex = orig_from_mock(safety_cfg, **kwargs)
        orig_read = ex.read_observation
        calls = {"n": 0}

        def _failing_read(timeout_s: float = 1.0):
            calls["n"] += 1
            if calls["n"] >= 2:
                ex.trigger_estop("Simulated runtime fuse trip on post-step read")
                raise RuntimeError("E-Stop latched: Simulated runtime fuse trip")
            return orig_read(timeout_s=timeout_s)

        ex.read_observation = _failing_read
        return ex

    monkeypatch.setattr(SafeMotionExecutor, "from_mock", classmethod(_from_mock_inject_err))
    err_report = execute_ros2_initial_wrist_pose(target, cfg_slow, ros2_mode="mock")
    assert err_report["converged"] is False
    assert err_report["estop_active"] is True
    assert err_report["abort_reason"] is not None and "Simulated runtime fuse trip" in err_report["abort_reason"]


def test_joint_limits_reject_incompatible_body_without_changing_pose() -> None:
    cfg = load_posture_config()
    target = _recorded_standby()
    limits = cfg.autolife_kinematics.joint_limits_deg.copy()
    limits["Joint_Ankle"] = (33.510, 33.512)
    narrow = replace(cfg, autolife_kinematics=replace(cfg.autolife_kinematics, joint_limits_deg=limits))
    sol = solve_urdf_model_posture(narrow, target)
    np.testing.assert_array_equal(sol.leg_waist_vec_deg, target.leg_waist_deg)
    target.leg_waist_deg[0] += 0.01
    with pytest.raises(ValueError, match="Joint_Ankle"):
        solve_urdf_model_posture(narrow, target)
    target.neck_deg[1] = -45
    with pytest.raises(ValueError, match="Joint_Neck_Pitch_model"):
        solve_urdf_model_posture(cfg, target)


def test_preview_exports_executable_gripper_target_without_mutating_old_preset():
    cfg = load_posture_config()
    target = load_rollout_observation(DEFAULT_INIT_POSE_JSON)
    model = solve_urdf_model_posture(cfg, target)
    exported = export_urdf_model_rollout_init_pose_dict(model, cfg)
    for side in ("left", "right"):
        assert target.get_gripper_01(side) == 1.0
        assert model.gripper_motor_deg[side] == 10.0
        assert model.gripper_01[side] == pytest.approx(87.5 / 90)
        assert exported["raw_joints_msg"][side + "_gripper_state"]["position"] == [10.0]
        assert exported["stage5_observation"][side + "_gripper_01"] == pytest.approx(87.5 / 90)


def test_controller_limits_cannot_be_widened_by_preview_or_applied_to_feedback():
    cfg = load_posture_config()
    body = cfg.autolife_kinematics
    target = load_rollout_observation(DEFAULT_INIT_POSE_JSON)
    target.neck_deg[1] = -44.0
    loose = {**body.joint_limits_deg, "Joint_Neck_Pitch_model": (-60.0, 60.0)}
    with pytest.raises(ValueError, match="Joint_Neck_Pitch"):
        solve_urdf_model_posture(replace(cfg, autolife_kinematics=replace(body, joint_limits_deg=loose)), target)
    raw = body.body_fk(target.leg_waist_deg, target.neck_deg)
    target.neck_deg[1] = -43.0
    assert se3_error(raw, body.body_fk(target.leg_waist_deg, target.neck_deg))["rot_err_deg"] == pytest.approx(1)


def test_fixed_wrists_zero_table_clipping_for_both_head_angles() -> None:
    import struct
    import xml.etree.ElementTree as ET

    from embodiment_specs import AUTOLIFE_ARM_JOINT_NAMES, AUTOLIFE_NECK_JOINTS
    from se3_math import axis_angle_to_rotmat, make_se3

    cfg = load_posture_config()
    ip = cfg.initial_posture_solver

    target = load_rollout_observation(DEFAULT_INIT_POSE_JSON)
    urdf_path = cfg.autolife_kinematics.model_urdf_path
    root_xml = ET.parse(urdf_path).getroot()
    meshes: dict[str, np.ndarray] = {}
    for link in root_xml.findall("link"):
        vis = link.find("visual")
        if vis is None:
            continue
        mesh_el = vis.find("geometry/mesh")
        if mesh_el is None:
            continue
        cands = list(urdf_path.parent.parent.rglob(Path(mesh_el.attrib["filename"]).name))
        if not cands:
            continue
        orig = vis.find("origin")
        xyz = [float(x) for x in orig.attrib.get("xyz", "0 0 0").split()] if orig is not None else [0.0, 0.0, 0.0]
        rpy = [float(x) for x in orig.attrib.get("rpy", "0 0 0").split()] if orig is not None else [0.0, 0.0, 0.0]
        T_vis = make_se3(rpy_to_rotmat(*rpy), xyz)
        data = cands[0].read_bytes()
        ntri = struct.unpack("<I", data[80:84])[0]
        raw = np.frombuffer(data[84 : 84 + ntri * 50], dtype=np.dtype([("n", "<3f4"), ("v", "<9f4"), ("a", "<u2")]))
        verts = raw["v"].reshape(-1, 3).astype(np.float64)
        meshes[link.attrib["name"]] = verts @ T_vis[:3, :3].T + T_vis[:3, 3]

    joints = []
    for j in root_xml.findall("joint"):
        orig = j.find("origin")
        xyz = [float(x) for x in orig.attrib.get("xyz", "0 0 0").split()] if orig is not None else [0.0, 0.0, 0.0]
        rpy = [float(x) for x in orig.attrib.get("rpy", "0 0 0").split()] if orig is not None else [0.0, 0.0, 0.0]
        ax = j.find("axis")
        axis = [float(x) for x in ax.attrib.get("xyz", "0 0 1").split()] if ax is not None else [0.0, 0.0, 1.0]
        joints.append((j.attrib["name"], j.attrib["type"], j.find("parent").attrib["link"], j.find("child").attrib["link"], make_se3(rpy_to_rotmat(*rpy), xyz), axis))

    assert len(root_xml.findall("link")) == 47
    assert {link.attrib["name"] for link in root_xml.findall("link")} - meshes.keys() == {
        "Link_Ground_Vehicle_X", "Link_Ground_Vehicle_Y", "Link_Ground_Vehicle_Z", "Link_Zero_Point"
    }
    for delta_deg in (0.0, 5.0):
        state = replace(target, neck_deg=target.neck_deg + [0.0, delta_deg, 0.0])
        model = solve_urdf_model_posture(cfg, state)
        assert model.collision_free is True, f"delta_deg={delta_deg} warnings={model.collision_warnings}"
        q_deg = dict(model.leg_waist_deg)
        for n, v in zip(AUTOLIFE_NECK_JOINTS, model.neck_deg):
            q_deg[n] = float(v)
        for s in ("left", "right"):
            for n, v in zip(AUTOLIFE_ARM_JOINT_NAMES[s], model.arm_joints_deg[s]):
                q_deg[n] = float(v)
        tf = {"Link_Zero_Point": np.eye(4, dtype=np.float64)}
        changed = True
        while changed:
            changed = False
            for jname, jtype, parent, child, T_orig, axis in joints:
                if parent in tf and child not in tf:
                    T = tf[parent] @ T_orig
                    if jtype == "revolute":
                        ang = math.radians(float(q_deg.get(jname, 0.0)))
                        if abs(ang) > 1e-15:
                            T = T @ make_se3(axis_angle_to_rotmat(axis, ang), (0.0, 0.0, 0.0))
                    tf[child] = T
                    changed = True
        x_lo = ip.table_front_x_m
        x_hi = ip.table_front_x_m + ip.table_depth_m
        y_half = 0.5 * ip.table_width_m
        for lname, v_local in meshes.items():
            assert lname in tf
            v_w = v_local @ tf[lname][:3, :3].T + tf[lname][:3, 3]
            hit_table = (
                (v_w[:, 0] >= x_lo)
                & (v_w[:, 0] <= x_hi)
                & (np.abs(v_w[:, 1]) <= y_half)
                & (v_w[:, 2] <= ip.table_height_m)
            )
            assert not np.any(hit_table), f"delta_deg={delta_deg}: link {lname} clips tabletop ({int(hit_table.sum())} verts)!"


def test_rollout_init_pose_json_validator_and_mapper_variants(tmp_path: Path) -> None:
    snap_default = load_rollout_init_pose_json(DEFAULT_INIT_POSE_JSON)
    snap_range = load_rollout_init_pose_json(
        DEFAULT_INIT_POSE_JSON,
        gripper_mapper=build_gripper_mapper().autolife,
    )
    snap_unified = load_rollout_init_pose_json(
        DEFAULT_INIT_POSE_JSON,
        gripper_mapper=DEFAULT_UNIFIED_GRIPPER_MAPPER,
    )
    assert snap_default["node_id"] == "0_310"
    assert snap_default["initial_gripper_01"] == {"left": 1.0, "right": 1.0}
    assert snap_default["initial_gripper_01"] == snap_range["initial_gripper_01"] == snap_unified["initial_gripper_01"]
    assert snap_default["measured_T_head"].shape == (4, 4)

    base_raw = json.loads(DEFAULT_INIT_POSE_JSON.read_text(encoding="utf-8"))

    bad_comm = json.loads(json.dumps(base_raw))
    bad_comm["raw_joints_msg"]["neck_joint_state"]["communication_lost"][1] = True
    p_comm = tmp_path / "bad_comm.json"
    p_comm.write_text(json.dumps(bad_comm), encoding="utf-8")
    with pytest.raises(ValueError, match="communication_lost=True"):
        load_rollout_init_pose_json(p_comm)

    bad_bool = json.loads(json.dumps(base_raw))
    bad_bool["raw_joints_msg"]["neck_joint_state"]["communication_lost"][0] = 0
    p_bool = tmp_path / "bad_bool.json"
    p_bool.write_text(json.dumps(bad_bool), encoding="utf-8")
    with pytest.raises(ValueError, match="must be bool"):
        load_rollout_init_pose_json(p_bool)

    bad_quat = json.loads(json.dumps(base_raw))
    bad_quat["raw_eef_msg"]["head_pose"]["rotation"] = [0.5, 0.0, 0.0, 0.0]
    p_quat = tmp_path / "bad_quat.json"
    p_quat.write_text(json.dumps(bad_quat), encoding="utf-8")
    with pytest.raises(ValueError, match="unit-length"):
        load_rollout_init_pose_json(p_quat)

    bad_mirror = json.loads(json.dumps(base_raw))
    bad_mirror["stage5_observation"]["neck_deg"][0] += 1.0
    p_mirror = tmp_path / "bad_mirror.json"
    p_mirror.write_text(json.dumps(bad_mirror), encoding="utf-8")
    with pytest.raises(ValueError, match="mismatch between stage5_observation.neck_deg"):
        load_rollout_init_pose_json(p_mirror)


def test_config_yaml_single_source_of_truth_and_fallbacks(tmp_path: Path) -> None:
    from embodiment_specs import (
        AUTOLIFE_HEAD_FK_CHAIN_TO_HEAD_LINK,
        DEFAULT_MIN_BIMANUAL_TIP_SEP_M,
        DEFAULT_SAFE_WS_MAX_M,
        DEFAULT_SAFE_WS_MIN_M,
    )
    from rigid_body import SerialJointSpec

    raw_yaml = yaml.safe_load(DEFAULT_ROBOT_POSTURE_CONFIG_PATH.read_text(encoding="utf-8"))
    assert "head_fk_chain_to_head_link" not in raw_yaml["autolife"]["kinematics"]

    cfg = load_posture_config()
    assert cfg.autolife_kinematics.head_fk_chain_to_head_link == AUTOLIFE_HEAD_FK_CHAIN_TO_HEAD_LINK
    assert all(isinstance(sp, SerialJointSpec) for sp in cfg.autolife_kinematics.head_fk_chain_to_head_link)

    # 缺省 workspace_bounds_m 自动回退 embodiment_specs 默认安全包络，显式 head_fk_chain_to_head_link 支持测试覆盖
    custom_raw = json.loads(json.dumps(raw_yaml))
    del custom_raw["autolife"]["kinematics"]["workspace_bounds_m"]
    custom_raw["autolife"]["kinematics"]["head_fk_chain_to_head_link"] = [
        {
            "name": sp.name,
            "type": sp.joint_type,
            "xyz_m": list(sp.xyz_m),
            "rpy_rad": list(sp.rpy_rad),
            "axis": list(sp.axis),
        }
        for sp in AUTOLIFE_HEAD_FK_CHAIN_TO_HEAD_LINK
    ]
    custom_path = tmp_path / "custom_chain.yaml"
    custom_path.write_text(yaml.safe_dump(custom_raw), encoding="utf-8")
    custom_cfg = load_posture_config(custom_path)
    assert custom_cfg.autolife_kinematics.head_fk_chain_to_head_link == AUTOLIFE_HEAD_FK_CHAIN_TO_HEAD_LINK
    assert np.allclose(custom_cfg.autolife_kinematics.ws_min_m, DEFAULT_SAFE_WS_MIN_M)
    assert np.allclose(custom_cfg.autolife_kinematics.ws_max_m, DEFAULT_SAFE_WS_MAX_M)
    assert custom_cfg.autolife_kinematics.min_bimanual_tip_sep_m == DEFAULT_MIN_BIMANUAL_TIP_SEP_M


def test_rerun_preview_export_if_available(tmp_path: Path) -> None:
    pytest.importorskip("rerun")
    from robot_posture.rerun_preview import generate_initial_posture_rerun

    out_rrd = tmp_path / "posture_preview.rrd"
    cfg = load_posture_config()
    target = load_rollout_observation(DEFAULT_INIT_POSE_JSON)
    saved = generate_initial_posture_rerun(out_rrd, cfg, model=solve_urdf_model_posture(cfg, target))
    assert saved == out_rrd.resolve()
    assert saved.is_file() and saved.stat().st_size > 0


def test_robot_posture_ast_decoupling_and_onboard_import_boundaries() -> None:
    import ast
    import os
    import subprocess
    import sys

    repo_root = DEFAULT_ROBOT_POSTURE_CONFIG_PATH.parents[1]
    pkg_dir = repo_root / "robot_ops" / "robot_posture"
    py_files = sorted(pkg_dir.glob("*.py"))
    assert len(py_files) == 9
    assert not (pkg_dir / "posture_solver.py").exists()

    forbidden_defs = {
        "_strict_bool",
        "_strict_pos_int",
        "_frozen_vec",
        "_freeze",
        "_project_so3",
        "_req_finite_float",
        "_parse_finite_vec",
        "_bound",
        "KinematicJointSpec",
    }
    forbidden_assign_names = {"LEG_WAIST_JOINT_NAMES", "NECK_JOINT_NAMES"}
    retired_import_prefixes = (
        "robot_posture.posture_solver",
        "rigid_body.arm_ik_7dof",
        "rigid_body.urdf_loader",
        "rigid_body.rollout_init_pose",
        "rigid_body.gripper_four_bar",
        "rigid_body.autolife_extrinsics",
        "robot_safety.gripper_mapper",
        "inference.robot.state_encoder",
        "relative_pose.contract_20d",
        "relative_pose.local_action_delta",
        "relative_pose.gripper_norm",
    )
    forbidden_top_level_onboard = {
        "robot_kinematics",
        "spatial_calibration",
        "cv2",
        "yaml",
        "rclpy",
        "rerun",
        "torch",
        "lerobot",
        "scipy",
    }
    offline_only_files = {"rollout_init_pose.py", "rerun_preview.py"}

    for py_file in py_files:
        src = py_file.read_text(encoding="utf-8")
        assert "build_safety_gripper_mapper" not in src, f"Retired mapper helper in {py_file.name}"
        tree = ast.parse(src, filename=str(py_file))

        if py_file.name not in offline_only_files:
            for top_node in tree.body:
                if isinstance(top_node, ast.Import):
                    for alias in top_node.names:
                        top = alias.name.split(".")[0]
                        assert top not in forbidden_top_level_onboard, (
                            f"Forbidden top-level import {alias.name!r} in onboard {py_file.name}"
                        )
                        assert alias.name not in ("robot_posture.rollout_init_pose", "robot_posture.rerun_preview"), (
                            f"Top-level offline submodule import {alias.name!r} in {py_file.name}"
                        )
                elif isinstance(top_node, ast.ImportFrom) and top_node.module:
                    top = top_node.module.split(".")[0]
                    assert top not in forbidden_top_level_onboard, (
                        f"Forbidden top-level from-import {top_node.module!r} in onboard {py_file.name}"
                    )
                    assert top_node.module not in ("robot_posture.rollout_init_pose", "robot_posture.rerun_preview"), (
                        f"Top-level offline submodule import {top_node.module!r} in {py_file.name}"
                    )

        if py_file.name == "__init__.py":
            for init_node in ast.walk(tree):
                if isinstance(init_node, ast.Import):
                    for alias in init_node.names:
                        assert alias.name != "robot_posture.rollout_init_pose"
                elif isinstance(init_node, ast.ImportFrom):
                    assert init_node.module != "robot_posture.rollout_init_pose"
                    for alias in init_node.names:
                        assert alias.name != "rollout_init_pose"

        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                assert node.name not in forbidden_defs, f"Reinvented definition {node.name!r} in {py_file.name}"
            elif isinstance(node, ast.Assign):
                for tgt in node.targets:
                    if isinstance(tgt, ast.Name):
                        assert tgt.id not in forbidden_assign_names, (
                            f"Duplicated joint constant {tgt.id!r} in {py_file.name}"
                        )
            elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
                assert node.target.id not in forbidden_assign_names, (
                    f"Duplicated joint constant {node.target.id!r} in {py_file.name}"
                )
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith(retired_import_prefixes), (
                        f"Retired import {alias.name!r} in {py_file.name}"
                    )
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert not node.module.startswith(retired_import_prefixes), (
                    f"Retired from-import {node.module!r} in {py_file.name}"
                )

    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(
        str(repo_root / s) if s else str(repo_root)
        for s in ("", "core", "embodiment", "policy", "robot_ops")
    )
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    probe = (
        "import json, sys\n"
        "import robot_posture, robot_posture.ar_overlay, robot_posture.live_probe_cli, robot_posture.ros2_prepare_cli\n"
        "banned = ('robot_kinematics', 'spatial_calibration', 'cv2', 'yaml', 'rclpy', 'rerun', 'torch', 'lerobot', "
        "'scipy', 'robot_posture.rollout_init_pose', 'robot_posture.rerun_preview', 'robot_posture.urdf_posture')\n"
        "print(json.dumps([m for m in banned if m in sys.modules]))\n"
    )
    proc = subprocess.run([sys.executable, "-c", probe], cwd=str(repo_root), env=env, capture_output=True, text=True, check=True)
    assert json.loads(proc.stdout) == []

