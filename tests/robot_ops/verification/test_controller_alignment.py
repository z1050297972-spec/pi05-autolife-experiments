"""AutoLife 310 控制服务 2026-12-25 启动日志与离线规划的交叉核对。"""

import hashlib
import json

import numpy as np
import pytest

from embodiment_specs import AUTOLIFE_ARM_JOINT_NAMES, AUTOLIFE_CONTROLLER_REL_PATH, AUTOLIFE_LEG_WAIST_JOINTS
from robot_posture import config_loader
from robot_posture.rollout_init_pose import DEFAULT_INIT_POSE_JSON
from verification.e2e_sim import make_autolife_arm_ik, run_stage_1_to_5_e2e
from verification.paths import EXP_ROOT, URDF_PATH


def test_controller_snapshot_and_friction_match_onboard_sdk():
    archive = json.loads((EXP_ROOT / AUTOLIFE_CONTROLLER_REL_PATH).read_text())
    source = archive["source"]
    assert source["robot"] == "0_310" and source["robot_version"] == URDF_PATH.stem
    raw = (URDF_PATH.parent.parent / "dynamics" / "robot_v2_2.json").read_bytes()
    assert hashlib.sha256(raw).hexdigest() == source["friction_sha256"] == (
        "0e69e9f39dc7f7766d3af4131ff105a19c902ce39d9f0173d6a138c595436d99"
    )
    model = json.loads(raw)
    assert model["v_stribeck"] == pytest.approx(0.05)
    for names in AUTOLIFE_ARM_JOINT_NAMES.values():
        for name in names:
            assert model["joints"][name]["fv"] > 0
    for name in AUTOLIFE_LEG_WAIST_JOINTS:
        assert model["joints"][name] == {"fv": 0.0, "fc": 0.0, "fs": 0.0}


@pytest.mark.parametrize("key", ["robot", "robot_version"])
def test_planner_rejects_wrong_controller_identity(tmp_path, monkeypatch, key):
    archive = json.loads((EXP_ROOT / AUTOLIFE_CONTROLLER_REL_PATH).read_text())
    archive["source"][key] = "other"
    path = tmp_path / AUTOLIFE_CONTROLLER_REL_PATH
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(archive))
    monkeypatch.setattr(config_loader, "EXP_ROOT", tmp_path)
    with pytest.raises(ValueError, match="controller"):
        make_autolife_arm_ik()


def test_planning_bounds_match_controller_startup_radians():
    ik = make_autolife_arm_ik()
    left_lo, left_hi = ik.joint_limits_rad("left")
    right_lo, right_hi = ik.joint_limits_rad("right")
    np.testing.assert_allclose(
        np.r_[left_lo, right_lo],
        [-2.91454671, -3.12404671, -2.89754671, 0.01745329, -2.93214671, -1.37854671, -1.43114671,
         -2.91454671, -0.29664671, -2.89754671, -2.60054671, -2.93214671, -1.37854671, -1.43114671],
        rtol=0, atol=5e-9,
    )
    np.testing.assert_allclose(
        np.r_[left_hi, right_hi],
        [2.91454671, 0.29664671, 2.89754671, 2.60054671, 2.93214671, 1.37854671, 1.43114671,
         2.91454671, 3.12404671, 2.89754671, -0.01745329, 2.93214671, 1.37854671, 1.43114671],
        rtol=0, atol=5e-9,
    )
    for neck in ((18.1, 0, 0), (0, -43.1, 0), (0, 28.1, 0), (0, 0, 58.1)):
        with pytest.raises(ValueError, match="Neck"):
            make_autolife_arm_ik(neck_deg=neck)
    with pytest.raises(ValueError, match="Waist_Pitch"):
        make_autolife_arm_ik(base_body_joints_deg={"Joint_Waist_Pitch": 114.0})
    make_autolife_arm_ik(neck_deg=(18, -43, 58), base_body_joints_deg={"Joint_Waist_Pitch": 113.96})


def test_replay_joint_speeds_follow_controller_mode():
    for side in ("left", "right"):
        default = make_autolife_arm_ik()
        np.testing.assert_allclose(np.degrees(default.arm_velocity_limits_rad_s(side)), [120] * 7)
        sync = make_autolife_arm_ik(controller_mode="SYNC")
        np.testing.assert_allclose(np.degrees(sync.arm_velocity_limits_rad_s(side)), [90, 90, 120, 150, 180, 180, 180])
        np.testing.assert_array_equal(default.joint_limits_rad(side), sync.joint_limits_rad(side))
    with pytest.raises(ValueError, match="controller_mode"):
        make_autolife_arm_ik(controller_mode="HOME")


def test_closed_loop_report_identifies_applied_joint_limits():
    report, _ = run_stage_1_to_5_e2e(
        raw_episode_dir=None, lerobot_dataset_dir=None, controller_mode="SYNC",
        allow_offline_synthetic=True, synthetic_frames=20,
    )
    stage = report["stage_5_safe_motion_and_7dof_ik"]
    assert stage["controller_mode"] == "SYNC"
    ik = stage["ik_7dof_kinematics"]
    assert ik["effective_velocity_limits_ok"] and ik["urdf_velocity_limits_ok"]
    assert ik["right"]["arm_velocity_limits_deg_s"] == [90, 90, 120, 150, 180, 180, 180]
    assert report["overall_status"] == "PASS"


def test_speed_above_controller_limit_fails_even_when_urdf_allows_it(tmp_path, monkeypatch):
    archive = json.loads((EXP_ROOT / AUTOLIFE_CONTROLLER_REL_PATH).read_text())
    archive["controller"]["ARM_ASYNC_SPEED_LIMIT"] = [0.01] * 7
    path = tmp_path / AUTOLIFE_CONTROLLER_REL_PATH
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(archive))
    monkeypatch.setattr(config_loader, "EXP_ROOT", tmp_path)
    report, _ = run_stage_1_to_5_e2e(
        raw_episode_dir=None, lerobot_dataset_dir=None, allow_offline_synthetic=True, synthetic_frames=20,
    )
    ik = report["stage_5_safe_motion_and_7dof_ik"]["ik_7dof_kinematics"]
    assert ik["urdf_velocity_limits_ok"] is True
    assert ik["effective_velocity_limits_ok"] is False
    assert ik["right"]["arm_vel_exceed_count"] > 0
    assert ik["right"]["gripper_vel_exceed_count"] == 0
    assert ik["right"]["gripper_vel_limit_rad_s"] == 1.0
    assert ik["status"] == report["overall_status"] == "FAIL"


@pytest.mark.parametrize("prep", [0, 24])
def test_recorded_open_start_is_preserved_but_new_commands_stop_at_ten_degrees(prep):
    report, trace = run_stage_1_to_5_e2e(
        raw_episode_dir=None, lerobot_dataset_dir=None, init_pose_json=DEFAULT_INIT_POSE_JSON,
        allow_offline_synthetic=True, synthetic_frames=20, preroll_steps=prep,
    )
    for side in ("left", "right"):
        assert trace["frame_states"][0][side]["motor_deg"] == 0.0
        sent = [row[f"{side}_gripper_target_joints_position"][0] for row in trace["published_gripper_commands"]]
        assert len(sent) == 19 + prep
        assert min(sent) == pytest.approx(10.0) and max(sent) <= 360.0
        assert trace["frame_states"][-1][side]["gap_cm"] == pytest.approx(8.75)
        stage = report["stage_5_safe_motion_and_7dof_ik"]
        assert stage["gripper_motor_range_deg"][side][0] == 0.0
        assert stage["gripper_command_range_deg"][side] == pytest.approx([min(sent), max(sent)], abs=1e-6)
    assert report["overall_status"] == "PASS"
    assert report["stage_5_safe_motion_and_7dof_ik"]["clamped_steps"] == 0
    assert report["stage_5_safe_motion_and_7dof_ik"]["gripper_command_saturation_max_mm"] == pytest.approx(2.5)
