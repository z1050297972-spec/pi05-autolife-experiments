"""AutoLife 指间 E 的离线反馈与策略接口验证。"""

import numpy as np
import pytest

from embodiment_specs import VALID_GRIPPER_REFS, get_autolife_T_robot_from_e_star
from gripper_mapping import DEFAULT_AUTOLIFE_GRIPPER_MAPPER as mapper
from inference.configs import DEFAULT_ROBOT_CONFIG_PATH
from inference.robot.client import parse_client_args
from inference.robot.safety_adapter import build_safety_executor, load_safety_api
from inference.robot.state_encoder import observation_to_state_vector
from robot_safety import make_default_safe_observation, parse_joints_status_payload
from se3_math import delta_se3_from_axis_angle, rotvec_to_quat_xyzw


def test_dynamic_state_uses_motor_feedback_in_table_axes_with_no_command_projection():
    feedback = parse_joints_status_payload({
        "left_gripper_state": {"position": [mapper.min_motor_deg]},
        "right_gripper_state": {"position": [mapper.knots_deg_m[1][0]]},
    })
    obs = make_default_safe_observation()
    obs.left_gripper_01 = feedback["left_gripper_01"]
    obs.right_gripper_01 = feedback["right_gripper_01"]
    table = delta_se3_from_axis_angle([0, 0, 1], 90., [.4, -.2, .76])
    fixed = observation_to_state_vector(obs, T_base_from_table=table)
    state = observation_to_state_vector(obs, T_base_from_table=table, dynamic_e=True)
    assert state.dtype == np.float32 and state.shape == (20,)
    np.testing.assert_allclose(state[[9, 19]], [mapper.max_open_m, mapper.knots_deg_m[1][1]])
    expected = fixed.copy()
    # 腕部 -X 是此桌面系的 +Y，回缩量来自双侧接触面离线提取。
    expected[[1, 11]] += [.018089, .004766]
    np.testing.assert_allclose(state, expected, atol=3e-6, rtol=0.)
    np.testing.assert_array_equal(fixed, observation_to_state_vector(obs, T_base_from_table=table))
    with pytest.raises(ValueError):
        observation_to_state_vector(obs, "eef20d", dynamic_e=True)


@pytest.mark.parametrize("mode", ["dry_run", "step_confirm", "closed_loop_safe"])
def test_standard_rollout_uses_dynamic_e_unless_explicitly_disabled(mode):
    args = ["--config", str(DEFAULT_ROBOT_CONFIG_PATH), "--mode", mode]
    assert parse_client_args(args)[0].dynamic_e is True
    assert parse_client_args([*args, "--no-dynamic-e"])[0].dynamic_e is False


def test_dynamic_e_is_opt_in_and_requires_the_calibrated_path(caplog):
    assert parse_client_args([])[0].dynamic_e is False
    assert parse_client_args(["--dynamic-e", "--no-dynamic-e"])[0].dynamic_e is False
    with pytest.raises(SystemExit):
        parse_client_args(["--dynamic-e", "--state-format", "eef20d"])
    args, _ = parse_client_args(["--dynamic-e"])
    api = load_safety_api(allow_fallback=False)
    options = dict(mode="dry_run", dynamic_e=args.dynamic_e, install_signal_handlers=False)
    caplog.set_level("INFO", logger="inference.safety_adapter")
    with build_safety_executor(api, **options) as executor:
        assert executor.config.dynamic_e is True
        assert "dynamic_e=True" in caplog.text
    with pytest.raises(ValueError):
        build_safety_executor(api, **options, register_canonical_e_star=False)


@pytest.mark.parametrize("reference", VALID_GRIPPER_REFS)
def test_all_policy_references_protect_the_same_physical_pad(reference):
    obs = make_default_safe_observation()
    obs.left_quat_xyzw = rotvec_to_quat_xyzw([0., np.pi/2, 0.])
    with build_safety_executor(
        load_safety_api(allow_fallback=False), mode="dry_run", dynamic_e=True, table_height_m=.6,
        active_arms=("left",), install_signal_handlers=False, gripper_reference=reference,
    ) as executor:
        obs.left_pos[2] = .835
        assert executor.validate_and_step(obs, target_poses={"left": obs.get_arm_pose("left")}).accepted
        obs.left_pos[2] = .831
        assert not executor.validate_and_step(obs, target_poses={"left": obs.get_arm_pose("left")}).accepted


def test_dynamic_state_supports_registered_extrinsics_with_rotated_correction():
    obs = make_default_safe_observation()
    left = get_autolife_T_robot_from_e_star("left")
    rotated = delta_se3_from_axis_angle([0., 0., 1.], 90., [.01, 0., 0.]) @ left
    state = observation_to_state_vector(
        obs, T_base_from_table=np.eye(4), dynamic_e=True, T_robot_E_left=rotated,
    )
    assert state[0] == pytest.approx(obs.left_pos[0] + rotated[0, 3])
    assert state[2] == pytest.approx(obs.left_pos[2] - rotated[1, 3] + .010260, abs=3e-6)
