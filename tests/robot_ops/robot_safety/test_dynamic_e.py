"""动态指间参考点的限幅、时序和净空。所有执行器只用模拟后端。"""

import numpy as np
import pytest

from embodiment_specs import (
    VALID_ARM_SIDES, autolife_wrist_to_canonical, get_autolife_T_robot_from_e_star,
)
from gripper_mapping import (
    AutolifeGripperConfig, AutolifeGripperRangeMapper, DEFAULT_AUTOLIFE_GRIPPER_MAPPER as mapper,
)
from policy_contract import EXPECTED_ACTION_SEMANTICS, pack_bimanual_action_20d
from robot_safety import (
    ActionChunkInput, CanonicalEStar20DAdapter, ExecutionMode, SafeMotionExecutor, SafetyConfig,
    make_default_safe_observation,
)
from se3_math import delta_se3_from_axis_angle, pose_to_se3, rotvec_to_quat_xyzw


def _executor(*, tracking_alpha=1., initial_obs=None, **options):
    cfg = SafetyConfig(dynamic_e=True, install_signal_handlers=False, **options)
    adapter = CanonicalEStar20DAdapter(
        T_left_robot_from_e_star=get_autolife_T_robot_from_e_star("left"),
        T_right_robot_from_e_star=get_autolife_T_robot_from_e_star("right"),
    )
    return SafeMotionExecutor.from_mock(
        cfg, adapters={EXPECTED_ACTION_SEMANTICS: adapter},
        initial_obs=initial_obs, tracking_alpha=tracking_alpha,
    )


def _observed_e(obs, side):
    return autolife_wrist_to_canonical(
        pose_to_se3(*obs.get_arm_pose(side)), side,
        opening_m=mapper.gripper_01_to_opening_m(obs.get_gripper_01(side)),
    )


def _commanded_e(arm):
    return autolife_wrist_to_canonical(
        pose_to_se3(arm.target_pos, arm.target_quat_xyzw), arm.side,
        opening_m=mapper.motor_deg_to_opening_m(arm.target_gripper_deg),
    )


def test_pure_grip_keeps_both_centers_at_anchor_using_only_reachable_openings():
    anchor = make_default_safe_observation()
    anchor.left_gripper_01 = mapper.opening_mm_to_01(87.)
    anchor.right_gripper_01 = mapper.opening_mm_to_01(80.)
    hold = pack_bimanual_action_20d(np.eye(4), .06458, np.eye(4), .0967)
    chunk = ActionChunkInput(1, anchor, np.stack([hold] * 3), EXPECTED_ACTION_SEMANTICS)
    with _executor(active_arms=VALID_ARM_SIDES) as executor:
        report = executor.execute_chunk(chunk, k_exec=3, hz=10.)
    assert not report.aborted and report.executed_steps == 3
    first, second, last = report.steps
    assert first.left.gripper_step_clamped and first.clamped
    assert mapper.motor_deg_to_opening_mm(first.left.target_gripper_deg) == pytest.approx(73.5)
    assert mapper.motor_deg_to_opening_mm(first.right.target_gripper_deg) == pytest.approx(87.5)
    assert first.right.target_pos[0] > anchor.right_pos[0]
    assert (last.left.target_pos[0] - anchor.left_pos[0]) * 1000 == pytest.approx(-8.671, abs=.003)
    for result in report.steps:
        for side in VALID_ARM_SIDES:
            np.testing.assert_allclose(_commanded_e(getattr(result, side)), _observed_e(anchor, side), atol=1e-10)
    np.testing.assert_allclose(second.left.target_pos, last.left.target_pos, atol=1e-10)


def test_subdivision_includes_non_linear_wrist_motion_when_only_the_gap_changes():
    anchor = make_default_safe_observation()
    anchor.left_gripper_01 = mapper.opening_mm_to_01(87.)
    row = pack_bimanual_action_20d(np.eye(4), .080, np.eye(4), .072)
    chunk = ActionChunkInput(1, anchor, row[None], EXPECTED_ACTION_SEMANTICS)
    with _executor(active_arms=VALID_ARM_SIDES, max_step_m=.002, max_test_scale_m=.002) as ex:
        plan, ticks = ex.plan_substeps(chunk, k_exec=1, hz=10.)
        assert ticks == (0, 2)
        report = ex.execute_chunk(plan, k_exec=ticks[-1], hz=10.)
    assert not report.aborted and not report.clamped_steps
    np.testing.assert_allclose(plan.raw_chunk[:, 9], [.0835, .08])
    for step in report.steps:
        assert np.linalg.norm(step.left.clamped_delta_pos) <= .002
        np.testing.assert_allclose(_commanded_e(step.left), _observed_e(anchor, "left"), atol=1e-10)


def test_slow_following_clamps_each_substep_against_feedback_without_moving_the_anchor():
    obs = make_default_safe_observation()
    obs.left_gripper_01 = mapper.opening_mm_to_01(87.)
    row = pack_bimanual_action_20d(np.eye(4), .060, np.eye(4), .072)
    with _executor(
        mode=ExecutionMode.CLOSED_LOOP_SAFE, active_arms=VALID_ARM_SIDES, initial_obs=obs, tracking_alpha=.1,
    ) as ex:
        anchor = ex.read_observation()
        chunk = ActionChunkInput(1, anchor, row[None], EXPECTED_ACTION_SEMANTICS)
        plan, ticks = ex.plan_substeps(chunk, k_exec=1, hz=10.)
        report = ex.execute_chunk(plan, k_exec=ticks[-1], hz=10.)
        actual = ex.read_observation()
    assert not report.aborted and report.clamped_steps == 3
    previous = measured = .087
    for result in report.steps:
        opening = mapper.motor_deg_to_opening_m(result.left.target_gripper_deg)
        assert 0 <= previous - opening < .007417
        assert 0 <= measured - opening < .007417
        np.testing.assert_allclose(_commanded_e(result.left), _observed_e(anchor, "left"), atol=1e-10)
        previous = opening
        measured += .1 * (opening - measured)
    assert mapper.gripper_01_to_opening_m(actual.left_gripper_01) == pytest.approx(measured)
    assert measured > previous > .060


def test_reversal_during_lag_respects_last_command_and_keeps_the_original_rotated_anchor():
    anchor = make_default_safe_observation()
    anchor.right_gripper_01 = mapper.opening_mm_to_01(80.)
    anchor.right_quat_xyzw = rotvec_to_quat_xyzw([.3, -.6, .2])
    dT = delta_se3_from_axis_angle([0, 1, 0], 1.5, [.002, .003, -.001])
    with _executor(max_gripper_step_01=.1) as ex:
        def step(gap, feedback):
            return ex.validate_and_step(
                feedback, anchor_obs=anchor, action_semantics=EXPECTED_ACTION_SEMANTICS,
                raw_action=pack_bimanual_action_20d(np.eye(4), .072, dT, gap),
            )
        closing = step(.04, anchor)
        delayed = anchor.copy()
        delayed.right_gripper_01 = mapper.opening_mm_to_01(79.)
        delayed.right_pos[0] += .001
        opening = step(.09, delayed)
    assert closing.accepted and opening.accepted
    assert mapper.motor_deg_to_opening_mm(closing.right.target_gripper_deg) == pytest.approx(71.)
    assert mapper.motor_deg_to_opening_mm(opening.right.target_gripper_deg) == pytest.approx(80.)
    for result in (closing, opening):
        assert result.right.gripper_step_clamped
        np.testing.assert_allclose(_commanded_e(result.right), _observed_e(anchor, "right") @ dT, atol=1e-10)


def test_dynamic_e_rejects_adapter_with_inconsistent_motor_calibration():
    custom = AutolifeGripperRangeMapper(AutolifeGripperConfig(10., 360., 5., ((10., .08), (360., .01))))
    adapter = CanonicalEStar20DAdapter(
        T_left_robot_from_e_star=get_autolife_T_robot_from_e_star("left"),
        T_right_robot_from_e_star=get_autolife_T_robot_from_e_star("right"),
        gripper_mapper=custom,
    )
    with _executor() as ex, pytest.raises(ValueError, match="calibration"):
        ex.register_adapter(EXPECTED_ACTION_SEMANTICS, adapter)


def test_coupled_rotation_under_wrist_and_gap_lag_preserves_the_contact_center():
    anchor = make_default_safe_observation()
    anchor.right_gripper_01 = mapper.opening_m_to_01(.085)
    command = pack_bimanual_action_20d(
        np.eye(4), .072, delta_se3_from_axis_angle([0, 0, 1], 28.), .04,
    )
    feedback = anchor.copy()
    with _executor(max_step_m=.012, max_rot_deg=4.) as ex:
        for _ in range(3):
            result = ex.validate_and_step(
                feedback, raw_action=command, anchor_obs=anchor, action_semantics=EXPECTED_ACTION_SEMANTICS,
            )
            assert result.accepted and result.right.rot_step_clamped and result.right.gripper_step_clamped
            np.testing.assert_allclose(
                _commanded_e(result.right)[:3, 3], _observed_e(anchor, "right")[:3, 3], atol=1e-10,
            )
            assert np.linalg.norm(result.right.clamped_delta_pos) <= .012
            feedback.right_pos += .35 * result.right.clamped_delta_pos
            feedback.right_gripper_01 += .15 * (result.right.target_gripper_01 - feedback.right_gripper_01)


def test_dynamic_e_fails_closed_without_calibrated_tools_and_with_an_empty_grip_interval():
    obs = make_default_safe_observation()
    with SafeMotionExecutor.from_mock(SafetyConfig(dynamic_e=True, install_signal_handlers=False)) as ex:
        missing = ex.validate_and_step(obs, target_poses={"right": obs.get_arm_pose("right")})
    assert not missing.accepted and "calibrated" in missing.rejection_reason
    obs.right_gripper_01 = 1.
    with _executor(max_gripper_step_01=.005) as ex:
        rejected = ex.validate_and_step(
            obs, raw_action=pack_bimanual_action_20d(np.eye(4), .072, np.eye(4), .09),
            action_semantics=EXPECTED_ACTION_SEMANTICS,
        )
    assert not rejected.accepted and "Empty feasible gripper interval" in rejected.rejection_reason


def test_dynamic_e_does_not_decode_noncanonical_action_blocks():
    obs = make_default_safe_observation()
    with _executor() as ex:
        report = ex.execute_chunk(ActionChunkInput(1, obs, np.zeros((1, 7)), "delta_eef_7d"))
    assert report.aborted and not report.executed_steps and not report.published_steps


@pytest.mark.parametrize("gap,target,z,limit,safe", [
    (.080, .020, .835, .15, True),   # 限幅后仍有净空，不能按原始闭爪目标拒绝。
    (.080, .020, .835, 1., False),   # 腕不动，闭爪前伸触桌。
    (.020, .080, .835, 1., False),   # 反馈仍然过低，不能假定已张开。
    (0., .0128, .84212, 1., False),  # 两个端点均安全，行程内存在最大伸出点。
])
def test_table_checks_feedback_and_entire_reachable_gap_interval(gap, target, z, limit, safe):
    obs = make_default_safe_observation()
    obs.left_pos[2] = z
    obs.left_quat_xyzw = rotvec_to_quat_xyzw([0., np.pi/2, 0.])
    obs.left_gripper_01 = mapper.opening_m_to_01(gap)
    with _executor(active_arms=("left",), table_height_m=.6, max_gripper_step_01=limit) as ex:
        result = ex.validate_and_step(
            obs, target_poses={"left": obs.get_arm_pose("left")},
            target_grippers_01={"left": mapper.opening_m_to_01(target)},
        )
    assert result.accepted is safe
    if not safe:
        assert "fingertip" in result.rejection_reason and not result.published


def test_opening_lag_cannot_hide_table_contact_at_the_compensated_wrist_target():
    obs = make_default_safe_observation()
    obs.left_pos[2] = .846
    obs.left_quat_xyzw = rotvec_to_quat_xyzw([0., np.pi/2, 0.])
    obs.left_gripper_01 = mapper.opening_m_to_01(.020)
    hold = pack_bimanual_action_20d(np.eye(4), .080, np.eye(4), .072)
    with _executor(active_arms=("left",), table_height_m=.6, max_gripper_step_01=1.) as ex:
        result = ex.validate_and_step(obs, raw_action=hold, action_semantics=EXPECTED_ACTION_SEMANTICS)
    assert not result.accepted and "fingertip" in result.rejection_reason


def test_delayed_previous_wrist_command_is_checked_with_new_gripper_target():
    obs = make_default_safe_observation()
    obs.left_pos[2] = .836
    obs.left_quat_xyzw = rotvec_to_quat_xyzw([0., np.pi/2, 0.])
    obs.left_gripper_01 = mapper.opening_mm_to_01(80.)
    with _executor(active_arms=("left",), table_height_m=.6) as ex:
        low, quat = obs.get_arm_pose("left")
        low[2] = .831
        first = ex.validate_and_step(
            obs, target_poses={"left": (low, quat)}, target_grippers_01={"left": obs.left_gripper_01},
        )
        assert first.accepted
        second = ex.validate_and_step(
            obs, target_poses={"left": obs.get_arm_pose("left")},
            target_grippers_01={"left": mapper.opening_mm_to_01(66.5)},
        )
    assert not second.accepted and "fingertip" in second.rejection_reason


@pytest.mark.parametrize("angle,base_floor,safe", [(-2., .65, False), (2., .65, True), (2., .66, False)])
def test_measured_plane_and_horizontal_floor_are_both_enforced(angle, base_floor, safe):
    obs = make_default_safe_observation()
    obs.left_pos[2] = .89
    obs.left_quat_xyzw = rotvec_to_quat_xyzw([0., np.pi/2, 0.])
    table = delta_se3_from_axis_angle([0, 1, 0], angle, [0., 0., .65])
    with _executor(active_arms=("left",), table_height_m=base_floor, T_base_from_table=table) as ex:
        result = ex.validate_and_step(obs, target_poses={"left": obs.get_arm_pose("left")})
    assert result.accepted is safe
    if not safe:
        assert "fingertip" in result.rejection_reason


def test_tilted_pad_edge_and_separated_wrists_with_adjacent_open_fingers_are_checked():
    obs = make_default_safe_observation()
    obs.left_quat_xyzw = np.array([0., 0., 0., 1.])
    obs.left_pos[2] = .659
    with _executor(active_arms=("left",), table_height_m=.6) as ex:
        result = ex.validate_and_step(obs, target_poses={"left": obs.get_arm_pose("left")})
    assert not result.accepted and "fingertip" in result.rejection_reason

    obs = make_default_safe_observation()
    obs.right_pos[1] = obs.left_pos[1] - .090
    with _executor(active_arms=("left",)) as ex:
        result = ex.validate_and_step(obs, target_poses={"left": obs.get_arm_pose("left")})
    assert not result.accepted and "Bimanual fingertip" in result.rejection_reason


def test_bimanual_separation_includes_contact_edges_of_opposing_pads():
    obs = make_default_safe_observation()
    obs.left_pos = np.array([.19, 0., .85])
    obs.left_quat_xyzw = np.array([0., 0., 0., 1.])
    obs.right_pos = np.array([.66263609, .00281512, .85000288])
    obs.right_quat_xyzw = np.array([0., 0., 1., 0.])
    with _executor(active_arms=("left",)) as ex:
        result = ex.validate_and_step(
            obs, target_poses={"left": (np.array([.20, 0., .85]), obs.left_quat_xyzw)},
        )
    assert not result.accepted and "Bimanual fingertip" in result.rejection_reason


def test_clearance_uses_adapter_calibration_instead_of_nominal_closed_pose():
    obs = make_default_safe_observation()
    obs.left_pos[2] = .84
    obs.left_quat_xyzw = rotvec_to_quat_xyzw([0., np.pi/2, 0.])
    calibrated = get_autolife_T_robot_from_e_star("left")
    calibrated[0, 3] += .025
    adapter = CanonicalEStar20DAdapter(
        T_left_robot_from_e_star=calibrated, T_right_robot_from_e_star=get_autolife_T_robot_from_e_star("right"),
    )
    with _executor(active_arms=("left",), table_height_m=.6) as ex:
        ex.register_adapter(EXPECTED_ACTION_SEMANTICS, adapter)
        result = ex.validate_and_step(
            obs, raw_action=pack_bimanual_action_20d(np.eye(4), .072, np.eye(4), .072),
            action_semantics=EXPECTED_ACTION_SEMANTICS,
        )
    assert not result.accepted and "fingertip" in result.rejection_reason
