"""RTC 剩余累计动作换锚的双臂桌面目标契约。"""

import numpy as np
import pytest

import policy_contract as pc
from se3_math import delta_se3_from_axis_angle


def test_reanchor_remaining_actions_matches_direct_encoding_from_new_frame() -> None:
    left = [
        delta_se3_from_axis_angle([1, 0, 0], 70, [0.3, 0.2, 0.1]),
        delta_se3_from_axis_angle([0, 1, 0], 35, [0.4, 0.3, 0.2]),
        delta_se3_from_axis_angle([0, 0, 1], 90, [0.5, 0.1, 0.2]),
        np.eye(4),
    ]
    right = [
        delta_se3_from_axis_angle([0, 1, 0], -50, [0.4, -0.2, 0.3]),
        delta_se3_from_axis_angle([0, 0, 1], -25, [0.5, -0.3, 0.2]),
        np.eye(4),
        delta_se3_from_axis_angle([1, 0, 0], -90, [0.6, -0.1, 0.1]),
    ]
    gl, gr = [0.01, 0.02, 0.03, 0.04], [0.07, 0.06, 0.05, 0.04]
    old = pc.pack_state_20d_from_se3(left[0], gl[0], right[0], gr[0])
    new = pc.pack_state_20d_from_se3(left[1], gl[1], right[1], gr[1])
    actions = pc.encode_chunk_anchored_actions_20d(left, gl, right, gr, start_idx=0, chunk_size=4)
    expected = pc.encode_chunk_anchored_actions_20d(left, gl, right, gr, start_idx=1, chunk_size=3)
    actions.setflags(write=False)

    actual = pc.reanchor_action_chunk_20d(actions[1:], old, new)

    np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-12)
    np.testing.assert_array_equal(actual[:, [9, 19]], actions[1:, [9, 19]])


@pytest.mark.parametrize("source", ["actions", "old_state", "new_state"])
@pytest.mark.parametrize("rotation", [[0, 0, 0, 0, 1, 0], [1, 0, 0, 2, 1e-7, 0]])
def test_reanchor_rejects_degenerate_rotations_even_on_identity_change(source, rotation) -> None:
    state = pc.pack_state_20d_from_se3(np.eye(4), 0.03, np.eye(4), 0.04)
    inputs = dict(actions=np.stack([state, state]), old_state=state.copy(), new_state=state.copy())
    inputs[source].reshape(-1, 20)[-1, 13:19] = rotation

    with pytest.raises(ValueError, match="rot6d"):
        pc.reanchor_action_chunk_20d(**inputs)


def test_reanchor_keeps_unclipped_model_openings_and_does_not_mutate_input() -> None:
    state = pc.pack_state_20d_from_se3(np.eye(4), 0.03, np.eye(4), 0.04)
    actions = state[None, :].astype(np.float32)
    actions[0, [9, 19]] = [0.0976, -0.0002]
    actions[0, 3:9] = [1.01, 0, 0, 0.01, 0.99, 0]
    original = actions.copy()

    actual = pc.reanchor_action_chunk_20d(actions, state, state)

    np.testing.assert_array_equal(actions, original)
    np.testing.assert_array_equal(actual[:, [9, 19]], original[:, [9, 19]])
    np.testing.assert_allclose(actual[0, :9], pc.IDENTITY_POSE9D_F64, atol=1e-12)


@pytest.mark.parametrize("source", ["actions", "old_state", "new_state"])
@pytest.mark.parametrize("problem", ["wrong_rank", "wrong_width", "nonfinite"])
def test_reanchor_requires_finite_chunk_and_single_state_vectors(source, problem) -> None:
    state = pc.pack_state_20d_from_se3(np.eye(4), 0.03, np.eye(4), 0.04)
    inputs = dict(actions=state[None, :].copy(), old_state=state.copy(), new_state=state.copy())
    if problem == "wrong_rank":
        inputs[source] = inputs[source][None, ...]
    elif problem == "wrong_width":
        inputs[source] = inputs[source][..., :-1]
    else:
        inputs[source][..., 9] = np.nan
    with pytest.raises(ValueError, match=source):
        pc.reanchor_action_chunk_20d(**inputs)


def test_reanchor_requires_at_least_one_remaining_action() -> None:
    state = pc.pack_state_20d_from_se3(np.eye(4), 0.03, np.eye(4), 0.04)
    with pytest.raises(ValueError, match="actions"):
        pc.reanchor_action_chunk_20d(np.empty((0, 20)), state, state)
