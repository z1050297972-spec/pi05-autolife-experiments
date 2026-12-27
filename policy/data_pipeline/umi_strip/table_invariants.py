"""校验桌面系下各手的单步闭合、夹爪时序与末帧保持。"""

from __future__ import annotations

from typing import Any

import numpy as np

from policy_contract import ARM_OFFSETS
from se3_math import geodesic_angle_deg_batch, rot6d_col_major_to_rotmat_batch


def table_transition_errors(states: np.ndarray, actions: np.ndarray) -> tuple[float, float]:
    """在每只手上独立验证 T(t) @ Δ(t) = T(t+1)，覆盖双手共同平移的情况。"""
    if len(states) < 2 or states.shape != actions.shape or states.shape[1:] != (20,):
        raise ValueError("Table states and actions require matching (L>=2, 20) arrays.")
    if not np.isfinite(states).all() or not np.isfinite(actions).all():
        raise ValueError("Non-finite table states or actions.")
    pos_err = rot_err = 0.0
    for off in ARM_OFFSETS:
        xyz, rot = slice(off, off + 3), slice(off + 3, off + 9)
        p = states[:, xyz].astype(np.float64)
        R = rot6d_col_major_to_rotmat_batch(states[:, rot])
        dp = actions[:-1, xyz].astype(np.float64)
        dR = rot6d_col_major_to_rotmat_batch(actions[:-1, rot])
        residual = p[:-1] + np.einsum("nij,nj->ni", R[:-1], dp) - p[1:]
        pos_err = max(pos_err, float(np.max(np.linalg.norm(residual, axis=1))))
        rot_err = max(rot_err, float(np.max(geodesic_angle_deg_batch(R[:-1] @ dR, R[1:]))))
    return pos_err, rot_err


def _terminal_hold_errors(
    states_f32: np.ndarray, actions_f32: np.ndarray
) -> tuple[list[float], list[float], list[float]]:
    """校验末帧动作为 ``[I_4, g_L[L-1], I_4, g_R[L-1]]``。"""
    term_act = actions_f32[-1]
    pos_errs: list[float] = []
    rot_errs: list[float] = []
    eye3 = np.eye(3, dtype=np.float64)
    for off in (0, 10):
        t_R = rot6d_col_major_to_rotmat_batch(term_act[off + 3 : off + 9])
        pos_errs.append(float(np.linalg.norm(term_act[off : off + 3])))
        rot_errs.append(float(geodesic_angle_deg_batch(t_R, eye3)))
    grip_errs = [
        abs(float(term_act[9]) - float(states_f32[-1, 9])),
        abs(float(term_act[19]) - float(states_f32[-1, 19])),
    ]
    return pos_errs, rot_errs, grip_errs


def verify_episode_geometric_invariants(
    episodes_data: list[tuple[int, np.ndarray, np.ndarray]],
    *,
    max_closure_pos_err_m: float = 1e-4,
    max_closure_rot_err_deg: float = 1e-2,
) -> dict[str, Any]:
    """在全部 episode 上校验两只手各自的桌面位姿闭合、夹爪对齐与末帧原地保持。"""
    max_pos_err_m = 0.0
    max_rot_err_deg = 0.0
    max_grip_err = 0.0
    max_term_pos_err_m = 0.0
    max_term_rot_err_deg = 0.0
    total_transitions = 0

    for ep_idx, states_f32, actions_f32 in episodes_data:
        pos_err, rot_err = table_transition_errors(states_f32, actions_f32)
        grip_err = float(np.max(np.abs(actions_f32[:-1, [9, 19]] - states_f32[1:, [9, 19]])))
        max_pos_err_m = max(max_pos_err_m, pos_err)
        max_rot_err_deg = max(max_rot_err_deg, rot_err)
        max_grip_err = max(max_grip_err, grip_err)
        total_transitions += len(states_f32) - 1

        term_pos, term_rot, term_grip = _terminal_hold_errors(states_f32, actions_f32)
        max_term_pos_err_m = max(max_term_pos_err_m, *term_pos)
        max_term_rot_err_deg = max(max_term_rot_err_deg, *term_rot)
        max_grip_err = max(max_grip_err, *term_grip)

    if max_pos_err_m > max_closure_pos_err_m or max_rot_err_deg > max_closure_rot_err_deg:
        raise AssertionError(
            f"Table-frame SE(3) closure check failed: "
            f"max_pos_err={max_pos_err_m:.3e} m (limit {max_closure_pos_err_m}), "
            f"max_rot_err={max_rot_err_deg:.3e} deg (limit {max_closure_rot_err_deg})"
        )
    if max_grip_err > 1e-6:
        raise AssertionError(f"Gripper action/state parity failed: max_err={max_grip_err:.3e}")
    if max_term_pos_err_m > 1e-6 or max_term_rot_err_deg > 1e-4:
        raise AssertionError(
            f"Terminal hold check failed: pos={max_term_pos_err_m:.3e} m, rot={max_term_rot_err_deg:.3e} deg"
        )

    return {
        "status": "PASS",
        "episodes_checked": len(episodes_data),
        "transitions_checked": total_transitions,
        "table_closure_max_pos_err_m": max_pos_err_m,
        "table_closure_max_rot_err_deg": max_rot_err_deg,
        "gripper_action_state_max_abs_err": max_grip_err,
        "terminal_hold_max_pos_err_m": max_term_pos_err_m,
        "terminal_hold_max_rot_err_deg": max_term_rot_err_deg,
    }


__all__ = ["table_transition_errors", "verify_episode_geometric_invariants"]
