"""Episode 级纯 ``umi`` 双爪 SE(3) 几何不变量校验。

对每条 episode 校验：
1. 左爪状态 ``[0:9]`` 恒为精确单位阵 ``I_4``；
2. 逐步双爪闭合恒等式 ``H_{t+1} == inv(Delta_L(t)) @ H_t @ Delta_R(t)``；
3. 夹爪动作与下一帧状态严格对齐；
4. 末帧动作为精确原地保持 ``[I_4, g_L[L-1], I_4, g_R[L-1]]``。
"""

from __future__ import annotations

from typing import Any

import numpy as np

from relative_pose.inter_hand_state import IDENTITY_POSE9D_F32
from se3_math.rot6d import rot6d_col_major_to_rotmat_batch
from se3_math.rotation_matrix import geodesic_angle_deg_batch


def _inter_hand_closure_errors(
    states_f32: np.ndarray, actions_f32: np.ndarray
) -> tuple[float, float, float, float, int]:
    """逐步转移校验 ``H_{t+1} == inv(Delta_L) @ H_t @ Delta_R``，返回 (位置误差, 旋转误差, 左/右夹爪误差, 转移数)。"""
    L = int(states_f32.shape[0])
    p_H = states_f32[:, 10:13].astype(np.float64)
    R_H = rot6d_col_major_to_rotmat_batch(states_f32[:, 13:19])
    if L < 2:
        return 0.0, 0.0, 0.0, 0.0, 0

    dp_L = actions_f32[:-1, 0:3].astype(np.float64)
    dR_L = rot6d_col_major_to_rotmat_batch(actions_f32[:-1, 3:9])
    dp_R = actions_f32[:-1, 10:13].astype(np.float64)
    dR_R = rot6d_col_major_to_rotmat_batch(actions_f32[:-1, 13:19])

    dR_L_T = np.swapaxes(dR_L, -1, -2)
    p_mid = p_H[:-1] + np.einsum("nij,nj->ni", R_H[:-1], dp_R)
    R_mid = np.matmul(R_H[:-1], dR_R)
    p_pred = np.einsum("nij,nj->ni", dR_L_T, p_mid - dp_L)
    R_pred = np.matmul(dR_L_T, R_mid)

    pos_err = float(np.max(np.linalg.norm(p_pred - p_H[1:], axis=-1)))
    rot_err = float(np.max(geodesic_angle_deg_batch(R_pred, R_H[1:])))
    g_err_l = float(np.max(np.abs(actions_f32[:-1, 9] - states_f32[1:, 9])))
    g_err_r = float(np.max(np.abs(actions_f32[:-1, 19] - states_f32[1:, 19])))
    return pos_err, rot_err, g_err_l, g_err_r, L - 1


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
    """在全部 episode 上校验左爪 ``I_4``、双爪 SE(3) 闭合、夹爪对齐与末帧原地保持。"""
    max_pos_err_m = 0.0
    max_rot_err_deg = 0.0
    max_grip_err = 0.0
    max_term_pos_err_m = 0.0
    max_term_rot_err_deg = 0.0
    max_left_id_err = 0.0
    total_transitions = 0

    for ep_idx, states_f32, actions_f32 in episodes_data:
        left_id_err = float(
            np.max(np.abs(states_f32[:, 0:9] - IDENTITY_POSE9D_F32[None, :]))
        )
        max_left_id_err = max(max_left_id_err, left_id_err)

        pos_err, rot_err, g_err_l, g_err_r, n_trans = _inter_hand_closure_errors(
            states_f32, actions_f32
        )
        max_pos_err_m = max(max_pos_err_m, pos_err)
        max_rot_err_deg = max(max_rot_err_deg, rot_err)
        max_grip_err = max(max_grip_err, g_err_l, g_err_r)
        total_transitions += n_trans

        term_pos, term_rot, term_grip = _terminal_hold_errors(states_f32, actions_f32)
        max_term_pos_err_m = max(max_term_pos_err_m, *term_pos)
        max_term_rot_err_deg = max(max_term_rot_err_deg, *term_rot)
        max_grip_err = max(max_grip_err, *term_grip)

        if left_id_err > 0.0:
            raise AssertionError(f"Episode {ep_idx}: left pose not exact I_4 (err={left_id_err})")

    if max_pos_err_m > max_closure_pos_err_m or max_rot_err_deg > max_closure_rot_err_deg:
        raise AssertionError(
            f"Inter-hand SE(3) closure check failed: "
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
        "left_identity_max_abs_err": max_left_id_err,
        "inter_hand_closure_max_pos_err_m": max_pos_err_m,
        "inter_hand_closure_max_rot_err_deg": max_rot_err_deg,
        "gripper_action_state_max_abs_err": max_grip_err,
        "terminal_hold_max_pos_err_m": max_term_pos_err_m,
        "terminal_hold_max_rot_err_deg": max_term_rot_err_deg,
    }


__all__ = ["verify_episode_geometric_invariants"]
