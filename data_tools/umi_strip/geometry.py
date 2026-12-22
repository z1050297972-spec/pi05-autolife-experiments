"""纯 ``umi`` 20D 状态的代数消元与 SE(3) 几何不变量校验。

- 状态转换：将头摄系 ``canonical_c_e_star_20d`` 转换为双爪相对系 ``canonical_inter_hand_e_star_20d``
  （左爪变为精确 ``I_4``，右爪变为 ``T_{E*_L <- E*_R} = inv(T_{C <- E*_L}) @ T_{C <- E*_R}``，
  头摄位姿 ``T_{W <- C}`` 与手眼外参在代数上严格抵消）；
- 几何不变量：在全部 episode 上校验双爪 SE(3) 闭合 ``H_{t+1} == inv(Delta_L) @ H_t @ Delta_R``、
  夹爪动作/状态对齐、末帧原地保持以及左爪精确 ``I_4``。
"""

from __future__ import annotations

from typing import Any

import numpy as np

from common.geometry import geodesic_angle_deg_batch, rot6d_col_major_to_rotmat_batch

# 9D 位姿 [p(3), R 第 0 列(3), R 第 1 列(3)] 的单位元
IDENTITY_POSE9D_F32 = np.array([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0], dtype=np.float32)
IDENTITY_POSE9D_F32.setflags(write=False)
IDENTITY_POSE9D_F64 = IDENTITY_POSE9D_F32.astype(np.float64)
IDENTITY_POSE9D_F64.setflags(write=False)


# ---------------------------------------------------------------------------
# 头摄系 → 双爪相对系代数消元
# ---------------------------------------------------------------------------


def transform_state_umi_ego_to_umi(states_ego: np.ndarray) -> np.ndarray:
    """将 ``(N, 20)`` 的 ``canonical_c_e_star_20d`` 状态转换为 ``canonical_inter_hand_e_star_20d``。

    左爪 ``[0:9]`` 为精确 ``I_4``（保留原 ``g_L``）；右爪 ``[10:19]`` 为
    ``T_{E*_L <- E*_R} = inv(T_{C <- E*_L}) @ T_{C <- E*_R}``（保留原 ``g_R``）。
    """
    s = np.asarray(states_ego, dtype=np.float32)
    if s.ndim != 2 or s.shape[1] != 20 or s.shape[0] == 0:
        raise ValueError(f"Expected non-empty (N, 20) states, got shape={s.shape}")
    if not np.all(np.isfinite(s)):
        raise ValueError("Non-finite values in source observation.state.")

    p_l = s[:, 0:3].astype(np.float64)
    R_l = rot6d_col_major_to_rotmat_batch(s[:, 3:9])
    p_r = s[:, 10:13].astype(np.float64)
    R_r = rot6d_col_major_to_rotmat_batch(s[:, 13:19])

    R_l_T = np.swapaxes(R_l, -1, -2)
    R_rel = np.matmul(R_l_T, R_r)  # (N, 3, 3)
    p_rel = np.einsum("nij,nj->ni", R_l_T, p_r - p_l)  # (N, 3)

    # 结果必须仍是合法 SO(3)
    eye3 = np.eye(3, dtype=np.float64)
    ortho_err = np.linalg.norm(
        np.matmul(np.swapaxes(R_rel, -1, -2), R_rel) - eye3, axis=(-2, -1)
    )
    dets = np.linalg.det(R_rel)
    if np.any(ortho_err > 1e-10) or np.any(np.abs(dets - 1.0) > 1e-10):
        raise ValueError(
            f"Relative rotation T_{{E*_L<-E*_R}} failed SO(3) check: "
            f"max_ortho_err={float(np.max(ortho_err)):.3e}"
        )

    out = np.empty((s.shape[0], 20), dtype=np.float32)
    out[:, 0:9] = IDENTITY_POSE9D_F32[None, :]
    out[:, 9] = s[:, 9]
    out[:, 10:13] = p_rel.astype(np.float32)
    out[:, 13:16] = R_rel[:, :, 0].astype(np.float32)
    out[:, 16:19] = R_rel[:, :, 1].astype(np.float32)
    out[:, 19] = s[:, 19]
    if not np.all(np.isfinite(out)):
        raise ValueError("Non-finite values generated in pure UMI observation.state.")
    return out


# ---------------------------------------------------------------------------
# Episode 级 SE(3) 几何不变量校验
# ---------------------------------------------------------------------------


def _inter_hand_closure_errors(
    states_f32: np.ndarray, actions_f32: np.ndarray
) -> tuple[float, float, float, float, int]:
    """逐步转移校验 ``H_{t+1} == inv(Delta_L) @ H_t @ Delta_R``。

    返回 ``(位置误差 m, 旋转误差 deg, 左夹爪误差, 右夹爪误差, 转移数)``；单帧 episode 无转移，
    只校验状态 rot6d 合法性并返回全零。
    """
    L = int(states_f32.shape[0])
    p_H = states_f32[:, 10:13].astype(np.float64)
    R_H = rot6d_col_major_to_rotmat_batch(states_f32[:, 13:19])
    if L < 2:
        return 0.0, 0.0, 0.0, 0.0, 0

    dp_L = actions_f32[:-1, 0:3].astype(np.float64)
    dR_L = rot6d_col_major_to_rotmat_batch(actions_f32[:-1, 3:9])
    dp_R = actions_f32[:-1, 10:13].astype(np.float64)
    dR_R = rot6d_col_major_to_rotmat_batch(actions_f32[:-1, 13:19])

    # H_pred_{t+1} = inv(Delta_L) @ H_t @ Delta_R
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
    """末帧动作必须为 ``[I_4, g_L[L-1], I_4, g_R[L-1]]``；返回 (左右位置误差, 左右旋转误差, 左右夹爪误差)。"""
    term_act = actions_f32[-1]
    pos_errs: list[float] = []
    rot_errs: list[float] = []
    for off in (0, 10):
        t_R = rot6d_col_major_to_rotmat_batch(term_act[off + 3 : off + 9])
        pos_errs.append(float(np.linalg.norm(term_act[off : off + 3])))
        rot_errs.append(float(geodesic_angle_deg_batch(t_R, np.eye(3, dtype=np.float64))))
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
    """在全部 episode 上校验双爪 SE(3) 闭合、夹爪动作/状态对齐与末帧原地保持。

    对每个相邻转移 ``t -> t+1`` 检查 ``H_{t+1} == inv(Delta_L(t)) @ H_t @ Delta_R(t)``，
    其中 ``H_t = T_{E*_L <- E*_R}(t)`` 编码于 ``state[t, 10:19]``，
    ``Delta_L(t)`` / ``Delta_R(t)`` 编码于 ``action[t, 0:9]`` / ``action[t, 10:19]``。
    """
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
