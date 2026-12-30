"""双臂远端工具局部 SE(3) 增量与标量通道同步测地子步细分（纯 NumPy）。"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Callable

import numpy as np

from relative_pose.chunk_composition import decompose_bimanual_20d_chunk_to_step_deltas
from rigid_body import attach_distal_frame, detach_distal_frame
from se3_math import (
    as_finite_float,
    as_finite_vec,
    as_positive_int,
    axis_angle_to_rotmat,
    geodesic_angle_deg,
    make_validated_se3,
    rotmat_to_rotvec,
    se3_to_pose9d_col_major,
    validate_se3,
)

_ToolTransform = np.ndarray | Callable[[float], np.ndarray]


def _tool_at(transform: _ToolTransform, scalar: float) -> np.ndarray:
    return transform(float(scalar)) if callable(transform) else transform


@dataclass(frozen=True)
class SubdividedBimanualTrajectory:
    """双臂远端工具局部 SE(3) 测地细分后的离散轨迹与 20D 动作块。"""

    num_substeps: int
    alphas: np.ndarray
    chunk_anchored_20d: np.ndarray
    step_deltas_20d: np.ndarray
    body_targets_se3: dict[str, tuple[np.ndarray, ...]]
    tool_targets_se3: dict[str, tuple[np.ndarray, ...]]
    scalar_targets: dict[str, np.ndarray]
    max_body_step_m: float
    max_body_rot_deg: float
    max_scalar_step: float
    total_body_chord_m: dict[str, float]
    total_body_arc_m: dict[str, float]
    total_tool_chord_m: dict[str, float]
    max_tool_line_deviation_m: dict[str, float]


def _interp_local_se3(dT: np.ndarray, rvec: np.ndarray, alpha: float) -> np.ndarray:
    if alpha <= 0.0:
        return np.eye(4, dtype=np.float64)
    if alpha >= 1.0:
        return dT.copy()
    dp = dT[:3, 3] * alpha
    ang = float(np.linalg.norm(rvec))
    if ang < 1e-12:
        dR = np.eye(3, dtype=np.float64)
    else:
        dR = axis_angle_to_rotmat(rvec / ang, ang * alpha)
    return make_validated_se3(dR, dp)


def _resolve_delta_and_rotvec(
    dT_in: Any | None,
    rv_in: Any | None,
    side: str,
) -> tuple[np.ndarray, np.ndarray]:
    if rv_in is not None:
        rv = as_finite_vec(rv_in, 3, f"rotvec_tool_{side}")
        ang = float(np.linalg.norm(rv))
        R_rv = np.eye(3, dtype=np.float64) if ang < 1e-12 else axis_angle_to_rotmat(rv / ang, ang)
        if dT_in is None:
            return make_validated_se3(R_rv, (0.0, 0.0, 0.0)), rv
        dT = validate_se3(dT_in)
        if geodesic_angle_deg(R_rv, dT[:3, :3]) > 1e-4:
            raise ValueError(f"rotvec_tool_{side} disagrees with dT_tool_{side} rotation matrix.")
        return dT, rv
    dT = np.eye(4, dtype=np.float64) if dT_in is None else validate_se3(dT_in)
    return dT, rotmat_to_rotvec(dT[:3, :3])


def _pack_bimanual_20d_row(
    dT_left: np.ndarray,
    scalar_left: float,
    dT_right: np.ndarray,
    scalar_right: float,
) -> np.ndarray:
    out = np.empty(20, dtype=np.float64)
    out[0:9] = se3_to_pose9d_col_major(dT_left)
    out[9] = scalar_left
    out[10:19] = se3_to_pose9d_col_major(dT_right)
    out[19] = scalar_right
    return out


def _evaluate_discrete_chain(
    num_substeps: int,
    T_base_tl_0: np.ndarray,
    T_base_tr_0: np.ndarray,
    dT_l: np.ndarray,
    rv_l: np.ndarray,
    dT_r: np.ndarray,
    rv_r: np.ndarray,
    s_l_0: float,
    s_r_0: float,
    s_l_tgt: float,
    s_r_tgt: float,
    T_bt_l: _ToolTransform,
    T_bt_r: _ToolTransform,
) -> tuple[
    np.ndarray,
    dict[str, list[np.ndarray]],
    dict[str, list[np.ndarray]],
    dict[str, np.ndarray],
    np.ndarray,
    float,
    float,
    float,
]:
    alphas = np.linspace(1.0 / num_substeps, 1.0, num_substeps, dtype=np.float64)
    bodies: dict[str, list[np.ndarray]] = {
        "left": [detach_distal_frame(T_base_tl_0, _tool_at(T_bt_l, s_l_0))],
        "right": [detach_distal_frame(T_base_tr_0, _tool_at(T_bt_r, s_r_0))],
    }
    tools: dict[str, list[np.ndarray]] = {
        "left": [T_base_tl_0.copy()],
        "right": [T_base_tr_0.copy()],
    }
    s_l_seq = np.linspace(s_l_0, s_l_tgt, num_substeps + 1, dtype=np.float64)
    s_r_seq = np.linspace(s_r_0, s_r_tgt, num_substeps + 1, dtype=np.float64)
    chunk_rows: list[np.ndarray] = []

    max_b_step = 0.0
    max_b_rot = 0.0
    for idx, a in enumerate(alphas, start=1):
        dT_l_a = _interp_local_se3(dT_l, rv_l, float(a))
        dT_r_a = _interp_local_se3(dT_r, rv_r, float(a))
        T_tl = attach_distal_frame(T_base_tl_0, dT_l_a)
        T_tr = attach_distal_frame(T_base_tr_0, dT_r_a)
        T_bl = detach_distal_frame(T_tl, _tool_at(T_bt_l, s_l_seq[idx]))
        T_br = detach_distal_frame(T_tr, _tool_at(T_bt_r, s_r_seq[idx]))
        max_b_step = max(
            max_b_step,
            float(np.linalg.norm(T_bl[:3, 3] - bodies["left"][-1][:3, 3])),
            float(np.linalg.norm(T_br[:3, 3] - bodies["right"][-1][:3, 3])),
        )
        max_b_rot = max(
            max_b_rot,
            geodesic_angle_deg(bodies["left"][-1][:3, :3], T_bl[:3, :3]),
            geodesic_angle_deg(bodies["right"][-1][:3, :3], T_br[:3, :3]),
        )
        tools["left"].append(T_tl)
        tools["right"].append(T_tr)
        bodies["left"].append(T_bl)
        bodies["right"].append(T_br)
        chunk_rows.append(
            _pack_bimanual_20d_row(
                dT_l_a,
                float(s_l_seq[idx]),
                dT_r_a,
                float(s_r_seq[idx]),
            )
        )

    max_s_step = max(
        float(np.max(np.abs(np.diff(s_l_seq)))),
        float(np.max(np.abs(np.diff(s_r_seq)))),
    )
    return (
        alphas,
        bodies,
        tools,
        {"left": s_l_seq, "right": s_r_seq},
        np.stack(chunk_rows, axis=0),
        max_b_step,
        max_b_rot,
        max_s_step,
    )


def subdivide_bimanual_tool_delta(
    T_base_body_left_0: Any,
    T_base_body_right_0: Any,
    scalar_left_0: float = 0.0,
    scalar_right_0: float = 0.0,
    *,
    T_body_from_tool_left: Any,
    T_body_from_tool_right: Any,
    dT_tool_left: Any | None = None,
    dT_tool_right: Any | None = None,
    rotvec_tool_left: Any | None = None,
    rotvec_tool_right: Any | None = None,
    scalar_left_target: float | None = None,
    scalar_right_target: float | None = None,
    max_body_substep_m: float = 0.008,
    max_rot_substep_deg: float = 2.5,
    max_scalar_substep: float = 0.0072,
    max_substeps: int | None = None,
) -> SubdividedBimanualTrajectory:
    """同步细分工具增量与标量。外参可为固定矩阵或由每拍绝对标量求矩阵的函数。"""
    T_bl_0 = validate_se3(T_base_body_left_0)
    T_br_0 = validate_se3(T_base_body_right_0)

    sl0 = as_finite_float(scalar_left_0, "scalar_left_0")
    sr0 = as_finite_float(scalar_right_0, "scalar_right_0")
    T_bt_l = validate_se3(_tool_at(T_body_from_tool_left, sl0))
    T_bt_r = validate_se3(_tool_at(T_body_from_tool_right, sr0))
    sl_tgt = sl0 if scalar_left_target is None else as_finite_float(scalar_left_target, "scalar_left_target")
    sr_tgt = sr0 if scalar_right_target is None else as_finite_float(scalar_right_target, "scalar_right_target")

    dT_l, rv_l = _resolve_delta_and_rotvec(dT_tool_left, rotvec_tool_left, "left")
    dT_r, rv_r = _resolve_delta_and_rotvec(dT_tool_right, rotvec_tool_right, "right")

    step_cap_m = as_finite_float(max_body_substep_m, "max_body_substep_m")
    rot_cap_deg = as_finite_float(max_rot_substep_deg, "max_rot_substep_deg")
    scalar_cap = as_finite_float(max_scalar_substep, "max_scalar_substep")
    if step_cap_m <= 0.0 or rot_cap_deg <= 0.0 or scalar_cap <= 0.0:
        raise ValueError(
            "Substep limits (max_body_substep_m, max_rot_substep_deg, max_scalar_substep) must be > 0."
        )

    T_base_tl_0 = attach_distal_frame(T_bl_0, T_bt_l)
    T_base_tr_0 = attach_distal_frame(T_br_0, T_bt_r)

    n_est = 1
    for dT, rv, T_bt, ds in (
        (dT_l, rv_l, T_bt_l, abs(sl_tgt - sl0)),
        (dT_r, rv_r, T_bt_r, abs(sr_tgt - sr0)),
    ):
        ang_rad = float(np.linalg.norm(rv))
        ang_deg = math.degrees(ang_rad)
        lever_m = float(np.linalg.norm(T_bt[:3, 3]))
        arc_upper_m = float(np.linalg.norm(dT[:3, 3])) + ang_rad * lever_m
        n_est = max(
            n_est,
            math.ceil(arc_upper_m / step_cap_m - 1e-12),
            math.ceil(ang_deg / rot_cap_deg - 1e-12),
            math.ceil(ds / scalar_cap - 1e-12),
        )

    limit = None if max_substeps is None else as_positive_int(max_substeps, "max_substeps")
    num_substeps = max(1, int(n_est))
    for attempt in range(8):
        if limit is not None and num_substeps > limit:
            raise ValueError(f"Required {num_substeps} substeps exceeds remaining budget {limit}.")
        alphas, bodies, tools, scalars, chunk_20d, max_b_step, max_b_rot, max_s_step = _evaluate_discrete_chain(
            num_substeps,
            T_base_tl_0,
            T_base_tr_0,
            dT_l,
            rv_l,
            dT_r,
            rv_r,
            sl0,
            sr0,
            sl_tgt,
            sr_tgt,
            T_body_from_tool_left,
            T_body_from_tool_right,
        )
        ratio = max(max_b_step / step_cap_m, max_b_rot / rot_cap_deg, max_s_step / scalar_cap)
        if ratio <= 1.0 + 1e-9:
            break
        if attempt == 7:
            raise RuntimeError("Geodesic subdivider failed to satisfy step bounds within iteration cap.")
        num_substeps = max(num_substeps + 1, math.ceil(num_substeps * ratio))

    step_deltas_20d = decompose_bimanual_20d_chunk_to_step_deltas(chunk_20d)

    total_body_chord: dict[str, float] = {}
    total_body_arc: dict[str, float] = {}
    total_tool_chord: dict[str, float] = {}
    max_tool_dev: dict[str, float] = {}
    for side in ("left", "right"):
        b_pts = np.stack([T[:3, 3] for T in bodies[side]], axis=0)
        t_pts = np.stack([T[:3, 3] for T in tools[side]], axis=0)
        total_body_chord[side] = float(np.linalg.norm(b_pts[-1] - b_pts[0]))
        total_body_arc[side] = float(np.sum(np.linalg.norm(np.diff(b_pts, axis=0), axis=1)))
        total_tool_chord[side] = float(np.linalg.norm(t_pts[-1] - t_pts[0]))
        line_pts = t_pts[0][None, :] + np.concatenate(([0.0], alphas))[:, None] * (t_pts[-1] - t_pts[0])[None, :]
        max_tool_dev[side] = float(np.max(np.linalg.norm(t_pts - line_pts, axis=1)))

    for arr in (alphas, chunk_20d, step_deltas_20d, scalars["left"], scalars["right"]):
        arr.setflags(write=False)

    return SubdividedBimanualTrajectory(
        num_substeps=num_substeps,
        alphas=alphas,
        chunk_anchored_20d=chunk_20d,
        step_deltas_20d=step_deltas_20d,
        body_targets_se3={s: tuple(bodies[s]) for s in ("left", "right")},
        tool_targets_se3={s: tuple(tools[s]) for s in ("left", "right")},
        scalar_targets=scalars,
        max_body_step_m=max_b_step,
        max_body_rot_deg=max_b_rot,
        max_scalar_step=max_s_step,
        total_body_chord_m=total_body_chord,
        total_body_arc_m=total_body_arc,
        total_tool_chord_m=total_tool_chord,
        max_tool_line_deviation_m=max_tool_dev,
    )


__all__ = [
    "SubdividedBimanualTrajectory",
    "subdivide_bimanual_tool_delta",
]
