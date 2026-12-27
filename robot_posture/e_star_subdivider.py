"""规范指尖系 ``E*`` 局部动作 SE(3) 测地细分封装（委托 ``gripper_mapping`` 校验 + ``relative_pose`` 细分算子）。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from gripper_mapping import DEFAULT_PIKA_MAX_OPEN_M, parse_gripper_m
from relative_pose import subdivide_bimanual_tool_delta


@dataclass(frozen=True)
class SubdividedTrajectory:
    """双臂规范指尖系 ``E*`` 细分后的离散轨迹与 20D 动作块。"""

    num_substeps: int
    alphas: np.ndarray
    chunk_anchored_20d: np.ndarray
    step_deltas_20d: np.ndarray
    wrist_targets_se3: dict[str, tuple[np.ndarray, ...]]
    tip_targets_se3: dict[str, tuple[np.ndarray, ...]]
    gripper_targets_m: dict[str, np.ndarray]
    max_wrist_step_m: float
    max_wrist_rot_deg: float
    max_gripper_step_m: float
    total_wrist_chord_m: dict[str, float]
    total_wrist_arc_m: dict[str, float]
    total_tip_chord_m: dict[str, float]
    max_tip_line_deviation_m: dict[str, float]


def subdivide_bimanual_e_star_delta(
    T_B_wrist_left_0: Any,
    T_B_wrist_right_0: Any,
    g_left_0: float,
    g_right_0: float,
    *,
    T_wrist_from_e_star_left: Any,
    T_wrist_from_e_star_right: Any,
    dT_e_star_left: Any | None = None,
    dT_e_star_right: Any | None = None,
    rotvec_e_star_left: Any | None = None,
    rotvec_e_star_right: Any | None = None,
    g_left_target: float | None = None,
    g_right_target: float | None = None,
    max_wrist_substep_m: float = 0.008,
    max_rot_substep_deg: float = 2.5,
    max_gripper_substep_m: float = 0.0072,
    max_open_m: float = DEFAULT_PIKA_MAX_OPEN_M,
) -> SubdividedTrajectory:
    """校验物理米制夹爪开度后委托 ``relative_pose.subdivide_bimanual_tool_delta`` 生成限步圆弧子步轨迹。"""
    gl0, _ = parse_gripper_m(g_left_0, "g_left_0", max_open_m=max_open_m, clip=False)
    gr0, _ = parse_gripper_m(g_right_0, "g_right_0", max_open_m=max_open_m, clip=False)
    gl_tgt = (
        gl0
        if g_left_target is None
        else parse_gripper_m(g_left_target, "g_left_target", max_open_m=max_open_m, clip=False)[0]
    )
    gr_tgt = (
        gr0
        if g_right_target is None
        else parse_gripper_m(g_right_target, "g_right_target", max_open_m=max_open_m, clip=False)[0]
    )

    sub = subdivide_bimanual_tool_delta(
        T_B_wrist_left_0,
        T_B_wrist_right_0,
        gl0,
        gr0,
        T_body_from_tool_left=T_wrist_from_e_star_left,
        T_body_from_tool_right=T_wrist_from_e_star_right,
        dT_tool_left=dT_e_star_left,
        dT_tool_right=dT_e_star_right,
        rotvec_tool_left=rotvec_e_star_left,
        rotvec_tool_right=rotvec_e_star_right,
        scalar_left_target=gl_tgt,
        scalar_right_target=gr_tgt,
        max_body_substep_m=max_wrist_substep_m,
        max_rot_substep_deg=max_rot_substep_deg,
        max_scalar_substep=max_gripper_substep_m,
    )
    return SubdividedTrajectory(
        num_substeps=sub.num_substeps,
        alphas=sub.alphas,
        chunk_anchored_20d=sub.chunk_anchored_20d,
        step_deltas_20d=sub.step_deltas_20d,
        wrist_targets_se3=sub.body_targets_se3,
        tip_targets_se3=sub.tool_targets_se3,
        gripper_targets_m=sub.scalar_targets,
        max_wrist_step_m=sub.max_body_step_m,
        max_wrist_rot_deg=sub.max_body_rot_deg,
        max_gripper_step_m=sub.max_scalar_step,
        total_wrist_chord_m=sub.total_body_chord_m,
        total_wrist_arc_m=sub.total_body_arc_m,
        total_tip_chord_m=sub.total_tool_chord_m,
        max_tip_line_deviation_m=sub.max_tool_line_deviation_m,
    )


__all__ = [
    "SubdividedTrajectory",
    "subdivide_bimanual_e_star_delta",
]
