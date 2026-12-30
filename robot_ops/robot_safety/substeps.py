"""把规范双臂动作细分成仍相对同一观测锚点的控制指令。"""

from __future__ import annotations

from dataclasses import replace
from functools import partial
import math
from typing import Mapping

import numpy as np

from embodiment_specs import ArmSide, VALID_ARM_SIDES, autolife_dynamic_e_transform
from gripper_mapping import AutolifeGripperRangeMapper
from policy_contract import EXPECTED_ACTION_SEMANTICS, pack_bimanual_action_20d, unpack_bimanual_action_20d
from relative_pose import compute_local_delta_se3, subdivide_bimanual_tool_delta
from rigid_body import detach_distal_frame
from se3_math import as_finite_float, as_positive_int, as_real_numeric_array

from robot_safety.safety_types import HARD_MAX_HZ, HARD_MIN_HZ, ActionChunkInput, SafetyConfig


def plan_substeps(
    chunk: ActionChunkInput,
    *,
    k_exec: int,
    hz: float,
    config: SafetyConfig,
    tools: Mapping[ArmSide, np.ndarray],
    mapper: AutolifeGripperRangeMapper,
    last_grippers: Mapping[ArmSide, float],
    prefix_end: np.ndarray | None = None,
) -> tuple[ActionChunkInput, tuple[int, ...]]:
    """返回细分后的动作块及原始端点对应的累计拍数（含起点 0）。"""
    if chunk.action_semantics != EXPECTED_ACTION_SEMANTICS or set(config.active_arms) != set(VALID_ARM_SIDES):
        raise ValueError("Adaptive substeps require calibrated bimanual 20D actions.")
    rate = as_finite_float(hz, "hz", min_val=HARD_MIN_HZ, max_val=HARD_MAX_HZ)
    rows = as_real_numeric_array(chunk.raw_chunk, "raw_chunk", ndim=2, dtype=np.float64, copy=False)
    if not len(rows) or rows.shape[1] != 20:
        raise ValueError("Expected a non-empty (K, 20) action chunk.")
    step_m = min(config.max_step_m, config.max_measured_eef_vel_mps / rate)
    gap_m = config.gripper_substep_01(rate, mapper.span_m) * mapper.span_m
    assert config.anchor_max_age_s is not None
    budget = math.ceil(config.anchor_max_age_s * rate)
    # 两手分别在各自的指尖锚点下插值，共用进度。开度是绝对米数。
    prev = {s: np.eye(4) for s in VALID_ARM_SIDES}
    gaps = []
    for s in VALID_ARM_SIDES:
        opening = chunk.anchor_obs.get_gripper_01(s)
        if abs(mapper.command_target_01(opening) - opening) * mapper.span_m > gap_m + 1e-12:
            raise ValueError(f"{s} gripper cannot reach its command range within one substep.")
        gaps.append(mapper.gripper_01_to_opening_m(opening))
    if prefix_end is not None:
        consumed = unpack_bimanual_action_20d(prefix_end, max_open_m=mapper.max_open_m, collinear_eps=1e-6)
        prev = {s: consumed[s][0] for s in VALID_ARM_SIDES}
        gaps = [consumed[s][1] for s in VALID_ARM_SIDES]
    # 延迟反馈不能当作新的指令起点，否则连续闭爪会先反向张开。每拍仍按实测开度复核。
    for i, side in enumerate(VALID_ARM_SIDES):
        if side in last_grippers:
            gaps[i] = mapper.gripper_01_to_opening_m(last_grippers[side])
    commands = []
    ticks = [0]
    dynamic_tools = {s: partial(autolife_dynamic_e_transform, tools[s]) for s in VALID_ARM_SIDES} if config.dynamic_e else {}
    for row in rows[:as_positive_int(k_exec, "k_exec")]:
        pair = unpack_bimanual_action_20d(row, max_open_m=mapper.max_open_m, clip_gripper=True, collinear_eps=1e-6)
        target = [mapper.gripper_01_to_opening_m(mapper.command_target_01(
            mapper.opening_m_to_01(pair[s][1], clip=True))) for s in VALID_ARM_SIDES]
        wrists = [
            detach_distal_frame(prev[s], dynamic_tools[s](gaps[i]) if config.dynamic_e else tools[s])
            for i, s in enumerate(VALID_ARM_SIDES)
        ]
        segment = subdivide_bimanual_tool_delta(
            *wrists, *gaps,
            T_body_from_tool_left=dynamic_tools.get("left", tools["left"]),
            T_body_from_tool_right=dynamic_tools.get("right", tools["right"]),
            dT_tool_left=compute_local_delta_se3(prev["left"], pair["left"][0]),
            dT_tool_right=compute_local_delta_se3(prev["right"], pair["right"][0]),
            scalar_left_target=target[0], scalar_right_target=target[1],
            max_body_substep_m=step_m * (1 - 1e-6),
            max_rot_substep_deg=config.rotation_step_deg(rate) * (1 - 1e-6),
            max_scalar_substep=gap_m, max_substeps=budget - len(commands),
        )
        for i in range(1, segment.num_substeps + 1):
            commands.append(pack_bimanual_action_20d(
                segment.tool_targets_se3["left"][i], segment.scalar_targets["left"][i],
                segment.tool_targets_se3["right"][i], segment.scalar_targets["right"][i],
                max_open_m=mapper.max_open_m,
            ))
        ticks.append(len(commands))
        prev = {s: pair[s][0] for s in VALID_ARM_SIDES}
        gaps = target
    return replace(chunk, raw_chunk=np.stack(commands), adaptive_substeps=True), tuple(ticks)
