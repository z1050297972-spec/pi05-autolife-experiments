"""远端工具局部 SE(3) 增量向母体刚体坐标系的单步还原与双臂多步轨迹展开（纯 NumPy）。"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from relative_pose.pose_delta import _validate_pose_seq_container
from rigid_body import attach_distal_frame, conjugate_rigid_delta_se3
from se3_math import as_strict_bool, so3_orthogonality_metrics, validate_se3


def apply_tool_delta_to_body(
    T_base_body_anchor: Any,
    delta_T_tool: Any,
    T_body_from_tool: Any,
) -> dict[str, Any]:
    """经共轭相似变换将远端工具局部增量 ``delta_T_tool`` 还原为母体目标位姿与工具目标位姿。"""
    dT = validate_se3(delta_T_tool)
    T_base_body_cmd = conjugate_rigid_delta_se3(T_base_body_anchor, dT, T_body_from_tool)
    T_base_tool_cmd = attach_distal_frame(T_base_body_cmd, T_body_from_tool)
    return {
        "T_base_body_cmd": T_base_body_cmd,
        "T_base_tool_cmd": T_base_tool_cmd,
        "delta_T_tool": dT,
        "so3_metrics": so3_orthogonality_metrics(dT[:3, :3]),
    }


def rollout_bimanual_tool_deltas(
    T_base_body_left_start: Any,
    T_base_body_right_start: Any,
    delta_T_left_seq: Sequence[Any],
    delta_T_right_seq: Sequence[Any],
    *,
    T_body_from_tool_left: Any,
    T_body_from_tool_right: Any,
    anchored: bool = True,
) -> dict[str, dict[str, Any]]:
    """按块锚定（``anchored=True``）或单步递推（``anchored=False``）语义展开长度为 ``K+1`` 的双臂轨迹。"""
    as_strict_bool(anchored, "anchored")
    K = _validate_pose_seq_container(delta_T_left_seq, min_len=1, name="delta_T_left_seq")
    K_r = _validate_pose_seq_container(delta_T_right_seq, min_len=1, name="delta_T_right_seq")
    if K_r != K:
        raise ValueError(
            f"delta_T_left_seq and delta_T_right_seq must have equal length, got {K} vs {K_r}."
        )

    T_l0 = validate_se3(T_base_body_left_start)
    T_r0 = validate_se3(T_base_body_right_start)
    T_bt_l = validate_se3(T_body_from_tool_left)
    T_bt_r = validate_se3(T_body_from_tool_right)

    out: dict[str, dict[str, Any]] = {
        "left": {
            "T_base_body": [T_l0],
            "T_base_tool": [attach_distal_frame(T_l0, T_bt_l)],
            "max_orth_err": 0.0,
            "max_det_err": 0.0,
        },
        "right": {
            "T_base_body": [T_r0],
            "T_base_tool": [attach_distal_frame(T_r0, T_bt_r)],
            "max_orth_err": 0.0,
            "max_det_err": 0.0,
        },
    }

    cur_l, cur_r = T_l0, T_r0
    for k in range(K):
        base_l = T_l0 if anchored else cur_l
        base_r = T_r0 if anchored else cur_r
        step_l = apply_tool_delta_to_body(base_l, delta_T_left_seq[k], T_bt_l)
        step_r = apply_tool_delta_to_body(base_r, delta_T_right_seq[k], T_bt_r)
        cur_l = step_l["T_base_body_cmd"]
        cur_r = step_r["T_base_body_cmd"]
        for side, step in (("left", step_l), ("right", step_r)):
            out[side]["T_base_body"].append(step["T_base_body_cmd"])
            out[side]["T_base_tool"].append(step["T_base_tool_cmd"])
            out[side]["max_orth_err"] = max(
                out[side]["max_orth_err"],
                step["so3_metrics"]["orthogonality_fro_err"],
            )
            out[side]["max_det_err"] = max(
                out[side]["max_det_err"],
                step["so3_metrics"]["det_err"],
            )
    return out


__all__ = [
    "apply_tool_delta_to_body",
    "rollout_bimanual_tool_deltas",
]
