"""20D 动作指令在 AutoLife 310 双臂手腕坐标系上的单步还原与多步轨迹展开（纯 NumPy）。

与 ``stage_3/encoding.py`` 保持 100% 一致的输入签名与输出字段：
- 单步还原：``apply_action_20d_to_autolife_wrists`` → ``T_B_robot_cmd`` / ``T_B_E_cmd`` / ``delta_T_E`` / ``gripper_01`` / ``so3_metrics``；
- 多步展开：``rollout_action_chunk_on_autolife`` → 长度为 ``K+1`` 的 ``T_B_robot`` / ``T_B_E`` 与长度 ``K`` 的 ``gripper_01`` 及最大正交误差统计。
"""

from __future__ import annotations

from typing import Any

import numpy as np

from relative_pose.canonical_frame import (
    apply_canonical_delta_to_autolife_wrist,
    autolife_wrist_to_canonical,
    get_autolife_canonical_transform,
)
from relative_pose.contract_20d import ActionRepresentation, ArmSide
from relative_pose.local_action_delta import unpack_bimanual_action_20d
from se3_math.rotation_matrix import so3_orthogonality_metrics
from se3_math.se3_transform import validate_se3
from se3_math.validators import reject_booleans


def apply_action_20d_to_autolife_wrists(
    T_B_robot_left_anchor: Any,
    T_B_robot_right_anchor: Any,
    action_20d: Any,
    *,
    reference: str = "pad_bbox_center",
    T_robot_E_left: Any | None = None,
    T_robot_E_right: Any | None = None,
    clip_gripper: bool = True,
) -> dict[ArmSide, dict[str, Any]]:
    """单步推理还原：20D 模型输出 → Gram-Schmidt 正交化 → SE(3) 相似变换 → AutoLife 目标手腕与指尖位姿。"""
    unpacked = unpack_bimanual_action_20d(action_20d, clip_gripper=clip_gripper)
    anchors = {
        "left": validate_se3(T_B_robot_left_anchor),
        "right": validate_se3(T_B_robot_right_anchor),
    }
    T_res = {
        "left": (
            get_autolife_canonical_transform("left", reference=reference)
            if T_robot_E_left is None
            else validate_se3(T_robot_E_left)
        ),
        "right": (
            get_autolife_canonical_transform("right", reference=reference)
            if T_robot_E_right is None
            else validate_se3(T_robot_E_right)
        ),
    }
    result: dict[ArmSide, dict[str, Any]] = {}
    for side in ("left", "right"):
        dT, g_abs = unpacked[side]
        T_re = T_res[side]
        T_B_w_cmd = apply_canonical_delta_to_autolife_wrist(
            anchors[side], dT, side, T_robot_E=T_re, reference=reference
        )
        T_B_E_cmd = autolife_wrist_to_canonical(T_B_w_cmd, side, T_robot_E=T_re, reference=reference)
        result[side] = {
            "T_B_robot_cmd": T_B_w_cmd,
            "T_B_E_cmd": T_B_E_cmd,
            "delta_T_E": dT,
            "gripper_01": g_abs,
            "so3_metrics": so3_orthogonality_metrics(dT[:3, :3]),
        }
    return result


def rollout_action_chunk_on_autolife(
    T_B_robot_left_start: Any,
    T_B_robot_right_start: Any,
    actions_20d: Any,
    *,
    representation: ActionRepresentation = "chunk_anchored",
    reference: str = "pad_bbox_center",
    T_robot_E_left: Any | None = None,
    T_robot_E_right: Any | None = None,
    clip_gripper: bool = True,
) -> dict[ArmSide, dict[str, Any]]:
    """按 ``chunk_anchored`` 或 ``step_delta`` 语义在 AutoLife 310 手腕系上还原多步轨迹（长度 ``K+1``）。"""
    if representation not in ("chunk_anchored", "step_delta"):
        raise ValueError(f"Unsupported representation={representation!r}; expected 'chunk_anchored' or 'step_delta'.")
    if isinstance(actions_20d, np.ma.MaskedArray):
        raise ValueError("actions_20d must not be a MaskedArray.")
    reject_booleans(actions_20d, "actions_20d")
    raw = actions_20d if isinstance(actions_20d, np.ndarray) else np.asarray(actions_20d)
    if raw.dtype == np.bool_ or raw.dtype.kind not in ("i", "u", "f"):
        raise ValueError(f"actions_20d must have real numeric dtype, got {raw.dtype}.")
    arr = raw.astype(np.float64, copy=False)
    if arr.ndim != 2 or arr.shape[0] < 1 or arr.shape[1] != 20:
        raise ValueError(f"Expected actions_20d shape (K>=1, 20), got {arr.shape}.")
    if not np.all(np.isfinite(arr)):
        raise ValueError("actions_20d contains non-finite values.")

    T_l0 = validate_se3(T_B_robot_left_start)
    T_r0 = validate_se3(T_B_robot_right_start)
    T_re_l = (
        get_autolife_canonical_transform("left", reference=reference)
        if T_robot_E_left is None
        else validate_se3(T_robot_E_left)
    )
    T_re_r = (
        get_autolife_canonical_transform("right", reference=reference)
        if T_robot_E_right is None
        else validate_se3(T_robot_E_right)
    )

    out: dict[ArmSide, dict[str, Any]] = {
        "left": {
            "T_B_robot": [T_l0],
            "T_B_E": [autolife_wrist_to_canonical(T_l0, "left", T_robot_E=T_re_l)],
            "gripper_01": [],
            "max_orth_err": 0.0,
            "max_det_err": 0.0,
        },
        "right": {
            "T_B_robot": [T_r0],
            "T_B_E": [autolife_wrist_to_canonical(T_r0, "right", T_robot_E=T_re_r)],
            "gripper_01": [],
            "max_orth_err": 0.0,
            "max_det_err": 0.0,
        },
    }

    cur_l, cur_r = T_l0, T_r0
    for k in range(arr.shape[0]):
        base_l = T_l0 if representation == "chunk_anchored" else cur_l
        base_r = T_r0 if representation == "chunk_anchored" else cur_r
        step = apply_action_20d_to_autolife_wrists(
            base_l,
            base_r,
            arr[k],
            reference=reference,
            T_robot_E_left=T_re_l,
            T_robot_E_right=T_re_r,
            clip_gripper=clip_gripper,
        )
        cur_l = step["left"]["T_B_robot_cmd"]
        cur_r = step["right"]["T_B_robot_cmd"]
        for side in ("left", "right"):
            out[side]["T_B_robot"].append(step[side]["T_B_robot_cmd"])
            out[side]["T_B_E"].append(step[side]["T_B_E_cmd"])
            out[side]["gripper_01"].append(step[side]["gripper_01"])
            out[side]["max_orth_err"] = max(out[side]["max_orth_err"], step[side]["so3_metrics"]["orthogonality_fro_err"])
            out[side]["max_det_err"] = max(out[side]["max_det_err"], step[side]["so3_metrics"]["det_err"])
    return out


__all__ = [
    "apply_action_20d_to_autolife_wrists",
    "rollout_action_chunk_on_autolife",
]
