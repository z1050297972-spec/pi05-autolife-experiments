"""20D 块锚定双臂状态与局部相对动作编解码、块锚定连乘及 AutoLife 手腕轨迹还原（零磁盘 I/O）。"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from embodiment_specs import (
    ArmSide,
    autolife_dynamic_e_transform,
    autolife_wrist_to_canonical,
    get_autolife_T_robot_from_e_star,
    validate_gripper_ref,
)
from gripper_mapping import (
    AutolifeGripperRangeMapper,
    DEFAULT_AUTOLIFE_GRIPPER_MAPPER,
    DEFAULT_AUTOLIFE_MAX_OPEN_M,
    DEFAULT_PIKA_MAX_OPEN_M,
    opening_m_to_autolife_gripper_01,
    parse_gripper_m,
)
from policy_contract.schema_20d import ARM_OFFSETS, ActionRepresentation
from relative_pose import (
    IDENTITY_POSE9D_F32,
    IDENTITY_POSE9D_F64,
    apply_tool_delta_to_body,
    compose_bimanual_20d_step_to_chunk_anchored,
    decompose_bimanual_20d_chunk_to_step_deltas,
    encode_chunk_anchored_deltas_pose9d,
    encode_step_deltas_pose9d,
    express_pose_in_reference,
    rollout_bimanual_tool_deltas,
)
from se3_math import (
    as_finite_int,
    as_finite_vec,
    as_float_array,
    as_real_numeric_array,
    as_strict_bool,
    make_se3,
    pose9d_col_major_to_se3,
    rot6d_col_major_to_rotmat,
    se3_to_pose9d_col_major,
    so3_orthogonality_metrics,
    strict_rot6d_col_major_to_rotmat,
    validate_se3,
)


def _validate_and_clamp_bimanual_grippers_inplace(
    arr_20d: np.ndarray,
    *,
    clip_gripper: bool,
    max_open_m: float,
) -> np.ndarray:
    flat = arr_20d.reshape(-1, 20)
    for row in flat:
        row[9], _ = parse_gripper_m(row[9], "left_gripper", max_open_m=max_open_m, clip=clip_gripper)
        row[19], _ = parse_gripper_m(row[19], "right_gripper", max_open_m=max_open_m, clip=clip_gripper)
    return arr_20d


def _resolve_autolife_wrist_extrinsics(
    *,
    reference: str,
    T_robot_E_left: Any | None,
    T_robot_E_right: Any | None,
) -> tuple[np.ndarray, np.ndarray]:
    valid_ref = validate_gripper_ref(reference)
    T_re_l = (
        get_autolife_T_robot_from_e_star("left", reference=valid_ref)
        if T_robot_E_left is None
        else validate_se3(T_robot_E_left)
    )
    T_re_r = (
        get_autolife_T_robot_from_e_star("right", reference=valid_ref)
        if T_robot_E_right is None
        else validate_se3(T_robot_E_right)
    )
    return T_re_l, T_re_r


def pack_state_20d_from_se3(
    T_state_l: Any,
    g_l_m: float,
    T_state_r: Any,
    g_r_m: float,
    *,
    clip_gripper: bool = False,
    max_open_m: float = DEFAULT_PIKA_MAX_OPEN_M,
) -> np.ndarray:
    """将双臂 ``SE(3)`` 状态位姿与绝对物理夹爪开度（米）打包为 20D ``observation.state``。"""
    p_l = se3_to_pose9d_col_major(T_state_l)
    p_r = se3_to_pose9d_col_major(T_state_r)
    gl, _ = parse_gripper_m(g_l_m, "g_l_m", max_open_m=max_open_m, clip=clip_gripper)
    gr, _ = parse_gripper_m(g_r_m, "g_r_m", max_open_m=max_open_m, clip=clip_gripper)
    out = np.empty(20, dtype=np.float64)
    out[0:9], out[9], out[10:19], out[19] = p_l, gl, p_r, gr
    return out


def unpack_state_20d(
    state_20d: Any,
    *,
    clip_gripper: bool = False,
    max_open_m: float = DEFAULT_PIKA_MAX_OPEN_M,
    eps: float = 1e-8,
    norm_eps: float | None = None,
    collinear_eps: float | None = None,
) -> dict[ArmSide, tuple[np.ndarray, float]]:
    """拆包 20D ``observation.state``，经 Gram-Schmidt 正交化还原为双臂 ``SE(3)`` 与绝对物理夹爪开度（米）。"""
    arr = as_float_array(state_20d, (20,), "state_20d")
    return _unpack_pose_pair(arr, clip_gripper, max_open_m, eps, norm_eps, collinear_eps)


def _unpack_pose_pair(
    arr: np.ndarray, clip_gripper: bool, max_open_m: float,
    eps: float, norm_eps: float | None, collinear_eps: float | None,
) -> dict[ArmSide, tuple[np.ndarray, float]]:
    T_l = pose9d_col_major_to_se3(arr[0:9], eps=eps, norm_eps=norm_eps, collinear_eps=collinear_eps)
    g_l, _ = parse_gripper_m(arr[9], "left_gripper", max_open_m=max_open_m, clip=clip_gripper)
    T_r = pose9d_col_major_to_se3(arr[10:19], eps=eps, norm_eps=norm_eps, collinear_eps=collinear_eps)
    g_r, _ = parse_gripper_m(arr[19], "right_gripper", max_open_m=max_open_m, clip=clip_gripper)
    return {"left": (T_l, g_l), "right": (T_r, g_r)}


def pack_bimanual_action_20d(
    dT_left: Any,
    g_left_m: float,
    dT_right: Any,
    g_right_m: float,
    *,
    clip_gripper: bool = False,
    max_open_m: float = DEFAULT_PIKA_MAX_OPEN_M,
) -> np.ndarray:
    """打包 20D 双臂动作：``[左9D局部增量, 左绝对夹爪m, 右9D局部增量, 右绝对夹爪m]``。"""
    # 动作与状态使用同一双臂布局，只有前者的位姿是局部增量。
    return pack_state_20d_from_se3(
        dT_left, g_left_m, dT_right, g_right_m, clip_gripper=clip_gripper, max_open_m=max_open_m
    )


def unpack_bimanual_action_20d(
    action_20d: Any,
    *,
    clip_gripper: bool = False,
    max_open_m: float = DEFAULT_PIKA_MAX_OPEN_M,
    eps: float = 1e-8,
    norm_eps: float | None = None,
    collinear_eps: float | None = None,
) -> dict[ArmSide, tuple[np.ndarray, float]]:
    """拆包 20D 双臂动作并正交化还原为 ``{'left': (dT_l, g_l_m), 'right': (dT_r, g_r_m)}``。"""
    arr = as_float_array(action_20d, (20,), "action_20d")
    return _unpack_pose_pair(arr, clip_gripper, max_open_m, eps, norm_eps, collinear_eps)


def encode_trajectory_step_actions_20d(
    T_W_El: Sequence[np.ndarray] | np.ndarray,
    g_l_m: Sequence[float] | np.ndarray,
    T_W_Er: Sequence[np.ndarray] | np.ndarray,
    g_r_m: Sequence[float] | np.ndarray,
    *,
    clip_gripper: bool = False,
    max_open_m: float = DEFAULT_PIKA_MAX_OPEN_M,
) -> np.ndarray:
    """将整条规范指尖轨迹编码为 20D 单步局部增量 ``(L, 20)``，末帧补 ``I_4 + g_{L-1}``。"""
    pose9d_l = encode_step_deltas_pose9d(T_W_El)
    pose9d_r = encode_step_deltas_pose9d(T_W_Er)
    gl_arr = as_real_numeric_array(g_l_m, "g_l_m", ndim=1, dtype=np.float64, copy=False)
    gr_arr = as_real_numeric_array(g_r_m, "g_r_m", ndim=1, dtype=np.float64, copy=False)
    L = pose9d_l.shape[0]
    if not (pose9d_r.shape[0] == gl_arr.shape[0] == gr_arr.shape[0] == L):
        raise ValueError(
            f"Expected matching trajectory lengths >= 2, got ({L}, {gl_arr.shape[0]}, {pose9d_r.shape[0]}, {gr_arr.shape[0]})."
        )
    actions = np.empty((L, 20), dtype=np.float64)
    actions[:, 0:9] = pose9d_l
    actions[:, 10:19] = pose9d_r
    for t in range(L):
        tn = min(t + 1, L - 1)
        actions[t, 9], _ = parse_gripper_m(gl_arr[tn], "g_left_m", max_open_m=max_open_m, clip=clip_gripper)
        actions[t, 19], _ = parse_gripper_m(gr_arr[tn], "g_right_m", max_open_m=max_open_m, clip=clip_gripper)
    return actions


def encode_chunk_anchored_actions_20d(
    T_W_El: Sequence[np.ndarray] | np.ndarray,
    g_l_m: Sequence[float] | np.ndarray,
    T_W_Er: Sequence[np.ndarray] | np.ndarray,
    g_r_m: Sequence[float] | np.ndarray,
    *,
    start_idx: int,
    chunk_size: int = 50,
    clip_gripper: bool = False,
    max_open_m: float = DEFAULT_PIKA_MAX_OPEN_M,
) -> np.ndarray:
    """从锚点帧 ``start_idx`` 直接编码 ``chunk_size`` 步块锚定累计动作 ``Delta_T(t0 -> min(t0+k+1, L-1))``。"""
    pose9d_l = encode_chunk_anchored_deltas_pose9d(T_W_El, start_idx=start_idx, chunk_size=chunk_size)
    gl_arr = as_real_numeric_array(g_l_m, "g_l_m", ndim=1, dtype=np.float64, copy=False)
    gr_arr = as_real_numeric_array(g_r_m, "g_r_m", ndim=1, dtype=np.float64, copy=False)
    L = len(T_W_El)
    if not (hasattr(T_W_Er, "__len__") and len(T_W_Er) == L and gl_arr.shape[0] == L and gr_arr.shape[0] == L):
        raise ValueError(f"Expected matching trajectory lengths L={L}.")
    pose9d_r = encode_chunk_anchored_deltas_pose9d(T_W_Er, start_idx=start_idx, chunk_size=chunk_size)
    t0 = as_finite_int(start_idx, "start_idx")
    K = pose9d_l.shape[0]
    out = np.empty((K, 20), dtype=np.float64)
    out[:, 0:9] = pose9d_l
    out[:, 10:19] = pose9d_r
    for k in range(K):
        tk = min(t0 + k + 1, L - 1)
        out[k, 9], _ = parse_gripper_m(gl_arr[tk], "g_left_m", max_open_m=max_open_m, clip=clip_gripper)
        out[k, 19], _ = parse_gripper_m(gr_arr[tk], "g_right_m", max_open_m=max_open_m, clip=clip_gripper)
    return out


def reanchor_action_chunk_20d(actions: Any, old_state: Any, new_state: Any) -> np.ndarray:
    """用两次桌面系指尖状态将剩余累计动作换至新指尖锚点，保持桌面目标不变。

    输入为已切片、反归一化的非空 (K, 20) 动作块。返回 float64 副本，绝对开度（米）留给安全层限幅。
    """
    out = as_real_numeric_array(actions, "actions", ndim=2, copy=True)
    if out.shape[0] < 1 or out.shape[1] != 20:
        raise ValueError(f"Expected actions shape (K>=1, 20), got {out.shape}.")
    old = as_float_array(old_state, (20,), "old_state")
    new = as_float_array(new_state, (20,), "new_state")
    for offset in ARM_OFFSETS:
        xyz = slice(offset, offset + 3)
        rot6d = slice(offset + 3, offset + 9)
        T_new, T_old, *deltas = (
            make_se3(strict_rot6d_col_major_to_rotmat(row[rot6d]), row[xyz]) for row in (new, old, *out)
        )
        T_new_from_old = express_pose_in_reference(T_new, T_old)
        for row, delta in zip(out, deltas, strict=True):
            row[offset : offset + 9] = se3_to_pose9d_col_major(T_new_from_old @ delta)
    return out


def compose_step_deltas_to_chunk_anchored(
    step_actions: Any,
    *,
    clip_gripper: bool = False,
    max_open_m: float = DEFAULT_PIKA_MAX_OPEN_M,
) -> np.ndarray:
    """单步增量 ``(K, 20)`` 或 ``(B, K, 20)`` → 块锚定累计增量（委托 ``relative_pose`` 并校验物理夹爪米数）。"""
    composed = compose_bimanual_20d_step_to_chunk_anchored(step_actions)
    return _validate_and_clamp_bimanual_grippers_inplace(
        composed,
        clip_gripper=clip_gripper,
        max_open_m=max_open_m,
    )


def validate_chunk_anchored_sample(
    actions: np.ndarray, reference: np.ndarray, *, index: int, chunk_size: int, pad_mask: np.ndarray | None
) -> dict[str, Any]:
    """对照调用方提供的独立参考值，核验 20D 块锚定动作、补齐帧与双臂旋转。"""
    shape = (as_finite_int(chunk_size, "chunk_size", min_val=1), 20)
    chunk = as_float_array(actions, shape, "actions")
    parity_err = float(np.max(np.abs(chunk - as_float_array(reference, shape, "reference"))))
    if parity_err > 1e-6:
        raise AssertionError(f"Sample {index} compose parity error {parity_err} > 1e-6")
    n_padded, tail_hold_err = 0, 0.0
    if pad_mask is not None:
        mask = np.asarray(pad_mask, dtype=bool)
        if mask.shape != (chunk_size,):
            raise ValueError(f"pad_mask must have shape ({chunk_size},), got {mask.shape}.")
        padded = chunk[mask]
        n_padded = len(padded)
        if n_padded >= 2:
            tail_hold_err = float(np.max(np.abs(padded - padded[0])))
            if tail_hold_err > 1e-5:
                raise AssertionError(f"Tail-padded chunk drifted by {tail_hold_err}")

    max_ortho_err = 0.0
    for step in (0, chunk_size // 2, chunk_size - 1):
        for offset in ARM_OFFSETS:
            rotation = rot6d_col_major_to_rotmat(chunk[step, offset + 3 : offset + 9])
            max_ortho_err = max(max_ortho_err, so3_orthogonality_metrics(rotation)["orthogonality_fro_err"])
    return {
        "index": index,
        "action_shape": list(chunk.shape),
        "n_padded": n_padded,
        "compose_parity_err": parity_err,
        "tail_hold_err": tail_hold_err,
        "max_so3_ortho_err": max_ortho_err,
        "action_min": round(float(chunk.min()), 6),
        "action_max": round(float(chunk.max()), 6),
    }


def decompose_chunk_anchored_to_step_deltas(
    chunk_actions: Any,
    *,
    clip_gripper: bool = False,
    max_open_m: float = DEFAULT_PIKA_MAX_OPEN_M,
) -> np.ndarray:
    """块锚定累计增量 ``(K, 20)`` 或 ``(B, K, 20)`` → 单步局部增量逆差分（委托 ``relative_pose`` 并校验夹爪米数）。"""
    decomposed = decompose_bimanual_20d_chunk_to_step_deltas(chunk_actions)
    return _validate_and_clamp_bimanual_grippers_inplace(
        decomposed,
        clip_gripper=clip_gripper,
        max_open_m=max_open_m,
    )


def encode_table_state_20d(
    T_ref_El: Any, g_l_m: float, T_ref_Er: Any, g_r_m: float, *,
    T_ref_from_table: Any,
    clip_gripper: bool = False,
    max_open_m: float = DEFAULT_PIKA_MAX_OPEN_M,
) -> np.ndarray:
    """将同一参考系下的左右指尖分别投到桌面系，夹爪开度保持米制。"""
    return pack_state_20d_from_se3(
        express_pose_in_reference(T_ref_from_table, T_ref_El), g_l_m,
        express_pose_in_reference(T_ref_from_table, T_ref_Er), g_r_m,
        clip_gripper=clip_gripper, max_open_m=max_open_m,
    )


def encode_pika_state_20d(
    T_W_El: Any, g_l_m: float, T_W_Er: Any, g_r_m: float, *,
    T_world_from_table: Any,
    clip_gripper: bool = False,
    max_open_m: float = DEFAULT_PIKA_MAX_OPEN_M,
) -> np.ndarray:
    return encode_table_state_20d(
        T_W_El, g_l_m, T_W_Er, g_r_m, T_ref_from_table=T_world_from_table,
        clip_gripper=clip_gripper, max_open_m=max_open_m,
    )


def encode_autolife_state_20d(
    T_B_wl: Any, g_l_m: float, T_B_wr: Any, g_r_m: float, *,
    T_base_from_table: Any,
    reference: str = "pad_bbox_center",
    dynamic_e: bool = False,
    T_robot_E_left: Any | None = None,
    T_robot_E_right: Any | None = None,
    clip_gripper: bool = False,
    max_open_m: float = DEFAULT_PIKA_MAX_OPEN_M,
) -> np.ndarray:
    """从同一帧双腕与开度反馈得到桌面系 20D。动态 E 的位姿和标量使用同一开度。"""
    valid_ref = validate_gripper_ref(reference)
    if as_strict_bool(dynamic_e, "dynamic_e"):
        max_open_m = min(max_open_m, DEFAULT_AUTOLIFE_MAX_OPEN_M)
        g_l_m, _ = parse_gripper_m(g_l_m, "g_l_m", max_open_m=max_open_m, clip=clip_gripper)
        g_r_m, _ = parse_gripper_m(g_r_m, "g_r_m", max_open_m=max_open_m, clip=clip_gripper)
    return encode_table_state_20d(
        autolife_wrist_to_canonical(
            T_B_wl, "left", reference=valid_ref, T_robot_E=T_robot_E_left, opening_m=g_l_m if dynamic_e else None,
        ), g_l_m,
        autolife_wrist_to_canonical(
            T_B_wr, "right", reference=valid_ref, T_robot_E=T_robot_E_right, opening_m=g_r_m if dynamic_e else None,
        ), g_r_m,
        T_ref_from_table=T_base_from_table, clip_gripper=clip_gripper, max_open_m=max_open_m,
    )


def _anchor_tools(
    left: np.ndarray, right: np.ndarray, openings_m: tuple[float, float] | None,
) -> tuple[np.ndarray, np.ndarray]:
    if openings_m is None:
        return left, right
    gaps = as_finite_vec(openings_m, 2, "anchor_openings_m")
    return (
        autolife_dynamic_e_transform(left, parse_gripper_m(gaps[0], max_open_m=DEFAULT_AUTOLIFE_MAX_OPEN_M)[0]),
        autolife_dynamic_e_transform(right, parse_gripper_m(gaps[1], max_open_m=DEFAULT_AUTOLIFE_MAX_OPEN_M)[0]),
    )


def _command_opening(
    gap: float, mapper: AutolifeGripperRangeMapper, dynamic: bool,
) -> tuple[float, float]:
    if not dynamic:
        return gap, opening_m_to_autolife_gripper_01(gap, clip=True)
    ratio = mapper.command_target_01(mapper.opening_m_to_01(gap, clip=True))
    return mapper.gripper_01_to_opening_m(ratio), ratio


def apply_action_20d_to_autolife_wrists(
    T_B_robot_left_anchor: Any,
    T_B_robot_right_anchor: Any,
    action_20d: Any,
    *,
    reference: str = "pad_bbox_center",
    T_robot_E_left: Any | None = None,
    T_robot_E_right: Any | None = None,
    anchor_openings_m: tuple[float, float] | None = None,
    gripper_mapper: AutolifeGripperRangeMapper = DEFAULT_AUTOLIFE_GRIPPER_MAPPER,
    clip_gripper: bool = True,
    max_open_m: float = DEFAULT_PIKA_MAX_OPEN_M,
) -> dict[ArmSide, dict[str, Any]]:
    """传入双侧锚点反馈开度即使用动态 E。只投影指令窗口，逐拍变化率由安全执行器复核。"""
    T_re_l, T_re_r = _resolve_autolife_wrist_extrinsics(
        reference=reference,
        T_robot_E_left=T_robot_E_left,
        T_robot_E_right=T_robot_E_right,
    )
    unpacked = unpack_bimanual_action_20d(action_20d, clip_gripper=clip_gripper, max_open_m=max_open_m)
    anchors: dict[ArmSide, Any] = {"left": T_B_robot_left_anchor, "right": T_B_robot_right_anchor}
    extrinsics: dict[ArmSide, np.ndarray] = {"left": T_re_l, "right": T_re_r}
    left, right = _anchor_tools(T_re_l, T_re_r, anchor_openings_m)
    anchor_tools = {"left": left, "right": right}

    result: dict[ArmSide, dict[str, Any]] = {}
    for side in ("left", "right"):
        dT, g_abs_m = unpacked[side]
        g_abs_m, g01 = _command_opening(g_abs_m, gripper_mapper, anchor_openings_m is not None)
        target = None if anchor_openings_m is None else autolife_dynamic_e_transform(extrinsics[side], g_abs_m)
        step = apply_tool_delta_to_body(anchors[side], dT, anchor_tools[side], target_transform=target)
        result[side] = {
            "T_B_robot_cmd": step["T_base_body_cmd"],
            "T_B_E_cmd": step["T_base_tool_cmd"],
            "delta_T_E": step["delta_T_tool"],
            "gripper_m": g_abs_m,
            "gripper_01": g01,
            "so3_metrics": step["so3_metrics"],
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
    anchor_openings_m: tuple[float, float] | None = None,
    gripper_mapper: AutolifeGripperRangeMapper = DEFAULT_AUTOLIFE_GRIPPER_MAPPER,
    clip_gripper: bool = True,
    max_open_m: float = DEFAULT_PIKA_MAX_OPEN_M,
) -> dict[ArmSide, dict[str, Any]]:
    """按 ``chunk_anchored`` 或 ``step_delta`` 语义在 AutoLife 310 手腕系展开长度为 ``K+1`` 的双臂轨迹。"""
    if representation not in ("chunk_anchored", "step_delta"):
        raise ValueError(f"Unsupported representation={representation!r}; expected 'chunk_anchored' or 'step_delta'.")
    T_re_l, T_re_r = _resolve_autolife_wrist_extrinsics(
        reference=reference,
        T_robot_E_left=T_robot_E_left,
        T_robot_E_right=T_robot_E_right,
    )
    arr = as_real_numeric_array(actions_20d, "actions_20d", ndim=2, dtype=np.float64, copy=False)
    if arr.shape[0] < 1 or arr.shape[1] != 20:
        raise ValueError(f"Expected actions_20d shape (K>=1, 20), got {arr.shape}.")

    dT_l_seq: list[np.ndarray] = []
    dT_r_seq: list[np.ndarray] = []
    grip_m_l: list[float] = []
    grip_m_r: list[float] = []
    grip_01_l: list[float] = []
    grip_01_r: list[float] = []
    left, right = _anchor_tools(T_re_l, T_re_r, anchor_openings_m)
    targets = [] if anchor_openings_m is not None else None

    for row in arr:
        unpacked = unpack_bimanual_action_20d(row, clip_gripper=clip_gripper, max_open_m=max_open_m)
        dT_l, gl_m = unpacked["left"]
        dT_r, gr_m = unpacked["right"]
        gl_m, gl = _command_opening(gl_m, gripper_mapper, targets is not None)
        gr_m, gr = _command_opening(gr_m, gripper_mapper, targets is not None)
        if targets is not None:
            targets.append((autolife_dynamic_e_transform(T_re_l, gl_m), autolife_dynamic_e_transform(T_re_r, gr_m)))
        dT_l_seq.append(dT_l)
        dT_r_seq.append(dT_r)
        grip_m_l.append(gl_m)
        grip_m_r.append(gr_m)
        grip_01_l.append(gl)
        grip_01_r.append(gr)

    rollout = rollout_bimanual_tool_deltas(
        T_B_robot_left_start,
        T_B_robot_right_start,
        dT_l_seq,
        dT_r_seq,
        T_body_from_tool_left=left,
        T_body_from_tool_right=right,
        target_transforms=targets,
        anchored=(representation == "chunk_anchored"),
    )
    return {
        "left": {
            "T_B_robot": rollout["left"]["T_base_body"],
            "T_B_E": rollout["left"]["T_base_tool"],
            "gripper_m": grip_m_l,
            "gripper_01": grip_01_l,
            "max_orth_err": rollout["left"]["max_orth_err"],
            "max_det_err": rollout["left"]["max_det_err"],
        },
        "right": {
            "T_B_robot": rollout["right"]["T_base_body"],
            "T_B_E": rollout["right"]["T_base_tool"],
            "gripper_m": grip_m_r,
            "gripper_01": grip_01_r,
            "max_orth_err": rollout["right"]["max_orth_err"],
            "max_det_err": rollout["right"]["max_det_err"],
        },
    }


__all__ = [
    "IDENTITY_POSE9D_F32",
    "IDENTITY_POSE9D_F64",
    "apply_action_20d_to_autolife_wrists",
    "compose_step_deltas_to_chunk_anchored",
    "decompose_chunk_anchored_to_step_deltas",
    "encode_autolife_state_20d",
    "encode_chunk_anchored_actions_20d",
    "encode_pika_state_20d",
    "encode_table_state_20d",
    "encode_trajectory_step_actions_20d",
    "pack_bimanual_action_20d",
    "pack_state_20d_from_se3",
    "reanchor_action_chunk_20d",
    "rollout_action_chunk_on_autolife",
    "unpack_bimanual_action_20d",
    "unpack_state_20d",
    "validate_chunk_anchored_sample",
]
