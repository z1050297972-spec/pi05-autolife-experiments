"""方案 A 20D 双臂状态与局部相对动作编解码、块锚定连乘及 AutoLife 手腕轨迹还原（零磁盘 I/O）。"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from embodiment_specs import (
    AUTOLIFE_LEG_WAIST_JOINTS,
    AUTOLIFE_NECK_JOINTS,
    AUTOLIFE_R_LINK_FROM_OPTICAL,
    DEFAULT_BASE_LINK,
    DEFAULT_CAMERA_LINK,
    ArmSide,
    autolife_wrist_to_canonical,
    canonical_to_autolife_wrist,
    compute_autolife_head_camera_pose,
    get_autolife_T_robot_from_e_star,
    validate_gripper_ref,
)
from gripper_mapping import (
    DEFAULT_PIKA_MAX_OPEN_M,
    opening_m_to_autolife_gripper_01,
    parse_gripper_m,
)
from policy_contract.schema_20d import ARM_OFFSETS, ActionRepresentation, validate_state_mode
from relative_pose import (
    IDENTITY_POSE9D_F32,
    IDENTITY_POSE9D_F64,
    apply_tool_delta_to_body,
    compose_bimanual_20d_step_to_chunk_anchored,
    decompose_bimanual_20d_chunk_to_step_deltas,
    encode_chunk_anchored_deltas_pose9d,
    encode_step_deltas_pose9d,
    express_bimanual_in_inter_hand_frame,
    express_pose_in_reference,
    express_trajectory_from_initial,
    map_reference_pose_to_world,
    rollout_bimanual_tool_deltas,
    transform_bimanual_20d_to_inter_hand,
)
from rigid_body import attach_distal_frame
from se3_math import (
    as_finite_float,
    as_finite_int,
    as_float_array,
    as_real_numeric_array,
    make_se3,
    pose9d_col_major_to_se3,
    rot6d_col_major_to_rotmat,
    se3_to_pose9d_col_major,
    so3_orthogonality_metrics,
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


def _resolve_camera_pose_arg(
    *,
    T_B_C_robot: Any | None,
    neck_deg: Any | None,
    leg_waist_deg: Any | None,
    extra_joints_deg: Mapping[str, float] | None,
    kin: Any | None,
    camera_link: str,
    base_link: str,
    caller_name: str,
) -> np.ndarray:
    if T_B_C_robot is not None and neck_deg is not None:
        raise ValueError("Pass either T_B_C_robot or neck_deg (not both) to avoid conflicting camera poses.")
    if T_B_C_robot is not None:
        return validate_se3(T_B_C_robot)
    if neck_deg is None:
        raise ValueError(f"{caller_name} requires either T_B_C_robot or neck_deg.")

    if not isinstance(camera_link, str) or not camera_link.strip():
        raise ValueError(f"camera_link must be a non-empty str, got {camera_link!r}.")
    if not isinstance(base_link, str) or not base_link.strip():
        raise ValueError(f"base_link must be a non-empty str, got {base_link!r}.")

    nk = as_float_array(neck_deg, (3,), "neck_deg")
    q_extra: dict[str, float] = {}
    if extra_joints_deg is not None:
        if not isinstance(extra_joints_deg, Mapping):
            raise ValueError(f"extra_joints_deg must be a mapping, got {type(extra_joints_deg).__name__}.")
        for k, v in extra_joints_deg.items():
            if not isinstance(k, str):
                raise ValueError(f"extra_joints_deg keys must be str, got {type(k).__name__}.")
            q_extra[k] = as_finite_float(v, f"extra_joints_deg[{k!r}]")

    lw_vec: np.ndarray | None = None
    if leg_waist_deg is not None:
        lw_vec = as_float_array(leg_waist_deg, (4,), "leg_waist_deg")
        overlap = [j for j in AUTOLIFE_LEG_WAIST_JOINTS if j in q_extra]
        if overlap:
            raise ValueError(f"Conflicting leg_waist_deg and extra_joints_deg entries: {overlap}.")

    if kin is not None:
        fk_fn = getattr(kin, "fk", None)
        if not callable(fk_fn):
            raise ValueError(f"kin must provide a callable .fk(...) method, got {type(kin).__name__}.")
        q_map: dict[str, float] = dict(q_extra)
        if lw_vec is not None:
            q_map.update(zip(AUTOLIFE_LEG_WAIST_JOINTS, (float(v) for v in lw_vec)))
        q_map.update(zip(AUTOLIFE_NECK_JOINTS, (float(v) for v in nk)))
        T_B_link = fk_fn(camera_link, q_map, base_link=base_link)
        return attach_distal_frame(T_B_link, make_se3(AUTOLIFE_R_LINK_FROM_OPTICAL, (0.0, 0.0, 0.0)))

    if camera_link != DEFAULT_CAMERA_LINK or base_link != DEFAULT_BASE_LINK:
        raise ValueError(
            "Analytic head camera FK only supports default camera_link/base_link; pass kin for custom links."
        )
    lw_use: Any = lw_vec if lw_vec is not None else tuple(q_extra.get(j, 0.0) for j in AUTOLIFE_LEG_WAIST_JOINTS)
    return compute_autolife_head_camera_pose(nk, leg_waist_deg=lw_use)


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
    """将整条规范指尖轨迹编码为方案 A 单步局部增量 ``(L, 20)``，末帧补 ``I_4 + g_{L-1}``。"""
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


def transform_state_umi_ego_to_umi(
    states_ego: Any,
    *,
    dtype: Any = np.float32,
) -> np.ndarray:
    """将 ``(N, 20)`` 头摄相对 ``canonical_c_e_star_20d`` 状态代数消元转换为双爪相对 ``canonical_inter_hand_e_star_20d``。"""
    return transform_bimanual_20d_to_inter_hand(states_ego, dtype=dtype)


def encode_pika_state_20d(
    T_W_El: Any,
    g_l_m: float,
    T_W_Er: Any,
    g_r_m: float,
    *,
    mode: str = "umi_ego",
    T_W_head: Any | None = None,
    T_head_C: Any | None = None,
    clip_gripper: bool = False,
    max_open_m: float = DEFAULT_PIKA_MAX_OPEN_M,
) -> np.ndarray:
    """将 Pika 规范指尖世界系位姿编码为 20D ``observation.state``（``umi_ego`` 头摄相对 / ``umi`` 双爪相对）。"""
    valid_mode = validate_state_mode(mode)
    Tl = validate_se3(T_W_El)
    Tr = validate_se3(T_W_Er)
    if valid_mode == "umi_ego":
        if T_W_head is None or T_head_C is None:
            raise ValueError("umi_ego mode requires both T_W_head and T_head_C.")
        T_WC = attach_distal_frame(T_W_head, T_head_C)
    else:
        T_WC = None
    return _encode_pose_pair(Tl, g_l_m, Tr, g_r_m, T_WC, clip_gripper, max_open_m)


def _encode_pose_pair(
    left: np.ndarray, g_l_m: float, right: np.ndarray, g_r_m: float,
    camera: np.ndarray | None, clip_gripper: bool, max_open_m: float,
) -> np.ndarray:
    if camera is None:
        left, right = express_bimanual_in_inter_hand_frame(left, right)
    else:
        left = express_pose_in_reference(camera, left)
        right = express_pose_in_reference(camera, right)
    return pack_state_20d_from_se3(
        left, g_l_m, right, g_r_m, clip_gripper=clip_gripper, max_open_m=max_open_m
    )


def encode_autolife_state_20d(
    T_B_wl: Any,
    g_l_m: float,
    T_B_wr: Any,
    g_r_m: float,
    *,
    mode: str = "umi_ego",
    T_B_C_robot: Any | None = None,
    neck_deg: Any | None = None,
    leg_waist_deg: Any | None = None,
    reference: str = "pad_bbox_center",
    extra_joints_deg: Mapping[str, float] | None = None,
    kin: Any | None = None,
    camera_link: str = DEFAULT_CAMERA_LINK,
    base_link: str = DEFAULT_BASE_LINK,
    clip_gripper: bool = False,
    max_open_m: float = DEFAULT_PIKA_MAX_OPEN_M,
) -> np.ndarray:
    """将 AutoLife 310 双手腕位姿与物理夹爪开度（米）编码为与训练同口径的 20D ``observation.state``。"""
    valid_mode = validate_state_mode(mode)
    valid_ref = validate_gripper_ref(reference)
    T_B_El = autolife_wrist_to_canonical(T_B_wl, "left", reference=valid_ref)
    T_B_Er = autolife_wrist_to_canonical(T_B_wr, "right", reference=valid_ref)
    if valid_mode == "umi_ego":
        T_BC = _resolve_camera_pose_arg(
            T_B_C_robot=T_B_C_robot,
            neck_deg=neck_deg,
            leg_waist_deg=leg_waist_deg,
            extra_joints_deg=extra_joints_deg,
            kin=kin,
            camera_link=camera_link,
            base_link=base_link,
            caller_name="umi_ego mode",
        )
    else:
        T_BC = None
    return _encode_pose_pair(T_B_El, g_l_m, T_B_Er, g_r_m, T_BC, clip_gripper, max_open_m)


def map_camera_state_to_autolife_chest(
    state_20d: Any,
    *,
    T_B_C_robot: Any | None = None,
    neck_deg: Any | None = None,
    leg_waist_deg: Any | None = None,
    extra_joints_deg: Mapping[str, float] | None = None,
    kin: Any | None = None,
    camera_link: str = DEFAULT_CAMERA_LINK,
    base_link: str = DEFAULT_BASE_LINK,
    reference: str = "pad_bbox_center",
    clip_gripper: bool = False,
    max_open_m: float = DEFAULT_PIKA_MAX_OPEN_M,
) -> dict[ArmSide, dict[str, Any]]:
    """将相机光学系 20D 状态反投影到 AutoLife 310 胸前基座系 ``B``，同时返回物理米数与 ``gripper_01``。"""
    valid_ref = validate_gripper_ref(reference)
    T_BC = _resolve_camera_pose_arg(
        T_B_C_robot=T_B_C_robot,
        neck_deg=neck_deg,
        leg_waist_deg=leg_waist_deg,
        extra_joints_deg=extra_joints_deg,
        kin=kin,
        camera_link=camera_link,
        base_link=base_link,
        caller_name="map_camera_state_to_autolife_chest",
    )
    unpacked = unpack_state_20d(state_20d, clip_gripper=clip_gripper, max_open_m=max_open_m)
    out: dict[ArmSide, dict[str, Any]] = {}
    for side in ("left", "right"):
        T_C_E, g_m = unpacked[side]
        T_B_E_mapped = map_reference_pose_to_world(T_BC, T_C_E)
        out[side] = {
            "T_C_E": T_C_E,
            "T_B_E_mapped": T_B_E_mapped,
            "T_B_robot_mapped": canonical_to_autolife_wrist(T_B_E_mapped, side, reference=valid_ref),
            "gripper_m": g_m,
            "gripper_01": opening_m_to_autolife_gripper_01(g_m, f"{side}_gripper", clip=True),
        }
    return out


def encode_pika_init_anchored_state_20d(
    T_W_El: Any,
    g_l_m: float,
    T_W_Er: Any,
    g_r_m: float,
    *,
    T_W_El_init: Any,
    T_W_Er_init: Any,
    clip_gripper: bool = False,
    max_open_m: float = DEFAULT_PIKA_MAX_OPEN_M,
) -> np.ndarray:
    """将 Pika 规范指尖位姿相对本回合 ``t=0`` 锚点编码为 20D ``canonical_init_e_star_20d`` 状态。"""
    T_state_l = express_pose_in_reference(T_W_El_init, T_W_El)
    T_state_r = express_pose_in_reference(T_W_Er_init, T_W_Er)
    return pack_state_20d_from_se3(
        T_state_l,
        g_l_m,
        T_state_r,
        g_r_m,
        clip_gripper=clip_gripper,
        max_open_m=max_open_m,
    )


def encode_pika_episode_init_anchored_states_20d(
    T_W_El_seq: Sequence[Any],
    g_l_seq: Sequence[float],
    T_W_Er_seq: Sequence[Any],
    g_r_seq: Sequence[float],
    *,
    clip_gripper: bool = False,
    max_open_m: float = DEFAULT_PIKA_MAX_OPEN_M,
) -> np.ndarray:
    """将整段轨迹按首帧 ``t=0`` 锚定批量编码为 ``(N, 20)`` ``canonical_init_e_star_20d`` 状态序列。"""
    rel_l_seq = express_trajectory_from_initial(T_W_El_seq)
    rel_r_seq = express_trajectory_from_initial(T_W_Er_seq)
    gl_arr = as_real_numeric_array(g_l_seq, "g_l_seq", ndim=1, dtype=np.float64, copy=False)
    gr_arr = as_real_numeric_array(g_r_seq, "g_r_seq", ndim=1, dtype=np.float64, copy=False)
    n = len(rel_l_seq)
    if not (len(rel_r_seq) == gl_arr.shape[0] == gr_arr.shape[0] == n):
        raise ValueError(
            "All sequences must be non-empty and equal length, got "
            f"({n}, {gl_arr.shape[0]}, {len(rel_r_seq)}, {gr_arr.shape[0]})."
        )
    out = np.empty((n, 20), dtype=np.float64)
    for t in range(n):
        out[t] = pack_state_20d_from_se3(
            rel_l_seq[t],
            gl_arr[t],
            rel_r_seq[t],
            gr_arr[t],
            clip_gripper=clip_gripper,
            max_open_m=max_open_m,
        )
    return out


def encode_autolife_init_anchored_state_20d(
    T_B_wl: Any,
    g_l_m: float,
    T_B_wr: Any,
    g_r_m: float,
    *,
    T_B_wl_init: Any,
    T_B_wr_init: Any,
    reference: str = "pad_bbox_center",
    clip_gripper: bool = False,
    max_open_m: float = DEFAULT_PIKA_MAX_OPEN_M,
) -> np.ndarray:
    """将 AutoLife 310 双手腕位姿相对 ``t=0`` 初始手腕锚点编码为 20D ``canonical_init_e_star_20d`` 状态。"""
    valid_ref = validate_gripper_ref(reference)
    T_B_El = autolife_wrist_to_canonical(T_B_wl, "left", reference=valid_ref)
    T_B_Er = autolife_wrist_to_canonical(T_B_wr, "right", reference=valid_ref)
    T_B_El_init = autolife_wrist_to_canonical(T_B_wl_init, "left", reference=valid_ref)
    T_B_Er_init = autolife_wrist_to_canonical(T_B_wr_init, "right", reference=valid_ref)
    return encode_pika_init_anchored_state_20d(
        T_B_El,
        g_l_m,
        T_B_Er,
        g_r_m,
        T_W_El_init=T_B_El_init,
        T_W_Er_init=T_B_Er_init,
        clip_gripper=clip_gripper,
        max_open_m=max_open_m,
    )


def apply_action_20d_to_autolife_wrists(
    T_B_robot_left_anchor: Any,
    T_B_robot_right_anchor: Any,
    action_20d: Any,
    *,
    reference: str = "pad_bbox_center",
    T_robot_E_left: Any | None = None,
    T_robot_E_right: Any | None = None,
    clip_gripper: bool = True,
    max_open_m: float = DEFAULT_PIKA_MAX_OPEN_M,
) -> dict[ArmSide, dict[str, Any]]:
    """单步还原 20D 模型输出动作至 AutoLife 310 双手腕与规范指尖目标位姿。"""
    T_re_l, T_re_r = _resolve_autolife_wrist_extrinsics(
        reference=reference,
        T_robot_E_left=T_robot_E_left,
        T_robot_E_right=T_robot_E_right,
    )
    unpacked = unpack_bimanual_action_20d(action_20d, clip_gripper=clip_gripper, max_open_m=max_open_m)
    anchors: dict[ArmSide, Any] = {"left": T_B_robot_left_anchor, "right": T_B_robot_right_anchor}
    extrinsics: dict[ArmSide, np.ndarray] = {"left": T_re_l, "right": T_re_r}

    result: dict[ArmSide, dict[str, Any]] = {}
    for side in ("left", "right"):
        dT, g_abs_m = unpacked[side]
        step = apply_tool_delta_to_body(anchors[side], dT, extrinsics[side])
        result[side] = {
            "T_B_robot_cmd": step["T_base_body_cmd"],
            "T_B_E_cmd": step["T_base_tool_cmd"],
            "delta_T_E": step["delta_T_tool"],
            "gripper_m": g_abs_m,
            "gripper_01": opening_m_to_autolife_gripper_01(g_abs_m, f"{side}_gripper", clip=True),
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

    for row in arr:
        unpacked = unpack_bimanual_action_20d(row, clip_gripper=clip_gripper, max_open_m=max_open_m)
        dT_l, gl_m = unpacked["left"]
        dT_r, gr_m = unpacked["right"]
        dT_l_seq.append(dT_l)
        dT_r_seq.append(dT_r)
        grip_m_l.append(gl_m)
        grip_m_r.append(gr_m)
        grip_01_l.append(opening_m_to_autolife_gripper_01(gl_m, "left_gripper", clip=True))
        grip_01_r.append(opening_m_to_autolife_gripper_01(gr_m, "right_gripper", clip=True))

    rollout = rollout_bimanual_tool_deltas(
        T_B_robot_left_start,
        T_B_robot_right_start,
        dT_l_seq,
        dT_r_seq,
        T_body_from_tool_left=T_re_l,
        T_body_from_tool_right=T_re_r,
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
    "encode_autolife_init_anchored_state_20d",
    "encode_autolife_state_20d",
    "encode_chunk_anchored_actions_20d",
    "encode_pika_episode_init_anchored_states_20d",
    "encode_pika_init_anchored_state_20d",
    "encode_pika_state_20d",
    "encode_trajectory_step_actions_20d",
    "map_camera_state_to_autolife_chest",
    "pack_bimanual_action_20d",
    "pack_state_20d_from_se3",
    "rollout_action_chunk_on_autolife",
    "transform_state_umi_ego_to_umi",
    "unpack_bimanual_action_20d",
    "unpack_state_20d",
    "validate_chunk_anchored_sample",
]
