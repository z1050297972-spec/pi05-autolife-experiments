"""世界系/底座系双臂位姿 → 头摄光学系相对位姿 ``T_{C <- E*}`` 的 20D 状态编解码（纯 NumPy）。

零 URDF 机载兼容设计：
- 调用方传入 ``T_B_C_robot`` 时直接使用；
- 未传 ``T_B_C_robot`` 但传入 ``neck_deg`` 且未传 ``kin`` 时，默认调用
  ``rigid_body.autolife_extrinsics.compute_autolife_head_camera_pose`` 纯解析全身链 FK；
- 若传入具有 ``.fk(...)`` 方法的 ``kin`` 对象，则按
  ``kin.fk(camera_link, q_map, base_link=base_link) @ make_se3(AUTOLIFE_R_LINK_FROM_OPTICAL, (0, 0, 0))`` 计算。
"""

from __future__ import annotations

from typing import Any

import numpy as np

from relative_pose.canonical_frame import autolife_wrist_to_canonical, canonical_to_autolife_wrist
from relative_pose.contract_20d import ArmSide, validate_gripper_ref, validate_state_mode
from relative_pose.gripper_norm import parse_gripper_01
from rigid_body.autolife_extrinsics import (
    AUTOLIFE_LEG_WAIST_JOINTS,
    AUTOLIFE_NECK_JOINTS,
    AUTOLIFE_R_LINK_FROM_OPTICAL,
    compute_autolife_head_camera_pose,
)
from se3_math.quaternion import quat_xyzw_to_rotmat
from se3_math.se3_transform import (
    invert_validated_se3,
    make_se3,
    make_validated_se3,
    pose9d_col_major_to_se3,
    se3_to_pose9d_col_major,
    validate_se3,
)
from se3_math.validators import as_finite_float, as_float_array

DEFAULT_CAMERA_LINK = "Link_Camera_Head_Forehead"
DEFAULT_BASE_LINK = "Link_Zero_Point"
DEFAULT_ERGONOMIC_NECK_DEG: tuple[float, float, float] = (0.0, -25.0, 0.0)
STAGE5_DEFAULT_WS_MIN_M: tuple[float, float, float] = (0.15, -0.60, 0.45)
STAGE5_DEFAULT_WS_MAX_M: tuple[float, float, float] = (0.70, 0.60, 1.30)


def _resolve_camera_pose_arg(
    *,
    T_B_C_robot: Any | None,
    neck_deg: Any | None,
    leg_waist_deg: Any | None,
    extra_joints_deg: dict[str, float] | None,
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

    nk = as_float_array(neck_deg, (3,), "neck_deg")
    q_extra: dict[str, float] = {}
    if extra_joints_deg is not None:
        if not isinstance(extra_joints_deg, dict):
            raise ValueError(f"extra_joints_deg must be a dict, got {type(extra_joints_deg).__name__}.")
        for k, v in extra_joints_deg.items():
            q_extra[str(k)] = as_finite_float(v, f"extra_joints_deg[{k!r}]")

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
        return validate_se3(T_B_link @ make_se3(AUTOLIFE_R_LINK_FROM_OPTICAL, (0.0, 0.0, 0.0)))

    if camera_link != DEFAULT_CAMERA_LINK or base_link != DEFAULT_BASE_LINK:
        raise ValueError("Analytic head camera FK only supports default camera_link/base_link; pass kin for custom links.")
    lw_use: Any = lw_vec if lw_vec is not None else tuple(q_extra.get(j, 0.0) for j in AUTOLIFE_LEG_WAIST_JOINTS)
    return validate_se3(compute_autolife_head_camera_pose(nk, leg_waist_deg=lw_use))


def pack_state_20d_from_se3(
    T_state_l: Any, g_l_01: float, T_state_r: Any, g_r_01: float, *, clip_gripper: bool = False
) -> np.ndarray:
    """将双臂 ``SE(3)`` 状态位姿与绝对夹爪打包为 20D ``observation.state``。"""
    p_l = se3_to_pose9d_col_major(T_state_l)
    p_r = se3_to_pose9d_col_major(T_state_r)
    gl, _ = parse_gripper_01(g_l_01, "g_l_01", clip=clip_gripper)
    gr, _ = parse_gripper_01(g_r_01, "g_r_01", clip=clip_gripper)
    out = np.empty(20, dtype=np.float64)
    out[0:9], out[9], out[10:19], out[19] = p_l, gl, p_r, gr
    return out


def encode_pika_state_20d(
    T_W_El: Any,
    g_l_01: float,
    T_W_Er: Any,
    g_r_01: float,
    *,
    mode: str = "umi_ego",
    T_W_head: Any | None = None,
    T_head_C: Any | None = None,
    clip_gripper: bool = False,
) -> np.ndarray:
    """将 Pika 规范指尖位姿编码为 20D ``observation.state``（``umi_ego`` 头摄相对 / ``umi`` 双爪相对）。"""
    valid_mode = validate_state_mode(mode)
    Tl = validate_se3(T_W_El)
    Tr = validate_se3(T_W_Er)
    if valid_mode == "umi_ego":
        if T_W_head is None or T_head_C is None:
            raise ValueError("umi_ego mode requires both T_W_head and T_head_C.")
        T_WC = validate_se3(validate_se3(T_W_head) @ validate_se3(T_head_C))
        inv_T_WC = invert_validated_se3(T_WC)
        T_state_l, T_state_r = validate_se3(inv_T_WC @ Tl), validate_se3(inv_T_WC @ Tr)
    else:
        T_state_l, T_state_r = np.eye(4, dtype=np.float64), validate_se3(invert_validated_se3(Tl) @ Tr)
    return pack_state_20d_from_se3(T_state_l, g_l_01, T_state_r, g_r_01, clip_gripper=clip_gripper)


def unpack_state_20d(
    state_20d: Any,
    *,
    clip_gripper: bool = False,
    eps: float = 1e-8,
    norm_eps: float | None = None,
    collinear_eps: float | None = None,
) -> dict[ArmSide, tuple[np.ndarray, float]]:
    """拆包 20D ``observation.state``，经双阈值 Gram-Schmidt 还原为严格 ``SE(3)`` 与绝对夹爪开合度。"""
    arr = as_float_array(state_20d, (20,), "state_20d")
    T_l = pose9d_col_major_to_se3(arr[0:9], eps=eps, norm_eps=norm_eps, collinear_eps=collinear_eps)
    g_l, _ = parse_gripper_01(arr[9], "left_gripper", clip=clip_gripper)
    T_r = pose9d_col_major_to_se3(arr[10:19], eps=eps, norm_eps=norm_eps, collinear_eps=collinear_eps)
    g_r, _ = parse_gripper_01(arr[19], "right_gripper", clip=clip_gripper)
    return {"left": (T_l, g_l), "right": (T_r, g_r)}


def encode_autolife_state_20d(
    T_B_wl: Any,
    g_l_01: float,
    T_B_wr: Any,
    g_r_01: float,
    *,
    mode: str = "umi_ego",
    T_B_C_robot: Any | None = None,
    neck_deg: Any | None = None,
    leg_waist_deg: Any | None = None,
    reference: str = "pad_bbox_center",
    extra_joints_deg: dict[str, float] | None = None,
    kin: Any | None = None,
    camera_link: str = DEFAULT_CAMERA_LINK,
    base_link: str = DEFAULT_BASE_LINK,
    clip_gripper: bool = False,
) -> np.ndarray:
    """将 AutoLife 310 双手腕位姿与夹爪编码为与训练同口径的 20D ``observation.state``。"""
    valid_mode = validate_state_mode(mode)
    valid_ref = validate_gripper_ref(reference)
    T_B_El = autolife_wrist_to_canonical(T_B_wl, "left", reference=valid_ref)
    T_B_Er = autolife_wrist_to_canonical(T_B_wr, "right", reference=valid_ref)
    if valid_mode == "umi_ego":
        T_BC = _resolve_camera_pose_arg(
            T_B_C_robot=T_B_C_robot, neck_deg=neck_deg, leg_waist_deg=leg_waist_deg,
            extra_joints_deg=extra_joints_deg, kin=kin, camera_link=camera_link,
            base_link=base_link, caller_name="umi_ego mode",
        )
        inv_T_BC = invert_validated_se3(T_BC)
        T_state_l, T_state_r = validate_se3(inv_T_BC @ T_B_El), validate_se3(inv_T_BC @ T_B_Er)
    else:
        T_state_l, T_state_r = np.eye(4, dtype=np.float64), validate_se3(invert_validated_se3(T_B_El) @ T_B_Er)
    return pack_state_20d_from_se3(T_state_l, g_l_01, T_state_r, g_r_01, clip_gripper=clip_gripper)


def encode_robot_observation_state_20d(
    obs: Any,
    *,
    mode: str = "umi_ego",
    T_B_C_robot: Any | None = None,
    neck_deg_fallback: Any | None = None,
    leg_waist_deg: Any | None = None,
    reference: str = "pad_bbox_center",
    extra_joints_deg: dict[str, float] | None = None,
    kin: Any | None = None,
    camera_link: str = DEFAULT_CAMERA_LINK,
    base_link: str = DEFAULT_BASE_LINK,
    clip_gripper: bool = False,
) -> np.ndarray:
    """将 ``RobotObservation``（含双臂位置、四元数、夹爪与可选 ``neck_deg``）编码为 20D 状态。"""
    T_B_wl = make_validated_se3(quat_xyzw_to_rotmat(obs.left_quat_xyzw), obs.left_pos)
    T_B_wr = make_validated_se3(quat_xyzw_to_rotmat(obs.right_quat_xyzw), obs.right_pos)
    g_l, _ = parse_gripper_01(obs.left_gripper_01, "obs.left_gripper_01", clip=clip_gripper)
    g_r, _ = parse_gripper_01(obs.right_gripper_01, "obs.right_gripper_01", clip=clip_gripper)
    neck_use = None
    if mode == "umi_ego" and T_B_C_robot is None:
        obs_neck = getattr(obs, "neck_deg", None)
        neck_use = obs_neck if obs_neck is not None else neck_deg_fallback
    return encode_autolife_state_20d(
        T_B_wl, g_l, T_B_wr, g_r, mode=mode, T_B_C_robot=T_B_C_robot, neck_deg=neck_use,
        leg_waist_deg=leg_waist_deg, reference=reference, extra_joints_deg=extra_joints_deg,
        kin=kin, camera_link=camera_link, base_link=base_link, clip_gripper=clip_gripper,
    )


def map_camera_state_to_autolife_chest(
    state_20d: Any,
    *,
    T_B_C_robot: Any | None = None,
    neck_deg: Any | None = None,
    leg_waist_deg: Any | None = None,
    extra_joints_deg: dict[str, float] | None = None,
    kin: Any | None = None,
    camera_link: str = DEFAULT_CAMERA_LINK,
    base_link: str = DEFAULT_BASE_LINK,
    reference: str = "pad_bbox_center",
    clip_gripper: bool = False,
) -> dict[ArmSide, dict[str, Any]]:
    """将相机光学系 20D 状态映射到 AutoLife 310 胸前基座系 ``B``（含指尖 ``E*`` 与反推手腕位姿）。"""
    valid_ref = validate_gripper_ref(reference)
    T_BC = _resolve_camera_pose_arg(
        T_B_C_robot=T_B_C_robot, neck_deg=neck_deg, leg_waist_deg=leg_waist_deg,
        extra_joints_deg=extra_joints_deg, kin=kin, camera_link=camera_link,
        base_link=base_link, caller_name="map_camera_state_to_autolife_chest",
    )
    unpacked = unpack_state_20d(state_20d, clip_gripper=clip_gripper)
    out: dict[ArmSide, dict[str, Any]] = {}
    for side in ("left", "right"):
        T_C_E, g_01 = unpacked[side]
        T_B_E_mapped = validate_se3(T_BC @ T_C_E)
        out[side] = {
            "T_C_E": T_C_E,
            "T_B_E_mapped": T_B_E_mapped,
            "T_B_robot_mapped": canonical_to_autolife_wrist(T_B_E_mapped, side, reference=valid_ref),
            "gripper_01": g_01,
        }
    return out


__all__ = [
    "DEFAULT_BASE_LINK", "DEFAULT_CAMERA_LINK", "DEFAULT_ERGONOMIC_NECK_DEG",
    "STAGE5_DEFAULT_WS_MAX_M", "STAGE5_DEFAULT_WS_MIN_M",
    "encode_autolife_state_20d", "encode_pika_state_20d", "encode_robot_observation_state_20d",
    "map_camera_state_to_autolife_chest", "pack_state_20d_from_se3", "unpack_state_20d",
]
