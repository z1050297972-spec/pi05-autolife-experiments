"""AutoLife 310 连杆/关节拓扑、原厂安全包络、规范指尖 ``E*`` 外参与头摄全身链解析 FK 真源（零磁盘 I/O）。"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from embodiment_specs.types import ArmSide, validate_gripper_ref, validate_side
from rigid_body import (
    SerialJointSpec,
    attach_distal_frame,
    conjugate_rigid_delta_rot,
    conjugate_rigid_delta_se3,
    detach_distal_frame,
    forward_kinematics_serial_chain,
    parallel_linkage_retraction,
)
from se3_math import (
    as_finite_float,
    as_float_array,
    freeze_array,
    make_se3,
    make_validated_se3,
    validate_rotation_matrix,
    validate_se3,
)

# --- 连杆、节点与关节拓扑 -------------------------------------------------------------
DEFAULT_NODE_ID: str = "0_310"
DEFAULT_BASE_LINK: str = "Link_Zero_Point"
DEFAULT_HEAD_LINK: str = "Link_Neck_Yaw_to_Head"
DEFAULT_CAMERA_LINK: str = "Link_Camera_Head_Forehead"

AUTOLIFE_WRIST_LINKS: dict[ArmSide, str] = {
    "left": "Link_Left_Wrist_Lower_to_Gripper",
    "right": "Link_Right_Wrist_Lower_to_Gripper",
}

AUTOLIFE_LEG_WAIST_JOINTS: tuple[str, str, str, str] = (
    "Joint_Ankle",
    "Joint_Knee",
    "Joint_Waist_Pitch",
    "Joint_Waist_Yaw",
)

AUTOLIFE_NECK_JOINTS: tuple[str, str, str] = (
    "Joint_Neck_Roll",
    "Joint_Neck_Pitch",
    "Joint_Neck_Yaw",
)

AUTOLIFE_ARM_JOINT_SUFFIXES: tuple[str, ...] = (
    "Shoulder_Inner",
    "Shoulder_Outer",
    "UpperArm",
    "Elbow",
    "Forearm",
    "Wrist_Upper",
    "Wrist_Lower",
)

AUTOLIFE_ARM_JOINT_NAMES: dict[ArmSide, tuple[str, ...]] = {
    "left": tuple(f"Joint_Left_{sfx}" for sfx in AUTOLIFE_ARM_JOINT_SUFFIXES),
    "right": tuple(f"Joint_Right_{sfx}" for sfx in AUTOLIFE_ARM_JOINT_SUFFIXES),
}

AUTOLIFE_GRIPPER_MIMICS: tuple[tuple[str, float], ...] = (
    ("", 1.0),
    ("_Left_Inner_Knuckle", 1.0),
    ("_Left_Finger", -1.0),
    ("_Right_Outer_Knuckle", -1.0),
    ("_Right_Inner_Knuckle", -1.0),
    ("_Right_Finger", 1.0),
)

DEFAULT_ERGONOMIC_NECK_DEG: tuple[float, float, float] = (0.0, -25.0, 0.0)
DEFAULT_MODEL_ARM_REST_DEG: dict[ArmSide, tuple[float, ...]] = {
    "left": (-15.0, -5.0, 30.0, 90.0, 0.0, -15.0, 0.0),
    "right": (15.0, 5.0, -30.0, -90.0, 0.0, 15.0, 0.0),
}

# --- 原厂安全硬限与默认工作空间包络 ---------------------------------------------------
FACTORY_EEF_WS_MIN_M: tuple[float, float, float] = (0.05, -0.75, 0.25)
FACTORY_EEF_WS_MAX_M: tuple[float, float, float] = (0.80, 0.75, 1.45)
FACTORY_EEF_MAX_STEP_M: float = 0.05
AUTOLIFE_GRIPPER_COMMAND_DEG: tuple[float, float] = (10.0, 360.0)
AUTOLIFE_GRIPPER_MAX_OPEN_M: float = 0.0900
# 两侧 robot_v2_2 指垫模型在 0–90 mm 的共同拟合，非实物测量。
_FOUR_BAR_LENGTH_M = 0.05715
_FOUR_BAR_OFFSET_M = 0.00320
AUTOLIFE_GRIPPER_PEAK_REACH_GAP_M = 2 * _FOUR_BAR_OFFSET_M
# 指垫接触面包围盒半长、半高取两侧向上包络，沿 E 的 X、Z 轴。
AUTOLIFE_PAD_HALF_LENGTH_M = 0.013
AUTOLIFE_PAD_HALF_HEIGHT_M = 0.0125
# robot_v2_2 两侧连杆速度上限除以开度到关节角的最大斜率，向下取整供机载使用。
AUTOLIFE_GRIPPER_MODEL_GAP_MPS: float = 0.07807196478

DEFAULT_SAFE_WS_MIN_M: tuple[float, float, float] = (0.15, -0.60, 0.45)
DEFAULT_SAFE_WS_MAX_M: tuple[float, float, float] = (0.70, 0.60, 1.30)
DEFAULT_MIN_BIMANUAL_TIP_SEP_M: float = 0.025

# --- 资产相对路径与真机机载 SDK 指纹（仅持纯 Path 对象，零磁盘访问） ------------------
_REPO_ROOT_DEFAULT: Path = (
    Path(__file__).parents[2] if Path(__file__).parents[1].name == "embodiment" else Path(__file__).parents[1]
)
AUTOLIFE_URDF_REL_PATH: Path = Path("assets/autolife_s2_urdf/descriptions/urdfs/robot_v2_2.urdf")
AUTOLIFE_CONTROLLER_REL_PATH: Path = Path("assets/autolife_310/arm_controller.json")
AUTOLIFE_INIT_POSE_JSON_REL_PATH: Path = Path("assets/autolife_310/rollout_init_pose.json")

ONBOARD_310_SDK_SHA256: dict[str, str] = {
    "urdfs/robot_v2_2.urdf": "0a2c883e19aa1af25c04fa91b6f669a46640f181ceba631fa1b78d2fa138cae0",
    "meshes/robot_v2_2/Link_Left_Gripper_Left_Finger.STL": (
        "aa7acd7ba602993674bbbcd3699dc3e9e291363cf6f7b9ac7690d592e3e8c644"
    ),
    "meshes/robot_v2_2/Link_Left_Gripper_Right_Finger.STL": (
        "13e28d9bb3a25e5d1d53d201df588c2c8419c07e6b74ea841fa828c5a1b95029"
    ),
    "meshes/robot_v2_2/Link_Right_Gripper_Left_Finger.STL": (
        "27ccc64cde0c23a249a7c6d053b8bab50ff9f3871d863713edc5226de8059bea"
    ),
    "meshes/robot_v2_2/Link_Right_Gripper_Right_Finger.STL": (
        "f28cb7d6f18a14c69a2968111ce325e08734d6effd3ccebb378a0306647881a3"
    ),
}

# --- 规范指尖 E* 外参真源：R_{robot <- E*} = Rx(+90°) --------------------------------
AUTOLIFE_R_ROBOT_FROM_E_STAR: np.ndarray = freeze_array(
    [[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]]
)

AUTOLIFE_CANONICAL_TRANSLATION_M: dict[str, dict[str, tuple[float, float, float]]] = {
    "left": {
        "pad_bbox_center": (0.22907424175898206, -0.00015571863955842532, -0.030346590809375563),
        "pad_area_centroid": (0.2269606598535814, -0.00016311606529709286, -0.030346619606097233),
        "distal_tip": (0.24157912753873617, -0.00015571863955842532, -0.0303464163866801),
    },
    "right": {
        "pad_bbox_center": (0.22907953667163328, 3.4392409222535475e-07, -0.030349602039538143),
        "pad_area_centroid": (0.2269621659939862, 3.8777724394155214e-07, -0.03034960949103057),
        "distal_tip": (0.2415795779260545, 3.4392409222535475e-07, -0.030349556124463405),
    },
}


def autolife_gripper_command_window(min_deg: float, max_deg: float) -> tuple[float, float]:
    """标定或用户自定义窗口只可收紧机载位置指令范围，不影响编码器回读。"""
    lo = max(AUTOLIFE_GRIPPER_COMMAND_DEG[0], as_finite_float(min_deg, "min_motor_deg"))
    hi = min(AUTOLIFE_GRIPPER_COMMAND_DEG[1], as_finite_float(max_deg, "max_motor_deg"))
    if lo > hi:
        raise ValueError(f"Empty gripper command window [{lo}, {hi}] deg.")
    return lo, hi


def get_autolife_T_robot_from_e_star(
    side: str,
    *,
    reference: str = "pad_bbox_center",
    t_override_m: Any | None = None,
) -> np.ndarray:
    """构造 AutoLife 腕部接口连杆到规范指尖系 ``E*`` 的 4x4 外参 ``T_{robot <- E*}``。"""
    valid_side = validate_side(side)
    valid_ref = validate_gripper_ref(reference)
    t_vec = (
        as_float_array(t_override_m, (3,), "t_override_m")
        if t_override_m is not None
        else np.asarray(AUTOLIFE_CANONICAL_TRANSLATION_M[valid_side][valid_ref], dtype=np.float64)
    )
    return make_validated_se3(AUTOLIFE_R_ROBOT_FROM_E_STAR, t_vec)


def autolife_dynamic_e_transform(T_robot_from_e_star: Any, opening_m: float) -> np.ndarray:
    """从全闭 E* 计算给定开度的指间 E，沿标定前向轴（名义腕部 +X）移动。"""
    gap = as_finite_float(opening_m, "opening_m", min_val=0., max_val=AUTOLIFE_GRIPPER_MAX_OPEN_M)
    result = validate_se3(T_robot_from_e_star)
    distance = parallel_linkage_retraction(gap, length=_FOUR_BAR_LENGTH_M, offset=_FOUR_BAR_OFFSET_M)
    result[:3, 3] -= distance * result[:3, 0]
    return result


def get_autolife_canonical_rotation(side: str = "left") -> np.ndarray:
    """返回 AutoLife 端常数旋转外参 ``R_{robot <- E*}`` 的可写副本。"""
    validate_side(side)
    return AUTOLIFE_R_ROBOT_FROM_E_STAR.copy()


def _resolve_wrist_transform(side: str, reference: str, override: Any | None) -> Any:
    if override is None:
        return get_autolife_T_robot_from_e_star(side, reference=reference)
    validate_side(side)
    validate_gripper_ref(reference)
    return override


def autolife_wrist_to_canonical(
    T_B_robot: Any,
    side: str,
    *,
    T_robot_E: Any | None = None,
    reference: str = "pad_bbox_center",
    opening_m: float | None = None,
) -> np.ndarray:
    T_re = _resolve_wrist_transform(side, reference, T_robot_E)
    if opening_m is not None:
        T_re = autolife_dynamic_e_transform(T_re, opening_m)
    return attach_distal_frame(T_B_robot, T_re)


def canonical_to_autolife_wrist(
    T_B_E: Any,
    side: str,
    *,
    T_robot_E: Any | None = None,
    reference: str = "pad_bbox_center",
    opening_m: float | None = None,
) -> np.ndarray:
    T_re = _resolve_wrist_transform(side, reference, T_robot_E)
    if opening_m is not None:
        T_re = autolife_dynamic_e_transform(T_re, opening_m)
    return detach_distal_frame(T_B_E, T_re)


def apply_canonical_delta_to_autolife_wrist(
    T_B_robot: Any,
    Delta_T_E: Any,
    side: str,
    *,
    T_robot_E: Any | None = None,
    reference: str = "pad_bbox_center",
) -> np.ndarray:
    T_re = _resolve_wrist_transform(side, reference, T_robot_E)
    return conjugate_rigid_delta_se3(T_B_robot, Delta_T_E, T_re)


def autolife_rot_to_canonical(R_base_robot: Any, side: str = "left") -> np.ndarray:
    R_br = validate_rotation_matrix(R_base_robot)
    return validate_rotation_matrix(R_br @ get_autolife_canonical_rotation(side))


def canonical_rot_to_autolife(R_base_canonical: Any, side: str = "left") -> np.ndarray:
    R_be = validate_rotation_matrix(R_base_canonical)
    return validate_rotation_matrix(R_be @ get_autolife_canonical_rotation(side).T)


def apply_canonical_delta_rotation(
    R_base_robot: Any,
    delta_R_canonical: Any,
    side: str = "left",
) -> np.ndarray:
    return conjugate_rigid_delta_rot(
        R_base_robot,
        delta_R_canonical,
        get_autolife_canonical_rotation(side),
    )


# --- 头摄全身运动学链真源（robot_v2_2.urdf: Link_Zero_Point -> Link_Camera_Head_Forehead）
# R_{Link_Camera_Head_Forehead <- C_robot_optical} = Rz(+90°)
AUTOLIFE_R_LINK_FROM_OPTICAL: np.ndarray = freeze_array(
    [[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]
)
_T_CAM_LINK_FROM_OPTICAL: np.ndarray = freeze_array(
    make_se3(AUTOLIFE_R_LINK_FROM_OPTICAL, (0.0, 0.0, 0.0))
)

AUTOLIFE_HEAD_FK_CHAIN_TO_HEAD_LINK: tuple[SerialJointSpec, ...] = (
    SerialJointSpec(
        "Joint_Ground_Vehicle_Base",
        "fixed",
        (0.0, -0.06845, 0.2863),
        (0.0, -1.5708, 1.5708),
        (0.0, 0.0, 0.0),
    ),
    SerialJointSpec("Joint_Ankle", "revolute", (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), (0.0, 0.0, -1.0)),
    SerialJointSpec("Joint_Knee", "revolute", (0.3495, 0.0, 0.0), (0.0, 0.0, 0.0), (0.0, 0.0, 1.0)),
    SerialJointSpec(
        "Joint_Waist_Pitch",
        "revolute",
        (0.3705, 0.0, -0.0006),
        (0.0, 0.0, 0.0),
        (0.0, 0.0, -1.0),
    ),
    SerialJointSpec(
        "Joint_Waist_Yaw",
        "revolute",
        (0.06793, 0.0, -0.0685),
        (1.5708, 0.0, -1.5708),
        (0.0, 0.0, -1.0),
    ),
    SerialJointSpec(
        "Joint_Neck_Roll",
        "revolute",
        (-0.045134, 0.00013407, -0.3851),
        (3.1415, 1.5708, 0.0),
        (0.0, 0.0, 1.0),
    ),
    SerialJointSpec(
        "Joint_Neck_Pitch",
        "revolute",
        (0.0, 0.0265, -0.0362),
        (-1.5708, 0.0, 0.0),
        (0.0, 0.0, -1.0),
    ),
    SerialJointSpec(
        "Joint_Neck_Yaw",
        "revolute",
        (0.0531, 0.0, -0.0265),
        (-1.5708, -8.1943e-05, 1.5708),
        (0.0, 0.0, -1.0),
    ),
)

AUTOLIFE_CAMERA_FIXED_JOINT: SerialJointSpec = SerialJointSpec(
    "Joint_Camera_Head_Forehead",
    "fixed",
    (0.0830747060494238, 0.00195680933216019, -0.105643949161787),
    (0.0, 1.18682389135591, 8.19235393347809e-05),
    (0.0, 0.0, 0.0),
)

AUTOLIFE_HEAD_FK_CHAIN: tuple[SerialJointSpec, ...] = (
    *AUTOLIFE_HEAD_FK_CHAIN_TO_HEAD_LINK,
    AUTOLIFE_CAMERA_FIXED_JOINT,
)

AUTOLIFE_T_HEAD_LINK_TO_OPTICAL: np.ndarray = freeze_array(
    forward_kinematics_serial_chain(
        (AUTOLIFE_CAMERA_FIXED_JOINT,),
        tip_transform=_T_CAM_LINK_FROM_OPTICAL,
    )
)


def _joint_group_deg_to_rad_map(
    joint_names: tuple[str, ...],
    values_deg: Any,
    name: str,
) -> dict[str, float]:
    if isinstance(values_deg, Mapping):
        missing = [j for j in joint_names if j not in values_deg]
        if missing:
            raise ValueError(f"{name} mapping missing required joint keys: {missing}.")
        deg_vals = [as_finite_float(values_deg[j], f"{name}[{j!r}]") for j in joint_names]
    else:
        arr = as_float_array(values_deg, (len(joint_names),), name)
        deg_vals = [float(x) for x in arr]
    return {j: math.radians(val) for j, val in zip(joint_names, deg_vals)}


def compute_autolife_head_link_pose(
    neck_deg: Any,
    *,
    leg_waist_deg: Any = (0.0, 0.0, 0.0, 0.0),
) -> np.ndarray:
    """纯解析计算 ``Link_Zero_Point -> Link_Neck_Yaw_to_Head`` 位姿（严禁裁剪颈部软限位）。"""
    return forward_kinematics_serial_chain(
        AUTOLIFE_HEAD_FK_CHAIN_TO_HEAD_LINK,
        {
            **_joint_group_deg_to_rad_map(AUTOLIFE_LEG_WAIST_JOINTS, leg_waist_deg, "leg_waist_deg"),
            **_joint_group_deg_to_rad_map(AUTOLIFE_NECK_JOINTS, neck_deg, "neck_deg"),
        },
    )


def compute_autolife_head_camera_pose(
    neck_deg: Any,
    *,
    leg_waist_deg: Any = (0.0, 0.0, 0.0, 0.0),
) -> np.ndarray:
    """纯解析计算 ``Link_Zero_Point -> C_robot`` 头摄光学系位姿（严禁裁剪颈部软限位，实机俯仰可达 -46.763°）。"""
    return compute_autolife_head_link_pose(neck_deg, leg_waist_deg=leg_waist_deg) @ AUTOLIFE_T_HEAD_LINK_TO_OPTICAL


def compute_autolife_body_joint_origin_pos(
    joint_name: str,
    *,
    leg_waist_deg: Any = (0.0, 0.0, 0.0, 0.0),
    neck_deg: Any = (0.0, 0.0, 0.0),
) -> np.ndarray:
    """纯解析计算头摄全身链任意关节原点在 ``Link_Zero_Point`` 下的三维位置（米）。"""
    return forward_kinematics_serial_chain(
        AUTOLIFE_HEAD_FK_CHAIN,
        {
            **_joint_group_deg_to_rad_map(AUTOLIFE_LEG_WAIST_JOINTS, leg_waist_deg, "leg_waist_deg"),
            **_joint_group_deg_to_rad_map(AUTOLIFE_NECK_JOINTS, neck_deg, "neck_deg"),
        },
        stop_at_joint_origin=joint_name,
    )[:3, 3].copy()


def _resolve_repo_root(repo_root: Path | str | None) -> Path:
    if repo_root is None:
        return _REPO_ROOT_DEFAULT
    if isinstance(repo_root, Path):
        return repo_root
    if isinstance(repo_root, str) and repo_root.strip():
        return Path(repo_root)
    raise ValueError(f"repo_root must be a non-empty Path, str, or None, got {repo_root!r}.")


def make_autolife_bimanual_ik_spec_kwargs(
    repo_root: Path | str | None = None,
) -> dict[str, Any]:
    """返回离线 ``robot_kinematics.Bimanual7DofArmSpec`` 的关键字参数字典（纯数据，零磁盘 I/O）。"""
    root = _resolve_repo_root(repo_root)
    return {
        "urdf_path": root / AUTOLIFE_URDF_REL_PATH,
        "base_link": DEFAULT_BASE_LINK,
        "wrist_links": dict(AUTOLIFE_WRIST_LINKS),
        "arm_joint_names": {side: tuple(names) for side, names in AUTOLIFE_ARM_JOINT_NAMES.items()},
        "neck_joint_names": AUTOLIFE_NECK_JOINTS,
        "default_neck_deg": DEFAULT_ERGONOMIC_NECK_DEG,
        "camera_link": DEFAULT_CAMERA_LINK,
        "R_camera_link_from_optical": AUTOLIFE_R_LINK_FROM_OPTICAL.copy(),
        "default_rest_deg": {side: tuple(vals) for side, vals in DEFAULT_MODEL_ARM_REST_DEG.items()},
    }


def make_autolife_gripper_geom_spec_kwargs(
    repo_root: Path | str | None = None,
) -> dict[str, Any]:
    """返回离线 ``robot_kinematics.ParallelGripperSpec`` 的关键字参数字典（纯数据，零磁盘 I/O）。"""
    root = _resolve_repo_root(repo_root)
    return {
        "urdf_path": root / AUTOLIFE_URDF_REL_PATH,
        "wrist_link_template": "Link_{Side}_Wrist_Lower_to_Gripper",
        "master_joint_template": "Joint_{Side}_Gripper",
        "left_finger_link_template": "Link_{Side}_Gripper_Left_Finger",
        "right_finger_link_template": "Link_{Side}_Gripper_Right_Finger",
        "mimic_multipliers": AUTOLIFE_GRIPPER_MIMICS,
        "R_wrist_from_tool": AUTOLIFE_R_ROBOT_FROM_E_STAR.copy(),
        "expected_sha256": dict(ONBOARD_310_SDK_SHA256),
    }


__all__ = [
    "AUTOLIFE_ARM_JOINT_NAMES",
    "AUTOLIFE_ARM_JOINT_SUFFIXES",
    "AUTOLIFE_CAMERA_FIXED_JOINT",
    "AUTOLIFE_CANONICAL_TRANSLATION_M",
    "AUTOLIFE_CONTROLLER_REL_PATH",
    "AUTOLIFE_GRIPPER_COMMAND_DEG",
    "AUTOLIFE_GRIPPER_MAX_OPEN_M",
    "AUTOLIFE_GRIPPER_MIMICS",
    "AUTOLIFE_GRIPPER_MODEL_GAP_MPS",
    "AUTOLIFE_GRIPPER_PEAK_REACH_GAP_M",
    "AUTOLIFE_HEAD_FK_CHAIN",
    "AUTOLIFE_HEAD_FK_CHAIN_TO_HEAD_LINK",
    "AUTOLIFE_INIT_POSE_JSON_REL_PATH",
    "AUTOLIFE_LEG_WAIST_JOINTS",
    "AUTOLIFE_NECK_JOINTS",
    "AUTOLIFE_PAD_HALF_HEIGHT_M",
    "AUTOLIFE_PAD_HALF_LENGTH_M",
    "AUTOLIFE_R_LINK_FROM_OPTICAL",
    "AUTOLIFE_R_ROBOT_FROM_E_STAR",
    "AUTOLIFE_T_HEAD_LINK_TO_OPTICAL",
    "AUTOLIFE_URDF_REL_PATH",
    "AUTOLIFE_WRIST_LINKS",
    "DEFAULT_BASE_LINK",
    "DEFAULT_CAMERA_LINK",
    "DEFAULT_ERGONOMIC_NECK_DEG",
    "DEFAULT_HEAD_LINK",
    "DEFAULT_MIN_BIMANUAL_TIP_SEP_M",
    "DEFAULT_MODEL_ARM_REST_DEG",
    "DEFAULT_NODE_ID",
    "DEFAULT_SAFE_WS_MAX_M",
    "DEFAULT_SAFE_WS_MIN_M",
    "FACTORY_EEF_MAX_STEP_M",
    "FACTORY_EEF_WS_MAX_M",
    "FACTORY_EEF_WS_MIN_M",
    "ONBOARD_310_SDK_SHA256",
    "apply_canonical_delta_rotation",
    "apply_canonical_delta_to_autolife_wrist",
    "autolife_dynamic_e_transform",
    "autolife_gripper_command_window",
    "autolife_rot_to_canonical",
    "autolife_wrist_to_canonical",
    "canonical_rot_to_autolife",
    "canonical_to_autolife_wrist",
    "compute_autolife_body_joint_origin_pos",
    "compute_autolife_head_camera_pose",
    "compute_autolife_head_link_pose",
    "get_autolife_T_robot_from_e_star",
    "get_autolife_canonical_rotation",
    "make_autolife_bimanual_ik_spec_kwargs",
    "make_autolife_gripper_geom_spec_kwargs",
]
