"""AutoLife 310 标定刚体连接常量与纯解析头摄全身链 FK（纯 NumPy，随 310 机载同步）。

物理真源：
- Stage 2.1：``R_{robot <- E*} = Rx(+90°)``；
- Stage 2.2/2.3：规范指尖 ``E*`` 在 ``Link_{Left,Right}_Wrist_Lower_to_Gripper`` 下的标定平移；
- Stage 4：前额相机 OpenCV 光学系 ``C_robot``（+X 右 / +Y 下 / +Z 前）与 ``robot_v2_2.urdf`` 精确解析 FK。
"""

from __future__ import annotations

import math
from typing import Any, Literal

import numpy as np

from se3_math.axis_angle import axis_angle_to_rotmat
from se3_math.euler_rpy import rpy_to_rotmat
from se3_math.se3_transform import make_se3, make_validated_se3
from se3_math.validators import as_float_array


def _frozen(arr: np.ndarray) -> np.ndarray:
    arr.setflags(write=False)
    return arr


# --- AutoLife 臂侧与夹爪规范参考点（Stage 2.3） --------------------------------------
ArmSide = Literal["left", "right"]
GripperRef = Literal["pad_bbox_center", "pad_area_centroid", "distal_tip"]
VALID_GRIPPER_REFS: tuple[GripperRef, ...] = ("pad_bbox_center", "pad_area_centroid", "distal_tip")


def validate_side(side: str) -> ArmSide:
    """校验左右臂标识，仅允许 ``'left'`` 或 ``'right'``。"""
    if side not in ("left", "right"):
        raise ValueError(f"Unsupported arm side {side!r}; expected 'left' or 'right'.")
    return side  # type: ignore[return-value]


def validate_gripper_ref(reference: str) -> GripperRef:
    """校验 AutoLife 夹爪规范参考点名称。"""
    if reference not in VALID_GRIPPER_REFS:
        raise ValueError(f"Unsupported reference {reference!r}; expected one of {VALID_GRIPPER_REFS}.")
    return reference  # type: ignore[return-value]

# --- Stage 2.1 / 2.2 / 2.3：规范指尖系 E* ------------------------------------------
AUTOLIFE_R_ROBOT_FROM_E_STAR: np.ndarray = _frozen(
    np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]], dtype=np.float64)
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


def get_autolife_T_robot_from_e_star(
    side: str,
    *,
    reference: str = "pad_bbox_center",
    t_override_m: Any | None = None,
) -> np.ndarray:
    """标定后的严格 4x4 ``T_{robot <- E*}``（支持可选 ``t_override_m`` 覆盖平移）。"""
    if side not in AUTOLIFE_CANONICAL_TRANSLATION_M:
        raise ValueError(f"Unsupported arm side {side!r}; expected 'left' or 'right'.")
    if reference not in VALID_GRIPPER_REFS:
        raise ValueError(f"Unsupported gripper reference {reference!r}; expected {VALID_GRIPPER_REFS}.")
    if t_override_m is not None:
        t_vec = as_float_array(t_override_m, (3,), "t_override_m")
    else:
        t_vec = np.asarray(AUTOLIFE_CANONICAL_TRANSLATION_M[side][reference], dtype=np.float64)
    return make_validated_se3(AUTOLIFE_R_ROBOT_FROM_E_STAR, t_vec)


# --- Stage 4：前额相机光学系 ------------------------------------------------------
# R_{Link_Camera_Head_Forehead <- C_robot_optical} = Rz(+90°)
AUTOLIFE_R_LINK_FROM_OPTICAL: np.ndarray = _frozen(
    np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
)

# robot_v2_2.urdf：Link_Zero_Point → Link_Camera_Head_Forehead
# (joint_name, joint_type, origin_xyz_m, origin_rpy_rad, axis)
AUTOLIFE_HEAD_FK_CHAIN: tuple[tuple[str, str, tuple[float, ...], tuple[float, ...], tuple[float, ...]], ...] = (
    ("Joint_Ground_Vehicle_Base", "fixed", (0.0, -0.06845, 0.2863), (0.0, -1.5708, 1.5708), (0.0, 0.0, 0.0)),
    ("Joint_Ankle", "revolute", (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), (0.0, 0.0, -1.0)),
    ("Joint_Knee", "revolute", (0.3495, 0.0, 0.0), (0.0, 0.0, 0.0), (0.0, 0.0, 1.0)),
    ("Joint_Waist_Pitch", "revolute", (0.3705, 0.0, -0.0006), (0.0, 0.0, 0.0), (0.0, 0.0, -1.0)),
    ("Joint_Waist_Yaw", "revolute", (0.06793, 0.0, -0.0685), (1.5708, 0.0, -1.5708), (0.0, 0.0, -1.0)),
    ("Joint_Neck_Roll", "revolute", (-0.045134, 0.00013407, -0.3851), (3.1415, 1.5708, 0.0), (0.0, 0.0, 1.0)),
    ("Joint_Neck_Pitch", "revolute", (0.0, 0.0265, -0.0362), (-1.5708, 0.0, 0.0), (0.0, 0.0, -1.0)),
    ("Joint_Neck_Yaw", "revolute", (0.0531, 0.0, -0.0265), (-1.5708, -8.1943e-05, 1.5708), (0.0, 0.0, -1.0)),
    (
        "Joint_Camera_Head_Forehead",
        "fixed",
        (0.0830747060494238, 0.00195680933216019, -0.105643949161787),
        (0.0, 1.18682389135591, 8.19235393347809e-05),
        (0.0, 0.0, 0.0),
    ),
)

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

# Link_Neck_Yaw_to_Head（ROS /eef_pose 的 head_pose）→ OpenCV 光学系 C_robot 的固定变换
_HEAD_CAM_JOINT = AUTOLIFE_HEAD_FK_CHAIN[-1]
AUTOLIFE_T_HEAD_LINK_TO_OPTICAL: np.ndarray = _frozen(
    make_se3(rpy_to_rotmat(*_HEAD_CAM_JOINT[3]), _HEAD_CAM_JOINT[2])
    @ make_se3(AUTOLIFE_R_LINK_FROM_OPTICAL, (0.0, 0.0, 0.0))
)


def compute_autolife_head_camera_pose(
    neck_deg: Any,
    *,
    leg_waist_deg: Any = (0.0, 0.0, 0.0, 0.0),
) -> np.ndarray:
    """纯解析全身链 FK 计算 ``T_{B <- C_robot}``（严禁裁剪颈角软限位，实机俯仰可达 -46.763°）。"""
    nk = as_float_array(neck_deg, (3,), "neck_deg")
    lw = as_float_array(leg_waist_deg, (4,), "leg_waist_deg")
    q_rad = {
        jname: math.radians(float(val))
        for jname, val in zip(AUTOLIFE_LEG_WAIST_JOINTS + AUTOLIFE_NECK_JOINTS, (*lw, *nk))
    }
    T = np.eye(4, dtype=np.float64)
    for jname, jtype, xyz, rpy, axis in AUTOLIFE_HEAD_FK_CHAIN:
        T = T @ make_se3(rpy_to_rotmat(*rpy), xyz)
        if jtype == "revolute":
            T = T @ make_se3(axis_angle_to_rotmat(axis, q_rad[jname]), (0.0, 0.0, 0.0))
    return T @ make_se3(AUTOLIFE_R_LINK_FROM_OPTICAL, (0.0, 0.0, 0.0))


compute_autolife_head_camera_pose_analytic = compute_autolife_head_camera_pose


__all__ = [
    "AUTOLIFE_CANONICAL_TRANSLATION_M",
    "AUTOLIFE_HEAD_FK_CHAIN",
    "AUTOLIFE_LEG_WAIST_JOINTS",
    "AUTOLIFE_NECK_JOINTS",
    "AUTOLIFE_R_LINK_FROM_OPTICAL",
    "AUTOLIFE_R_ROBOT_FROM_E_STAR",
    "AUTOLIFE_T_HEAD_LINK_TO_OPTICAL",
    "ArmSide",
    "GripperRef",
    "VALID_GRIPPER_REFS",
    "compute_autolife_head_camera_pose",
    "compute_autolife_head_camera_pose_analytic",
    "get_autolife_T_robot_from_e_star",
    "validate_gripper_ref",
    "validate_side",
]
