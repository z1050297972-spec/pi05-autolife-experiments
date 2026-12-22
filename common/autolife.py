"""AutoLife 310 机器人常量与头摄正运动学（纯 numpy，随 310 机载同步）。

- Stage 2.1：``R_{robot <- E*} = Rx(+90°)``；
- Stage 2.2/2.3：规范指尖 ``E*`` 在 ``Link_{Left,Right}_Wrist_Lower_to_Gripper`` 下的平移
  （由 ``stage_2/se3_alignment.py`` 用 URDF + 实机 SHA-256 一致 STL 实时重算并 < 1e-9 m 比对）；
- Stage 4：前额相机 OpenCV 光学系 ``C_robot``（+X 右 / +Y 下 / +Z 前）与 ``robot_v2_2.urdf`` 精确 FK。
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from common.contract import VALID_GRIPPER_REFS
from common.geometry import axis_angle_to_rotmat, make_se3, rpy_to_rotmat


def _frozen(arr: np.ndarray) -> np.ndarray:
    arr.setflags(write=False)
    return arr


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


def get_autolife_T_robot_from_e_star(side: str, *, reference: str = "pad_bbox_center") -> np.ndarray:
    """标定后的 4x4 ``T_{robot <- E*}``（与 Stage 2.3 一致）。"""
    if side not in AUTOLIFE_CANONICAL_TRANSLATION_M:
        raise ValueError(f"Unsupported arm side {side!r}; expected 'left' or 'right'.")
    if reference not in VALID_GRIPPER_REFS:
        raise ValueError(f"Unsupported gripper reference {reference!r}; expected {VALID_GRIPPER_REFS}.")
    return make_se3(AUTOLIFE_R_ROBOT_FROM_E_STAR, AUTOLIFE_CANONICAL_TRANSLATION_M[side][reference])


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
_LEG_WAIST_JOINTS = ("Joint_Ankle", "Joint_Knee", "Joint_Waist_Pitch", "Joint_Waist_Yaw")
_NECK_JOINTS = ("Joint_Neck_Roll", "Joint_Neck_Pitch", "Joint_Neck_Yaw")

# Link_Neck_Yaw_to_Head（ROS /eef_pose 的 head_pose）→ OpenCV 光学系 C_robot 的固定变换
_HEAD_CAM_JOINT = AUTOLIFE_HEAD_FK_CHAIN[-1]
AUTOLIFE_T_HEAD_LINK_TO_OPTICAL: np.ndarray = _frozen(
    make_se3(rpy_to_rotmat(*_HEAD_CAM_JOINT[3]), _HEAD_CAM_JOINT[2]) @ make_se3(AUTOLIFE_R_LINK_FROM_OPTICAL, (0.0, 0.0, 0.0))
)


def compute_autolife_head_camera_pose(neck_deg: Any, *, leg_waist_deg: Any = (0.0, 0.0, 0.0, 0.0)) -> np.ndarray:
    """``T_{B <- C_robot}``：按 URDF 精确 FK（不按软限位截断颈角，实机俯仰可达 -46.763°）。"""
    nk = np.asarray(neck_deg, dtype=np.float64).reshape(3)
    lw = np.asarray(leg_waist_deg, dtype=np.float64).reshape(4)
    if not (np.all(np.isfinite(nk)) and np.all(np.isfinite(lw))):
        raise ValueError("Non-finite neck_deg or leg_waist_deg in head camera FK.")
    q_rad = {j: math.radians(float(v)) for j, v in zip(_LEG_WAIST_JOINTS + _NECK_JOINTS, (*lw, *nk))}
    T = np.eye(4, dtype=np.float64)
    for jname, jtype, xyz, rpy, axis in AUTOLIFE_HEAD_FK_CHAIN:
        T = T @ make_se3(rpy_to_rotmat(*rpy), xyz)
        if jtype == "revolute":
            T = T @ make_se3(axis_angle_to_rotmat(axis, q_rad[jname]), (0.0, 0.0, 0.0))
    return T @ make_se3(AUTOLIFE_R_LINK_FROM_OPTICAL, (0.0, 0.0, 0.0))
