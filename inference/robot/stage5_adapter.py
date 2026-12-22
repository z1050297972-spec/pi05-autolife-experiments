"""Adapter layer bridging ``inference/client.py`` to Stage 5 Contract C1.

Behavior:
- Automatically detects and imports the real ``stage_5`` package from
  ``/home/shawn/Desktop/pi0.5微调实验记录/stage_5`` whenever available.
- During parallel development (before F1 freezes ``stage_5``), provides a
  strictly C1-compatible fallback stub ONLY for dry-run / mock self-testing,
  refusing any real-robot non-dry-run motion without real ``stage_5``.
- Provides pure-numpy ``observation_to_state_vector`` implementing the canonical
  20D dual-arm state encoding (``xyz + col-major rot6d + gripper_01`` per arm).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import inspect
import logging
import math
from pathlib import Path
import sys
import threading
import time
from typing import Any, Callable, Literal

import numpy as np

_LOGGER = logging.getLogger("inference.stage5_adapter")

_EXPERIMENT_ROOT = Path(__file__).resolve().parents[2]

VALID_STATE_FORMATS: tuple[str, ...] = (
    "eef20d",
    "eef16d",
    "zeros32",
    "canonical_c_e_star_20d",
    "canonical_inter_hand_e_star_20d",
)
CANONICAL_STATE_FORMATS: tuple[str, ...] = (
    "canonical_c_e_star_20d",
    "canonical_inter_hand_e_star_20d",
)
VALID_GRIPPER_REFS: tuple[str, ...] = (
    "pad_bbox_center",
    "pad_area_centroid",
    "distal_tip",
)
VALID_PRE_POSES: tuple[str, ...] = (
    "none",
    "umi_ego_ready",
)

# Bimanual canonical_e_star_20d wrist-flange workspace lower bound:
# AutoLife fingertips E* sit +22.91 cm forward of Link_{Left,Right}_Wrist_Lower_to_Gripper,
# so during mid-air handover (fingertips at X_B >= 0.29 m) the wrist flange retracts into
# X_B in [0.07, 0.15] m. Lowering ws_min_x from 0.15 m to 0.06 m stays strictly inside
# FACTORY_EEF_WS_MIN_M = (0.05, -0.75, 0.25) while avoiding artificial X=0.15 m wall clamping.
CANONICAL_BIMANUAL_WS_MIN_M: tuple[float, float, float] = (0.06, -0.60, 0.45)

STATE_20D_DIM_NAMES: tuple[str, ...] = (
    "Lx", "Ly", "Lz", "Lr0", "Lr1", "Lr2", "Lr3", "Lr4", "Lr5", "Lg",
    "Rx", "Ry", "Rz", "Rr0", "Rr1", "Rr2", "Rr3", "Rr4", "Rr5", "Rg",
)

# Verified authentic episode-start canonical_c_e_star_20d ready pose (from 48-ep merged dataset):
# - Both grippers fully open (1.0, 1.0);
# - 12.2 cm clear above/outside the milk-bottle tabletop pick zone;
# - All 18 pose dimensions inside [-0.86, +0.67] of 48-ep [q01, q99] (0 OOD dims);
# - Mapped AutoLife 310 wrist flanges [0.2586, +0.2793, 1.1258] & [0.1789, -0.2346, 1.0998] m
#   with < 0.02 mm 7-DOF URDF IK error.
DEFAULT_UMI_EGO_READY_STATE_20D: np.ndarray = np.array(
    [
        -0.224100, 0.026600, 0.505700,
        0.252828, -0.473525, 0.843713, -0.937950, -0.333876, 0.093683,
        1.000000,
        0.203850, 0.077891, 0.520000,
        -0.138526, -0.492992, 0.858935, -0.963107, -0.135000, -0.232811,
        1.000000,
    ],
    dtype=np.float32,
)
DEFAULT_UMI_EGO_READY_STATE_20D.setflags(write=False)

# ---------------------------------------------------------------------------
# Stage 2.1 / 2.2 / 2.3 & Stage 4 verified AutoLife 310 pure-numpy constants
# (zero torch / lerobot / scipy / URDF-file dependency on AutoLife 310 robot)
# ---------------------------------------------------------------------------

# Stage 2.1: R_{robot <- E*} = Rx(+90 deg)
AUTOLIFE_R_ROBOT_FROM_E_STAR: np.ndarray = np.array(
    [
        [1.0, 0.0, 0.0],
        [0.0, 0.0, -1.0],
        [0.0, 1.0, 0.0],
    ],
    dtype=np.float64,
)
AUTOLIFE_R_ROBOT_FROM_E_STAR.setflags(write=False)

# Stage 2.2 / 2.3: t_{robot <- E*} in Link_{Left,Right}_Wrist_Lower_to_Gripper (meters)
AUTOLIFE_CANONICAL_TRANSLATION_M: dict[str, dict[str, tuple[float, float, float]]] = {
    "left": {
        "pad_bbox_center": (
            0.22907424175898206,
            -0.00015571863955842532,
            -0.030346590809375563,
        ),
        "pad_area_centroid": (
            0.2269606598535814,
            -0.00016311606529709286,
            -0.030346619606097233,
        ),
        "distal_tip": (
            0.24157912753873617,
            -0.00015571863955842532,
            -0.0303464163866801,
        ),
    },
    "right": {
        "pad_bbox_center": (
            0.22907953667163328,
            3.4392409222535475e-07,
            -0.030349602039538143,
        ),
        "pad_area_centroid": (
            0.2269621659939862,
            3.8777724394155214e-07,
            -0.03034960949103057,
        ),
        "distal_tip": (
            0.2415795779260545,
            3.4392409222535475e-07,
            -0.030349556124463405,
        ),
    },
}

# Stage 4: R_{Link_Camera_Head_Forehead <- C_robot_optical} = Rz(+90 deg)
# OpenCV optical frame C_robot: +X Right, +Y Down, +Z Forward
AUTOLIFE_R_LINK_FROM_OPTICAL: np.ndarray = np.array(
    [
        [0.0, -1.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0],
    ],
    dtype=np.float64,
)
AUTOLIFE_R_LINK_FROM_OPTICAL.setflags(write=False)

# Exact AutoLife robot_v2_2.urdf kinematic chain: Link_Zero_Point -> Link_Camera_Head_Forehead
# Each tuple: (joint_name, joint_type, origin_xyz_m, origin_rpy_rad, axis)
_AUTOLIFE_HEAD_FK_CHAIN: tuple[
    tuple[str, str, tuple[float, float, float], tuple[float, float, float], tuple[float, float, float]],
    ...,
] = (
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

_WARNED_MISSING_LEG_WAIST: bool = False


def _rpy_to_rotmat(roll: float, pitch: float, yaw: float) -> np.ndarray:
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    return np.array(
        [
            [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
            [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
            [-sp, cp * sr, cp * cr],
        ],
        dtype=np.float64,
    )


def _axis_angle_to_rotmat(axis: tuple[float, float, float], angle_rad: float) -> np.ndarray:
    ax = np.asarray(axis, dtype=np.float64)
    n = float(np.linalg.norm(ax))
    if n < 1e-12 or abs(angle_rad) < 1e-15:
        return np.eye(3, dtype=np.float64)
    ux, uy, uz = (ax / n).tolist()
    c, s = math.cos(angle_rad), math.sin(angle_rad)
    t = 1.0 - c
    return np.array(
        [
            [t * ux * ux + c, t * ux * uy - s * uz, t * ux * uz + s * uy],
            [t * ux * uy + s * uz, t * uy * uy + c, t * uy * uz - s * ux],
            [t * ux * uz - s * uy, t * uy * uz + s * ux, t * uz * uz + c],
        ],
        dtype=np.float64,
    )


def _make_se3(rotmat: np.ndarray, pos: Any) -> np.ndarray:
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = np.asarray(rotmat, dtype=np.float64).reshape(3, 3)
    T[:3, 3] = np.asarray(pos, dtype=np.float64).reshape(3)
    return T


def _invert_se3(T: np.ndarray) -> np.ndarray:
    Tm = np.asarray(T, dtype=np.float64).reshape(4, 4)
    Rt = Tm[:3, :3].T
    out = np.eye(4, dtype=np.float64)
    out[:3, :3] = Rt
    out[:3, 3] = -(Rt @ Tm[:3, 3])
    return out


# Fixed 4x4 transform from Link_Neck_Yaw_to_Head (ROS /eef_pose head_pose) -> OpenCV optical C_robot
_HEAD_CAM_JOINT = _AUTOLIFE_HEAD_FK_CHAIN[-1]
AUTOLIFE_T_HEAD_LINK_TO_OPTICAL: np.ndarray = _make_se3(
    _rpy_to_rotmat(*_HEAD_CAM_JOINT[3]), _HEAD_CAM_JOINT[2]
) @ _make_se3(AUTOLIFE_R_LINK_FROM_OPTICAL, (0.0, 0.0, 0.0))
AUTOLIFE_T_HEAD_LINK_TO_OPTICAL.setflags(write=False)


def get_autolife_T_robot_from_e_star(
    side: str,
    *,
    reference: str = "pad_bbox_center",
) -> np.ndarray:
    """Return calibrated 4x4 ``T_{robot <- E*}`` matching Stage 2.3 (pure numpy)."""
    if side not in AUTOLIFE_CANONICAL_TRANSLATION_M:
        raise ValueError(f"Unsupported arm side {side!r}; expected 'left' or 'right'.")
    if reference not in VALID_GRIPPER_REFS:
        raise ValueError(f"Unsupported gripper reference {reference!r}; expected {VALID_GRIPPER_REFS}.")
    return _make_se3(AUTOLIFE_R_ROBOT_FROM_E_STAR, AUTOLIFE_CANONICAL_TRANSLATION_M[side][reference])


def compute_autolife_head_camera_pose(
    neck_deg: Any,
    *,
    leg_waist_deg: Any = (0.0, 0.0, 0.0, 0.0),
) -> np.ndarray:
    """Pure-numpy exact AutoLife ``robot_v2_2.urdf`` FK for ``T_{B <- C_robot}`` (OpenCV optical).

    Never clips neck angles against URDF soft limits (real robot pitch reaches -46.763 deg).
    """
    nk = np.asarray(neck_deg, dtype=np.float64).reshape(3)
    lw = np.asarray(leg_waist_deg, dtype=np.float64).reshape(4)
    if not (np.all(np.isfinite(nk)) and np.all(np.isfinite(lw))):
        raise ValueError("Non-finite neck_deg or leg_waist_deg in head camera FK.")

    q_rad = {
        "Joint_Ankle": math.radians(float(lw[0])),
        "Joint_Knee": math.radians(float(lw[1])),
        "Joint_Waist_Pitch": math.radians(float(lw[2])),
        "Joint_Waist_Yaw": math.radians(float(lw[3])),
        "Joint_Neck_Roll": math.radians(float(nk[0])),
        "Joint_Neck_Pitch": math.radians(float(nk[1])),
        "Joint_Neck_Yaw": math.radians(float(nk[2])),
    }
    T = np.eye(4, dtype=np.float64)
    for jname, jtype, xyz, rpy, axis in _AUTOLIFE_HEAD_FK_CHAIN:
        T = T @ _make_se3(_rpy_to_rotmat(*rpy), xyz)
        if jtype == "revolute":
            T = T @ _make_se3(_axis_angle_to_rotmat(axis, q_rad[jname]), (0.0, 0.0, 0.0))
    return T @ _make_se3(AUTOLIFE_R_LINK_FROM_OPTICAL, (0.0, 0.0, 0.0))


def resolve_head_camera_pose_from_obs(
    obs: Any,
    *,
    T_B_C_robot: Any | None = None,
    neck_deg_fallback: Any | None = None,
    leg_waist_deg_fallback: Any | None = None,
    require_full_head_pose: bool = False,
) -> np.ndarray:
    """Resolve ``T_{B <- C_robot}`` from live ``RobotObservation`` with strict priority:

    1. Explicit ``T_B_C_robot`` 4x4 matrix if passed;
    2. Live ``obs.head_pos`` + ``obs.head_quat_xyzw`` (from ROS 2 ``/eef_pose`` ``head_pose``)
       right-multiplied by constant ``AUTOLIFE_T_HEAD_LINK_TO_OPTICAL`` (0.069 mm exact,
       automatically includes live ankle/knee/waist/neck!);
    3. Exact URDF FK via ``obs.neck_deg`` (or ``neck_deg_fallback``) + ``obs.leg_waist_deg``
       (or ``leg_waist_deg_fallback``, else zero with one-time warning — or ValueError if
       ``require_full_head_pose=True`` in live modes).
    """
    global _WARNED_MISSING_LEG_WAIST

    if T_B_C_robot is not None:
        arr = np.asarray(T_B_C_robot, dtype=np.float64).reshape(4, 4)
        if not np.all(np.isfinite(arr)):
            raise ValueError("Explicit T_B_C_robot contains non-finite values.")
        return arr.copy()

    head_pos = getattr(obs, "head_pos", None)
    head_quat = getattr(obs, "head_quat_xyzw", None)
    if head_pos is not None and head_quat is not None:
        T_B_head = _make_se3(quat_xyzw_to_rotmat(head_quat), head_pos)
        return T_B_head @ AUTOLIFE_T_HEAD_LINK_TO_OPTICAL

    obs_neck = getattr(obs, "neck_deg", None)
    neck_use = obs_neck if obs_neck is not None else neck_deg_fallback
    if neck_use is None:
        raise ValueError(
            "canonical_c_e_star_20d requires live obs.head_pos/head_quat_xyzw, obs.neck_deg, "
            "explicit T_B_C_robot, or --neck-deg-fallback."
        )

    obs_lw = getattr(obs, "leg_waist_deg", None)
    lw_use = obs_lw if obs_lw is not None else leg_waist_deg_fallback
    if lw_use is None:
        if require_full_head_pose:
            raise ValueError(
                "Calibrated live canonical_c_e_star_20d requires live obs.head_pos/head_quat_xyzw "
                "or obs.leg_waist_deg (or --leg-waist-deg-fallback); refusing silent zero-waist crouch bias (~93 mm)."
            )
        if not _WARNED_MISSING_LEG_WAIST:
            _LOGGER.warning(
                "RobotObservation has neither live head_pose nor leg_waist_deg; "
                "falling back to leg_waist_deg=(0,0,0,0) for forehead camera FK. "
                "If the robot is crouching, sync stage_5/ros2_bridge.py or pass --leg-waist-deg-fallback."
            )
            _WARNED_MISSING_LEG_WAIST = True
        lw_use = (0.0, 0.0, 0.0, 0.0)
    return compute_autolife_head_camera_pose(neck_use, leg_waist_deg=lw_use)


def quat_xyzw_to_rotmat(quat_xyzw: np.ndarray) -> np.ndarray:
    """Convert a quaternion ``[qx, qy, qz, qw]`` to a 3x3 proper rotation matrix."""
    q = np.asarray(quat_xyzw, dtype=np.float64).reshape(4)
    norm = float(np.linalg.norm(q))
    if not np.isfinite(norm) or norm < 1e-12:
        raise ValueError(f"Invalid zero/non-finite quaternion: {quat_xyzw!r}")
    x, y, z, w = q / norm
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def rotmat_to_rot6d_colmajor(rotmat: np.ndarray) -> np.ndarray:
    """Flatten the first two columns of a 3x3 rotation matrix in column-major order."""
    R = np.asarray(rotmat, dtype=np.float64).reshape(3, 3)
    return np.concatenate([R[:, 0], R[:, 1]]).astype(np.float32)


def rot6d_colmajor_to_rotmat(rot6d: Any) -> np.ndarray:
    """Orthonormalize column-major ``[r00, r10, r20, r01, r11, r21]`` into a 3x3 SO(3) matrix."""
    v = np.asarray(rot6d, dtype=np.float64).reshape(6)
    if not np.all(np.isfinite(v)):
        raise ValueError("rot6d contains non-finite values.")
    a1, a2 = v[0:3], v[3:6]
    n1 = float(np.linalg.norm(a1))
    n2_raw = float(np.linalg.norm(a2))
    if n1 < 1e-8 or n2_raw < 1e-8:
        raise ValueError("rot6d column has near-zero norm.")
    b1 = a1 / n1
    u2 = a2 - float(np.dot(b1, a2)) * b1
    n2 = float(np.linalg.norm(u2))
    if n2 < 1e-6 * n2_raw:
        raise ValueError("rot6d columns are collinear.")
    b2 = u2 / n2
    return np.column_stack((b1, b2, np.cross(b1, b2))).astype(np.float64)


def rotmat_to_quat_xyzw(rotmat: Any) -> np.ndarray:
    """Convert a 3x3 rotation matrix to a normalized quaternion ``[qx, qy, qz, qw]``."""
    R = np.asarray(rotmat, dtype=np.float64).reshape(3, 3)
    if not np.all(np.isfinite(R)):
        raise ValueError("rotmat contains non-finite values.")
    tr = float(R[0, 0] + R[1, 1] + R[2, 2])
    if tr > 0.0:
        s = math.sqrt(tr + 1.0) * 2.0
        q = [R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1], 0.25 * s * s]
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2.0
        q = [0.25 * s * s, R[0, 1] + R[1, 0], R[0, 2] + R[2, 0], R[2, 1] - R[1, 2]]
    elif R[1, 1] > R[2, 2]:
        s = math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2.0
        q = [R[0, 1] + R[1, 0], 0.25 * s * s, R[1, 2] + R[2, 1], R[0, 2] - R[2, 0]]
    else:
        s = math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2.0
        q = [R[0, 2] + R[2, 0], R[1, 2] + R[2, 1], 0.25 * s * s, R[1, 0] - R[0, 1]]
    arr = np.asarray(q, dtype=np.float64) / s
    return arr / float(np.linalg.norm(arr))


def canonical_c_state_to_autolife_wrist_targets(
    obs: Any,
    target_state_20d: Any | None = None,
    *,
    reference: str = "pad_bbox_center",
    T_B_C_robot: Any | None = None,
    neck_deg_fallback: Any | None = None,
    leg_waist_deg_fallback: Any | None = None,
    require_full_head_pose: bool = False,
) -> tuple[dict[str, tuple[np.ndarray, np.ndarray]], dict[str, float]]:
    """Map a 20D ``canonical_c_e_star_20d`` state vector to AutoLife base-frame wrist & gripper targets.

    Computes ``T_{B <- wrist, side} = T_{B <- C_robot} @ T_{C <- E*, side} @ inv(T_{robot <- E*, side})``
    so that once the robot reaches these targets under its current forehead camera pose,
    ``observation_to_state_vector(obs_after, 'canonical_c_e_star_20d')`` matches ``target_state_20d``.
    """
    st = (
        DEFAULT_UMI_EGO_READY_STATE_20D
        if target_state_20d is None
        else np.asarray(target_state_20d, dtype=np.float64).reshape(-1)
    )
    if st.shape != (20,) or not np.all(np.isfinite(st)):
        raise ValueError(f"target_state_20d must be finite 20D vector, got shape={st.shape}")

    T_BC = resolve_head_camera_pose_from_obs(
        obs,
        T_B_C_robot=T_B_C_robot,
        neck_deg_fallback=neck_deg_fallback,
        leg_waist_deg_fallback=leg_waist_deg_fallback,
        require_full_head_pose=require_full_head_pose,
    )
    target_poses: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    target_grippers: dict[str, float] = {}
    for side, i0 in (("left", 0), ("right", 10)):
        T_CE = _make_se3(rot6d_colmajor_to_rotmat(st[i0 + 3 : i0 + 9]), st[i0 : i0 + 3])
        T_er = _invert_se3(get_autolife_T_robot_from_e_star(side, reference=reference))
        T_Bw = T_BC @ T_CE @ T_er
        target_poses[side] = (T_Bw[:3, 3].copy(), rotmat_to_quat_xyzw(T_Bw[:3, :3]))
        target_grippers[side] = float(np.clip(st[i0 + 9], 0.0, 1.0))
    return target_poses, target_grippers


def evaluate_state_distribution(
    state: Any,
    state_q01: Any,
    state_q99: Any,
    *,
    ood_norm_limit: float = 1.15,
) -> dict[str, Any]:
    """Check a policy ``observation.state`` vector against training ``[q01, q99]`` quantiles.

    In LeRobot ``PI05Policy`` QUANTILES normalization, ``[q01, q99]`` maps linearly to ``[-1, +1]``
    before clipping to ``[-1, +1]`` and 256-bin discretization. Any dimension with
    ``|norm| > ood_norm_limit`` saturates at the boundary bin and indicates an out-of-distribution
    starting posture (e.g. standby half-closed grippers ``0.48`` -> ``norm = -1.92``).
    """
    s = np.asarray(state, dtype=np.float64).reshape(-1)
    q01 = np.asarray(state_q01, dtype=np.float64).reshape(-1)
    q99 = np.asarray(state_q99, dtype=np.float64).reshape(-1)
    if s.shape != q01.shape or s.shape != q99.shape:
        raise ValueError(
            f"State/quantile shape mismatch: state={s.shape}, q01={q01.shape}, q99={q99.shape}"
        )
    limit = float(ood_norm_limit)
    if not math.isfinite(limit) or limit <= 0.0:
        raise ValueError(f"ood_norm_limit must be > 0, got {ood_norm_limit!r}")

    span = np.maximum(q99 - q01, 1e-6)
    norm = 2.0 * (s - q01) / span - 1.0
    names = STATE_20D_DIM_NAMES if s.shape[0] == 20 else tuple(f"d{i}" for i in range(s.shape[0]))
    ood_dims: list[dict[str, Any]] = []
    for idx in range(s.shape[0]):
        nv = float(norm[idx])
        if abs(nv) > limit:
            ood_dims.append(
                {
                    "index": idx,
                    "name": names[idx],
                    "value": round(float(s[idx]), 4),
                    "q01": round(float(q01[idx]), 4),
                    "q99": round(float(q99[idx]), 4),
                    "norm": round(nv, 3),
                }
            )
    return {
        "in_distribution": len(ood_dims) == 0,
        "ood_norm_limit": limit,
        "max_abs_norm": round(float(np.max(np.abs(norm))), 4) if norm.size > 0 else 0.0,
        "norm": [round(float(v), 4) for v in norm.tolist()],
        "ood_dims": ood_dims,
    }


def observation_to_state_vector(
    obs: Any,
    state_format: str = "eef20d",
    *,
    reference: str = "pad_bbox_center",
    T_B_C_robot: Any | None = None,
    neck_deg_fallback: Any | None = None,
    leg_waist_deg_fallback: Any | None = None,
    require_full_head_pose: bool = False,
) -> np.ndarray:
    """Encode a C1 ``RobotObservation`` into a finite 1D float32 policy state vector.

    Supported formats:
    - ``canonical_c_e_star_20d`` (Stage 4 ``umi_ego`` fine-tuned format): dual-arm canonical
      fingertip poses ``T_{C_robot <- E*}`` in forehead camera optical frame + gripper_01 (20D)
    - ``canonical_inter_hand_e_star_20d`` (Stage 4 pure ``umi`` ablation format): left = ``I_4``
      + ``g_L``, right = ``inv(T_{B <- E*_L}) @ T_{B <- E*_R}`` + ``g_R`` (20D)
    - ``eef20d`` (default, base-frame ``pi05_base`` test): ``[left_pos(3), left_rot6d_colmajor(6),
      left_gripper_01(1), right_pos(3), right_rot6d_colmajor(6), right_gripper_01(1)]`` (20D)
    - ``eef16d``: ``[left_pos(3), left_quat_xyzw(4), left_gripper_01(1),
      right_pos(3), right_quat_xyzw(4), right_gripper_01(1)]`` (16D)
    - ``zeros32``: 32D zero vector (for camera-only baseline testing on ``pi05_base``)
    """
    if state_format == "zeros32":
        return np.zeros((32,), dtype=np.float32)

    left_pos = np.asarray(obs.left_pos, dtype=np.float64).reshape(3)
    right_pos = np.asarray(obs.right_pos, dtype=np.float64).reshape(3)
    left_q = np.asarray(obs.left_quat_xyzw, dtype=np.float64).reshape(4)
    right_q = np.asarray(obs.right_quat_xyzw, dtype=np.float64).reshape(4)
    left_g = np.array([float(obs.left_gripper_01)], dtype=np.float32)
    right_g = np.array([float(obs.right_gripper_01)], dtype=np.float32)

    if state_format in CANONICAL_STATE_FORMATS:
        T_B_wl = _make_se3(quat_xyzw_to_rotmat(left_q), left_pos)
        T_B_wr = _make_se3(quat_xyzw_to_rotmat(right_q), right_pos)
        T_B_El = T_B_wl @ get_autolife_T_robot_from_e_star("left", reference=reference)
        T_B_Er = T_B_wr @ get_autolife_T_robot_from_e_star("right", reference=reference)
        if state_format == "canonical_c_e_star_20d":
            T_BC = resolve_head_camera_pose_from_obs(
                obs,
                T_B_C_robot=T_B_C_robot,
                neck_deg_fallback=neck_deg_fallback,
                leg_waist_deg_fallback=leg_waist_deg_fallback,
                require_full_head_pose=require_full_head_pose,
            )
            inv_T_BC = _invert_se3(T_BC)
            T_state_l = inv_T_BC @ T_B_El
            T_state_r = inv_T_BC @ T_B_Er
        else:
            T_state_l = np.eye(4, dtype=np.float64)
            T_state_r = _invert_se3(T_B_El) @ T_B_Er

        vec = np.concatenate(
            [
                T_state_l[:3, 3].astype(np.float32),
                rotmat_to_rot6d_colmajor(T_state_l[:3, :3]),
                left_g,
                T_state_r[:3, 3].astype(np.float32),
                rotmat_to_rot6d_colmajor(T_state_r[:3, :3]),
                right_g,
            ]
        )
        return np.ascontiguousarray(vec, dtype=np.float32)

    if state_format == "eef20d":
        left_r6 = rotmat_to_rot6d_colmajor(quat_xyzw_to_rotmat(left_q))
        right_r6 = rotmat_to_rot6d_colmajor(quat_xyzw_to_rotmat(right_q))
        vec = np.concatenate(
            [
                left_pos.astype(np.float32),
                left_r6,
                left_g,
                right_pos.astype(np.float32),
                right_r6,
                right_g,
            ]
        )
        return np.ascontiguousarray(vec, dtype=np.float32)

    if state_format == "eef16d":
        vec = np.concatenate(
            [
                left_pos.astype(np.float32),
                left_q.astype(np.float32),
                left_g,
                right_pos.astype(np.float32),
                right_q.astype(np.float32),
                right_g,
            ]
        )
        return np.ascontiguousarray(vec, dtype=np.float32)

    raise ValueError(f"Unsupported state_format: {state_format!r}")


# ---------------------------------------------------------------------------
# Fallback C1 stub (used ONLY before F1 freezes stage_5, never for real motion)
# ---------------------------------------------------------------------------


class _FallbackExecutionMode(str, Enum):
    DRY_RUN = "dry_run"
    STEP_CONFIRM = "step_confirm"
    CLOSED_LOOP_SAFE = "closed_loop_safe"


@dataclass
class _FallbackRobotObservation:
    ts_ns: int
    left_pos: np.ndarray
    left_quat_xyzw: np.ndarray
    right_pos: np.ndarray
    right_quat_xyzw: np.ndarray
    left_gripper_01: float
    right_gripper_01: float
    neck_deg: np.ndarray | None = None


@dataclass
class _FallbackSafetyConfig:
    mode: _FallbackExecutionMode = _FallbackExecutionMode.DRY_RUN
    active_arms: tuple[str, ...] = ("right",)
    max_step_m: float = 0.015
    max_rot_deg: float = 5.0
    max_gripper_step_01: float = 0.15
    ws_min_m: tuple[float, float, float] = (0.15, -0.60, 0.45)
    ws_max_m: tuple[float, float, float] = (0.70, 0.60, 1.30)
    command_timeout_s: float = 1.0


@dataclass
class _FallbackActionChunkInput:
    frame_seq: int
    anchor_obs: _FallbackRobotObservation
    raw_chunk: np.ndarray
    action_semantics: Literal["base_uncalibrated_test", "delta_eef_7d", "canonical_e_star_20d"]
    test_scale_m: float = 0.01


@dataclass
class _FallbackSafeStepResult:
    step_index: int
    accepted: bool
    clipped: bool
    sent: bool
    reason: str = "ok"
    target_right_pos: list[float] | None = None
    delta_norm_m: float = 0.0


@dataclass
class _FallbackChunkExecutionReport:
    frame_seq: int
    mode: str
    executed_steps: int
    clipped_steps: int
    rejected_steps: int
    estopped: bool
    stop_reason: str | None = None
    step_results: list[_FallbackSafeStepResult] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "frame_seq": self.frame_seq,
            "mode": self.mode,
            "executed_steps": self.executed_steps,
            "clipped_steps": self.clipped_steps,
            "rejected_steps": self.rejected_steps,
            "estopped": self.estopped,
            "stop_reason": self.stop_reason,
            "step_results": [
                {
                    "step_index": s.step_index,
                    "accepted": s.accepted,
                    "clipped": s.clipped,
                    "sent": s.sent,
                    "reason": s.reason,
                    "delta_norm_m": round(s.delta_norm_m, 6),
                }
                for s in self.step_results
            ],
        }


class _FallbackSafeMotionExecutor:
    """In-memory C1 fallback executor for mock/dry-run development before F1 freezes stage_5."""

    def __init__(
        self,
        config: _FallbackSafetyConfig,
        *,
        confirm_fn: Callable[[str], bool] | None = None,
    ) -> None:
        self.config = config
        self._confirm_fn = confirm_fn
        self._lock = threading.Lock()
        self._estopped = False
        self._estop_reason: str | None = None
        self._left_pos = np.array([0.35, 0.25, 0.90], dtype=np.float64)
        self._left_quat = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
        self._right_pos = np.array([0.35, -0.25, 0.90], dtype=np.float64)
        self._right_quat = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
        self._left_gripper = 0.5
        self._right_gripper = 0.5
        self.estop_history: list[str] = []

    @property
    def is_estopped(self) -> bool:
        with self._lock:
            return self._estopped

    @property
    def estop_reason(self) -> str | None:
        with self._lock:
            return self._estop_reason

    def trigger_estop(self, reason: str) -> None:
        with self._lock:
            self._estopped = True
            if self._estop_reason is None:
                self._estop_reason = reason
            self.estop_history.append(reason)
        _LOGGER.warning("[Stage5-Fallback] E-STOP triggered: %s", reason)

    def read_observation(self, timeout_s: float = 1.0) -> _FallbackRobotObservation:
        del timeout_s
        return _FallbackRobotObservation(
            ts_ns=time.time_ns(),
            left_pos=self._left_pos.copy(),
            left_quat_xyzw=self._left_quat.copy(),
            right_pos=self._right_pos.copy(),
            right_quat_xyzw=self._right_quat.copy(),
            left_gripper_01=self._left_gripper,
            right_gripper_01=self._right_gripper,
            neck_deg=np.zeros((3,), dtype=np.float64),
        )

    def validate_and_step(
        self,
        raw_step: np.ndarray,
        anchor_obs: _FallbackRobotObservation,
        *,
        step_index: int,
        action_semantics: str,
        test_scale_m: float,
    ) -> _FallbackSafeStepResult:
        if self.is_estopped:
            return _FallbackSafeStepResult(
                step_index=step_index,
                accepted=False,
                clipped=False,
                sent=False,
                reason=f"estopped:{self._estop_reason}",
            )
        if not np.all(np.isfinite(raw_step)):
            self.trigger_estop("non_finite_action")
            return _FallbackSafeStepResult(
                step_index=step_index,
                accepted=False,
                clipped=False,
                sent=False,
                reason="non_finite_action",
            )

        scale = float(test_scale_m) if action_semantics == "base_uncalibrated_test" else 1.0
        delta_xyz = np.asarray(raw_step[:3], dtype=np.float64) * scale
        norm_m = float(np.linalg.norm(delta_xyz))
        clipped = False
        if norm_m > self.config.max_step_m and norm_m > 1e-12:
            delta_xyz = delta_xyz * (self.config.max_step_m / norm_m)
            clipped = True

        target_pos = anchor_obs.right_pos + delta_xyz
        ws_min = np.asarray(self.config.ws_min_m, dtype=np.float64)
        ws_max = np.asarray(self.config.ws_max_m, dtype=np.float64)
        clamped_pos = np.clip(target_pos, ws_min, ws_max)
        if not np.allclose(clamped_pos, target_pos):
            clipped = True

        return _FallbackSafeStepResult(
            step_index=step_index,
            accepted=True,
            clipped=clipped,
            sent=False,  # Fallback stub NEVER sends real robot commands
            reason="dry_run_stub",
            target_right_pos=clamped_pos.tolist(),
            delta_norm_m=float(np.linalg.norm(clamped_pos - anchor_obs.right_pos)),
        )

    def execute_chunk(
        self,
        chunk_input: _FallbackActionChunkInput,
        k_exec: int = 10,
        hz: float = 10.0,
    ) -> _FallbackChunkExecutionReport:
        steps_to_run = min(max(0, int(k_exec)), int(chunk_input.raw_chunk.shape[0]))
        results: list[_FallbackSafeStepResult] = []
        executed = 0
        clipped = 0
        rejected = 0
        stop_reason: str | None = None

        for i in range(steps_to_run):
            if self.is_estopped:
                stop_reason = self._estop_reason or "estopped"
                break
            if self.config.mode == _FallbackExecutionMode.STEP_CONFIRM:
                prompt = f"[STEP_CONFIRM] frame_seq={chunk_input.frame_seq} step={i}? [y/N]: "
                approved = (
                    bool(self._confirm_fn(prompt))
                    if self._confirm_fn is not None
                    else input(prompt).strip().lower() in ("y", "yes")
                )
                if not approved:
                    rejected += 1
                    stop_reason = "operator_declined"
                    break

            res = self.validate_and_step(
                chunk_input.raw_chunk[i],
                chunk_input.anchor_obs,
                step_index=i,
                action_semantics=chunk_input.action_semantics,
                test_scale_m=chunk_input.test_scale_m,
            )
            results.append(res)
            if res.accepted:
                executed += 1
                if res.clipped:
                    clipped += 1
            else:
                rejected += 1
                stop_reason = res.reason
                break
            if hz > 0 and self.config.mode != _FallbackExecutionMode.DRY_RUN:
                time.sleep(1.0 / hz)

        return _FallbackChunkExecutionReport(
            frame_seq=chunk_input.frame_seq,
            mode=self.config.mode.value,
            executed_steps=executed,
            clipped_steps=clipped,
            rejected_steps=rejected,
            estopped=self.is_estopped,
            stop_reason=stop_reason,
            step_results=results,
        )

    def close(self) -> None:
        return


@dataclass
class Stage5API:
    """Resolved Stage 5 Contract C1 symbols (real ``stage_5`` or fallback stub)."""

    is_real_stage5: bool
    backend_name: str
    ExecutionMode: Any
    RobotObservation: Any
    SafetyConfig: Any
    ActionChunkInput: Any
    SafeStepResult: Any
    ChunkExecutionReport: Any
    SafeMotionExecutor: Any
    raw_module: Any = None


def load_stage5_api(*, allow_fallback: bool = True) -> Stage5API:
    """Load real ``stage_5`` C1 contract, falling back to dev stub only if allowed."""
    root_str = str(_EXPERIMENT_ROOT)
    if root_str not in sys.path:
        sys.path.insert(0, root_str)

    try:
        import stage_5  # type: ignore[import-not-found]

        required = (
            "ExecutionMode",
            "RobotObservation",
            "SafetyConfig",
            "ActionChunkInput",
            "SafeStepResult",
            "ChunkExecutionReport",
            "SafeMotionExecutor",
        )
        missing = [sym for sym in required if not hasattr(stage_5, sym)]
        if not missing:
            _LOGGER.info("Loaded real stage_5 C1 contract from %s", getattr(stage_5, "__file__", "stage_5"))
            return Stage5API(
                is_real_stage5=True,
                backend_name="stage_5",
                ExecutionMode=stage_5.ExecutionMode,
                RobotObservation=stage_5.RobotObservation,
                SafetyConfig=stage_5.SafetyConfig,
                ActionChunkInput=stage_5.ActionChunkInput,
                SafeStepResult=stage_5.SafeStepResult,
                ChunkExecutionReport=stage_5.ChunkExecutionReport,
                SafeMotionExecutor=stage_5.SafeMotionExecutor,
                raw_module=stage_5,
            )
        _LOGGER.warning("stage_5 imported but missing C1 symbols %s", missing)
    except ImportError:
        pass

    if not allow_fallback:
        raise ImportError(
            "Real stage_5 C1 contract is not available at "
            f"{_EXPERIMENT_ROOT / 'stage_5'} and allow_fallback=False"
        )

    _LOGGER.warning(
        "Real stage_5 not found yet; using dry-run fallback C1 stub (real robot motion disabled)"
    )
    return Stage5API(
        is_real_stage5=False,
        backend_name="fallback_stub",
        ExecutionMode=_FallbackExecutionMode,
        RobotObservation=_FallbackRobotObservation,
        SafetyConfig=_FallbackSafetyConfig,
        ActionChunkInput=_FallbackActionChunkInput,
        SafeStepResult=_FallbackSafeStepResult,
        ChunkExecutionReport=_FallbackChunkExecutionReport,
        SafeMotionExecutor=_FallbackSafeMotionExecutor,
        raw_module=None,
    )


def register_calibrated_canonical_adapter(
    executor: Any,
    api: Stage5API,
    *,
    reference: str = "pad_bbox_center",
    couple_step_limits: bool = True,
) -> bool:
    """Register calibrated Stage 2.3 ``T_robot_from_e_star`` on ``SafeMotionExecutor``."""
    if not api.is_real_stage5 or api.raw_module is None:
        return False
    adapter_cls = getattr(api.raw_module, "CanonicalEStar20DAdapter", None)
    if adapter_cls is None or not hasattr(executor, "register_adapter"):
        return False
    adapter = adapter_cls(
        T_left_robot_from_e_star=get_autolife_T_robot_from_e_star("left", reference=reference),
        T_right_robot_from_e_star=get_autolife_T_robot_from_e_star("right", reference=reference),
        couple_step_limits=couple_step_limits,
    )
    executor.register_adapter("canonical_e_star_20d", adapter)
    _LOGGER.info("Registered calibrated CanonicalEStar20DAdapter (reference=%s)", reference)
    return True


def build_stage5_executor(
    api: Stage5API,
    *,
    mode: str,
    active_arms: tuple[str, ...] = ("right",),
    max_step_m: float = 0.015,
    max_rot_deg: float = 5.0,
    max_gripper_step_01: float = 0.15,
    command_timeout_s: float = 1.0,
    anchor_max_age_s: float | None = None,
    table_height_m: float | None = None,
    ws_min_m: tuple[float, float, float] | None = None,
    ws_max_m: tuple[float, float, float] | None = None,
    tracking_stall_pos_err_m: float | None = None,
    tracking_stall_rot_err_deg: float | None = None,
    max_consecutive_tracking_stall: int | None = None,
    node_id: str | None = None,
    use_mock_robot: bool = True,
    install_signal_handlers: bool = True,
    confirm_fn: Callable[[str], bool] | None = None,
    gripper_reference: str = "pad_bbox_center",
    register_canonical_e_star: bool = True,
) -> Any:
    """Instantiate ``SafeMotionExecutor`` cleanly across real ``stage_5`` and fallback stub."""
    mode_enum = _resolve_execution_mode(api.ExecutionMode, mode)
    if not api.is_real_stage5 and not use_mock_robot:
        raise RuntimeError(
            "Refusing to run real robot transport without frozen stage_5 safety layer!"
        )

    cfg_sig = inspect.signature(api.SafetyConfig)
    cfg_kwargs: dict[str, Any] = {
        "mode": mode_enum,
        "active_arms": tuple(active_arms),
        "max_step_m": float(max_step_m),
        "max_rot_deg": float(max_rot_deg),
        "max_gripper_step_01": float(max_gripper_step_01),
        "command_timeout_s": float(command_timeout_s),
    }
    if "max_test_scale_m" in cfg_sig.parameters:
        cfg_kwargs["max_test_scale_m"] = min(0.01, float(max_step_m))
    if "anchor_max_age_s" in cfg_sig.parameters and anchor_max_age_s is not None:
        cfg_kwargs["anchor_max_age_s"] = float(anchor_max_age_s)
    if "ws_min_m" in cfg_sig.parameters and ws_min_m is not None:
        cfg_kwargs["ws_min_m"] = tuple(float(v) for v in ws_min_m)
    if "ws_max_m" in cfg_sig.parameters and ws_max_m is not None:
        cfg_kwargs["ws_max_m"] = tuple(float(v) for v in ws_max_m)
    if "table_height_m" in cfg_sig.parameters and table_height_m is not None:
        cfg_kwargs["table_height_m"] = float(table_height_m)
    if "tracking_stall_pos_err_m" in cfg_sig.parameters and tracking_stall_pos_err_m is not None:
        cfg_kwargs["tracking_stall_pos_err_m"] = float(tracking_stall_pos_err_m)
    if "tracking_stall_rot_err_deg" in cfg_sig.parameters and tracking_stall_rot_err_deg is not None:
        cfg_kwargs["tracking_stall_rot_err_deg"] = float(tracking_stall_rot_err_deg)
    if "max_consecutive_tracking_stall" in cfg_sig.parameters and max_consecutive_tracking_stall is not None:
        cfg_kwargs["max_consecutive_tracking_stall"] = int(max_consecutive_tracking_stall)
    if "install_signal_handlers" in cfg_sig.parameters:
        cfg_kwargs["install_signal_handlers"] = bool(install_signal_handlers)

    cfg = api.SafetyConfig(**cfg_kwargs)

    if not api.is_real_stage5:
        return api.SafeMotionExecutor(cfg, confirm_fn=confirm_fn)

    ctor = api.SafeMotionExecutor
    # Prefer Stage 5's explicit factory classmethods (`from_mock` / `from_ros2`),
    # which enforce DRY_RUN read-only isolation and backend ownership cleanly.
    executor: Any
    if use_mock_robot and hasattr(ctor, "from_mock"):
        f_params = inspect.signature(ctor.from_mock).parameters
        f_kwargs: dict[str, Any] = {}
        if "confirm_fn" in f_params and confirm_fn is not None:
            f_kwargs["confirm_fn"] = confirm_fn
        executor = ctor.from_mock(cfg, **f_kwargs)
    elif not use_mock_robot and hasattr(ctor, "from_ros2"):
        f_params = inspect.signature(ctor.from_ros2).parameters
        f_kwargs = {}
        if "node_id" in f_params and node_id is not None:
            f_kwargs["node_id"] = node_id
        if "confirm_fn" in f_params and confirm_fn is not None:
            f_kwargs["confirm_fn"] = confirm_fn
        executor = ctor.from_ros2(cfg, **f_kwargs)
    else:
        # Generic fallback binding if a custom Stage 5 executor lacks factory methods.
        sig = inspect.signature(ctor.__init__)
        params = sig.parameters
        kwargs: dict[str, Any] = {}
        if "confirm_fn" in params and confirm_fn is not None:
            kwargs["confirm_fn"] = confirm_fn
        executor = ctor(cfg, **kwargs)

    if register_canonical_e_star:
        register_calibrated_canonical_adapter(executor, api, reference=gripper_reference)
    return executor


def _resolve_execution_mode(enum_cls: Any, mode: str) -> Any:
    norm = mode.strip().lower()
    mapping = {
        "dry_run": "DRY_RUN",
        "step_confirm": "STEP_CONFIRM",
        "closed_loop_safe": "CLOSED_LOOP_SAFE",
    }
    if norm not in mapping:
        raise ValueError(f"Unsupported execution mode {mode!r}; expected dry_run|step_confirm|closed_loop_safe")
    return getattr(enum_cls, mapping[norm])
