"""AutoLife 310 全身/双臂 7-DOF 阻尼最小二乘 IK、4 连杆夹爪运动学与实机初姿快照解析。

本模块同时作为 ``pika_studio/assets/pika_ros_scripts/live_viz/host_live_viz.py`` 的复用入口，
无 PyArrow / PyAV / OpenCV / Rerun / torch 依赖，仅依赖标准库、NumPy 与 ``common`` / ``stage_*``。
"""

from __future__ import annotations

import json
import math
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from common.autolife import AUTOLIFE_R_LINK_FROM_OPTICAL
from common.geometry import axis_angle_to_rotmat, make_se3, rotmat_to_rotvec, rpy_to_rotmat
from common.paths import ROLLOUT_INIT_POSE_JSON, URDF_PATH
from e2e.validation import parse_finite_vec, pose_to_se3, req_finite_float, req_strict_int, se3_error
from stage_2 import se3_alignment as s23
from stage_4 import state_camera as s4
from stage_5 import ArmSide, DEFAULT_GRIPPER_MAPPER, GripperMapper, VALID_ARM_SIDES

DEFAULT_URDF = URDF_PATH
DEFAULT_INIT_POSE_JSON = ROLLOUT_INIT_POSE_JSON

AUTOLIFE_LEG_WAIST_JOINTS: tuple[str, ...] = (
    "Joint_Ankle",
    "Joint_Knee",
    "Joint_Waist_Pitch",
    "Joint_Waist_Yaw",
)
DEFAULT_NECK_DEG: tuple[float, float, float] = (0.0, -25.0, 0.0)
AUTOLIFE_ARM_JOINT_SUFFIXES: tuple[str, ...] = (
    "Shoulder_Inner",
    "Shoulder_Outer",
    "UpperArm",
    "Elbow",
    "Forearm",
    "Wrist_Upper",
    "Wrist_Lower",
)
AUTOLIFE_GRIPPER_MIMICS: tuple[tuple[str, float], ...] = (
    ("", 1.0),
    ("_Left_Inner_Knuckle", 1.0),
    ("_Left_Finger", -1.0),
    ("_Right_Outer_Knuckle", -1.0),
    ("_Right_Inner_Knuckle", -1.0),
    ("_Right_Finger", 1.0),
)

__all__ = [
    "AUTOLIFE_ARM_JOINT_SUFFIXES",
    "AUTOLIFE_GRIPPER_MIMICS",
    "AUTOLIFE_LEG_WAIST_JOINTS",
    "Autolife7DofArmIK",
    "AutolifeGripperKinematics",
    "DEFAULT_INIT_POSE_JSON",
    "DEFAULT_NECK_DEG",
    "DEFAULT_URDF",
    "load_rollout_init_pose_json",
    "rotmat_to_rotvec",
]


@dataclass(frozen=True)
class _UrdfJointSpec:
    name: str
    joint_type: str
    parent: str
    child: str
    T0: np.ndarray
    axis: np.ndarray
    lower: float
    upper: float
    velocity_limit: float


def load_rollout_init_pose_json(pose_json_path: Path | str) -> dict[str, Any]:
    """严格解析实机采集的 rollout_init_pose.json（下肢/腰部 4 轴 + 颈部 3 轴 + 双臂 7 轴 + 通信健康 + 实测腕/头 EEF）。"""
    p = Path(pose_json_path).resolve()
    if not p.is_file():
        raise FileNotFoundError(f"rollout_init_pose.json not found: {p}")
    try:
        raw = json.loads(p.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON in rollout_init_pose.json {p}: {exc}") from exc
    if not isinstance(raw, dict):
        raise ValueError(f"rollout_init_pose.json must be a JSON object: {p}")

    jmsg = raw.get("raw_joints_msg")
    obs = raw.get("stage5_observation")
    eef = raw.get("raw_eef_msg")
    if not isinstance(jmsg, dict) or not isinstance(obs, dict) or not isinstance(eef, dict):
        raise ValueError("rollout_init_pose.json missing 'raw_joints_msg', 'stage5_observation', or 'raw_eef_msg'.")

    def _validate_comm_flags(sec: Mapping[str, Any], section_key: str, length: int) -> None:
        flags = sec.get("communication_lost")
        if not isinstance(flags, list) or len(flags) != length:
            raise ValueError(
                f"rollout_init_pose.json missing or invalid raw_joints_msg.{section_key}.communication_lost (expected len {length})."
            )
        for idx, flag in enumerate(flags):
            if not isinstance(flag, bool):
                raise ValueError(
                    f"rollout_init_pose.json raw_joints_msg.{section_key}.communication_lost[{idx}] must be bool, got {flag!r}."
                )
            if flag:
                raise ValueError(
                    f"rollout_init_pose.json reports communication_lost=True at raw_joints_msg.{section_key}[{idx}]."
                )

    def _extract_pos(section_key: str, length: int) -> np.ndarray:
        sec = jmsg.get(section_key)
        if not isinstance(sec, dict) or "position" not in sec:
            raise ValueError(f"rollout_init_pose.json missing raw_joints_msg.{section_key}.position")
        _validate_comm_flags(sec, section_key, length)
        return parse_finite_vec(sec["position"], length, f"{section_key}.position")

    lw_pos = _extract_pos("leg_waist_joint_state", 4)
    nk_pos = _extract_pos("neck_joint_state", 3)
    la_pos = _extract_pos("left_arm_joint_state", 7)
    ra_pos = _extract_pos("right_arm_joint_state", 7)

    g_motor_deg: dict[ArmSide, float] = {}
    for g_side, g_key in (("left", "left_gripper_state"), ("right", "right_gripper_state")):
        g_sec = jmsg.get(g_key)
        if not isinstance(g_sec, dict) or "position" not in g_sec:
            raise ValueError(f"rollout_init_pose.json missing or invalid raw_joints_msg.{g_key}.position")
        _validate_comm_flags(g_sec, g_key, 1)
        g_motor_deg[g_side] = req_finite_float(
            parse_finite_vec(g_sec["position"], 1, f"{g_key}.position")[0],
            f"{g_key}.position[0]",
            min_val=0.0,
            max_val=360.0,
        )

    extra_joints_deg = {name: float(val) for name, val in zip(AUTOLIFE_LEG_WAIST_JOINTS, lw_pos)}

    # 若 stage5_observation 同时携带镜像关节角字段，强制校验二者一致，防止半编辑错配
    for obs_k, raw_v, n_len in (
        ("neck_deg", nk_pos, 3),
        ("left_arm_deg", la_pos, 7),
        ("right_arm_deg", ra_pos, 7),
    ):
        if obs_k in obs and obs[obs_k] is not None:
            obs_v = parse_finite_vec(obs[obs_k], n_len, f"stage5_observation.{obs_k}")
            if float(np.max(np.abs(obs_v - raw_v))) > 1e-4:
                raise ValueError(
                    f"rollout_init_pose.json mismatch between stage5_observation.{obs_k} and raw_joints_msg."
                )

    for req_k in ("left_pos", "left_quat_xyzw", "right_pos", "right_quat_xyzw", "left_gripper_01", "right_gripper_01"):
        if req_k not in obs:
            raise ValueError(f"rollout_init_pose.json missing stage5_observation.{req_k}")

    init_grip_01: dict[ArmSide, float] = {}
    for side in VALID_ARM_SIDES:
        g01 = req_finite_float(obs[f"{side}_gripper_01"], f"stage5_observation.{side}_gripper_01", min_val=0.0, max_val=1.0)
        if side in g_motor_deg:
            g_from_m = DEFAULT_GRIPPER_MAPPER.motor_deg_to_gripper_01(g_motor_deg[side])
            if abs(g01 - g_from_m) > 1e-4:
                raise ValueError(
                    f"rollout_init_pose.json mismatch between stage5_observation.{side}_gripper_01={g01:.6f} "
                    f"and raw_joints_msg.{side}_gripper_state={g_from_m:.6f}."
                )
        init_grip_01[side] = g01

    def _extract_raw_eef(pose_key: str) -> np.ndarray:
        sub = eef.get(pose_key)
        if not isinstance(sub, dict) or "position" not in sub or "rotation" not in sub:
            raise ValueError(f"rollout_init_pose.json missing raw_eef_msg.{pose_key}.position/rotation")
        return pose_to_se3(sub["position"], sub["rotation"])

    T_meas: dict[ArmSide, np.ndarray] = {
        "left": pose_to_se3(obs["left_pos"], obs["left_quat_xyzw"]),
        "right": pose_to_se3(obs["right_pos"], obs["right_quat_xyzw"]),
    }
    T_raw_wrist: dict[ArmSide, np.ndarray] = {
        "left": _extract_raw_eef("left_eef_pose"),
        "right": _extract_raw_eef("right_eef_pose"),
    }
    T_meas_head = _extract_raw_eef("head_pose")
    return {
        "path": str(p),
        "node_id": str(raw.get("node_id", "")),
        "leg_waist_deg": extra_joints_deg,
        "neck_deg": nk_pos,
        "arm_rest_deg": {"left": la_pos, "right": ra_pos},
        "initial_gripper_01": init_grip_01,
        "measured_T_wrist": T_meas,
        "raw_T_wrist": T_raw_wrist,
        "measured_T_head": T_meas_head,
    }


def _parse_urdf_joints(urdf_path: Path) -> tuple[dict[str, _UrdfJointSpec], dict[str, str]]:
    """解析 URDF 中全部关节规格与 child->joint 映射。"""
    root = ET.parse(urdf_path).getroot()
    joints: dict[str, _UrdfJointSpec] = {}
    parent_joint: dict[str, str] = {}
    for j in root.findall("joint"):
        name = j.attrib["name"]
        jtype = j.attrib["type"]
        parent = j.find("parent").attrib["link"]  # type: ignore[union-attr]
        child = j.find("child").attrib["link"]  # type: ignore[union-attr]
        orig = j.find("origin")
        xyz = (
            np.array([float(x) for x in orig.attrib.get("xyz", "0 0 0").split()], dtype=np.float64)
            if orig is not None
            else np.zeros(3, dtype=np.float64)
        )
        rpy = (
            np.array([float(x) for x in orig.attrib.get("rpy", "0 0 0").split()], dtype=np.float64)
            if orig is not None
            else np.zeros(3, dtype=np.float64)
        )
        ax = j.find("axis")
        axis = (
            np.array([float(x) for x in ax.attrib.get("xyz", "1 0 0").split()], dtype=np.float64)
            if ax is not None
            else np.array([1.0, 0.0, 0.0], dtype=np.float64)
        )
        ax_norm = float(np.linalg.norm(axis))
        if ax_norm > 1e-12:
            axis = axis / ax_norm
        lim = j.find("limit")
        lo = float(lim.attrib.get("lower", str(-math.pi))) if lim is not None else -math.pi
        hi = float(lim.attrib.get("upper", str(math.pi))) if lim is not None else math.pi
        vel = float(lim.attrib.get("velocity", "10.0")) if lim is not None else 10.0
        T0 = make_se3(rpy_to_rotmat(*rpy), xyz)
        joints[name] = _UrdfJointSpec(name, jtype, parent, child, T0, axis, lo, hi, vel)
        parent_joint[child] = name
    return joints, parent_joint


class Autolife7DofArmIK:
    """AutoLife 310 双臂 7-DOF 精确正向运动学、解析几何雅可比、URDF 限位解析与阻尼最小二乘 IK。"""

    def __init__(
        self,
        urdf_path: Path | str = DEFAULT_URDF,
        *,
        neck_deg: Sequence[float] = DEFAULT_NECK_DEG,
        extra_joints_deg: Mapping[str, float] | None = None,
        arm_rest_deg: Mapping[ArmSide, Sequence[float]] | None = None,
    ) -> None:
        self._urdf_path = Path(urdf_path).resolve()
        if not self._urdf_path.is_file():
            raise FileNotFoundError(f"AutoLife URDF not found: {self._urdf_path}")
        self._neck_deg = parse_finite_vec(neck_deg, 3, "neck_deg")
        self._extra_joints_deg: dict[str, float] = {}
        if extra_joints_deg is not None:
            for k, v in extra_joints_deg.items():
                self._extra_joints_deg[str(k)] = req_finite_float(v, f"extra_joints_deg[{k!r}]")
        self._base_q_rad: dict[str, float] = {
            jname: math.radians(float(ang))
            for jname, ang in zip(s4.AUTOLIFE_NECK_JOINTS, self._neck_deg)
        }
        for jname, ang in self._extra_joints_deg.items():
            self._base_q_rad[jname] = math.radians(float(ang))

        self._joints, self._parent_joint = _parse_urdf_joints(self._urdf_path)

        self._chains: dict[ArmSide, list[_UrdfJointSpec]] = {}
        self._arm_joint_names: dict[ArmSide, tuple[str, ...]] = {}
        self._arm_lower: dict[ArmSide, np.ndarray] = {}
        self._arm_upper: dict[ArmSide, np.ndarray] = {}
        self._arm_vel_limits: dict[ArmSide, np.ndarray] = {}
        self._q_rest: dict[ArmSide, np.ndarray] = {
            "left": np.radians(
                parse_finite_vec(arm_rest_deg["left"], 7, "arm_rest_deg['left']")
                if (arm_rest_deg is not None and "left" in arm_rest_deg)
                else np.array([-25.0, -15.0, 15.0, 90.0, 0.0, 0.0, 0.0], dtype=np.float64)
            ),
            "right": np.radians(
                parse_finite_vec(arm_rest_deg["right"], 7, "arm_rest_deg['right']")
                if (arm_rest_deg is not None and "right" in arm_rest_deg)
                else np.array([25.0, 15.0, -15.0, -90.0, 0.0, 0.0, 0.0], dtype=np.float64)
            ),
        }
        for side in VALID_ARM_SIDES:
            cap = side.capitalize()
            tip_link = f"Link_{cap}_Wrist_Lower_to_Gripper"
            chain = self._chain_to(tip_link)
            names = tuple(f"Joint_{cap}_{sfx}" for sfx in AUTOLIFE_ARM_JOINT_SUFFIXES)
            for n in names:
                if n not in self._joints:
                    raise ValueError(f"Expected 7-DOF joint {n!r} missing from URDF {self._urdf_path}")
            self._chains[side] = chain
            self._arm_joint_names[side] = names
            self._arm_lower[side] = np.array([self._joints[n].lower for n in names], dtype=np.float64)
            self._arm_upper[side] = np.array([self._joints[n].upper for n in names], dtype=np.float64)
            self._arm_vel_limits[side] = np.array([self._joints[n].velocity_limit for n in names], dtype=np.float64)
            q_r = self._q_rest[side]
            if np.any(q_r < self._arm_lower[side] - 1e-6) or np.any(q_r > self._arm_upper[side] + 1e-6):
                raise ValueError(f"arm_rest_deg[{side!r}] exceeds URDF joint limits.")

        self._head_cam_chain = self._chain_to("Link_Camera_Head_Forehead")
        self._head_link_chain = self._chain_to("Link_Neck_Yaw_to_Head")
        self._validate_base_body_joints()

    def _validate_base_body_joints(self) -> None:
        """严格校验颈部关节与附加躯干/下肢关节均合法、仅限 Link_Zero_Point 之下 revolute 关节、不冲突且不超限位。"""
        forbidden_extra: set[str] = set(s4.AUTOLIFE_NECK_JOINTS)
        for side in VALID_ARM_SIDES:
            forbidden_extra.update(self._arm_joint_names[side])
            cap = side.capitalize()
            for sfx, _ in AUTOLIFE_GRIPPER_MIMICS:
                forbidden_extra.add(f"Joint_{cap}_Gripper{sfx}")

        # 仅允许 Link_Zero_Point 之下且非颈/臂/爪的 revolute 机身关节（彻底拒绝底盘移动关节及 prismatic 关节）
        allowed_extra: set[str] = set()
        for jname, sp in self._joints.items():
            if sp.joint_type != "revolute" or jname in forbidden_extra:
                continue
            cur = sp.parent
            while cur != "Link_Zero_Point" and cur in self._parent_joint:
                cur = self._joints[self._parent_joint[cur]].parent
            if cur == "Link_Zero_Point":
                allowed_extra.add(jname)

        for jname, ang_deg in zip(s4.AUTOLIFE_NECK_JOINTS, self._neck_deg):
            if jname not in self._joints:
                raise ValueError(f"Neck joint {jname!r} missing from URDF {self._urdf_path}")
            sp = self._joints[jname]
            q_rad = math.radians(float(ang_deg))
            if q_rad < sp.lower - 1e-6 or q_rad > sp.upper + 1e-6:
                raise ValueError(
                    f"neck_deg {jname}={float(ang_deg):.3f} deg outside URDF limits "
                    f"[{math.degrees(sp.lower):.1f}, {math.degrees(sp.upper):.1f}] deg."
                )
        for jname, ang_deg in self._extra_joints_deg.items():
            if jname in forbidden_extra:
                raise ValueError(f"extra_joints_deg must not override neck/arm/gripper joint {jname!r}.")
            if jname not in allowed_extra:
                raise ValueError(
                    f"extra_joints_deg[{jname!r}] must be a revolute body joint strictly below Link_Zero_Point."
                )
            sp = self._joints[jname]
            q_rad = math.radians(float(ang_deg))
            if q_rad < sp.lower - 1e-6 or q_rad > sp.upper + 1e-6:
                raise ValueError(
                    f"extra_joints_deg[{jname!r}]={float(ang_deg):.3f} deg outside URDF limits "
                    f"[{math.degrees(sp.lower):.1f}, {math.degrees(sp.upper):.1f}] deg."
                )

    def _chain_to(self, link_name: str) -> list[_UrdfJointSpec]:
        chain: list[_UrdfJointSpec] = []
        cur = link_name
        while cur != "Link_Zero_Point" and cur in self._parent_joint:
            spec = self._joints[self._parent_joint[cur]]
            chain.append(spec)
            cur = spec.parent
        if cur != "Link_Zero_Point":
            raise ValueError(f"Link {link_name!r} does not descend from 'Link_Zero_Point' in {self._urdf_path}")
        chain.reverse()
        return chain

    def _eval_base_chain(self, chain: Sequence[_UrdfJointSpec]) -> np.ndarray:
        T = np.eye(4, dtype=np.float64)
        for spec in chain:
            T = T @ spec.T0
            if spec.joint_type == "revolute":
                ang = float(self._base_q_rad.get(spec.name, 0.0))
                if abs(ang) > 1e-15:
                    T = T @ make_se3(axis_angle_to_rotmat(spec.axis, ang), (0.0, 0.0, 0.0))
        return T

    def arm_joint_names(self, side: ArmSide) -> tuple[str, ...]:
        return self._arm_joint_names[side]

    def joint_limits_rad(self, side: ArmSide) -> tuple[np.ndarray, np.ndarray]:
        return self._arm_lower[side].copy(), self._arm_upper[side].copy()

    def arm_velocity_limits_rad_s(self, side: ArmSide) -> np.ndarray:
        return self._arm_vel_limits[side].copy()

    def gripper_velocity_limit_rad_s(self, side: ArmSide) -> float:
        cap = side.capitalize()
        lims = [
            self._joints[f"Joint_{cap}_Gripper{sfx}"].velocity_limit
            for sfx, _ in AUTOLIFE_GRIPPER_MIMICS
            if f"Joint_{cap}_Gripper{sfx}" in self._joints
        ]
        return float(min(lims)) if lims else 1.0

    def compute_independent_head_link_pose(self) -> np.ndarray:
        """独立由 URDF XML 链计算 Link_Zero_Point -> Link_Neck_Yaw_to_Head 位姿（用于校核实机 raw_eef_msg.head_pose）。"""
        return self._eval_base_chain(self._head_link_chain)

    def compute_independent_head_camera_optical_pose(self) -> np.ndarray:
        """独立由 URDF XML 链计算 Link_Zero_Point -> Link_Camera_Head_Forehead 光学系位姿（防自引用绕过）。"""
        T = self._eval_base_chain(self._head_cam_chain)
        T_opt = T.copy()
        T_opt[:3, :3] = T[:3, :3] @ AUTOLIFE_R_LINK_FROM_OPTICAL
        return T_opt

    def fk_and_jacobian(self, side: ArmSide, q_rad: Sequence[float] | np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if side not in VALID_ARM_SIDES:
            raise ValueError(f"Invalid arm side: {side!r}")
        q = parse_finite_vec(q_rad, 7, "q_rad")
        names = self._arm_joint_names[side]
        idx_map = {n: k for k, n in enumerate(names)}
        T = np.eye(4, dtype=np.float64)
        origins = np.empty((7, 3), dtype=np.float64)
        axes = np.empty((7, 3), dtype=np.float64)
        for spec in self._chains[side]:
            T = T @ spec.T0
            if spec.name in idx_map:
                k = idx_map[spec.name]
                origins[k] = T[:3, 3]
                axes[k] = T[:3, :3] @ spec.axis
                ang = float(q[k])
            elif spec.joint_type == "revolute":
                ang = float(self._base_q_rad.get(spec.name, 0.0))
            else:
                ang = 0.0
            if spec.joint_type == "revolute" and abs(ang) > 1e-15:
                T = T @ make_se3(axis_angle_to_rotmat(spec.axis, ang), (0.0, 0.0, 0.0))
        p_end = T[:3, 3]
        J = np.empty((6, 7), dtype=np.float64)
        for k in range(7):
            J[:3, k] = np.cross(axes[k], p_end - origins[k])
            J[3:, k] = axes[k]
        return T, J

    def fk(self, side: ArmSide, q_rad: Sequence[float] | np.ndarray) -> np.ndarray:
        return self.fk_and_jacobian(side, q_rad)[0]

    def solve_ik(
        self,
        side: ArmSide,
        T_target: np.ndarray,
        q_init: Sequence[float] | np.ndarray,
        *,
        max_iter: int = 60,
        damping: float = 0.005,
        w_posture: float = 0.015,
        w_limit: float = 0.01,
        tol_pos_m: float = 1e-7,
        tol_rot_rad: float = 1e-6,
    ) -> tuple[np.ndarray, np.ndarray, float, float]:
        if side not in VALID_ARM_SIDES:
            raise ValueError(f"Invalid arm side: {side!r}")
        T_tgt = s23.validate_se3(T_target)
        q_seed = parse_finite_vec(q_init, 7, "q_init")
        n_iters = req_strict_int(max_iter, "max_iter", min_val=1)
        damp = req_finite_float(damping, "damping", min_val=1e-6, max_val=10.0)
        wp = req_finite_float(w_posture, "w_posture", min_val=0.0, max_val=10.0)
        wl = req_finite_float(w_limit, "w_limit", min_val=0.0, max_val=10.0)
        tp_tol = req_finite_float(tol_pos_m, "tol_pos_m", min_val=1e-12, max_val=1e-3)
        tr_tol = req_finite_float(tol_rot_rad, "tol_rot_rad", min_val=1e-12, max_val=1e-2)
        lo, hi = self._arm_lower[side], self._arm_upper[side]
        eps_lim = 1e-4
        q = np.clip(q_seed.copy(), lo + eps_lim, hi - eps_lim)
        q_rest = self._q_rest[side]
        mid = 0.5 * (lo + hi)
        span = 0.5 * (hi - lo)
        R_t, p_t = T_tgt[:3, :3], T_tgt[:3, 3]
        W = np.array([1.0, 1.0, 1.0, 0.35, 0.35, 0.35], dtype=np.float64)
        lam2_I = (damp * damp) * np.eye(6, dtype=np.float64)
        I7 = np.eye(7, dtype=np.float64)

        for _ in range(n_iters):
            T_cur, J = self.fk_and_jacobian(side, q)
            e_p = p_t - T_cur[:3, 3]
            e_r = rotmat_to_rotvec(R_t @ T_cur[:3, :3].T)
            if float(np.linalg.norm(e_p)) < tp_tol and float(np.linalg.norm(e_r)) < tr_tol:
                break
            Jw = J * W[:, None]
            ew = np.concatenate([e_p, e_r]) * W
            J_pinv = Jw.T @ np.linalg.inv(Jw @ Jw.T + lam2_I)
            dq = J_pinv @ ew
            if wp > 0.0 or wl > 0.0:
                N = I7 - J_pinv @ Jw
                dq_null = np.zeros(7, dtype=np.float64)
                if wp > 0.0:
                    dq_null += wp * (q_rest - q)
                if wl > 0.0:
                    dq_null += wl * (-((q - mid) / (span * span)))
                dq = dq + N @ dq_null
            step_norm = float(np.linalg.norm(dq))
            if step_norm > 0.25:
                dq = dq * (0.25 / step_norm)
            q = np.clip(q + dq, lo + eps_lim, hi - eps_lim)

        T_ach = self.fk(side, q)
        pos_err_mm, rot_err_deg = se3_error(T_tgt, T_ach)
        return q, T_ach, pos_err_mm, rot_err_deg

    def solve_initial(self, side: ArmSide, T_target: np.ndarray) -> tuple[np.ndarray, np.ndarray, float, float]:
        lo, hi = self._arm_lower[side], self._arm_upper[side]
        q_rest = self._q_rest[side]
        seeds = [q_rest, q_rest * 0.6, np.zeros(7, dtype=np.float64), 0.5 * (lo + hi)]
        rng = np.random.default_rng(20261220 if side == "left" else 20261221)
        for _ in range(6):
            seeds.append(rng.uniform(lo * 0.65, hi * 0.65))
        best: tuple[float, np.ndarray, np.ndarray, float, float] | None = None
        for sd in seeds:
            q, T_ach, pe, re = self.solve_ik(side, T_target, sd, max_iter=140, damping=0.008)
            margin_rad = float(np.min(np.minimum(q - lo, hi - q)))
            score = pe + 10.0 * re - 0.15 * margin_rad
            if best is None or score < best[0]:
                best = (score, q, T_ach, pe, re)
        assert best is not None
        return best[1], best[2], best[3], best[4]


class AutolifeGripperKinematics:
    """AutoLife 310 4 连杆夹爪：Stage 5 电机指令 [0..360 deg] <-> 物理间距 [90..0 mm] <-> URDF 主关节角。"""

    def __init__(
        self,
        s22_offsets: Mapping[str, Any],
        *,
        gripper_mapper: GripperMapper = DEFAULT_GRIPPER_MAPPER,
    ) -> None:
        self._gripper_mapper = gripper_mapper
        self._curves: dict[ArmSide, tuple[np.ndarray, np.ndarray]] = {}
        for side in VALID_ARM_SIDES:
            curve = s22_offsets["arms"][side]["opening_curve"]
            gaps_mm = np.array([req_finite_float(pt["gap_mm"], "gap_mm") for pt in curve], dtype=np.float64)
            q_deg = np.array([req_finite_float(pt["q_deg"], "q_deg") for pt in curve], dtype=np.float64)
            if len(gaps_mm) < 2 or not np.all(np.diff(gaps_mm) > 0.0) or not np.all(np.diff(q_deg) > 0.0):
                raise ValueError(f"AutoLife {side} opening_curve must be strictly increasing in gap_mm and q_deg.")
            self._curves[side] = (gaps_mm, q_deg)

    def motor_deg_to_urdf_master_deg(self, side: ArmSide, motor_deg: float) -> tuple[float, float]:
        if side not in VALID_ARM_SIDES:
            raise ValueError(f"Invalid arm side: {side!r}")
        m_val = req_finite_float(motor_deg, "motor_deg")
        gap_cm = self._gripper_mapper.motor_deg_to_gap_cm(m_val, clamp=False)
        gaps_mm, q_deg = self._curves[side]
        gap_mm = max(float(gaps_mm[0]), min(float(gaps_mm[-1]), gap_cm * 10.0))
        urdf_q_deg = float(np.interp(gap_mm, gaps_mm, q_deg))
        return urdf_q_deg, gap_cm

    def gripper_01_to_urdf_master_deg(self, side: ArmSide, gripper_01: float) -> tuple[float, float, float]:
        g_val = req_finite_float(gripper_01, "gripper_01", min_val=0.0, max_val=1.0)
        motor_deg = self._gripper_mapper.gripper_01_to_motor_deg(g_val, clamp=False)
        urdf_q_deg, gap_cm = self.motor_deg_to_urdf_master_deg(side, motor_deg)
        return urdf_q_deg, motor_deg, gap_cm

    def verify_full_361_monotonicity(self, side: ArmSide) -> dict[str, Any]:
        """全量校验 0..360 deg 全部 361 个电机档位的物理间距与 URDF 主关节角严格单调递减。"""
        gaps: list[float] = []
        qs: list[float] = []
        for m_deg in range(361):
            u_q, gap_cm = self.motor_deg_to_urdf_master_deg(side, float(m_deg))
            gaps.append(gap_cm)
            qs.append(u_q)
        g_arr = np.asarray(gaps, dtype=np.float64)
        q_arr = np.asarray(qs, dtype=np.float64)
        strict_gap = bool(np.all(np.diff(g_arr) < 0.0))
        strict_q = bool(np.all(np.diff(q_arr) < 0.0))
        ok = strict_gap and strict_q and abs(gaps[0] - 9.0) < 1e-6 and abs(gaps[-1] - 0.0) < 1e-6
        return {
            "status": "PASS" if ok else "FAIL",
            "points_checked": 361,
            "strict_gap_decreasing": strict_gap,
            "strict_urdf_q_decreasing": strict_q,
            "open_motor_0deg": {"gap_cm": round(gaps[0], 3), "urdf_q_deg": round(qs[0], 4)},
            "closed_motor_360deg": {"gap_cm": round(gaps[-1], 3), "urdf_q_deg": round(qs[-1], 4)},
        }

    @staticmethod
    def expand_mimic_joints_rad(side: ArmSide, master_q_deg: float) -> dict[str, float]:
        if side not in VALID_ARM_SIDES:
            raise ValueError(f"Invalid arm side: {side!r}")
        q_val = req_finite_float(master_q_deg, "master_q_deg")
        cap = side.capitalize()
        master_rad = math.radians(q_val)
        return {f"Joint_{cap}_Gripper{sfx}": master_rad * mult for sfx, mult in AUTOLIFE_GRIPPER_MIMICS}
