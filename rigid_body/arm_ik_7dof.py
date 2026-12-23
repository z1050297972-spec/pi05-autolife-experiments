"""AutoLife 310 双臂 7-DOF 精确正运动学、解析几何雅可比与阻尼最小二乘逆运动学（DLS IK）。

复用 ``rigid_body.urdf_loader`` 解析 URDF 连杆树与限位，不依赖 ``common`` / ``stage_*`` / ``e2e``；
保留原 ``e2e/kinematics.py`` 中 ``Autolife7DofArmIK`` 全部公开方法与数值边界，并提供
``fk_arm_wrist`` 与 ``solve_arm_ik`` 语义别名。
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from relative_pose.contract_20d import ArmSide, validate_side
from rigid_body.autolife_extrinsics import AUTOLIFE_NECK_JOINTS, AUTOLIFE_R_LINK_FROM_OPTICAL
from rigid_body.gripper_four_bar import AUTOLIFE_GRIPPER_MIMICS, DEFAULT_AUTOLIFE_URDF_PATH
from rigid_body.rollout_init_pose import AUTOLIFE_ARM_JOINT_NAMES
from rigid_body.urdf_loader import JointSpec, load_urdf_kinematics
from se3_math.axis_angle import axis_angle_to_rotmat, rotmat_to_rotvec
from se3_math.euler_rpy import rpy_to_rotmat
from se3_math.se3_transform import make_se3, se3_error, validate_se3
from se3_math.validators import as_finite_float, as_finite_int, as_finite_vec, reject_booleans

DEFAULT_URDF: Path = DEFAULT_AUTOLIFE_URDF_PATH
DEFAULT_NECK_DEG: tuple[float, float, float] = (0.0, -25.0, 0.0)


@dataclass(frozen=True)
class _CompiledJoint:
    name: str
    joint_type: str
    parent: str
    child: str
    T0: np.ndarray
    axis: np.ndarray
    lower: float
    upper: float
    velocity_limit: float


def _req_finite_float(
    value: Any,
    name: str,
    *,
    min_val: float | None = None,
    max_val: float | None = None,
) -> float:
    if isinstance(value, np.ndarray):
        raise ValueError(f"{name} must be finite real, got {type(value).__name__}: {value!r}")
    fv = as_finite_float(value, name)
    if min_val is not None and fv < min_val:
        raise ValueError(f"{name}={fv} must be >= {min_val}.")
    if max_val is not None and fv > max_val:
        raise ValueError(f"{name}={fv} must be <= {max_val}.")
    return fv


def _req_strict_int(value: Any, name: str, *, min_val: int | None = None) -> int:
    iv = as_finite_int(value, name)
    if min_val is not None and iv < min_val:
        raise ValueError(f"{name}={iv} must be >= {min_val}.")
    return iv


def _parse_finite_vec(value: Any, length: int, name: str) -> np.ndarray:
    if isinstance(value, np.ma.MaskedArray):
        raise ValueError(f"{name} must not be a MaskedArray.")
    reject_booleans(value, name)
    return as_finite_vec(value, length, name)


def _compile_joint(spec: JointSpec) -> _CompiledJoint:
    ax = np.asarray(spec.axis, dtype=np.float64)
    ax_norm = float(np.linalg.norm(ax))
    axis_unit = ax / ax_norm if ax_norm > 1e-12 else np.array([1.0, 0.0, 0.0], dtype=np.float64)
    T0 = make_se3(rpy_to_rotmat(*spec.origin_rpy), spec.origin_xyz)
    return _CompiledJoint(
        name=spec.name,
        joint_type=spec.joint_type,
        parent=spec.parent,
        child=spec.child,
        T0=T0,
        axis=axis_unit,
        lower=float(spec.lower),
        upper=float(spec.upper),
        velocity_limit=float(spec.velocity_limit),
    )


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
        self._neck_deg = _parse_finite_vec(neck_deg, 3, "neck_deg")
        self._extra_joints_deg: dict[str, float] = {}
        if extra_joints_deg is not None:
            for k, v in extra_joints_deg.items():
                self._extra_joints_deg[str(k)] = _req_finite_float(v, f"extra_joints_deg[{k!r}]")
        self._base_q_rad: dict[str, float] = {
            jname: math.radians(float(ang))
            for jname, ang in zip(AUTOLIFE_NECK_JOINTS, self._neck_deg)
        }
        for jname, ang in self._extra_joints_deg.items():
            self._base_q_rad[jname] = math.radians(float(ang))

        kin = load_urdf_kinematics(self._urdf_path)
        self._joints: dict[str, _CompiledJoint] = {
            name: _compile_joint(spec) for name, spec in kin.joints_by_name.items()
        }
        self._parent_joint: dict[str, str] = {child: spec.name for child, spec in kin.joints_by_child.items()}

        self._chains: dict[ArmSide, list[_CompiledJoint]] = {}
        self._arm_joint_names: dict[ArmSide, tuple[str, ...]] = {}
        self._arm_lower: dict[ArmSide, np.ndarray] = {}
        self._arm_upper: dict[ArmSide, np.ndarray] = {}
        self._arm_vel_limits: dict[ArmSide, np.ndarray] = {}
        self._q_rest: dict[ArmSide, np.ndarray] = {
            "left": np.radians(
                _parse_finite_vec(arm_rest_deg["left"], 7, "arm_rest_deg['left']")
                if (arm_rest_deg is not None and "left" in arm_rest_deg)
                else np.array([-25.0, -15.0, 15.0, 90.0, 0.0, 0.0, 0.0], dtype=np.float64)
            ),
            "right": np.radians(
                _parse_finite_vec(arm_rest_deg["right"], 7, "arm_rest_deg['right']")
                if (arm_rest_deg is not None and "right" in arm_rest_deg)
                else np.array([25.0, 15.0, -15.0, -90.0, 0.0, 0.0, 0.0], dtype=np.float64)
            ),
        }
        for side in ("left", "right"):
            cap = side.capitalize()
            tip_link = f"Link_{cap}_Wrist_Lower_to_Gripper"
            chain = self._chain_to(tip_link)
            names = AUTOLIFE_ARM_JOINT_NAMES[side]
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
        """严格校验颈部关节与附加躯干/下肢关节均合法、仅限 ``Link_Zero_Point`` 之下 revolute 关节、不冲突且不超限位。"""
        forbidden_extra: set[str] = set(AUTOLIFE_NECK_JOINTS)
        for side in ("left", "right"):
            forbidden_extra.update(self._arm_joint_names[side])
            cap = side.capitalize()
            for sfx, _ in AUTOLIFE_GRIPPER_MIMICS:
                forbidden_extra.add(f"Joint_{cap}_Gripper{sfx}")

        allowed_extra: set[str] = set()
        for jname, sp in self._joints.items():
            if sp.joint_type != "revolute" or jname in forbidden_extra:
                continue
            cur = sp.parent
            while cur != "Link_Zero_Point" and cur in self._parent_joint:
                cur = self._joints[self._parent_joint[cur]].parent
            if cur == "Link_Zero_Point":
                allowed_extra.add(jname)

        for jname, ang_deg in zip(AUTOLIFE_NECK_JOINTS, self._neck_deg):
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

    def _chain_to(self, link_name: str) -> list[_CompiledJoint]:
        chain: list[_CompiledJoint] = []
        cur = link_name
        while cur != "Link_Zero_Point" and cur in self._parent_joint:
            spec = self._joints[self._parent_joint[cur]]
            chain.append(spec)
            cur = spec.parent
        if cur != "Link_Zero_Point":
            raise ValueError(f"Link {link_name!r} does not descend from 'Link_Zero_Point' in {self._urdf_path}")
        chain.reverse()
        return chain

    def _eval_base_chain(self, chain: Sequence[_CompiledJoint]) -> np.ndarray:
        T = np.eye(4, dtype=np.float64)
        for spec in chain:
            T = T @ spec.T0
            if spec.joint_type == "revolute":
                ang = float(self._base_q_rad.get(spec.name, 0.0))
                if abs(ang) > 1e-15:
                    T = T @ make_se3(axis_angle_to_rotmat(spec.axis, ang), (0.0, 0.0, 0.0))
        return T

    def arm_joint_names(self, side: ArmSide) -> tuple[str, ...]:
        return self._arm_joint_names[validate_side(side)]

    def joint_limits_rad(self, side: ArmSide) -> tuple[np.ndarray, np.ndarray]:
        s = validate_side(side)
        return self._arm_lower[s].copy(), self._arm_upper[s].copy()

    def arm_velocity_limits_rad_s(self, side: ArmSide) -> np.ndarray:
        return self._arm_vel_limits[validate_side(side)].copy()

    def gripper_velocity_limit_rad_s(self, side: ArmSide) -> float:
        cap = validate_side(side).capitalize()
        lims = [
            self._joints[f"Joint_{cap}_Gripper{sfx}"].velocity_limit
            for sfx, _ in AUTOLIFE_GRIPPER_MIMICS
            if f"Joint_{cap}_Gripper{sfx}" in self._joints
        ]
        return float(min(lims)) if lims else 1.0

    def compute_independent_head_link_pose(self) -> np.ndarray:
        """独立由 URDF 链计算 ``Link_Zero_Point -> Link_Neck_Yaw_to_Head`` 位姿。"""
        return self._eval_base_chain(self._head_link_chain)

    def compute_independent_head_camera_optical_pose(self) -> np.ndarray:
        """独立由 URDF 链计算 ``Link_Zero_Point -> Link_Camera_Head_Forehead`` OpenCV 光学系位姿。"""
        T = self._eval_base_chain(self._head_cam_chain)
        T_opt = T.copy()
        T_opt[:3, :3] = T[:3, :3] @ AUTOLIFE_R_LINK_FROM_OPTICAL
        return T_opt

    def fk_and_jacobian(self, side: ArmSide, q_rad: Sequence[float] | np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        valid_side = validate_side(side)
        q = _parse_finite_vec(q_rad, 7, "q_rad")
        names = self._arm_joint_names[valid_side]
        idx_map = {n: k for k, n in enumerate(names)}
        T = np.eye(4, dtype=np.float64)
        origins = np.empty((7, 3), dtype=np.float64)
        axes = np.empty((7, 3), dtype=np.float64)
        for spec in self._chains[valid_side]:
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

    fk_arm_wrist = fk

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
        valid_side = validate_side(side)
        T_tgt = validate_se3(T_target)
        q_seed = _parse_finite_vec(q_init, 7, "q_init")
        n_iters = _req_strict_int(max_iter, "max_iter", min_val=1)
        damp = _req_finite_float(damping, "damping", min_val=1e-6, max_val=10.0)
        wp = _req_finite_float(w_posture, "w_posture", min_val=0.0, max_val=10.0)
        wl = _req_finite_float(w_limit, "w_limit", min_val=0.0, max_val=10.0)
        tp_tol = _req_finite_float(tol_pos_m, "tol_pos_m", min_val=1e-12, max_val=1e-3)
        tr_tol = _req_finite_float(tol_rot_rad, "tol_rot_rad", min_val=1e-12, max_val=1e-2)

        lo, hi = self._arm_lower[valid_side], self._arm_upper[valid_side]
        eps_lim = 1e-4
        q = np.clip(q_seed.copy(), lo + eps_lim, hi - eps_lim)
        q_rest = self._q_rest[valid_side]
        mid = 0.5 * (lo + hi)
        span = 0.5 * (hi - lo)
        R_t, p_t = T_tgt[:3, :3], T_tgt[:3, 3]
        W = np.array([1.0, 1.0, 1.0, 0.35, 0.35, 0.35], dtype=np.float64)
        lam2_I = (damp * damp) * np.eye(6, dtype=np.float64)
        I7 = np.eye(7, dtype=np.float64)

        for _ in range(n_iters):
            T_cur, J = self.fk_and_jacobian(valid_side, q)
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

        T_ach = self.fk(valid_side, q)
        err = se3_error(T_tgt, T_ach)
        return q, T_ach, err["pos_err_mm"], err["rot_err_deg"]

    solve_arm_ik = solve_ik

    def solve_initial(self, side: ArmSide, T_target: np.ndarray) -> tuple[np.ndarray, np.ndarray, float, float]:
        valid_side = validate_side(side)
        lo, hi = self._arm_lower[valid_side], self._arm_upper[valid_side]
        q_rest = self._q_rest[valid_side]
        seeds = [q_rest, q_rest * 0.6, np.zeros(7, dtype=np.float64), 0.5 * (lo + hi)]
        rng = np.random.default_rng(20261220 if valid_side == "left" else 20261221)
        for _ in range(6):
            seeds.append(rng.uniform(lo * 0.65, hi * 0.65))
        best: tuple[float, np.ndarray, np.ndarray, float, float] | None = None
        for sd in seeds:
            q, T_ach, pe, re = self.solve_ik(valid_side, T_target, sd, max_iter=140, damping=0.008)
            margin_rad = float(np.min(np.minimum(q - lo, hi - q)))
            score = pe + 10.0 * re - 0.15 * margin_rad
            if best is None or score < best[0]:
                best = (score, q, T_ach, pe, re)
        assert best is not None
        return best[1], best[2], best[3], best[4]


__all__ = [
    "Autolife7DofArmIK",
    "DEFAULT_NECK_DEG",
    "DEFAULT_URDF",
]
