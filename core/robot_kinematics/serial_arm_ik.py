"""通用双臂串联 7-DOF 精确正运动学、解析几何雅可比与阻尼最小二乘逆运动学（DLS IK）。"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from pathlib import Path
from types import MappingProxyType
from typing import Literal, Mapping, Sequence, cast

import numpy as np

from robot_kinematics.urdf_loader import JointSpec, load_urdf_kinematics
from se3_math.axis_angle import axis_angle_to_rotmat, rotmat_to_rotvec
from se3_math.euler_rpy import rpy_to_rotmat
from se3_math.rotation_matrix import validate_rotation_matrix
from se3_math.se3_transform import make_se3, se3_error, validate_se3
from se3_math.validators import as_finite_float, as_finite_vec, as_positive_int

ArmSide = Literal["left", "right"]
VALID_ARM_SIDES: tuple[ArmSide, ...] = ("left", "right")


def _validate_side(side: str) -> ArmSide:
    if not isinstance(side, str) or side not in VALID_ARM_SIDES:
        raise ValueError(f"side must be one of {VALID_ARM_SIDES}, got {side!r}.")
    return cast(ArmSide, side)


def _require_non_empty_str(val: object, name: str) -> str:
    if not isinstance(val, str) or not val.strip():
        raise ValueError(f"{name} must be a non-empty string, got {val!r}.")
    return val


def _as_vec_input(val: Sequence[float] | np.ndarray, length: int, name: str) -> np.ndarray:
    if isinstance(val, Sequence) and not isinstance(val, (str, bytes, bytearray, list, tuple, np.ndarray)):
        val = list(val)
    return as_finite_vec(val, length, name)


@dataclass(frozen=True)
class Bimanual7DofArmSpec:
    """通用双臂 7-DOF 串联机械臂与颈摄分支拓扑规格。"""

    urdf_path: Path
    base_link: str
    wrist_links: Mapping[str, str]
    arm_joint_names: Mapping[str, tuple[str, ...]]
    neck_joint_names: tuple[str, str, str]
    default_neck_deg: tuple[float, float, float]
    camera_link: str
    R_camera_link_from_optical: np.ndarray
    default_rest_deg: Mapping[str, tuple[float, ...]]
    head_link: str | None = None
    joint_margins_deg: Mapping[str, tuple[float, float]] = field(default_factory=dict)
    joint_velocity_limits_deg_s: Mapping[str, float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.urdf_path, (Path, str)):
            raise ValueError(f"urdf_path must be a Path or str, got {type(self.urdf_path).__name__}.")
        object.__setattr__(self, "urdf_path", Path(self.urdf_path))
        _require_non_empty_str(self.base_link, "base_link")
        _require_non_empty_str(self.camera_link, "camera_link")
        if self.head_link is not None:
            _require_non_empty_str(self.head_link, "head_link")

        if not isinstance(self.wrist_links, Mapping) or set(self.wrist_links.keys()) != set(VALID_ARM_SIDES):
            raise ValueError("wrist_links must be a mapping with exact keys {'left', 'right'}.")
        frozen_wrists = {
            s: _require_non_empty_str(self.wrist_links[s], f"wrist_links[{s!r}]") for s in VALID_ARM_SIDES
        }
        object.__setattr__(self, "wrist_links", MappingProxyType(frozen_wrists))

        if not isinstance(self.arm_joint_names, Mapping) or set(self.arm_joint_names.keys()) != set(VALID_ARM_SIDES):
            raise ValueError("arm_joint_names must be a mapping with exact keys {'left', 'right'}.")
        frozen_arm_names: dict[str, tuple[str, ...]] = {}
        for s in VALID_ARM_SIDES:
            raw_names = self.arm_joint_names[s]
            if not isinstance(raw_names, (tuple, list)) or len(raw_names) != 7:
                raise ValueError(f"arm_joint_names[{s!r}] must contain 7 joint names.")
            cleaned = tuple(
                _require_non_empty_str(jn, f"arm_joint_names[{s!r}][{idx}]")
                for idx, jn in enumerate(raw_names)
            )
            if len(set(cleaned)) != 7:
                raise ValueError(f"arm_joint_names[{s!r}] contains duplicate joint names: {cleaned}.")
            frozen_arm_names[s] = cleaned
        object.__setattr__(self, "arm_joint_names", MappingProxyType(frozen_arm_names))

        if not isinstance(self.neck_joint_names, (tuple, list)) or len(self.neck_joint_names) != 3:
            raise ValueError("neck_joint_names must contain 3 joint names.")
        cleaned_neck = tuple(
            _require_non_empty_str(jn, f"neck_joint_names[{idx}]")
            for idx, jn in enumerate(self.neck_joint_names)
        )
        if len(set(cleaned_neck)) != 3:
            raise ValueError(f"neck_joint_names contains duplicate joint names: {cleaned_neck}.")
        object.__setattr__(self, "neck_joint_names", cleaned_neck)

        nk_vec = _as_vec_input(self.default_neck_deg, 3, "default_neck_deg")
        object.__setattr__(self, "default_neck_deg", (float(nk_vec[0]), float(nk_vec[1]), float(nk_vec[2])))

        R_opt = validate_rotation_matrix(self.R_camera_link_from_optical).copy()
        R_opt.setflags(write=False)
        object.__setattr__(self, "R_camera_link_from_optical", R_opt)

        if not isinstance(self.default_rest_deg, Mapping) or set(self.default_rest_deg.keys()) != set(VALID_ARM_SIDES):
            raise ValueError("default_rest_deg must be a mapping with exact keys {'left', 'right'}.")
        frozen_rest: dict[str, tuple[float, ...]] = {}
        for s in VALID_ARM_SIDES:
            rest_vec = _as_vec_input(self.default_rest_deg[s], 7, f"default_rest_deg[{s!r}]")
            frozen_rest[s] = tuple(float(x) for x in rest_vec)
        object.__setattr__(self, "default_rest_deg", MappingProxyType(frozen_rest))

        if not isinstance(self.joint_margins_deg, Mapping):
            raise ValueError("joint_margins_deg must be a mapping.")
        margins = {}
        for name, pair in self.joint_margins_deg.items():
            lo, hi = as_finite_vec(pair, 2, f"joint_margins_deg[{name!r}]")
            if lo < 0 or hi < 0:
                raise ValueError(f"Negative position margin for {name!r}.")
            margins[name] = (float(lo), float(hi))
        object.__setattr__(self, "joint_margins_deg", MappingProxyType(margins))
        if not isinstance(self.joint_velocity_limits_deg_s, Mapping):
            raise ValueError("joint_velocity_limits_deg_s must be a mapping.")
        speeds = {}
        for name, speed in self.joint_velocity_limits_deg_s.items():
            speeds[name] = as_finite_float(speed, f"joint_velocity_limits_deg_s[{name!r}]")
            if speeds[name] <= 0:
                raise ValueError(f"Velocity limit must be positive for {name!r}.")
        object.__setattr__(self, "joint_velocity_limits_deg_s", MappingProxyType(speeds))


@dataclass(frozen=True)
class _CompiledJoint:
    name: str
    joint_type: str
    parent: str
    child: str
    mimic_joint: str | None
    T0: np.ndarray
    axis: np.ndarray
    lower: float
    upper: float
    velocity_limit: float


def _compile_joint(spec: JointSpec, limits: Bimanual7DofArmSpec) -> _CompiledJoint:
    ax = np.asarray(spec.axis, dtype=np.float64)
    ax_norm = float(np.linalg.norm(ax))
    axis_unit = ax / ax_norm if ax_norm > 1e-12 else np.array([1.0, 0.0, 0.0], dtype=np.float64)
    axis_unit.setflags(write=False)
    T0 = make_se3(rpy_to_rotmat(*spec.origin_rpy), spec.origin_xyz)
    T0.setflags(write=False)
    lower, upper, velocity = spec.lower, spec.upper, spec.velocity_limit
    margins_deg = limits.joint_margins_deg.get(spec.name)
    speed = limits.joint_velocity_limits_deg_s.get(spec.name)
    if margins_deg is not None or speed is not None:
        if spec.joint_type != "revolute" or spec.mimic_joint is not None:
            raise ValueError(f"Expected an independent revolute joint for limits on {spec.name!r}.")
    if speed is not None:
        velocity = min(velocity, math.radians(speed))
    if margins_deg is not None:
        lower += math.radians(margins_deg[0])
        upper -= math.radians(margins_deg[1])
        if upper - lower <= 2e-4:
            raise ValueError(f"Position margins leave no usable range for {spec.name!r}.")
    return _CompiledJoint(
        name=spec.name,
        joint_type=spec.joint_type,
        parent=spec.parent,
        child=spec.child,
        mimic_joint=spec.mimic_joint,
        T0=T0,
        axis=axis_unit,
        lower=lower,
        upper=upper,
        velocity_limit=velocity,
    )


class Bimanual7DofArmIK:
    """通用双臂 7-DOF 串联机械臂正运动学、解析几何雅可比与零空间投影 DLS 逆运动学求解器。"""

    def __init__(
        self,
        spec: Bimanual7DofArmSpec,
        *,
        neck_deg: Sequence[float] | None = None,
        base_body_joints_deg: Mapping[str, float] | None = None,
        arm_rest_deg: Mapping[str, Sequence[float]] | None = None,
    ) -> None:
        if not isinstance(spec, Bimanual7DofArmSpec):
            raise ValueError(f"spec must be a Bimanual7DofArmSpec, got {type(spec).__name__}.")
        self._spec = spec
        self._urdf_path = spec.urdf_path.resolve()
        if not self._urdf_path.is_file():
            raise FileNotFoundError(f"URDF not found: {self._urdf_path}")

        nk_src = spec.default_neck_deg if neck_deg is None else neck_deg
        self._neck_deg = _as_vec_input(nk_src, 3, "neck_deg")
        self._neck_deg.setflags(write=False)

        self._base_body_joints_deg: dict[str, float] = {}
        if base_body_joints_deg is not None:
            if not isinstance(base_body_joints_deg, Mapping):
                raise ValueError(
                    f"base_body_joints_deg must be a mapping, got {type(base_body_joints_deg).__name__}."
                )
            for k, v in base_body_joints_deg.items():
                self._base_body_joints_deg[str(k)] = as_finite_float(v, f"base_body_joints_deg[{k!r}]")

        self._base_q_rad: dict[str, float] = {
            jname: math.radians(float(ang))
            for jname, ang in zip(spec.neck_joint_names, self._neck_deg)
        }
        for jname, ang in self._base_body_joints_deg.items():
            self._base_q_rad[jname] = math.radians(float(ang))

        kin = load_urdf_kinematics(self._urdf_path)
        if spec.base_link not in kin.all_links:
            raise ValueError(f"base_link {spec.base_link!r} not found in URDF {self._urdf_path}.")

        unknown = (spec.joint_margins_deg.keys() | spec.joint_velocity_limits_deg_s.keys()) - kin.known_joints
        if unknown:
            raise ValueError(f"Unknown joints in motion limits: {unknown}.")
        self._joints: dict[str, _CompiledJoint] = {
            name: _compile_joint(j_spec, spec)
            for name, j_spec in kin.joints_by_name.items()
        }
        self._parent_joint: dict[str, str] = {
            child: j_spec.name for child, j_spec in kin.joints_by_child.items()
        }

        if arm_rest_deg is not None:
            if not isinstance(arm_rest_deg, Mapping):
                raise ValueError(f"arm_rest_deg must be a mapping, got {type(arm_rest_deg).__name__}.")
            unknown_sides = set(arm_rest_deg.keys()) - set(VALID_ARM_SIDES)
            if unknown_sides:
                raise ValueError(f"Unknown arm_rest_deg keys: {sorted(unknown_sides)}.")

        self._chains: dict[ArmSide, list[_CompiledJoint]] = {}
        self._arm_joint_names: dict[ArmSide, tuple[str, ...]] = {}
        self._arm_lower: dict[ArmSide, np.ndarray] = {}
        self._arm_upper: dict[ArmSide, np.ndarray] = {}
        self._arm_vel_limits: dict[ArmSide, np.ndarray] = {}
        self._q_rest: dict[ArmSide, np.ndarray] = {}
        self._gripper_vel_limit: dict[ArmSide, float] = {}

        for side in VALID_ARM_SIDES:
            tip_link = spec.wrist_links[side]
            chain = self._chain_to(tip_link)
            names = spec.arm_joint_names[side]
            chain_joint_names = {cj.name for cj in chain}
            for n in names:
                if n not in self._joints:
                    raise ValueError(f"Expected 7-DOF joint {n!r} missing from URDF {self._urdf_path}.")
                if n not in chain_joint_names:
                    raise ValueError(
                        f"Expected 7-DOF joint {n!r} is not on chain {spec.base_link!r} -> {tip_link!r}."
                    )
                j_sp = kin.joints_by_name[n]
                if j_sp.joint_type not in ("revolute", "continuous"):
                    raise ValueError(
                        f"Expected 7-DOF joint {n!r} to be revolute/continuous, got {j_sp.joint_type!r}."
                    )
                if float(np.linalg.norm(j_sp.axis)) <= 1e-12:
                    raise ValueError(f"7-DOF joint {n!r} has degenerate zero rotation axis.")
                if j_sp.upper - j_sp.lower <= 2e-4:
                    raise ValueError(
                        f"7-DOF joint {n!r} has degenerate limits [{j_sp.lower}, {j_sp.upper}] rad."
                    )
            self._chains[side] = chain
            self._arm_joint_names[side] = names
            self._arm_lower[side] = np.array([self._joints[n].lower for n in names], dtype=np.float64)
            self._arm_upper[side] = np.array([self._joints[n].upper for n in names], dtype=np.float64)
            self._arm_vel_limits[side] = np.array(
                [self._joints[n].velocity_limit for n in names], dtype=np.float64
            )

            rest_src = (
                arm_rest_deg[side]
                if (arm_rest_deg is not None and side in arm_rest_deg)
                else spec.default_rest_deg[side]
            )
            q_r = np.radians(_as_vec_input(rest_src, 7, f"arm_rest_deg[{side!r}]"))
            if np.any(q_r < self._arm_lower[side] - 1e-6) or np.any(q_r > self._arm_upper[side] + 1e-6):
                raise ValueError(f"arm_rest_deg[{side!r}] exceeds effective joint limits.")
            q_r.setflags(write=False)
            self._q_rest[side] = q_r

            distal_lims = [
                sp.velocity_limit
                for sp in self._joints.values()
                if sp.joint_type in ("revolute", "prismatic", "continuous")
                and self._link_descends_from(sp.parent, {tip_link})
            ]
            self._gripper_vel_limit[side] = float(min(distal_lims)) if distal_lims else 1.0

        for jname in spec.neck_joint_names:
            if jname not in self._joints:
                raise ValueError(f"Neck joint {jname!r} missing from URDF {self._urdf_path}.")

        self._head_cam_chain = self._chain_to(spec.camera_link)
        resolved_head_link = (
            spec.head_link
            if spec.head_link is not None
            else self._joints[spec.neck_joint_names[-1]].child
        )
        self._head_link_chain = self._chain_to(resolved_head_link)
        self._validate_base_body_joints()

    @property
    def spec(self) -> Bimanual7DofArmSpec:
        return self._spec

    def _link_descends_from(self, link_name: str, ancestors: set[str]) -> bool:
        cur = link_name
        while cur in self._parent_joint:
            if cur in ancestors:
                return True
            cur = self._joints[self._parent_joint[cur]].parent
        return cur in ancestors

    def _validate_base_body_joints(self) -> None:
        """校验颈部与躯干固定关节仅落在 ``base_link`` 之下的躯干主干上，不覆盖臂/颈/末端分支且不超限位。"""
        forbidden_joints: set[str] = set(self._spec.neck_joint_names)
        for side in VALID_ARM_SIDES:
            forbidden_joints.update(self._arm_joint_names[side])

        branch_roots: set[str] = {
            self._joints[self._spec.neck_joint_names[0]].child,
            self._joints[self._arm_joint_names["left"][0]].child,
            self._joints[self._arm_joint_names["right"][0]].child,
            self._spec.wrist_links["left"],
            self._spec.wrist_links["right"],
            self._spec.camera_link,
        }

        allowed_body_joints: set[str] = set()
        for jname, sp in self._joints.items():
            if sp.joint_type != "revolute" or sp.mimic_joint is not None or jname in forbidden_joints:
                continue
            if not self._link_descends_from(sp.child, {self._spec.base_link}):
                continue
            if self._link_descends_from(sp.child, branch_roots):
                continue
            allowed_body_joints.add(jname)

        for jname, ang_deg in zip(self._spec.neck_joint_names, self._neck_deg):
            sp = self._joints[jname]
            q_rad = math.radians(float(ang_deg))
            if q_rad < sp.lower - 1e-6 or q_rad > sp.upper + 1e-6:
                raise ValueError(
                    f"neck_deg {jname}={float(ang_deg):.3f} deg outside effective limits "
                    f"[{math.degrees(sp.lower):.1f}, {math.degrees(sp.upper):.1f}] deg."
                )

        for jname, ang_deg in self._base_body_joints_deg.items():
            if jname in forbidden_joints:
                raise ValueError(f"base_body_joints_deg must not override neck or arm joint {jname!r}.")
            if jname not in allowed_body_joints:
                raise ValueError(
                    f"base_body_joints_deg[{jname!r}] must be an independent revolute torso/body joint "
                    f"strictly below {self._spec.base_link!r}."
                )
            sp = self._joints[jname]
            q_rad = math.radians(float(ang_deg))
            if q_rad < sp.lower - 1e-6 or q_rad > sp.upper + 1e-6:
                raise ValueError(
                    f"base_body_joints_deg[{jname!r}]={float(ang_deg):.3f} deg outside effective limits "
                    f"[{math.degrees(sp.lower):.1f}, {math.degrees(sp.upper):.1f}] deg."
                )

    def _chain_to(self, link_name: str) -> list[_CompiledJoint]:
        chain: list[_CompiledJoint] = []
        cur = link_name
        while cur != self._spec.base_link and cur in self._parent_joint:
            j_spec = self._joints[self._parent_joint[cur]]
            chain.append(j_spec)
            cur = j_spec.parent
        if cur != self._spec.base_link:
            raise ValueError(
                f"Link {link_name!r} does not descend from {self._spec.base_link!r} in {self._urdf_path}."
            )
        chain.reverse()
        return chain

    def _eval_base_chain(self, chain: Sequence[_CompiledJoint]) -> np.ndarray:
        T = np.eye(4, dtype=np.float64)
        for j_spec in chain:
            T = T @ j_spec.T0
            if j_spec.joint_type == "revolute":
                ang = float(self._base_q_rad.get(j_spec.name, 0.0))
                if abs(ang) > 1e-15:
                    T = T @ make_se3(axis_angle_to_rotmat(j_spec.axis, ang), (0.0, 0.0, 0.0))
        return validate_se3(T)

    def arm_joint_names(self, side: ArmSide) -> tuple[str, ...]:
        return self._arm_joint_names[_validate_side(side)]

    def joint_limits_rad(self, side: ArmSide) -> tuple[np.ndarray, np.ndarray]:
        s = _validate_side(side)
        return self._arm_lower[s].copy(), self._arm_upper[s].copy()

    def arm_velocity_limits_rad_s(self, side: ArmSide) -> np.ndarray:
        return self._arm_vel_limits[_validate_side(side)].copy()

    def gripper_velocity_limit_rad_s(self, side: ArmSide) -> float:
        return self._gripper_vel_limit[_validate_side(side)]

    def head_link_pose(self) -> np.ndarray:
        """计算 ``base_link -> head_link`` 的 4x4 正运动学位姿。"""
        return self._eval_base_chain(self._head_link_chain)

    def head_camera_pose(self) -> np.ndarray:
        """计算 ``base_link -> camera_link`` 挂载光学系的 4x4 位姿 ``T_{base <- optical}``。"""
        T_link = self._eval_base_chain(self._head_cam_chain)
        T_opt = make_se3(self._spec.R_camera_link_from_optical, (0.0, 0.0, 0.0))
        return validate_se3(T_link @ T_opt)

    def fk_and_jacobian(
        self,
        side: ArmSide,
        q_rad: Sequence[float] | np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """计算指定侧腕部末端 4x4 正运动学位姿与 ``base_link`` 系下的 ``6x7`` 解析几何雅可比。"""
        valid_side = _validate_side(side)
        q = _as_vec_input(q_rad, 7, "q_rad")
        names = self._arm_joint_names[valid_side]
        idx_map = {n: k for k, n in enumerate(names)}
        T = np.eye(4, dtype=np.float64)
        origins = np.empty((7, 3), dtype=np.float64)
        axes = np.empty((7, 3), dtype=np.float64)
        for j_spec in self._chains[valid_side]:
            T = T @ j_spec.T0
            if j_spec.name in idx_map:
                k = idx_map[j_spec.name]
                origins[k] = T[:3, 3]
                axes[k] = T[:3, :3] @ j_spec.axis
                ang = float(q[k])
            elif j_spec.joint_type == "revolute":
                ang = float(self._base_q_rad.get(j_spec.name, 0.0))
            else:
                ang = 0.0
            if j_spec.joint_type in ("revolute", "continuous") and abs(ang) > 1e-15:
                T = T @ make_se3(axis_angle_to_rotmat(j_spec.axis, ang), (0.0, 0.0, 0.0))
        p_end = T[:3, 3]
        J = np.empty((6, 7), dtype=np.float64)
        for k in range(7):
            J[:3, k] = np.cross(axes[k], p_end - origins[k])
            J[3:, k] = axes[k]
        return validate_se3(T), J

    def fk(self, side: ArmSide, q_rad: Sequence[float] | np.ndarray) -> np.ndarray:
        return self.fk_and_jacobian(side, q_rad)[0]

    def fk_arm_wrist(self, side: ArmSide, q_rad: Sequence[float] | np.ndarray) -> np.ndarray:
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
        """带零空间静止姿态吸引与关节限位回中投影的阻尼最小二乘（DLS）7-DOF 逆运动学。"""
        valid_side = _validate_side(side)
        T_tgt = validate_se3(T_target)
        q_seed = _as_vec_input(q_init, 7, "q_init")
        n_iters = as_positive_int(max_iter, "max_iter")
        damp = as_finite_float(damping, "damping", min_val=1e-6, max_val=10.0)
        wp = as_finite_float(w_posture, "w_posture", min_val=0.0, max_val=10.0)
        wl = as_finite_float(w_limit, "w_limit", min_val=0.0, max_val=10.0)
        tp_tol = as_finite_float(tol_pos_m, "tol_pos_m", min_val=1e-12, max_val=1e-3)
        tr_tol = as_finite_float(tol_rot_rad, "tol_rot_rad", min_val=1e-12, max_val=1e-2)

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

    def solve_arm_ik(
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
        return self.solve_ik(
            side,
            T_target,
            q_init,
            max_iter=max_iter,
            damping=damping,
            w_posture=w_posture,
            w_limit=w_limit,
            tol_pos_m=tol_pos_m,
            tol_rot_rad=tol_rot_rad,
        )

    def solve_initial(
        self,
        side: ArmSide,
        T_target: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, float, float]:
        """确定性 10 种子全局重启求解初姿 IK，联合最小化位姿残差并最大化关节限位裕度。"""
        valid_side = _validate_side(side)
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
    "Bimanual7DofArmIK",
    "Bimanual7DofArmSpec",
]
