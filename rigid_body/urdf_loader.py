"""通用 URDF 连杆树、视觉网格索引、``<mimic>`` 关节传播正运动学与头部相机 FK。

本模块仅依赖标准库、``numpy``、``se3_math`` 与 ``rigid_body.autolife_extrinsics``，
与 ``stage_2/urdf_kinematics.py`` 的 ``UrdfKinematics`` / ``load_urdf_kinematics`` 签名与属性
保持 100% 兼容，并扩展了关节限位/速度字段与 ``VisualMeshSpec`` 视觉网格解析。
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from pathlib import Path
from typing import Any, Mapping
import xml.etree.ElementTree as ET

import numpy as np

from rigid_body.autolife_extrinsics import AUTOLIFE_NECK_JOINTS, AUTOLIFE_R_LINK_FROM_OPTICAL
from se3_math.axis_angle import axis_angle_to_rotmat
from se3_math.euler_rpy import rpy_to_rotmat
from se3_math.se3_transform import invert_se3, make_se3, validate_se3
from se3_math.validators import as_finite_float, as_float_array

DEFAULT_CAMERA_LINK = "Link_Camera_Head_Forehead"
DEFAULT_BASE_LINK = "Link_Zero_Point"


@dataclass(frozen=True)
class JointSpec:
    """URDF 单个关节的运动学与限位规格（兼容原 ``UrdfJointSpec`` 全部字段）。"""

    name: str
    joint_type: str
    parent: str
    child: str
    origin_xyz: np.ndarray
    origin_rpy: np.ndarray
    axis: np.ndarray
    mimic_joint: str | None = None
    mimic_multiplier: float = 1.0
    mimic_offset: float = 0.0
    lower: float = -math.pi
    upper: float = math.pi
    velocity_limit: float = 10.0
    effort_limit: float = 0.0


UrdfJointSpec = JointSpec


@dataclass(frozen=True)
class VisualMeshSpec:
    """URDF ``<link><visual>`` 中的网格文件、局部原点与可选材质颜色。"""

    link_name: str
    mesh_filename: str
    mesh_path: Path
    origin_xyz: np.ndarray
    origin_rpy: np.ndarray
    color_rgba: tuple[float, float, float, float] | None = None


@dataclass(frozen=True)
class UrdfKinematics:
    """可复用的 URDF 连杆树正运动学求解器（自动传播 ``<mimic>`` 耦合关节）。"""

    root_link: str
    joints_by_child: dict[str, JointSpec]
    joints_by_name: dict[str, JointSpec]
    all_links: frozenset[str]
    known_joints: frozenset[str]
    visual_meshes: dict[str, tuple[VisualMeshSpec, ...]] = field(default_factory=dict)
    urdf_path: Path | None = None

    def _resolve_joint_value(
        self,
        joint_name: str,
        q_vals: Mapping[str, float],
        *,
        _visited: frozenset[str] = frozenset(),
    ) -> float:
        """解析关节当前值（旋转关节：度；平移关节：米），自动沿 ``<mimic>`` 链递归传播。"""
        if joint_name in q_vals:
            return as_finite_float(q_vals[joint_name], f"joint_values_deg[{joint_name!r}]")
        if joint_name in _visited:
            raise ValueError(f"Cyclic <mimic> joint chain detected at {joint_name!r}.")
        spec = self.joints_by_name[joint_name]
        if spec.mimic_joint is None:
            return 0.0
        if spec.mimic_joint not in self.joints_by_name:
            raise KeyError(f"Mimic master joint {spec.mimic_joint!r} not found in URDF.")
        master_val = self._resolve_joint_value(
            spec.mimic_joint,
            q_vals,
            _visited=_visited | {joint_name},
        )
        offset = (
            math.degrees(spec.mimic_offset)
            if spec.joint_type in ("revolute", "continuous")
            else spec.mimic_offset
        )
        return spec.mimic_multiplier * master_val + offset

    def chain_from_root(self, target_link: str) -> list[JointSpec]:
        """返回从 ``root_link`` 到 ``target_link`` 的有序关节列表。"""
        if target_link not in self.all_links:
            raise KeyError(f"Target link {target_link!r} not found in URDF.")
        chain: list[JointSpec] = []
        cur = target_link
        while cur != self.root_link:
            spec = self.joints_by_child[cur]
            chain.append(spec)
            cur = spec.parent
        chain.reverse()
        return chain

    def chain_between(self, target_link: str, *, base_link: str | None = None) -> list[JointSpec]:
        """返回从 ``base_link``（默认根节点）向下到其后代 ``target_link`` 的有序关节链。"""
        if target_link not in self.all_links:
            raise KeyError(f"Target link {target_link!r} not found in URDF.")
        stop_link = self.root_link if base_link is None else base_link
        if stop_link not in self.all_links:
            raise KeyError(f"Base link {stop_link!r} not found in URDF.")
        chain: list[JointSpec] = []
        cur = target_link
        while cur != stop_link and cur in self.joints_by_child:
            spec = self.joints_by_child[cur]
            chain.append(spec)
            cur = spec.parent
        if cur != stop_link:
            raise ValueError(f"Link {target_link!r} does not descend from {stop_link!r}.")
        chain.reverse()
        return chain

    def fk(
        self,
        target_link: str,
        joint_values_deg: Mapping[str, float] | None = None,
        *,
        base_link: str | None = None,
    ) -> np.ndarray:
        """计算 ``base_link``（默认根节点）到 ``target_link`` 的 4x4 正运动学矩阵。"""
        if target_link not in self.all_links:
            raise KeyError(f"Target link {target_link!r} not found in URDF.")
        q_vals: Mapping[str, float] = {} if joint_values_deg is None else joint_values_deg
        unknown = set(q_vals.keys()) - self.known_joints
        if unknown:
            raise KeyError(f"Unknown URDF joint names: {sorted(unknown)}.")

        def _fk_from_root(link: str) -> np.ndarray:
            T_acc = np.eye(4, dtype=np.float64)
            for spec in self.chain_from_root(link):
                T_j = make_se3(rpy_to_rotmat(*spec.origin_rpy), spec.origin_xyz)
                val = self._resolve_joint_value(spec.name, q_vals)
                if val != 0.0:
                    if spec.joint_type in ("revolute", "continuous"):
                        T_m = make_se3(axis_angle_to_rotmat(spec.axis, math.radians(val)), (0.0, 0.0, 0.0))
                        T_j = T_j @ T_m
                    elif spec.joint_type == "prismatic":
                        T_m = make_se3(np.eye(3, dtype=np.float64), spec.axis * val)
                        T_j = T_j @ T_m
                T_acc = T_acc @ T_j
            return T_acc

        T_root_target = _fk_from_root(target_link)
        if base_link is None or base_link == self.root_link:
            return T_root_target
        if base_link not in self.all_links:
            raise KeyError(f"Base link {base_link!r} not found in URDF.")
        return invert_se3(_fk_from_root(base_link)) @ T_root_target


def _parse_origin(elem: ET.Element | None) -> tuple[np.ndarray, np.ndarray]:
    xyz_str = elem.attrib.get("xyz", "0 0 0") if elem is not None else "0 0 0"
    rpy_str = elem.attrib.get("rpy", "0 0 0") if elem is not None else "0 0 0"
    xyz = np.array([float(v) for v in xyz_str.split()], dtype=np.float64)
    rpy = np.array([float(v) for v in rpy_str.split()], dtype=np.float64)
    if xyz.shape != (3,) or rpy.shape != (3,) or not (np.all(np.isfinite(xyz)) and np.all(np.isfinite(rpy))):
        raise ValueError(f"Malformed URDF origin xyz={xyz_str!r}, rpy={rpy_str!r}.")
    return xyz, rpy


def load_urdf_kinematics(urdf_path: Path | str) -> UrdfKinematics:
    """解析 URDF 文件的连杆运动学树（含 ``<mimic>``、限位与视觉网格），返回可复用对象。"""
    path = Path(urdf_path).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"URDF file not found: {path}")
    tree = ET.parse(path)
    root = tree.getroot()

    joints_by_child: dict[str, JointSpec] = {}
    joints_by_name: dict[str, JointSpec] = {}
    parents: set[str] = set()
    link_names: set[str] = set()
    visual_meshes: dict[str, tuple[VisualMeshSpec, ...]] = {}

    for link_el in root.findall("link"):
        lname = link_el.attrib["name"]
        link_names.add(lname)
        specs: list[VisualMeshSpec] = []
        for vis in link_el.findall("visual"):
            mesh_el = vis.find("geometry/mesh")
            if mesh_el is None or "filename" not in mesh_el.attrib:
                continue
            raw_fn = mesh_el.attrib["filename"]
            resolved_mesh = (path.parent / raw_fn).resolve() if not raw_fn.startswith("package://") else Path(raw_fn)
            v_xyz, v_rpy = _parse_origin(vis.find("origin"))
            color_el = vis.find("material/color")
            rgba: tuple[float, float, float, float] | None = None
            if color_el is not None and "rgba" in color_el.attrib:
                parts = [float(v) for v in color_el.attrib["rgba"].split()]
                if len(parts) == 4 and all(math.isfinite(v) for v in parts):
                    rgba = (parts[0], parts[1], parts[2], parts[3])
            specs.append(
                VisualMeshSpec(
                    link_name=lname,
                    mesh_filename=raw_fn,
                    mesh_path=resolved_mesh,
                    origin_xyz=v_xyz,
                    origin_rpy=v_rpy,
                    color_rgba=rgba,
                )
            )
        if specs:
            visual_meshes[lname] = tuple(specs)

    for j in root.findall("joint"):
        name = j.attrib["name"]
        jtype = j.attrib["type"]
        parent_el = j.find("parent")
        child_el = j.find("child")
        if parent_el is None or child_el is None:
            raise ValueError(f"URDF joint {name!r} missing <parent> or <child>.")
        parent = parent_el.attrib["link"]
        child = child_el.attrib["link"]
        xyz, rpy = _parse_origin(j.find("origin"))
        ax_el = j.find("axis")
        axis = np.array(
            [float(v) for v in (ax_el.attrib.get("xyz", "0 0 0") if ax_el is not None else "0 0 0").split()],
            dtype=np.float64,
        )
        mimic_el = j.find("mimic")
        mimic_joint = mimic_el.attrib["joint"] if mimic_el is not None else None
        mimic_mult = float(mimic_el.attrib.get("multiplier", "1.0")) if mimic_el is not None else 1.0
        mimic_off = float(mimic_el.attrib.get("offset", "0.0")) if mimic_el is not None else 0.0
        lim_el = j.find("limit")
        lower = float(lim_el.attrib.get("lower", str(-math.pi))) if lim_el is not None else -math.pi
        upper = float(lim_el.attrib.get("upper", str(math.pi))) if lim_el is not None else math.pi
        vel_lim = float(lim_el.attrib.get("velocity", "10.0")) if lim_el is not None else 10.0
        eff_lim = float(lim_el.attrib.get("effort", "0.0")) if lim_el is not None else 0.0
        spec = JointSpec(
            name=name,
            joint_type=jtype,
            parent=parent,
            child=child,
            origin_xyz=xyz,
            origin_rpy=rpy,
            axis=axis,
            mimic_joint=mimic_joint,
            mimic_multiplier=mimic_mult,
            mimic_offset=mimic_off,
            lower=lower,
            upper=upper,
            velocity_limit=vel_lim,
            effort_limit=eff_lim,
        )
        joints_by_child[child] = spec
        joints_by_name[name] = spec
        parents.add(parent)

    roots = sorted((parents | link_names) - set(joints_by_child.keys()))
    if len(roots) != 1:
        raise ValueError(f"Expected exactly 1 URDF root link, found {roots}.")
    root_link = roots[0]
    all_links = frozenset({root_link} | set(joints_by_child.keys()) | link_names)
    known_joints = frozenset(joints_by_name.keys())
    return UrdfKinematics(
        root_link=root_link,
        joints_by_child=joints_by_child,
        joints_by_name=joints_by_name,
        all_links=all_links,
        known_joints=known_joints,
        visual_meshes=visual_meshes,
        urdf_path=path,
    )


def compute_urdf_fk(
    urdf_path: Path | str,
    target_link: str,
    joint_values_deg: Mapping[str, float] | None = None,
    *,
    base_link: str | None = None,
) -> np.ndarray:
    """一次性解析 URDF 并计算 ``base_link`` 到 ``target_link`` 的 4x4 正运动学矩阵。"""
    return load_urdf_kinematics(urdf_path).fk(target_link, joint_values_deg, base_link=base_link)


def compute_urdf_head_camera_pose(
    urdf_path: Path | str,
    neck_deg: Any = (0.0, 0.0, 0.0),
    *,
    camera_link: str = DEFAULT_CAMERA_LINK,
    base_link: str = DEFAULT_BASE_LINK,
    extra_joints_deg: Mapping[str, float] | None = None,
    kin: UrdfKinematics | None = None,
) -> np.ndarray:
    """基于 URDF 计算 AutoLife 310 前额头部相机 OpenCV 光学系位姿 ``T_{B <- C_robot}(q_neck)``。

    关键物理约定：
    - 使用精确常量旋转 ``R_{link <- C_robot} = R_z(+90 deg)``，使 ``+X_C=右``、``+Y_C=下``、``+Z_C=前``；
    - 严禁对颈部角度做 URDF 软限位裁剪（实机 ``Joint_Neck_Pitch = -46.763 deg`` 超过 URDF ``-45 deg`` 限位）。
    """
    nk = as_float_array(neck_deg, (3,), "neck_deg")
    if kin is None:
        up = Path(urdf_path).resolve()
        if not up.is_file():
            raise FileNotFoundError(f"AutoLife URDF not found: {up}")
        kin = load_urdf_kinematics(up)

    q_map: dict[str, float] = {}
    if extra_joints_deg is not None:
        if not isinstance(extra_joints_deg, Mapping):
            raise ValueError(f"extra_joints_deg must be a mapping, got {type(extra_joints_deg).__name__}.")
        for k, v in extra_joints_deg.items():
            q_map[str(k)] = as_finite_float(v, f"extra_joints_deg[{k!r}]")
    for jname, val in zip(AUTOLIFE_NECK_JOINTS, nk):
        q_map[jname] = float(val)

    T_B_link = kin.fk(camera_link, q_map, base_link=base_link)
    T_link_opt = make_se3(AUTOLIFE_R_LINK_FROM_OPTICAL, (0.0, 0.0, 0.0))
    return validate_se3(T_B_link @ T_link_opt)


__all__ = [
    "DEFAULT_BASE_LINK",
    "DEFAULT_CAMERA_LINK",
    "JointSpec",
    "UrdfJointSpec",
    "UrdfKinematics",
    "VisualMeshSpec",
    "compute_urdf_fk",
    "compute_urdf_head_camera_pose",
    "load_urdf_kinematics",
]
