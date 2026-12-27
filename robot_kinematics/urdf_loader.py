"""通用 URDF 连杆运动学树、视觉网格索引、``<mimic>`` 关节传播 FK 与相机光学系位姿求解。"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from pathlib import Path
from typing import Mapping, Sequence
import xml.etree.ElementTree as ET

import numpy as np

from se3_math.axis_angle import axis_angle_to_rotmat
from se3_math.euler_rpy import rpy_to_rotmat
from se3_math.rotation_matrix import validate_rotation_matrix
from se3_math.se3_transform import invert_validated_se3, make_se3, validate_se3
from se3_math.validators import as_finite_float, as_finite_vec, as_real_numeric_array


@dataclass(frozen=True)
class JointSpec:
    """URDF 单个关节的运动学拓扑、``<mimic>`` 线性耦合与物理限位规格。"""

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


@dataclass(frozen=True)
class VisualMeshSpec:
    """URDF ``<link><visual>`` 中的网格路径、局部安装原点与可选材质颜色。"""

    link_name: str
    mesh_filename: str
    mesh_path: Path
    origin_xyz: np.ndarray
    origin_rpy: np.ndarray
    color_rgba: tuple[float, float, float, float] | None = None


@dataclass(frozen=True)
class UrdfKinematics:
    """可复用的通用 URDF 连杆树正运动学求解器（自动传播 ``<mimic>`` 从动关节）。"""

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
        q_vals: Mapping[str, float | np.ndarray],
        *,
        _visited: frozenset[str] = frozenset(),
    ) -> float | np.ndarray:
        """解析关节当前位置（旋转关节：度；平移关节：米），沿 ``<mimic>`` 链递归传播并检测环路。"""
        if joint_name in q_vals:
            return q_vals[joint_name]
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
        return self.chain_between(target_link)

    def chain_between(self, target_link: str, *, base_link: str | None = None) -> list[JointSpec]:
        """返回从祖先 ``base_link``（默认根节点）到后代 ``target_link`` 的有序关节列表。"""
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

    @staticmethod
    def _local_transform(spec: JointSpec, val: float) -> np.ndarray:
        T_j = make_se3(rpy_to_rotmat(*spec.origin_rpy), spec.origin_xyz)
        if val != 0.0:
            if spec.joint_type in ("revolute", "continuous"):
                T_m = make_se3(axis_angle_to_rotmat(spec.axis, math.radians(val)), (0.0, 0.0, 0.0))
                T_j = T_j @ T_m
            elif spec.joint_type == "prismatic":
                ax_norm = float(np.linalg.norm(spec.axis))
                if ax_norm <= 1e-12:
                    raise ValueError(f"Prismatic joint {spec.name!r} has zero axis norm.")
                T_m = make_se3(np.eye(3, dtype=np.float64), (spec.axis / ax_norm) * val)
                T_j = T_j @ T_m
        return T_j

    def fk_trajectory(
        self,
        target_links: Sequence[str],
        joint_values_deg: Mapping[str, Sequence[float] | np.ndarray],
        *,
        base_link: str | None = None,
    ) -> dict[str, np.ndarray]:
        """对共同祖先下的目标连杆计算 (F,4,4) 轨迹，复用公共支链和重复的关节值。"""
        q = {k: as_real_numeric_array(v, k, ndim=1) for k, v in joint_values_deg.items()}
        unknown = q.keys() - self.known_joints
        if unknown:
            raise KeyError(f"Unknown URDF joint names: {sorted(unknown)}.")
        lengths = {len(v) for v in q.values()}
        if len(lengths) != 1 or 0 in lengths:
            raise ValueError("Joint trajectories must have equal nonzero length.")
        n = lengths.pop()
        base = self.root_link if base_link is None else base_link
        poses = {base: np.broadcast_to(np.eye(4), (n, 4, 4))}
        for name in target_links:
            for joint in self.chain_between(name, base_link=base):
                if joint.child in poses:
                    continue
                values = self._resolve_joint_value(joint.name, q)
                unique, index = np.unique(np.broadcast_to(values, (n,)), return_inverse=True)
                local = np.stack([self._local_transform(joint, float(v)) for v in unique])
                poses[joint.child] = poses[joint.parent] @ local[index]
        return {name: poses[name] for name in target_links}

    def fk(
        self,
        target_link: str,
        joint_values_deg: Mapping[str, float] | None = None,
        *,
        base_link: str | None = None,
    ) -> np.ndarray:
        """计算 ``base_link``（默认根节点）到 ``target_link`` 的 4x4 ``SE(3)`` 正运动学矩阵。

        不对输入关节角执行 URDF 软限位截断，以忠实还原实测关节编码器遥测位姿。
        """
        if target_link not in self.all_links:
            raise KeyError(f"Target link {target_link!r} not found in URDF.")
        if joint_values_deg is None:
            validated_q: dict[str, float] = {}
        else:
            if not isinstance(joint_values_deg, Mapping):
                raise ValueError(
                    f"joint_values_deg must be a mapping, got {type(joint_values_deg).__name__}."
                )
            unknown = set(joint_values_deg.keys()) - self.known_joints
            if unknown:
                raise KeyError(f"Unknown URDF joint names: {sorted(unknown)}.")
            validated_q = {
                str(k): as_finite_float(v, f"joint_values_deg[{k!r}]")
                for k, v in joint_values_deg.items()
            }

        def _eval_chain(chain: list[JointSpec]) -> np.ndarray:
            T_acc = np.eye(4, dtype=np.float64)
            for spec in chain:
                val = self._resolve_joint_value(spec.name, validated_q)
                T_j = self._local_transform(spec, float(val))
                T_acc = T_acc @ T_j
            return validate_se3(T_acc)

        try:
            chain = self.chain_between(target_link, base_link=base_link)
        except ValueError:
            # 跨支链时不存在直接祖先路径，需经根节点求相对位姿。
            if base_link is None or base_link == self.root_link:
                raise
        else:
            return _eval_chain(chain)
        T_root_target = _eval_chain(self.chain_from_root(target_link))
        T_root_base = _eval_chain(self.chain_from_root(base_link))
        return validate_se3(invert_validated_se3(T_root_base) @ T_root_target)


def _parse_vec3_attr(raw_str: str, label: str) -> np.ndarray:
    parts = raw_str.split()
    if len(parts) != 3:
        raise ValueError(f"Malformed URDF {label}={raw_str!r}: expected 3 numeric tokens.")
    try:
        vals = [float(v) for v in parts]
    except ValueError as exc:
        raise ValueError(f"Malformed URDF {label}={raw_str!r}: {exc}") from exc
    return as_finite_vec(vals, 3, label, read_only=True)


def _parse_origin(elem: ET.Element | None) -> tuple[np.ndarray, np.ndarray]:
    xyz_str = elem.attrib.get("xyz", "0 0 0") if elem is not None else "0 0 0"
    rpy_str = elem.attrib.get("rpy", "0 0 0") if elem is not None else "0 0 0"
    return _parse_vec3_attr(xyz_str, "origin.xyz"), _parse_vec3_attr(rpy_str, "origin.rpy")


def _mesh_specs(link_el: ET.Element, path: Path, tag: str) -> tuple[VisualMeshSpec, ...]:
    lname = link_el.attrib["name"]
    specs: list[VisualMeshSpec] = []
    for vis in link_el.findall(tag):
        mesh_el = vis.find("geometry/mesh")
        if mesh_el is None or "filename" not in mesh_el.attrib:
            if tag == "collision":
                raise ValueError(f"Unsupported collision geometry on {lname!r}.")
            continue
        if tag == "collision":
            scale = _parse_vec3_attr(mesh_el.get("scale", "1 1 1"), "mesh.scale")
            if (not np.array_equal(scale, np.ones(3)) or len(vis.findall("geometry")) != 1
                    or len(vis.findall("geometry/*")) != 1):
                raise ValueError(f"Expected a single unscaled collision mesh on {lname!r}.")
        raw_fn = mesh_el.attrib["filename"]
        resolved_mesh = (
            (path.parent / raw_fn).resolve() if not raw_fn.startswith("package://") else Path(raw_fn)
        )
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
    return tuple(specs)


def load_collision_meshes(urdf_path: Path | str) -> dict[str, tuple[VisualMeshSpec, ...]]:
    """只读显式碰撞网格，遇到未支持的几何体或非单位缩放即停止。"""
    path = Path(urdf_path).resolve()
    return {
        link.attrib["name"]: _mesh_specs(link, path, "collision")
        for link in ET.parse(path).findall("link") if link.find("collision") is not None
    }


def load_urdf_kinematics(urdf_path: Path | str | UrdfKinematics) -> UrdfKinematics:
    """解析 URDF 文件的连杆运动学树（含 ``<mimic>``、限位与视觉网格），返回不可变求解器对象。"""
    if isinstance(urdf_path, UrdfKinematics):
        return urdf_path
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
        specs = _mesh_specs(link_el, path, "visual")
        if specs:
            visual_meshes[lname] = specs

    for j in root.findall("joint"):
        name = j.attrib["name"]
        jtype = j.attrib["type"]
        parent_el = j.find("parent")
        child_el = j.find("child")
        if parent_el is None or child_el is None:
            raise ValueError(f"URDF joint {name!r} missing <parent> or <child>.")
        parent = parent_el.attrib["link"]
        child = child_el.attrib["link"]
        if child in joints_by_child:
            raise ValueError(f"Duplicate parent joints targeting child link {child!r} in {path}.")
        xyz, rpy = _parse_origin(j.find("origin"))
        ax_el = j.find("axis")
        default_axis = "0 0 0" if jtype == "fixed" else "1 0 0"
        axis_raw = ax_el.attrib.get("xyz", default_axis) if ax_el is not None else default_axis
        axis = _parse_vec3_attr(axis_raw, f"joint[{name!r}].axis")
        mimic_el = j.find("mimic")
        mimic_joint = mimic_el.attrib["joint"] if mimic_el is not None else None
        mimic_mult = (
            as_finite_float(float(mimic_el.attrib.get("multiplier", "1.0")), f"joint[{name!r}].mimic_multiplier")
            if mimic_el is not None
            else 1.0
        )
        mimic_off = (
            as_finite_float(float(mimic_el.attrib.get("offset", "0.0")), f"joint[{name!r}].mimic_offset")
            if mimic_el is not None
            else 0.0
        )
        lim_el = j.find("limit")
        lower = (
            as_finite_float(float(lim_el.attrib.get("lower", str(-math.pi))), f"joint[{name!r}].lower")
            if lim_el is not None
            else -math.pi
        )
        upper = (
            as_finite_float(float(lim_el.attrib.get("upper", str(math.pi))), f"joint[{name!r}].upper")
            if lim_el is not None
            else math.pi
        )
        vel_lim = (
            as_finite_float(float(lim_el.attrib.get("velocity", "10.0")), f"joint[{name!r}].velocity")
            if lim_el is not None
            else 10.0
        )
        eff_lim = (
            as_finite_float(float(lim_el.attrib.get("effort", "0.0")), f"joint[{name!r}].effort")
            if lim_el is not None
            else 0.0
        )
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


def compute_urdf_camera_optical_pose(
    urdf_or_kin: Path | str | UrdfKinematics,
    joint_angles_deg: Mapping[str, float],
    *,
    camera_link: str,
    base_link: str,
    R_link_from_optical: np.ndarray,
) -> np.ndarray:
    """基于 URDF 计算任意相机连杆挂载的光学系位姿 ``T_{base <- optical}``。

    调用方显式注入 ``camera_link``、``base_link`` 与 ``R_{link <- optical}`` 旋转矩阵；
    关节角原样送入正运动学，不执行 URDF 软限位裁剪。
    """
    if not isinstance(urdf_or_kin, (UrdfKinematics, Path, str)):
        raise ValueError(f"urdf_or_kin must be a path or UrdfKinematics, got {type(urdf_or_kin).__name__}.")
    kin = load_urdf_kinematics(urdf_or_kin)
    if not isinstance(joint_angles_deg, Mapping):
        raise ValueError(
            f"joint_angles_deg must be a mapping, got {type(joint_angles_deg).__name__}."
        )
    if not isinstance(camera_link, str) or not camera_link.strip():
        raise ValueError(f"camera_link must be a non-empty string, got {camera_link!r}.")
    if not isinstance(base_link, str) or not base_link.strip():
        raise ValueError(f"base_link must be a non-empty string, got {base_link!r}.")

    R_opt = validate_rotation_matrix(R_link_from_optical)
    T_base_link = kin.fk(camera_link, joint_angles_deg, base_link=base_link)
    T_link_opt = make_se3(R_opt, (0.0, 0.0, 0.0))
    return validate_se3(T_base_link @ T_link_opt)


__all__ = [
    "JointSpec",
    "UrdfKinematics",
    "VisualMeshSpec",
    "compute_urdf_camera_optical_pose",
    "compute_urdf_fk",
    "load_collision_meshes",
    "load_urdf_kinematics",
]
