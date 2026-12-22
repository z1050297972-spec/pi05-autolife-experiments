"""AutoLife S2 URDF 运动学树解析（含 <mimic> 传播正运动学）与二进制 STL 网格读取。"""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
import struct
import xml.etree.ElementTree as ET

import numpy as np

from common.geometry import axis_angle_to_rotmat, rpy_to_rotmat


@dataclass(frozen=True)
class UrdfJointSpec:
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


@dataclass(frozen=True)
class UrdfKinematics:
    root_link: str
    joints_by_child: dict[str, UrdfJointSpec]
    joints_by_name: dict[str, UrdfJointSpec]
    all_links: frozenset[str]
    known_joints: frozenset[str]

    def _resolve_joint_value(self, joint_name: str, q_vals: dict[str, float]) -> float:
        """解析关节当前值（旋转关节单位：度；平移关节单位：米），自动沿 <mimic> 链传播。"""
        if joint_name in q_vals:
            val = float(q_vals[joint_name])
            if not math.isfinite(val):
                raise ValueError(f"Non-finite joint value for {joint_name!r}: {q_vals[joint_name]}.")
            return val
        spec = self.joints_by_name[joint_name]
        if spec.mimic_joint is None:
            return 0.0
        master_val = self._resolve_joint_value(spec.mimic_joint, q_vals)
        offset = math.degrees(spec.mimic_offset) if spec.joint_type in ("revolute", "continuous") else spec.mimic_offset
        return spec.mimic_multiplier * master_val + offset

    def fk(
        self,
        target_link: str,
        joint_values_deg: dict[str, float] | None = None,
        *,
        base_link: str | None = None,
    ) -> np.ndarray:
        """计算 base_link（默认根节点）到 target_link 的 4x4 正运动学矩阵。"""
        if target_link not in self.all_links:
            raise KeyError(f"Target link {target_link!r} not found in URDF.")
        q_vals = joint_values_deg or {}
        unknown = set(q_vals.keys()) - self.known_joints
        if unknown:
            raise KeyError(f"Unknown URDF joint names: {sorted(unknown)}.")

        def _fk_from_root(link: str) -> np.ndarray:
            chain: list[UrdfJointSpec] = []
            cur = link
            while cur != self.root_link:
                spec = self.joints_by_child[cur]
                chain.append(spec)
                cur = spec.parent
            T_acc = np.eye(4, dtype=np.float64)
            for spec in reversed(chain):
                T_j = np.eye(4, dtype=np.float64)
                T_j[:3, :3] = rpy_to_rotmat(*spec.origin_rpy)
                T_j[:3, 3] = spec.origin_xyz
                val = self._resolve_joint_value(spec.name, q_vals)
                if val != 0.0:
                    if spec.joint_type in ("revolute", "continuous"):
                        T_m = np.eye(4, dtype=np.float64)
                        T_m[:3, :3] = axis_angle_to_rotmat(spec.axis, math.radians(val))
                        T_j = T_j @ T_m
                    elif spec.joint_type == "prismatic":
                        T_m = np.eye(4, dtype=np.float64)
                        T_m[:3, 3] = spec.axis * val
                        T_j = T_j @ T_m
                T_acc = T_acc @ T_j
            return T_acc

        T_root_target = _fk_from_root(target_link)
        if base_link is None or base_link == self.root_link:
            return T_root_target
        if base_link not in self.all_links:
            raise KeyError(f"Base link {base_link!r} not found in URDF.")
        return np.linalg.inv(_fk_from_root(base_link)) @ T_root_target


def load_urdf_kinematics(urdf_path: Path) -> UrdfKinematics:
    """解析 URDF 文件的连杆运动学树（含 mimic 耦合关节），返回可复用的 UrdfKinematics 对象。"""
    tree = ET.parse(urdf_path)
    root = tree.getroot()
    joints_by_child: dict[str, UrdfJointSpec] = {}
    joints_by_name: dict[str, UrdfJointSpec] = {}
    parents: set[str] = set()
    for j in root.findall("joint"):
        name = j.attrib["name"]
        jtype = j.attrib["type"]
        parent = j.find("parent").attrib["link"]  # type: ignore[union-attr]
        child = j.find("child").attrib["link"]  # type: ignore[union-attr]
        orig = j.find("origin")
        xyz = np.array(
            [float(v) for v in (orig.attrib.get("xyz", "0 0 0") if orig is not None else "0 0 0").split()],
            dtype=np.float64,
        )
        rpy = np.array(
            [float(v) for v in (orig.attrib.get("rpy", "0 0 0") if orig is not None else "0 0 0").split()],
            dtype=np.float64,
        )
        ax_el = j.find("axis")
        axis = np.array(
            [float(v) for v in (ax_el.attrib.get("xyz", "0 0 0") if ax_el is not None else "0 0 0").split()],
            dtype=np.float64,
        )
        mimic_el = j.find("mimic")
        mimic_joint = mimic_el.attrib["joint"] if mimic_el is not None else None
        mimic_mult = float(mimic_el.attrib.get("multiplier", "1.0")) if mimic_el is not None else 1.0
        mimic_off = float(mimic_el.attrib.get("offset", "0.0")) if mimic_el is not None else 0.0
        spec = UrdfJointSpec(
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
        )
        joints_by_child[child] = spec
        joints_by_name[name] = spec
        parents.add(parent)
    roots = sorted(parents - set(joints_by_child.keys()))
    if len(roots) != 1:
        raise ValueError(f"Expected exactly 1 URDF root link, found {roots}.")
    root_link = roots[0]
    all_links = frozenset({root_link} | set(joints_by_child.keys()))
    known_joints = frozenset(joints_by_name.keys())
    return UrdfKinematics(
        root_link=root_link,
        joints_by_child=joints_by_child,
        joints_by_name=joints_by_name,
        all_links=all_links,
        known_joints=known_joints,
    )


def compute_urdf_fk(
    urdf_path: Path,
    target_link: str,
    joint_values_deg: dict[str, float] | None = None,
    *,
    base_link: str | None = None,
) -> np.ndarray:
    """一次性解析 URDF 并计算 base_link 到 target_link 的 4x4 正运动学矩阵。"""
    return load_urdf_kinematics(urdf_path).fk(target_link, joint_values_deg, base_link=base_link)


def read_binary_stl_vertices(stl_path: Path) -> np.ndarray:
    """读取二进制 STL 网格顶点数组，返回形状为 (N, 3) 的 float64 坐标。"""
    data = stl_path.read_bytes()
    if len(data) < 84:
        raise ValueError(f"STL file too short: {stl_path}")
    n_tri = struct.unpack("<I", data[80:84])[0]
    expected_bytes = 84 + 50 * n_tri
    if len(data) != expected_bytes:
        raise ValueError(
            f"Unsupported or corrupted binary STL {stl_path}: size={len(data)}, expected={expected_bytes}."
        )
    dtype = np.dtype([("n", "<3f4"), ("v1", "<3f4"), ("v2", "<3f4"), ("v3", "<3f4"), ("attr", "<u2")])
    tris = np.frombuffer(data[84:], dtype=dtype, count=n_tri)
    return np.vstack([tris["v1"], tris["v2"], tris["v3"]]).astype(np.float64)


def read_binary_stl_triangles(stl_path: Path) -> np.ndarray:
    """读取二进制 STL 的全部三角形顶点，返回 shape=(N_tri, 3, 3) float64（米）。"""
    raw = Path(stl_path).read_bytes()
    if len(raw) < 84:
        raise ValueError(f"STL file too small ({len(raw)} bytes): {stl_path}")
    tri_count = struct.unpack_from("<I", raw, 80)[0]
    expected_bytes = 84 + tri_count * 50
    if len(raw) != expected_bytes:
        raise ValueError(
            f"Unsupported or corrupt binary STL {stl_path}: expected {expected_bytes} bytes, got {len(raw)}."
        )
    if tri_count == 0:
        raise ValueError(f"STL contains zero triangles: {stl_path}")
    # 二进制 STL 每条记录 50 字节：3 float normal + 9 float vertices + 2 byte attr
    rec_dtype = np.dtype([("normal", "<3f4"), ("verts", "<9f4"), ("attr", "<u2")])
    records = np.frombuffer(raw, dtype=rec_dtype, offset=84, count=tri_count)
    tris = records["verts"].reshape(tri_count, 3, 3).astype(np.float64)
    if not np.all(np.isfinite(tris)):
        raise ValueError(f"Non-finite vertex coordinates in STL: {stl_path}")
    return tris
