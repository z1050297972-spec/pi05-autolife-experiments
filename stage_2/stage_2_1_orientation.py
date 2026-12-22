#!/usr/bin/env python3
"""Stage 2.1: 末端三轴朝向统一（松灵 Pika 与 AutoLife 310 -> 规范朝向系 E*）。

本模块严格聚焦【末端旋转朝向对齐 R】，不混入刚体平移偏移（留待 Stage 2.2）：
- 规范夹爪朝向系 E* 定义（右手定则）：
    +X（红）：沿夹爪指向正前方
    +Y（绿）：沿两指开合连线指向正左方
    +Z（蓝）：夹爪正上方（+X × +Y = +Z）
- 矩阵符号约定：
    R_{A <- B} 表示坐标系 B 的三根基轴在参考系 A 下的列向量矩阵，
    满足链式右乘对齐：R_{A <- E*} = R_{A <- B} @ R_{B <- E*}。
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import itertools
import json
import math
from pathlib import Path
import struct
from typing import Any, Literal
import xml.etree.ElementTree as ET

import numpy as np

ArmSide = Literal["left", "right"]

# ---------------------------------------------------------------------------
# 已实证的硬件旋转外参常数（仅旋转部分，Stage 2.1 范围）
# ---------------------------------------------------------------------------

# 松灵 three_locator_node 二进制驱动内部在发布 /pika_pose_l, /pika_pose_r 前
# 已固定右乘 M_rot(roll=0, pitch=+70°, yaw=180°) 与 M_trans(+0.172, 0, -0.076)。
# 因此驱动输出的 pika_l / pika_r 标称朝向即为「+X前、+Y左、+Z上」（与 E* 同向）。
THREE_LOCATOR_BAKED_RPY_DEG: tuple[float, float, float] = (0.0, 70.0, 180.0)
THREE_LOCATOR_BAKED_TRANS_M: tuple[float, float, float] = (0.172, 0.0, -0.076)

R_PIKA_FROM_CANONICAL: np.ndarray = np.eye(3, dtype=np.float64)
R_PIKA_FROM_CANONICAL.setflags(write=False)

# Pika Sense 正面腕部 D405 相机光学系 C_w (+X右, +Y下, +Z前) -> 规范朝向 E* (+X前, +Y左, +Z上)
# 按列排成 R_{E* <- C_w}：+X_c=-Y_E, +Y_c=-Z_E, +Z_c=+X_E
R_CANONICAL_FROM_WRIST_OPTICAL: np.ndarray = np.array(
    [
        [0.0, 0.0, 1.0],
        [-1.0, 0.0, 0.0],
        [0.0, -1.0, 0.0],
    ],
    dtype=np.float64,
)
R_CANONICAL_FROM_WRIST_OPTICAL.setflags(write=False)

# AutoLife 310 (S2 / robot_v2_2.urdf) 左右手腕 Link_{Left,Right}_Wrist_Lower_to_Gripper：
#   +X_robot 沿手指正前方  -> 对应 E* 的 +X = [1, 0, 0]^T
#   +Z_robot 沿两指开合向左 -> 对应 E* 的 +Y = [0, 0, 1]^T
#   -Y_robot 为夹爪正上方  -> 对应 E* 的 +Z = [0, -1, 0]^T（满足右手定则 +X × +Y = +Z）
# 按列排成 R_{robot <- E*} = Rx(+90°)。左右手腕局部轴向一致。
R_AUTOLIFE_FROM_CANONICAL: np.ndarray = np.array(
    [
        [1.0, 0.0, 0.0],
        [0.0, 0.0, -1.0],
        [0.0, 1.0, 0.0],
    ],
    dtype=np.float64,
)
R_AUTOLIFE_FROM_CANONICAL.setflags(write=False)

# AutoLife S2 ROS 2 关节反馈字段到 URDF 关节名的精确映射（见 void-cog/robots/autolife_s2/asset/test_pkl_actions.py）
AUTOLIFE_JOINT_GROUPS: dict[str, tuple[str, ...]] = {
    "leg_waist_joint_state": (
        "Joint_Ankle",
        "Joint_Knee",
        "Joint_Waist_Pitch",
        "Joint_Waist_Yaw",
    ),
    "left_arm_joint_state": (
        "Joint_Left_Shoulder_Inner",
        "Joint_Left_Shoulder_Outer",
        "Joint_Left_UpperArm",
        "Joint_Left_Elbow",
        "Joint_Left_Forearm",
        "Joint_Left_Wrist_Upper",
        "Joint_Left_Wrist_Lower",
    ),
    "right_arm_joint_state": (
        "Joint_Right_Shoulder_Inner",
        "Joint_Right_Shoulder_Outer",
        "Joint_Right_UpperArm",
        "Joint_Right_Elbow",
        "Joint_Right_Forearm",
        "Joint_Right_Wrist_Upper",
        "Joint_Right_Wrist_Lower",
    ),
    "neck_joint_state": (
        "Joint_Neck_Roll",
        "Joint_Neck_Pitch",
        "Joint_Neck_Yaw",
    ),
}


# ---------------------------------------------------------------------------
# 基础 SO(3) 数学原语（纯 NumPy，零外部依赖）
# ---------------------------------------------------------------------------


def validate_side(side: str) -> ArmSide:
    """校验左右臂标识，仅允许 'left' 或 'right'。"""
    if side not in ("left", "right"):
        raise ValueError(f"Unsupported arm side {side!r}; expected 'left' or 'right'.")
    return side  # type: ignore[return-value]


def validate_rotation_matrix(R: np.ndarray, *, atol: float = 1e-5) -> np.ndarray:
    """校验输入是否为合法 3x3 右手正交旋转矩阵 SO(3)，返回 float64 副本。"""
    arr = np.asarray(R, dtype=np.float64)
    if arr.shape != (3, 3):
        raise ValueError(f"Expected 3x3 rotation matrix, got shape {arr.shape}.")
    if not np.all(np.isfinite(arr)):
        raise ValueError("Rotation matrix contains non-finite values (NaN or Inf).")
    ortho_err = float(np.max(np.abs(arr.T @ arr - np.eye(3))))
    if ortho_err > atol:
        raise ValueError(f"Matrix is not orthonormal: max|R^T R - I| = {ortho_err:.3e} > {atol}.")
    det = float(np.linalg.det(arr))
    if abs(det - 1.0) > atol:
        raise ValueError(f"Matrix determinant must be +1 (proper rotation), got det = {det:.6f}.")
    return arr.copy()


def rpy_to_rotmat(roll: float, pitch: float, yaw: float) -> np.ndarray:
    """将欧拉角 (roll, pitch, yaw，弧度) 按外旋 XYZ / 内旋 ZYX (Rz @ Ry @ Rx) 转为 3x3 旋转矩阵。

    与 URDF <origin rpy="r p y"/> 及松灵 pika_ros 约定完全一致。
    """
    r, p, y = float(roll), float(pitch), float(yaw)
    if not (math.isfinite(r) and math.isfinite(p) and math.isfinite(y)):
        raise ValueError(f"Non-finite Euler angles: ({roll}, {pitch}, {yaw}).")
    cr, sr = math.cos(r), math.sin(r)
    cp, sp = math.cos(p), math.sin(p)
    cy, sy = math.cos(y), math.sin(y)
    return np.array(
        [
            [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
            [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
            [-sp, cp * sr, cp * cr],
        ],
        dtype=np.float64,
    )


def rotmat_to_rpy_deg(R: np.ndarray) -> tuple[float, float, float]:
    """将 3x3 旋转矩阵分解为外旋 XYZ / 内旋 ZYX 欧拉角 (roll, pitch, yaw，度)。"""
    m = validate_rotation_matrix(R)
    sp = max(-1.0, min(1.0, -float(m[2, 0])))
    pitch = math.asin(sp)
    if abs(abs(sp) - 1.0) < 1e-12:
        roll = 0.0
        yaw = math.atan2(-float(m[0, 1]), float(m[1, 1]))
    else:
        roll = math.atan2(float(m[2, 1]), float(m[2, 2]))
        yaw = math.atan2(float(m[1, 0]), float(m[0, 0]))
    return (math.degrees(roll), math.degrees(pitch), math.degrees(yaw))


def axis_angle_to_rotmat(axis: np.ndarray | tuple[float, float, float], angle_rad: float) -> np.ndarray:
    """使用罗德里格斯公式将单位转轴 + 转角（弧度）转为 3x3 旋转矩阵。"""
    theta = float(angle_rad)
    if not math.isfinite(theta):
        raise ValueError(f"Non-finite rotation angle: {angle_rad}.")
    if theta == 0.0:
        return np.eye(3, dtype=np.float64)
    a = np.asarray(axis, dtype=np.float64)
    if a.shape != (3,) or not np.all(np.isfinite(a)):
        raise ValueError(f"Axis must be a finite 3-vector, got {axis!r}.")
    norm = float(np.linalg.norm(a))
    if norm <= 1e-12:
        raise ValueError("Rotation axis norm is zero for a non-zero angle.")
    x, y, z = a / norm
    c = math.cos(theta)
    s = math.sin(theta)
    omc = 1.0 - c
    return np.array(
        [
            [c + x * x * omc, x * y * omc - z * s, x * z * omc + y * s],
            [y * x * omc + z * s, c + y * y * omc, y * z * omc - x * s],
            [z * x * omc - y * s, z * y * omc + x * s, c + z * z * omc],
        ],
        dtype=np.float64,
    )


def quat_xyzw_to_rotmat(quat_xyzw: np.ndarray | tuple[float, float, float, float]) -> np.ndarray:
    """将 [qx, qy, qz, qw] 四元数（同 AutoLife ROS 2 / scipy 顺序）转为 3x3 旋转矩阵。"""
    q = np.asarray(quat_xyzw, dtype=np.float64)
    if q.shape != (4,) or not np.all(np.isfinite(q)):
        raise ValueError(f"Quaternion must be a finite 4-vector [qx, qy, qz, qw], got {quat_xyzw!r}.")
    norm = float(np.linalg.norm(q))
    if norm <= 1e-12:
        raise ValueError("Quaternion norm is zero.")
    x, y, z, w = q / norm
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def rotmat_to_quat_xyzw(R: np.ndarray) -> np.ndarray:
    """使用 Shepperd 数值稳定算法将 3x3 旋转矩阵转为单位四元数 [qx, qy, qz, qw]。"""
    m = validate_rotation_matrix(R)
    trace = m[0, 0] + m[1, 1] + m[2, 2]
    if trace > 0.0:
        s = 2.0 * math.sqrt(trace + 1.0)
        w = 0.25 * s
        x = (m[2, 1] - m[1, 2]) / s
        y = (m[0, 2] - m[2, 0]) / s
        z = (m[1, 0] - m[0, 1]) / s
    elif m[0, 0] >= m[1, 1] and m[0, 0] >= m[2, 2]:
        s = 2.0 * math.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2])
        w = (m[2, 1] - m[1, 2]) / s
        x = 0.25 * s
        y = (m[0, 1] + m[1, 0]) / s
        z = (m[0, 2] + m[2, 0]) / s
    elif m[1, 1] >= m[2, 2]:
        s = 2.0 * math.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2])
        w = (m[0, 2] - m[2, 0]) / s
        x = (m[0, 1] + m[1, 0]) / s
        y = 0.25 * s
        z = (m[1, 2] + m[2, 1]) / s
    else:
        s = 2.0 * math.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1])
        w = (m[1, 0] - m[0, 1]) / s
        x = (m[0, 2] + m[2, 0]) / s
        y = (m[1, 2] + m[2, 1]) / s
        z = 0.25 * s
    q = np.array([x, y, z, w], dtype=np.float64)
    q /= np.linalg.norm(q)
    return q


def _geodesic_angle_deg_unchecked(R_a: np.ndarray, R_b: np.ndarray) -> float:
    """内部高速 SO(3) 测地夹角（调用方已保证 R_a, R_b 为有效旋转矩阵）。"""
    R_err = R_a.T @ R_b
    sin_vec = 0.5 * np.array(
        [R_err[2, 1] - R_err[1, 2], R_err[0, 2] - R_err[2, 0], R_err[1, 0] - R_err[0, 1]],
        dtype=np.float64,
    )
    sin_theta = float(np.linalg.norm(sin_vec))
    cos_theta = 0.5 * (float(np.trace(R_err)) - 1.0)
    return math.degrees(math.atan2(sin_theta, cos_theta))


def geodesic_angle_deg(R_a: np.ndarray, R_b: np.ndarray) -> float:
    """计算两个 3x3 旋转矩阵之间的 SO(3) 真实 3D 最小夹角（单位：度）。

    采用 atan2(||vee(R_err - R_err^T)/2||, (tr(R_err) - 1)/2)，在 0° 和 180° 附近均保持满精度。
    """
    return _geodesic_angle_deg_unchecked(validate_rotation_matrix(R_a), validate_rotation_matrix(R_b))


def _octahedral_signed_permutations() -> list[tuple[str, np.ndarray]]:
    """生成 SO(3) 全部 24 个正交轴置换矩阵，用于非循环轴向唯一性检验。"""
    axes = "XYZ"
    perms: list[tuple[str, np.ndarray]] = []
    for perm in itertools.permutations(range(3)):
        for signs in itertools.product((-1, 1), repeat=3):
            M = np.zeros((3, 3), dtype=np.float64)
            for col_idx, (row_idx, sgn) in enumerate(zip(perm, signs)):
                M[row_idx, col_idx] = float(sgn)
            if np.linalg.det(M) > 0.5:
                name = ",".join(f"{'+' if sgn > 0 else '-'}{axes[row_idx]}" for row_idx, sgn in zip(perm, signs))
                perms.append((name, M))
    return perms


# ---------------------------------------------------------------------------
# Stage 2.1 核心朝向对齐接口
# ---------------------------------------------------------------------------


def get_pika_canonical_rotation(side: ArmSide) -> np.ndarray:
    """返回松灵 Pika 端常数旋转外参 R_{pika <- E*}（左右手标称值均为 I_3）。"""
    validate_side(side)
    return R_PIKA_FROM_CANONICAL.copy()


def get_autolife_canonical_rotation(side: ArmSide) -> np.ndarray:
    """返回 AutoLife 310 端常数旋转外参 R_{robot <- E*}（左右手均为 Rx(+90°)）。"""
    validate_side(side)
    return R_AUTOLIFE_FROM_CANONICAL.copy()


def pika_rot_to_canonical(R_world_pika: np.ndarray, side: ArmSide = "left") -> np.ndarray:
    """将 Pika 定位器发布的朝向 R_{W <- pika} 右乘对齐到规范指尖朝向 R_{W <- E*}。"""
    R_wp = validate_rotation_matrix(R_world_pika)
    return R_wp @ get_pika_canonical_rotation(side)


def canonical_rot_to_pika(R_world_canonical: np.ndarray, side: ArmSide = "left") -> np.ndarray:
    """将规范指尖朝向 R_{W <- E*} 还原为 Pika 坐标系朝向 R_{W <- pika}。"""
    R_we = validate_rotation_matrix(R_world_canonical)
    return R_we @ get_pika_canonical_rotation(side).T


def autolife_rot_to_canonical(R_base_robot: np.ndarray, side: ArmSide = "left") -> np.ndarray:
    """将 AutoLife 310 手腕朝向 R_{B <- robot} 右乘对齐到规范指尖朝向 R_{B <- E*}。"""
    R_br = validate_rotation_matrix(R_base_robot)
    return R_br @ get_autolife_canonical_rotation(side)


def canonical_rot_to_autolife(R_base_canonical: np.ndarray, side: ArmSide = "left") -> np.ndarray:
    """将规范指尖朝向 R_{B <- E*} 还原为 AutoLife 310 手腕朝向 R_{B <- robot}。"""
    R_be = validate_rotation_matrix(R_base_canonical)
    return R_be @ get_autolife_canonical_rotation(side).T


def apply_canonical_delta_rotation(
    R_base_robot: np.ndarray,
    delta_R_canonical: np.ndarray,
    side: ArmSide = "left",
) -> np.ndarray:
    """纯旋转相似变换：进 E* -> 叠加规范局部旋转增量 delta_R -> 退回 AutoLife 手腕。

    公式：R_{B <- robot}^{cmd} = R_{B <- robot} @ R_{robot <- E*} @ delta_R @ R_{robot <- E*}^T
    """
    R_br = validate_rotation_matrix(R_base_robot)
    dR = validate_rotation_matrix(delta_R_canonical)
    R_re = get_autolife_canonical_rotation(side)
    return R_br @ R_re @ dR @ R_re.T


# ---------------------------------------------------------------------------
# AutoLife URDF + STL 几何朝向验证（含 mimic 关节传播）& 真机反馈核对
# ---------------------------------------------------------------------------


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


def verify_autolife_urdf_orientation(urdf_path: Path) -> dict[str, Any]:
    """基于 AutoLife S2 URDF 与双指/腕相机 STL 网格，全面验证 R_{robot <- E*} = Rx(+90°)。"""
    urdf_path = Path(urdf_path).resolve()
    kin = load_urdf_kinematics(urdf_path)
    mesh_dir = (urdf_path.parent / "../meshes/robot_v2_2").resolve()
    q_reach = {"Joint_Left_Elbow": 90.0, "Joint_Right_Elbow": -90.0}

    results: dict[str, Any] = {
        "urdf_path": str(urdf_path),
        "R_robot_from_canonical": R_AUTOLIFE_FROM_CANONICAL.tolist(),
        "hardware_live_verification_status": "MODEL_ONLY",
        "arms": {},
    }

    for side in ("left", "right"):
        Side = side.capitalize()
        wrist_link = f"Link_{Side}_Wrist_Lower_to_Gripper"
        lf_link = f"Link_{Side}_Gripper_Left_Finger"
        rf_link = f"Link_{Side}_Gripper_Right_Finger"
        cam_link = f"Link_Camera_Gripper_{Side}"

        T_B_w_zero = kin.fk(wrist_link, base_link="Link_Zero_Point")
        T_B_w_reach = kin.fk(wrist_link, q_reach, base_link="Link_Zero_Point")
        R_B_E_zero = autolife_rot_to_canonical(T_B_w_zero[:3, :3], side=side)
        R_B_E_reach = autolife_rot_to_canonical(T_B_w_reach[:3, :3], side=side)

        def _mesh_center_in_wrist(link_name: str) -> np.ndarray:
            T_rel = kin.fk(link_name, base_link=wrist_link)
            pts = read_binary_stl_vertices(mesh_dir / f"{link_name}.STL")
            pts_w = (T_rel[:3, :3] @ pts.T).T + T_rel[:3, 3]
            return 0.5 * (pts_w.min(axis=0) + pts_w.max(axis=0))

        c_left = _mesh_center_in_wrist(lf_link)
        c_right = _mesh_center_in_wrist(rf_link)
        c_cam = _mesh_center_in_wrist(cam_link)
        c_mid = 0.5 * (c_left + c_right)

        # 由四连杆外/内铰链中点连线得到纯粹的夹爪前伸几何轴，再与 (左指 - 右指) 正交化
        p_out_mid = 0.5 * (
            kin.fk(f"Link_{Side}_Gripper", base_link=wrist_link)[:3, 3]
            + kin.fk(f"Link_{Side}_Gripper_Right_Outer_Knuckle", base_link=wrist_link)[:3, 3]
        )
        p_in_mid = 0.5 * (
            kin.fk(f"Link_{Side}_Gripper_Left_Inner_Knuckle", base_link=wrist_link)[:3, 3]
            + kin.fk(f"Link_{Side}_Gripper_Right_Inner_Knuckle", base_link=wrist_link)[:3, 3]
        )
        y_geom = c_left - c_right
        y_geom /= np.linalg.norm(y_geom)
        x_raw = p_in_mid - p_out_mid
        if float(np.dot(x_raw, c_mid - p_out_mid)) < 0.0:
            x_raw = -x_raw
        x_geom = x_raw - np.dot(x_raw, y_geom) * y_geom
        x_geom /= np.linalg.norm(x_geom)
        z_geom = np.cross(x_geom, y_geom)
        z_geom /= np.linalg.norm(z_geom)
        R_geom = np.column_stack([x_geom, y_geom, z_geom])

        cam_rel_E = R_AUTOLIFE_FROM_CANONICAL.T @ (c_cam - c_mid)

        results["arms"][side] = {
            "wrist_link": wrist_link,
            "q_zero_wrist_axes_in_base": T_B_w_zero[:3, :3].tolist(),
            "q_zero_canonical_axes_in_base": R_B_E_zero.tolist(),
            "q_reach_wrist_axes_in_base": T_B_w_reach[:3, :3].tolist(),
            "q_reach_canonical_axes_in_base": R_B_E_reach.tolist(),
            "q_reach_canonical_vs_base_I_deg": geodesic_angle_deg(R_B_E_reach, np.eye(3)),
            "finger_left_minus_right_in_wrist_m": (c_left - c_right).tolist(),
            "finger_left_minus_right_in_canonical_m": (R_AUTOLIFE_FROM_CANONICAL.T @ (c_left - c_right)).tolist(),
            "R_wrist_from_finger_geometry": R_geom.tolist(),
            "geom_derived_vs_Rx90_deg": geodesic_angle_deg(R_geom, R_AUTOLIFE_FROM_CANONICAL),
            "wrist_camera_offset_from_finger_mid_in_canonical_m": cam_rel_E.tolist(),
        }

    return results


def parse_autolife_joints_status(
    joints_payload: dict[str, Any],
    *,
    required_groups: tuple[str, ...] = (
        "leg_waist_joint_state",
        "left_arm_joint_state",
        "right_arm_joint_state",
    ),
) -> dict[str, float]:
    """将 /topic_arm_whole_body_and_gripper_current_joints_status_0_310 JSON 转为 URDF 关节角字典（度）。

    对所有影响双臂末端 FK 的必备关节组（腰腿 + 左臂 + 右臂）强制要求完整存在，拒绝非对象、非列表字符串或缺失补 0。
    """
    if not isinstance(joints_payload, dict):
        raise ValueError(f"Expected JSON object for joints status payload, got {type(joints_payload).__name__}.")
    q_deg: dict[str, float] = {}
    for field, names in AUTOLIFE_JOINT_GROUPS.items():
        grp = joints_payload.get(field)
        if grp is None:
            if field in required_groups:
                raise ValueError(f"Missing required joint group {field!r} in joints status payload.")
            continue
        if not isinstance(grp, dict) or "position" not in grp:
            raise ValueError(f"Malformed joint group {field!r}: expected dict with 'position'.")
        vals = grp["position"]
        if not isinstance(vals, (list, tuple)):
            raise ValueError(f"Field {field!r}.position must be a numeric array, got {type(vals).__name__}.")
        if len(vals) != len(names):
            raise ValueError(f"Field {field!r} expected {len(names)} joint values, got {len(vals)}.")
        for nm, v in zip(names, vals):
            if isinstance(v, bool) or not isinstance(v, (int, float)):
                raise ValueError(f"Non-numeric joint value for {nm!r}: {v!r}.")
            fv = float(v)
            if not math.isfinite(fv):
                raise ValueError(f"Non-finite joint value for {nm!r}: {v}.")
            q_deg[nm] = fv
    return q_deg


def autolife_sync_skew_sec(eef: dict[str, Any], joints: dict[str, Any]) -> float | None:
    """310 在两条消息中写入同一时基的秒数。无采样时间时不能用接收时刻替代。"""
    a, b = eef.get("timestamp"), joints.get("timestamp")
    if a is None or b is None:
        return None
    for t in (a, b):
        if isinstance(t, bool) or not isinstance(t, (int, float)) or not math.isfinite(t) or t <= 0:
            raise ValueError("Invalid AutoLife source timestamp (seconds).")
    return abs(a - b)


def verify_autolife_eef_feedback(
    eef_payload: dict[str, Any],
    *,
    urdf_path: Path | None = None,
    joints_payload: dict[str, Any] | None = None,
    fk_rot_tol_deg: float = 2.0,
    fk_pos_tol_mm: float = 1.0,
    flat_reach_tol_deg: float = 10.0,
    max_sync_skew_sec: float = 0.005,
) -> dict[str, Any]:
    """检查手腕 FK、模型夹爪轴与平伸条件。PASS 仅表示数值条件满足。

    即使平伸，ROS 反馈和 URDF 也不能独立测量实物夹爪的安装方向。
    """
    if not isinstance(eef_payload, dict):
        raise ValueError(f"Expected JSON object for EEF payload, got {type(eef_payload).__name__}.")
    if (joints_payload is not None) and (urdf_path is None):
        raise ValueError("urdf_path must be provided when joints_payload is supplied for FK verification.")
    for tol in (fk_rot_tol_deg, fk_pos_tol_mm, flat_reach_tol_deg, max_sync_skew_sec):
        if not math.isfinite(tol) or tol < 0:
            raise ValueError("Tolerances must be finite and non-negative.")
    kin = load_urdf_kinematics(urdf_path) if (urdf_path is not None and joints_payload is not None) else None
    q_deg = parse_autolife_joints_status(joints_payload) if (kin is not None and joints_payload is not None) else None
    geom = verify_autolife_urdf_orientation(urdf_path)["arms"] if kin is not None else {}
    skew = autolife_sync_skew_sec(eef_payload, joints_payload) if joints_payload is not None else None
    sync_status = "UNVERIFIED" if skew is None else ("PASS" if skew <= max_sync_skew_sec else "FAIL")

    arms_out: dict[str, Any] = {}
    for side in ("left", "right"):
        key = f"{side}_eef_pose"
        side_data = eef_payload.get(key)
        if not isinstance(side_data, dict):
            raise ValueError(f"Missing or malformed {key!r} in EEF payload.")
        raw_pos = side_data.get("position")
        raw_rot = side_data.get("rotation")
        if not isinstance(raw_pos, (list, tuple)) or any(isinstance(v, bool) or not isinstance(v, (int, float)) for v in raw_pos):
            raise ValueError(f"Invalid position array in {key!r}: {raw_pos!r}.")
        if not isinstance(raw_rot, (list, tuple)) or any(isinstance(v, bool) or not isinstance(v, (int, float)) for v in raw_rot):
            raise ValueError(f"Invalid rotation array in {key!r}: {raw_rot!r}.")
        pos = np.asarray(raw_pos, dtype=np.float64)
        if pos.shape != (3,) or not np.all(np.isfinite(pos)):
            raise ValueError(f"Invalid position in {key!r}: {raw_pos!r}.")
        R_br = quat_xyzw_to_rotmat(raw_rot)
        R_be = autolife_rot_to_canonical(R_br, side=side)
        flat_err_deg = _geodesic_angle_deg_unchecked(R_be, np.eye(3))
        flat_ok = flat_err_deg <= flat_reach_tol_deg
        entry: dict[str, Any] = {
            "position_m": pos.tolist(),
            "quat_xyzw": [float(v) for v in raw_rot],
            "R_base_robot": R_br.tolist(),
            "R_base_canonical": R_be.tolist(),
            "canonical_rpy_deg": [round(v, 3) for v in rotmat_to_rpy_deg(R_be)],
            "flat_reach_vs_I_deg": round(flat_err_deg, 4),
            "flat_reach_ok": flat_ok,
            "flat_reach_status": "FLAT_POSE" if flat_ok else "NON_FLAT_POSE",
            "fk_status": "UNVERIFIED",
            "geometry_status": "UNVERIFIED",
        }
        if kin is not None and q_deg is not None:
            wrist_link = f"Link_{side.capitalize()}_Wrist_Lower_to_Gripper"
            T_fk = kin.fk(wrist_link, q_deg, base_link="Link_Zero_Point")
            fk_rot_err = _geodesic_angle_deg_unchecked(R_br, T_fk[:3, :3])
            fk_pos_err_mm = float(np.linalg.norm(pos - T_fk[:3, 3]) * 1000.0)
            entry["urdf_fk_rot_err_deg"] = fk_rot_err
            entry["urdf_fk_pos_err_mm"] = fk_pos_err_mm
            entry["urdf_fk_rot_ok"] = fk_rot_err <= fk_rot_tol_deg
            entry["urdf_fk_pos_ok"] = fk_pos_err_mm <= fk_pos_tol_mm
            entry["fk_status"] = "PASS" if entry["urdf_fk_rot_ok"] and entry["urdf_fk_pos_ok"] else "FAIL"
            # 直接从两指及铰链推导参考轴。只对比手腕 R_br 与 FK 无法发现 E* 符号翻转。
            R_geom = np.asarray(geom[side]["R_wrist_from_finger_geometry"])
            geom_err = geodesic_angle_deg(R_be, R_br @ R_geom)
            entry["geometry_err_deg"] = geom_err
            entry["geometry_status"] = "PASS" if geom_err <= fk_rot_tol_deg else "FAIL"
        arms_out[side] = entry

    if kin is None:
        overall_status = "ORIENTATION_ONLY_UNVERIFIED_VS_FK"
    elif sync_status == "FAIL" or any(
        a["fk_status"] == "FAIL" or a["geometry_status"] == "FAIL" for a in arms_out.values()
    ):
        overall_status = "FAIL"
    elif sync_status != "PASS":
        overall_status = "PENDING_TIMESTAMPS"
    elif not all(a["flat_reach_ok"] for a in arms_out.values()):
        overall_status = "PENDING_FLAT_POSE"
    else:
        overall_status = "PASS"

    return {
        "overall_status": overall_status,
        "status_scope": "NUMERICAL_FLAT_POSE_CHECK",
        "physical_axes_status": "UNVERIFIED",
        "sync_status": sync_status,
        "source_skew_ms": None if skew is None else skew * 1000,
        "max_sync_skew_ms": max_sync_skew_sec * 1000,
        "fk_rot_tol_deg": fk_rot_tol_deg,
        "fk_pos_tol_mm": fk_pos_tol_mm,
        "flat_reach_tol_deg": flat_reach_tol_deg,
        "arms": arms_out,
    }


# ---------------------------------------------------------------------------
# Stage 1 计划匹配 + 上游不确定性显式汇总
# ---------------------------------------------------------------------------


def _select_episode_from_plan(plan: dict[str, Any], episode_dir: Path) -> dict[str, Any]:
    """按解析后的绝对路径精确匹配 Stage 1 筛选计划中的对应 episode（不做 basename 模糊回退）。"""
    episodes = plan.get("episodes")
    if not isinstance(episodes, list) or not episodes:
        raise ValueError("Filter plan contains no 'episodes' entries.")
    target_resolved = episode_dir.resolve()
    exact = [ep for ep in episodes if Path(ep["episode_dir"]).resolve() == target_resolved]
    if len(exact) != 1:
        avail = [ep.get("episode_dir") for ep in episodes]
        raise ValueError(f"Episode {target_resolved} not uniquely matched by resolved path in filter plan; available={avail}.")
    ep_rep = exact[0]
    seg_files = ep_rep.get("segment_matched_files")
    if not isinstance(seg_files, list) or not seg_files or sum(len(s.get("localization/pose/pika_l", [])) for s in seg_files) == 0:
        raise ValueError(f"Episode {target_resolved} has no retained segments in filter plan.")
    return ep_rep


def collect_upstream_uncertainty_warnings(
    episode_dir: Path,
    filter_plan_path: Path,
    extrinsics_yaml: Path | None = None,
) -> dict[str, Any]:
    """显式汇总 Stage 1 保留片段内残留跳变与头盔手眼标定误差，避免下游报告掩盖或夸大上游不确定性。"""
    plan = json.loads(Path(filter_plan_path).read_text(encoding="utf-8"))
    ep_rep = _select_episode_from_plan(plan, Path(episode_dir))
    kept_segments = ep_rep.get("kept_segments", [])
    pose_jump_breaks = ep_rep.get("pose_jump_breaks", [])

    def _inside_kept(frame_from: int, frame_to: int) -> bool:
        return any(int(seg["start"]) <= frame_from and frame_to < int(seg["end"]) for seg in kept_segments)

    raw_counts = {pr["channel"]: len(pr.get("jump_events", [])) for pr in ep_rep.get("pose_reports", [])}
    retained_residual_counts = {
        ch: sum(
            1
            for b in pose_jump_breaks
            if b.get("channel") == ch
            and not b.get("applied_split", False)
            and _inside_kept(int(b["frame_from"]), int(b["frame_to"]))
        )
        for ch in raw_counts
    }
    warnings_out: dict[str, Any] = {
        "stage1_verdict": ep_rep.get("verdict"),
        "stage1_verdict_reasons": list(ep_rep.get("verdict_reasons", [])),
        "stage1_raw_pose_jump_counts": raw_counts,
        "stage1_retained_residual_jump_counts": retained_residual_counts,
        "note_on_pika_axxb_independence": (
            "腕部 D405 RGB-D 的 AX=XB 独立朝向验证仅使用本手腕相机与本手定位器，"
            "完全不依赖 pika_h 头盔定位器与 ego_extrinsics.yaml，不受上述头部跳变与标定误差影响；"
            "但头部 RGB 画面 2D 投影可视化会叠加这些上游误差。"
        ),
    }
    if extrinsics_yaml is not None and Path(extrinsics_yaml).exists():
        import yaml

        ext = yaml.safe_load(Path(extrinsics_yaml).read_text(encoding="utf-8"))
        metrics = ext.get("T_tracker_to_camera_h_color_optical", {}).get("metrics", {})
        warnings_out["handeye_extrinsics_path"] = str(Path(extrinsics_yaml).resolve())
        warnings_out["handeye_quality_summary"] = ext.get("quality_summary")
        warnings_out["handeye_reproj_rmse_px"] = metrics.get("reproj_rmse_px")
        warnings_out["handeye_inlier_reproj_rmse_px"] = metrics.get("inlier_reproj_rmse_px")
        warnings_out["handeye_loocv_reproj_rmse_px"] = metrics.get("loocv_reproj_rmse_px")
    return warnings_out


def _load_pose_json(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """读取松灵单帧位姿 JSON，校验位置与旋转有限性，返回 (p_world[3], R_world_pika[3,3])。"""
    d = json.loads(path.read_text(encoding="utf-8"))
    p = np.array([float(d["x"]), float(d["y"]), float(d["z"])], dtype=np.float64)
    if not np.all(np.isfinite(p)):
        raise ValueError(f"Non-finite pose position in {path}: {p!r}.")
    R = rpy_to_rotmat(float(d["roll"]), float(d["pitch"]), float(d["yaw"]))
    return p, R


# ---------------------------------------------------------------------------
# Pika 非循环独立物理朝向验证：腕部 D405 RGB-D 手眼 AX = XB
# ---------------------------------------------------------------------------


def _rotmat_to_rotvec(R: np.ndarray) -> np.ndarray:
    """将有效 3x3 旋转矩阵映射为 SO(3) 旋转向量 (axis * angle_rad)。"""
    sin_vec = 0.5 * np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]], dtype=np.float64)
    sin_theta = float(np.linalg.norm(sin_vec))
    cos_theta = 0.5 * (float(np.trace(R)) - 1.0)
    theta = math.atan2(sin_theta, cos_theta)
    if theta < 1e-12:
        return np.zeros(3, dtype=np.float64)
    if sin_theta > 1e-8:
        return (theta / sin_theta) * sin_vec
    # 180° 奇异分支：取 R + I 最大范数列作为旋转轴
    B = R + np.eye(3, dtype=np.float64)
    col_norms = np.linalg.norm(B, axis=0)
    axis = B[:, int(np.argmax(col_norms))]
    return theta * (axis / np.linalg.norm(axis))


def _slerp_rotmat(R0: np.ndarray, R1: np.ndarray, alpha: float) -> np.ndarray:
    """在 SO(3) 上沿最短测地线将 R0 插值到 R1（alpha in [0, 1]）。"""
    rvec = _rotmat_to_rotvec(R0.T @ R1)
    angle = float(np.linalg.norm(rvec))
    if angle < 1e-12:
        return R0.copy()
    return R0 @ axis_angle_to_rotmat(rvec / angle, angle * alpha)


def _solve_park_martin_X(WA: np.ndarray, WB: np.ndarray) -> np.ndarray:
    """求解 Park-Martin 方程 WA ≈ WB @ X^T（即 w_A = X w_B）的最优 SO(3) 矩阵 X。"""
    U, _, Vt = np.linalg.svd(WB.T @ WA)
    X = Vt.T @ U.T
    if np.linalg.det(X) < 0.0:
        Vt[-1] *= -1.0
        X = Vt.T @ U.T
    return X


def solve_axxb_rotation_pairs(
    pairs_AB: list[tuple[np.ndarray, np.ndarray]],
    *,
    candidate_R_pika_from_canonical: np.ndarray | None = None,
    max_candidate_err_deg: float = 5.0,
    max_pair_residual_median_deg: float = 2.5,
    max_pair_residual_p90_deg: float = 5.0,
    max_split_half_deg: float = 4.0,
    min_second_singular_value: float = 0.20,
    min_axis_perm_margin_deg: float = 60.0,
) -> dict[str, Any]:
    """从配对相对旋转 (R_A, R_B) 求解 AX = XB 并按可观测性、拟合残差、稳定性与轴唯一性严格判定。

    Park-Martin 可观测性定理：至少 2 根非平行旋转轴（即奇异值 sv[1] >= min_second_singular_value）
    即可唯一确定 X ∈ SO(3)，无需过度要求 3 轴全激励。
    """
    R_cand = (
        R_PIKA_FROM_CANONICAL.copy()
        if candidate_R_pika_from_canonical is None
        else validate_rotation_matrix(candidate_R_pika_from_canonical)
    )
    if len(pairs_AB) < 4:
        raise ValueError(f"Need at least 4 rotation pairs for AX=XB verification, got {len(pairs_AB)}.")

    validated_pairs = [(validate_rotation_matrix(RA), validate_rotation_matrix(RB)) for RA, RB in pairs_AB]
    WA = np.array([_rotmat_to_rotvec(RA) for RA, _ in validated_pairs], dtype=np.float64)
    WB = np.array([_rotmat_to_rotvec(RB) for _, RB in validated_pairs], dtype=np.float64)

    X = _solve_park_martin_X(WA, WB)
    keep = np.ones(len(validated_pairs), dtype=bool)
    for _ in range(3):
        errs = np.array([_geodesic_angle_deg_unchecked(RA @ X, X @ RB) for RA, RB in validated_pairs])
        thr = max(2.5, float(np.median(errs)) * 2.0)
        new_keep = errs < thr
        if int(new_keep.sum()) < 4:
            break
        keep = new_keep
        X = _solve_park_martin_X(WA[keep], WB[keep])

    WA_in = WA[keep]
    WB_in = WB[keep]
    errs_in = np.array([_geodesic_angle_deg_unchecked(RA @ X, X @ RB) for (RA, RB), k in zip(validated_pairs, keep) if k])
    med_res = float(np.median(errs_in))
    p90_res = float(np.percentile(errs_in, 90))
    sv_A = np.linalg.svd(WA_in, compute_uv=False)
    sv_B = np.linalg.svd(WB_in, compute_uv=False)
    # 双向 Park-Martin 可观测性：定位器与相机两路旋转流都必须具备 >= 2 根非平行轴激励
    observable_2axis = bool(
        len(sv_A) >= 2
        and len(sv_B) >= 2
        and float(sv_A[1]) >= min_second_singular_value
        and float(sv_B[1]) >= min_second_singular_value
    )

    # 稳定性检验：同时评估「奇偶拆半」与「前后时序拆半」两个划分（不早停，防止掩盖时序漂移）
    def _eval_split(idx_a: slice, idx_b: slice) -> float | None:
        wa_a, wb_a = WA_in[idx_a], WB_in[idx_a]
        wa_b, wb_b = WA_in[idx_b], WB_in[idx_b]
        if len(wa_a) < 2 or len(wa_b) < 2:
            return None
        sv_Aa = np.linalg.svd(wa_a, compute_uv=False)
        sv_Ba = np.linalg.svd(wb_a, compute_uv=False)
        sv_Ab = np.linalg.svd(wa_b, compute_uv=False)
        sv_Bb = np.linalg.svd(wb_b, compute_uv=False)
        if (
            len(sv_Aa) >= 2
            and len(sv_Ba) >= 2
            and len(sv_Ab) >= 2
            and len(sv_Bb) >= 2
            and min(float(sv_Aa[1]), float(sv_Ba[1]), float(sv_Ab[1]), float(sv_Bb[1])) >= 0.05
        ):
            return _geodesic_angle_deg_unchecked(
                _solve_park_martin_X(wa_a, wb_a),
                _solve_park_martin_X(wa_b, wb_b),
            )
        return None

    mid_idx = len(WA_in) // 2
    split_even_odd = _eval_split(slice(0, None, 2), slice(1, None, 2))
    split_chrono = _eval_split(slice(0, mid_idx), slice(mid_idx, None))
    evaluated_splits = [d for d in (split_even_odd, split_chrono) if d is not None]
    split_half_diff: float | None = max(evaluated_splits) if evaluated_splits else None

    R_pika_from_E_meas = X @ R_CANONICAL_FROM_WRIST_OPTICAL.T
    cand_err_deg = _geodesic_angle_deg_unchecked(R_pika_from_E_meas, R_cand)
    r_err, p_err, y_err = rotmat_to_rpy_deg(R_cand.T @ R_pika_from_E_meas)

    perm_scores = sorted(
        ((_geodesic_angle_deg_unchecked(R_pika_from_E_meas, M), nm) for nm, M in _octahedral_signed_permutations()),
        key=lambda item: item[0],
    )
    best_perm_err, best_perm_name = perm_scores[0]
    second_perm_err, second_perm_name = perm_scores[1]
    margin_deg = second_perm_err - best_perm_err

    fit_quality_ok = (med_res <= max_pair_residual_median_deg) and (p90_res <= max_pair_residual_p90_deg)
    stability_ok = (split_half_diff is None) or (split_half_diff <= max_split_half_deg)
    axis_unique_ok = (best_perm_name == "+X,+Y,+Z") and (margin_deg >= min_axis_perm_margin_deg)
    candidate_ok = cand_err_deg <= max_candidate_err_deg

    reasons: list[str] = []
    if not observable_2axis:
        reasons.append(
            f"旋转激励不足（定位器 sv_A[1]={float(sv_A[1]):.3f}, 相机 sv_B[1]={float(sv_B[1]):.3f}，需均 >= {min_second_singular_value}）"
        )
    if not fit_quality_ok:
        reasons.append(f"拟合残差超限（median={med_res:.2f}°>{max_pair_residual_median_deg}° 或 p90={p90_res:.2f}°>{max_pair_residual_p90_deg}°）")
    if not stability_ok:
        reasons.append(
            f"拆半稳定性超限（even_odd={split_even_odd if split_even_odd is None else round(split_even_odd, 2)}°, "
            f"chronological={split_chrono if split_chrono is None else round(split_chrono, 2)}°, 上限 {max_split_half_deg}°）"
        )
    if not axis_unique_ok:
        reasons.append(f"粗轴向置换未唯一命中 +X,+Y,+Z（最优={best_perm_name}, 裕度={margin_deg:.1f}°）")
    if not candidate_ok:
        reasons.append(
            f"实测相对候选矩阵存在 {cand_err_deg:.2f}° 偏差（roll={r_err:+.2f}°, pitch={p_err:+.2f}°, yaw={y_err:+.2f}° > {max_candidate_err_deg}°）"
        )

    if not reasons:
        status = "PASS"
        note = "独立 AX=XB 旋转激励充分、残差低且稳定，实测与候选矩阵吻合。"
    elif not fit_quality_ok or not observable_2axis or not axis_unique_ok:
        status = "FAIL"
        note = "；".join(reasons) + "。"
    else:
        status = "WARN"
        note = (
            "；".join(reasons)
            + "。粗轴向顺序与符号已以大裕度确认，建议补采一段慢速多轴旋转片段复测并核对物理安装公差。"
        )

    return {
        "total_pairs": len(validated_pairs),
        "inlier_pairs": int(keep.sum()),
        "rotation_excitation_singular_values_A": [round(float(v), 3) for v in sv_A],
        "rotation_excitation_singular_values_B": [round(float(v), 3) for v in sv_B],
        "observable_2axis": observable_2axis,
        "pair_residual_median_deg": round(med_res, 2),
        "pair_residual_p90_deg": round(p90_res, 2),
        "fit_quality_ok": fit_quality_ok,
        "split_half_even_odd_deg": round(split_even_odd, 2) if split_even_odd is not None else None,
        "split_half_chronological_deg": round(split_chrono, 2) if split_chrono is not None else None,
        "split_half_diff_deg": round(split_half_diff, 2) if split_half_diff is not None else None,
        "stability_ok": stability_ok,
        "measured_R_pika_from_wrist_optical": X.tolist(),
        "measured_R_pika_from_canonical": R_pika_from_E_meas.tolist(),
        "candidate_error_deg": round(cand_err_deg, 2),
        "candidate_error_rpy_deg": [round(r_err, 2), round(p_err, 2), round(y_err, 2)],
        "best_signed_axis_perm": best_perm_name,
        "best_perm_error_deg": round(best_perm_err, 2),
        "second_best_axis_perm": second_perm_name,
        "margin_to_second_perm_deg": round(margin_deg, 2),
        "status": status,
        "reasons": reasons,
        "note": note,
    }


def verify_pika_wrist_handeye_axxb(
    episode_dir: Path,
    filter_plan_path: Path,
    *,
    candidate_R_pika_from_canonical: np.ndarray | None = None,
    frame_stride: int = 3,
    max_pair_gap: int = 48,
    min_rot_deg: float = 8.0,
    max_rot_deg: float = 50.0,
    depth_min_m: float = 0.30,
    depth_max_m: float = 1.50,
    max_candidate_err_deg: float = 5.0,
    max_pair_residual_median_deg: float = 2.5,
    max_pair_residual_p90_deg: float = 5.0,
    max_split_half_deg: float = 4.0,
    min_second_singular_value: float = 0.20,
) -> dict[str, Any]:
    """非循环物理朝向验证：去畸变腕部 D405 PnP-RANSAC + 250 Hz 原始定位器 SLERP 对齐 + Park-Martin AX=XB。

    关键精度保障：
    1) 对每只手腕相机自身的 RGB 时间戳，在原始 250 Hz pika_{l,r} 位姿流上做 SO(3) SLERP 测地插值
       （对齐文件时间戳，不能据此保证设备采样时延小于 0.5 ms）；
    2) 使用每颗 D405 相机 config.json 的精确内参 K 与畸变系数 D 做 cv2.undistortPoints 去畸变与
       solvePnPRansac + 迭代 LM 精修，避免深度噪声放大；
    3) 完全不依赖 pika_h 头盔定位器与 ego_extrinsics.yaml，并假设 D405 光学系与 Pika 夹爪正前/左/上对齐。
    """
    import cv2

    R_cand = (
        R_PIKA_FROM_CANONICAL.copy()
        if candidate_R_pika_from_canonical is None
        else validate_rotation_matrix(candidate_R_pika_from_canonical)
    )
    if frame_stride < 1 or max_pair_gap < frame_stride:
        raise ValueError(f"Invalid sampling params: frame_stride={frame_stride}, max_pair_gap={max_pair_gap}.")

    episode_dir = Path(episode_dir).resolve()
    plan = json.loads(Path(filter_plan_path).read_text(encoding="utf-8"))
    ep_rep = _select_episode_from_plan(plan, episode_dir)
    seg_files: list[dict[str, list[str]]] = ep_rep["segment_matched_files"]

    orb = cv2.ORB_create(2000)
    bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)

    arms_out: dict[str, Any] = {}
    for side, pose_ch, cam_name in (
        ("left", "localization/pose/pika_l", "pikaDepthCamera_l"),
        ("right", "localization/pose/pika_r", "pikaDepthCamera_r"),
    ):
        cfg = json.loads((episode_dir / "camera/color" / cam_name / "config.json").read_text(encoding="utf-8"))
        K = np.array(cfg["K"], dtype=np.float64).reshape(3, 3)
        D = np.array(cfg["D"], dtype=np.float64)
        d_dir = episode_dir / "camera/depth" / cam_name
        d_files = sorted(f.name for f in d_dir.iterdir() if f.suffix == ".png")
        d_ts = np.array([float(f[:-4]) for f in d_files], dtype=np.float64)

        p_dir = episode_dir / pose_ch
        p_files = sorted(f.name for f in p_dir.iterdir() if f.suffix == ".json" and f.name != "config.json")
        p_ts = np.array([float(f[:-5]) for f in p_files], dtype=np.float64)
        pose_cache: dict[int, np.ndarray] = {}

        def _interp_pose(t_query: float) -> np.ndarray | None:
            pos_i = int(np.searchsorted(p_ts, t_query))
            if pos_i <= 0 or pos_i >= len(p_ts):
                return None
            i0, i1 = pos_i - 1, pos_i
            dt = float(p_ts[i1] - p_ts[i0])
            if dt <= 0.0 or dt > 0.020:
                return None
            for k in (i0, i1):
                if k not in pose_cache:
                    _, pose_cache[k] = _load_pose_json(p_dir / p_files[k])
            return _slerp_rotmat(pose_cache[i0], pose_cache[i1], (t_query - float(p_ts[i0])) / dt)

        pairs_AB: list[tuple[np.ndarray, np.ndarray]] = []
        for seg in seg_files:
            c_names = seg[f"camera/color/{cam_name}"]
            cache: dict[int, tuple[Any, np.ndarray, np.ndarray, np.ndarray]] = {}
            for idx in range(0, len(c_names), frame_stride):
                t_c = float(c_names[idx][:-4])
                R_wp = _interp_pose(t_c)
                if R_wp is None:
                    continue
                dk = int(np.argmin(np.abs(d_ts - t_c)))
                if abs(float(d_ts[dk]) - t_c) > 0.025:
                    continue
                im = cv2.imread(str(episode_dir / "camera/color" / cam_name / c_names[idx]), cv2.IMREAD_GRAYSCALE)
                dp = cv2.imread(str(d_dir / d_files[dk]), cv2.IMREAD_UNCHANGED)
                if im is None or dp is None:
                    continue
                mask = np.full_like(im, 255, dtype=np.uint8)
                mask[int(im.shape[0] * 0.72) :, :] = 0
                kp, des = orb.detectAndCompute(im, mask)
                if des is not None and len(kp) >= 30:
                    cache[idx] = (kp, des, dp, R_wp)

            valid_idxs = sorted(cache.keys())
            for a_i, i in enumerate(valid_idxs):
                kp1, des1, dp1, R1 = cache[i]
                for j in valid_idxs[a_i + 1 :]:
                    if j - i > max_pair_gap:
                        break
                    kp2, des2, _, R2 = cache[j]
                    R_A = R1.T @ R2
                    ang_A = _geodesic_angle_deg_unchecked(np.eye(3), R_A)
                    if ang_A < min_rot_deg or ang_A > max_rot_deg:
                        continue
                    matches = bf.match(des1, des2)
                    uv1: list[list[float]] = []
                    uv2: list[list[float]] = []
                    z1s: list[float] = []
                    h_d, w_d = dp1.shape[:2]
                    for m in matches:
                        u1, v1 = kp1[m.queryIdx].pt
                        u2, v2 = kp2[m.trainIdx].pt
                        iv1, iu1 = int(round(v1)), int(round(u1))
                        if not (0 <= iv1 < h_d and 0 <= iu1 < w_d):
                            continue
                        z1 = float(dp1[iv1, iu1]) * 0.001
                        if depth_min_m < z1 < depth_max_m:
                            uv1.append([u1, v1])
                            uv2.append([u2, v2])
                            z1s.append(z1)
                    if len(uv1) < 30:
                        continue
                    xy1 = cv2.undistortPoints(np.asarray(uv1, dtype=np.float64).reshape(-1, 1, 2), K, D).reshape(-1, 2)
                    z1a = np.asarray(z1s, dtype=np.float64)
                    obj_pts1 = np.column_stack([xy1[:, 0] * z1a, xy1[:, 1] * z1a, z1a])
                    img_pts2 = np.asarray(uv2, dtype=np.float64)
                    ok, rvec, tvec, inl = cv2.solvePnPRansac(
                        obj_pts1,
                        img_pts2,
                        K,
                        D,
                        iterationsCount=200,
                        reprojectionError=2.5,
                        confidence=0.995,
                        flags=cv2.SOLVEPNP_EPNP,
                    )
                    if not ok or inl is None or len(inl) < 25:
                        continue
                    ok2, rvec, tvec = cv2.solvePnP(
                        obj_pts1[inl[:, 0]],
                        img_pts2[inl[:, 0]],
                        K,
                        D,
                        rvec,
                        tvec,
                        useExtrinsicGuess=True,
                        flags=cv2.SOLVEPNP_ITERATIVE,
                    )
                    if not ok2:
                        continue
                    R21, _ = cv2.Rodrigues(rvec)
                    R_B = R21.T
                    ang_B = _geodesic_angle_deg_unchecked(np.eye(3), R_B)
                    if abs(ang_A - ang_B) > 1.5:
                        continue
                    pairs_AB.append((R_A, R_B))

        arm_res = solve_axxb_rotation_pairs(
            pairs_AB,
            candidate_R_pika_from_canonical=R_cand,
            max_candidate_err_deg=max_candidate_err_deg,
            max_pair_residual_median_deg=max_pair_residual_median_deg,
            max_pair_residual_p90_deg=max_pair_residual_p90_deg,
            max_split_half_deg=max_split_half_deg,
            min_second_singular_value=min_second_singular_value,
        )
        arm_res["wrist_camera"] = cam_name
        arms_out[side] = arm_res

    return {
        "method": (
            "Independent Wrist D405 Undistorted PnP-RANSAC + 250Hz SLERP Pose Alignment + "
            "Park-Martin AX=XB (zero head-tracker dependency; assumes D405 optical axes align with Pika housing)"
        ),
        "episode_dir": str(episode_dir),
        "frame_stride": frame_stride,
        "candidate_R_pika_from_canonical": R_cand.tolist(),
        "max_candidate_err_deg": max_candidate_err_deg,
        "arms": arms_out,
    }


# ---------------------------------------------------------------------------
# 补充运动学一致性诊断：Pika 样本单轴运动窗口扫描
# ---------------------------------------------------------------------------


def verify_pika_static_axes(
    episode_dir: Path,
    filter_plan_path: Path,
    *,
    window_step: int = 15,
    min_disp_m: float = 0.05,
    max_rot_drift_deg: float = 25.0,
) -> dict[str, Any]:
    """在 Stage 1 干净分段中扫描单轴主导运动窗口（作为 AX=XB 之外的补充运动学核查）。

    窗口语义：window_step = j - i = 15（跨越 15 个采样间隔 / 16 个连续帧，30 Hz 下约 0.5 s）。
    注意：本诊断仅展示样本中各规范轴向的主导平移区间与对应 RGB 首尾画面，
    不单独作为 R_{pika <- E*} 的唯一物理证明（独立证明由 verify_pika_wrist_handeye_axxb 提供）。
    """
    if window_step < 1:
        raise ValueError(f"window_step must be >= 1, got {window_step}.")
    if not (math.isfinite(min_disp_m) and min_disp_m > 0.0):
        raise ValueError(f"min_disp_m must be finite and > 0, got {min_disp_m}.")
    if not (math.isfinite(max_rot_drift_deg) and max_rot_drift_deg >= 0.0):
        raise ValueError(f"max_rot_drift_deg must be finite and >= 0, got {max_rot_drift_deg}.")

    episode_dir = Path(episode_dir).resolve()
    plan = json.loads(Path(filter_plan_path).read_text(encoding="utf-8"))
    ep_rep = _select_episode_from_plan(plan, episode_dir)
    seg_files: list[dict[str, list[str]]] = ep_rep["segment_matched_files"]
    kept_ranges: list[dict[str, Any]] = ep_rep["kept_segments"]

    axis_specs = [
        ("+X", 0, +1.0, "夹爪正前方"),
        ("-X", 0, -1.0, "夹爪正后方"),
        ("+Y", 1, +1.0, "夹爪正左方"),
        ("-Y", 1, -1.0, "夹爪正右方"),
        ("+Z", 2, +1.0, "夹爪正上方"),
        ("-Z", 2, -1.0, "夹爪正下方"),
    ]

    report: dict[str, Any] = {
        "role": "Supplementary kinematic motion-window diagnostic (use verify_pika_wrist_handeye_axxb for non-circular proof)",
        "episode_dir": str(episode_dir),
        "filter_plan_path": str(Path(filter_plan_path).resolve()),
        "window_step_intervals": window_step,
        "window_sample_count": window_step + 1,
        "min_disp_m": min_disp_m,
        "max_rot_drift_deg": max_rot_drift_deg,
        "R_pika_from_canonical": R_PIKA_FROM_CANONICAL.tolist(),
        "arms": {},
    }

    for side, ch_pose, ch_wrist_cam in (
        ("left", "localization/pose/pika_l", "camera/color/pikaDepthCamera_l"),
        ("right", "localization/pose/pika_r", "camera/color/pikaDepthCamera_r"),
    ):
        R_pe = get_pika_canonical_rotation(side)
        best_raw: dict[str, tuple[float, dict[str, Any]] | None] = {a[0]: None for a in axis_specs}
        all_z_dots: list[float] = []

        for seg_idx, seg in enumerate(seg_files):
            pose_names = seg[ch_pose]
            head_names = seg.get("camera/color/pikaDepthCamera_h", [])
            wrist_names = seg[ch_wrist_cam]
            n = len(pose_names)
            ps = np.empty((n, 3), dtype=np.float64)
            Rs_E = np.empty((n, 3, 3), dtype=np.float64)
            for i, fn in enumerate(pose_names):
                p, R_raw = _load_pose_json(episode_dir / ch_pose / fn)
                ps[i] = p
                Rs_E[i] = R_raw @ R_pe
            all_z_dots.extend(Rs_E[:, 2, 2].tolist())

            for i in range(0, n - window_step):
                j = i + window_step
                dp_w = ps[j] - ps[i]
                dist = float(np.linalg.norm(dp_w))
                if dist < min_disp_m:
                    continue
                mid = (i + j) // 2
                # 使用无重复校验的高速测地夹角（输入矩阵在读取阶段已一次性构造/校验完毕）
                end_to_end_drift = _geodesic_angle_deg_unchecked(Rs_E[i], Rs_E[j])
                if end_to_end_drift > max_rot_drift_deg:
                    continue
                max_mid_drift = max(_geodesic_angle_deg_unchecked(Rs_E[k], Rs_E[mid]) for k in range(i, j + 1))
                if max_mid_drift > max_rot_drift_deg:
                    continue
                dp_E = Rs_E[mid].T @ dp_w
                for ax_name, ax_idx, sgn, desc in axis_specs:
                    cos_val = float(sgn * dp_E[ax_idx] / dist)
                    cur = best_raw[ax_name]
                    # 严格比较未四舍五入的原始浮点余弦值，仅在序列化时统一取整
                    if cur is None or cos_val > cur[0]:
                        best_raw[ax_name] = (
                            cos_val,
                            {
                                "axis": ax_name,
                                "meaning": desc,
                                "segment_index": seg_idx,
                                "local_start": i,
                                "local_end": j,
                                "ref_start": int(kept_ranges[seg_idx]["start"]) + i,
                                "ref_end": int(kept_ranges[seg_idx]["start"]) + j,
                                "distance_cm": round(dist * 100.0, 2),
                                "disp_in_canonical_cm": [round(float(v) * 100.0, 2) for v in dp_E],
                                "cosine": round(cos_val, 4),
                                "angle_to_axis_deg": round(math.degrees(math.acos(max(-1.0, min(1.0, cos_val)))), 2),
                                "rot_drift_deg": round(end_to_end_drift, 2),
                                "max_mid_rot_drift_deg": round(max_mid_drift, 2),
                                "head_rgb_start": head_names[i] if head_names else None,
                                "head_rgb_end": head_names[j] if head_names else None,
                                "wrist_rgb_start": wrist_names[i],
                                "wrist_rgb_end": wrist_names[j],
                            },
                        )

        z_arr = np.asarray(all_z_dots, dtype=np.float64)
        z_med = float(np.median(z_arr))
        report["arms"][side] = {
            "pose_channel": ch_pose,
            "total_clean_frames": int(len(z_arr)),
            "median_local_Z_dot_world_Z": round(z_med, 4),
            "median_tilt_from_vertical_deg": round(math.degrees(math.acos(max(-1.0, min(1.0, z_med)))), 2),
            "best_motion_windows": {ax: (entry[1] if entry is not None else None) for ax, entry in best_raw.items()},
        }

    return report


# ---------------------------------------------------------------------------
# 头相机 2D 坐标轴投影与 Rerun AutoLife URDF 3D 验证台生成
# ---------------------------------------------------------------------------


def _project_points_cv2(pts_cam: np.ndarray, K: np.ndarray, D: np.ndarray) -> np.ndarray:
    """使用针孔内参 K 与畸变系数 D 将相机系 3D 点投影到像素平面 (N, 2)。"""
    import cv2

    pts = np.asarray(pts_cam, dtype=np.float64).reshape(-1, 1, 3)
    img_pts, _ = cv2.projectPoints(
        pts,
        np.zeros(3, dtype=np.float64),
        np.zeros(3, dtype=np.float64),
        np.asarray(K, dtype=np.float64),
        np.asarray(D, dtype=np.float64),
    )
    return img_pts.reshape(-1, 2)


def draw_pika_canonical_axes_on_head_rgb(
    img_bgr: np.ndarray,
    T_world_head: np.ndarray,
    T_head_cam: np.ndarray,
    K: np.ndarray,
    D: np.ndarray,
    poses_world: dict[ArmSide, tuple[np.ndarray, np.ndarray]],
    *,
    axis_len_m: float = 0.10,
) -> np.ndarray:
    """在头部 RGB 画面上绘制左右手 Pika 规范朝向三轴（红+X前 / 绿+Y左 / 蓝+Z上）。"""
    import cv2

    canvas = img_bgr.copy()
    T_cam_world = np.linalg.inv(T_world_head @ T_head_cam)
    R_cw = T_cam_world[:3, :3]
    t_cw = T_cam_world[:3, 3]

    axis_colors = [
        ((0, 0, 255), "+X"),
        ((0, 220, 0), "+Y"),
        ((255, 80, 0), "+Z"),
    ]
    for side, (p_w, R_wp) in poses_world.items():
        R_we = pika_rot_to_canonical(R_wp, side=side)
        o_c = R_cw @ p_w + t_cw
        if o_c[2] <= 0.05:
            continue
        pts_c = np.vstack(
            [
                o_c,
                o_c + axis_len_m * (R_cw @ R_we[:, 0]),
                o_c + axis_len_m * (R_cw @ R_we[:, 1]),
                o_c + axis_len_m * (R_cw @ R_we[:, 2]),
            ]
        )
        if np.any(pts_c[:, 2] <= 0.02):
            continue
        uv = _project_points_cv2(pts_c, K, D)
        po = (int(round(uv[0, 0])), int(round(uv[0, 1])))
        tag = "L" if side == "left" else "R"
        cv2.circle(canvas, po, 5, (0, 255, 255), -1)
        cv2.putText(canvas, tag, (po[0] + 6, po[1] - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2, cv2.LINE_AA)
        for k, (bgr, ax_lbl) in enumerate(axis_colors, start=1):
            pe = (int(round(uv[k, 0])), int(round(uv[k, 1])))
            cv2.arrowedLine(canvas, po, pe, bgr, 3, tipLength=0.22, line_type=cv2.LINE_AA)
            cv2.putText(canvas, f"{tag}{ax_lbl}", pe, cv2.FONT_HERSHEY_SIMPLEX, 0.45, bgr, 2, cv2.LINE_AA)
    return canvas


def generate_stage_2_1_rerun(
    urdf_path: Path,
    episode_dir: Path,
    filter_plan_path: Path,
    extrinsics_yaml: Path,
    out_rrd_path: Path,
    *,
    pika_stride: int = 3,
) -> dict[str, Any]:
    """生成 Stage 2.1 Rerun 3D 可视化文件：AutoLife URDF 朝向对比台 + 全部 3 段 Pika 三轴验证。"""
    import cv2
    import rerun as rr
    import rerun.blueprint as rrb
    import yaml

    urdf_path = Path(urdf_path).resolve()
    episode_dir = Path(episode_dir).resolve()
    out_rrd_path = Path(out_rrd_path).resolve()
    out_rrd_path.parent.mkdir(parents=True, exist_ok=True)

    ext = yaml.safe_load(Path(extrinsics_yaml).read_text(encoding="utf-8"))
    T_h_C = np.array(ext["T_tracker_to_camera_h_color_optical"]["matrix_4x4"], dtype=np.float64)
    cfg_h = json.loads((episode_dir / "camera/color/pikaDepthCamera_h/config.json").read_text(encoding="utf-8"))
    K = np.array(cfg_h["K"], dtype=np.float64).reshape(3, 3)
    D = np.array(cfg_h["D"], dtype=np.float64)

    plan = json.loads(Path(filter_plan_path).read_text(encoding="utf-8"))
    ep_rep = _select_episode_from_plan(plan, episode_dir)
    seg_files: list[dict[str, list[str]]] = ep_rep["segment_matched_files"]

    # 串联全部有效分段（seg0 + seg1 + seg2），覆盖左右手全部前/左/上运动与完整视觉视野
    timeline_items: list[tuple[int, int, dict[str, list[str]]]] = []
    stride = max(1, pika_stride)
    for seg_idx, seg in enumerate(seg_files):
        n_seg = len(seg["localization/pose/pika_l"])
        for local_idx in range(0, n_seg, stride):
            timeline_items.append((seg_idx, local_idx, seg))

    bp = rrb.Blueprint(
        rrb.Horizontal(
            rrb.Spatial3DView(
                origin="autolife",
                name="1. AutoLife S2 URDF: Raw Wrist vs Canonical E* Axes",
            ),
            rrb.Vertical(
                rrb.Spatial2DView(
                    origin="pika/head_rgb_with_E_axes",
                    name="2. Pika Head RGB (All 3 Segs): E* Axes (R=+X Fwd, G=+Y Left, B=+Z Up)",
                ),
                rrb.Spatial3DView(
                    origin="pika_world",
                    name="3. Pika 3D Canonical E* Pose (libsurvive_world)",
                ),
                row_shares=[3, 2],
            ),
            column_shares=[3, 2],
        ),
        collapse_panels=True,
    )

    rec = rr.RecordingStream("stage_2_1_orientation_verify")
    rec.save(out_rrd_path, default_blueprint=bp)

    tree = rr.urdf.UrdfTree.from_file_path(
        urdf_path,
        entity_path_prefix="autolife",
        frame_prefix="autolife/",
    )
    tree.log_urdf_to_recording(rec)
    rec.log("autolife", rr.ViewCoordinates.RIGHT_HAND_Z_UP, static=True)
    rec.log("pika_world", rr.ViewCoordinates.RIGHT_HAND_Z_UP, static=True)

    for side in ("left", "right"):
        Side = side.capitalize()
        wrist_frame = f"autolife/Link_{Side}_Wrist_Lower_to_Gripper"
        canon_frame = f"autolife/{side}_canonical_E_star_orient"
        rec.log(
            f"autolife/orient_compare/{side}_wrist_raw_axes",
            rr.CoordinateFrame(wrist_frame),
            rr.TransformAxes3D(0.10),
            rr.Arrows3D(
                origins=[[0, 0, 0]] * 3,
                vectors=[[0.11, 0, 0], [0, 0.11, 0], [0, 0, 0.11]],
                colors=[[180, 90, 90], [90, 180, 90], [90, 120, 200]],
                labels=[f"{Side[0]}_wrist+X", f"{Side[0]}_wrist+Y", f"{Side[0]}_wrist+Z"],
                radii=0.0025,
            ),
            static=True,
        )
        rec.log(
            f"autolife/orient_compare/{side}_canonical_E_star",
            rr.Transform3D(
                mat3x3=R_AUTOLIFE_FROM_CANONICAL,
                parent_frame=wrist_frame,
                child_frame=canon_frame,
            ),
            rr.CoordinateFrame(canon_frame),
            rr.TransformAxes3D(0.18),
            rr.Arrows3D(
                origins=[[0, 0, 0]] * 3,
                vectors=[[0.19, 0, 0], [0, 0.19, 0], [0, 0, 0.19]],
                colors=[[255, 30, 30], [30, 235, 60], [30, 130, 255]],
                labels=[f"{Side[0]}_E*+X(Fwd)", f"{Side[0]}_E*+Y(Left)", f"{Side[0]}_E*+Z(Up)"],
                radii=0.005,
            ),
            static=True,
        )

    rec.log(
        "autolife/orient_compare/base_zero_axes",
        rr.CoordinateFrame("autolife/Link_Zero_Point"),
        rr.Arrows3D(
            origins=[[0, 0, 0]] * 3,
            vectors=[[0.28, 0, 0], [0, 0.28, 0], [0, 0, 0.28]],
            colors=[[255, 80, 80], [80, 230, 80], [80, 150, 255]],
            labels=["Base+X(Fwd)", "Base+Y(Left)", "Base+Z(Up)"],
            radii=0.006,
        ),
        static=True,
    )

    kin = load_urdf_kinematics(urdf_path)
    j_le = tree.get_joint_by_name("Joint_Left_Elbow")
    j_re = tree.get_joint_by_name("Joint_Right_Elbow")
    n_steps = len(timeline_items)

    for step, (seg_idx, idx, seg) in enumerate(timeline_items):
        rec.set_time("step", sequence=step)

        # 前 30 步双肘从 0° 平滑抬至 90° 平伸，之后在平伸态下演示绕 E* +Z 的纯旋转相似变换
        elbow_deg = 90.0 * min(1.0, step / 29.0)
        rec.log("autolife/anim/left_elbow", j_le.compute_transform(math.radians(elbow_deg)))
        rec.log("autolife/anim/right_elbow", j_re.compute_transform(math.radians(-elbow_deg)))

        # 从 step=0 起始终记录 demo_rot_z 坐标系与有效变换路径，彻底杜绝 Rerun "No transform path" 告警
        if step < 30:
            angle_rad = 0.0
        else:
            phase = (step - 30) / max(1, n_steps - 31)
            angle_rad = math.radians(45.0 * math.sin(2.0 * math.pi * phase))
        dR = axis_angle_to_rotmat((0.0, 0.0, 1.0), angle_rad)
        for side in ("left", "right"):
            Side = side.capitalize()
            wrist_link = f"Link_{Side}_Wrist_Lower_to_Gripper"
            T_B_w = kin.fk(
                wrist_link,
                {"Joint_Left_Elbow": elbow_deg, "Joint_Right_Elbow": -elbow_deg},
                base_link="Link_Zero_Point",
            )
            R_cmd_robot = apply_canonical_delta_rotation(T_B_w[:3, :3], dR, side=side)
            R_cmd_E = autolife_rot_to_canonical(R_cmd_robot, side=side)
            demo_pos = T_B_w[:3, 3] + np.array([0.30, 0.0, 0.0])
            demo_frame = f"autolife/demo_rot_z_{side}_E"
            rec.log(
                f"autolife/demo_rot_z/{side}_target_E",
                rr.Transform3D(
                    translation=demo_pos,
                    mat3x3=R_cmd_E,
                    parent_frame="autolife/Link_Zero_Point",
                    child_frame=demo_frame,
                ),
                rr.CoordinateFrame(demo_frame),
                rr.TransformAxes3D(0.12),
            )

        p_h, R_h = _load_pose_json(episode_dir / "localization/pose/pika_h" / seg["localization/pose/pika_h"][idx])
        p_l, R_l = _load_pose_json(episode_dir / "localization/pose/pika_l" / seg["localization/pose/pika_l"][idx])
        p_r, R_r = _load_pose_json(episode_dir / "localization/pose/pika_r" / seg["localization/pose/pika_r"][idx])
        T_wh = np.eye(4, dtype=np.float64)
        T_wh[:3, :3] = R_h
        T_wh[:3, 3] = p_h

        head_img_path = episode_dir / "camera/color/pikaDepthCamera_h" / seg["camera/color/pikaDepthCamera_h"][idx]
        img_bgr = cv2.imread(str(head_img_path), cv2.IMREAD_COLOR)
        if img_bgr is not None:
            overlay_bgr = draw_pika_canonical_axes_on_head_rgb(
                img_bgr,
                T_wh,
                T_h_C,
                K,
                D,
                {"left": (p_l, R_l), "right": (p_r, R_r)},
            )
            cv2.putText(
                overlay_bgr,
                f"seg{seg_idx}[{idx}] | E* axes (R=+X fwd, G=+Y left, B=+Z up)",
                (10, 24),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )
            ok_enc, jpg_buf = cv2.imencode(".jpg", overlay_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
            if ok_enc:
                rec.log("pika/head_rgb_with_E_axes", rr.EncodedImage(contents=jpg_buf.tobytes(), media_type="image/jpeg"))

        rec.log(
            "pika_world/pika_l_E_star",
            rr.Transform3D(translation=p_l, mat3x3=pika_rot_to_canonical(R_l, "left")),
            rr.TransformAxes3D(0.12),
        )
        rec.log(
            "pika_world/pika_r_E_star",
            rr.Transform3D(translation=p_r, mat3x3=pika_rot_to_canonical(R_r, "right")),
            rr.TransformAxes3D(0.12),
        )
        rec.log(
            "pika_world/pika_h_cam",
            rr.Transform3D(translation=(T_wh @ T_h_C)[:3, 3], mat3x3=(T_wh @ T_h_C)[:3, :3]),
            rr.TransformAxes3D(0.08),
        )

    rec.flush()
    rec.disconnect()
    return {
        "rrd_path": str(out_rrd_path),
        "rrd_size_mb": round(out_rrd_path.stat().st_size / (1024.0 * 1024.0), 2),
        "frames_logged": n_steps,
        "segments_included": len(seg_files),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 2.1: 末端三轴朝向统一与独立验证工具")
    parser.add_argument(
        "--urdf",
        type=Path,
        default=Path("/home/shawn/Desktop/pi0.5微调实验记录/autolife_s2_urdf/descriptions/urdfs/robot_v2_2.urdf"),
    )
    parser.add_argument("--episode", type=Path, default=Path("/home/shawn/pika_datasets/test/episode0"))
    parser.add_argument(
        "--filter-plan",
        type=Path,
        default=Path("/home/shawn/Desktop/pi0.5微调实验记录/stage_1/stage_1_episode0_filter_plan.json"),
    )
    parser.add_argument(
        "--extrinsics",
        type=Path,
        default=Path("/home/shawn/pika_ros/output/ego_calibration/session_20261216_044842/ego_extrinsics.yaml"),
    )
    parser.add_argument("--out-rrd", type=Path, default=None, help="若提供路径，则生成 Rerun 3D 可视化文件")
    parser.add_argument("--out-json", type=Path, default=None, help="若提供路径，则导出严格 JSON 报告")
    args = parser.parse_args()

    urdf_res = verify_autolife_urdf_orientation(args.urdf)
    axxb_res = verify_pika_wrist_handeye_axxb(args.episode, args.filter_plan)
    pika_static_res = verify_pika_static_axes(args.episode, args.filter_plan)
    uncertainty = collect_upstream_uncertainty_warnings(args.episode, args.filter_plan, args.extrinsics)

    summary: dict[str, Any] = {
        "autolife_urdf_verification": urdf_res,
        "pika_independent_axxb_verification": axxb_res,
        "pika_static_axis_diagnostic": pika_static_res,
        "upstream_uncertainty_warnings": uncertainty,
    }
    if args.out_rrd is not None:
        summary["rerun_visualization"] = generate_stage_2_1_rerun(
            args.urdf, args.episode, args.filter_plan, args.extrinsics, args.out_rrd
        )

    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")

    print("=== Stage 2.1 末端三轴朝向独立验证摘要 ===")
    for side in ("left", "right"):
        a = urdf_res["arms"][side]
        print(
            f"[AutoLife {side:5s}] 平伸 90° E* vs I_3={a['q_reach_canonical_vs_base_I_deg']:.4f}° | "
            f"STL 几何推导 vs Rx(+90°)={a['geom_derived_vs_Rx90_deg']:.4f}°"
        )
    for side in ("left", "right"):
        ax = axxb_res["arms"][side]
        r_e, p_e, y_e = ax["candidate_error_rpy_deg"]
        print(
            f"[Pika AX=XB {side:5s}] {ax['status']} | 实测 vs I_3={ax['candidate_error_deg']:.2f}° "
            f"(r={r_e:+.2f}°, p={p_e:+.2f}°, y={y_e:+.2f}°) | 中位残差={ax['pair_residual_median_deg']:.2f}° "
            f"拆半(奇偶/时序)={ax['split_half_even_odd_deg']}°/{ax['split_half_chronological_deg']}° | "
            f"最优轴={ax['best_signed_axis_perm']} (裕度 +{ax['margin_to_second_perm_deg']:.1f}°, 内点 {ax['inlier_pairs']}/{ax['total_pairs']})"
        )
    pika_h_retained = uncertainty["stage1_retained_residual_jump_counts"].get("localization/pose/pika_h", 0)
    pika_h_raw = uncertainty["stage1_raw_pose_jump_counts"].get("localization/pose/pika_h", 0)
    print(
        f"[上游提示] Stage 1 结论={uncertainty['stage1_verdict']} (pika_h 保留片段内残留跳变={pika_h_retained}/{pika_h_raw} 处) | "
        f"手眼标定全帧 RMSE={uncertainty.get('handeye_reproj_rmse_px')} px (LOOCV={uncertainty.get('handeye_loocv_reproj_rmse_px')} px)"
    )
    if "rerun_visualization" in summary:
        rv = summary["rerun_visualization"]
        print(f"[Rerun] 已生成 {rv['rrd_path']} ({rv['rrd_size_mb']} MB, {rv['frames_logged']} 帧, 含全 {rv['segments_included']} 段)")


if __name__ == "__main__":
    main()
