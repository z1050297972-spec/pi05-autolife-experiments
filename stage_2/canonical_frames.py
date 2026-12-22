"""Stage 2 零环底层：规范夹爪朝向系 E* 常量、基础方向变换与 Stage 2 严格 SO(3) 原语。

本模块仅依赖标准库、NumPy 与 ``common``，不导入 ``stage_2`` 任何其他子模块，
确保整个 ``stage_2`` 包的静态与延迟导入图严格为无环有向图（DAG）。
"""

from __future__ import annotations

import math
from typing import Literal, Sequence

import numpy as np

from common.autolife import AUTOLIFE_R_ROBOT_FROM_E_STAR as R_AUTOLIFE_FROM_CANONICAL
from common.geometry import (
    as_float_array,
    rotmat_to_quat_xyzw as _common_rotmat_to_quat_xyzw,
    rotmat_to_rotvec as _common_rotmat_to_rotvec,
    validate_rotation_matrix,
)

ArmSide = Literal["left", "right"]

# 松灵 three_locator_node 二进制驱动内部在发布 /pika_pose_l, /pika_pose_r 前
# 已固定右乘 M_rot(roll=0, pitch=+70°, yaw=180°) 与 M_trans(+0.172, 0, -0.076)。
# 因此驱动输出的 pika_l / pika_r 标称朝向即为「+X前、+Y左、+Z上」（与 E* 同向）。
THREE_LOCATOR_BAKED_RPY_DEG: tuple[float, float, float] = (0.0, 70.0, 180.0)
THREE_LOCATOR_BAKED_TRANS_M: tuple[float, float, float] = (0.172, 0.0, -0.076)

R_PIKA_FROM_CANONICAL: np.ndarray = np.eye(3, dtype=np.float64)
R_PIKA_FROM_CANONICAL.setflags(write=False)


def validate_side(side: str) -> ArmSide:
    """校验左右臂标识，仅允许 'left' 或 'right'。"""
    if side not in ("left", "right"):
        raise ValueError(f"Unsupported arm side {side!r}; expected 'left' or 'right'.")
    return side  # type: ignore[return-value]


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


def quat_xyzw_to_rotmat(quat_xyzw: Sequence[float] | np.ndarray) -> np.ndarray:
    """Stage 2 精确版：将四元数 [qx, qy, qz, qw] 转为 3x3 旋转矩阵（欧氏范数 <= 1e-12 拒收）。"""
    q = as_float_array(quat_xyzw, (4,), "quat_xyzw")
    norm = float(np.linalg.norm(q))
    if not math.isfinite(norm) or norm <= 1e-12:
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
    """Stage 2 严格版：先校验 3x3 旋转矩阵属于 SO(3)，再转换为单位四元数 [qx, qy, qz, qw]。"""
    m = validate_rotation_matrix(R)
    return _common_rotmat_to_quat_xyzw(m)


def _rotmat_to_rotvec(R: np.ndarray) -> np.ndarray:
    """Stage 2 版 SO(3) 对数映射（180° 分支保持与基线一致的非规范化列选轴约定）。"""
    return _common_rotmat_to_rotvec(R, canonicalize_pi_axis=False)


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


__all__ = [
    "ArmSide",
    "R_AUTOLIFE_FROM_CANONICAL",
    "R_PIKA_FROM_CANONICAL",
    "THREE_LOCATOR_BAKED_RPY_DEG",
    "THREE_LOCATOR_BAKED_TRANS_M",
    "apply_canonical_delta_rotation",
    "autolife_rot_to_canonical",
    "canonical_rot_to_autolife",
    "canonical_rot_to_pika",
    "get_autolife_canonical_rotation",
    "get_pika_canonical_rotation",
    "pika_rot_to_canonical",
    "quat_xyzw_to_rotmat",
    "rotmat_to_quat_xyzw",
    "rotmat_to_rpy_deg",
    "validate_side",
]
