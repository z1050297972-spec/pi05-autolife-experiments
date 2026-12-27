"""通用串联关节链不可变规格定义与纯解析正运动学（纯 NumPy）。"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Literal, Mapping, Sequence

import numpy as np

from se3_math.axis_angle import axis_angle_to_rotmat
from se3_math.euler_rpy import rpy_to_rotmat
from se3_math.se3_transform import make_se3, validate_se3
from se3_math.validators import as_finite_float, as_finite_vec

JointKind = Literal["fixed", "revolute", "prismatic"]

_VALID_JOINT_KINDS: tuple[JointKind, ...] = ("fixed", "revolute", "prismatic")


@dataclass(frozen=True)
class SerialJointSpec:
    """通用串联运动学链单个关节的不可变几何规格（长度单位：m，角度单位：rad）。"""

    name: str
    joint_type: JointKind
    xyz_m: tuple[float, float, float]
    rpy_rad: tuple[float, float, float]
    axis: tuple[float, float, float] = (0.0, 0.0, 0.0)

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError(f"SerialJointSpec.name must be a non-empty string, got {self.name!r}.")
        if not isinstance(self.joint_type, str) or self.joint_type not in _VALID_JOINT_KINDS:
            raise ValueError(
                f"SerialJointSpec.joint_type must be one of {_VALID_JOINT_KINDS}, got {self.joint_type!r}."
            )
        xyz = as_finite_vec(self.xyz_m, 3, "xyz_m")
        rpy = as_finite_vec(self.rpy_rad, 3, "rpy_rad")
        ax = as_finite_vec(self.axis, 3, "axis")
        if self.joint_type in ("revolute", "prismatic"):
            ax_norm = float(np.linalg.norm(ax))
            if not math.isfinite(ax_norm) or ax_norm <= 1e-12:
                raise ValueError(
                    f"SerialJointSpec.axis for {self.joint_type!r} joint {self.name!r} must have non-zero norm."
                )
        object.__setattr__(self, "xyz_m", (float(xyz[0]), float(xyz[1]), float(xyz[2])))
        object.__setattr__(self, "rpy_rad", (float(rpy[0]), float(rpy[1]), float(rpy[2])))
        object.__setattr__(self, "axis", (float(ax[0]), float(ax[1]), float(ax[2])))


def forward_kinematics_serial_chain(
    chain: Sequence[SerialJointSpec],
    joint_positions: Mapping[str, float] | None = None,
    *,
    base_transform: Any | None = None,
    tip_transform: Any | None = None,
    stop_at_joint_origin: str | None = None,
) -> np.ndarray:
    """计算通用串联关节链的 ``4x4 SE(3)`` 解析正运动学（``revolute`` 为 rad，``prismatic`` 为 m）。

    若指定 ``stop_at_joint_origin``，在乘入命中关节的固定安装变换 ``(xyz_m, rpy_rad)`` 后、施加该关节运动前立即返回；
    遍历完整条链仍未命中该关节名时显式抛 ``ValueError``。
    """
    if isinstance(chain, (str, bytes, bytearray)) or not isinstance(chain, Sequence):
        raise ValueError(f"chain must be a sequence of SerialJointSpec, got {type(chain).__name__}.")
    for idx, spec in enumerate(chain):
        if not isinstance(spec, SerialJointSpec):
            raise ValueError(f"chain[{idx}] must be SerialJointSpec, got {type(spec).__name__}.")

    if joint_positions is None:
        pos_map: Mapping[str, float] = {}
    elif isinstance(joint_positions, Mapping):
        pos_map = joint_positions
    else:
        raise ValueError(f"joint_positions must be a Mapping or None, got {type(joint_positions).__name__}.")

    T = np.eye(4, dtype=np.float64) if base_transform is None else validate_se3(base_transform)
    T_tip = None if tip_transform is None else validate_se3(tip_transform)

    if stop_at_joint_origin is not None:
        if not isinstance(stop_at_joint_origin, str) or not stop_at_joint_origin.strip():
            raise ValueError(
                f"stop_at_joint_origin must be a non-empty string or None, got {stop_at_joint_origin!r}."
            )

    for spec in chain:
        T = T @ make_se3(rpy_to_rotmat(*spec.rpy_rad), spec.xyz_m)
        if stop_at_joint_origin is not None and spec.name == stop_at_joint_origin:
            return validate_se3(T)
        if spec.joint_type == "revolute":
            if spec.name not in pos_map:
                raise KeyError(f"Missing joint position (rad) for revolute joint {spec.name!r}.")
            q = as_finite_float(pos_map[spec.name], f"joint_positions[{spec.name!r}]")
            T = T @ make_se3(axis_angle_to_rotmat(spec.axis, q), (0.0, 0.0, 0.0))
        elif spec.joint_type == "prismatic":
            if spec.name not in pos_map:
                raise KeyError(f"Missing joint position (m) for prismatic joint {spec.name!r}.")
            q = as_finite_float(pos_map[spec.name], f"joint_positions[{spec.name!r}]")
            ax = np.asarray(spec.axis, dtype=np.float64)
            unit_ax = ax / float(np.linalg.norm(ax))
            T = T @ make_se3(np.eye(3, dtype=np.float64), unit_ax * q)

    if stop_at_joint_origin is not None:
        raise ValueError(f"Joint {stop_at_joint_origin!r} not found in serial chain.")

    if T_tip is not None:
        T = T @ T_tip
    return validate_se3(T)


__all__ = [
    "JointKind",
    "SerialJointSpec",
    "forward_kinematics_serial_chain",
]
