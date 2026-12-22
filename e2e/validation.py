"""e2e 模块共享的严格数值、SE(3) 与 JSON 校验原语。

几何与正交校验一律复用 ``common.geometry`` 单一真源，并补充严格整数、范围边界、
纯 ASCII UI 文本与 JSON 有限值清洗辅助函数。
"""

from __future__ import annotations

import math
from typing import Any, Sequence

import numpy as np

from common.geometry import (
    as_finite_float,
    as_finite_vec,
    as_float_array,
    make_se3,
    quat_xyzw_to_rotmat,
    reject_booleans,
    rotmat_to_rotvec,
    validate_rotation_matrix,
)

__all__ = [
    "assert_pure_ascii",
    "is_bool_like",
    "parse_finite_vec",
    "pose_to_se3",
    "req_finite_float",
    "req_strict_int",
    "sanitize_json_strict",
    "se3_error",
    "validate_se3_matrix",
]


def assert_pure_ascii(text: str, field_name: str = "label") -> str:
    """强制所有 Rerun UI 文本为纯 ASCII（32..126），杜绝 egui 中文字形乱码。"""
    if not isinstance(text, str):
        raise TypeError(f"{field_name} must be str, got {type(text).__name__}.")
    bad = [ch for ch in text if ord(ch) < 32 or ord(ch) > 126]
    if bad:
        raise ValueError(f"{field_name} contains non-ASCII characters {bad!r}: {text!r}")
    return text


def is_bool_like(v: Any) -> bool:
    return isinstance(v, (bool, np.bool_))


def req_strict_int(
    value: Any,
    name: str,
    *,
    min_val: int | None = None,
    max_val: int | None = None,
) -> int:
    if isinstance(value, np.ndarray) or is_bool_like(value) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be a strict int, got {type(value).__name__}: {value!r}")
    iv = int(value)
    if min_val is not None and iv < min_val:
        raise ValueError(f"{name}={iv} must be >= {min_val}.")
    if max_val is not None and iv > max_val:
        raise ValueError(f"{name}={iv} must be <= {max_val}.")
    return iv


def req_finite_float(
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


def parse_finite_vec(value: Any, length: int, name: str) -> np.ndarray:
    if isinstance(value, np.ma.MaskedArray):
        raise ValueError(f"{name} must not be a MaskedArray.")
    reject_booleans(value, name)
    return as_finite_vec(value, length, name)


def validate_se3_matrix(T: Any, name: str) -> np.ndarray:
    """严格校验 4x4 有限刚体变换矩阵 SE(3)（拦截 bool / 字符串 / 复数 / MaskedArray / NaN / Inf / 非正交矩阵）。"""
    if isinstance(T, np.ma.MaskedArray):
        raise ValueError(f"{name} must not be a MaskedArray.")
    out = as_float_array(T, (4, 4), name)
    if float(np.max(np.abs(out[3] - np.array([0.0, 0.0, 0.0, 1.0])))) > 1e-6:
        raise ValueError(f"{name} bottom row must be [0, 0, 0, 1].")
    validate_rotation_matrix(out[:3, :3], atol=1e-4)
    return out


def se3_error(T_target: np.ndarray, T_actual: np.ndarray) -> tuple[float, float]:
    """返回两个 SE(3) 位姿间的位置误差（mm）与测地旋转误差（deg）。"""
    pos_mm = float(np.linalg.norm(T_target[:3, 3] - T_actual[:3, 3]) * 1000.0)
    rot_rad = float(np.linalg.norm(rotmat_to_rotvec(T_target[:3, :3] @ T_actual[:3, :3].T)))
    return pos_mm, math.degrees(rot_rad)


def pose_to_se3(pos: Sequence[float] | np.ndarray, quat_xyzw: Sequence[float] | np.ndarray) -> np.ndarray:
    """将位置与单位四元数 ``[qx, qy, qz, qw]`` 构造为 4x4 SE(3)（严格拦截非单位四元数）。"""
    q = parse_finite_vec(quat_xyzw, 4, "quat_xyzw")
    qn = float(np.linalg.norm(q))
    if not (abs(qn - 1.0) <= 1e-4):
        raise ValueError(f"quat_xyzw must be unit-length (|norm-1|<=1e-4), got norm={qn:.6g}")
    return make_se3(quat_xyzw_to_rotmat(q), parse_finite_vec(pos, 3, "pos"))


def sanitize_json_strict(obj: Any) -> Any:
    """递归将 numpy 标量/数组转为严格有限的原生 JSON 类型（拒绝 NaN / Inf）。"""
    if isinstance(obj, dict):
        return {str(k): sanitize_json_strict(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize_json_strict(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return sanitize_json_strict(obj.tolist())
    if isinstance(obj, (np.floating, float)):
        val = float(obj)
        if not math.isfinite(val):
            raise ValueError(f"Non-finite float encountered in JSON report: {val!r}")
        return val
    if isinstance(obj, (np.integer, int)) and not is_bool_like(obj):
        return int(obj)
    if is_bool_like(obj):
        return bool(obj)
    return obj
