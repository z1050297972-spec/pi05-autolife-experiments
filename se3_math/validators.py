"""严格实数/数组数值校验原语（纯 NumPy，fail-closed）。

统一拒绝 bool / np.bool_ / MaskedArray / 字符串 / 复数 / timedelta / datetime / NaN / Inf，
供整个 ``se3_math``、``rigid_body`` 与 ``relative_pose`` 原子包共享。
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np


def reject_booleans(obj: Any, name: str) -> None:
    """递归拒绝 bool / np.bool_（含 object 数组与嵌套 list/tuple）。"""
    if isinstance(obj, (bool, np.bool_)):
        raise ValueError(f"{name} must be numeric, not boolean.")
    if isinstance(obj, np.ndarray):
        if obj.dtype == np.bool_:
            raise ValueError(f"{name} must have numeric dtype, not bool.")
        if obj.dtype == object:
            for item in obj.flat:
                reject_booleans(item, name)
        return
    if isinstance(obj, (list, tuple)):
        for item in obj:
            reject_booleans(item, name)


def as_finite_float(value: object, name: str) -> float:
    """严格转换为有限实数标量（拒绝 bool / MaskedArray / 字符串 / 复数 / 时间类型 / NaN / Inf）。"""
    if (
        isinstance(
            value,
            (
                bool,
                np.bool_,
                np.timedelta64,
                np.datetime64,
                complex,
                np.complexfloating,
                str,
                bytes,
                np.ma.MaskedArray,
            ),
        )
        or value is np.ma.masked
    ):
        raise ValueError(f"{name} must be finite real, got {type(value).__name__}: {value!r}")
    if isinstance(value, np.ndarray):
        if value.ndim != 0 or value.dtype == np.bool_ or value.dtype.kind not in ("i", "u", "f"):
            raise ValueError(
                f"{name} must be a finite real scalar, got ndarray(shape={value.shape}, dtype={value.dtype})."
            )
    try:
        out = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must be finite real, got {type(value).__name__}: {value!r}") from exc
    if not math.isfinite(out):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return out


def as_finite_int(value: object, name: str) -> int:
    """严格转换为有限精确整数（拒绝 bool / np.bool_ / float / ndarray / MaskedArray / 字符串）。"""
    if (
        isinstance(value, (bool, np.bool_, np.ndarray, np.ma.MaskedArray))
        or value is np.ma.masked
        or not isinstance(value, (int, np.integer))
    ):
        raise ValueError(f"{name} must be an exact integer, got {type(value).__name__}: {value!r}")
    return int(value)


def as_finite_vec(value: object, length: int, name: str) -> np.ndarray:
    """严格转换为长度为 ``length`` 的有限 float64 一维向量。"""
    n = as_finite_int(length, "length")
    if n < 0:
        raise ValueError(f"length must be >= 0, got {n}.")
    if isinstance(value, np.ma.MaskedArray):
        raise ValueError(f"{name} must not be a MaskedArray.")
    if not isinstance(value, np.ndarray):
        if not isinstance(value, (list, tuple)) or len(value) != n:
            raise ValueError(f"{name} must be 1D numeric len {n}.")
        return np.array([as_finite_float(x, f"{name}[{i}]") for i, x in enumerate(value)], dtype=np.float64)
    if value.dtype.kind not in ("i", "u", "f") or value.dtype == np.bool_ or value.ndim != 1 or value.shape[0] != n:
        raise ValueError(f"{name} must be 1D numeric len {n}, got shape={value.shape}, dtype={value.dtype}")
    out = value.astype(np.float64, copy=True)
    if not np.all(np.isfinite(out)):
        raise ValueError(f"{name} contains non-finite values.")
    return out


def as_float_array(obj: Any, shape: tuple[int, ...], name: str) -> np.ndarray:
    """严格转换为指定形状的有限实数 float64 数组（拒绝 bool / 字符串 / 复数 / MaskedArray）。"""
    if isinstance(obj, np.ma.MaskedArray):
        raise ValueError(f"{name} must not be a MaskedArray.")
    reject_booleans(obj, name)
    if isinstance(obj, np.ndarray):
        if obj.shape != shape:
            raise ValueError(f"{name} must have shape {shape}, got {obj.shape}.")
        if obj.dtype == object:
            flat = [as_finite_float(x, name) for x in obj.flat]
            return np.array(flat, dtype=np.float64).reshape(shape)
        if obj.dtype.kind not in ("i", "u", "f") or obj.dtype == np.bool_:
            raise ValueError(f"{name} must have real numeric dtype, got {obj.dtype}.")
        arr = obj.astype(np.float64, copy=True)
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"{name} contains non-finite values.")
        return arr
    try:
        raw = np.asarray(obj, dtype=object)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a numeric array: {exc}") from exc
    if raw.shape != shape:
        raise ValueError(f"{name} must have shape {shape}, got {raw.shape}.")
    flat = [as_finite_float(x, name) for x in raw.flat]
    return np.array(flat, dtype=np.float64).reshape(shape)


__all__ = [
    "as_finite_float",
    "as_finite_int",
    "as_finite_vec",
    "as_float_array",
    "reject_booleans",
]
