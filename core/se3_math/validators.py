"""严格实数、布尔、整数与数组数值校验原语（纯 NumPy，fail-closed）。

统一拒绝非预期布尔值、MaskedArray、字符串、复数、时间类型与 NaN/Inf。
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np


def reject_booleans(val: Any, name: str = "value") -> None:
    """递归拒绝 ``bool`` / ``np.bool_``（含布尔数组、``object`` 数组与嵌套 ``list``/``tuple``）。"""
    if isinstance(val, (bool, np.bool_)):
        raise ValueError(f"{name} must be numeric, not boolean.")
    if isinstance(val, np.ndarray):
        if val.dtype == np.bool_:
            raise ValueError(f"{name} must have numeric dtype, not bool.")
        if val.dtype == object:
            for item in val.flat:
                reject_booleans(item, name)
        return
    if isinstance(val, (list, tuple)):
        for item in val:
            reject_booleans(item, name)


def _reject_masked(val: Any, name: str) -> None:
    if isinstance(val, np.ma.MaskedArray) or val is np.ma.masked:
        raise ValueError(f"{name} must not be a MaskedArray.")
    if isinstance(val, (list, tuple)):
        for item in val:
            _reject_masked(item, name)


def as_strict_bool(val: Any, name: str = "value") -> bool:
    """仅接受原生 Python ``bool``，其余任何类型（含 ``0/1`` 与 ``np.bool_``）一律抛 ``ValueError``。"""
    if type(val) is not bool:
        raise ValueError(f"{name} must be bool, got {type(val).__name__}: {val!r}.")
    return val


def _parse_finite_int(val: Any, name: str) -> int:
    if (
        isinstance(val, (bool, np.bool_, np.ndarray, np.ma.MaskedArray))
        or val is np.ma.masked
        or not isinstance(val, (int, np.integer))
    ):
        raise ValueError(f"{name} must be an exact integer, got {type(val).__name__}: {val!r}")
    return int(val)


def as_finite_int(
    val: Any,
    name: str = "value",
    *,
    min_val: int | None = None,
    max_val: int | None = None,
) -> int:
    """严格转换为精确整数（拒绝 bool / float / ndarray / MaskedArray / 字符串），可选闭区间校验。"""
    out = _parse_finite_int(val, name)
    lo = None if min_val is None else _parse_finite_int(min_val, "min_val")
    hi = None if max_val is None else _parse_finite_int(max_val, "max_val")
    if lo is not None and hi is not None and lo > hi:
        raise ValueError(f"Invalid bounds for {name}: min_val ({lo}) > max_val ({hi}).")
    if lo is not None and out < lo:
        raise ValueError(f"{name} must be >= {lo}, got {out}.")
    if hi is not None and out > hi:
        raise ValueError(f"{name} must be <= {hi}, got {out}.")
    return out


def as_positive_int(val: Any, name: str = "value") -> int:
    """严格转换为正整数（``>= 1``）。"""
    return as_finite_int(val, name, min_val=1)


def _parse_finite_float(val: Any, name: str) -> float:
    if (
        isinstance(
            val,
            (
                bool,
                np.bool_,
                np.timedelta64,
                np.datetime64,
                complex,
                np.complexfloating,
                str,
                bytes,
                bytearray,
                np.ma.MaskedArray,
            ),
        )
        or val is np.ma.masked
    ):
        raise ValueError(f"{name} must be finite real, got {type(val).__name__}: {val!r}")
    if isinstance(val, np.ndarray):
        if val.ndim != 0 or val.dtype == np.bool_ or val.dtype.kind not in ("i", "u", "f"):
            raise ValueError(
                f"{name} must be a finite real scalar, got ndarray(shape={val.shape}, dtype={val.dtype})."
            )
    try:
        out = float(val)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must be finite real, got {type(val).__name__}: {val!r}") from exc
    if not math.isfinite(out):
        raise ValueError(f"{name} must be finite, got {val!r}")
    return out


def as_finite_float(
    val: Any,
    name: str = "value",
    *,
    min_val: float | None = None,
    max_val: float | None = None,
) -> float:
    """严格转换为有限实数标量（仅接受实数标量或 0D 实数 ndarray），可选闭区间 ``[min_val, max_val]`` 校验。"""
    out = _parse_finite_float(val, name)
    lo = None if min_val is None else _parse_finite_float(min_val, "min_val")
    hi = None if max_val is None else _parse_finite_float(max_val, "max_val")
    if lo is not None and hi is not None and lo > hi:
        raise ValueError(f"Invalid bounds for {name}: min_val ({lo}) > max_val ({hi}).")
    if lo is not None and out < lo:
        raise ValueError(f"{name} must be >= {lo}, got {out}.")
    if hi is not None and out > hi:
        raise ValueError(f"{name} must be <= {hi}, got {out}.")
    return out


def bound_scalar(
    val: Any,
    lo: float,
    hi: float,
    *,
    clip: bool = False,
    name: str = "value",
) -> float:
    """闭区间 ``[lo, hi]`` 标量边界约束：``clip=True`` 饱和钳位，``clip=False`` 越界抛 ``ValueError``。"""
    as_strict_bool(clip, "clip")
    v = _parse_finite_float(val, name)
    lo_f = _parse_finite_float(lo, "lo")
    hi_f = _parse_finite_float(hi, "hi")
    if lo_f > hi_f:
        raise ValueError(f"Invalid bounds for {name}: lo ({lo_f}) > hi ({hi_f}).")
    if clip:
        return max(lo_f, min(hi_f, v))
    if not (lo_f <= v <= hi_f):
        raise ValueError(f"{name}={v} outside [{lo_f}, {hi_f}].")
    return v


def as_finite_vec(
    val: Any,
    length: int,
    name: str = "vec",
    *,
    read_only: bool = False,
) -> np.ndarray:
    """严格转换为长度为 ``length`` 的有限 ``float64`` 一维向量。"""
    as_strict_bool(read_only, "read_only")
    n = as_finite_int(length, "length", min_val=0)
    if isinstance(val, np.ma.MaskedArray) or val is np.ma.masked:
        raise ValueError(f"{name} must not be a MaskedArray.")
    if not isinstance(val, np.ndarray):
        if not isinstance(val, (list, tuple)) or len(val) != n:
            raise ValueError(f"{name} must be 1D numeric len {n}.")
        out = np.array([_parse_finite_float(x, f"{name}[{i}]") for i, x in enumerate(val)], dtype=np.float64)
    else:
        if val.dtype.kind not in ("i", "u", "f") or val.dtype == np.bool_ or val.ndim != 1 or val.shape[0] != n:
            raise ValueError(f"{name} must be 1D numeric len {n}, got shape={val.shape}, dtype={val.dtype}")
        out = val.astype(np.float64, copy=True)
        if not np.all(np.isfinite(out)):
            raise ValueError(f"{name} contains non-finite values.")
    if read_only:
        out.setflags(write=False)
    return out


def as_float_array(
    val: Any,
    shape: tuple[int, ...],
    name: str = "array",
    *,
    read_only: bool = False,
) -> np.ndarray:
    """严格转换为指定形状的有限实数 ``float64`` 数组。"""
    as_strict_bool(read_only, "read_only")
    if not isinstance(shape, tuple) or any(
        isinstance(d, (bool, np.bool_)) or not isinstance(d, (int, np.integer)) or int(d) < 0 for d in shape
    ):
        raise ValueError(f"shape must be a tuple of non-negative integers, got {shape!r}.")
    target_shape = tuple(int(d) for d in shape)
    _reject_masked(val, name)
    reject_booleans(val, name)
    if isinstance(val, np.ndarray):
        if val.shape != target_shape:
            raise ValueError(f"{name} must have shape {target_shape}, got {val.shape}.")
        if val.dtype == object:
            flat = [_parse_finite_float(x, name) for x in val.flat]
            out = np.array(flat, dtype=np.float64).reshape(target_shape)
        else:
            if val.dtype.kind not in ("i", "u", "f") or val.dtype == np.bool_:
                raise ValueError(f"{name} must have real numeric dtype, got {val.dtype}.")
            out = val.astype(np.float64, copy=True)
            if not np.all(np.isfinite(out)):
                raise ValueError(f"{name} contains non-finite values.")
    else:
        try:
            raw = np.asarray(val, dtype=object)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{name} must be a numeric array: {exc}") from exc
        if raw.shape != target_shape:
            raise ValueError(f"{name} must have shape {target_shape}, got {raw.shape}.")
        flat = [_parse_finite_float(x, name) for x in raw.flat]
        out = np.array(flat, dtype=np.float64).reshape(target_shape)
    if read_only:
        out.setflags(write=False)
    return out


def as_real_numeric_array(
    val: Any,
    name: str = "array",
    *,
    ndim: int | None = None,
    dtype: Any = np.float64,
    copy: bool = False,
    read_only: bool = False,
) -> np.ndarray:
    """校验实数数值数组（拦截 ``MaskedArray``、``bool``、非 ``i/u/f`` dtype 与 NaN/Inf）。"""
    as_strict_bool(copy, "copy")
    as_strict_bool(read_only, "read_only")
    expected_ndim = None if ndim is None else as_finite_int(ndim, "ndim", min_val=0)
    _reject_masked(val, name)
    reject_booleans(val, name)
    if isinstance(val, np.ndarray):
        raw = val
    else:
        try:
            raw = np.asarray(val)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{name} must be a real numeric array: {exc}") from exc
    if raw.dtype == np.bool_ or raw.dtype.kind not in ("i", "u", "f"):
        raise ValueError(f"{name} must have real numeric dtype, got {raw.dtype}.")
    if expected_ndim is not None and raw.ndim != expected_ndim:
        raise ValueError(f"{name} must be {expected_ndim}D, got ndim={raw.ndim} with shape={raw.shape}.")
    if raw.dtype.kind == "f" and not np.all(np.isfinite(raw)):
        raise ValueError(f"{name} contains non-finite values.")
    if dtype is None:
        target_dtype = raw.dtype
    else:
        try:
            target_dtype = np.dtype(dtype)
        except TypeError as exc:
            raise ValueError(f"Invalid target dtype {dtype!r}.") from exc
        if target_dtype == np.bool_ or target_dtype.kind not in ("i", "u", "f"):
            raise ValueError(f"Target dtype must be real numeric, got {target_dtype}.")
    # read_only=True 时强制独立副本，避免修改调用方原数组的 writeable 标志或被调用方后续就地篡改
    out = raw.astype(target_dtype, copy=copy or read_only)
    if out.dtype.kind == "f" and not np.all(np.isfinite(out)):
        raise ValueError(f"{name} contains non-finite values.")
    if read_only:
        out.setflags(write=False)
    return out


def freeze_array(arr: Any, *, dtype: Any = np.float64) -> np.ndarray:
    """校验实数数组后深拷贝并冻结为只读（``write=False``）。"""
    return as_real_numeric_array(arr, "arr", dtype=dtype, copy=True, read_only=True)


__all__ = [
    "as_finite_float",
    "as_finite_int",
    "as_finite_vec",
    "as_float_array",
    "as_positive_int",
    "as_real_numeric_array",
    "as_strict_bool",
    "bound_scalar",
    "freeze_array",
    "reject_booleans",
]
