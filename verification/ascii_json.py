"""纯 ASCII 标签断言与严格有限 JSON 清洗工具（对标 ``e2e/validation.py``）。"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np


def assert_pure_ascii(text: str, name: str = "label") -> str:
    """强制所有 Rerun / OpenCV UI 文本为可打印纯 ASCII（32..126），杜绝字形乱码。"""
    if not isinstance(text, str):
        raise TypeError(f"{name} must be str, got {type(text).__name__}.")
    bad = [ch for ch in text if ord(ch) < 32 or ord(ch) > 126]
    if bad:
        raise ValueError(f"{name} contains non-ASCII characters {bad!r}: {text!r}")
    return text


def sanitize_finite_json(obj: Any, path: str = "root") -> Any:
    """递归将 numpy 标量/数组转为严格有限的原生 JSON 类型（拒绝 NaN / Inf / 复数 / MaskedArray）。"""
    if isinstance(obj, np.ma.MaskedArray) or obj is np.ma.masked:
        raise ValueError(f"Masked value encountered in JSON report at {path}.")
    if isinstance(obj, dict):
        return {str(k): sanitize_finite_json(v, f"{path}.{k}") for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize_finite_json(v, f"{path}[{i}]") for i, v in enumerate(obj)]
    if isinstance(obj, np.ndarray):
        return sanitize_finite_json(obj.tolist(), path)
    if isinstance(obj, (bool, np.bool_)):
        return bool(obj)
    if isinstance(obj, (complex, np.complexfloating)):
        raise ValueError(f"Complex value encountered in JSON report at {path}: {obj!r}")
    if isinstance(obj, (np.floating, float)):
        val = float(obj)
        if not math.isfinite(val):
            raise ValueError(f"Non-finite float encountered in JSON report at {path}: {val!r}")
        return val
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    if isinstance(obj, Path):
        return str(obj)
    return obj


__all__ = [
    "assert_pure_ascii",
    "sanitize_finite_json",
]
