"""纯 ASCII 标签断言与严格有限 JSON 清洗工具（对标 ``e2e/validation.py``）。"""

from __future__ import annotations  # 启用延迟类型注解求值

import math  # 导入 math 用于 isfinite 有限浮点数校验
from pathlib import Path  # 导入 Path 以识别并序列化文件系统路径对象
from typing import Any  # 导入 Any 表示递归 JSON 清洗的任意输入/输出类型

import numpy as np  # 导入 NumPy 以识别 ndarray、标量与 MaskedArray


def assert_pure_ascii(text: str, name: str = "label") -> str:  # 断言文本仅含可打印纯 ASCII 字符
    """强制所有 Rerun / OpenCV UI 文本为可打印纯 ASCII（32..126），杜绝字形乱码。"""
    if not isinstance(text, str):  # 校验输入必须为 str 类型
        raise TypeError(f"{name} must be str, got {type(text).__name__}.")  # 非字符串输入抛出 TypeError
    bad = [ch for ch in text if ord(ch) < 32 or ord(ch) > 126]  # 收集所有超出可打印 ASCII 范围（32..126）的字符
    if bad:  # 若检测到控制字符或非 ASCII 字符
        raise ValueError(f"{name} contains non-ASCII characters {bad!r}: {text!r}")  # 抛出 ValueError 并列出非法字符与原文本
    return text  # 校验通过后原样返回文本


def sanitize_finite_json(obj: Any, path: str = "root") -> Any:  # 递归清洗对象为严格有限的原生 JSON 类型
    """递归将 numpy 标量/数组转为严格有限的原生 JSON 类型（拒绝 NaN / Inf / 复数 / MaskedArray）。"""
    if isinstance(obj, np.ma.MaskedArray) or obj is np.ma.masked:  # 拒绝 NumPy 掩码数组与 masked 哨兵
        raise ValueError(f"Masked value encountered in JSON report at {path}.")  # 发现掩码值时抛出 ValueError 并附带路径
    if isinstance(obj, dict):  # 字典分支：键强转为 str，值递归清洗
        return {str(k): sanitize_finite_json(v, f"{path}.{k}") for k, v in obj.items()}  # 递归清洗字典键值并拼接 JSON 路径
    if isinstance(obj, (list, tuple)):  # 列表或元组分支：统一转为 JSON 数组
        return [sanitize_finite_json(v, f"{path}[{i}]") for i, v in enumerate(obj)]  # 按索引递归清洗序列元素
    if isinstance(obj, np.ndarray):  # NumPy 数组分支：先转为 Python 嵌套列表
        return sanitize_finite_json(obj.tolist(), path)  # 将数组展开为列表后继续递归校验有限性
    if isinstance(obj, (bool, np.bool_)):  # 布尔分支置于 int 之前，避免 bool 被误转为 int
        return bool(obj)  # 统一转为 Python 原生 bool
    if isinstance(obj, (complex, np.complexfloating)):  # 拒绝原生或 NumPy 复数类型
        raise ValueError(f"Complex value encountered in JSON report at {path}: {obj!r}")  # JSON 不支持复数，抛出 ValueError
    if isinstance(obj, (np.floating, float)):  # 浮点分支：统一转换并校验有限性
        val = float(obj)  # 转为 Python 原生 float
        if not math.isfinite(val):  # 拦截 NaN、+Inf 和 -Inf
            raise ValueError(f"Non-finite float encountered in JSON report at {path}: {val!r}")  # 发现非有限浮点数时抛出 ValueError
        return val  # 返回已验证有限的原生 float
    if isinstance(obj, (np.integer, int)):  # 整数分支：覆盖原生 int 与 NumPy 整数标量
        return int(obj)  # 统一转为 Python 原生 int
    if isinstance(obj, Path):  # 路径对象分支
        return str(obj)  # 将 Path 转为字符串以便 JSON 序列化
    return obj  # 其余原生值（如 str、None）原样返回


__all__ = [  # 声明模块公开导出的符号列表
    "assert_pure_ascii",  # 导出纯 ASCII 字符串断言函数
    "sanitize_finite_json",  # 导出有限 JSON 递归清洗函数
]
