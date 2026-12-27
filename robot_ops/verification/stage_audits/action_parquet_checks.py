"""Stage 3 LeRobot Parquet 读取、动作清单与 50 步块锚定统计量核验辅助。"""

from __future__ import annotations  # 启用延迟类型注解求值

from pathlib import Path  # 路径规范化与 Parquet 递归扫描
from typing import Any  # JSON 原始对象与返回值类型标注

import numpy as np  # 数组拼接、布尔掩码与分位数统计

from policy_contract import EXPECTED_ACTION_CHUNK_REPRESENTATION, CANONICAL_20D_ACTION_FIELDS
from verification.dataset_checks import AuditManifest, is_exact_int, load_lerobot_parquet_episodes_strict, verify_vector_stats


def load_lerobot_parquet_episodes(dataset_dir: Path) -> list[dict[str, Any]]:
    result = load_lerobot_parquet_episodes_strict(dataset_dir)
    if result["schema_mismatches"]:
        raise ValueError("; ".join(result["schema_mismatches"]))
    return result["episodes"]


def check_action_manifest(  # 校验三份动作契约元数据 JSON
    info_raw: Any,  # info.json 反序列化原始对象
    deploy_meta_raw: Any,  # autolife_deploy_meta.json 原始对象
    chunk_stats_raw: Any,  # pi05_chunk_anchored_stats.json 原始对象
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any], bool, int, list[str]]:  # 返回规范字典、schema 标志、块长与错误列表
    """校验 ``info.json``、``autolife_deploy_meta.json`` 与 ``pi05_chunk_anchored_stats._meta`` 动作契约。"""
    manifest = AuditManifest(info_raw, deploy_meta_raw, chunk_stats_raw)
    chunk_size = manifest.deploy.get("chunk_size")
    if type(chunk_size) is not int or chunk_size < 1:
        manifest.mismatches.append(f"autolife_deploy_meta.chunk_size={chunk_size!r} must be a positive int")
        chunk_size = 50
    manifest.check_fields(
        CANONICAL_20D_ACTION_FIELDS,
        {"action_chunk_representation": EXPECTED_ACTION_CHUNK_REPRESENTATION, "chunk_size": chunk_size},
    )
    return (
        manifest.info, manifest.deploy, manifest.stats, manifest.stats_meta,
        manifest.schema_ok["action"], chunk_size, manifest.mismatches,
    )


def verify_chunk_action_stats(  # 独立重算并核验块锚定动作 6 项统计量与样本数
    flat_chunks: np.ndarray,  # 展开后的块锚定动作矩阵，形状 (N, 20)
    chunk_stats: dict[str, Any],  # 已加载的 pi05_chunk_anchored_stats.json 对象
    stats_meta: dict[str, Any],  # 统计文件中的 _meta 子字典
) -> tuple[bool, dict[str, float | None], list[str]]:  # 返回通过标志、各项最大绝对误差与错误列表
    """独立重算并核对 50 步块锚定动作 6 项统计量与样本计数。"""
    stat_diffs, mismatches = verify_vector_stats(flat_chunks, "action", len(flat_chunks), chunk_stats)
    if not is_exact_int(stats_meta.get("num_chunk_action_samples"), int(flat_chunks.shape[0])):  # 核验 _meta 样本数等于展开行数 N
        # 报告 _meta 样本数与实际行数偏差
        mismatches.append(
            f"pi05_chunk_anchored_stats._meta.num_chunk_action_samples={stats_meta.get('num_chunk_action_samples')!r} != {int(flat_chunks.shape[0])}"  # 格式化双方数值
        )  # 结束样本数错误追加
    return not mismatches, stat_diffs, mismatches  # 无任何不匹配项时返回 ok=True


__all__ = [  # 导出模块公开接口列表
    "check_action_manifest",  # 动作元数据契约校验函数
    "is_exact_int",  # 排除 bool 的严格整数比对工具
    "load_lerobot_parquet_episodes",  # 按 episode 读取 Parquet 的加载器
    "verify_chunk_action_stats",  # 块锚定统计量重算核验函数
]  # 结束导出列表
