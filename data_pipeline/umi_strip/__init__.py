"""``data_pipeline.umi_strip`` —— 三路 ``umi_ego`` → 双腕纯 ``umi`` LeRobot v3.0 无损剥离与验收子包。

单功能模块划分：
- ``parquet_io``：Parquet 表/列读取、原子写出、JSON/文件 IO 与页脚元数据清理
- ``source_discovery``：``UmiEgoSource`` 清单核验与分片扫描
- ``chunk_stats``：逐维精确向量统计量与 50 步块锚定动作统计量重算
- ``inter_hand_invariants``：Episode 级双爪 SE(3) 闭合、夹爪对齐、末帧保持与左爪 ``I_4`` 校验
- ``data_pass``：Parquet 状态列重写与双腕视频零重编码复制/硬链接
- ``meta_pass``：``meta/`` 同步改写、标定指纹与导出报告生成
- ``strip_runner``：剥离主编排与原子目录替换
- ``verify``：剥离结果独立验收（含离线保护与方案 A 零 GPU 预检）
- ``strip_cli``：薄 CLI 参数解析与入口
"""

from __future__ import annotations

from data_pipeline.umi_strip.chunk_stats import (
    ALL_STAT_KEYS,
    STAT_VALUE_KEYS,
    compute_chunk_anchored_stats_from_episodes,
    compute_exact_vector_stats,
)
from data_pipeline.umi_strip.data_pass import (
    StrippedEpisodes,
    copy_wrist_videos,
    rewrite_data_parquets,
)
from data_pipeline.umi_strip.inter_hand_invariants import verify_episode_geometric_invariants
from data_pipeline.umi_strip.meta_pass import (
    UMI_STATE_FORMAT,
    build_umi_deploy_meta,
    compute_calibration_fingerprint,
    compute_umi_calibration_fingerprint,
    copy_tasks_and_provenance,
    rewrite_episode_meta,
    umi_camera_feature_map,
    write_deploy_meta,
    write_export_report,
    write_info_json,
    write_stats_files,
)
from data_pipeline.umi_strip.parquet_io import (
    WRIST_CAM_KEYS,
    VideoMode,
    check_metadata_no_head_camera,
    check_non_overlapping_paths,
    copy_or_link_file,
    json_deepcopy,
    read_int_column,
    read_json,
    read_parquet_schema,
    read_parquet_table,
    read_vector_column,
    sanitize_schema_metadata_drop_columns,
    sorted_chunk_parquets,
    write_json,
    write_parquet_atomic,
)
from data_pipeline.umi_strip.source_discovery import (
    REQUIRED_FEATURES,
    REQUIRED_META_FILES,
    STRIPPABLE_EGO_STATE_FORMATS,
    UmiEgoSource,
    load_and_validate_source,
)
from data_pipeline.umi_strip.strip_cli import build_arg_parser, main
from data_pipeline.umi_strip.strip_runner import strip_umi_ego_dataset_to_umi
from data_pipeline.umi_strip.verify import verify_stripped_umi_dataset
from policy_contract import (
    IDENTITY_POSE9D_F32,
    IDENTITY_POSE9D_F64,
    transform_state_umi_ego_to_umi,
)

__all__ = [
    "ALL_STAT_KEYS",
    "IDENTITY_POSE9D_F32",
    "IDENTITY_POSE9D_F64",
    "REQUIRED_FEATURES",
    "REQUIRED_META_FILES",
    "STAT_VALUE_KEYS",
    "STRIPPABLE_EGO_STATE_FORMATS",
    "StrippedEpisodes",
    "UMI_STATE_FORMAT",
    "UmiEgoSource",
    "VideoMode",
    "WRIST_CAM_KEYS",
    "build_arg_parser",
    "build_umi_deploy_meta",
    "check_metadata_no_head_camera",
    "check_non_overlapping_paths",
    "compute_calibration_fingerprint",
    "compute_chunk_anchored_stats_from_episodes",
    "compute_exact_vector_stats",
    "compute_umi_calibration_fingerprint",
    "copy_or_link_file",
    "copy_tasks_and_provenance",
    "copy_wrist_videos",
    "json_deepcopy",
    "load_and_validate_source",
    "main",
    "read_int_column",
    "read_json",
    "read_parquet_schema",
    "read_parquet_table",
    "read_vector_column",
    "rewrite_data_parquets",
    "rewrite_episode_meta",
    "sanitize_schema_metadata_drop_columns",
    "sorted_chunk_parquets",
    "strip_umi_ego_dataset_to_umi",
    "transform_state_umi_ego_to_umi",
    "umi_camera_feature_map",
    "verify_episode_geometric_invariants",
    "verify_stripped_umi_dataset",
    "write_deploy_meta",
    "write_export_report",
    "write_info_json",
    "write_json",
    "write_parquet_atomic",
    "write_stats_files",
]
