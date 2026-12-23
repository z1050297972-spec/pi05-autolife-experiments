"""``data_pipeline`` —— Pika 原始多传感器同步体检与 LeRobot v3.0 数据集无损转换包。

包含两个单功能原子化子包：
- ``data_pipeline.raw_sync``：精确 int64 纳秒时间戳对齐、10 组频率与对等同步差体检、
  SO(3) 高频位姿跳变/冻结筛查、O(N) DP 重复帧消解与连续切段；
- ``data_pipeline.umi_strip``：三路 ``umi_ego`` → 双腕纯 ``umi`` LeRobot v3.0 无损剥离、
  双爪 SE(3) 几何不变量校验、块锚定统计量重算与独立验收。
"""

from __future__ import annotations

from data_pipeline.raw_sync import (
    EpisodeFilterPlan,
    FilterConfig,
    align_and_filter_episode,
)
from data_pipeline.umi_strip import (
    strip_umi_ego_dataset_to_umi,
    verify_stripped_umi_dataset,
)

__all__ = [
    "EpisodeFilterPlan",
    "FilterConfig",
    "align_and_filter_episode",
    "strip_umi_ego_dataset_to_umi",
    "verify_stripped_umi_dataset",
]
