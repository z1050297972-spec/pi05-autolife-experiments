"""``data_pipeline`` —— Pika 原始多传感器同步体检、π0.5 LeRobot v3.0 转换与纯 UMI 剥离包。

包含三个单功能原子化子包与交互式终端入口：
- ``data_pipeline.raw_sync``：精确 int64 纳秒时间戳对齐、10 组频率与对等同步差体检、
  SO(3) 高频位姿跳变/冻结筛查、O(N) DP 重复帧消解与连续切段；
- ``data_pipeline.pi05_export``：Pika 原始采集数据 → π0.5 微调就绪 LeRobot v3.0 导出（支持 inter_hand + 虚拟相机）；
- ``data_pipeline.umi_strip``：三路 ``umi_ego`` → 双腕纯 ``umi`` LeRobot v3.0 无损剥离、
  双爪 SE(3) 几何不变量校验、块锚定统计量重算与独立验收；
- ``data_pipeline.interactive_cli``：串联原始数据检测展示、``raw_sync``、LeRobot v3 转换、``umi_strip``、
  输出路径持久化与 ``log.json`` 记录的终端交互启动脚本。
"""

from __future__ import annotations

from data_pipeline.dataset_inspector import (
    LeRobotDatasetSummary,
    RawDatasetSummary,
    classify_path,
    inspect_lerobot_v3_dataset,
    inspect_raw_dataset,
)
from data_pipeline.pi05_export import export_dataset_to_pi05_lerobot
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
    "LeRobotDatasetSummary",
    "RawDatasetSummary",
    "align_and_filter_episode",
    "classify_path",
    "export_dataset_to_pi05_lerobot",
    "inspect_lerobot_v3_dataset",
    "inspect_raw_dataset",
    "strip_umi_ego_dataset_to_umi",
    "verify_stripped_umi_dataset",
]
