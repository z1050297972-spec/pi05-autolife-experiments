"""三路 ``umi_ego`` → 双腕纯 ``umi`` LeRobot v3.0 数据集无损剥离。

模块划分（依赖自上而下）：

- ``io``：Parquet / JSON / 文件 IO、页脚元数据清理与源数据集契约 fail-fast 校验
- ``geometry``：头摄系 → 双爪相对系 20D 状态代数消元与 episode 级 SE(3) 几何不变量校验
- ``stats``：逐维精确统计量（含左爪 ``I_4`` 常数锁）与方案 A 块锚定统计量重算
- ``data_pass``：改写 ``data/*.parquet`` 状态列并校验物理行序
- ``meta_pass``：改写 ``meta/``（episodes、info、stats、部署元数据与标定指纹、导出报告）
- ``strip``：剥离主流程（暂存目录构建 → 原子替换与回滚）
- ``verify``：剥离结果相对源数据集的独立验收（衔接 ``train.scheme_a.dry_run``）

命令行入口见 ``data_tools/strip_head_to_umi.py``。
"""

from data_tools.umi_strip.strip import strip_umi_ego_dataset_to_umi
from data_tools.umi_strip.verify import verify_stripped_umi_dataset

__all__ = [
    "strip_umi_ego_dataset_to_umi",
    "verify_stripped_umi_dataset",
]
