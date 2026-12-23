# `data_pipeline`

Pika 原始多传感器同步体检与 LeRobot v3.0 数据集无损转换包，所有几何运算、20D 契约与 `SE(3)` 连乘统一复用 `se3_math` 与 `relative_pose`。

## 子包与单功能模块划分

### 1. `data_pipeline/raw_sync/` —— 原始采集同步体检与对齐切段

| 模块 | 职责 |
| :--- | :--- |
| [`raw_sync/models.py`](raw_sync/models.py) | 原始通道常量与 `FilterConfig`、`RawChannelStream`、`ChannelGroupStat`、`PeerDeltaGroupStat`、`PoseJumpEvent`、`PoseChannelReport`、`SegmentSlice`、`EpisodeFilterPlan` |
| [`raw_sync/timestamp_cadence.py`](raw_sync/timestamp_cadence.py) | 精确 `int64` 纳秒时间戳解析、有理数帧率步长边界计算与最近邻索引匹配 |
| [`raw_sync/channel_loader.py`](raw_sync/channel_loader.py) | 原始传感器通道自动发现、不可读目录告警隔离与流加载 |
| [`raw_sync/sync_stats.py`](raw_sync/sync_stats.py) | N 组单通道原始频率统计与跨通道对等同步时间差（peer delta）统计 |
| [`raw_sync/pose_jump_detector.py`](raw_sync/pose_jump_detector.py) | 基于 `se3_math.rotation_matrix.geodesic_angle_deg_batch` 的高频 `SO(3)` 位姿跳变、冻结检测与欧拉角翻折审计 |
| [`raw_sync/duplicate_frame_dp.py`](raw_sync/duplicate_frame_dp.py) | 全局最优 $O(N)$ 动态规划重复图像帧消解 |
| [`raw_sync/segment_slicer.py`](raw_sync/segment_slicer.py) | 有效帧掩码连续切段、最短片段过滤与尾部静态裁剪 |
| [`raw_sync/episode_aligner.py`](raw_sync/episode_aligner.py) | 单集对齐体检总编排 `align_and_filter_episode` |
| [`raw_sync/filter_cli.py`](raw_sync/filter_cli.py) | `discover_episode_dirs`、`format_plan_summary` 与命令行入口 `main()` |

### 2. `data_pipeline/umi_strip/` —— 三路 `umi_ego` → 纯双腕 `umi` 无损剥离

| 模块 | 职责 |
| :--- | :--- |
| [`umi_strip/parquet_io.py`](umi_strip/parquet_io.py) | Parquet 表/列读取、临时文件原子写出、JSON/文件 IO 与页脚 `b"huggingface"`/`b"pandas"` 头摄清理 |
| [`umi_strip/source_discovery.py`](umi_strip/source_discovery.py) | `UmiEgoSource` 源数据集契约 fail-fast 核验与分片路径扫描 |
| [`umi_strip/chunk_stats.py`](umi_strip/chunk_stats.py) | 逐维精确 float64 统计量（左爪常数 `I_4` 锁）与 50 步块锚定动作统计量重算 |
| [`umi_strip/inter_hand_invariants.py`](umi_strip/inter_hand_invariants.py) | Episode 级双爪 `SE(3)` 闭合 $H_{t+1} = \Delta_L^{-1} H_t \Delta_R$、夹爪对齐、末帧原地保持与左爪 `I_4` 校验 |
| [`umi_strip/data_pass.py`](umi_strip/data_pass.py) | Parquet 状态列代数消元重写（调用 `relative_pose.inter_hand_state.transform_state_umi_ego_to_umi`）与双腕视频零重编码硬链接/复制 |
| [`umi_strip/meta_pass.py`](umi_strip/meta_pass.py) | `meta/episodes/*.parquet`、`info.json`、`stats.json`、`pi05_chunk_anchored_stats.json`、`autolife_deploy_meta.json` 与标定指纹生成 |
| [`umi_strip/strip_runner.py`](umi_strip/strip_runner.py) | `strip_umi_ego_dataset_to_umi` 暂存构建与原子替换主编排 |
| [`umi_strip/verify.py`](umi_strip/verify.py) | `verify_stripped_umi_dataset` 独立验收（含 `HF_HUB_OFFLINE` 离线保护、防 `uint8` 下溢像素差与 `train.scheme_a.dry_run` 联动） |
| [`umi_strip/strip_cli.py`](umi_strip/strip_cli.py) | 薄 CLI 参数解析与入口 `main()` |

## 常用命令行

```bash
# 1. 原始采集同步体检（支持单条 episode 或数据集根目录）
/home/shawn/miniconda3/envs/lerobot/bin/python \
  "/home/shawn/Desktop/pi0.5微调实验记录/data_pipeline/raw_sync/filter_cli.py" \
  /home/shawn/pika_datasets/test/episode0 --output-plan ./plan.json

# 2. 三路 umi_ego 无损剥离为纯双腕 umi 并验收
/home/shawn/miniconda3/envs/lerobot/bin/python \
  "/home/shawn/Desktop/pi0.5微调实验记录/data_pipeline/umi_strip/strip_cli.py" \
  --src /home/shawn/pika_datasets/<umi_ego_dir> \
  --dst /home/shawn/pika_datasets/<umi_dir> \
  --video-mode copy --verify

# 3. 运行单元测试
cd "/home/shawn/Desktop/pi0.5微调实验记录" && \
  /home/shawn/miniconda3/envs/lerobot/bin/python -m pytest -W ignore data_pipeline/tests
```
