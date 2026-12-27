# `data_pipeline`

L2 工作站离线 Pika 原始多传感器同步体检、π0.5 LeRobot v3.0 导出与纯 UMI 无损剥离包。仅单向依赖 `se3_math`、`rigid_body`、`relative_pose`、`spatial_calibration`、`embodiment_specs`、`virtual_camera`、`gripper_mapping` 与 `policy_contract`（零 `train` / `robot_safety` / `robot_posture` / `inference` 跨层依赖）。

## 子包与单功能模块划分

### 1. `data_pipeline/raw_sync/` —— 原始采集同步体检与对齐切段

| 模块 | 职责 |
| :--- | :--- |
| `raw_sync/models.py` | 复用 `embodiment_specs.pika` 原始通道常量与 `policy_contract.validate_state_mode`，定义 `FilterConfig`、`EpisodeFilterPlan` 等数据结构 |
| `raw_sync/timestamp_cadence.py` | 精确 `int64` 纳秒时间戳解析、有理数帧率步长边界计算与最近邻索引匹配 |
| `raw_sync/channel_loader.py` | 原始传感器通道发现、位姿流加载（复用 `spatial_calibration.load_pose_json_se3`）与夹爪物理米读取 |
| `raw_sync/sync_stats.py` | 单通道原始频率统计与跨通道对等同步时间差（peer delta）统计 |
| `raw_sync/pose_jump_detector.py` | 基于 `se3_math.geodesic_angle_deg_batch` 的高频 `SO(3)` 位姿跳变、冻结检测与欧拉角翻折审计 |
| `raw_sync/duplicate_frame_dp.py` | 全局最优 $O(N)$ 动态规划重复图像帧消解 |
| `raw_sync/segment_slicer.py` | 有效帧掩码连续切段、最短片段过滤与尾部静态裁剪 |
| `raw_sync/double_click_trim.py` | Pika 双爪尾部双击停止/退出脉冲检测与截止时间戳定位 |
| `raw_sync/episode_aligner.py` | 单集对齐体检总编排 `align_and_filter_episode`（支持严格对齐、因果 ZOH 单帧桥接与双击裁剪） |
| `raw_sync/filter_cli.py` | 命令行与交互入口共用 `filter_episodes`，由 `FilterBatch` 汇总并保存过滤计划 |

### 2. `data_pipeline/pi05_export/` —— Pika 原始采集 → π0.5 LeRobot v3.0 转换

| 模块 | 职责 |
| :--- | :--- |
| `pi05_export/exporter.py` | 调用 `raw_sync.align_and_filter_episode` 获取对齐片段，组合 `embodiment_specs`、`spatial_calibration`、`virtual_camera`、`gripper_mapping` 与 `policy_contract` 导出 LeRobot v3.0 数据集（`export_dataset_to_pi05_lerobot`） |

导出和剥离共用 `staged_dataset`，先写到目标同一文件系统的临时目录，写完再替换。覆盖时需要同时容纳新旧两份数据。交互入口按用户的覆盖选择执行。直接调用 `export_dataset_to_pi05_lerobot` 保留原来的覆盖行为，可传 `overwrite=False` 拒绝覆盖。

### 3. `data_pipeline/umi_strip/` —— 三路 `umi_ego` → 纯双腕 `umi` 无损剥离

| 模块 | 职责 |
| :--- | :--- |
| `umi_strip/parquet_io.py` | Parquet 表/列读写、原子落盘与页脚 `b"huggingface"`/`b"pandas"` 头摄清理 |
| `umi_strip/source_discovery.py` | `UmiEgoSource` 源数据集 `policy_contract` 契约 fail-fast 核验与分片路径扫描 |
| `umi_strip/chunk_stats.py` | 逐维精确 `float64` 统计量（左爪常数 `I_4` 锁）与 50 步块锚定动作统计量重算 |
| `umi_strip/inter_hand_invariants.py` | Episode 级双爪 `SE(3)` 闭合 $H_{t+1} = \Delta_L^{-1} H_t \Delta_R$、夹爪对齐、末帧保持与左爪 `I_4` 校验 |
| `umi_strip/data_pass.py` | Parquet 状态列代数消元重写（调用 `policy_contract.transform_state_umi_ego_to_umi`）与双腕视频零重编码硬链接/复制 |
| `umi_strip/meta_pass.py` | `meta/episodes/*.parquet`、`info.json`、`stats.json`、`pi05_chunk_anchored_stats.json` 与 `autolife_deploy_meta.json` 生成 |
| `umi_strip/strip_runner.py` | `strip_umi_ego_dataset_to_umi` 组织剥离、校验与写入 |
| `umi_strip/verify.py` | `verify_stripped_umi_dataset` 独立验收（基于 `policy_contract` 自包含核验方案 A 20D 契约与块锚定统计量，零 `train` 依赖） |
| `umi_strip/strip_cli.py` | CLI 参数解析与入口 `main()` |

### 4. 可交互终端启动器与数据探测器

| 模块 | 职责 |
| :--- | :--- |
| `dataset_inspector.py` | 自动识别单条 episode / 原始任务目录 / LeRobot v3 目录（`classify_path`, `inspect_raw_dataset`, `inspect_lerobot_v3_dataset`） |
| `launcher_state.py` | 输出根目录持久化与 `<output_root>/log.json` 原子追加记录 |
| `interactive_cli.py` | 串联原始数据体检、LeRobot v3.0 导出与 `umi_strip` 剥离的交互终端入口 |

## 常用命令行

```bash
python data_pipeline/interactive_cli.py
python data_pipeline/raw_sync/filter_cli.py /home/shawn/pika_datasets/test/episode0 --output-plan ./plan.json
python data_pipeline/umi_strip/strip_cli.py --src <umi_ego_dir> --dst <umi_dir> --video-mode copy --verify
PYTHONPATH=. bash scripts/run_tests.sh data_pipeline
```
