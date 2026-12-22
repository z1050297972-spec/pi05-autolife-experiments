# Stage 1：原始数据、外参体检与对齐过滤工具

本目录收录 **Stage 1** 产出的全部代码、单元测试、过滤计划、验证笔记与 3D 可视化产物。

## 快速上手（只需记住 2 件事）
- **看体检结论与图解**：直接打开 [`artifacts/stage_1_verify.ipynb`](artifacts/stage_1_verify.ipynb)（开头 10 秒红绿灯总表即全部结论）。
- **大批量采数前/后做数据质检过滤**：运行 [`data_filter.py`](data_filter.py)（支持单条 episode 或整个数据集目录）。

---

## 目录与模块结构

| 路径 | 职责 | 常用入口 / 说明 |
| :--- | :--- | :--- |
| [`models.py`](models.py) | 通道常量与不可变数据模型（`FilterConfig`、`RawChannelStream`、`ChannelGroupStat`、`PeerDeltaGroupStat`、`PoseJumpEvent`、`PoseChannelReport`、`SegmentSlice`、`EpisodeFilterPlan`） | 纯数据契约与参数校验 |
| [`alignment.py`](alignment.py) | 精确 `int64` 纳秒时间戳解析、有理数帧率边界、10 组统计量、$SO(3)$ 高频位姿跳变筛查、全局最优 $O(N)$ DP 重复图像消解、连续段切分与 `align_and_filter_episode` | 核心对齐与质量过滤内核（复用 `common.geometry.geodesic_angle_deg_batch`） |
| [`data_filter.py`](data_filter.py) | `discover_episode_dirs`、`format_plan_summary`、CLI 参数解析与 `main()` 入口，并**完整重导出 `models` 与 `alignment` 全部公共符号** | `from stage_1 import data_filter as s1` 或直接以 CLI 运行 |
| [`tests/test_data_filter.py`](tests/test_data_filter.py) | 自动化单元测试与边界回归套件（精确 40 ms / 10 ms / 5 mm / 2° 边界、重复时间戳与毫秒溢出拒绝、重叠冲突 DP、欧拉角 ±180° 翻折零误杀、权限与批处理异常隔离） | `bash scripts/run_tests.sh stage_1` |
| [`artifacts/stage_1_verify.ipynb`](artifacts/stage_1_verify.ipynb) | Stage 1 完整体检与验证实验笔记（已全量运行且带逐行中文注释） | 在 VS Code / JupyterLab 中直接打开查看 |
| [`artifacts/stage_1_episode0_filter_plan.json`](artifacts/stage_1_episode0_filter_plan.json) | 试采样本 `episode0` 结构化对齐与分段计划（严格 JSON，`allow_nan=False`，3 段共 `433/447` 帧，`96.9%`） | 供 Stage 2–4 直接读取，不改动原始采集数据 |
| [`artifacts/stage_1_verify.rrd`](artifacts/stage_1_verify.rrd) | 基于 `rerun-sdk` 生成的交互式 3D 时间轴回放文件（444 帧 × 3 路相机 + 3D 位姿轨迹与跳变曲线） | `/home/shawn/miniconda3/envs/lerobot/bin/rerun stage_1/artifacts/stage_1_verify.rrd` |

---

## 核心解决的问题

- **绕开旧 `pika_ros/data_sync.py` 的相位拉偏**：直接基于原始文件时间戳（精确 `int64` 纳秒），以**左腕相机 `pikaDepthCamera_l`** 为参考通道做最近邻对齐；
- **两套独立时间门禁**：参考频率波动率 `≤ 20%`（精确有理数纳秒边界）、跨相机时间差 `≤ 20 ms` + 全局最优 $O(N)$ DP 防重复借图、高频传感器时间差 `≤ 10 ms`；
- **$SO(3)$ 真实 3D 转角筛查位姿跳变**：免疫欧拉角 ±180° 假翻折，在原始高频流上筛查 `> 5.0 mm` / `> 2.0°` 突变并诊断同向锯齿拉回；
- **坏帧/断点处就地切段**：丢弃 `< 90 帧` 碎片，绝不盲删硬拼造成倍速瞬移。

---

## 常用运行与验收命令

```bash
cd "/home/shawn/Desktop/pi0.5微调实验记录"

# 1) 质检单条 UMI+Ego 样本（正式采数前验基站，加 --split-on-head-pose-jump 严卡头盔跳变）
/home/shawn/miniconda3/envs/lerobot/bin/python stage_1/data_filter.py \
  /home/shawn/pika_datasets/test/episode0 --split-on-head-pose-jump

# 2) 质检纯 UMI 模式（自动忽略头相机/头盔定位器，并导出分段计划 JSON）
/home/shawn/miniconda3/envs/lerobot/bin/python stage_1/data_filter.py \
  /home/shawn/pika_datasets/test/episode0 --mode umi --output-plan ./plan_umi.json

# 3) 批量扫描整个数据集目录（自动匹配 episode*，单条损坏不中断整批）
/home/shawn/miniconda3/envs/lerobot/bin/python stage_1/data_filter.py \
  /home/shawn/pika_datasets/test --output-plan ./batch_plan.json

# 4) 运行 Stage 1 自动化单测
bash scripts/run_tests.sh stage_1
# 或直接运行 pytest：
CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 \
  /home/shawn/miniconda3/envs/lerobot/bin/python -m pytest -W ignore stage_1

# 5) 查看交互式 3D 回放
/home/shawn/miniconda3/envs/lerobot/bin/rerun stage_1/artifacts/stage_1_verify.rrd
```
