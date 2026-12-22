# Stage 1：原始数据、外参体检与对齐过滤工具

本目录收录 **Stage 1** 产出的全部文档、代码、测试、过滤计划与 3D 可视化文件。

## 快速上手（你只需要记住这 2 件事）
- **看体检结论与图解**：直接打开 [`stage_1_verift.ipynb`](stage_1_verift.ipynb)（开头 10 秒红绿灯总表即全部结论）。
- **大批量采数前/后做数据质检过滤**：运行 [`tool_stage_1_data_filter.py`](tool_stage_1_data_filter.py)（支持单条 episode 或整个数据集目录）。

---

## 逐文件详细说明（每个文件是干什么的）

### 1. [`stage_1_verift.ipynb`](stage_1_verift.ipynb)
- **是什么**：Stage 1 完整体检与验证实验笔记（Jupyter Notebook，已全量运行且带逐行中文注释）。
- **里面有什么**：
  1. 开头 10 秒结论总表 + 术语表；
  2. 头盔手眼外参 4 次会话对比与矩阵正交检验（锁定 `session_20261216_044842`）；
  3. 全部 15 路传感器 10 组频率表、跨通道时间差表、云蝶 `CB_Autolife_Data_Collector` 对标、盲删 vs 切段对比图；
  4. 欧拉角翻折 vs 锯齿跳变分析与夹爪真实量程（满开 `96.7 mm`）；
  5. 现有 `pika_studio` 代码 `rot6d` 避坑实证与 3 相机同步胶片。
- **怎么打开**：在 VS Code 或 JupyterLab 中直接双击打开查看即可（无需重跑，所有图表和结论已渲染保存）。

---

### 2. [`tool_stage_1_data_filter.py`](tool_stage_1_data_filter.py)
- **是什么**：独立的 Stage 1 传感器对齐与质量过滤 CLI/库工具（已经过 `gpt-6.3-astra ultra` 三轮严格审查）。
- **解决什么问题**：
  - 绕开旧 `pika_ros/data_sync.py` 的相位拉偏问题，直接基于原始文件时间戳（精确 `int64` 纳秒）以 **左腕相机 `pikaDepthCamera_l`** 为参考通道做最近邻对齐；
  - 校验两套独立时间阈值：**参考频率波动率 `≤ 20%`**（精确有理数纳秒边界）、**跨相机时间差 `≤ 20 ms` + 全局最优 O(N) DP 防重复借图**、**高频传感器时间差 `≤ 10 ms`**；
  - 用 $SO(3)$ 真实 3D 转角免疫欧拉角 ±180° 假跳变，在原始高频流上筛查 `> 5.0 mm` / `> 2.0°` 的位姿突变并诊断同向锯齿拉回；
  - 在坏帧与断点处**就地切段**并丢弃 `< 90 帧` 碎片（绝不盲删硬拼造成倍速瞬移）。
- **常用运行命令**：
  ```bash
  # 1) 质检单条 UMI+Ego 样本（正式采数前验基站，加 --split-on-head-pose-jump 严卡头盔跳变）
  /home/shawn/miniconda3/envs/lerobot/bin/python /home/shawn/Desktop/pi0.5微调实验记录/stage_1/tool_stage_1_data_filter.py \
    /home/shawn/pika_datasets/test/episode0 --split-on-head-pose-jump

  # 2) 质检纯 UMI 模式（自动忽略头相机/头盔定位器，并导出分段计划 JSON）
  /home/shawn/miniconda3/envs/lerobot/bin/python /home/shawn/Desktop/pi0.5微调实验记录/stage_1/tool_stage_1_data_filter.py \
    /home/shawn/pika_datasets/test/episode0 --mode umi --output-plan ./plan_umi.json

  # 3) 批量扫描整个数据集目录（自动匹配 episode*，单条损坏不中断整批）
  /home/shawn/miniconda3/envs/lerobot/bin/python /home/shawn/Desktop/pi0.5微调实验记录/stage_1/tool_stage_1_data_filter.py \
    /home/shawn/pika_datasets/test --output-plan ./batch_plan.json
  ```

---

### 3. [`test_tool_stage_1_data_filter.py`](test_tool_stage_1_data_filter.py)
- **是什么**：[`tool_stage_1_data_filter.py`](tool_stage_1_data_filter.py) 的 14 项自动化单元测试与边界回归套件。
- **验证内容**：精确 40 ms / 10 ms / 5 mm / 2° 浮点边界、重复时间戳与毫秒溢出拒绝、多相机重叠冲突 O(N) DP 最优去重、欧拉角 ±180° 翻折零误杀、未映射跳变不污染判定、纯 UMI 隔离可选通道权限异常、批处理 `null`/权限错误隔离、以及真实 `episode0` 重叠窗一致性检验。
- **怎么运行**：
  ```bash
  cd /home/shawn/Desktop/pi0.5微调实验记录/stage_1
  PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 /usr/bin/pytest -v test_tool_stage_1_data_filter.py
  ```

---

### 4. [`stage_1_episode0_filter_plan.json`](stage_1_episode0_filter_plan.json)
- **是什么**：使用默认推荐配置运行 [`tool_stage_1_data_filter.py`](tool_stage_1_data_filter.py) 后，对试采样本 `episode0` 生成的**结构化对齐与分段计划**（严格合法 JSON，`allow_nan=False`）。
- **有什么用**：记录了全部 15 路 10 组频率、7 路跨通道时间差、3 段连续有效切片 `[1,166), [167,297), [297,435)`（共 `433/447` 帧，`96.9%`）以及每帧精确匹配的原始图片/位姿文件名，**供后续 Stage 2–4 直接读取，无需修改原始采集数据**。

---

### 5. [`stage_1_verify.rrd`](stage_1_verify.rrd)
- **是什么**：基于 `rerun-sdk` 生成的 **交互式 3D 时间轴回放文件**（约 97 MB）。
- **里面有什么**：将 `episode0` 全部 444 帧的 **3 路相机高清视频（头/左腕/右腕）+ `pika_h/l/r` 与头相机镜头实时 3D 坐标轴和轨迹 + 夹爪/单步跳变/帧间隔曲线** 同步封装在一个窗口里，并红球标出头盔跳变点。
- **怎么打开**：
  ```bash
  /home/shawn/miniconda3/envs/lerobot/bin/rerun "/home/shawn/Desktop/pi0.5微调实验记录/stage_1/stage_1_verify.rrd"
  ```

---

### 6. [`images/`](images/)（原理与实测插图目录）
供 [`stage_1_verift.ipynb`](stage_1_verift.ipynb) 内嵌展示的 2 张高清图解：
- [`images/stage1_sawtooth_and_timeline.png`](images/stage1_sawtooth_and_timeline.png)：**图 1 + 图 2**——展示 `episode0` 头盔 `pika_h` 真实 8 ms 锯齿拉回轨迹与跳变切段规则，以及 30 Hz / 125 Hz / 250 Hz 传感器在同一时间轴上如何对齐组成 30 FPS 训练帧。
- [`images/stage1_euler_wrap_explained.png`](images/stage1_euler_wrap_explained.png)：**欧拉角翻折图解**——用指南针圆环、旋转矩阵/6D 向量对比及 `episode0` 左手 `pika_l` 帧 50–80 真实数据说明为何 ±180° 翻折是假跳变、绝不能删帧。
