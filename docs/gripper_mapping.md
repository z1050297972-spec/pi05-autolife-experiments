# `gripper_mapping`

L1 双端夹爪物理量程与电机角标定独立模块：Pika (`0–0.0967 m` / `0–96.7 mm`) 与 AutoLife 310 (`0–0.0900 m` / `0–90.0 mm` + 4 点实测分段线性电机角标定) **`1:1` 真实物理开度（单位：`m`）对齐**与单步限幅（核心 3 文件 `__init__.py`、`config_loader.py`、`mapper.py` 仅依赖 `se3_math` 与 `embodiment_specs`，随 AutoLife 310 机载同步；工作站联调 `live_tester.py` / `interactive_cli.py` 单向复用 `device_connect`，彻底零 `robot_safety` 反向依赖）。所有量程与标定节点唯一由 [`config/gripper_mapping.yaml`](../config/gripper_mapping.yaml) 驱动。

---

## 核心设计：全链路 `1:1` 物理距离（单位：`m`）

主链路（训练数据导出 → 策略 20D 状态/动作契约 → 真机推理执行）**不做跨本体 `[0, 1]` 比例归一化**，全程统一传递真实物理开口米数 `m`（`policy_contract.EXPECTED_GRIPPER_UNIT = "m"`）。

以 **“夹爪张开 `45 mm`（`0.045 m`）”** 为例：

1. **训练数据导出侧（Pika → Parquet）**：
   - `data_pipeline/raw_sync/channel_loader.py` 读取 Pika 编码器物理米数（如 `0.045`）；
   - `data_pipeline/pi05_export/exporter.py` 调用 `gripper_mapping.clamp_gripper_m(d, max_open_m=DEFAULT_PIKA_MAX_OPEN_M)` 校验有限实数并钳制在 `[0.0, 0.0967] m`，不做 `/ 0.0967` 除法，`0.045` 原样 `1:1` 落盘至 `observation.state[:, [9, 19]]` 与 `action[:, [9, 19]]`。
2. **真机推理观测侧（AutoLife 电机角 → 策略 20D `state`）**：
   - `robot_safety/ros2_parsers.py` 通过 `AutolifeGripperRangeMapper`（内部封装 `se3_math.MonotonicPiecewiseLinear1D` 四点曲线 `(0°, 0.0900m), (150°, 0.0525m), (250°, 0.0225m), (360°, 0.0000m)`）将上报电机角 `175.0°` 映射为安全层内部行程比 `obs.*_gripper_01 = 0.5`；
   - `inference/robot/state_encoder.py` 调用 `autolife_gripper_01_to_m(..., max_open_m=0.0900)` 还原为 **`0.045 m`**，与 Pika 张开 `45 mm` 严格 `1:1` 相等。
3. **真机推理执行侧（策略 20D `action` → AutoLife 电机角）**：
   - `robot_safety/action_adapters.py`（`CanonicalEStar20DAdapter`）直接调用 `AutolifeGripperRangeMapper.gap_cm_to_gripper_01(target_gap_cm, clamp=True)` 与 `clamp_step`：
     - 策略输出 `0.045 m` → `target_g01 = 0.5` → 下发 **`175.0°`**（物理张开 `45.0 mm`）；
     - 策略输出 `0.0967 m` → 在 `0.0900 m` 处自然饱和为 `target_g01 = 1.0` → 下发 **`0.0°`**（物理满开 `90.0 mm`）。

### 5 个黄金核对锚点

| Pika / Policy 物理开度 (`m`) | AutoLife 物理开度 (`mm`) | 安全层内部 `gripper_01` | AutoLife 电机角 (`deg`) | 对应标定区间 / 语义 |
| :--- | :--- | :--- | :--- | :--- |
| `0.0000` | `0.0` | `0.0000` | `360.0°` | 标定节点 4（全闭端点） |
| `0.0225` | `22.5` | `0.2500` | `250.0°` | 标定节点 3 |
| `0.0450` | `45.0` | `0.5000` | `175.0°` | AutoLife 全行程中点（`[150°, 250°]` 段 `1/4` 插值点，`1:1` 等宽核对点） |
| `0.0525` | `52.5` | `0.5833` | `150.0°` | 标定节点 2 |
| `0.0900` ～ `0.0967` | `90.0`（饱和） | `1.0000` | `0.0°` | 标定节点 1（AutoLife 满开 & Pika 超 `90 mm` 自然饱和） |

---

## 文件结构

- [`config/gripper_mapping.yaml`](../config/gripper_mapping.yaml)：Pika 物理开合量程与 AutoLife 电机行程、编码器过冲容差及 4 点 `[motor_deg, opening_m]` 分段标定表唯一配置真源。
- `config_loader.py`：`PikaGripperConfig`、`AutolifeGripperConfig`、`GripperMappingConfig` 与 `load_gripper_config`（复用 `se3_math.validators`，`yaml` 延迟导入）。
- `mapper.py`：零磁盘 I/O 默认常量（`DEFAULT_PIKA_MAX_OPEN_M`、`DEFAULT_AUTOLIFE_MAX_OPEN_M`、`DEFAULT_AUTOLIFE_CALIBRATION_KNOTS_DEG_M`、`DEFAULT_AUTOLIFE_MOTOR_TO_OPENING_CURVE`）、纯函数（`parse_gripper_m`、`clamp_gripper_m`、`parse_gripper_01`、`autolife_gripper_01_to_m`、`opening_m_to_autolife_gripper_01`）以及 `PikaGripperMapper`、`AutolifeGripperRangeMapper`、`GripperStepClampResult`、`UnifiedGripperMapper`、`build_gripper_mapper`。
- `live_tester.py`（工作站离线）：Pika → AutoLife 310 实机夹爪 `1:1` 映射对账业务层（连接预检与流传输委托 [`device_connect/`](device_connect.md)，提供 10s 快捷键采样锁存、平滑步长限幅与卡尺物理误差审计）。
- `interactive_cli.py`（工作站离线）：离线双向换算、黄金锚点展示、7 项离线自检、数据集抽检与 `--live-test` 交互终端。

## 快速用法与验证

```python
from gripper_mapping import build_gripper_mapper, load_gripper_config

cfg = load_gripper_config()
gm = build_gripper_mapper(cfg)

al_m = gm.pika_opening_m_to_autolife_opening_m(0.045)    # -> 0.045 m
al_deg = gm.pika_opening_m_to_autolife_motor_deg(0.045)  # -> 175.0 deg
c1_g01 = gm.opening_m_to_autolife_c1_01(0.045)           # -> 0.5
```

```bash
PYTHONPATH=. bash scripts/run_tests.sh gripper_mapping
python gripper_mapping/interactive_cli.py --self-check --show-table
```
