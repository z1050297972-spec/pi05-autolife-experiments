# 夹爪开度、回读与位置指令

[文档导航](../README.md) · [gripper_mapping 源码](../../embodiment/gripper_mapping/) · [测试](../../tests/embodiment/gripper_mapping/)

双端按实际距离对齐。[20D 契约](../policy/policy_contract.md)的第 9、19 列从零计数，单位为米。Pika 可以记录到 96.7 mm，AutoLife 标定曲线覆盖到 90 mm，现用控制器允许的最大位置目标对应 87.5 mm。这三个上限分别用于示范、换算和发令。

## 以 45 mm 为例

1. 采集帧的状态记录 `0.045`。单步动作记录下一帧的绝对开度，只有下一帧也保持 45 mm 时该动作列才是 `0.045`。
2. AutoLife 反馈 175° 时，[标定曲线](../../config/gripper_mapping.yaml)给出 45 mm。内部行程比为 `0.5`，推理编码后恢复为 `0.045` 米。两端没有按各自的最大开度重新缩放抓取宽度。
3. 执行时，`command_target_01` 先投影到允许的电机指令区间。`clamp_step(..., for_command=True)` 再结合当前反馈、上一指令与单步上限计算可行目标。没有交集时拒绝该步。启用[动态指间 E](embodiment_specs.md)时，观测用实际开度，目标腕位用限幅后的开度。

### 标定换算与执行目标

| Pika / Policy 物理开度 (`m`) | AutoLife 物理开度 (`mm`) | 安全层内部 `gripper_01` | AutoLife 电机角 (`deg`) | 对应标定区间 / 语义 |
| :--- | :--- | :--- | :--- | :--- |
| `0.0000` | `0.0` | `0.0000` | `360.0°` | 标定节点 4（全闭端点） |
| `0.0225` | `22.5` | `0.2500` | `250.0°` | 标定节点 3 |
| `0.0450` | `45.0` | `0.5000` | `175.0°` | AutoLife 全行程中点（`[150°, 250°]` 段 `1/4` 插值点，`1:1` 等宽核对点） |
| `0.0525` | `52.5` | `0.5833` | `150.0°` | 标定节点 2 |
| `0.0875` | `87.5` | `0.97222` | `10.0°` | 当前控制器允许的最大目标开度 |
| `0.0900` ～ `0.0967` | `90.0`（标定上界） | `1.0000` | `0.0°` | 供换算和回读，实际目标限制到上一行 |

位置指令范围来自机载 `autolife_robot_arm/settings.toml`，定义在 [AUTOLIFE_GRIPPER_COMMAND_DEG](../../embodiment/embodiment_specs/autolife.py)。探针报告用 `command_saturation_mm` 表示标定开度与执行目标的差，用 `autolife_open_err_mm` 表示实际回读与执行目标的差。开度由电机角换算，实物指垫间距仍需独立测量。

没有夹爪目标时，探针的 `command_motor_deg` 和 `command_autolife_open_mm` 为 `null`，开度误差与该段起始回读比较。20 组报告沿用的 `at_mechanical_open_stop` 仅表示纸面开度超过 85 mm 的分组，不能证明触及机械止点。

---

## 文件结构

- [`config/gripper_mapping.yaml`](../../config/gripper_mapping.yaml)：Pika 物理开合量程与 AutoLife 电机行程、编码器过冲容差及 4 点 `[motor_deg, opening_m]` 分段标定表唯一配置真源。
- `config_loader.py`：`PikaGripperConfig`、`AutolifeGripperConfig`、`GripperMappingConfig` 与 `load_gripper_config`（复用 `se3_math.validators`，`yaml` 延迟导入）。
- `mapper.py`：零磁盘 I/O 默认常量（`DEFAULT_PIKA_MAX_OPEN_M`、`DEFAULT_AUTOLIFE_MAX_OPEN_M`、`DEFAULT_AUTOLIFE_CALIBRATION_KNOTS_DEG_M`、`DEFAULT_AUTOLIFE_MOTOR_TO_OPENING_CURVE`）、纯函数（`parse_gripper_m`、`clamp_gripper_m`、`parse_gripper_01`、`autolife_gripper_01_to_m`、`opening_m_to_autolife_gripper_01`）以及 `PikaGripperMapper`、`AutolifeGripperRangeMapper`、`GripperStepClampResult`、`UnifiedGripperMapper`、`build_gripper_mapper`。
- `live_tester.py`（工作站联调）：Pika → AutoLife 310 实机夹爪 `1:1` 映射对账业务层（连接预检与流传输委托 [`embodiment/device_connect/`](device_connect.md)，提供 10s 快捷键采样锁存、平滑步长限幅与卡尺物理误差审计）。
- `interactive_cli.py`（工作站）：离线双向换算、黄金锚点展示、7 项离线自检、数据集抽检与 `--live-test` 交互终端。

## 快速用法与验证

按[环境说明](../README.md#环境与入口)设置 `PYTHONPATH`。下面同时核对曲线中点与全开指令，不访问设备。

```python
import numpy as np
from gripper_mapping import build_gripper_mapper, load_gripper_config

gm = build_gripper_mapper(load_gripper_config())
np.testing.assert_allclose(gm.pika_opening_m_to_autolife_motor_deg(0.045), 175.0)
np.testing.assert_allclose(gm.opening_m_to_autolife_c1_01(0.045), 0.5)
target = gm.autolife.command_target_01(1.0)
np.testing.assert_allclose(gm.autolife.gripper_01_to_opening_mm(target), 87.5)
```

```bash
python scripts/cli.py gripper_mapping --show-table
python scripts/cli.py gripper_mapping --self-check
bash scripts/run_tests.sh gripper_mapping
```

`--inspect "$DATASET"` 可以抽检原始录制或 LeRobot 数据。`--mock-live` 用模拟后端演练。`--live-test` 会进入真实硬件联调流程，开始前先核对[设备连接](device_connect.md)和现场安全条件。
