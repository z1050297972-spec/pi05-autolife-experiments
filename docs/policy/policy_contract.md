# `policy_contract`（[`policy/policy_contract/`](../../policy/policy_contract/)）

L2 20D 块锚定双臂状态/动作协议契约与双端轨迹编解码包（零磁盘 I/O、零 `torch`/`lerobot`、零 `robot_safety.RobotObservation` 耦合；仅组装 `se3_math`、`rigid_body`、`relative_pose`、`embodiment_specs` 与 `gripper_mapping`；工作站位于 `policy/policy_contract/`，整包扁平同步至 AutoLife 310 `policy_contract/`）。

## 模块划分

| 模块 | 职责 | 核心导出符号 |
| :--- | :--- | :--- |
| `schema_20d.py` | 20D 块锚定状态/动作维度名、状态模式枚举（`umi_ego` / `umi`）、规范状态格式常量（唯一格式 `canonical_table_e_star_20d`）、夹爪物理单位 `EXPECTED_GRIPPER_UNIT = "m"` 与 LeRobot 相机特征键映射 | `ActionRepresentation`, `StateMode`, `VALID_STATE_MODES`, `ARM_OFFSETS`, `STATE_20D_NAMES`, `ACTION_20D_NAMES`, `STATE_20D_SHORT_NAMES`, `CANONICAL_TABLE_STATE_FORMAT`, `TABLE_AXES`, `validate_table_state_metadata`, `ALLOWED_STATE_FORMATS_BY_MODE`, `ALL_CANONICAL_STATE_FORMATS`, `EXPECTED_ACTION_SEMANTICS`, `EXPECTED_ACTION_CHUNK_REPRESENTATION`, `EXPECTED_PARQUET_ACTION_STORAGE`, `EXPECTED_ROTATION_6D_ORDER`, `EXPECTED_CHUNK_STATS_SCHEMA`, `EXPECTED_GRIPPER_UNIT`, `EXPECTED_CAMERA_FEATURE_MAP_BY_MODE`, `EXPECTED_EMPTY_CAMERAS_BY_MODE`, `HEAD_CAM_KEY`, `LEFT_WRIST_CAM_KEY`, `RIGHT_WRIST_CAM_KEY`, `validate_state_mode`, `resolve_effective_state_format` |
| `codec_20d.py` | 双臂 20D 状态/动作打包解包、物理米开度校验下的单步↔块锚定 $SE(3)$ 连乘/逆差分、Pika / AutoLife 桌面系双手状态编码及 AutoLife 手腕动作展开 | `IDENTITY_POSE9D_F32`, `IDENTITY_POSE9D_F64`, `pack_state_20d_from_se3`, `unpack_state_20d`, `pack_bimanual_action_20d`, `unpack_bimanual_action_20d`, `encode_trajectory_step_actions_20d`, `encode_chunk_anchored_actions_20d`, `compose_step_deltas_to_chunk_anchored`, `decompose_chunk_anchored_to_step_deltas`, `encode_pika_state_20d`, `encode_autolife_state_20d`, `encode_table_state_20d`, `apply_action_20d_to_autolife_wrists`, `rollout_action_chunk_on_autolife` |

> 从机载 `robot_safety.RobotObservation` 编码 20D 策略状态的函数位于上游推理层 [`policy/inference/robot/state_encoder.py`](../../policy/inference/robot/state_encoder.py)（`encode_robot_observation_state_20d`）。

`validate_canonical_20d_metadata` 接收已读取的 `info.json`、部署元数据和块统计。导出验收与训练共用该校验，夹爪单位必须是米，统计 `count` 必须是正整数。文件读取和训练增广留在调用方。

`validate_chunk_anchored_sample` 统一比较 20D 动作误差、补齐帧漂移和双臂旋转正交误差。训练预检和剥离验收分别提供独立计算的参考动作。

## 统一状态与局部动作

记 $T_{A\leftarrow B}$ 为将 B 系坐标变换到 A 系的矩阵。两端分别用自己的标定把左右规范夹持点 $E_i^*$ 表达到同一桌面系 T，$i\in\{L,R\}$。

| 环节 | 每手的计算 |
| --- | --- |
| Pika 导出 | $S_i(t)=(T_{W\leftarrow T})^{-1}T_{W\leftarrow E_i^*}(t)$。从定位位姿得到 E* 时应用本端指尖外参。 |
| AutoLife 观测 | $S_i(t)=(T_{B\leftarrow T})^{-1}T_{B\leftarrow wrist_i}(t)T_{wrist_i\leftarrow E_i^*}$。B 为 `Link_Zero_Point`。 |
| 训练状态 | `[左 xyz、rot6d、开度，右 xyz、rot6d、开度]`。位置和开度用米，旋转按列存前两列。 |
| 单步动作 | $\Delta_i(t)=S_i(t)^{-1}S_i(t+1)$，夹爪使用下一帧的绝对开度。最后一帧保持位姿和开度。 |
| 推理执行 | 将块内累计增量右乘到各手当前 E*，再用本手外参的逆变换恢复腕部目标。 |

`umi_ego` 和 `umi` 共用 `canonical_table_e_star_20d`。双手关系仍可由 $S_L^{-1}S_R$ 求出。两手一起平移时，手间关系可保持不变，桌面状态会变化。模型输入保留两手各自的位置。

`table_axes` 依次为向桌内、向左、向上。`table_fingerprint` 绑定采集工位，贯穿导出、统计与权重。它不用于替代机器人独立测得的 $T_{B\leftarrow T}$。旧数据和旧权重不能通过改标签复用。

## 验证

```bash
bash scripts/run_tests.sh policy_contract
```
