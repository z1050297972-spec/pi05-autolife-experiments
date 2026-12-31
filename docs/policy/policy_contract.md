# 双臂 20D 状态与动作契约

[文档导航](../README.md) · [policy_contract 源码](../../policy/policy_contract/) · [测试](../../tests/policy/policy_contract/)

`policy_contract` 负责定义字段、转换动作表示和校验已读入的元数据。它不读磁盘，也不依赖训练框架。导出、训练、回放和推理共用这一份接口。

## 字段位置

下标从 0 开始，切片右端不包含在内。每侧位置和开度都用米，旋转 6D 按 `[r00, r10, r20, r01, r11, r21]` 存放。

| 左手 | 右手 | `observation.state` | 磁盘 `action` | 模型动作块 |
| --- | --- | --- | --- | --- |
| `0:3` | `10:13` | 桌面系位置 | 当前手局部系平移 | 相对块首的累计平移 |
| `3:9` | `13:19` | 桌面系旋转 | 当前手局部系增量旋转 | 相对块首的累计旋转 |
| `9` | `19` | 当前开度 | 下一帧绝对开度 | 该目标的绝对开度 |

`umi_ego` 使用 `observation.images.base_0_rgb` 和双腕特征。`umi` 只保留 `observation.images.left_wrist_0_rgb`、`observation.images.right_wrist_0_rgb`。对应的 `empty_cameras` 分别为 0、1，两个模式共用桌面系状态。

## 模块划分

| 模块 | 职责 | 核心导出符号 |
| :--- | :--- | :--- |
| `schema_20d.py` | 20D 块锚定状态/动作维度名、状态模式枚举（`umi_ego` / `umi`）、规范状态格式常量（唯一格式 `canonical_table_e_star_20d`）、夹爪物理单位 `EXPECTED_GRIPPER_UNIT = "m"` 与 LeRobot 相机特征键映射 | `ActionRepresentation`, `StateMode`, `VALID_STATE_MODES`, `ARM_OFFSETS`, `STATE_20D_NAMES`, `ACTION_20D_NAMES`, `STATE_20D_SHORT_NAMES`, `CANONICAL_TABLE_STATE_FORMAT`, `TABLE_AXES`, `validate_table_state_metadata`, `ALLOWED_STATE_FORMATS_BY_MODE`, `ALL_CANONICAL_STATE_FORMATS`, `EXPECTED_ACTION_SEMANTICS`, `EXPECTED_ACTION_CHUNK_REPRESENTATION`, `EXPECTED_PARQUET_ACTION_STORAGE`, `EXPECTED_ROTATION_6D_ORDER`, `EXPECTED_CHUNK_STATS_SCHEMA`, `EXPECTED_GRIPPER_UNIT`, `EXPECTED_CAMERA_FEATURE_MAP_BY_MODE`, `EXPECTED_EMPTY_CAMERAS_BY_MODE`, `HEAD_CAM_KEY`, `LEFT_WRIST_CAM_KEY`, `RIGHT_WRIST_CAM_KEY`, `validate_state_mode`, `resolve_effective_state_format` |
| `codec_20d.py` | 双臂 20D 状态/动作打包解包、物理米开度校验下的单步↔块锚定 $SE(3)$ 连乘/逆差分、Pika / AutoLife 桌面系双手状态编码及 AutoLife 手腕动作展开 | `IDENTITY_POSE9D_F32`, `IDENTITY_POSE9D_F64`, `pack_state_20d_from_se3`, `unpack_state_20d`, `pack_bimanual_action_20d`, `unpack_bimanual_action_20d`, `encode_trajectory_step_actions_20d`, `encode_chunk_anchored_actions_20d`, `compose_step_deltas_to_chunk_anchored`, `decompose_chunk_anchored_to_step_deltas`, `reanchor_action_chunk_20d`, `encode_pika_state_20d`, `encode_autolife_state_20d`, `encode_table_state_20d`, `apply_action_20d_to_autolife_wrists`, `rollout_action_chunk_on_autolife` |

> 从机载 `robot_safety.RobotObservation` 编码 20D 策略状态的函数位于上游推理层 [`policy/inference/robot/state_encoder.py`](../../policy/inference/robot/state_encoder.py)（`encode_robot_observation_state_20d`）。

`validate_canonical_20d_metadata` 接收已读取的 `info.json`、部署元数据和块统计。导出验收与训练共用该校验，夹爪单位必须是米，统计 `count` 必须是正整数。文件读取和训练增广留在调用方。

`validate_chunk_anchored_sample` 统一比较 20D 动作误差、补齐帧漂移和双臂旋转正交误差。训练预检和剥离验收分别提供独立计算的参考动作。

## 统一状态与局部动作

记 $T_{A\leftarrow B}$ 为将 B 系坐标变换到 A 系的矩阵。两端分别用自己的标定把左右夹持点表达到同一桌面系 T，$i\in\{L,R\}$。

| 环节 | 每手的计算 |
| --- | --- |
| Pika 导出 | $S_i(t)=(T_{W\leftarrow T})^{-1}T_{W\leftarrow E_i^*}(t)$。从定位位姿得到 E* 时应用本端指尖外参。 |
| AutoLife 观测 | $S_i(t)=(T_{B\leftarrow T})^{-1}T_{B\leftarrow wrist_i}(t)T_{wrist_i\leftarrow E_i^*}$。B 为 `Link_Zero_Point`。启用动态 E 时该外参由同帧开度决定。 |
| 训练状态 | `[左 xyz、rot6d、开度，右 xyz、rot6d、开度]`。位置和开度用米，旋转按列存前两列。 |
| 单步动作 | $\Delta_i(t)=S_i(t)^{-1}S_i(t+1)$，夹爪使用下一帧的绝对开度。最后一帧保持位姿和开度。 |
| 推理执行 | 将累计增量右乘到各手块首指间位姿。按可执行开度计算目标外参，再用其逆变换恢复腕部目标。 |

`umi_ego` 和 `umi` 共用 `canonical_table_e_star_20d`。双手关系仍可由 $S_L^{-1}S_R$ 求出。两手一起平移时，手间关系可保持不变，桌面状态会变化。模型输入保留两手各自的位置。

`table_axes` 依次为向桌内、向左、向上。`table_fingerprint` 绑定采集工位，贯穿导出、统计与权重。它不用于替代机器人独立测得的 $T_{B\leftarrow T}$。旧数据和旧权重不能通过改标签复用。

## 切换动作块时保留目标

[RTC](../../policy/inference/RTC.md) 预取下一块时，`reanchor_action_chunk_20d(actions, old_state, new_state)` 接收已截取、反归一化的非空 `(K, 20)` 动作和两次 `(20,)` 状态。各手的剩余目标变为 $S_\mathrm{new}^{-1} S_\mathrm{old} A_\mathrm{old}$。这样桌面目标保持不变，开度列仍为米。限幅由[安全执行器](../robot_ops/robot_safety.md)处理。

下面用三帧纯平移核对累计量、非累计的夹爪列和末帧保持。先按[环境说明](../README.md#环境与入口)设置 `PYTHONPATH`。

```python
import numpy as np
from policy_contract import compose_step_deltas_to_chunk_anchored, encode_trajectory_step_actions_20d

poses = np.repeat(np.eye(4)[None], 3, axis=0)
poses[:, 0, 3] = [0., 0.01, 0.03]
gaps = [0.04, 0.03, 0.02]
step = encode_trajectory_step_actions_20d(poses, gaps, poses, gaps)
chunk = compose_step_deltas_to_chunk_anchored(step)
np.testing.assert_allclose(step[:, 0], [0.01, 0.02, 0.0])
np.testing.assert_allclose(chunk[:, 0], [0.01, 0.03, 0.03])
np.testing.assert_allclose(chunk[:, 9], [0.03, 0.02, 0.02])
```

## 验证

```bash
bash scripts/run_tests.sh policy_contract
```
