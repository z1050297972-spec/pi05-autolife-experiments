# `policy_contract`

L2 方案 A 20D 双臂状态/动作协议契约与双端轨迹编解码包（零磁盘 I/O、零 `torch`/`lerobot`、零 `robot_safety.RobotObservation` 耦合；仅组装 `se3_math`、`rigid_body`、`relative_pose`、`embodiment_specs` 与 `gripper_mapping`，整包随 AutoLife 310 机载同步）。

## 模块划分

| 模块 | 职责 | 核心导出符号 |
| :--- | :--- | :--- |
| `schema_20d.py` | 方案 A 20D 状态/动作维度名、状态模式枚举（`umi_ego` / `umi`）、规范状态格式常量（默认 `canonical_inter_hand_e_star_20d`）、夹爪物理单位 `EXPECTED_GRIPPER_UNIT = "m"` 与 LeRobot 相机特征键映射 | `ActionRepresentation`, `StateMode`, `VALID_STATE_MODES`, `ARM_OFFSETS`, `STATE_20D_NAMES`, `ACTION_20D_NAMES`, `STATE_20D_SHORT_NAMES`, `DEFAULT_UMI_EGO_STATE_FORMAT`, `CANONICAL_INTER_HAND_STATE_FORMAT`, `CANONICAL_INIT_STATE_FORMAT`, `CANONICAL_C_STATE_FORMAT`, `ALLOWED_STATE_FORMATS_BY_MODE`, `ALL_CANONICAL_STATE_FORMATS`, `EXPECTED_ACTION_SEMANTICS`, `EXPECTED_ACTION_CHUNK_REPRESENTATION`, `EXPECTED_PARQUET_ACTION_STORAGE`, `EXPECTED_ROTATION_6D_ORDER`, `EXPECTED_CHUNK_STATS_SCHEMA`, `EXPECTED_GRIPPER_UNIT`, `EXPECTED_CAMERA_FEATURE_MAP_BY_MODE`, `EXPECTED_EMPTY_CAMERAS_BY_MODE`, `HEAD_CAM_KEY`, `LEFT_WRIST_CAM_KEY`, `RIGHT_WRIST_CAM_KEY`, `validate_state_mode`, `resolve_effective_state_format` |
| `codec_20d.py` | 双臂 20D 状态/动作打包解包、物理米开度校验下的单步↔块锚定 $SE(3)$ 连乘/逆差分、`umi_ego → umi` 双爪消元、Pika / AutoLife 多参考系状态编码及 AutoLife 手腕动作展开 | `IDENTITY_POSE9D_F32`, `IDENTITY_POSE9D_F64`, `pack_state_20d_from_se3`, `unpack_state_20d`, `pack_bimanual_action_20d`, `unpack_bimanual_action_20d`, `encode_trajectory_step_actions_20d`, `encode_chunk_anchored_actions_20d`, `compose_step_deltas_to_chunk_anchored`, `decompose_chunk_anchored_to_step_deltas`, `transform_state_umi_ego_to_umi`, `encode_pika_state_20d`, `encode_autolife_state_20d`, `map_camera_state_to_autolife_chest`, `encode_pika_init_anchored_state_20d`, `encode_pika_episode_init_anchored_states_20d`, `encode_autolife_init_anchored_state_20d`, `apply_action_20d_to_autolife_wrists`, `rollout_action_chunk_on_autolife` |

> 从机载 `robot_safety.RobotObservation` 编码 20D 策略状态的函数位于上游推理层 [`inference/robot/state_encoder.py`](../inference/robot/state_encoder.py)（`encode_robot_observation_state_20d`）。

`validate_scheme_a_metadata` 接收已读取的 `info.json`、部署元数据和块统计。导出验收与训练共用该校验，夹爪单位必须是米，统计 `count` 必须是正整数。文件读取和训练增广留在调用方。

`validate_chunk_anchored_sample` 统一比较 20D 动作误差、补齐帧漂移和双臂旋转正交误差。训练预检和剥离验收分别提供独立计算的参考动作。

## 验证

```bash
PYTHONPATH=. bash scripts/run_tests.sh policy_contract
```
