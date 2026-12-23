# `relative_pose`

异构坐标统一与「世界/底座坐标 → `SE(3)` 相对位姿」转换包（仅依赖 Python 标准库、`numpy`、`se3_math` 与 `rigid_body` 机载核心，随 AutoLife 310 机载同步，零 URDF/PyTorch/ROS 依赖）。

## 模块划分

| 模块 | 职责 | 核心符号 |
| :--- | :--- | :--- |
| `contract_20d.py` | 方案 A 20D 状态/动作名称、数据集元数据常量与枚举校验 | `STATE_20D_NAMES`, `ACTION_20D_NAMES`, `VALID_STATE_MODES`, `VALID_GRIPPER_REFS`, `validate_side`, `validate_gripper_ref`, `validate_state_mode` |
| `canonical_frame.py` | 异构末端（Pika / AutoLife 310）与规范指尖系 `E*` 互转与相似变换 | `pika_pose_to_canonical`, `autolife_wrist_to_canonical`, `canonical_to_autolife_wrist`, `apply_canonical_delta_to_autolife_wrist` |
| `gripper_norm.py` | 夹爪绝对开合度 `g ∈ [0, 1]` 校验、截断与物理开度线性归一化 | `DEFAULT_PIKA_MAX_OPEN_M`, `ARM_OFFSETS`, `parse_gripper_01`, `normalize_gripper_01` |
| `local_action_delta.py` | 世界系 `E*` 轨迹 → 局部相对 `SE(3)` 动作与 20D 编解码 | `compute_local_delta_se3`, `pack_bimanual_action_20d`, `unpack_bimanual_action_20d`, `encode_trajectory_step_actions_20d`, `encode_chunk_anchored_actions_20d` |
| `chunk_composition.py` | 方案 A 单步增量 ↔ 块锚定（chunk-anchored）双向 `SE(3)` 转换 | `compose_step_deltas_to_chunk_anchored`, `decompose_chunk_anchored_to_step_deltas` |
| `autolife_action_rollout.py` | 20D 动作在 AutoLife 310 手腕系上的单步还原与多步轨迹展开 | `apply_action_20d_to_autolife_wrists`, `rollout_action_chunk_on_autolife` |
| `camera_relative_state.py` | 头摄光学系 `T_{C <- E*}` 状态编解码与胸前基座系反映射（默认零 URDF 解析 FK） | `pack_state_20d_from_se3`, `encode_pika_state_20d`, `unpack_state_20d`, `encode_autolife_state_20d`, `encode_robot_observation_state_20d`, `map_camera_state_to_autolife_chest` |
| `inter_hand_state.py` | `umi_ego` → `umi` 双爪相对状态代数消元（头摄外参严格抵消） | `IDENTITY_POSE9D_F32`, `IDENTITY_POSE9D_F64`, `transform_state_umi_ego_to_umi` |
