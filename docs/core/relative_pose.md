# 相对位姿、动作块与同步细分

[文档导航](../README.md) · [relative_pose 源码](../../core/relative_pose/) · [测试](../../tests/core/relative_pose/)

本包用局部右乘表达运动。`compute_local_delta_se3(A, B)` 得到 $A^{-1}B$，将结果右乘到 A 即可还原 B。双臂 20D 算子仅处理两组位姿与两个标量。标量的物理单位和范围由 [policy_contract](../policy/policy_contract.md) 解释。

## 选择正确的起点

| 需求 | 入口 | 边界行为 |
| --- | --- | --- |
| 保存相邻帧的增量 | `encode_step_deltas_pose9d` | 输入至少 2 帧，输出 `(L, 9)`，末行是单位位姿 |
| 从原轨迹直接构造块 | `encode_chunk_anchored_deltas_pose9d` | 第 0 行指向 `start_idx + 1`，越过末帧则保持最后目标。从末帧开始时整块静止 |
| 将已有的双臂单步动作转成块 | `compose_bimanual_20d_step_to_chunk_anchored` | 接受 `(K, 20)` 或 `(B, K, 20)`，非空。各批次独立连乘，第 9、19 列按原值保留 |
| 从块恢复单步动作 | `decompose_bimanual_20d_chunk_to_step_deltas` | 第一行相对单位位姿，后续行相对上一行，旋转按列优先解码 |

例如，两次无旋转的局部 X 平移分别为 1 cm 和 2 cm，块中对应的目标为 1 cm 和 3 cm。若中间发生转动，下一次平移先经累计旋转变换，不能逐列相加。手间相对投影可以用于分析，当前训练状态保留两手各自的桌面坐标。

## 模块划分

| 模块 | 职责 | 核心导出符号 |
| :--- | :--- | :--- |
| `pose_delta.py` | 局部相对变换 $\Delta T = T_{\text{from}}^{-1} T_{\text{to}}$、单步增量 9D 序列与块锚定（chunk-anchored）9D 序列纯几何编码 | `IDENTITY_POSE9D_F32`, `IDENTITY_POSE9D_F64`, `compute_local_delta_se3`, `encode_step_deltas_pose9d`, `encode_chunk_anchored_deltas_pose9d` |
| `frame_projection.py` | 任意参考系相对位姿投影/反映射、回合首帧自锚定序列、双臂手间相对系 $(I_4, T_L^{-1} T_R)$ 代数消元（原样透传索引 `9, 19` 标量） | `express_pose_in_reference`, `map_reference_pose_to_world`, `express_bimanual_in_inter_hand_frame`, `express_trajectory_from_initial`, `transform_bimanual_20d_to_inter_hand` |
| `chunk_composition.py` | `(K, 20)` / `(B, K, 20)` 双臂单步增量 ↔ 块锚定增量双向 $SE(3)$ 右乘连乘与逆差分（索引 `9, 19` 标量原样透传为 `float64`） | `compose_bimanual_20d_step_to_chunk_anchored`, `decompose_bimanual_20d_chunk_to_step_deltas` |
| `trajectory_rollout.py` | 通用刚体远端工具局部增量 $\Delta T_{\text{tool}}$ 向主体坐标系共轭折算与双臂多步轨迹展开（支持块锚定与单步递推） | `apply_tool_delta_to_body`, `rollout_bimanual_tool_deltas` |
| `geodesic_subdivider.py` | 双臂远端工具局部 $SE(3)$ 测地插值与任意标量通道同步限步细分（输出子步块锚定/单步 20D 与弦长/弧长/直线度指标） | `SubdividedBimanualTrajectory`, `subdivide_bimanual_tool_delta` |

## 同步细分的输入与输出

`subdivide_bimanual_tool_delta` 的 `T_body_from_tool_left` 和 `T_body_from_tool_right` 可传固定 4×4 矩阵，也可传根据当拍绝对标量返回矩阵的函数。两臂共享插值进度。结果包含 `num_substeps`、`alphas`、主体和工具轨迹、累计动作与单步动作。检查限幅时使用 `max_body_step_m`、`max_body_rot_deg` 和 `max_scalar_step`。

控制端的时间预算、可执行开度及原始目标到控制拍的对应关系由 [robot_safety](../robot_ops/robot_safety.md) 处理。RTC 如何消费已执行的目标见[分块时序](../../policy/inference/RTC.md)。

## 验证

```bash
bash scripts/run_tests.sh relative_pose
```
