# `relative_pose`（[`core/relative_pose/`](../../core/relative_pose/)）

L0 纯通用相对位姿投影、20D 双臂轨迹块锚定连乘/逆差分、远端工具增量展开与局部 $SE(3)$ 测地子步细分算子包（100% 零硬件身份、零夹爪物理量程常量、零数据集 Schema 耦合；仅依赖标准库、`numpy`、`se3_math` 与 `rigid_body`；工作站位于 `core/relative_pose/`，全包 6 个文件整包扁平同步至 AutoLife 310 `relative_pose/`）。

> 20D 块锚定数据集 Schema 与 Pika / AutoLife 具身状态动作编解码位于 L2 [`policy/policy_contract/`](../policy/policy_contract.md)。

## 模块划分

| 模块 | 职责 | 核心导出符号 |
| :--- | :--- | :--- |
| `pose_delta.py` | 局部相对变换 $\Delta T = T_{\text{from}}^{-1} T_{\text{to}}$、单步增量 9D 序列与块锚定（chunk-anchored）9D 序列纯几何编码 | `IDENTITY_POSE9D_F32`, `IDENTITY_POSE9D_F64`, `compute_local_delta_se3`, `encode_step_deltas_pose9d`, `encode_chunk_anchored_deltas_pose9d` |
| `frame_projection.py` | 任意参考系相对位姿投影/反映射、回合首帧自锚定序列、双臂手间相对系 $(I_4, T_L^{-1} T_R)$ 代数消元（原样透传索引 `9, 19` 标量） | `express_pose_in_reference`, `map_reference_pose_to_world`, `express_bimanual_in_inter_hand_frame`, `express_trajectory_from_initial`, `transform_bimanual_20d_to_inter_hand` |
| `chunk_composition.py` | `(K, 20)` / `(B, K, 20)` 双臂单步增量 ↔ 块锚定增量双向 $SE(3)$ 右乘连乘与逆差分（索引 `9, 19` 标量原样透传为 `float64`） | `compose_bimanual_20d_step_to_chunk_anchored`, `decompose_bimanual_20d_chunk_to_step_deltas` |
| `trajectory_rollout.py` | 通用刚体远端工具局部增量 $\Delta T_{\text{tool}}$ 向主体坐标系共轭折算与双臂多步轨迹展开（支持块锚定与单步递推） | `apply_tool_delta_to_body`, `rollout_bimanual_tool_deltas` |
| `geodesic_subdivider.py` | 双臂远端工具局部 $SE(3)$ 测地插值与任意标量通道同步限步细分（输出子步块锚定/单步 20D 与弦长/弧长/直线度指标） | `SubdividedBimanualTrajectory`, `subdivide_bimanual_tool_delta` |

## 验证

```bash
bash scripts/run_tests.sh relative_pose
```
