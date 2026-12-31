# 刚体附着与串联关节链

[文档导航](../README.md) · [rigid_body 源码](../../core/rigid_body/) · [测试](../../tests/core/rigid_body/)

`rigid_body` 使用 [se3_math](se3_math.md) 处理通用刚体变换。调用方提供机构和工具参数。机载与工作站共用本包，解析 URDF 和求逆运动学请看 [robot_kinematics](robot_kinematics.md)。

## 确认矩阵方向

设 `W` 是主体在参考系中的位姿，`B` 是工具在主体中的位姿。`attach_distal_frame(W, B)` 返回 `W @ B`。`detach_distal_frame(W @ B, B)` 恢复 `W`。工具局部增量 `D` 作用后，`conjugate_rigid_delta_se3(W, D, B)` 返回更新后的主体位姿 `W @ B @ D @ inv(B)`，调用方无需再乘一次 `W`。

当工具偏移随标量变化时，起点与终点分别使用 `B0` 和 `B1`。先以 `B0` 附着，应用增量，再以 `B1` 拆卸。双臂连续运动可用[相对位姿细分](relative_pose.md)逐拍计算外参。

## 模块划分

| 模块 | 职责 | 核心导出符号 |
| :--- | :--- | :--- |
| `attachment.py` | 刚体主体坐标系与固连远端工具坐标系之间的位姿附着、拆卸及局部相对增量相似共轭变换 $B \Delta B^{-1}$ | `attach_distal_frame`, `detach_distal_frame`, `conjugate_rigid_delta_se3`, `conjugate_rigid_delta_rot` |
| `attachment.py` | 对称平行四连杆相对零间距的轴向回缩量。`gap` 是总间距，`length`、`offset` 与返回值使用同一长度单位，负值表示伸出 | `parallel_linkage_retraction` |
| `serial_chain.py` | 参数化通用串联关节链（`fixed` / `revolute` / `prismatic`）解析正运动学与任意中间关节原点位姿提取（`stop_at_joint_origin`） | `JointKind`, `SerialJointSpec`, `forward_kinematics_serial_chain` |

## 关节单位与中间姿态

`forward_kinematics_serial_chain` 接受按顺序排列的 `SerialJointSpec` 和以关节名索引的位置。旋转关节用弧度，移动关节用米。缺少需要的活动关节时抛出 `KeyError`。`stop_at_joint_origin` 返回指定关节安装变换之后、施加本关节运动之前的姿态，关节名不存在时抛出 `ValueError`。

设备侧的坐标约定、杆长和关节顺序由 [embodiment_specs](../embodiment/embodiment_specs.md) 提供。

## 验证

```bash
bash scripts/run_tests.sh rigid_body
```
