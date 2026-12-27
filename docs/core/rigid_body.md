# `rigid_body`（[`core/rigid_body/`](../../core/rigid_body/)）

L0 纯通用刚体固连变换与通用串联关节链解析正运动学原语包（100% 零硬件身份、零 URDF 磁盘 I/O，仅依赖标准库、`numpy` 与 `se3_math`；工作站位于 `core/rigid_body/`，全包 3 个文件整包扁平同步至 AutoLife 310 `rigid_body/`）。

> 具体硬件外参已解耦至 [`embodiment/embodiment_specs/`](../embodiment/embodiment_specs.md)，离线 URDF/STL/7-DOF IK/四连杆几何已解耦至 [`core/robot_kinematics/`](robot_kinematics.md)，3D Pivot 与 $AX=XB$ 手眼标定已解耦至 [`core/spatial_calibration/`](spatial_calibration.md)。

## 模块划分

| 模块 | 职责 | 核心导出符号 |
| :--- | :--- | :--- |
| `attachment.py` | 刚体主体坐标系与固连远端工具坐标系之间的位姿附着、拆卸及局部相对增量相似共轭变换 $B \Delta B^{-1}$ | `attach_distal_frame`, `detach_distal_frame`, `conjugate_rigid_delta_se3`, `conjugate_rigid_delta_rot` |
| `serial_chain.py` | 参数化通用串联关节链（`fixed` / `revolute` / `prismatic`）解析正运动学与任意中间关节原点位姿提取（`stop_at_joint_origin`） | `JointKind`, `SerialJointSpec`, `forward_kinematics_serial_chain` |

## 验证

```bash
bash scripts/run_tests.sh rigid_body
```
