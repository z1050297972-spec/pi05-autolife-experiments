# 离线运动学与网格

[文档导航](../README.md) · [robot_kinematics 源码](../../core/robot_kinematics/) · [测试](../../tests/core/robot_kinematics/)

工作站通过 URDF 和二进制 STL 计算连杆姿态、视觉网格、双臂逆解和夹爪运动。本包不随 310 同步。机构规格由 [embodiment_specs](../embodiment/embodiment_specs.md) 提供，开度曲线来自 [gripper_mapping](../embodiment/gripper_mapping.md)。

## 怎样判断逆解能否使用

`Bimanual7DofArmIK.solve_ik(side, T_target, q_init)` 接收目标腕部位姿和 7 个关节角初值。返回 `(q, T_ach, pos_err_mm, rot_err_deg)`。关节角用弧度，求解容差 `tol_pos_m` 与 `tol_rot_rad` 分别用米和弧度，返回误差用毫米和度。

达到迭代上限也会得到候选解。检查残差后，用 `T_ach` 核对实际可达的工具位姿、桌面净空和双臂间距。完整起手核验见[位姿准备](../robot_ops/robot_posture.md)。速度与控制器限制由[离线回放](../robot_ops/verification.md)另行检查。

## 模块划分

| 模块 | 职责 | 核心导出符号 |
| :--- | :--- | :--- |
| `stl_mesh.py` | 二进制 STL 顶点/三角面片解析、刚体 $SE(3)$ 变换、多网格合并与基于 URDF 连杆位姿的整机视觉网格拼装 | `read_binary_stl_vertices`, `read_binary_stl_triangles`, `transform_stl_triangles`, `merge_triangle_meshes`, `merge_transformed_stl_meshes`, `build_urdf_links_mesh` |
| `urdf_loader.py` | 通用 URDF 连杆运动学树解析、视觉网格索引、`<mimic>` 关节传动求值与参数化相机光学系位姿正运动学 | `JointSpec`, `VisualMeshSpec`, `UrdfKinematics`, `load_urdf_kinematics`, `compute_urdf_fk`, `compute_urdf_camera_optical_pose` |
| `serial_arm_ik.py` | 参数化双臂 7-DOF 串联机械臂正运动学、解析几何雅可比与阻尼最小二乘（DLS）逆运动学求解器 | `Bimanual7DofArmSpec`, `Bimanual7DofArmIK` (`fk`, `fk_arm_wrist`, `fk_and_jacobian`, `head_link_pose`, `head_camera_pose`, `solve_ik`, `solve_arm_ik`, `solve_initial`) |
| `four_bar_contact.py` | 平行四连杆夹爪指垫内表面几何偏移提取、SHA-256 资产校验与外部注入 `MonotonicPiecewiseLinear1D` 标定曲线的四连杆关节运动学 | `ParallelGripperSpec`, `extract_parallel_gripper_translation_offsets`, `ParallelFourBarGripperKinematics` |

## 验证

下面先测通用算子，再用仓库模型对照控制器边界。离线运动学不提供受力、接触或物体抓取结果。

```bash
bash scripts/run_tests.sh robot_kinematics tests/robot_ops/verification/test_controller_alignment.py
```
