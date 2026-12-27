# `robot_kinematics`（[`core/robot_kinematics/`](../../core/robot_kinematics/)）

L0 工作站离线机器人通用运动学与几何网格算子包（100% 零具体机器人硬件身份、零硬编码连杆名或夹爪标定表；仅依赖标准库、`numpy`、`se3_math` 与 `rigid_body`，位于 `core/robot_kinematics/`，不随 AutoLife 310 机载同步）。

> 具体机器人规格参数由上游调用方通过 [`embodiment_specs`](../embodiment/embodiment_specs.md)（如 `make_autolife_bimanual_ik_spec_kwargs`、`make_autolife_gripper_geom_spec_kwargs`）与 [`gripper_mapping`](../embodiment/gripper_mapping.md)（`DEFAULT_AUTOLIFE_MOTOR_TO_OPENING_CURVE`）注入。

## 模块划分

| 模块 | 职责 | 核心导出符号 |
| :--- | :--- | :--- |
| `stl_mesh.py` | 二进制 STL 顶点/三角面片解析、刚体 $SE(3)$ 变换、多网格合并与基于 URDF 连杆位姿的整机视觉网格拼装 | `read_binary_stl_vertices`, `read_binary_stl_triangles`, `transform_stl_triangles`, `merge_triangle_meshes`, `merge_transformed_stl_meshes`, `build_urdf_links_mesh` |
| `urdf_loader.py` | 通用 URDF 连杆运动学树解析、视觉网格索引、`<mimic>` 关节传动求值与参数化相机光学系位姿正运动学 | `JointSpec`, `VisualMeshSpec`, `UrdfKinematics`, `load_urdf_kinematics`, `compute_urdf_fk`, `compute_urdf_camera_optical_pose` |
| `serial_arm_ik.py` | 参数化双臂 7-DOF 串联机械臂正运动学、解析几何雅可比与阻尼最小二乘（DLS）逆运动学求解器 | `Bimanual7DofArmSpec`, `Bimanual7DofArmIK` (`fk`, `fk_arm_wrist`, `fk_and_jacobian`, `head_link_pose`, `head_camera_pose`, `solve_ik`, `solve_arm_ik`, `solve_initial`) |
| `four_bar_contact.py` | 平行四连杆夹爪指垫内表面几何偏移提取、SHA-256 资产校验与外部注入 `MonotonicPiecewiseLinear1D` 标定曲线的四连杆关节运动学 | `ParallelGripperSpec`, `extract_parallel_gripper_translation_offsets`, `ParallelFourBarGripperKinematics` |

## 验证

```bash
bash scripts/run_tests.sh robot_kinematics
```
