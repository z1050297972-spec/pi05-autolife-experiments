# `rigid_body`

刚体固连、AutoLife 310 / 松灵 Pika 外参、通用 URDF/STL 运动学、双臂 7-DOF IK 与手眼/定点标定模块包。

## 机载同步边界（IMPORTANT）

AutoLife 310 机载端**仅同步**以下 3 个零重依赖文件（仅依赖标准库、`numpy`、`se3_math`）：
- `rigid_body/__init__.py`（严禁顶层导入任何离线/URDF/IK/标定子模块）
- `rigid_body/rigid_attachment.py`
- `rigid_body/autolife_extrinsics.py`

其余工作站子模块均需按显式子模块路径导入（例如 `from rigid_body.arm_ik_7dof import Autolife7DofArmIK`）。

## 模块划分

| 模块 | 层级 | 职责 | 核心符号 |
| :--- | :--- | :--- | :--- |
| `rigid_attachment.py` | 机载冻结 | 通用刚体固连参考系换算与局部增量相似变换 | `attach_distal_frame`, `detach_distal_frame`, `conjugate_rigid_delta_se3`, `conjugate_rigid_delta_rot` |
| `autolife_extrinsics.py` | 机载冻结 | AutoLife 310 规范指尖 `E*` 外参常量与零 URDF 解析头摄 FK | `AUTOLIFE_CANONICAL_TRANSLATION_M`, `AUTOLIFE_R_ROBOT_FROM_E_STAR`, `AUTOLIFE_R_LINK_FROM_OPTICAL`, `compute_autolife_head_camera_pose` |
| `pika_extrinsics.py` | 工作站 | 头盔手眼 YAML（延迟导入 `yaml`）、针孔内参 JSON 与 Pivot 残余平移防错配加载 | `REFERENCE_SETBACK_M`, `load_ego_extrinsics_se3`, `load_camera_intrinsics`, `load_pika_pivot_translation`, `get_pika_canonical_transform` |
| `stl_mesh.py` | 工作站 | 二进制 STL 顶点/三角面片读取与刚体变换多网格合并 | `read_binary_stl_vertices`, `read_binary_stl_triangles`, `transform_stl_triangles`, `merge_transformed_stl_meshes`, `build_urdf_links_mesh` |
| `urdf_loader.py` | 工作站 | 通用 URDF 连杆树、视觉网格索引、`<mimic>` 传播 FK 与 URDF 头摄光学系 FK | `JointSpec`, `VisualMeshSpec`, `UrdfKinematics`, `load_urdf_kinematics`, `compute_urdf_head_camera_pose` |
| `gripper_four_bar.py` | 工作站 | AutoLife 四连杆接触面几何二分提取与 361 点单调夹爪运动学 | `ONBOARD_310_SDK_SHA256`, `compute_autolife_translation_offsets`, `AutolifeGripperKinematics` |
| `rollout_init_pose.py` | 工作站 | 实机 `rollout_init_pose.json` 严格有限实数、通信健康与镜像一致性校验 | `AUTOLIFE_ARM_JOINT_NAMES`, `load_rollout_init_pose_json` |
| `arm_ik_7dof.py` | 工作站 | 双臂 7-DOF 精确 FK、解析几何雅可比与阻尼最小二乘 IK | `Autolife7DofArmIK` (`fk`, `fk_arm_wrist`, `fk_and_jacobian`, `solve_ik`, `solve_arm_ik`, `solve_initial`) |
| `pivot_solver.py` | 工作站 | 球窝 3D 定点旋转 RANSAC + 3×3 Schur 补 Huber IRLS 纯数学求解器 | `solve_pivot_calibration`, `REFERENCE_SETBACK_M` |
| `pivot_io.py` | 工作站 | Pika 位姿目录 / 捕捉 JSON 加载与合成基准数据构造 | `load_pika_pose_dir`, `load_pivot_capture_with_metadata`, `load_pivot_capture_json`, `run_synthetic_pivot_benchmark` |
| `pivot_cli.py` | 工作站 CLI | 独立 `< 1 mm` 定点旋转标定命令行工具（支持 `--self-test` / `--pose-dir` / `--pose-json` / `--live`） | `build_arg_parser`, `main` |
| `handeye_axxb.py` | 工作站 | Park-Martin `AX=XB` 旋转配对筛选、SVD 正交投影求解与残差/稳定性评估 | `R_CANONICAL_FROM_WRIST_OPTICAL`, `select_axxb_rotation_pairs`, `solve_park_martin_rotation`, `evaluate_axxb_residuals`, `solve_axxb_rotation_pairs` |

## 测试与自检

```bash
python -m pytest -W ignore rigid_body/tests
python rigid_body/pivot_cli.py --help
python rigid_body/pivot_cli.py --self-test
```
