# `embodiment_specs`（[`embodiment/embodiment_specs/`](../../embodiment/embodiment_specs/)）

L1 硬件物理结构规格唯一真源包（零磁盘 I/O、零 `yaml`/`rclpy`/URDF 解析依赖；仅依赖标准库、`numpy`、`se3_math` 与 `rigid_body`；工作站位于 `embodiment/embodiment_specs/`，全包 4 个文件整包扁平同步至 AutoLife 310 `embodiment_specs/`）。

集中定义松灵 Pika 与 AutoLife 310 由 CAD/URDF/固件决定的只读物理结构常数、规范指尖系 $E^*$ 刚体外参以及基于 `rigid_body.forward_kinematics_serial_chain` 的零 URDF 头摄/躯干解析正运动学。

## 模块划分

| 模块 | 职责 | 核心导出符号 |
| :--- | :--- | :--- |
| `types.py` | 左右臂标识与夹爪指尖参考点枚举类型及校验函数 | `ArmSide`, `GripperRef`, `VALID_ARM_SIDES`, `VALID_GRIPPER_REFS`, `validate_side`, `validate_gripper_ref` |
| `pika.py` | Pika 三定位器出厂外参、三种指尖参考点回退量（`REFERENCE_SETBACK_M`）、原始录制通道名、实时位姿 ROS 话题及 $E^*$ 坐标互转 | `THREE_LOCATOR_BAKED_RPY_DEG`, `THREE_LOCATOR_BAKED_TRANS_M`, `R_PIKA_FROM_CANONICAL`, `DEFAULT_PAD_CENTER_SETBACK_M`, `REFERENCE_SETBACK_M`, `HEAD_RAW_CHANNEL`, `LEFT_RAW_CHANNEL`, `RIGHT_RAW_CHANNEL`, `HEAD_POSE_CHANNEL`, `LEFT_POSE_CHANNEL`, `RIGHT_POSE_CHANNEL`, `LEFT_GRIPPER_CHANNEL`, `RIGHT_GRIPPER_CHANNEL`, `PIKA_LIVE_POSE_TOPICS`, `get_pika_canonical_rotation`, `get_nominal_pika_canonical_transform`, `pika_pose_to_canonical`, `canonical_pose_to_pika`, `pika_rot_to_canonical`, `canonical_rot_to_pika` |
| `autolife.py` | AutoLife 310 连杆/关节拓扑、安全工作空间常数、规范指尖系 $E^*$ 外参唯一真源（`0.229074 m` 等）、全身→前额相机串联运动学链（`Joint_Ground_Vehicle_Base` 起始）解析 FK 及离线 IK/四连杆规格参数字典构造 | `DEFAULT_NODE_ID`, `DEFAULT_BASE_LINK`, `DEFAULT_HEAD_LINK`, `DEFAULT_CAMERA_LINK`, `AUTOLIFE_WRIST_LINKS`, `AUTOLIFE_LEG_WAIST_JOINTS`, `AUTOLIFE_NECK_JOINTS`, `AUTOLIFE_ARM_JOINT_NAMES`, `AUTOLIFE_GRIPPER_MIMICS`, `FACTORY_EEF_WS_MIN_M`, `FACTORY_EEF_WS_MAX_M`, `FACTORY_EEF_MAX_STEP_M`, `DEFAULT_SAFE_WS_MIN_M`, `DEFAULT_SAFE_WS_MAX_M`, `AUTOLIFE_CANONICAL_TRANSLATION_M`, `AUTOLIFE_R_ROBOT_FROM_E_STAR`, `AUTOLIFE_HEAD_FK_CHAIN`, `get_autolife_T_robot_from_e_star`, `autolife_wrist_to_canonical`, `canonical_to_autolife_wrist`, `apply_canonical_delta_to_autolife_wrist`, `compute_autolife_head_link_pose`, `compute_autolife_head_camera_pose`, `compute_autolife_body_joint_origin_pos`, `make_autolife_bimanual_ik_spec_kwargs`, `make_autolife_gripper_geom_spec_kwargs` |

## 验证

```bash
bash scripts/run_tests.sh embodiment_specs
```
