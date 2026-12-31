# 设备规格与指间坐标系

[文档导航](../README.md) · [embodiment_specs 源码](../../embodiment/embodiment_specs/) · [测试](../../tests/embodiment/embodiment_specs/)

本包集中维护设备的物理常量、连杆拓扑、工具外参和头部正运动学。工作站与机载共用。相机内外参和电机曲线分别见 [virtual_camera](virtual_camera.md) 与 [gripper_mapping](gripper_mapping.md)。

## 固定参考点和动态指间点

- `pad_bbox_center` 是指垫包围盒中心，`pad_area_centroid` 是面积质心，`distal_tip` 是尖端。Pika 的球窝标定、数据导出和机器人运行时应使用匹配的参考点。
- `get_autolife_T_robot_from_e_star(side, reference=...)` 返回全闭时从指尖坐标系到腕部的固定外参。左右手分别查表。腕部在基座中的位姿右乘该矩阵得到固定 $E^*$。
- `autolife_dynamic_e_transform(T_robot_from_e_star, opening_m)` 使用[平行四连杆回缩量](../core/rigid_body.md)沿标定前向轴修正位置，保持旋转不变。每次从全闭外参计算，连续使用上次的修正结果会重复累积位移。
- `AUTOLIFE_GRIPPER_COMMAND_DEG` 限制下发角度。`autolife_gripper_command_window` 求自定义区间与控制器边界的交集。量程换算和可执行目标的差别见[开度换算表](gripper_mapping.md#标定换算与执行目标)。

按[环境说明](../README.md#环境与入口)设置 `PYTHONPATH` 后，可核对全闭与张开时的外参。

```python
import numpy as np
from embodiment_specs import autolife_dynamic_e_transform, get_autolife_T_robot_from_e_star

fixed = get_autolife_T_robot_from_e_star("left", reference="pad_bbox_center")
np.testing.assert_allclose(autolife_dynamic_e_transform(fixed, 0.0), fixed)
opened = autolife_dynamic_e_transform(fixed, 0.045)
np.testing.assert_allclose(opened[:3, :3], fixed[:3, :3])
print("腕部系位置差 (mm)", (opened[:3, 3] - fixed[:3, 3]) * 1000)
```

## 模块划分

| 模块 | 职责 | 核心导出符号 |
| :--- | :--- | :--- |
| `types.py` | 左右臂标识与夹爪指尖参考点枚举类型及校验函数 | `ArmSide`, `GripperRef`, `VALID_ARM_SIDES`, `VALID_GRIPPER_REFS`, `validate_side`, `validate_gripper_ref` |
| `pika.py` | Pika 三定位器出厂外参、三种指尖参考点回退量（`REFERENCE_SETBACK_M`）、原始录制通道名、实时位姿 ROS 话题及 $E^*$ 坐标互转 | `THREE_LOCATOR_BAKED_RPY_DEG`, `THREE_LOCATOR_BAKED_TRANS_M`, `R_PIKA_FROM_CANONICAL`, `DEFAULT_PAD_CENTER_SETBACK_M`, `REFERENCE_SETBACK_M`, `HEAD_RAW_CHANNEL`, `LEFT_RAW_CHANNEL`, `RIGHT_RAW_CHANNEL`, `HEAD_POSE_CHANNEL`, `LEFT_POSE_CHANNEL`, `RIGHT_POSE_CHANNEL`, `LEFT_GRIPPER_CHANNEL`, `RIGHT_GRIPPER_CHANNEL`, `PIKA_LIVE_POSE_TOPICS`, `get_pika_canonical_rotation`, `get_nominal_pika_canonical_transform`, `pika_pose_to_canonical`, `canonical_pose_to_pika`, `pika_rot_to_canonical`, `canonical_rot_to_pika` |
| `autolife.py` | AutoLife 310 连杆/关节拓扑、安全工作空间常数、固定外参及随开度变化的指间位置、全身→前额相机串联运动学链（`Joint_Ground_Vehicle_Base` 起始）解析 FK 及离线 IK/四连杆规格参数字典构造 | `DEFAULT_NODE_ID`, `DEFAULT_BASE_LINK`, `DEFAULT_HEAD_LINK`, `DEFAULT_CAMERA_LINK`, `AUTOLIFE_WRIST_LINKS`, `AUTOLIFE_LEG_WAIST_JOINTS`, `AUTOLIFE_NECK_JOINTS`, `AUTOLIFE_ARM_JOINT_NAMES`, `AUTOLIFE_GRIPPER_MIMICS`, `FACTORY_EEF_WS_MIN_M`, `FACTORY_EEF_WS_MAX_M`, `FACTORY_EEF_MAX_STEP_M`, `DEFAULT_SAFE_WS_MIN_M`, `DEFAULT_SAFE_WS_MAX_M`, `AUTOLIFE_CANONICAL_TRANSLATION_M`, `AUTOLIFE_R_ROBOT_FROM_E_STAR`, `AUTOLIFE_HEAD_FK_CHAIN`, `get_autolife_T_robot_from_e_star`, `autolife_dynamic_e_transform`, `autolife_wrist_to_canonical`, `canonical_to_autolife_wrist`, `apply_canonical_delta_to_autolife_wrist`, `compute_autolife_head_link_pose`, `compute_autolife_head_camera_pose`, `compute_autolife_body_joint_origin_pos`, `make_autolife_bimanual_ik_spec_kwargs`, `make_autolife_gripper_geom_spec_kwargs` |

## 验证

```bash
bash scripts/run_tests.sh embodiment_specs tests/policy/inference/test_dynamic_e.py tests/robot_ops/robot_safety/test_dynamic_e.py
```
