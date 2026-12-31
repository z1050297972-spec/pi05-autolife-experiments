# 相机档案与统一视图

[文档导航](../README.md) · [virtual_camera 源码](../../embodiment/virtual_camera/) · [测试](../../tests/embodiment/virtual_camera/)

[virtual_camera.yaml](../../config/virtual_camera.yaml)定义三路原始相机的内参、畸变、外参预设和输出画幅。先选择设备档案，在标定分辨率上重映射，再执行模型输入所需的缩放与补边。固定指尖参考系由 [embodiment_specs](embodiment_specs.md) 提供。

## 文件结构

- [`config/virtual_camera.yaml`](../../config/virtual_camera.yaml)：双端三路相机内参、畸变系数、真机 `live_ba` / 模型 `urdf_cad` 外参预设与统一虚拟相机层参数（腕系规范指尖刚体外参不再双写于 YAML，统一从 `embodiment_specs.autolife.get_autolife_T_robot_from_e_star` 单一真源读取）。
- `config_loader.py`：`VirtualCameraConfig`、`CameraIntrinsics`、`CameraExtrinsic`、`VirtualCameraLayerConfig` 解析校验（复用 `se3_math.validators`，`yaml` 仅在读取磁盘文件时延迟导入）。
- `optical_frames.py`：直接重导出 `se3_math.optical_frames` 的 `R_FLU_FROM_OPTICAL_ZERO`、`optical_angles_to_rotmat`、`rotmat_to_optical_angles_deg`。
- `legacy_io.py`：单文件手眼外参 YAML（`load_ego_extrinsics_se3`）与针孔相机内参 JSON（`load_camera_intrinsics`）加载器。
- `rig.py`：`VirtualCameraView`、`VirtualCameraRig`、`PikaGravityLeveledHeadRemapper`（头部重力横滚调平 LUT 缓存）与 `project_points_in_camera_to_raw_uv`（重映射时延迟加载 OpenCV）。
- `interactive_cli.py`（工作站离线）：三端 9 路虚拟相机覆盖率对比、像素/3D 重投影验算与重力横滚调平模拟交互终端。

## 三种设备档案（真机与仿真模型严格解耦）

| `profile` | 内参 | 外参预设 | 说明 |
| :--- | :--- | :--- | :--- |
| `"pika"` | `pika.cameras` | `checkerboard_handeye` / `stage21_axxb` | 宽视场 D405 裁剪对齐，头摄保留原光轴朝向 (`R_rect = I_3`) |
| `"autolife_real"` | `autolife.cameras` | `live_ba` | 真机实测标定板 BA 外参（零 URDF 依赖，严禁混用 CAD 外参） |
| `"autolife_model"` | `autolife.cameras` | `urdf_cad` | 仅限 Rerun / 仿真 URDF 模型与 7-DOF 离线 IK |

## 快速用法

按[环境说明](../README.md#环境与入口)设置 `PYTHONPATH`。下例按每个源相机的标定尺寸构造空白 RGB 帧，检查三路键名与输出尺寸。需用实拍画面另行检查左右、光轴与有效视野。

```python
import numpy as np
from virtual_camera import build_virtual_camera_rig, load_virtual_camera_config

rig = build_virtual_camera_rig(load_virtual_camera_config(), profile="autolife_real")
frames = {
    name: np.zeros((v.src_intrinsics.height, v.src_intrinsics.width, 3), dtype=np.uint8)
    for name, v in rig.views.items()
}
for name, rgb in rig.remap_all(frames).items():
    view = rig.views[name]
    assert rgb.shape == (view.height, view.width, 3)
    print(name, rgb.shape, view.in_bounds_ratio)
```

## 排查图像差异

- `CAMERA_SLOTS` 使用 `head`、`left_wrist`、`right_wrist`。310 共享内存默认对应 `rgbd_head`、`hand_left`、`hand_right`。缺少输入或尺寸不符时，先检查[相机采集端](../../policy/inference/robot/shm_camera.py)。
- `in_bounds_ratio` 表示查找表映射到原始图像范围内的像素占比。即使覆盖率很高，仍要核对标定档案和实际相机安装方向。
- 标准配置的虚拟画幅为 640×480，推理传输为 224×224。比较结果时在[同一次运行](../../robot_ops/verification/rollout_debug/README.md)内依次检查 `native/` 原图、`frames/` 机载预览和 `model/` 工作站解码图。JPEG 编码和缩放都可能改变像素值。

## 验证

```bash
python scripts/cli.py virtual_camera --show-table
python scripts/cli.py virtual_camera --self-check
bash scripts/run_tests.sh virtual_camera
```
