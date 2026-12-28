# `virtual_camera`（[`embodiment/virtual_camera/`](../../embodiment/virtual_camera/)）

L1 三路纯 RGB 相机内外参配置、传统单文件标定 IO 与统一虚拟相机重映射独立模块（仅依赖 `se3_math`、`rigid_body` 与 `embodiment_specs`，零夹爪/位姿/安全模块耦合；工作站位于 `embodiment/virtual_camera/`，核心 5 个文件扁平同步至 AutoLife 310 `virtual_camera/`；离线交互工具 `interactive_cli.py` 仅留工作站）。所有相机内外参与虚拟层参数唯一由 [`config/virtual_camera.yaml`](../../config/virtual_camera.yaml) 驱动。

## 文件结构

- [`config/virtual_camera.yaml`](../../config/virtual_camera.yaml)：双端三路相机内参、畸变系数、真机 `live_ba` / 模型 `urdf_cad` 外参预设与统一虚拟相机层参数（腕系规范指尖刚体外参不再双写于 YAML，统一从 `embodiment_specs.autolife.get_autolife_T_robot_from_e_star` 单一真源读取）。
- `config_loader.py`：`VirtualCameraConfig`、`CameraIntrinsics`、`CameraExtrinsic`、`VirtualCameraLayerConfig` 解析校验（复用 `se3_math.validators`，`yaml` 仅在读取磁盘文件时延迟导入）。
- `optical_frames.py`：直接重导出 `se3_math.optical_frames` 的 `R_FLU_FROM_OPTICAL_ZERO`、`optical_angles_to_rotmat`、`rotmat_to_optical_angles_deg`。
- `legacy_io.py`：单文件手眼外参 YAML（`load_ego_extrinsics_se3`）与针孔相机内参 JSON（`load_camera_intrinsics`）加载器。
- `rig.py`：`VirtualCameraView`、`VirtualCameraRig`、`PikaGravityLeveledHeadRemapper`（头部重力横滚调平 LUT 缓存）与 `project_points_in_camera_to_raw_uv`（`cv2` 仅在 `remap()` 内延迟导入）。
- `interactive_cli.py`（工作站离线）：三端 9 路虚拟相机覆盖率对比、像素/3D 重投影验算与重力横滚调平模拟交互终端。

## 三种设备档案（真机与仿真模型严格解耦）

| `profile` | 内参 | 外参预设 | 说明 |
| :--- | :--- | :--- | :--- |
| `"pika"` | `pika.cameras` | `checkerboard_handeye` / `stage21_axxb` | 宽视场 D405 裁剪对齐，头摄保留原光轴朝向 (`R_rect = I_3`) |
| `"autolife_real"` | `autolife.cameras` | `live_ba` | 真机实测标定板 BA 外参（零 URDF 依赖，严禁混用 CAD 外参） |
| `"autolife_model"` | `autolife.cameras` | `urdf_cad` | 仅限 Rerun / 仿真 URDF 模型与 7-DOF 离线 IK |

## 快速用法

```python
from virtual_camera import (
    PikaGravityLeveledHeadRemapper,
    build_virtual_camera_rig,
    load_virtual_camera_config,
)

cfg = load_virtual_camera_config()
rig_pika = build_virtual_camera_rig(cfg, profile="pika")
rig_real = build_virtual_camera_rig(cfg, profile="autolife_real")

# frames = {"head": rgb_h, "left_wrist": rgb_l, "right_wrist": rgb_r}
unified = rig_real.remap_all(frames)
head_remapper = PikaGravityLeveledHeadRemapper(cfg)
```

## 验证

```bash
python scripts/cli.py embodiment                                   # 通过 embodiment 分类聚合菜单启动
python scripts/cli.py virtual_camera --self-check --show-table     # 透传参数直达本模块
python embodiment/virtual_camera/interactive_cli.py --self-check --show-table
bash scripts/run_tests.sh virtual_camera
```
