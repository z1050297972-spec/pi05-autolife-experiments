# 项目架构解耦与代码复用规范 (AGENTS.md)

## 1. 三条硬铁律

1. **算子与硬件参数彻底分离（L0 零硬件身份）**
   - L0 纯算子包只接收矩阵/数组/通用规格结构体，源码与函数名中**严禁出现**具体硬件标识（`pika`、`autolife`）、URDF 连杆名、ROS 话题名、LeRobot 数据集字段名或硬编码资产路径。
2. **单一真源，严禁重复造轮子（Single Source of Truth）**
   - 每类原语与每项硬件标定数据全仓**只允许在唯一归属模块定义一次**。
   - 跨包复用必须走正规 `import` 或参数注入；严禁在业务文件顶部私写校验函数、折线插值、正逆运动学循环或双写标定常数。
3. **写前必查（Search Before Coding）**
   - 新增任何校验、旋转/$SE(3)$ 变换、正逆运动学、插值、配置解析或设备通信代码前，先检索下表既有模块；缺通用原语时下沉到 L0，禁止就地堆砌私有辅助函数。

## 2. 四层正交模块与唯一职责归口（严格单向无环 DAG）

全仓 16 个功能包按职责归入 `core/`、`embodiment/`、`policy/`、`robot_ops/` 四个**纯分类目录**（分类目录下**严禁放置 `__init__.py`**，Python 导入保持 `from se3_math import ...` 等顶层短包名），`studio/` 保留在仓库根目录：

| 层级 | 模块目录 | 唯一职责（Single Responsibility） | 机载 310 |
| :--- | :--- | :--- | :--- |
| **L0 纯算子** | `core/se3_math/` | 数值/类型校验（`validators`）、单调分段插值（`piecewise_linear`）、光学系↔FLU 旋转（`optical_frames`）、$SO(3)/SE(3)$、四元数/轴角/RPY/SLERP、列优先 `rot6d` | 整包扁平同步 |
| **L0 纯算子** | `core/rigid_body/` | 通用刚体附着/拆卸/共轭相似变换（`attachment`）、通用串联关节链解析 FK（`serial_chain`） | 整包扁平同步 |
| **L0 纯算子** | `core/relative_pose/` | 局部相对 $\Delta T$、参考系相对投影与双臂消元、单步↔块锚定 $SE(3)$ 连乘/分解、工具增量轨迹展开、局部 $SE(3)$ 测地子步细分 | 整包扁平同步 |
| **L0 纯算子** | `core/robot_kinematics/` | 通用二进制 STL 网格、URDF 运动学树、串联 7-DOF 解析雅可比与 DLS IK、平行四连杆接触面几何提取 | 工作站离线 |
| **L0/L1 标定** | `core/spatial_calibration/` | 球窝 3D Pivot 标定求解器、Park-Martin $AX=XB$ 手眼旋转求解器、采集轨迹 JSON IO 与 CLI（实时采集委托 `device_connect`） | 工作站离线 |
| **L1 硬件规格** | `embodiment/embodiment_specs/` | Pika 与 AutoLife 310 由 CAD/URDF/固件决定的只读物理结构常数、连杆/关节拓扑、$E^*$ 指尖外参与头摄解析 FK 封装（零磁盘 I/O） | 整包扁平同步 |
| **L1 单域模块** | `embodiment/virtual_camera/` | 三路 RGB 相机内外参（`config/virtual_camera.yaml`）加载与统一虚拟相机图像重映射 | 核心扁平同步 |
| **L1 单域模块** | `embodiment/gripper_mapping/` | 双端夹爪 1:1 物理量程（m）与电机角分段标定映射（`config/gripper_mapping.yaml`） | 核心扁平同步 |
| **L1 设备连接** | `embodiment/device_connect/` | Pika 本地串口/ROS 位姿流采集、AutoLife 310 SSH、原厂 ROS 2 JSON 线缆协议解析与夹爪代理、实机快照 JSON 加载 | 机载子集扁平同步 |
| **L2 策略契约** | `policy/policy_contract/` | 方案 A 20D 状态/动作向量 Schema、模式枚举、LeRobot 相机特征键映射、双端轨迹↔20D 向量编解码 | 整包扁平同步 |
| **L2 业务应用** | `robot_ops/robot_safety/`、`robot_ops/robot_posture/`、`policy/data_pipeline/`、`policy/train/`、`policy/inference/`、`robot_ops/verification/`、`studio/` | 组装 L0 算子 + L1 硬件配置 + `policy_contract`，严禁重写底层数学/运动学或双写硬件标定表 | 按脚本白名单扁平同步 |

## 3. 机载运行时与验证红线

- 同步至 AutoLife 310 的机载代码（见 `scripts/sync_to_310.sh`，自动将工作站四分类嵌套路径映射为 310 机载扁平目录）顶层严禁依赖 `torch`、`lerobot`、`scipy`、`cv2`、`rerun`、`robot_kinematics` 或 `spatial_calibration`；`yaml` 与 `rclpy` 仅在 I/O 边界延迟导入。
- 执行测试统一使用：`bash scripts/run_tests.sh`（自动注入仓库根与四大分类目录至 `PYTHONPATH`），任何改动必须同时通过功能单测与 `tests/architecture/` 六道解耦门禁。
