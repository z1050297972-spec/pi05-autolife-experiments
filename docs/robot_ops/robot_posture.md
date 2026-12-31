# AutoLife 起手快照与双腕位姿核验

[文档导航](../README.md) · [robot_posture 源码](../../robot_ops/robot_posture/) · [测试](../../tests/robot_ops/robot_posture/)

| 要做的事 | 使用入口 | 运动边界 |
| --- | --- | --- |
| 核对已有的腕部快照 | `python -m robot_posture.ros2_prepare_cli --init-pose ...` | 工作站离线 IK、净空检查和模型预览 |
| 单独检查执行器能否收敛 | `python -m robot_posture.ros2_prepare_cli --ros2-mode mock` | 合成反馈，无实机发布 |
| 对照相机投影与反馈 | [live_probe_cli.py](../../robot_ops/robot_posture/live_probe_cli.py) | 本页示例使用双重模拟。其他探针模式可能驱动腕部或夹爪 |
| 双手实时控制 | [UMI 遥操与现场验收](../umi_teleop.md) | 仅 `live` 驱动 310，先验证停发与重新接管 |

独立复位脚本已移除。`ros2_prepare_cli` 只接受离线核验或模拟执行，`python scripts/cli.py rollout` 也不会自动复位。

双腕目标直接取自 AutoLife 基座系。头摄的位置、朝向和成像参数不参与确定腕部目标。改变头部角度可以改变预览画面，不能改变双腕目标。

## 怎样选择起手快照

[默认回放起手](../../assets/autolife_310/rollout_init_pose.json) 是瓶子交接任务的离线模型预设。腿腰使用该工位实测值，头颈和双臂采用规划解。文件包含配套的桌面到基座变换及左右指尖位姿。回放约定双爪全开为 1.0，设备下发前按标定投影到控制器可达范围。历史实测保存在 [live_snapshot_eef.json](../../assets/autolife_310/live_snapshot_eef.json) 和 [live_snapshot_joints.json](../../assets/autolife_310/live_snapshot_joints.json)。

[2026 年 12 月 29 日桌面标定](../../table_calib/autolife_table.json)与 [rollout_init_pose_new.json](../../assets/autolife_310/rollout_init_pose_new.json) 中的 `T_base_from_table` 一致。原默认快照使用较早的桌面变换，不能和这份标定配对。[单条轨迹回放](../../robot_ops/verification/trajectory_replay/README.md#用仓库标定核对起手)会检查这种冲突。两个快照都标记为 `model_only=true`、`motion_authorized=false`，仅用于离线模型。

[采集端的 Init Pose](../init_pose_capture.md) 保存在 Pika 工位坐标系。`station_only` 模板不能用于机器人复位。底盘、桌面或相机安装变化后需要复核标定。机载推理仍使用实时反馈。更换离线文件不会自动调整机械臂、头颈或底盘。

## 310 关节边界

离线预览和回放都从 [机载控制器参数摘录](../../assets/autolife_310/arm_controller.json) 读取 `MOTOR_DEAD_ZONE`。在原厂 URDF 的下限上加下侧预留角，在上限上减上侧预留角。双臂各轴两端预留 1°，颈部各轴两端预留 2°，腰俯仰上限预留 35°。因此颈俯仰约为 −43°～28°，腰俯仰上限约为 113.97°。

预览还检查工位的 `joint_limits_deg`。更窄的工位范围仍然有效。越界时拒绝规划，原始关节反馈和正运动学不裁角。旧全开预设保留 0°，新导出的模型目标使用 [夹爪位置指令范围](../embodiment/gripper_mapping.md)。

## 命令行

在实验仓库根目录运行。`.rrd` 导出需要 Rerun，只要数值结果时可省略 `--export-rrd` 及其路径。以下命令均为离线操作。

```bash
out="$(mktemp -d)"

# 用已有的 AutoLife 快照核验双臂 IK、桌面净空与双臂间距
PYTHONPATH=.:core:embodiment:policy:robot_ops python -m robot_posture.ros2_prepare_cli \
  --init-pose assets/autolife_310/rollout_init_pose.json \
  --export-json "$out/init_posture_plan.json" \
  --export-model-init-pose "$out/model_rollout_init_pose.json" \
  --export-rrd "$out/init_posture.rrd"

# 用模拟反馈验证双腕和夹爪分步收敛
PYTHONPATH=.:core:embodiment:policy:robot_ops python -m robot_posture.ros2_prepare_cli --ros2-mode mock

# 用模拟相机检查 E* 位置与真机、CAD 两套外参的投影差异
python robot_ops/robot_posture/live_probe_cli.py --check eye_ar --exec-mode mock \
  --camera mock --compare-cad-extrinsic --out-dir "$out/probe_eye"

bash scripts/run_tests.sh robot_posture architecture
```

- 可从命令行用 `--init-pose` 指定其他 AutoLife 快照。检查不通过时，查看报告中的 `collision_warnings`、`within_workspace`、`clears_table` 和 `clears_bimanual_sep`。模型导出只用于离线回放。
- 未指定快照时，只有 `--ros2-mode mock` 可用，用于单独验证执行器。旧的头姿来源、自动瞄准和真机下发选项已从 `ros2_prepare_cli` 移除。缺少快照时不会回退到某个任务的默认起手式。
- [执行函数](../../robot_ops/robot_posture/ros2_prepare_cli.py) 仍支持由调用方显式提供已确定的基座系双腕和夹爪目标。它只指令双腕和夹爪。运动由 `SafeMotionExecutor` 分步检查。执行期间头腰平移超过 40 mm 或旋转超过 5° 时中止，不能用手臂补偿。推理客户端不会自动调用该函数。
- [对账探针](../../robot_ops/robot_posture/live_probe_cli.py) 的真机模式独立保留。实机探针可能移动机械臂或夹爪（AutoLife 310 机载扁平目录下可直接运行 `python -m robot_posture.live_probe_cli ...`）。

`live_probe_cli.py` 可用 `--table-calibration` 读取[机器人桌面标定](../policy/inference.md#机器人桌面标定)。提供标定后，`initial_paper_state.states_20d` 输出唯一桌面状态。未提供时该字典为空，基座系腕部、E* 和夹爪反馈仍可独立检查。

## 从离线核验到真机

导出快照供[固定起手回放](../../robot_ops/verification/trajectory_replay/README.md)使用。现场先单独核对真实腕位、实际开度和桌面标定。推理使用[动态指间 E](../policy/inference.md#动态指间-e)时，开度变化会影响指间位置，不能仅凭离线全开快照判断真机指尖高度。

## 工作站与机载边界

[快照读写](../../robot_ops/robot_posture/rollout_init_pose.py)、[URDF 逆运动学和碰撞检查](../../robot_ops/robot_posture/urdf_posture.py)、[Rerun 预览](../../robot_ops/robot_posture/rerun_preview.py) 只在工作站使用。检查固定腿腰和颈部角度下的双臂逆运动学，按实际达成的腕位计算指尖和净空。桌面相对基座的高度等于桌面离地高度减去基座离地偏移。

[机载清单](../../scripts/sync_to_310.sh)保留包入口、配置加载、E* 子步细分、视觉叠画、对账探针、执行函数以及 UMI 会话与代理。相机与夹爪标定分别读取 [virtual_camera.yaml](../../config/virtual_camera.yaml) 和 [gripper_mapping.yaml](../../config/gripper_mapping.yaml)。
