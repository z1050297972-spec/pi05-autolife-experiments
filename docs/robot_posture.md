# AutoLife 双腕位姿核验

用 Pika 双手实时控制双腕与夹爪，见 [UMI 遥操与现场验收](umi_teleop.md)。

双腕目标直接取自 AutoLife 基座系。头摄的位置、朝向和成像参数不参与确定腕部目标。改变头部角度可以改变预览画面，不能改变双腕目标。

[采集端的 Init Pose](init_pose_capture.md) 保存在 Pika 工位坐标系。桌面与末端标定尚未接入，`station_only` 模板不能用于复位。位姿配置 [robot_posture.yaml](../config/robot_posture.yaml) 只提供机器人、桌面、关节限位和执行参数，不再包含人的示范。

## 命令行

在实验仓库根目录运行。以下命令均为离线操作。

```bash
# 用已有的 AutoLife 快照核验双臂 IK、桌面净空与双臂间距
python -m robot_posture.ros2_prepare_cli \
  --init-pose assets/autolife_310/rollout_init_pose.json \
  --export-json /tmp/init_posture_plan.json \
  --export-model-init-pose /tmp/model_rollout_init_pose.json \
  --export-rrd /tmp/init_posture.rrd

# 用模拟反馈验证双腕和夹爪分步收敛
python -m robot_posture.ros2_prepare_cli --ros2-mode mock

# 用模拟相机检查 E* 位置与真机、CAD 两套外参的投影差异
python -m robot_posture.live_probe_cli --check eye_ar --exec-mode mock \
  --camera mock --compare-cad-extrinsic --out-dir /tmp/probe_eye

PYTHONPATH=. bash scripts/run_tests.sh robot_posture architecture
```

- Studio 的“离线核验 AutoLife 快照”使用上面的仓库快照。可从命令行用 `--init-pose` 指定其他 AutoLife 快照。检查不通过时，查看报告中的 `collision_warnings`、`within_workspace`、`clears_table` 和 `clears_bimanual_sep`。模型导出只用于离线回放。
- 未指定快照时，只有 `--ros2-mode mock` 可用，用于单独验证执行器。旧的头姿来源、自动瞄准和真机下发选项已从 `ros2_prepare_cli` 移除。缺少快照时不会回退到某个任务的默认起手式。
- [执行函数](../robot_posture/ros2_prepare_cli.py) 仍支持由调用方显式提供已确定的基座系双腕和夹爪目标。它只指令双腕和夹爪。运动由 `SafeMotionExecutor` 分步检查。执行期间头腰平移超过 40 mm 或旋转超过 5° 时中止，不能用手臂补偿。推理客户端不会自动调用该函数。
- [对账探针](../robot_posture/live_probe_cli.py) 的真机模式独立保留。实机探针可能移动机械臂或夹爪。

## 工作站与机载边界

[快照读写](../robot_posture/rollout_init_pose.py)、[URDF 逆运动学和碰撞检查](../robot_posture/urdf_posture.py)、[Rerun 预览](../robot_posture/rerun_preview.py) 只在工作站使用。检查固定腿腰和颈部角度下的双臂逆运动学，按实际达成的腕位计算指尖和净空。桌面相对基座的高度等于桌面离地高度减去基座离地偏移。

机载同步保留包入口、配置加载、E* 子步细分、视觉叠画、对账探针和安全执行器。相机与夹爪标定分别读取 [virtual_camera.yaml](../config/virtual_camera.yaml) 和 [gripper_mapping.yaml](../config/gripper_mapping.yaml)。
