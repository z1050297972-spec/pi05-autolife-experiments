# 用 Pika UMI 遥操 AutoLife 310

从项目根目录运行。左手跟随到左臂，右手跟随到右臂。程序只发送双腕末端位姿和已接管夹爪的开度，不发头、腰腿、底盘、复位或电机使能指令。机身是否参与求解仍由原厂控制器决定。

## 先检查，再练习

工作站使用系统 Python 3、NumPy、PyYAML、Tk、Docker、SSH 和 rsync。Pika Studio 中启动双手的定位器和编码器，保持传感器运行，无需录制。使用当前 Studio 配置中的容器和 ROS 域。机器人端沿用 `robot_env`、ROS 2 Jazzy 及原厂服务。

```bash
PYTHONPATH=core:embodiment:policy:robot_ops /usr/bin/python3 -m robot_posture.umi_teleop
PYTHONPATH=core:embodiment:policy:robot_ops /usr/bin/python3 -m robot_posture.umi_teleop --mode check
PYTHONPATH=core:embodiment:policy:robot_ops /usr/bin/python3 -m robot_posture.umi_teleop --mode preview
```

运行 `python scripts/cli.py robot_ops umi_teleop` 可按编号或模式名选择，`q` / `0` 返回。也可直接传参，例如 `python scripts/cli.py umi_teleop --mode check --host 用户名@地址`。直接运行模块或脚本 `/usr/bin/python3 robot_ops/robot_posture/umi_teleop/cli.py` 时默认进入 `demo`。

| 模式 | 输入与反馈 | 效果 |
| --- | --- | --- |
| `demo`（默认） | 合成双手轨迹 + 模拟机器人 | 无需硬件，输出模拟指令计数和松开后新增指令数 |
| `check` | 真实 Pika + 310 | 双端独立只读检查。退出码 2 表示尚不可接管，查看 `umi.error` 和 `robot.issues` |
| `preview` | 真实 Pika + 模拟机器人 | 窗口显示模拟腕位、单步变化和两端开度。此模式不连接 310 |
| `dry-run` | 真实 Pika + 310 实测反馈 | 计算并显示当前帧的安全目标，不创建运动发布器，真机不会跟随 |
| `live` | 真实 Pika + 310 | 允许实体机器人运动，需要操作窗口和逐帧许可。默认按住空格，可显式选择手势 |

## 双爪全闭 2 秒启停

双手握着 Pika 时，在 `python scripts/cli.py umi_teleop` 菜单选 **6** 练习、**7** 只读预演、**8** 真机控制。也可以给 `preview`、`dry-run` 或 `live` 加 `--gesture`。原来的编号和不带该参数的命令保持按住使能。

```bash
python scripts/cli.py umi_teleop --mode preview --gesture
python scripts/cli.py umi_teleop --mode dry-run --gesture
```

1. 聚焦窗口，先张开两只手柄。确认面板左右两侧都能显示“手柄全闭”。以 Pika 编码器的实际开度为准，必须等于[标定下限](../config/gripper_mapping.yaml)（当前为 0 mm）。显示值四舍五入为 0.0 mm 不足以触发。
2. **启动**时将两爪都捏到底，从两侧都全闭时起连续保持 2 秒。看到启动提示后，张开双爪并放稳至少 0.5 秒。程序记录新的跟随起点，首帧不发令。夹爪仍按下文的开度匹配规则独立接管。
3. **停发**时再次双爪全闭并连续保持 2 秒。一直捏住只切换一次。停发后须先张开两爪才能再次启动。在等待对齐时重复手势可取消启动。
4. 单手闭合、双手未闭到底或同时全闭不足 2 秒都不会切换。任一侧离开全闭端点就重新计时。按空格或切出窗口可直接取消启动或停发，重新聚焦不会自动恢复。Esc 退出。

**停发计时的 2 秒内双腕仍会跟随，已接管的夹爪会继续夹紧。** 任何满足条件的双手抓取也会停发。手势模式松开手柄后仍能持续跟随，不能充当急停。先在练习中验证两侧都能连续全闭、停发和重新对齐。无法稳定触发或任务需要长时间双爪全闭时，请用按住使能模式。

## 按住跟随（默认）

1. 点击操作窗口。真机模式和窗口失焦后，先轻按并松开一次空格解锁。脚踏需映射为按下和松开空格，不能设成单击或开关锁定。
2. 双手保持稳定至少 0.5 秒。看到“就绪”后，按住空格或脚踏。第一帧只记录两边的实际姿态。移动手柄前，尽量让两只手的夹持方向分别接近对应机器人夹爪。
3. 每只手先轻微平移，再小角度转腕。夹爪显示“待匹配”时，慢慢调节手柄到机器人当前开度。手柄开度先按 AutoLife 标定量程映射，超过 90 mm 按全开处理。映射值和电机限幅后的目标都与实测开度相差不超过 4 mm，该侧才接管。发令前用新反馈再次核对。
4. 松开即停止发新目标，保持松开可以挪动手柄。放稳并再次按住，程序用新的手柄与机器人姿态重新对齐。切出窗口也会撤销使能。Esc 或关闭窗口退出，故障后需要重新启动。

**松开不能撤回已经获准的最后一步，也不会刹车、自动回位或松爪。发生危险请立即使用实体急停。** 现场需能直接观察工作区，人员避开机械臂扫掠范围。夹爪和手腕净空检查不覆盖整臂、障碍物或被抓物的碰撞。

## 连接 310

确认工位桌高与 [robot_posture.yaml](../config/robot_posture.yaml) 一致。通过原厂流程使机器人在安全工作区内静止就绪，退出 VR 同步、动作播放和其他控制任务。不要绕过原厂保护。可用 `--host 用户名@地址` 指定已配置密钥和主机指纹的 310。

```bash
PYTHONPATH=core:embodiment:policy:robot_ops /usr/bin/python3 -m robot_posture.umi_teleop --mode dry-run
```

先空手、低幅度检查两侧移动方向、腕位、夹持点和开度。只读预演时机器人保持原位，手柄大幅移动会触发跟踪偏差保护。只有 `check` 返回 `ready: true`、预演正常且现场具备急停条件，才进入带动力验收。

```bash
PYTHONPATH=core:embodiment:policy:robot_ops /usr/bin/python3 -m robot_posture.umi_teleop --mode live
```

工作站按 [同步白名单](../scripts/sync_to_310.sh) 在本地打包，通过 SSH 传入 310 的临时目录并在正常退出时清理。无需覆盖 `pi05_rollout` 或重启服务。机载代理在每次发令前要求工作站确认同一轮使能仍有效，不缓存待执行动作。按住模式检查是否仍按住，手势模式检查本轮跟随是否仍有效及窗口是否仍有焦点。

收到本次许可后，机载端只接受双腕位姿与关节状态两路都新到达、且原厂源时间戳也都晚于许可的反馈。互锁检查、看门狗启动和获取新反馈共用 120 ms，同时受本帧剩余有效期约束。任一路超时即停发，不复用缓存。双腕与夹爪各自在 ROS 消息构造完成后、发布前检查截止时间。

## 排查停发原因

| 提示 | 处理 |
| --- | --- |
| `umi.error` 含 `container ... is not running` | 在 Pika Studio 核对当前配置的容器名，启动容器和双手传感器后重跑 `--mode check` |
| `left.pose_ns` / `right.pose_ns` 重复、跳变、不同步 | 检查左右定位器、遮挡、基站与 Pika Studio 的定位日志。保持双手静止后重测 |
| `grip_ns` 停更或 `encoder mismatch` | 检查左右编码器和 USB 绑定。驱动越界标记仅在端点角度和四连杆开度相符时接受 |
| `Motor heartbeat not ready`、`ASYNC`、`Other controller active` | 从原厂控制中心检查电机组、保护状态和控制权。心跳数字为位掩码，不能解释成在线电机个数 |
| `workspace` / `fingertip` / `separation` | 检查初始腕位、指端到桌面的净空和双手间距。程序不会从垂臂姿态自动抬臂 |
| `lag` / `gap` / `expired` / `timeout` | 检查跟踪和网络，确认机器人停稳后再启动。不要用延长超时或关闭保护消除报警 |

## 映射和安全边界

每侧取按下时和当前的 Pika 规范夹持点姿态，计算局部相对运动。把它施加到按下时机器人实际夹持点，再用 [腕部外参](../embodiment/embodiment_specs/autolife.py) 换回法兰目标。平移和旋转都相对于各自起始工具系，未建立两个工位的绝对桌面坐标对应。夹爪用 [开度标定](../config/gripper_mapping.yaml) 做物理开度映射。

目标频率 20 Hz。输入数据龄上限 150 ms，四路时间戳最大跨度 60 ms。跟随中任一手单帧跳变超过 60 mm 或 20°、目标相对反馈超过 80 mm 或 25°，都停止会话。双腕每步上限 8 mm 和 2°，夹爪每步上限为量程的 6%。执行器同时检查末端超速、关节跳变、跟踪停滞、桌面净空和双手间距。原厂状态和竞争指令监听不能替代硬件控制权互锁。

停滞检测比较上一拍限幅后的腕部指令与实测反馈。误差超过 6.4 mm 或 1.6° 且连续 10 拍未取得足够进展时触发急停。按 20 Hz 计算约为 500 ms，可容纳约 350 ms 的伺服响应延迟。

离线回归使用 `bash scripts/run_tests.sh`。实机验收先验证松开、切出窗口和 Esc 停发，再逐侧做小幅空载测试。任何一项表现异常都停止试验。
