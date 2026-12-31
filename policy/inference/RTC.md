# 双臂 π0.5 实时分块推理（RTC）

[双端推理](../../docs/policy/inference.md) · [20D 动作契约](../../docs/policy/policy_contract.md) · [控制循环](robot/rollout_loop.py) · [会话复盘](../../robot_ops/verification/rollout_debug/README.md)

RTC 在旧动作块的末段执行时请求下一块。工作站调用 LeRobot 自带的实时分块引导。310 保留现有 ROS 2、三路相机、标定和安全执行器，只有控制线程可以发布动作。机载端不导入 PyTorch 或 LeRobot。

## 入口

工作站 `model.rtc_enabled` 和机载 `rollout.rtc_enabled` 默认均为 `true`。启动向导和一键脚本都会加载这两份配置。干跑和闭环使用 RTC，单步确认始终同步。工作站需要带 `autolife_deploy_meta.json`、动作归一化统计和桌面系状态的本地微调权重。

下面假设已经按[上机流程](../../docs/policy/inference.md#真机实时推理完整操作流程)完成同步，`CHECKPOINT` 是实际微调模型目录，`WS_IP` 是 310 可访问的工作站地址。使用默认 310 的[工位标定](../../table_calib/autolife_table.json)前须核对现场。使用 SSH 反向隧道时，服务端加 `--host 127.0.0.1`，客户端加 `--workstation-ip 127.0.0.1`。修改配置后重启工作站服务，并把机载配置和客户端同步到 310。

```bash
# 工作站终端一
python scripts/cli.py server --checkpoint "$CHECKPOINT"
# 工作站终端二。确认服务就绪后只读干跑。
bash scripts/launch_real_rollout.sh health
bash scripts/launch_real_rollout.sh dry --workstation-ip "$WS_IP" \
  --table-calibration table_calib/autolife_table.json
```

`dry` 默认两块。核对连接日志中的 `rtc_enabled=True server_rtc_enabled=True`。第一块无前缀，显示 `rtc_applied=False rtc_offset=0`。从第二块起，`rtc_applied=True` 和正的 `rtc_offset` 表示本块使用了引导。反馈偏差过大时会跳过预取，重叠段限幅时会丢弃预取。干跑的控制进度由模拟器产生。

客户端传 `--no-rtc` 可临时切回同步，`dry --no-rtc` 默认一块。`--steps` 显式设置的块数优先。单步模式拒绝显式 `--rtc`。工作站单独传 `--no-rtc` 时，要求 RTC 的客户端会拒绝启动。无配置直接调用 Python 入口时仍默认同步。

## 判断 RTC 是否实际生效

| 检查点 | 可以得出的结论 |
| --- | --- |
| `health` 中 `ready=True` 和 `rtc_enabled=True` | 服务具备 RTC 能力。客户端还会检查动作语义、归一化统计、状态与动作维数、块长和服务代际 |
| `session_start` 中 `rtc_enabled` 和 `server_rtc_enabled` 都为真 | 本轮会话允许预取。双臂都必须启用，`k_exec` 范围为 2–50，服务端动作块至少覆盖 `k_exec` |
| `rtc_request` | 已尝试用前缀请求下一块。网络或执行中断仍可能使该请求失效 |
| `rtc_applied=True` 且 `rtc_offset>0` | 已使用引导，并跳过旧块覆盖的原始目标。查看 `plan` 和 `control` 确认余下目标如何执行 |
| `rtc_discard` | 预取结果作废。按记录中的原因查看前缀重叠段是否限幅、执行是否中止 |

比较同步与 RTC 的干跑结果时，两次都显式指定相同的 `--steps`。同步闭环会使用 `post_chunk_settle_s`，RTC 忽略该等待。干跑的控制反馈是模拟值，不能据此确定真机跟踪精度。

## 时序和坐标

1. 每轮执行上限由 `k_exec` 决定。根据上次请求往返时间及控制节拍估计提前量。标准双臂配置在 10 Hz 下允许单步平移 25 mm、旋转 6.5°。若实测腕部距窗口末端达到 15 mm 或 5°，就缩短预取窗口。只剩一步时仍超出容差则等执行完一拍再重新取图。正式下发仍须通过起点漂移和新鲜度检查。
2. 机载端保留当前块和至多一个后台 HTTP 请求。在新观测时，把旧块剩余的指尖目标换到新起点。每侧的累计变换为 `inv(T_new) @ T_old @ delta_old`。保留绝对开度的米制语义，对待发前缀按执行器映射投影到可达范围。
3. C2 请求在三张图像之后追加小端 float32 的 H×20 前缀。工作站用同一套权重统计归一化前缀，向 `predict_action_chunk` 提供剩余轨迹、重叠步数和引导长度。普通预测使用推理模式，带前缀时给 RTC 保留局部求梯度的能力。没有反向更新权重。
4. 成功完成旧窗口后，新块跳过已覆盖的动作点。若预取较慢，控制端在窗口末等待，不追加未经批准的旧目标。重叠段发生限幅时丢弃预取结果，下一拍重新采集。看门狗、响应身份、模型代际和双路完整发布检查持续生效。
5. 在 `session.jsonl` 中检查 `rtc_applied`、`rtc_offset`、`rtc_discard` 和 `safety_report`。跳过的步数记录的是已发指令覆盖的计划点，不能证明机械部件已经到达目标。RTC 只改善切换连续性，不能确认夹持、预防所有网格相交或代替机载急停。

## 与自适应细分配合

标准配置的 `rollout.adaptive_substeps` 对同步和 RTC 都生效。`k_exec`、预取前缀和 `rtc_offset` 按原始目标计数，往返时延和实际执行按控制拍计数。预取只能从一个完整目标的边界开始。若最后一个目标尚有多个子步，剩余时间内没有合适的目标边界，就执行完本块再取图。

新块从已消费前缀的末目标继续细分，仍以拍照时的指尖坐标为锚点。重叠段任一子步被限幅都会使预取结果作废。若 `source_ticks` 为 `[0, 1, 3]`，在第 1 拍后预取，接下来 2 拍合计只会跳过 1 个原始目标。

## 复盘时如何定位同一拍

先按 `frame_seq` 找到 `prediction.chunk`，再读 `plan.rtc_offset` 和 `plan.source_ticks`。例如偏移为 2，首个原始目标被细分为 3 拍，那么 [controls.csv](../../robot_ops/verification/rollout_debug/README.md) 中前 3 拍的 `source_step` 都是 3。这个编号从 1 开始，对应返回数组的第 2 号下标。`dynamic_e` 开启时，起点与目标分别按实测及可执行开度换算。

## 不接设备的测试

```bash
bash scripts/run_tests.sh tests/policy/inference tests/policy/policy_contract tests/robot_ops/robot_safety tests/architecture
```

离线测试覆盖协议兼容、权重和前缀校验、坐标转换、单请求重叠执行、限幅重算、断线、服务重启及只读运行。
