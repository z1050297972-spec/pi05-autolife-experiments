# 双臂 π0.5 的 LeRobot RTC

RTC 在旧动作块的末段执行时请求下一块。工作站调用 LeRobot 自带的实时分块引导。310 保留现有 ROS 2、三路相机、标定和安全执行器，只有控制线程可以发布动作。机载端不导入 PyTorch 或 LeRobot。

## 入口

默认保持同步。两端显式选择 `--rtc`，或在工作站 `model` 和机载 `rollout` 的配置中分别设 `rtc_enabled: true`。使用带 `autolife_deploy_meta.json`、动作归一化统计和桌面系状态的本地微调权重。

在工作站设置 `TABLE_CHECKPOINT` 指向实际的 `pretrained_model` 目录。若在独立工作树下使用主仓库的训练产物，请填写绝对路径。例中的 `ROBOT_TABLE` 是 **310 上** 本工位已核验的标定文件路径。

```bash
# 工作站终端一
bash scripts/launch_real_rollout.sh server --rtc --checkpoint "$TABLE_CHECKPOINT"
# 终端二。仅在 310 已同步同版代码时使用。dry 读取实机观测，不发布运动。
bash scripts/launch_real_rollout.sh dry --rtc --steps 3 --table-calibration "$ROBOT_TABLE"
```

`dry --rtc` 默认两块。第一块无前缀，第二块开始验证引导。若人为指定只执行一块，则只能验证首块。影子模式的进度是模拟值。逐步人工确认模式不使用 RTC。实机闭环的 `run` 保留原有确认与安全检查，需单独验收后再启用。普通同步恢复方式为两端不传 `--rtc` 并保留默认配置，或显式传 `--no-rtc`。

## 时序和坐标

1. 每轮执行上限由 `k_exec` 决定。根据上次请求往返时间及控制节拍估计提前量。标准双臂配置在 10 Hz 下允许单步平移 25 mm、旋转 6.5°。若实测腕部距窗口末端达到 15 mm 或 5°，就缩短预取窗口。只剩一步时仍超出容差则等执行完一拍再重新取图。正式下发仍须通过起点漂移和新鲜度检查。
2. 机载端保留当前块和至多一个后台 HTTP 请求。在新观测时，把旧块剩余的指尖目标换到新起点。每侧的累计变换为 `inv(T_new) @ T_old @ delta_old`。保留绝对开度的米制语义，对待发前缀按执行器映射投影到可达范围。
3. C2 请求在三张图像之后追加小端 float32 的 H×20 前缀。工作站用同一套权重统计归一化前缀，向 `predict_action_chunk` 提供剩余轨迹、重叠步数和引导长度。普通预测使用推理模式，带前缀时给 RTC 保留局部求梯度的能力。没有反向更新权重。
4. 成功完成旧窗口后，新块跳过已覆盖的动作点。若预取较慢，控制端在窗口末等待，不追加未经批准的旧目标。重叠段发生限幅时丢弃预取结果，下一拍重新采集。看门狗、响应身份、模型代际和双路完整发布检查持续生效。
5. 在 `session.jsonl` 中检查 `rtc_applied`、`rtc_offset`、`rtc_discard` 和 `safety_report`。跳过的步数记录的是已发指令覆盖的计划点，不能证明机械部件已经到达目标。RTC 只改善切换连续性，不能确认夹持、预防所有网格相交或代替机载急停。

## 与自适应细分配合

标准配置的 `rollout.adaptive_substeps` 对同步和 RTC 都生效。`k_exec`、预取前缀和 `rtc_offset` 按原始目标计数，往返时延和实际执行按控制拍计数。预取只能从一个完整目标的边界开始。若最后一个目标尚有多个子步，剩余时间内没有合适的目标边界，就执行完本块再取图。

新块从已消费前缀的末目标继续细分，仍以拍照时的指尖坐标为锚点。重叠段任一子步被限幅都会使预取结果作废。若 `source_ticks` 为 `[0, 1, 3]`，在第 1 拍后预取，接下来 2 拍合计只会跳过 1 个原始目标。

## 不接设备的测试

```bash
bash scripts/run_tests.sh tests/policy/inference tests/policy/policy_contract tests/robot_ops/robot_safety tests/architecture
```

离线测试覆盖协议兼容、权重和前缀校验、坐标转换、单请求重叠执行、限幅重算、断线、服务重启及只读运行。
