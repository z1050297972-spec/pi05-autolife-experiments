# 单次 rollout 的逐模块复盘

这份说明同时随 `rollout-io-data.zip` 提供。用它可以从一轮策略预测追到每一拍控制指令，再检查后续读数。复盘使用已留存的会话数据，不运行模型或控制机器人。

## 打开或重建报告

工作站标准启动器在 `dry`、`step`、`run` 收尾时自动回传。打开 `artifacts/rollouts/会话ID/index.html`，先看缺失记录，再按帧查看三路原图、模型输入和录像。页面列出本次实际生成的详细报告。

在仓库根目录将 `SESSION_ID` 设为启动行中 `session=` 后的值。下列两种方式按需选用。

**本机已有记录**。直接从本地目录重新生成，原始 `session.jsonl`、NPZ 和录像源保持不变。`--session-id` 用于核对日志身份，文件夹名可以不同。

```bash
PYTHONPATH=.:core:embodiment:policy:robot_ops python -m verification.rollout_debug \
  "artifacts/rollouts/$SESSION_ID" --session-id "$SESSION_ID"
```

**缺少机载记录**。若启动时选择 `--no-collect` 或回传中断，可通过 SSH 补收。这条命令访问 310 上的会话文件，不启动新的推理。自定义主机、机载日志和工作站归档目录时，保持与首次启动相同的 `--robot-host`、`--log-dir` 和 `PI05_LOCAL_ROLLOUT_DIR`。

```bash
bash scripts/launch_real_rollout.sh collect "$SESSION_ID"
```

## 从一次预测追到反馈

1. 在 `index.json` 看 `issues`、`missing_model_frames` 和 `module_io.files`。先确认 `session_id`，再按同一会话的 `frame_seq` 或 `request_id` 关联记录。RTC 预取可能早于上一轮结束。
2. 看 `state.csv` 中的输入和预处理状态。模型 NPZ 仅在请求、时间、状态和返回动作相符时纳入数据包。缺失的模型输出或图像无法从其他字段恢复。
3. 找到 `predictions.csv` 中的 `round` 和 `step`。`policy` 是反归一化前的数值，`chunk` 是返回动作。`rtc_prefix` 标记已经消费的前缀。剩余预测点里只有进入计划的部分才有控制拍。
4. 在 `controls.csv` 用同轮 `source_step` 关联预测点，编号从 1 开始。一个目标可拆为多拍，每拍每手一行。`raw`、`adapter`、`safe`、`sent` 分别表示解码、适配、安全计算和实际发布的目标。查看 `eef_published`、`gripper_published`、`partial_publish` 确认哪些通道发出。缺失或未发的通道留空。
5. 根据 `observation` 和 `next_read` 查 `endpoints.csv` 与 `body.csv` 中的 `index`。`before_tick` 为空表示采集锚点。`control.observation` 在发布前读取，下一条记录按单调时钟关联。若源时间减控制日志时间不大于 0，不能把它当作该指令的响应。最后一拍没有后继读数时留空。

`dry_run` 的控制拍标记 `shadow=true`，用于验证模拟推进，关节反馈表中的末拍前实测值留空。真实模式成功发布也无法证明已到位。缺少力传感器或物体位姿时，不应从指间高度推断瓶底高度或接触状态。

## 文件清单

| `module-io/` 内的文件 | 用途 |
| --- | --- |
| `rollout-io.html` | 离线逐拍查询页，内嵌缩略图和压缩数据，需要支持 `DecompressionStream` 的浏览器 |
| `rollout-debug.jpg` | 调试长图，每 75 轮分页，后续文件带页码。渲染依赖 Pillow 与 Noto Sans CJK 的 Regular 和 Bold 字体 |
| `rounds-xyz.csv` | 每轮每手一行，发布增量以轮首至最后一次整拍发布计算 |
| `module-io.jsonl` | 每行一轮，包含预测、计划、控制判定、原始报文和关联读数 |
| `calibration.json` | 会话设置、几何换算约定、汇总和问题清单 |
| `rollout-io-data.zip` | 汇总文件、按实际记录生成的 CSV 分表、匹配的模型 NPZ、`session-sanitized.jsonl` 和本说明 |

`state.csv`、`predictions.csv`、`controls.csv`、`endpoints.csv` 和 `body.csv` 位于 ZIP 内。只有相应记录可用时才有对应分表。`session-sanitized.jsonl` 移除服务地址并缩短检查点路径。任务、标定、图像及张量仍可能包含敏感数据，分享前应逐项复核。

## 坐标与单位

- B 为 `Link_Zero_Point`，T 为标定桌面。桌面轴依次向桌内、向左、向上。`T_base_from_table` 的平移单位是米。W 为腕，E 为全闭参考 $E^*$，D 为随开度修正的指间中心。使用 `session_start` 的 `dynamic_e` 和 `gripper_reference` 判断该会话的参考点。
- 模型 20D 先左后右，每手用米制位置、列优先 `rot6d` 和绝对开度。动作是相对于本轮起点的累计局部位姿增量。`anchor_delta` 以轮首为参考，`step_delta` 以上一个预测点为参考。
- 展开位姿的顺序为 XYZ 毫米、RPY 度、四元数 xyzw。增量为位移毫米和旋转向量度。`local` 在起点坐标系表达，B 或 T 使用对应的固定坐标轴。
- 关节正解、开度、动态指间点和坐标变换按归档配置及当前工作站硬件规格复算。图像核对还依赖原图、模型输入和相机配置。若与原会话不符，先检查代码版本、标定和 `issues`。

## 生成失败时

基础索引先写入。无采集帧时只保留基础报告。详细复盘失败时检查 `index.json` 的 `issues` 和终端日志。索引写入失败时先检查磁盘空间和权限，再从本地原件重建。重复生成时以当前 `module_io.files` 为准，旧的同名目录可能含有上一轮的派生文件。

使用仓库的工作站环境做离线回归。

```bash
bash scripts/run_tests.sh tests/robot_ops/verification/test_rollout_debug.py
```
