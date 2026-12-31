# 球窝 Pivot 与手眼旋转标定

[文档导航](../README.md) · [spatial_calibration 源码](../../core/spatial_calibration/) · [测试](../../tests/core/spatial_calibration/)

球窝 Pivot 从围绕同一物理接触点的多姿态样本估计平移。Park–Martin 求解器从配对相对旋转估计手眼旋转。两者都运行在工作站。桌面原点和轴向需要单独完成[Pika 桌面标定](../policy/data_pipeline.md#桌面标定与逐帧离桌高度)或[机器人桌面标定](../policy/inference.md#机器人桌面标定)。

## 从离线采样得到报告

将 `LEFT_CAPTURE` 设为左手球窝采样 JSON。下面以尖端接触、目标为指垫包围盒中心为例。采样时须保持同一点接触，实际姿态应覆盖多个旋转方向。

```bash
python core/spatial_calibration/pivot_cli.py --side left --pose-json "$LEFT_CAPTURE" \
  --pivot-point distal_tip --target-reference pad_bbox_center --out-json left.json
```

- `--pose-dir`、`--pose-json`、`--live`、`--self-test` 四选一。除自检外需指定 `--side`。实时采集委托 [device_connect](../embodiment/device_connect.md) 订阅位姿。
- `--pivot-point` 描述实际触点，`--target-reference` 描述导出参考点。默认按两者换算回退量，手动指定 `--setback-mm` 时用毫米。检查报告中的侧别、参考点、状态和残差。
- 右手独立求解并保存为 `right.json`。导出时通过 `--pika-pivot-reports left.json right.json` 成对指定。两份报告均须通过，已有驱动偏移不能再叠加一次。

## 模块划分

| 模块 | 层级 | 职责 | 核心导出符号 |
| :--- | :--- | :--- | :--- |
| `pivot_solver.py` | L0 纯算子 | 球窝 3D 定点旋转标定（RANSAC 初值 + $3\times 3$ Schur 补 Huber IRLS + 沿 $-X$ 轴 `tip_to_canonical_setback_m` 回退换算） | `solve_pivot_calibration` |
| `handeye_axxb.py` | L0 纯算子 | Park-Martin $AX=XB$ 手眼旋转配对筛选、SVD 正交投影闭式解、八面体有符号置换枚举与拆分稳定性评估 | `octahedral_signed_permutations`, `solve_park_martin_rotation`, `select_axxb_rotation_pairs`, `evaluate_axxb_residuals`, `solve_axxb_rotation_pairs` |
| `pose_capture_io.py` | L0 纯算子 | 单帧位姿 JSON → $4\times 4$ $SE(3)$、离线位姿序列目录/捕捉 JSON 加载、防参考点错配 Pivot 外参加载与带跳变噪声合成基准 | `load_pose_json_se3`, `load_pose_dir`, `load_pivot_capture_with_metadata`, `load_pivot_capture_json`, `load_calibrated_pivot_translation`, `run_synthetic_pivot_benchmark` |
| `pivot_cli.py` | L1 工作站 CLI | 松灵 Pika 3D 球窝定点旋转标定命令行工具（`--self-test` / `--pose-dir` / `--pose-json` / `--live` 委托 `device_connect.pika_ros2_capture`） | `build_arg_parser`, `main` |
| `interactive_cli.py` | L1 工作站 CLI | 离线/实时 3D Pivot 标定、Park-Martin $AX=XB$ 手眼旋转标定与 24 轴置换审计交互终端 | `run_interactive_session`, `run_offline_self_checks`, `main` |

## 常用命令与验证

```bash
python scripts/cli.py spatial_calibration --show-nominal
python scripts/cli.py spatial_calibration --self-check
python core/spatial_calibration/pivot_cli.py --self-test
bash scripts/run_tests.sh spatial_calibration
```
