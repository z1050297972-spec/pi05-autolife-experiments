# `spatial_calibration`（[`core/spatial_calibration/`](../../core/spatial_calibration/)）

工作站离线三维空间标定模块（位于 `core/spatial_calibration/`；核心 4 个求解与 IO 文件 `pivot_solver.py`、`handeye_axxb.py`、`pose_capture_io.py`、`__init__.py` 为纯 L0 数学算子，仅依赖标准库、`numpy` 与 `se3_math`；命令行入口 `pivot_cli.py` 在 L1 组装 `embodiment_specs` 与 `device_connect`）。

## 模块划分

| 模块 | 层级 | 职责 | 核心导出符号 |
| :--- | :--- | :--- | :--- |
| `pivot_solver.py` | L0 纯算子 | 球窝 3D 定点旋转标定（RANSAC 初值 + $3\times 3$ Schur 补 Huber IRLS + 沿 $-X$ 轴 `tip_to_canonical_setback_m` 回退换算） | `solve_pivot_calibration` |
| `handeye_axxb.py` | L0 纯算子 | Park-Martin $AX=XB$ 手眼旋转配对筛选、SVD 正交投影闭式解、八面体有符号置换枚举与拆分稳定性评估 | `octahedral_signed_permutations`, `solve_park_martin_rotation`, `select_axxb_rotation_pairs`, `evaluate_axxb_residuals`, `solve_axxb_rotation_pairs` |
| `pose_capture_io.py` | L0 纯算子 | 单帧位姿 JSON → $4\times 4$ $SE(3)$、离线位姿序列目录/捕捉 JSON 加载、防参考点错配 Pivot 外参加载与带跳变噪声合成基准 | `load_pose_json_se3`, `load_pose_dir`, `load_pivot_capture_with_metadata`, `load_pivot_capture_json`, `load_calibrated_pivot_translation`, `run_synthetic_pivot_benchmark` |
| `pivot_cli.py` | L1 工作站 CLI | 松灵 Pika `< 1 mm` 3D 球窝定点旋转标定命令行工具（`--self-test` / `--pose-dir` / `--pose-json` / `--live` 委托 `device_connect.pika_ros2_capture`） | `build_arg_parser`, `main` |
| `interactive_cli.py` | L1 工作站 CLI | 离线/实时 3D Pivot 标定、Park-Martin $AX=XB$ 手眼旋转标定与 24 轴置换审计交互终端 | `run_interactive_session`, `run_offline_self_checks`, `main` |

## 常用命令与验证

```bash
python scripts/cli.py core                              # 通过 core 分类聚合菜单启动（或直达 spatial_calibration）
python scripts/cli.py spatial_calibration --self-check  # 等价于直接运行下方单模块脚本
python core/spatial_calibration/pivot_cli.py --self-test
python core/spatial_calibration/interactive_cli.py --self-check
bash scripts/run_tests.sh spatial_calibration
```
