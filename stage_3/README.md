# Stage 3：20 维局部相对 $SE(3)$ 动作对齐、方案 A 块锚定抗漂移与跨底座不变性验证

本阶段彻底消除 **训练侧 Lighthouse 基站世界系 $W$** 与 **真机 AutoLife 310 底座系 $B$** 的外部参考系差异：模型不预测世界/底座绝对坐标，只预测规范指尖系 $E^*$ 下的 **20 维局部相对增量**（左右各 9D 列优先 6D 旋转 + 1D 绝对夹爪开合度 $g \in [0, 1]$），并完整打通 **导出器 (`pika_to_lerobot_pi05.py`) ↔ Stage 3 (`stage_3.action_delta`) ↔ Stage 5 真机安全接口 (`stage_5/safety_interface.py`)** 三方方案 A 契约。

- **独立只读审计状态**：已通过 `gpt-6.3-astra (ultra)` 三轮只读终审 **`PASS`**（0 项 P1/P2 残留，全部自动化测试通过，RRD/SVG/JSON 均独立复现一致）。

---

## 模块地图（代码与门面结构）

下游 `stage_4`、`e2e` 与外部脚本统一通过门面模块 `stage_3.action_delta` 访问全部公共符号与 CLI；底层按「几何编码 / 往返与不变性验证 / 数据集与跨契约核验 / 可视化」拆分为 4 个纯库子模块 + 1 个轻量 CLI 门面：

| 模块 | 职责 |
| :--- | :--- |
| [`encoding.py`](encoding.py) | 20D 双臂动作几何编解码（`normalize_gripper_01`、9D 列优先 `SE(3)` 互转、20D 打包/拆包、单步/块锚定编码、方案 A 逆分解与 AutoLife 手腕推理还原） |
| [`roundtrip_checks.py`](roundtrip_checks.py) | 原始轨迹按头摄 30Hz 对齐加载、门禁 1–2（无噪声闭环往返与加噪 Gram-Schmidt 抗漂移验证）、门禁 3（6 种任意底座姿态参考系不变性验证） |
| [`dataset_checks.py`](dataset_checks.py) | LeRobot v3.0 Parquet 加载、门禁 4（双清单元数据、chunk 统计量独立重算、双臂 $SE(3)$ 几何闭合、`pika_to_lerobot_pi05.py` 与 `stage_5/safety_interface.py` 跨代码契约核验）及总控 `verify_stage_3_action_alignment` |
| [`viz.py`](viz.py) | 同步头摄 AV1 视频帧解码、Stage 3 Rerun 3D 回放台（`generate_stage_3_rerun`）与双联量化证明 SVG 图（`generate_stage_3_proof_svg`） |
| [`action_delta.py`](action_delta.py) | Stage 3 命令行入口 `main()` 与全部公共函数/常量的向后兼容门面重导出 |

---

## 产物、测试与常用命令

| 文件 / 目录 | 作用 | 常用查看 / 运行命令 |
| :--- | :--- | :--- |
| [`README.md`](README.md) | 本目录说明文档 | 查阅模块地图、核心验收指标与一键复现命令 |
| [`action_delta.py`](action_delta.py) | Stage 3 门面与 CLI 验证入口 | 全量验收 + 生成 RRD/SVG/JSON：<br>`/home/shawn/miniconda3/envs/lerobot/bin/python stage_3/action_delta.py`<br>显式离线合成自检：<br>`/home/shawn/miniconda3/envs/lerobot/bin/python stage_3/action_delta.py --offline-synthetic --skip-rerun` |
| [`tests/test_action_delta.py`](tests/test_action_delta.py) | Stage 3 自动化单元与负向变异回归测试（覆盖大尺度共线 `rot6d`、双清单字段冲突、夹爪错行、双臂位姿列互换、起始手腕互换、统计量 `NaN`/错长、短轨迹/短视界与缺失路径防御） | `CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 /home/shawn/miniconda3/envs/lerobot/bin/python -m pytest -W ignore stage_3` |
| [`artifacts/stage_3_verify.ipynb`](artifacts/stage_3_verify.ipynb) | **Stage 3 完整验证报告（推荐先看）** | 结论先行、逐行中文注释，含无噪声闭环、50 步加噪漂移对比、6 种底座不变性、双臂 $SE(3)$ 闭合与三方契约对齐表 |
| [`artifacts/stage_3_report.json`](artifacts/stage_3_report.json) | Stage 3 严格 JSON 量化报告（`allow_nan=False`） | 完整记录 749 帧闭环往返、50 步漂移曲线、6 种底座不变性、3 条真实 episode 校验（94,250 条 chunk 样本）及双端代码对齐精度 |
| [`artifacts/stage_3_verify.rrd`](artifacts/stage_3_verify.rrd) | **Stage 3 Rerun 3D 交互式轨迹回放台（183 帧 URDF + 183 帧同步头摄 RGB 视频，0 告警）** | `/home/shawn/miniconda3/envs/lerobot/bin/rerun "/home/shawn/Desktop/pi0.5微调实验记录/stage_3/artifacts/stage_3_verify.rrd"` |
| [`artifacts/images/stage_3_roundtrip_and_invariance.svg`](artifacts/images/stage_3_roundtrip_and_invariance.svg) | 50 步加噪抗漂移对比与 6 种任意底座姿态不变性双联矢量图 | 嵌入于 `artifacts/stage_3_verify.ipynb` |

---

## 核心契约与验收结果速览

1. **方案 A 三方冻结契约（`pika_studio` ↔ Stage 3 ↔ Stage 5）**
   - **20D 动作顺序**：`left_[dx, dy, dz, dr00, dr10, dr20, dr01, dr11, dr21, gripper]` + `right_[...]`（列优先 6D 旋转，绝对夹爪 $g \in [0, 1]$ 永不叠加）；
   - **存储与执行分离**：Parquet 硬盘存 1 步增量 $\Delta T(t \to t+1)$（末帧 $I_4 + g_{L-1}$，LeRobot 尾部 `repeat-last-frame` 补帧天然等价原地保持）；训练读窗与真机执行统一在 $SE(3)$ 上连乘为 `chunk_anchored` $\Delta T(t_0 \to t_0 + k + 1)$；
   - **推理还原链路**：20D 模型输出 → 尺度无关二次 Gram-Schmidt 严格拉回 $SO(3)$ → Stage 2.3 相似变换 $T_{B\leftarrow\text{robot}}^{\text{cmd}} = T_{B\leftarrow\text{robot}}(t_0)\, T_{\text{robot}\leftarrow E^*}\, \Delta T_{E^*}\, T_{\text{robot}\leftarrow E^*}^{-1}$。
2. **五大门禁实测数据**
   - **无噪声 749 帧闭环往返**（门禁 `< 1e-6 m / < 1e-5°`）：位置 **`4.50e-15 m`**，旋转 **`1.09e-13°`**，夹爪 **`0.0`**；方案 A 双射误差 **`1.36e-15 m`**（正向）/ **`1.59e-17 m`**（逆向）；
   - **加噪预测抗漂移**（$\sigma_{\text{pos}}=1.5\text{ mm},\ \sigma_{\text{rot6d}}=0.02,\ \sigma_g=0.02$）：Gram-Schmidt 正交误差 **`5.44e-16`**、行列式偏差 **`4.44e-16`**；50 步终点漂移从单步连乘 **`23.35 mm`（7.87°）** 降至方案 A 块锚定 **`1.35 mm`（1.55°）**（**`17.23×`** 改善）；
   - **跨底座任意 3D 朝向不变性（6 种姿态）**：直接与输入 20D 动作真值及独立起点手腕锚点对比，最大误差 **`1.02e-15 m / 5.39e-15° / 0.0`**；
   - **已导出 20D LeRobot 数据集 & 双端代码对齐**（`bottle_transfer_3camera_1_lerobot_pi05`，`1,885` 帧 / `94,250` 条 chunk 样本）：
     - 双清单元数据校验 `PASS`（0 项冲突）；
     - 统计量独立重算最大偏差 **`3.16e-8`**；
     - 逐帧动作夹爪 vs 下一帧状态夹爪误差 **`0.0`**（含末帧原地保持）；
     - 双臂间 $SE(3)$ 几何闭合 $H_{t+1} = \Delta_L^{-1} H_t \Delta_R$ 最大误差 **`1.00e-7 m / 6.25e-6°`**；
     - `pika_to_lerobot_pi05.py` 连乘误差 **`2.98e-8`**；Stage 5 `CanonicalEStar20DAdapter` 对齐误差 **`1.11e-16 m / 2.43e-14° / 0.0`**；
   - **Rerun 3D URDF + 同步头摄视频回放**：`artifacts/stage_3_verify.rrd`（`183` 帧 URDF + `183` 帧头摄 RGB，`chunk_vs_step = 0.0 µm`），已通过 `rerun rrd verify`。
