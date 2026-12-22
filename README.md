# π0.5 微调实验记录（Pika UMI+Ego → AutoLife 310）

本目录用于记录「松灵 Pika 采集数据 → π0.5 微调格式 → AutoLife 310 真机推理」分阶段验证与工具脚本。

## 目录结构导览

| 文件 / 目录 | 说明 | 用途 |
| :--- | :--- | :--- |
| [`README.md`](README.md) | 本说明文档 | 整个实验记录根目录的总索引 |
| [`数据处理方法.md`](数据处理方法.md) | Stage 1–5 分阶段推进方案与验收标准 | 锁定全局坐标系约定（`E*`、列优先 `6D`、`[0,1]` 夹爪）与各阶段门禁 |
| [`record.ipynb`](record.ipynb) | 前期调研与架构笔记 | 记录 AutoLife S2 实机话题、URDF 零点关系与坐标变换推导 |
| [`autolife_s2_urdf/`](autolife_s2_urdf/) | AutoLife S2（`robot_v2_2`）URDF 模型与网格 | Stage 1–5 共用的 Rerun 3D 可视化验证台模型 |
| [`stage_1/`](stage_1/) | **Stage 1 全部成果目录**（见 [`stage_1/README.md`](stage_1/README.md)） | 原始数据体检、手眼外参校验、代码口径核查与独立对齐过滤工具 |
| [`stage_2/`](stage_2/) | **Stage 2 成果目录**（见 [`stage_2/README.md`](stage_2/README.md)） | 子进度 2.1（已完成：末端三轴朝向统一）→ 2.2（刚体偏移）→ 2.3（中立指尖闭环） |

> 后续进入 Stage 3–5 时，将按同样方式依次新建 `stage_3/`、`stage_4/`、`stage_5/` 目录并配套各自的 `README.md`，保持根目录清爽不杂乱。
