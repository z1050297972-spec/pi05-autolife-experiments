# `studio` —— π0.5 AutoLife Studio

参考 **Claude Code Desktop (Warm Light v2)** 风格构建的本地控制台与 Tauri v2 桌面端，实现位于 `studio/`，与全仓其余 16 个顶层算子/业务包保持**双向零导入耦合**，亦不进入 `scripts/sync_to_310.sh` 机载同步白名单，统一通过文件系统只读扫描根目录 `config/` 下的五份受管 YAML 配置与 `artifacts/` 产物。

## 架构

- **后端 (`studio/backend/`)**：基于 `aiohttp` + `PyYAML`，监听 `127.0.0.1:8765`。实时读取双卡 RTX 3090 显存/温度、训练日志曲线与 PID、`/home/shawn/pika_datasets` 清单、`Stage 1–5` 证明图与 JSON 报告、`artifacts/rollouts/` 留存帧，并通过白名单 `JobManager` + SSE 流式运行本地安全命令（高风险真机/同步/GPU 训练操作强制二次安全确认）。
- **前端 (`studio/frontend/`)**：React 19 + TypeScript + Vite，提供 5 大工作台视图（数据与对齐 / 标定与对账 / 方案 A 微调 / 门禁与仿真 / 双端推理部署）与右侧三标签契约检查器。
- **桌面壳 (`studio/src-tauri/`)**：Tauri v2 原生桌面端，启动时自动拉起并在退出时回收本地 Python `aiohttp` 后端。

## 启动与测试

```bash
# 1. 启动本地 Web 控制台（浏览器访问 http://127.0.0.1:8765）
bash studio/run_studio.sh

# 2. 构建 Tauri v2 原生桌面二进制
bash studio/run_studio.sh --tauri-build

# 3. 运行后端单元测试
PYTHONPATH=. bash scripts/run_tests.sh studio
```
