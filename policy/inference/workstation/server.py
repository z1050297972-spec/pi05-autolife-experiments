"""工作站端 RTX 3090 π0.5 HTTP 推理服务端（协议 C2）—— 薄 CLI 入口与核心符号重导出。

启动命令::

    python policy/inference/workstation/server.py --config config/workstation_pi05.yaml --token ...
"""

from __future__ import annotations  # 延迟求值类型注解以兼容前向引用与联合类型语法

import os  # 引入 os 模块读取环境变量并设置离线标志

os.environ["HF_HUB_OFFLINE"] = "1"  # 在导入任何 HF/LeRobot 依赖前强制启用 Hub 离线模式
os.environ["TRANSFORMERS_OFFLINE"] = "1"  # 强制启用 Transformers 离线模式防止启动时联网

import argparse  # 引入 argparse 构建服务端命令行参数解析器
import logging  # 引入 logging 配置全局日志格式与级别
from pathlib import Path  # 引入 Path 处理脚本路径与配置文件路径
import secrets  # 引入 secrets 生成密码学安全的临时会话令牌
import sys  # 引入 sys 读取 argv 与修正脚本直接运行时的 sys.path

from aiohttp import web  # 引入 aiohttp Web 运行器启动 HTTP 服务

if __package__ in (None, ""):  # 以脚本直接运行时，将实验根目录及分类目录加入导入路径
    _root = next(
        (
            p
            for p in Path(__file__).resolve().parents
            if (p / "pyproject.toml").is_file() or (p / "config" / "virtual_camera.yaml").is_file()
        ),
        Path(__file__).resolve().parents[3],
    )
    for _sub in ("robot_ops", "policy", "embodiment", "core", ""):
        _cand = _root / _sub if _sub else _root
        if _cand.is_dir() and str(_cand) not in sys.path:
            sys.path.insert(0, str(_cand))

from inference.configs.loader import apply_config_defaults_to_parser  # 导入 YAML/JSON 配置默认值注入辅助函数
from inference.shared.frame_header import (  # 导入共享协议常量与语义白名单
    CONTENT_TYPE_INFER,  # 推理响应内容类型字符串
    DEFAULT_TOKEN_ENV,  # 默认 Bearer 令牌环境变量名
    PROTOCOL_VERSION,  # 当前 C2 通信协议版本号
    VALID_ACTION_SEMANTICS,  # 支持的动作空间语义合法值集合
)
from inference.workstation.checkpoint_validator import (  # 导入默认权重路径与相机映射解析函数
    DEFAULT_PI05_BASE_CHECKPOINT,  # 默认本地 pi05_base 快照目录
    parse_camera_key_map,  # 将逗号分隔字符串解析为相机特征键映射字典
)
from inference.workstation.http_app import InferenceServerApp  # 导入 aiohttp 服务端应用封装类
from inference.workstation.mock_engine import EngineOutput, InferenceEngine, MockPI05Engine  # 导入引擎协议、输出类与模拟引擎
from inference.workstation.pi05_engine import PI05InferenceEngine  # 导入真机 GPU π0.5 推理引擎
from se3_math import as_strict_bool

__all__ = [  # 显式声明对外重导出的公共符号列表以保持向后兼容
    "DEFAULT_PI05_BASE_CHECKPOINT",  # 默认基座快照路径
    "DEFAULT_TOKEN_ENV",  # 默认鉴权令牌环境变量名
    "EngineOutput",  # 推理输出数据类
    "InferenceEngine",  # 推理引擎协议接口
    "InferenceServerApp",  # aiohttp 服务端封装类
    "MockPI05Engine",  # 纯 CPU 模拟引擎
    "PI05InferenceEngine",  # 真机 GPU π0.5 推理引擎
    "build_arg_parser",  # CLI 参数解析器工厂函数
    "main",  # CLI 主入口函数
    "parse_server_args",  # 叠加配置文件默认值的参数解析函数
]

_LOGGER = logging.getLogger("inference.server")  # 获取推理服务端统一命名日志器


def build_arg_parser() -> argparse.ArgumentParser:  # 声明服务端全部 CLI 参数及默认值
    """构建工作站端 CLI 参数解析器（支持 ``--config`` YAML 注入默认值，CLI 参数优先）。"""
    parser = argparse.ArgumentParser(  # 创建带用途描述的参数解析器实例
        description="AutoLife 310 <-> Workstation pi0.5 offline GPU inference server (aiohttp)."  # CLI 帮助信息摘要
    )
    parser.add_argument(  # 注册配置文件路径选项
        "--config",  # YAML/JSON 超参配置文件参数名
        default=None,  # 默认不加载外部配置文件
        help="Path to workstation hyperparameter YAML/JSON (e.g. config/workstation_pi05.yaml); CLI flags override config values",  # 说明 CLI 参数会覆盖配置默认值
    )
    parser.add_argument(  # 注册监听地址选项
        "--host",  # 绑定主机 IP 参数名
        default="127.0.0.1",  # 默认仅监听本地回环地址以便搭配 ssh -R 隧道
        help="Bind host: '0.0.0.0' for same Wi-Fi LAN or '127.0.0.1' for ssh -R tunnel (default: 127.0.0.1)",  # 提示局域网与隧道两种绑定方式
    )
    parser.add_argument("--port", type=int, default=8080, help="Bind port (default: 8080)")  # 注册监听端口选项，默认 8080
    parser.add_argument(  # 注册 Bearer 鉴权令牌选项
        "--token",  # 令牌参数名
        default=os.environ.get(DEFAULT_TOKEN_ENV, ""),  # 默认回退读取环境变量中的令牌
        help=f"Required Bearer token (or set env {DEFAULT_TOKEN_ENV})",  # 说明必须提供令牌或设置对应环境变量
    )
    parser.add_argument(  # 注册临时令牌生成开关
        "--generate-ephemeral-token",  # 开关参数名
        action="store_true",  # 指定即置为 True
        help="Generate and print a random session Bearer token if --token is omitted",  # 开发测试时自动生成随机令牌并打印
    )
    parser.add_argument(  # 注册本地模型权重目录选项
        "--checkpoint",  # 权重目录参数名
        default=DEFAULT_PI05_BASE_CHECKPOINT,  # 默认使用本地缓存的 lerobot/pi05_base 快照
        help="Local checkpoint directory (default: cached lerobot/pi05_base snapshot)",  # 提示应传入本地离线路径
    )
    parser.add_argument("--model-id", default=None, help="Override reported model_id")  # 注册可选上报模型名覆盖参数
    parser.add_argument(  # 注册计算设备选项
        "--device",  # PyTorch 设备参数名
        default="cuda:0",  # 默认绑定第 0 张 GPU
        help="PyTorch device, e.g. 'cuda:0' or 'cuda:1' for dual-GPU A/B testing",  # 支持指定不同 GPU 进行双卡 A/B 对比
    )
    parser.add_argument(  # 注册推理精度选项
        "--dtype",  # 精度参数名
        choices=("bfloat16", "float32"),  # 仅允许 bfloat16 与 float32
        default="bfloat16",  # 默认使用 bfloat16 提速并省显存
        help="Model precision (default: bfloat16; overrides pi05_base float32)",  # 说明会覆盖基座配置中的 float32
    )
    parser.add_argument(  # 注册流匹配去噪步数选项
        "--num-inference-steps",  # 去噪步数参数名
        type=int,  # 解析为整数
        default=10,  # 默认 10 步去噪
        help="Flow-matching denoising steps (default: 10)",  # 参数用途说明
    )
    parser.add_argument(  # 注册动作语义覆盖选项
        "--action-semantics",  # 动作语义参数名
        choices=VALID_ACTION_SEMANTICS,  # 约束在协议允许的白名单内
        default=None,  # 默认自动根据标定状态与动作维度推断
        help="Override action_semantics reported to client (auto-detected by default)",  # 参数用途说明
    )
    parser.add_argument(
        "--rtc", dest="rtc_enabled", action=argparse.BooleanOptionalAction, default=False,
        help="Enable LeRobot RTC prefix guidance for calibrated canonical 20D checkpoints",
    )
    parser.add_argument(  # 注册相机特征键映射覆盖选项
        "--camera-key-map",  # 参数名
        default=None,  # 默认由引擎自动解析相机键
        help="Optional comma-separated map e.g. head=observation.images.base_0_rgb,...",  # 说明逗号分隔键值对格式
    )
    parser.add_argument(  # 注册 GPU 忙时最大等待时长选项
        "--max-wait-ms",  # 参数名
        type=float,  # 解析为浮点数（单位 ms）
        default=0.0,  # 默认 0 ms 表示 fail-fast 立即返回 429
        help="Max ms to wait when GPU is busy before returning 429 (default: 0 = fail-fast)",  # 说明背压等待阈值语义
    )
    parser.add_argument(  # 注册纯 CPU 模拟引擎开关
        "--mock-model",  # 参数名
        action="store_true",  # 指定即启用 MockPI05Engine
        help="Run lightweight CPU mock engine without loading GPU weights",  # 说明不加载任何 GPU 权重
    )
    parser.add_argument("--mock-chunk-size", type=int, default=50)  # 模拟引擎返回的动作块步数（默认 50）
    parser.add_argument("--mock-action-dim", type=int, default=32)  # 模拟引擎返回的动作维度（默认 32）
    parser.add_argument("--mock-latency-ms", type=float, default=2.0)  # 模拟引擎人工延迟，单位 ms（默认 2.0）
    parser.add_argument("--log-level", default="INFO", choices=("DEBUG", "INFO", "WARNING", "ERROR"))  # 全局日志等级白名单（默认 INFO）
    parser.add_argument("--save-model-io", action=argparse.BooleanOptionalAction, default=False,
                        help="Record decoded RGB, preprocessed inputs and policy outputs on the workstation")
    parser.add_argument("--model-log-dir", default=str(Path(__file__).resolve().parents[3] / "artifacts" / "rollouts"))
    return parser  # 返回组装完成的参数解析器


def parse_server_args(argv: list[str] | None = None) -> tuple[argparse.Namespace, Path | None]:  # 合并配置文件默认值与命令行参数
    """解析服务端 CLI 参数：先注入 ``--config`` 超参默认值，再解析命令行。"""
    raw_argv = list(sys.argv[1:] if argv is None else argv)  # 复制原始参数列表，缺省取进程命令行参数
    parser = build_arg_parser()  # 构建全新 CLI 参数解析器
    cfg_path = apply_config_defaults_to_parser(  # 预读 --config 文件并将对应分段注入解析器默认值
        parser,  # 目标参数解析器
        raw_argv,  # 原始 CLI 参数列表（用于定位 --config 路径）
        section_keys=frozenset({"server", "model"}),  # 仅导入 YAML 中 server 与 model 两节字段
        kv_map_keys=frozenset({"camera_key_map"}),  # 将 dict 型 camera_key_map 转为 CLI 兼容的逗号分隔串
    )
    args = parser.parse_args(raw_argv)
    if not isinstance(args.rtc_enabled, bool):
        raise ValueError("rtc_enabled must be a boolean")
    as_strict_bool(args.save_model_io, "save_model_io")
    return args, cfg_path


def main(argv: list[str] | None = None) -> None:  # 解析参数、校验令牌、构建引擎并阻塞运行 HTTP 服务
    """CLI 主入口：解析参数、初始化引擎并启动 aiohttp 推理服务。"""
    args, cfg_path = parse_server_args(argv)  # 解析配置与命令行参数
    logging.basicConfig(  # 初始化标准日志输出格式与等级
        level=getattr(logging, args.log_level),  # 按白名单字符串映射 logging 常量级别
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",  # 统一日志前缀含时间、级别与模块名
    )
    if cfg_path is not None:  # 若加载了外部配置文件则记录来源路径便于复现
        _LOGGER.info("Loaded workstation inference hyperparameters from %s", cfg_path)  # 打印实际读取的配置文件路径

    token = args.token.strip()  # 去除令牌首尾空白字符
    if not token:  # 未提供有效令牌时根据开关决定生成临时令牌或拒绝启动
        if args.generate_ephemeral_token:  # 开发联调模式允许现场生成一次性令牌
            token = secrets.token_urlsafe(24)  # 生成约 192 位熵的 URL 安全随机令牌
            _LOGGER.warning("Generated ephemeral Bearer token: %s", token)  # 以 WARNING 级别回显供客户端配置
        else:  # 默认拒绝无鉴权启动以防共享 Wi-Fi 下被未授权调用
            raise SystemExit(  # 非零退出并给出清晰修复提示
                f"ERROR: Bearer token is required (--token or {DEFAULT_TOKEN_ENV}) "  # 提示可通过 --token 或环境变量传入
                "to protect the inference endpoint on shared Wi-Fi. "  # 说明鉴权安全原因
                "Pass --generate-ephemeral-token for a one-off dev token."  # 提示开发模式可用参数
            )

    if not (1 <= args.num_inference_steps <= 100):  # 在实例化引擎前提前校验去噪步数范围
        raise SystemExit(f"ERROR: --num-inference-steps must be in [1, 100], got {args.num_inference_steps}")  # 越界立即退出

    if args.mock_model:  # 模拟模式：构建纯 CPU MockPI05Engine
        if args.rtc_enabled:
            raise SystemExit("ERROR: --rtc requires a real PI05 checkpoint and cannot be used with --mock-model")
        engine: InferenceEngine = MockPI05Engine(  # 按 CLI 参数初始化确定性模拟引擎
            model_id=args.model_id or "mock/pi05_base",  # 缺省使用 mock/pi05_base 标识
            chunk_size=args.mock_chunk_size,  # 设定模拟动作块步数
            action_dim=args.mock_action_dim,  # 设定模拟动作维度
            action_semantics=args.action_semantics or "base_uncalibrated_test",  # 未指定语义时默认未标定测试
            latency_ms=args.mock_latency_ms,  # 设定模拟推理延迟（ms）
            num_inference_steps=args.num_inference_steps,  # 同步上报配置的去噪步数
        )
    else:  # 真机模式：加载本地离线 GPU π0.5 推理引擎
        camera_map = parse_camera_key_map(args.camera_key_map)  # 解析可选的逗号分隔相机特征键映射
        engine = PI05InferenceEngine(  # 按配置初始化 GPU 引擎并执行权重严格校验加载
            checkpoint=args.checkpoint,  # 本地权重目录路径
            model_id=args.model_id,  # 可选模型 ID 覆盖
            device=args.device,  # 目标 CUDA/CPU 设备
            dtype=args.dtype,  # 推理数值精度
            num_inference_steps=args.num_inference_steps,  # 流匹配去噪步数
            action_semantics=args.action_semantics,  # 可选动作语义覆盖
            camera_key_map=camera_map or None,  # 空映射转为 None 以启用自动检测
            rtc_enabled=args.rtc_enabled,
            model_log_dir=args.model_log_dir if args.save_model_io else None,
        )

    server = InferenceServerApp(engine, token=token, max_wait_ms=args.max_wait_ms)  # 封装引擎、鉴权令牌与背压等待阈值
    app = server.build_app()  # 构建挂载路由与生命周期钩子的 aiohttp 应用
    _LOGGER.info(  # 打印服务监听地址与协议元信息
        "Starting pi0.5 inference server on http://%s:%d (protocol=%s, content_type=%s)",  # 启动摘要日志模板
        args.host, args.port, PROTOCOL_VERSION, CONTENT_TYPE_INFER,  # 主机、端口、协议版本与内容类型
    )
    web.run_app(app, host=args.host, port=args.port, access_log=None)  # 启动事件循环并关闭逐请求 access_log 以降低热路径噪音


if __name__ == "__main__":  # 仅在作为主脚本执行时启动 CLI 服务
    main()  # 调用主入口函数
