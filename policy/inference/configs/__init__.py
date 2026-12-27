"""Inference hyperparameter configuration files and loader (zero torch/lerobot)."""

# 从 loader 子模块重导出默认配置路径与 CLI 注入辅助函数。
from .loader import (
    DEFAULT_ROBOT_CONFIG_PATH,  # 机器人端默认超参配置文件路径
    DEFAULT_WORKSTATION_CONFIG_PATH,  # 工作站服务端默认超参配置文件路径
    apply_config_defaults_to_parser,  # 将配置文件键值注入 argparse 默认值
    extract_config_path_from_argv,  # 从命令行参数预扫描 --config 路径
    load_flat_config,  # 加载、扁平化并严格校验超参配置文件
)

# 显式声明 configs 子包对外导出的公共符号。
__all__ = [
    "DEFAULT_ROBOT_CONFIG_PATH",  # 导出机器人默认配置路径
    "DEFAULT_WORKSTATION_CONFIG_PATH",  # 导出工作站默认配置路径
    "apply_config_defaults_to_parser",  # 导出 parser 默认值注入函数
    "extract_config_path_from_argv",  # 导出 --config 路径提取函数
    "load_flat_config",  # 导出扁平配置加载校验函数
]
