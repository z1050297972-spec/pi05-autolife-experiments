"""项目回归测试。"""

from pathlib import Path


def pytest_configure(config):
    """在 pytest 解析完选项后，只将模块名位置参数映射到测试目录。"""
    for i, arg in enumerate(config.args):
        module = arg.removesuffix("/")
        if module.isidentifier() and (Path("tests") / module).is_dir():
            config.args[i] = f"tests/{module}"
