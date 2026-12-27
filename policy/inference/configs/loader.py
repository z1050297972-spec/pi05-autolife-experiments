"""Zero-ML YAML/JSON hyperparameter loader for workstation server & AutoLife 310 client.

Precedence rule (strict):
    Explicit CLI flags  >  --config YAML/JSON file  >  argparse code defaults

Any unknown key in the YAML/JSON file raises ``ValueError`` fail-fast so typos
(e.g. ``k_exe`` instead of ``k_exec``) can never be silently ignored on a live robot.
"""

from __future__ import annotations  # 延迟求值类型注解以兼容前向引用

import argparse  # 命令行参数解析器类型与操作定义
import json  # 标准库 JSON 解析模块
from pathlib import Path  # 跨平台路径处理类
from typing import Any, Mapping, Sequence  # 泛型与只读容器类型标注

import numpy as np

from embodiment_specs import DEFAULT_BASE_LINK
from policy_contract import TABLE_AXES
from se3_math import as_finite_vec, make_validated_se3, rot6d_col_major_to_rotmat, validate_se3

CONFIGS_DIR = (
    next(
        (
            p
            for p in Path(__file__).resolve().parents
            if (p / "pyproject.toml").is_file() or (p / "config" / "virtual_camera.yaml").is_file()
        ),
        Path(__file__).resolve().parents[3],
    )
    / "config"
)  # 仓库根 config/ 目录绝对路径
DEFAULT_WORKSTATION_CONFIG_PATH = CONFIGS_DIR / "workstation_pi05.yaml"  # 工作站推理服务默认 YAML
DEFAULT_ROBOT_CONFIG_PATH = CONFIGS_DIR / "robot_autolife_umi_ego.yaml"  # 机器人端滚动客户端默认 YAML


# 按文件扩展名读取原始 YAML 或 JSON 顶层映射对象。
def load_config_mapping(path: Path, *, allow_empty: bool = False) -> dict[str, Any]:
    if not path.is_file():  # 配置文件不存在或不是普通文件时立即失败
        raise FileNotFoundError(f"Inference config file does not exist: {path}")  # 抛出文件缺失异常
    text = path.read_text(encoding="utf-8")  # 按 UTF-8 读取配置全文
    suffix = path.suffix.lower()  # 统一小写扩展名以便匹配格式
    if suffix == ".json":  # JSON 格式直接用标准库解析
        data = json.loads(text)  # 解析 JSON 文本为 Python 对象
    elif suffix in (".yaml", ".yml"):  # YAML 格式按需延迟导入 PyYAML
        try:  # 捕获未安装 PyYAML 的环境缺包错误
            # 按需导入 PyYAML 库解析 YAML 文本
            import yaml  # type: ignore[import-untyped]
        except ImportError as exc:  # 缺失 PyYAML 时给出可操作提示
            raise RuntimeError(  # 抛出运行时依赖缺失错误
                f"PyYAML is required to load {path.name}; install PyYAML or use a .json config file."  # 提示安装 PyYAML 或改用 JSON
            ) from exc  # 保留原始导入异常上下文
        data = yaml.safe_load(text)  # 使用安全加载器解析 YAML，禁止任意对象反序列化
    else:  # 拒绝不支持的配置文件后缀
        raise ValueError(f"Unsupported config extension {suffix!r}; expected .yaml, .yml, or .json")  # 报出非法扩展名
    if data is None and allow_empty:
        return {}  # 返回空字典
    if not isinstance(data, Mapping):  # 顶层节点必须为键值映射（对象/字典）
        raise ValueError(f"Config root in {path} must be a mapping/object, got {type(data).__name__}")  # 报告根节点类型错误
    return dict(data)  # 复制为可变普通 dict 返回


def load_robot_table_calibration(path: str | Path) -> np.ndarray:
    """机器人端独立测量，矩阵方向为 Link_Zero_Point ← 桌面。"""
    record = load_config_mapping(Path(path).expanduser())
    if (record.get("schema") != "autolife_table_v1" or record.get("base_link") != DEFAULT_BASE_LINK
            or record.get("axes") != list(TABLE_AXES) or record.get("translation_unit") != "m"
            or "T_world_from_table" in record or record.get("status", "PASS") != "PASS"):
        raise ValueError(f"Expected a robot table calibration in meters relative to {DEFAULT_BASE_LINK}: {path}")
    points = ("origin_m", "x_point_m", "y_point_m")
    if "T_base_from_table" in record:
        if any(k in record for k in points):
            raise ValueError("Specify either T_base_from_table or the three measured points.")
        pose = validate_se3(record["T_base_from_table"])
    else:
        origin, x, y = (as_finite_vec(record.get(k), 3, k) for k in points)
        rotation = rot6d_col_major_to_rotmat(np.concatenate((x - origin, y - origin)))
        pose = make_validated_se3(rotation, origin)
    if pose[2, 2] <= 0.0:
        raise ValueError("Table +Z must point up. Check the +X and +Y directions.")
    return pose


# 扁平化顶层组织性分组（如 model、rollout、safety）并拒绝重复键和非法嵌套。
def _flatten_config(
    raw: Mapping[str, Any],  # 从文件解析出的原始映射
    *,  # 强制后续参数按关键字传递
    section_keys: frozenset[str],  # 允许展开一层嵌套的分组键名集合
    preserve_dict_keys: frozenset[str] = frozenset(),  # 允许保持 dict 形态的特殊键名集合
) -> dict[str, Any]:  # 返回扁平化后的单层参数字典
    """Flatten top-level organizational sections (e.g. ``model``, ``rollout``, ``safety``)."""
    flat: dict[str, Any] = {}  # 存放展开后的顶层参数键
    for k, v in raw.items():  # 遍历原始配置顶层条目
        if not isinstance(k, str):  # YAML 允许非字符串键（如布尔/整数），此处严格拒绝
            raise ValueError(f"Config keys must be strings, got {k!r}")  # 报告非法键类型
        if k in section_keys and isinstance(v, Mapping):  # 命中分组键且值为映射时展开子键
            for sk, sv in v.items():  # 遍历分组内的所有子参数
                if not isinstance(sk, str):  # 分组内键同样必须为字符串
                    raise ValueError(f"Config key inside section {k!r} must be string, got {sk!r}")  # 报告分组内非法键
                if sk in flat:  # 跨分组或与顶层同名冲突时 fail-fast
                    raise ValueError(f"Duplicate config key {sk!r} across sections")  # 报告重复参数键
                flat[sk] = sv  # 写入扁平字典
        else:  # 非分组键或分组值不是映射时按普通参数处理
            if k in flat:  # 防止与前面分组展开出的同名键冲突
                raise ValueError(f"Duplicate config key {k!r}")  # 报告重复参数键
            if isinstance(v, Mapping) and k not in preserve_dict_keys:  # 禁止未声明的任意嵌套字典
                raise ValueError(  # 抛出意外嵌套映射错误
                    # 提示仅允许标量、列表或声明过的分组键
                    f"Unexpected nested mapping for key {k!r}; expected a scalar/list or one of sections {sorted(section_keys)}"
                )  # 结束异常构造
            flat[k] = v  # 保留参数值到扁平字典
    return flat  # 返回校验通过的扁平配置


# 将 YAML/JSON 列表或映射值转换为 argparse 期望的逗号分隔字符串。
def _coerce_value_for_parser(
    key: str,  # 当前参数名
    val: Any,  # 配置文件中的原始参数值
    *,  # 强制后续集合参数按关键字传递
    csv_list_keys: frozenset[str],  # 需将列表拼接为 CSV 字符串的键集合
    kv_map_keys: frozenset[str],  # 需将映射拼接为 k=v CSV 的键集合
) -> Any:  # 返回转换后可直接传给 set_defaults 的值
    if val is None:  # 显式 null 保持为 None
        return None  # 原样返回 None
    if key in csv_list_keys and isinstance(val, (list, tuple)):  # 列表型 CLI 参数转为逗号分隔串
        return ",".join(str(x) for x in val)  # 逐元素转字符串并用逗号连接
    if key in kv_map_keys and isinstance(val, Mapping):  # 键值映射型参数转为 k=v 串
        return ",".join(f"{k}={v}" for k, v in val.items())  # 按 k=v 格式用逗号连接
    return val  # 其余标量或已格式化值直接透传


# 加载配置文件，执行展开、白名单键检查与 parser 格式转换。
def load_flat_config(
    config_path: str | Path,  # 配置文件路径（字符串或 Path）
    *,  # 强制配置规范参数按关键字传递
    allowed_keys: set[str] | frozenset[str],  # 允许的参数键白名单（防拼写错误静默失效）
    section_keys: frozenset[str] = frozenset(),  # 允许展开的顶层分组名
    csv_list_keys: frozenset[str] = frozenset(),  # 列表转 CSV 的参数名集合
    kv_map_keys: frozenset[str] = frozenset(),  # 字典转 k=v 列表的参数名集合
) -> dict[str, Any]:  # 返回可直接注入 CLI 解析器的参数字典
    """Load, flatten, validate, and coerce an inference hyperparameter file."""
    path = Path(config_path).expanduser().resolve()  # 展开 ~ 并规范化为绝对路径
    raw = load_config_mapping(path, allow_empty=True)  # 读取并解析原始顶层映射
    flat = _flatten_config(  # 展平分组并检查键冲突/非法嵌套
        raw,  # 原始映射对象
        section_keys=section_keys,  # 传入合法分组名
        preserve_dict_keys=kv_map_keys,  # 保留待转换为 k=v 的字典键不被误拒
    )  # 完成扁平化
    unknown = sorted(k for k in flat if k not in allowed_keys)  # 收集所有不在白名单里的未知键
    if unknown:  # 发现拼写错误或过期键立即报错
        raise ValueError(  # 抛出未知超参异常
            f"Unknown hyperparameter key(s) in {path.name}: {unknown}. "  # 列出文件名和未知键
            f"Allowed keys: {sorted(allowed_keys)}"  # 附带完整合法键列表便于排错
        )  # 结束异常构造
    out: dict[str, Any] = {}  # 初始化转换后的输出字典
    for k, v in flat.items():  # 遍历全部已校验的扁平参数
        coerced = _coerce_value_for_parser(  # 按参数类型规范化取值格式
            k, v, csv_list_keys=csv_list_keys, kv_map_keys=kv_map_keys  # 传入键、值与转换集合
        )  # 完成单项转换
        out[k] = coerced  # 存入输出字典
    return out  # 返回合法且格式化的超参字典


# 在 argparse 解析（含 --help）前预扫描 argv 中的 --config 参数路径。
def extract_config_path_from_argv(argv: Sequence[str] | None) -> str | None:
    """Pre-scan ``argv`` for ``--config <path>`` or ``--config=<path>`` without triggering --help."""
    if not argv:  # 空参数序列时直接返回未指定
        return None  # 无配置文件路径
    items = list(argv)  # 拷贝为列表以支持索引访问
    for idx, tok in enumerate(items):  # 顺序扫描所有命令行 token
        if tok == "--config" and idx + 1 < len(items):  # 匹配分离形式 --config <path>
            return items[idx + 1]  # 返回紧随其后的路径参数
        if tok.startswith("--config="):  # 匹配等号形式 --config=<path>
            return tok.split("=", 1)[1]  # 截取首个等号后的路径部分
    return None  # 未找到 --config 参数


# 若 argv 中存在 --config，则加载配置并设为 parser 默认值（CLI 显式参数仍优先）。
def apply_config_defaults_to_parser(
    parser: argparse.ArgumentParser,  # 目标 CLI 参数解析器
    argv: Sequence[str] | None,  # 待解析的命令行参数列表
    *,  # 强制后续规则参数按关键字传递
    section_keys: frozenset[str] = frozenset(),  # 允许展开的顶层分组名
    csv_list_keys: frozenset[str] = frozenset(),  # 列表转 CSV 的参数名集合
    kv_map_keys: frozenset[str] = frozenset(),  # 字典转 k=v 串的参数名集合
) -> Path | None:  # 返回已加载的配置文件绝对路径，未指定时返回 None
    """If ``--config`` is given in ``argv``, load it and apply values as parser defaults.

    Because ``parser.set_defaults(...)`` runs before ``parser.parse_args(argv)``, any flag
    passed explicitly on the command line overrides the config file automatically.
    """
    cfg_raw = extract_config_path_from_argv(argv)  # 预扫描 --config 路径
    if not cfg_raw:  # 未指定配置文件或为空串时跳过加载
        return None  # 保持 argparse 原生默认值
    allowed = {  # 基于 parser 已注册动作动态构造合法键白名单
        a.dest  # 提取参数目标属性名
        for a in parser._actions  # 遍历解析器全部已定义参数动作
        if a.dest and a.dest not in ("help", "config")  # 排除内置 help 与 config 自身
    }  # 完成白名单集合构建
    defaults = load_flat_config(  # 加载、校验并转换配置文件内容
        cfg_raw,  # 原始配置文件路径
        allowed_keys=allowed,  # 传入动态生成的白名单
        section_keys=section_keys,  # 传入合法分组名
        csv_list_keys=csv_list_keys,  # 传入列表转 CSV 键集合
        kv_map_keys=kv_map_keys,  # 传入映射转 k=v 键集合
    )  # 得到待注入的默认值映射
    # Only set non-None entries if they override a non-None default intentionally;
    # keep explicit nulls for Optional fields cleanly.
    # 仅在有意覆盖非空默认值时写入非 None 项，并干净保留 Optional 字段的显式 null。
    parser.set_defaults(**defaults)  # 将配置默认值注入 parser（后续显式 CLI 参数会自动覆盖）
    return Path(cfg_raw).expanduser().resolve()  # 返回规范化后的配置文件路径供日志记录
