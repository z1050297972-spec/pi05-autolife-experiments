"""``robot_safety`` 契约 C1 适配层：解析 ``robot_safety`` 符号并装配 ``SafeMotionExecutor``。

严格保留：
- ``rot6d_colmajor_to_rotmat``（GPT P0-01 ``norm_eps=1e-8, collinear_eps=1e-6``）；
- ``CANONICAL_BIMANUAL_WS_MIN_M = (0.06, -0.60, 0.45)``；
- 零 ``common`` / 零 ``stage_5`` / 零 ML 依赖。
"""

from __future__ import annotations  # 延迟解析类型注解，支持前向引用与联合语法

from dataclasses import dataclass  # 数据类装饰器，用于定义契约符号容器
import inspect  # 反射函数签名，用于兼容不同版本构造参数
import logging  # 标准日志模块
from pathlib import Path  # 跨平台路径处理
from typing import Any, Callable  # 通用类型与回调签名标注

import numpy as np  # 数值数组与 dtype 转换

from embodiment_specs import get_autolife_T_robot_from_e_star
from inference.robot.client_config import ClientConfig
from inference.robot.safety_fallback import (
    FallbackActionChunkInput,
    FallbackChunkExecutionReport,
    FallbackExecutionMode,
    FallbackRobotObservation,
    FallbackSafeMotionExecutor,
    FallbackSafeStepResult,
    FallbackSafetyConfig,
)
from inference.robot.state_encoder import (
    CANONICAL_STATE_FORMATS,
    STATE_20D_DIM_NAMES,
    STATE_20D_SHORT_NAMES,
    VALID_STATE_FORMATS,
    encode_robot_observation_state_20d,
    evaluate_state_distribution,
    observation_to_state_vector,
)
from se3_math import (
    as_strict_bool,
    quat_xyzw_to_rotmat,
    strict_rot6d_col_major_to_rotmat as rot6d_colmajor_to_rotmat,
    rotmat_to_quat_xyzw,
    rotmat_to_rot6d_col_major,
)

_LOGGER = logging.getLogger("inference.safety_adapter")  # 模块级日志记录器
_REPO_ROOT = next(
    (
        p
        for p in Path(__file__).resolve().parents
        if (p / "pyproject.toml").is_file() or (p / "config" / "virtual_camera.yaml").is_file()
    ),
    Path(__file__).resolve().parents[3],
)  # 定位仓库根目录，用于报错提示真实包路径

# 双臂 canonical_e_star_20d 手腕法兰工作空间下界（严守 FACTORY_EEF_WS_MIN_M=(0.05,-0.75,0.25)）
CANONICAL_BIMANUAL_WS_MIN_M: tuple[float, float, float] = (0.06, -0.60, 0.45)  # (x_min, y_min, z_min)，单位：米


def rotmat_to_rot6d_colmajor(rotmat: Any) -> np.ndarray:  # 将 3x3 旋转矩阵转为列优先 6D 表示
    """列优先 6D 旋转（``float32``）。"""
    return rotmat_to_rot6d_col_major(rotmat).astype(np.float32)  # 提取前两列按列优先展平并转为 float32


@dataclass  # 自动生成初始化、比较与repr方法
class SafetyAPI:  # 封装已解析的安全层 C1 契约符号集合
    """已解析的契约 C1 符号（真实 ``robot_safety`` 或 dry-run 降级桩）。"""

    is_real_safety: bool  # 是否加载自真实 robot_safety 包
    backend_name: str  # 后端名称（robot_safety 或 fallback_stub）
    ExecutionMode: Any  # 执行模式枚举类型
    RobotObservation: Any  # 机器人观测数据类型
    SafetyConfig: Any  # 安全配置数据类型
    ActionChunkInput: Any  # 动作块输入数据类型
    SafeStepResult: Any  # 单步安全检查结果类型
    ChunkExecutionReport: Any  # 动作块执行报告类型
    SafeMotionExecutor: Any  # 安全运动执行器类
    raw_module: Any = None  # 原始 robot_safety 模块引用，降级桩为 None

    @property  # 只读兼容属性
    def is_real_stage5(self) -> bool:  # 兼容旧 stage5 命名，返回是否真实安全层
        return self.is_real_safety  # 直接转发 is_real_safety 标志


def load_safety_api(*, allow_fallback: bool = True) -> SafetyAPI:  # 加载安全层 C1 契约 API，可选退化为降级桩
    """加载真实 ``robot_safety`` C1 契约；仅当 ``allow_fallback=True`` 时才退化为内存 dry-run 桩。"""
    try:  # 优先尝试导入真实机载 robot_safety 包
        # 动态导入外部安全层包；缺失时由 except ImportError 处理
        import robot_safety  # type: ignore[import-not-found]

        required = (  # C1 契约必须导出的符号列表
            "ExecutionMode",  # 执行模式枚举
            "RobotObservation",  # 机器人观测数据类
            "SafetyConfig",  # 安全限制配置类
            "ActionChunkInput",  # 动作块输入结构
            "SafeStepResult",  # 单步校验结果结构
            "ChunkExecutionReport",  # 块级执行报告结构
            "SafeMotionExecutor",  # 安全运动执行器类
        )
        missing = [sym for sym in required if not hasattr(robot_safety, sym)]  # 检查模块是否缺失必需符号
        if not missing:  # 所有必需符号齐全则绑定真实后端
            # 记录真实 robot_safety 模块的加载来源路径
            _LOGGER.info("Loaded real robot_safety C1 contract from %s", getattr(robot_safety, "__file__", "robot_safety"))
            return SafetyAPI(  # 返回真实安全层契约实例
                is_real_safety=True,  # 标记为真实安全层
                backend_name="robot_safety",  # 记录后端标识
                ExecutionMode=robot_safety.ExecutionMode,  # 绑定真实执行模式枚举
                RobotObservation=robot_safety.RobotObservation,  # 绑定真实观测结构
                SafetyConfig=robot_safety.SafetyConfig,  # 绑定真实安全配置
                ActionChunkInput=robot_safety.ActionChunkInput,  # 绑定真实动作块输入
                SafeStepResult=robot_safety.SafeStepResult,  # 绑定真实单步结果
                ChunkExecutionReport=robot_safety.ChunkExecutionReport,  # 绑定真实执行报告
                SafeMotionExecutor=robot_safety.SafeMotionExecutor,  # 绑定真实运动执行器
                raw_module=robot_safety,  # 保存原始模块供适配器查找
            )
        _LOGGER.warning("robot_safety imported but missing C1 symbols %s", missing)  # 导入成功但契约不完整时告警
    except ImportError:  # 未安装 robot_safety 时静默转入降级判断
        pass  # 交由下方 allow_fallback 分支决定抛错或降级

    if not allow_fallback:  # 严禁降级时立即抛出 ImportError 阻断启动
        expected_safety_dir = (
            _REPO_ROOT / "robot_ops" / "robot_safety"
            if (_REPO_ROOT / "robot_ops").is_dir()
            else _REPO_ROOT / "robot_safety"
        )
        raise ImportError(  # 提示预期包路径与当前禁用降级标志
            f"Real robot_safety C1 contract is not available at {expected_safety_dir} and allow_fallback=False"
        )

    # 记录降级警告：真实机器人运动将被禁用
    _LOGGER.warning("Real robot_safety not found; using dry-run fallback C1 stub (real robot motion disabled)")
    return SafetyAPI(  # 构造内存版 dry-run 降级契约
        is_real_safety=False,  # 标记为非真实安全层
        backend_name="fallback_stub",  # 记录降级桩后端标识
        ExecutionMode=FallbackExecutionMode,  # 绑定降级执行模式枚举
        RobotObservation=FallbackRobotObservation,  # 绑定降级观测结构
        SafetyConfig=FallbackSafetyConfig,  # 绑定降级安全配置
        ActionChunkInput=FallbackActionChunkInput,  # 绑定降级动作块输入
        SafeStepResult=FallbackSafeStepResult,  # 绑定降级单步结果
        ChunkExecutionReport=FallbackChunkExecutionReport,  # 绑定降级执行报告
        SafeMotionExecutor=FallbackSafeMotionExecutor,  # 绑定降级运动执行器
        raw_module=None,  # 降级模式下无真实原始模块
    )


def register_calibrated_canonical_adapter(  # 向真实执行器注册已标定的 canonical 适配器
    executor: Any,  # 安全运动执行器实例
    api: SafetyAPI,  # 已加载的 SafetyAPI 契约
    *,  # 强制后续参数使用关键字传入
    reference: str = "pad_bbox_center",  # e* 参考点标定基准名称
    couple_step_limits: bool = True,  # 是否在适配器内启用双臂耦合步长限幅
    gripper_mapper: Any | None = None,  # 可选来自 config/gripper_mapping.yaml 的统一夹爪标定映射器
) -> bool:  # 返回是否成功完成注册
    """在 ``SafeMotionExecutor`` 上注册已标定的 ``T_robot_from_e_star`` 适配器。"""
    if not api.is_real_safety or api.raw_module is None:  # 降级桩或缺失原始模块时跳过注册
        return False  # 未执行注册
    adapter_cls = getattr(api.raw_module, "CanonicalEStar20DAdapter", None)  # 查找真实安全层中的适配器类
    if adapter_cls is None or not hasattr(executor, "register_adapter"):  # 版本不支持适配器注册则跳过
        return False  # 未执行注册
    adp_kwargs: dict[str, Any] = {
        "T_left_robot_from_e_star": get_autolife_T_robot_from_e_star("left", reference=reference),
        "T_right_robot_from_e_star": get_autolife_T_robot_from_e_star("right", reference=reference),
        "couple_step_limits": couple_step_limits,
    }
    dynamic_e = getattr(getattr(executor, "config", None), "dynamic_e", False)
    if dynamic_e:
        adp_kwargs["reference"] = reference
        if gripper_mapper is None:
            gripper_mapper = executor.gripper_mapper
    if gripper_mapper is not None and "gripper_mapper" in inspect.signature(adapter_cls.__init__).parameters:
        adp_kwargs["gripper_mapper"] = gripper_mapper
    adapter = adapter_cls(**adp_kwargs)
    executor.register_adapter("canonical_e_star_20d", adapter)  # 注册到 canonical_e_star_20d 动作语义键
    _LOGGER.info("Registered calibrated CanonicalEStar20DAdapter (reference=%s, dynamic_e=%s)", reference, dynamic_e)
    return True  # 返回已注册标识


def build_safety_executor(  # 统一构建真实或降级版 SafeMotionExecutor
    api: SafetyAPI,  # 已加载的安全层 C1 契约
    *,  # 强制后续配置使用关键字参数
    mode: str,  # 执行模式字符串（dry_run / step_confirm / closed_loop_safe）
    active_arms: tuple[str, ...] = ("right",),  # 允许运动的手臂元组，默认仅右臂
    max_step_m: float = ClientConfig.max_step_m,  # 单步最大平移距离，单位：米
    max_rot_deg: float = 5.0,  # 单步最大旋转角度，单位：度
    max_gripper_step_01: float = 0.15,  # 单步夹爪归一化开合度最大变化量 [0, 1]
    command_timeout_s: float = 1.0,  # 指令通信超时时间，单位：秒
    anchor_max_age_s: float | None = None,  # 锚点观测最大允许年龄，单位：秒
    table_height_m: float | None = None,  # 桌面高度保护下限，单位：米
    ws_min_m: tuple[float, float, float] | None = None,  # 末端工作空间坐标下界 (x,y,z)，单位：米
    ws_max_m: tuple[float, float, float] | None = None,  # 末端工作空间坐标上界 (x,y,z)，单位：米
    tracking_stall_pos_err_m: float | None = None,  # 跟踪停滞判定的位置误差阈值，单位：米
    tracking_stall_rot_err_deg: float | None = None,  # 跟踪停滞判定的姿态误差阈值，单位：度
    max_consecutive_tracking_stall: int | None = None,  # 允许连续跟踪停滞的最大步数
    node_id: str | None = None,  # ROS2 节点标识（仅真机传输使用）
    use_mock_robot: bool = True,  # 是否使用 mock 机器人后端
    install_signal_handlers: bool = True,  # 是否安装中断信号急停处理器
    confirm_fn: Callable[[str], bool] | None = None,  # step_confirm 模式的自定义确认回调
    gripper_reference: str = "pad_bbox_center",  # e* 夹爪参考点名称
    dynamic_e: bool = False,
    T_base_from_table: np.ndarray | None = None,
    gripper_mapper: Any | None = None,  # 可选来自 config/gripper_mapping.yaml 的统一夹爪标定映射器
    register_canonical_e_star: bool = True,  # 是否自动注册已标定的 canonical 适配器
) -> Any:  # 返回实例化后的安全运动执行器
    """统一实例化 ``SafeMotionExecutor``（兼容真实 ``robot_safety`` 与 dry-run 降级桩）。"""
    mode_enum = _resolve_execution_mode(api.ExecutionMode, mode)  # 将字符串模式解析为后端枚举值
    if not api.is_real_safety and not use_mock_robot:  # 严禁在无真实安全层保护下驱动真机
        raise RuntimeError("Refusing to run real robot transport without frozen robot_safety layer!")  # 立即抛错阻断危险运行

    cfg_sig = inspect.signature(api.SafetyConfig)  # 反射配置类构造函数签名，兼容版本差异
    cfg_kwargs: dict[str, Any] = {  # 组装基础必填安全配置参数
        "mode": mode_enum,  # 执行模式枚举
        "active_arms": tuple(active_arms),  # 拷贝为元组避免外部列表变异
        "max_step_m": float(max_step_m),  # 强转浮点单步平移上限（米）
        "max_rot_deg": float(max_rot_deg),  # 强转浮点单步旋转上限（度）
        "max_gripper_step_01": float(max_gripper_step_01),  # 强转浮点单步夹爪变化上限
        "command_timeout_s": float(command_timeout_s),  # 强转浮点指令超时（秒）
    }
    if as_strict_bool(dynamic_e, "dynamic_e"):
        if not (api.is_real_safety and register_canonical_e_star and "dynamic_e" in cfg_sig.parameters):
            raise ValueError("Dynamic E requires a calibrated robot_safety executor with dynamic_e support.")
        cfg_kwargs["dynamic_e"] = True
        cfg_kwargs["T_base_from_table"] = T_base_from_table
    optional_cfg: dict[str, Any] = {  # 组装仅在目标后端支持时才透传的可选配置
        "max_test_scale_m": min(0.01, float(max_step_m)),  # 测试模式单步缩放上限不超过 1cm 与 max_step_m
        "anchor_max_age_s": None if anchor_max_age_s is None else float(anchor_max_age_s),  # 锚点有效期（秒）
        "ws_min_m": None if ws_min_m is None else tuple(float(v) for v in ws_min_m),  # 工作空间下界三元组（米）
        "ws_max_m": None if ws_max_m is None else tuple(float(v) for v in ws_max_m),  # 工作空间上界三元组（米）
        "table_height_m": None if table_height_m is None else float(table_height_m),  # 桌面高度限制（米）
        # 跟踪停滞位置误差阈值（米）
        "tracking_stall_pos_err_m": None if tracking_stall_pos_err_m is None else float(tracking_stall_pos_err_m),
        # 跟踪停滞姿态误差阈值（度）
        "tracking_stall_rot_err_deg": None if tracking_stall_rot_err_deg is None else float(tracking_stall_rot_err_deg),
        # 连续跟踪停滞触发步数上限
        "max_consecutive_tracking_stall": None if max_consecutive_tracking_stall is None else int(max_consecutive_tracking_stall),
        "install_signal_handlers": bool(install_signal_handlers),  # 是否注册信号急停钩子
    }
    for key, val in optional_cfg.items():  # 遍历可选配置项做签名过滤
        if key in cfg_sig.parameters and val is not None:  # 仅传入签名包含且非 None 的参数
            cfg_kwargs[key] = val  # 写入最终构造字典

    cfg = api.SafetyConfig(**cfg_kwargs)  # 实例化安全配置对象
    if not api.is_real_safety:  # 降级桩直接构造并返回，无需适配器注册
        return api.SafeMotionExecutor(cfg, confirm_fn=confirm_fn)  # 传入配置与确认回调

    ctor = api.SafeMotionExecutor  # 获取真实安全执行器构造类引用
    if use_mock_robot and hasattr(ctor, "from_mock"):  # mock 模式优先使用 from_mock 工厂方法
        m_params = inspect.signature(ctor.from_mock).parameters
        f_kwargs: dict[str, Any] = {}
        if "confirm_fn" in m_params and confirm_fn is not None:
            f_kwargs["confirm_fn"] = confirm_fn
        if "gripper_mapper" in m_params and gripper_mapper is not None:
            f_kwargs["gripper_mapper"] = gripper_mapper
        executor = ctor.from_mock(cfg, **f_kwargs)  # 创建 mock 安全执行器
    elif not use_mock_robot and hasattr(ctor, "from_ros2"):  # 真机模式优先使用 from_ros2 工厂方法
        f_params = inspect.signature(ctor.from_ros2).parameters  # 反射 from_ros2 参数列表
        f_kwargs = {}  # 初始化工厂附加关键字参数
        if "node_id" in f_params and node_id is not None:  # 支持且指定 node_id 时透传
            f_kwargs["node_id"] = node_id  # 设置 ROS2 节点名
        if "confirm_fn" in f_params and confirm_fn is not None:  # 支持且指定 confirm_fn 时透传
            f_kwargs["confirm_fn"] = confirm_fn  # 设置人工确认回调
        if "gripper_mapper" in f_params and gripper_mapper is not None:
            f_kwargs["gripper_mapper"] = gripper_mapper
        executor = ctor.from_ros2(cfg, **f_kwargs)  # 创建 ROS2 真机安全执行器
    else:  # 工厂方法均不可用时回退至默认构造函数
        init_params = inspect.signature(ctor.__init__).parameters
        kwargs: dict[str, Any] = {}
        if "confirm_fn" in init_params and confirm_fn is not None:
            kwargs["confirm_fn"] = confirm_fn
        if "gripper_mapper" in init_params and gripper_mapper is not None:
            kwargs["gripper_mapper"] = gripper_mapper
        executor = ctor(cfg, **kwargs)  # 直接调用构造器

    if register_canonical_e_star:  # 按需注册已标定的 canonical_e_star_20d 适配器
        try:
            registered = register_calibrated_canonical_adapter(
                executor, api, reference=gripper_reference, gripper_mapper=gripper_mapper
            )
            if dynamic_e and not registered:
                raise ValueError("Dynamic E requires a calibrated canonical adapter.")
        except BaseException:
            executor.close()
            raise
    return executor  # 返回装配完成的安全执行器


def _resolve_execution_mode(enum_cls: Any, mode: str) -> Any:  # 将模式字符串映射为枚举成员
    norm = mode.strip().lower()  # 去除首尾空白并转小写归一化
    # 合法模式字符串到枚举成员名的映射表
    mapping = {"dry_run": "DRY_RUN", "step_confirm": "STEP_CONFIRM", "closed_loop_safe": "CLOSED_LOOP_SAFE"}
    if norm not in mapping:  # 拒绝未知执行模式以防静默误运行
        raise ValueError(f"Unsupported execution mode {mode!r}; expected dry_run|step_confirm|closed_loop_safe")  # 报出合法枚举范围
    return getattr(enum_cls, mapping[norm])  # 从枚举类获取对应成员


__all__ = [
    "CANONICAL_BIMANUAL_WS_MIN_M",
    "CANONICAL_STATE_FORMATS",
    "STATE_20D_DIM_NAMES",
    "STATE_20D_SHORT_NAMES",
    "SafetyAPI",
    "VALID_STATE_FORMATS",
    "build_safety_executor",
    "encode_robot_observation_state_20d",
    "evaluate_state_distribution",
    "get_autolife_T_robot_from_e_star",
    "load_safety_api",
    "observation_to_state_vector",
    "quat_xyzw_to_rotmat",
    "register_calibrated_canonical_adapter",
    "rot6d_colmajor_to_rotmat",
    "rotmat_to_quat_xyzw",
    "rotmat_to_rot6d_colmajor",
]
