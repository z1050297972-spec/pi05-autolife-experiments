"""Stage 5 契约 C1 适配层：解析 ``stage_5`` 符号并装配 ``SafeMotionExecutor``。

- 优先导入实验根目录下的真实 ``stage_5`` 包；
- 仅在调用方允许时回退到 ``stage5_fallback`` 中的 dry_run 桩（永不驱动真机）；
- 统一封装 ``SafetyConfig`` 构造、``from_mock`` / ``from_ros2`` 工厂选择与
  已标定 ``CanonicalEStar20DAdapter`` 注册。
"""

from __future__ import annotations

from dataclasses import dataclass
import inspect
import logging
from typing import Any, Callable

import numpy as np

from common.autolife import (
    compute_autolife_head_camera_pose,
    get_autolife_T_robot_from_e_star,
)
from common.geometry import (
    quat_xyzw_to_rotmat,
    rot6d_col_major_to_rotmat,
    rotmat_to_quat_xyzw,
    rotmat_to_rot6d_col_major,
)
from common.paths import EXP_ROOT
from inference.robot.pre_pose import (
    DEFAULT_UMI_EGO_READY_STATE_20D,
    VALID_PRE_POSES,
    canonical_c_state_to_autolife_wrist_targets,
)
from inference.robot.stage5_fallback import (
    FallbackActionChunkInput,
    FallbackChunkExecutionReport,
    FallbackExecutionMode,
    FallbackRobotObservation,
    FallbackSafeMotionExecutor,
    FallbackSafeStepResult,
    FallbackSafetyConfig,
)
from inference.robot.state_encoding import (
    CANONICAL_STATE_FORMATS,
    STATE_20D_DIM_NAMES,
    VALID_STATE_FORMATS,
    evaluate_state_distribution,
    observation_to_state_vector,
    resolve_head_camera_pose_from_obs,
)

__all__ = [
    "CANONICAL_BIMANUAL_WS_MIN_M",
    "Stage5API",
    "build_stage5_executor",
    "load_stage5_api",
    "register_calibrated_canonical_adapter",
    # 向后兼容重导出（新代码请直接从 state_encoding / pre_pose / common.autolife 导入）
    "CANONICAL_STATE_FORMATS",
    "DEFAULT_UMI_EGO_READY_STATE_20D",
    "STATE_20D_DIM_NAMES",
    "VALID_PRE_POSES",
    "VALID_STATE_FORMATS",
    "canonical_c_state_to_autolife_wrist_targets",
    "compute_autolife_head_camera_pose",
    "evaluate_state_distribution",
    "get_autolife_T_robot_from_e_star",
    "observation_to_state_vector",
    "quat_xyzw_to_rotmat",
    "resolve_head_camera_pose_from_obs",
    "rot6d_colmajor_to_rotmat",
    "rotmat_to_quat_xyzw",
    "rotmat_to_rot6d_colmajor",
]

_LOGGER = logging.getLogger("inference.stage5_adapter")


def rotmat_to_rot6d_colmajor(rotmat: Any) -> np.ndarray:
    """向后兼容重导出：列优先 6D 旋转（``float32``）。"""
    return rotmat_to_rot6d_col_major(rotmat).astype(np.float32)


def rot6d_colmajor_to_rotmat(rot6d: Any) -> np.ndarray:
    """向后兼容重导出：按机载严格近共线阈值（``norm_eps=1e-8, collinear_eps=1e-6``）还原 SO(3)。"""
    return rot6d_col_major_to_rotmat(rot6d, norm_eps=1e-8, collinear_eps=1e-6)

# 双臂 canonical_e_star_20d 手腕法兰工作空间下界：
# AutoLife 指尖 E* 位于 Link_{Left,Right}_Wrist_Lower_to_Gripper 前方 +22.91 cm，
# 空中交接（指尖 X_B >= 0.29 m）时手腕法兰会缩回到 X_B in [0.07, 0.15] m。
# 把 ws_min_x 从 0.15 m 降到 0.06 m 仍严格处于 FACTORY_EEF_WS_MIN_M = (0.05, -0.75, 0.25) 之内，
# 同时避免人为的 X=0.15 m 墙面截断。
CANONICAL_BIMANUAL_WS_MIN_M: tuple[float, float, float] = (0.06, -0.60, 0.45)


@dataclass
class Stage5API:
    """已解析的 Stage 5 契约 C1 符号（真实 ``stage_5`` 或回退桩）。"""

    is_real_stage5: bool
    backend_name: str
    ExecutionMode: Any
    RobotObservation: Any
    SafetyConfig: Any
    ActionChunkInput: Any
    SafeStepResult: Any
    ChunkExecutionReport: Any
    SafeMotionExecutor: Any
    raw_module: Any = None


def load_stage5_api(*, allow_fallback: bool = True) -> Stage5API:
    """加载真实 ``stage_5`` C1 契约；仅当 ``allow_fallback=True`` 时才退化为开发桩。"""
    try:
        import stage_5  # type: ignore[import-not-found]

        required = (
            "ExecutionMode",
            "RobotObservation",
            "SafetyConfig",
            "ActionChunkInput",
            "SafeStepResult",
            "ChunkExecutionReport",
            "SafeMotionExecutor",
        )
        missing = [sym for sym in required if not hasattr(stage_5, sym)]
        if not missing:
            _LOGGER.info("Loaded real stage_5 C1 contract from %s", getattr(stage_5, "__file__", "stage_5"))
            return Stage5API(
                is_real_stage5=True,
                backend_name="stage_5",
                ExecutionMode=stage_5.ExecutionMode,
                RobotObservation=stage_5.RobotObservation,
                SafetyConfig=stage_5.SafetyConfig,
                ActionChunkInput=stage_5.ActionChunkInput,
                SafeStepResult=stage_5.SafeStepResult,
                ChunkExecutionReport=stage_5.ChunkExecutionReport,
                SafeMotionExecutor=stage_5.SafeMotionExecutor,
                raw_module=stage_5,
            )
        _LOGGER.warning("stage_5 imported but missing C1 symbols %s", missing)
    except ImportError:
        pass

    if not allow_fallback:
        raise ImportError(
            "Real stage_5 C1 contract is not available at "
            f"{EXP_ROOT / 'stage_5'} and allow_fallback=False"
        )

    _LOGGER.warning(
        "Real stage_5 not found yet; using dry-run fallback C1 stub (real robot motion disabled)"
    )
    return Stage5API(
        is_real_stage5=False,
        backend_name="fallback_stub",
        ExecutionMode=FallbackExecutionMode,
        RobotObservation=FallbackRobotObservation,
        SafetyConfig=FallbackSafetyConfig,
        ActionChunkInput=FallbackActionChunkInput,
        SafeStepResult=FallbackSafeStepResult,
        ChunkExecutionReport=FallbackChunkExecutionReport,
        SafeMotionExecutor=FallbackSafeMotionExecutor,
        raw_module=None,
    )


def register_calibrated_canonical_adapter(
    executor: Any,
    api: Stage5API,
    *,
    reference: str = "pad_bbox_center",
    couple_step_limits: bool = True,
) -> bool:
    """在 ``SafeMotionExecutor`` 上注册已标定的 Stage 2.3 ``T_robot_from_e_star`` 适配器。"""
    if not api.is_real_stage5 or api.raw_module is None:
        return False
    adapter_cls = getattr(api.raw_module, "CanonicalEStar20DAdapter", None)
    if adapter_cls is None or not hasattr(executor, "register_adapter"):
        return False
    adapter = adapter_cls(
        T_left_robot_from_e_star=get_autolife_T_robot_from_e_star("left", reference=reference),
        T_right_robot_from_e_star=get_autolife_T_robot_from_e_star("right", reference=reference),
        couple_step_limits=couple_step_limits,
    )
    executor.register_adapter("canonical_e_star_20d", adapter)
    _LOGGER.info("Registered calibrated CanonicalEStar20DAdapter (reference=%s)", reference)
    return True


def build_stage5_executor(
    api: Stage5API,
    *,
    mode: str,
    active_arms: tuple[str, ...] = ("right",),
    max_step_m: float = 0.015,
    max_rot_deg: float = 5.0,
    max_gripper_step_01: float = 0.15,
    command_timeout_s: float = 1.0,
    anchor_max_age_s: float | None = None,
    table_height_m: float | None = None,
    ws_min_m: tuple[float, float, float] | None = None,
    ws_max_m: tuple[float, float, float] | None = None,
    tracking_stall_pos_err_m: float | None = None,
    tracking_stall_rot_err_deg: float | None = None,
    max_consecutive_tracking_stall: int | None = None,
    node_id: str | None = None,
    use_mock_robot: bool = True,
    install_signal_handlers: bool = True,
    confirm_fn: Callable[[str], bool] | None = None,
    gripper_reference: str = "pad_bbox_center",
    register_canonical_e_star: bool = True,
) -> Any:
    """统一实例化 ``SafeMotionExecutor``（兼容真实 ``stage_5`` 与回退桩）。"""
    mode_enum = _resolve_execution_mode(api.ExecutionMode, mode)
    if not api.is_real_stage5 and not use_mock_robot:
        raise RuntimeError(
            "Refusing to run real robot transport without frozen stage_5 safety layer!"
        )

    cfg_sig = inspect.signature(api.SafetyConfig)
    cfg_kwargs: dict[str, Any] = {
        "mode": mode_enum,
        "active_arms": tuple(active_arms),
        "max_step_m": float(max_step_m),
        "max_rot_deg": float(max_rot_deg),
        "max_gripper_step_01": float(max_gripper_step_01),
        "command_timeout_s": float(command_timeout_s),
    }
    if "max_test_scale_m" in cfg_sig.parameters:
        cfg_kwargs["max_test_scale_m"] = min(0.01, float(max_step_m))
    if "anchor_max_age_s" in cfg_sig.parameters and anchor_max_age_s is not None:
        cfg_kwargs["anchor_max_age_s"] = float(anchor_max_age_s)
    if "ws_min_m" in cfg_sig.parameters and ws_min_m is not None:
        cfg_kwargs["ws_min_m"] = tuple(float(v) for v in ws_min_m)
    if "ws_max_m" in cfg_sig.parameters and ws_max_m is not None:
        cfg_kwargs["ws_max_m"] = tuple(float(v) for v in ws_max_m)
    if "table_height_m" in cfg_sig.parameters and table_height_m is not None:
        cfg_kwargs["table_height_m"] = float(table_height_m)
    if "tracking_stall_pos_err_m" in cfg_sig.parameters and tracking_stall_pos_err_m is not None:
        cfg_kwargs["tracking_stall_pos_err_m"] = float(tracking_stall_pos_err_m)
    if "tracking_stall_rot_err_deg" in cfg_sig.parameters and tracking_stall_rot_err_deg is not None:
        cfg_kwargs["tracking_stall_rot_err_deg"] = float(tracking_stall_rot_err_deg)
    if "max_consecutive_tracking_stall" in cfg_sig.parameters and max_consecutive_tracking_stall is not None:
        cfg_kwargs["max_consecutive_tracking_stall"] = int(max_consecutive_tracking_stall)
    if "install_signal_handlers" in cfg_sig.parameters:
        cfg_kwargs["install_signal_handlers"] = bool(install_signal_handlers)

    cfg = api.SafetyConfig(**cfg_kwargs)

    if not api.is_real_stage5:
        return api.SafeMotionExecutor(cfg, confirm_fn=confirm_fn)

    ctor = api.SafeMotionExecutor
    # 优先使用 Stage 5 显式工厂方法（`from_mock` / `from_ros2`），
    # 由其保证 DRY_RUN 只读隔离与后端所有权。
    executor: Any
    if use_mock_robot and hasattr(ctor, "from_mock"):
        f_params = inspect.signature(ctor.from_mock).parameters
        f_kwargs: dict[str, Any] = {}
        if "confirm_fn" in f_params and confirm_fn is not None:
            f_kwargs["confirm_fn"] = confirm_fn
        executor = ctor.from_mock(cfg, **f_kwargs)
    elif not use_mock_robot and hasattr(ctor, "from_ros2"):
        f_params = inspect.signature(ctor.from_ros2).parameters
        f_kwargs = {}
        if "node_id" in f_params and node_id is not None:
            f_kwargs["node_id"] = node_id
        if "confirm_fn" in f_params and confirm_fn is not None:
            f_kwargs["confirm_fn"] = confirm_fn
        executor = ctor.from_ros2(cfg, **f_kwargs)
    else:
        # 自定义 Stage 5 执行器缺少工厂方法时的通用构造绑定。
        sig = inspect.signature(ctor.__init__)
        params = sig.parameters
        kwargs: dict[str, Any] = {}
        if "confirm_fn" in params and confirm_fn is not None:
            kwargs["confirm_fn"] = confirm_fn
        executor = ctor(cfg, **kwargs)

    if register_canonical_e_star:
        register_calibrated_canonical_adapter(executor, api, reference=gripper_reference)
    return executor


def _resolve_execution_mode(enum_cls: Any, mode: str) -> Any:
    norm = mode.strip().lower()
    mapping = {
        "dry_run": "DRY_RUN",
        "step_confirm": "STEP_CONFIRM",
        "closed_loop_safe": "CLOSED_LOOP_SAFE",
    }
    if norm not in mapping:
        raise ValueError(f"Unsupported execution mode {mode!r}; expected dry_run|step_confirm|closed_loop_safe")
    return getattr(enum_cls, mapping[norm])
