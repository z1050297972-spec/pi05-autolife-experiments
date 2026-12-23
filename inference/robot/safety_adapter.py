"""``robot_safety`` 契约 C1 适配层：解析 ``robot_safety`` 符号并装配 ``SafeMotionExecutor``。

严格保留：
- ``rot6d_colmajor_to_rotmat``（GPT P0-01 ``norm_eps=1e-8, collinear_eps=1e-6``）；
- ``CANONICAL_BIMANUAL_WS_MIN_M = (0.06, -0.60, 0.45)``；
- 零 ``common`` / 零 ``stage_5`` / 零 ML 依赖。
"""

from __future__ import annotations

from dataclasses import dataclass
import inspect
import logging
from pathlib import Path
from typing import Any, Callable

import numpy as np

from inference.robot.pre_pose import (
    DEFAULT_UMI_EGO_READY_STATE_20D,
    VALID_PRE_POSES,
    canonical_c_state_to_autolife_wrist_targets,
)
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
    VALID_STATE_FORMATS,
    evaluate_state_distribution,
    observation_to_state_vector,
    resolve_head_camera_pose_from_obs,
)
from rigid_body.autolife_extrinsics import (
    compute_autolife_head_camera_pose,
    get_autolife_T_robot_from_e_star,
)
from se3_math.quaternion import quat_xyzw_to_rotmat, rotmat_to_quat_xyzw
from se3_math.rot6d import rot6d_col_major_to_rotmat, rotmat_to_rot6d_col_major
from se3_math.validators import as_finite_vec

_LOGGER = logging.getLogger("inference.safety_adapter")
_REPO_ROOT = Path(__file__).resolve().parents[2]

# 双臂 canonical_e_star_20d 手腕法兰工作空间下界（严守 FACTORY_EEF_WS_MIN_M=(0.05,-0.75,0.25)）
CANONICAL_BIMANUAL_WS_MIN_M: tuple[float, float, float] = (0.06, -0.60, 0.45)


def rotmat_to_rot6d_colmajor(rotmat: Any) -> np.ndarray:
    """列优先 6D 旋转（``float32``）。"""
    return rotmat_to_rot6d_col_major(rotmat).astype(np.float32)


def rot6d_colmajor_to_rotmat(rot6d: Any) -> np.ndarray:
    """按机载严格近共线阈值（``norm_eps=1e-8, collinear_eps=1e-6``）还原 SO(3)。"""
    v = as_finite_vec(rot6d, 6, "rot6d")
    return rot6d_col_major_to_rotmat(v, norm_eps=1e-8, collinear_eps=1e-6)


@dataclass
class SafetyAPI:
    """已解析的契约 C1 符号（真实 ``robot_safety`` 或 dry-run 降级桩）。"""

    is_real_safety: bool
    backend_name: str
    ExecutionMode: Any
    RobotObservation: Any
    SafetyConfig: Any
    ActionChunkInput: Any
    SafeStepResult: Any
    ChunkExecutionReport: Any
    SafeMotionExecutor: Any
    raw_module: Any = None

    @property
    def is_real_stage5(self) -> bool:
        return self.is_real_safety


def load_safety_api(*, allow_fallback: bool = True) -> SafetyAPI:
    """加载真实 ``robot_safety`` C1 契约；仅当 ``allow_fallback=True`` 时才退化为内存 dry-run 桩。"""
    try:
        import robot_safety  # type: ignore[import-not-found]

        required = (
            "ExecutionMode",
            "RobotObservation",
            "SafetyConfig",
            "ActionChunkInput",
            "SafeStepResult",
            "ChunkExecutionReport",
            "SafeMotionExecutor",
        )
        missing = [sym for sym in required if not hasattr(robot_safety, sym)]
        if not missing:
            _LOGGER.info("Loaded real robot_safety C1 contract from %s", getattr(robot_safety, "__file__", "robot_safety"))
            return SafetyAPI(
                is_real_safety=True,
                backend_name="robot_safety",
                ExecutionMode=robot_safety.ExecutionMode,
                RobotObservation=robot_safety.RobotObservation,
                SafetyConfig=robot_safety.SafetyConfig,
                ActionChunkInput=robot_safety.ActionChunkInput,
                SafeStepResult=robot_safety.SafeStepResult,
                ChunkExecutionReport=robot_safety.ChunkExecutionReport,
                SafeMotionExecutor=robot_safety.SafeMotionExecutor,
                raw_module=robot_safety,
            )
        _LOGGER.warning("robot_safety imported but missing C1 symbols %s", missing)
    except ImportError:
        pass

    if not allow_fallback:
        raise ImportError(
            f"Real robot_safety C1 contract is not available at {_REPO_ROOT / 'robot_safety'} and allow_fallback=False"
        )

    _LOGGER.warning("Real robot_safety not found; using dry-run fallback C1 stub (real robot motion disabled)")
    return SafetyAPI(
        is_real_safety=False,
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
    api: SafetyAPI,
    *,
    reference: str = "pad_bbox_center",
    couple_step_limits: bool = True,
) -> bool:
    """在 ``SafeMotionExecutor`` 上注册已标定的 ``T_robot_from_e_star`` 适配器。"""
    if not api.is_real_safety or api.raw_module is None:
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


def build_safety_executor(
    api: SafetyAPI,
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
    """统一实例化 ``SafeMotionExecutor``（兼容真实 ``robot_safety`` 与 dry-run 降级桩）。"""
    mode_enum = _resolve_execution_mode(api.ExecutionMode, mode)
    if not api.is_real_safety and not use_mock_robot:
        raise RuntimeError("Refusing to run real robot transport without frozen robot_safety layer!")

    cfg_sig = inspect.signature(api.SafetyConfig)
    cfg_kwargs: dict[str, Any] = {
        "mode": mode_enum,
        "active_arms": tuple(active_arms),
        "max_step_m": float(max_step_m),
        "max_rot_deg": float(max_rot_deg),
        "max_gripper_step_01": float(max_gripper_step_01),
        "command_timeout_s": float(command_timeout_s),
    }
    optional_cfg: dict[str, Any] = {
        "max_test_scale_m": min(0.01, float(max_step_m)),
        "anchor_max_age_s": None if anchor_max_age_s is None else float(anchor_max_age_s),
        "ws_min_m": None if ws_min_m is None else tuple(float(v) for v in ws_min_m),
        "ws_max_m": None if ws_max_m is None else tuple(float(v) for v in ws_max_m),
        "table_height_m": None if table_height_m is None else float(table_height_m),
        "tracking_stall_pos_err_m": None if tracking_stall_pos_err_m is None else float(tracking_stall_pos_err_m),
        "tracking_stall_rot_err_deg": None if tracking_stall_rot_err_deg is None else float(tracking_stall_rot_err_deg),
        "max_consecutive_tracking_stall": None if max_consecutive_tracking_stall is None else int(max_consecutive_tracking_stall),
        "install_signal_handlers": bool(install_signal_handlers),
    }
    for key, val in optional_cfg.items():
        if key in cfg_sig.parameters and val is not None:
            cfg_kwargs[key] = val

    cfg = api.SafetyConfig(**cfg_kwargs)
    if not api.is_real_safety:
        return api.SafeMotionExecutor(cfg, confirm_fn=confirm_fn)

    ctor = api.SafeMotionExecutor
    if use_mock_robot and hasattr(ctor, "from_mock"):
        f_kwargs = {"confirm_fn": confirm_fn} if ("confirm_fn" in inspect.signature(ctor.from_mock).parameters and confirm_fn is not None) else {}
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
        kwargs = {"confirm_fn": confirm_fn} if ("confirm_fn" in inspect.signature(ctor.__init__).parameters and confirm_fn is not None) else {}
        executor = ctor(cfg, **kwargs)

    if register_canonical_e_star:
        register_calibrated_canonical_adapter(executor, api, reference=gripper_reference)
    return executor


def _resolve_execution_mode(enum_cls: Any, mode: str) -> Any:
    norm = mode.strip().lower()
    mapping = {"dry_run": "DRY_RUN", "step_confirm": "STEP_CONFIRM", "closed_loop_safe": "CLOSED_LOOP_SAFE"}
    if norm not in mapping:
        raise ValueError(f"Unsupported execution mode {mode!r}; expected dry_run|step_confirm|closed_loop_safe")
    return getattr(enum_cls, mapping[norm])


# 兼容别名
Stage5API = SafetyAPI
load_stage5_api = load_safety_api
build_stage5_executor = build_safety_executor

__all__ = [
    "CANONICAL_BIMANUAL_WS_MIN_M",
    "CANONICAL_STATE_FORMATS",
    "DEFAULT_UMI_EGO_READY_STATE_20D",
    "STATE_20D_DIM_NAMES",
    "SafetyAPI",
    "Stage5API",
    "VALID_PRE_POSES",
    "VALID_STATE_FORMATS",
    "build_safety_executor",
    "build_stage5_executor",
    "canonical_c_state_to_autolife_wrist_targets",
    "compute_autolife_head_camera_pose",
    "evaluate_state_distribution",
    "get_autolife_T_robot_from_e_star",
    "load_safety_api",
    "load_stage5_api",
    "observation_to_state_vector",
    "quat_xyzw_to_rotmat",
    "register_calibrated_canonical_adapter",
    "resolve_head_camera_pose_from_obs",
    "rot6d_colmajor_to_rotmat",
    "rotmat_to_quat_xyzw",
    "rotmat_to_rot6d_colmajor",
]
