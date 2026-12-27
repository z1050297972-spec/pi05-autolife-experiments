"""方案 A 20D 双臂状态/动作协议 Schema、模式枚举与 LeRobot 相机特征键契约（零磁盘 I/O）。"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Literal, cast, get_args

import numpy as np

from embodiment_specs.pika import HEAD_RAW_CHANNEL, LEFT_RAW_CHANNEL, RIGHT_RAW_CHANNEL
from gripper_mapping import DEFAULT_PIKA_MAX_OPEN_M
from se3_math import as_finite_float, as_finite_int, as_positive_int, as_real_numeric_array

ActionSemantics = Literal["base_uncalibrated_test", "delta_eef_7d", "canonical_e_star_20d"]
VALID_ACTION_SEMANTICS: tuple[ActionSemantics, ...] = get_args(ActionSemantics)
ActionRepresentation = Literal["chunk_anchored", "step_delta"]
StateMode = Literal["umi_ego", "umi"]

VALID_STATE_MODES: tuple[StateMode, ...] = get_args(StateMode)
ARM_OFFSETS: tuple[int, int] = (0, 10)

_ROTATION_COLUMNS = ("r00", "r10", "r20", "r01", "r11", "r21")
_POSE_FIELDS = ("x", "y", "z", *_ROTATION_COLUMNS)
STATE_20D_NAMES = tuple(
    f"{arm}_{field}" for arm in ("left", "right") for field in (*_POSE_FIELDS, "gripper")
)
_ACTION_FIELDS = tuple(f"d{key}" for key in _POSE_FIELDS) + ("gripper",)
ACTION_20D_NAMES = tuple(
    f"{arm}_{field}" for arm in ("left", "right") for field in _ACTION_FIELDS
)
STATE_20D_SHORT_NAMES = tuple(
    f"{arm}{field}" for arm in ("L", "R") for field in ("x", "y", "z", "r0", "r1", "r2", "r3", "r4", "r5", "g")
)

CANONICAL_INIT_STATE_FORMAT: str = "canonical_init_e_star_20d"
CANONICAL_C_STATE_FORMAT: str = "canonical_c_e_star_20d"
CANONICAL_INTER_HAND_STATE_FORMAT: str = "canonical_inter_hand_e_star_20d"
DEFAULT_UMI_EGO_STATE_FORMAT: str = CANONICAL_INTER_HAND_STATE_FORMAT

EXPECTED_ACTION_SEMANTICS: str = "canonical_e_star_20d"
EXPECTED_ACTION_CHUNK_REPRESENTATION: str = "chunk_anchored_se3"
EXPECTED_PARQUET_ACTION_STORAGE: str = "step_delta_e_star_20d_composable_to_chunk_anchored"
EXPECTED_ROTATION_6D_ORDER: str = "column_major_" + "_".join(_ROTATION_COLUMNS)
EXPECTED_CHUNK_STATS_SCHEMA: str = "pika_pi05_chunk_anchored_stats_v1"
EXPECTED_GRIPPER_UNIT: str = "m"

SCHEME_A_ACTION_FIELDS = {
    "action_semantics": EXPECTED_ACTION_SEMANTICS,
    "action_chunk_representation": EXPECTED_ACTION_CHUNK_REPRESENTATION,
    "parquet_action_storage": EXPECTED_PARQUET_ACTION_STORAGE,
    "rotation_6d_order": EXPECTED_ROTATION_6D_ORDER,
    "gripper_unit": EXPECTED_GRIPPER_UNIT,
}
REQUIRED_STAT_KEYS = ("min", "max", "mean", "std", "count", "q01", "q10", "q50", "q90", "q99")

EXPECTED_STATE_FORMAT_BY_MODE: dict[str, str] = {
    "umi_ego": CANONICAL_C_STATE_FORMAT,
    "umi": CANONICAL_INTER_HAND_STATE_FORMAT,
}

ALLOWED_STATE_FORMATS_BY_MODE: dict[str, tuple[str, ...]] = {
    "umi_ego": (
        CANONICAL_INTER_HAND_STATE_FORMAT,
        CANONICAL_C_STATE_FORMAT,
        CANONICAL_INIT_STATE_FORMAT,
    ),
    "umi": (CANONICAL_INTER_HAND_STATE_FORMAT,),
}

ALL_CANONICAL_STATE_FORMATS: tuple[str, ...] = (
    CANONICAL_INTER_HAND_STATE_FORMAT,
    CANONICAL_C_STATE_FORMAT,
    CANONICAL_INIT_STATE_FORMAT,
)

EXPECTED_EMPTY_CAMERAS_BY_MODE: dict[str, int] = {
    "umi_ego": 0,
    "umi": 1,
}

HEAD_CAM_KEY: str = "observation.images.base_0_rgb"
LEFT_WRIST_CAM_KEY: str = "observation.images.left_wrist_0_rgb"
RIGHT_WRIST_CAM_KEY: str = "observation.images.right_wrist_0_rgb"

EXPECTED_CAMERA_FEATURE_MAP_BY_MODE: dict[str, dict[str, str]] = {
    "umi_ego": {
        HEAD_RAW_CHANNEL: HEAD_CAM_KEY,
        LEFT_RAW_CHANNEL: LEFT_WRIST_CAM_KEY,
        RIGHT_RAW_CHANNEL: RIGHT_WRIST_CAM_KEY,
    },
    "umi": {
        LEFT_RAW_CHANNEL: LEFT_WRIST_CAM_KEY,
        RIGHT_RAW_CHANNEL: RIGHT_WRIST_CAM_KEY,
    },
}


def validate_state_mode(mode: str) -> StateMode:
    """校验状态采集模式，仅允许 ``'umi_ego'`` 或 ``'umi'``。"""
    if not isinstance(mode, str) or mode not in VALID_STATE_MODES:
        raise ValueError(f"Unsupported mode {mode!r}; expected one of {VALID_STATE_MODES}.")
    return cast(StateMode, mode)


def resolve_effective_state_format(
    mode: str,
    state_format: str | None = None,
    *,
    caller: str = "policy_contract",
) -> str:
    """解析并校验指定 ``mode`` 下生效的规范 20D ``state_format``。"""
    if not isinstance(mode, str) or mode not in VALID_STATE_MODES:
        raise ValueError(f"Unsupported mode={mode!r} for {caller}; expected one of {VALID_STATE_MODES}.")
    if state_format is None:
        return EXPECTED_STATE_FORMAT_BY_MODE[mode]
    allowed = ALLOWED_STATE_FORMATS_BY_MODE[mode]
    if not isinstance(state_format, str) or state_format not in allowed:
        raise ValueError(
            f"Unsupported state_format={state_format!r} for mode={mode!r} in {caller} (allowed: {allowed})."
        )
    return state_format


def _convert_stats_feature_to_numpy(
    raw_feature_stats: Mapping[str, Any],
    *,
    feature_name: str,
    expected_dim: int,
) -> dict[str, np.ndarray]:
    """把单个特征的 JSON 统计量转为 numpy，并校验字段齐全、形状与有限性。"""
    if not isinstance(raw_feature_stats, Mapping):
        raise ValueError(f"Chunk stats for {feature_name!r} must be a mapping.")
    missing = [k for k in REQUIRED_STAT_KEYS if k not in raw_feature_stats]
    if missing:
        raise ValueError(f"Chunk stats for {feature_name!r} missing required keys: {missing}")

    out: dict[str, np.ndarray] = {}
    for key, val in raw_feature_stats.items():
        if key == "count":
            raw_count = as_real_numeric_array(val, f"{feature_name}.count", dtype=None).reshape(-1)
            if raw_count.shape != (1,):
                raise ValueError(f"Invalid count stat for {feature_name!r}: {val!r}")
            count_val = as_positive_int(raw_count[0], f"{feature_name}.count")
            out[key] = np.array([count_val], dtype=np.int64)
            continue
        arr = as_real_numeric_array(val, f"{feature_name}.{key}", dtype=np.float64).reshape(-1)
        if arr.shape != (expected_dim,):
            raise ValueError(
                f"Stat {feature_name!r}.{key} expected shape ({expected_dim},), got {arr.shape}"
            )
        out[key] = arr
    return out


def validate_scheme_a_deploy(deploy_meta: Mapping[str, Any]) -> float:
    """校验两种采集模式共用的动作字段、维度与物理量程，返回夹爪最大开度（米）。"""
    for key, expected in SCHEME_A_ACTION_FIELDS.items():
        if deploy_meta.get(key) != expected:
            raise ValueError(f"Unsupported {key}={deploy_meta.get(key)!r}; expected {expected!r}.")
    for key in ("state_dim", "action_dim"):
        if as_finite_int(deploy_meta.get(key), key) != 20:
            raise ValueError(f"Scheme A requires {key}=20, got {deploy_meta.get(key)!r}.")
    max_open = as_finite_float(deploy_meta.get("gripper_max_open_m", DEFAULT_PIKA_MAX_OPEN_M), "gripper_max_open_m")
    if max_open <= 0.0:
        raise ValueError(f"Invalid gripper_max_open_m in autolife_deploy_meta.json: {max_open!r}")
    return max_open


def validate_scheme_a_metadata(
    info: dict[str, Any],
    deploy_meta: dict[str, Any],
    raw_chunk_stats: dict[str, Any],
    *,
    expected_chunk_size: int | None = None,
) -> dict[str, Any]:
    """校验已读取的三份数据集元数据，给训练和剥离验收提供相同的统计量。"""
    for label, obj in (
        ("info.json", info),
        ("autolife_deploy_meta.json", deploy_meta),
        ("pi05_chunk_anchored_stats.json", raw_chunk_stats),
    ):
        if not isinstance(obj, dict):
            raise ValueError(f"meta/{label} must contain a JSON object, got {type(obj).__name__}.")

    gripper_max_open_m = validate_scheme_a_deploy(deploy_meta)
    mode = deploy_meta.get("mode")
    state_format = deploy_meta.get("expected_state_format")
    if state_format is None:
        raise ValueError("autolife_deploy_meta.json missing 'expected_state_format'.")
    state_format = resolve_effective_state_format(mode, state_format, caller="autolife_deploy_meta.json")
    chunk_size = as_positive_int(deploy_meta.get("chunk_size"), "chunk_size")
    if expected_chunk_size is not None and chunk_size != as_positive_int(expected_chunk_size, "expected_chunk_size"):
        raise ValueError(f"Dataset chunk_size={chunk_size} mismatches expected_chunk_size={expected_chunk_size}.")
    fps = as_finite_float(info.get("fps", deploy_meta.get("control_hz", 30.0)), "fps")
    if fps <= 0.0:
        raise ValueError(f"Dataset fps must be > 0, got {fps!r}.")

    stats_meta = raw_chunk_stats.get("_meta")
    if not isinstance(stats_meta, dict):
        raise ValueError("pi05_chunk_anchored_stats.json missing '_meta' object.")
    if stats_meta.get("schema") != EXPECTED_CHUNK_STATS_SCHEMA:
        raise ValueError(f"Unsupported chunk stats schema={stats_meta.get('schema')!r}; expected {EXPECTED_CHUNK_STATS_SCHEMA!r}.")
    for key in ("chunk_size", "state_dim", "action_dim"):
        if as_finite_int(stats_meta.get(key), f"stats_meta.{key}") != deploy_meta[key]:
            raise ValueError(f"Chunk stats {key}={stats_meta.get(key)} != deploy_meta {key}={deploy_meta[key]}.")

    features = info.get("features")
    chunk_stats_numpy = {}
    for key in ("observation.state", "action"):
        feature = features.get(key) if isinstance(features, Mapping) else None
        if not isinstance(feature, Mapping) or feature.get("shape") != [20]:
            raise ValueError(f"info.json {key} shape expected [20].")
        chunk_stats_numpy[key] = _convert_stats_feature_to_numpy(
            raw_chunk_stats.get(key), feature_name=key, expected_dim=20
        )

    return {
        "mode": mode,
        "expected_state_format": state_format,
        "expected_empty_cameras": EXPECTED_EMPTY_CAMERAS_BY_MODE[mode],
        "chunk_size": chunk_size,
        "state_dim": 20,
        "action_dim": 20,
        "fps": fps,
        "gripper_max_open_m": gripper_max_open_m,
        "chunk_stats_numpy": chunk_stats_numpy,
        "stats_meta": stats_meta,
    }


__all__ = [
    "ACTION_20D_NAMES",
    "ALLOWED_STATE_FORMATS_BY_MODE",
    "ALL_CANONICAL_STATE_FORMATS",
    "ARM_OFFSETS",
    "ActionRepresentation",
    "ActionSemantics",
    "CANONICAL_C_STATE_FORMAT",
    "CANONICAL_INIT_STATE_FORMAT",
    "CANONICAL_INTER_HAND_STATE_FORMAT",
    "DEFAULT_UMI_EGO_STATE_FORMAT",
    "EXPECTED_ACTION_CHUNK_REPRESENTATION",
    "EXPECTED_ACTION_SEMANTICS",
    "EXPECTED_CAMERA_FEATURE_MAP_BY_MODE",
    "EXPECTED_CHUNK_STATS_SCHEMA",
    "EXPECTED_EMPTY_CAMERAS_BY_MODE",
    "EXPECTED_GRIPPER_UNIT",
    "EXPECTED_PARQUET_ACTION_STORAGE",
    "EXPECTED_ROTATION_6D_ORDER",
    "EXPECTED_STATE_FORMAT_BY_MODE",
    "HEAD_CAM_KEY",
    "LEFT_WRIST_CAM_KEY",
    "RIGHT_WRIST_CAM_KEY",
    "REQUIRED_STAT_KEYS",
    "SCHEME_A_ACTION_FIELDS",
    "STATE_20D_NAMES",
    "STATE_20D_SHORT_NAMES",
    "StateMode",
    "VALID_ACTION_SEMANTICS",
    "VALID_STATE_MODES",
    "resolve_effective_state_format",
    "validate_scheme_a_deploy",
    "validate_scheme_a_metadata",
    "validate_state_mode",
]
