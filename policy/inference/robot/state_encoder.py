"""机载观测 → 策略 20D/16D/32D 状态编码与训练集分布（OOD）诊断（零 ML 依赖）。

统一复用 ``gripper_mapping``、``policy_contract`` 与 ``se3_math``。
"""

from __future__ import annotations

import functools
from pathlib import Path
from typing import Any, Callable

import numpy as np

from gripper_mapping import (
    AutolifeGripperRangeMapper,
    DEFAULT_AUTOLIFE_MAX_OPEN_M,
    DEFAULT_PIKA_MAX_OPEN_M,
    autolife_gripper_01_to_m,
)
from inference.configs.loader import load_config_mapping
from policy_contract import (
    ALL_CANONICAL_STATE_FORMATS,
    CANONICAL_TABLE_STATE_FORMAT,
    STATE_20D_SHORT_NAMES,
    STATE_20D_SHORT_NAMES as STATE_20D_DIM_NAMES,
    encode_autolife_state_20d,
)
from se3_math import (
    as_finite_float,
    as_finite_vec,
    as_real_numeric_array,
    as_strict_bool,
    make_validated_se3,
    quat_xyzw_to_rotmat,
    rotmat_to_rot6d_col_major,
)

CANONICAL_STATE_FORMATS: tuple[str, ...] = ALL_CANONICAL_STATE_FORMATS
VALID_STATE_FORMATS: tuple[str, ...] = (
    "eef20d",
    "eef16d",
    "zeros32",
    *CANONICAL_STATE_FORMATS,
)


def normalize_optional_config_path(embodiment_config_path: str | Path | None) -> Path | None:
    """将 ``None``、空串或纯空白路径统一归一化为 ``None``，非空路径去除首尾空白后展开解析。"""
    if embodiment_config_path is None:
        return None
    raw_str = str(embodiment_config_path).strip()
    if not raw_str:
        return None
    return Path(raw_str).expanduser().resolve()


def _runtime_config(
    override: str | Path | None, default: Path, other_filename: str,
    *, has_sections: Callable[[dict[str, Any]], bool], is_other: Callable[[dict[str, Any]], bool],
    parse: Callable[..., Any], load: Callable[[Path], Any],
) -> Any:
    path = normalize_optional_config_path(override)
    if path is None:
        return load(default)
    if path.is_dir():
        candidate = path / default.name
        if not candidate.is_file() and any((path / name).is_file() for name in (other_filename, "robot_posture.yaml")):
            return load(default)
        return load(candidate)
    raw = load_config_mapping(path)
    if path.name != default.name and not has_sections(raw):
        sibling = path.with_name(default.name)
        if sibling.is_file():
            return load(sibling)
        if is_other(raw) or isinstance(raw.get("initial_posture_solver"), dict):
            return load(default)
    return parse(raw, source_path=path)


def load_runtime_gripper_config(embodiment_config_path: str | Path | None = None) -> Any:
    from gripper_mapping import (
        DEFAULT_GRIPPER_CONFIG_PATH, has_gripper_sections, load_gripper_config, parse_gripper_config_mapping,
    )

    return _runtime_config(
        embodiment_config_path, DEFAULT_GRIPPER_CONFIG_PATH, "virtual_camera.yaml",
        has_sections=has_gripper_sections, is_other=lambda raw: isinstance(raw.get("virtual_camera_layer"), dict),
        parse=parse_gripper_config_mapping, load=load_gripper_config,
    )


def load_runtime_virtual_camera_config(embodiment_config_path: str | Path | None = None) -> Any:
    from gripper_mapping import has_gripper_sections
    from virtual_camera import (
        DEFAULT_VIRTUAL_CAMERA_CONFIG_PATH, has_virtual_camera_sections,
        load_virtual_camera_config, parse_virtual_camera_config_mapping,
    )

    return _runtime_config(
        embodiment_config_path, DEFAULT_VIRTUAL_CAMERA_CONFIG_PATH, "gripper_mapping.yaml",
        has_sections=has_virtual_camera_sections, is_other=has_gripper_sections,
        parse=parse_virtual_camera_config_mapping, load=load_virtual_camera_config,
    )


def _override_cache_token(
    embodiment_config_path: str | Path | None,
    domain_filename: str,
) -> tuple[str, int, int]:
    """默认配置返回零系统调用空键；显式自定义路径附加文件身份防止同路径覆写读到旧缓存。"""
    p = normalize_optional_config_path(embodiment_config_path)
    if p is None:
        return ("", 0, 0)
    stat_target = (p / domain_filename) if p.is_dir() else p
    sibling = (p.parent / domain_filename) if (not p.is_dir() and p.name != domain_filename) else None
    try:
        st = stat_target.stat()
        mtime_ns, size = int(st.st_mtime_ns), int(st.st_size)
        if sibling is not None and sibling.is_file():
            st_sib = sibling.stat()
            mtime_ns ^= int(st_sib.st_mtime_ns)
            size += int(st_sib.st_size)
        return (str(p), mtime_ns, size)
    except OSError:
        try:
            st_p = p.stat()
            return (str(p), int(st_p.st_mtime_ns), int(st_p.st_size))
        except OSError:
            return (str(p), -1, -1)


@functools.lru_cache(maxsize=16)
def _cached_gripper_bounds_m(cache_token: tuple[str, int, int]) -> tuple[float, float, float]:
    """缓存 ``(autolife_min_open_m, autolife_max_open_m, max_policy_open_m)``，保证高频控制环零磁盘 I/O。"""
    resolved_cfg_path = cache_token[0]
    cfg = load_runtime_gripper_config(resolved_cfg_path or None)
    al_lo = float(cfg.autolife_gripper.min_open_m)
    al_hi = float(cfg.autolife_gripper.max_open_m)
    pol_hi = max(float(cfg.pika_gripper.max_open_m), al_hi)
    return (al_lo, al_hi, pol_hi)


def resolve_autolife_gripper_bounds_m(
    *, embodiment_config_path: str | Path | None = None
) -> tuple[float, float, float]:
    """解析 ``(autolife_min_open_m, autolife_max_open_m, max_policy_open_m)``（单位：米）。"""
    return _cached_gripper_bounds_m(_override_cache_token(embodiment_config_path, "gripper_mapping.yaml"))


def encode_robot_observation_state_20d(
    obs: Any,
    *,
    T_base_from_table: np.ndarray,
    reference: str = "pad_bbox_center",
    dynamic_e: bool = False,
    T_robot_E_left: np.ndarray | None = None,
    T_robot_E_right: np.ndarray | None = None,
    clip_gripper: bool = False,
    autolife_min_open_m: float = 0.0,
    autolife_max_open_m: float = DEFAULT_AUTOLIFE_MAX_OPEN_M,
) -> np.ndarray:
    """将 ``RobotObservation``（``*_gripper_01`` 换算为 AutoLife 1:1 真实物理开度米数）编码为 20D 状态。"""
    T_B_wl = make_validated_se3(quat_xyzw_to_rotmat(obs.left_quat_xyzw), obs.left_pos)
    T_B_wr = make_validated_se3(quat_xyzw_to_rotmat(obs.right_quat_xyzw), obs.right_pos)
    g_l_m = autolife_gripper_01_to_m(
        obs.left_gripper_01,
        "obs.left_gripper_01",
        min_close_m=autolife_min_open_m,
        max_open_m=autolife_max_open_m,
        clip=clip_gripper,
    )
    g_r_m = autolife_gripper_01_to_m(
        obs.right_gripper_01,
        "obs.right_gripper_01",
        min_close_m=autolife_min_open_m,
        max_open_m=autolife_max_open_m,
        clip=clip_gripper,
    )
    return encode_autolife_state_20d(
        T_B_wl,
        g_l_m,
        T_B_wr,
        g_r_m,
        T_base_from_table=T_base_from_table,
        reference=reference,
        dynamic_e=dynamic_e,
        T_robot_E_left=T_robot_E_left, T_robot_E_right=T_robot_E_right,
        clip_gripper=clip_gripper,
        max_open_m=max(DEFAULT_PIKA_MAX_OPEN_M, autolife_max_open_m),
    )


def observation_to_state_vector(
    obs: Any,  # 当前帧 C1 RobotObservation 观测对象
    state_format: str = CANONICAL_TABLE_STATE_FORMAT,
    *,  # 以下均为关键字参数
    reference: str = "pad_bbox_center",  # 规范化 20D 编码的末端参考点定义
    dynamic_e: bool = False,
    gripper_mapper: AutolifeGripperRangeMapper | None = None,
    T_robot_E_left: np.ndarray | None = None,
    T_robot_E_right: np.ndarray | None = None,
    T_base_from_table: np.ndarray | None = None,
    embodiment_config_path: str | Path | None = None,  # 可选自定义 config/ 标定配置路径
) -> np.ndarray:  # 返回连续内存的一维 float32 状态向量
    """把 C1 ``RobotObservation`` 编码为有限的一维 float32 策略状态向量。"""
    if as_strict_bool(dynamic_e, "dynamic_e") and state_format not in CANONICAL_STATE_FORMATS:
        raise ValueError("Dynamic E requires a canonical table state.")
    if state_format == "zeros32":  # 占位格式直接返回 32 维全零向量
        return np.zeros((32,), dtype=np.float32)  # 无需读取观测字段

    if state_format in CANONICAL_STATE_FORMATS:
        if T_base_from_table is None:
            raise ValueError("Table policy requires a measured T_base_from_table.")
        if gripper_mapper is None:
            lo, hi, _ = resolve_autolife_gripper_bounds_m(embodiment_config_path=embodiment_config_path)
        else:
            lo, hi = gripper_mapper.min_open_m, gripper_mapper.max_open_m
        state = encode_robot_observation_state_20d(
            obs, T_base_from_table=T_base_from_table, reference=reference,
            dynamic_e=dynamic_e,
            T_robot_E_left=T_robot_E_left, T_robot_E_right=T_robot_E_right,
            autolife_min_open_m=lo, autolife_max_open_m=hi,
        )
        return np.ascontiguousarray(state, dtype=np.float32)

    left_pos = as_finite_vec(obs.left_pos, 3, "obs.left_pos")
    right_pos = as_finite_vec(obs.right_pos, 3, "obs.right_pos")
    left_q = as_finite_vec(obs.left_quat_xyzw, 4, "obs.left_quat_xyzw")
    right_q = as_finite_vec(obs.right_quat_xyzw, 4, "obs.right_quat_xyzw")
    left_g = as_finite_float(obs.left_gripper_01, "obs.left_gripper_01")
    right_g = as_finite_float(obs.right_gripper_01, "obs.right_gripper_01")

    lg_arr = np.array([left_g], dtype=np.float32)  # 包装左夹爪为单元素 float32 数组便于拼接
    rg_arr = np.array([right_g], dtype=np.float32)  # 包装右夹爪为单元素 float32 数组便于拼接
    if state_format == "eef20d":  # 基座系 20D 格式：每臂 xyz + 列优先 rot6d + 夹爪
        left_r6 = rotmat_to_rot6d_col_major(quat_xyzw_to_rotmat(left_q)).astype(np.float32)  # 左腕旋转转列优先 rot6d
        right_r6 = rotmat_to_rot6d_col_major(quat_xyzw_to_rotmat(right_q)).astype(np.float32)  # 右腕旋转转列优先 rot6d
        # 按 [L_pos(3), L_rot6d(6), L_g(1), R_pos(3), R_rot6d(6), R_g(1)] 顺序拼接 20 维
        vec = np.concatenate([left_pos.astype(np.float32), left_r6, lg_arr, right_pos.astype(np.float32), right_r6, rg_arr])
        return np.ascontiguousarray(vec, dtype=np.float32)  # 返回连续 float32 状态向量

    if state_format == "eef16d":  # 基座系 16D 格式：每臂 xyz + xyzw 四元数 + 夹爪
        # 按 [L_pos(3), L_quat(4), L_g(1), R_pos(3), R_quat(4), R_g(1)] 顺序拼接 16 维
        vec = np.concatenate([left_pos.astype(np.float32), left_q.astype(np.float32), lg_arr, right_pos.astype(np.float32), right_q.astype(np.float32), rg_arr])
        return np.ascontiguousarray(vec, dtype=np.float32)  # 返回连续 float32 状态向量

    raise ValueError(f"Unsupported state_format: {state_format!r}")  # 未识别格式立即报错避免静默误编码


def evaluate_state_distribution(  # 基于训练集 q01/q99 分位数评估输入状态是否发生分布外偏移（OOD）
    state: Any,  # 待检查的一维策略状态向量
    state_q01: Any,  # 训练集逐维 1% 分位数
    state_q99: Any,  # 训练集逐维 99% 分位数
    *,  # 以下为关键字参数
    ood_norm_limit: float = 1.15,  # 归一化绝对值阈值（q01→-1, q99→+1，超出视为 OOD）
) -> dict[str, Any]:  # 返回分布内判定、归一化向量与超限维度明细字典
    """对照训练集 ``[q01, q99]`` 分位数检查策略 ``observation.state`` 是否分布外（OOD）。"""
    s = as_real_numeric_array(state, "state", dtype=np.float64).reshape(-1)
    q01 = as_real_numeric_array(state_q01, "state_q01", dtype=np.float64).reshape(-1)
    q99 = as_real_numeric_array(state_q99, "state_q99", dtype=np.float64).reshape(-1)
    if s.shape != q01.shape or s.shape != q99.shape:
        raise ValueError(f"State/quantile shape mismatch: state={s.shape}, q01={q01.shape}, q99={q99.shape}")
    limit = as_finite_float(ood_norm_limit, "ood_norm_limit")
    if limit <= 0.0:
        raise ValueError(f"ood_norm_limit must be > 0, got {ood_norm_limit!r}")

    span = np.maximum(q99 - q01, 1e-6)  # 计算分位跨度并设 1e-6 下界防止常量维度除零
    norm = 2.0 * (s - q01) / span - 1.0  # 将 [q01, q99] 线性映射到 [-1, +1] 区间
    names = STATE_20D_DIM_NAMES if s.shape[0] == 20 else tuple(f"d{i}" for i in range(s.shape[0]))  # 20D 用语义短名，其余用 d0..dn
    ood_dims = [  # 收集绝对归一化值严格超出阈值的异常维度明细
        {  # 单维度 OOD 诊断条目
            "index": idx,  # 维度下标（0 起）
            "name": names[idx],  # 维度可读名称
            "value": round(float(s[idx]), 4),  # 原始状态数值（保留 4 位小数）
            "q01": round(float(q01[idx]), 4),  # 训练集 q01（保留 4 位小数）
            "q99": round(float(q99[idx]), 4),  # 训练集 q99（保留 4 位小数）
            "norm": round(float(norm[idx]), 3),  # 归一化偏移量（保留 3 位小数）
        }
        for idx in range(s.shape[0])  # 遍历全部状态维度
        if abs(float(norm[idx])) > limit  # 仅保留超出 ±ood_norm_limit 的维度
    ]
    return {  # 汇总 OOD 检查结论与诊断详情
        "in_distribution": len(ood_dims) == 0,  # 无任何超限维度即判定为分布内
        "ood_norm_limit": limit,  # 记录本次使用的判定阈值
        "max_abs_norm": round(float(np.max(np.abs(norm))), 4) if norm.size > 0 else 0.0,  # 全局最大绝对归一化偏差
        "norm": [round(float(v), 4) for v in norm.tolist()],  # 逐维归一化值列表
        "ood_dims": ood_dims,  # 超限维度详细列表
    }


__all__ = [
    "CANONICAL_STATE_FORMATS",
    "STATE_20D_DIM_NAMES",
    "STATE_20D_SHORT_NAMES",
    "VALID_STATE_FORMATS",
    "encode_robot_observation_state_20d",
    "evaluate_state_distribution",
    "load_runtime_gripper_config",
    "load_runtime_virtual_camera_config",
    "observation_to_state_vector",
    "resolve_autolife_gripper_bounds_m",
]
