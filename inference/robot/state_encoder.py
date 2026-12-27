"""机载观测 → 策略 20D/16D/32D 状态编码与训练集分布（OOD）诊断（零 ML 依赖）。

统一复用 ``embodiment_specs``、``gripper_mapping``、``policy_contract`` 与 ``se3_math``。
"""

from __future__ import annotations

import functools
import logging
from pathlib import Path
from typing import Any, Callable

import numpy as np

from embodiment_specs import (
    AUTOLIFE_T_HEAD_LINK_TO_OPTICAL,
    DEFAULT_BASE_LINK,
    DEFAULT_CAMERA_LINK,
    compute_autolife_head_link_pose,
)
from gripper_mapping import (
    DEFAULT_AUTOLIFE_MAX_OPEN_M,
    DEFAULT_PIKA_MAX_OPEN_M,
    autolife_gripper_01_to_m,
)
from inference.configs.loader import load_config_mapping
from policy_contract import (
    ALL_CANONICAL_STATE_FORMATS,
    CANONICAL_C_STATE_FORMAT,
    CANONICAL_INIT_STATE_FORMAT,
    STATE_20D_SHORT_NAMES,
    STATE_20D_SHORT_NAMES as STATE_20D_DIM_NAMES,
    encode_autolife_init_anchored_state_20d,
    encode_autolife_state_20d,
)
from se3_math import (
    as_finite_float,
    as_finite_vec,
    as_real_numeric_array,
    make_se3,
    make_validated_se3,
    quat_xyzw_to_rotmat,
    rotmat_to_rot6d_col_major,
    validate_se3,
)

_LOGGER = logging.getLogger("inference.safety_adapter")

CANONICAL_STATE_FORMATS: tuple[str, ...] = ALL_CANONICAL_STATE_FORMATS
VALID_STATE_FORMATS: tuple[str, ...] = (
    "eef20d",
    "eef16d",
    "zeros32",
    *CANONICAL_STATE_FORMATS,
)

VALID_HEAD_EXTRINSIC_PRESETS: tuple[str, ...] = ("urdf_cad", "live_ba", "virtual_c_star")

_WARNED_MISSING_LEG_WAIST: bool = False  # 模块级去重标记：仅首次缺失 leg_waist_deg 时打告警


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


@functools.lru_cache(maxsize=16)
def _cached_head_link_to_optical(preset: str, cache_token: tuple[str, int, int]) -> np.ndarray:
    if preset == "urdf_cad":
        return AUTOLIFE_T_HEAD_LINK_TO_OPTICAL
    resolved_cfg_path = cache_token[0]
    cfg = load_runtime_virtual_camera_config(resolved_cfg_path or None)
    if preset == "live_ba":
        if "live_ba" not in cfg.autolife_extrinsics_presets:
            raise ValueError(f"Preset 'live_ba' not found in {cfg.source_path}")
        mat = cfg.autolife_extrinsics_presets["live_ba"]["head"].T_parent_from_optical.copy()
        mat.setflags(write=False)
        return mat
    if preset == "virtual_c_star":
        from virtual_camera import head_camera_extrinsic

        mat = head_camera_extrinsic(cfg, "autolife_real")
        mat.setflags(write=False)
        return mat
    raise ValueError(
        f"Unsupported head_extrinsic_preset={preset!r}; expected one of {VALID_HEAD_EXTRINSIC_PRESETS}"
    )


def resolve_head_link_to_optical_extrinsic(
    head_extrinsic_preset: str = "urdf_cad",
    *,
    embodiment_config_path: str | Path | None = None,
) -> np.ndarray:
    """按预设名解析 ``T_{Link_Neck_Yaw_to_Head <- C_head}`` 4x4 外参矩阵副本。"""
    if head_extrinsic_preset not in VALID_HEAD_EXTRINSIC_PRESETS:
        raise ValueError(
            f"Unsupported head_extrinsic_preset={head_extrinsic_preset!r}; expected one of {VALID_HEAD_EXTRINSIC_PRESETS}"
        )
    token = ("", 0, 0) if head_extrinsic_preset == "urdf_cad" else _override_cache_token(
        embodiment_config_path, "virtual_camera.yaml"
    )
    return _cached_head_link_to_optical(head_extrinsic_preset, token).copy()


def resolve_head_camera_pose_from_obs(  # 按优先级从实时观测或回退参数解析 T_{B <- C_robot}
    obs: Any,  # C1 RobotObservation 观测对象
    *,  # 以下均强制使用关键字传参，防止外参/角度错位
    T_B_C_robot: Any | None = None,  # 显式指定的 4x4 头部相机光学系到基座变换（最高优先级）
    neck_deg_fallback: Any | None = None,  # 观测缺失 neck_deg 时的颈部关节角回退值（度）
    leg_waist_deg_fallback: Any | None = None,  # 观测缺失 leg_waist_deg 时的腿腰关节角回退值（度）
    require_full_head_pose: bool = False,  # 为 True 时禁止静默回退到零腿腰角（避免下蹲 ~93mm 偏差）
    head_extrinsic_preset: str = "urdf_cad",  # 头摄外参预设：urdf_cad | live_ba | virtual_c_star
    embodiment_config_path: str | Path | None = None,  # 可选自定义 config/ 标定配置路径
) -> np.ndarray:  # 返回有限的 4x4 float64 齐次变换矩阵 T_{B <- C_robot}
    """按严格优先级从实时 ``RobotObservation`` 解析 ``T_{B <- C_robot}``。"""
    global _WARNED_MISSING_LEG_WAIST  # 读写模块级告警去重标志

    if T_B_C_robot is not None:
        return validate_se3(T_B_C_robot)

    T_head_to_opt = resolve_head_link_to_optical_extrinsic(
        head_extrinsic_preset, embodiment_config_path=embodiment_config_path
    )

    head_pos = getattr(obs, "head_pos", None)  # 读取实时头部 link 位置（米）
    head_quat = getattr(obs, "head_quat_xyzw", None)  # 读取实时头部 link 四元数（xyzw）
    if head_pos is not None and head_quat is not None:  # 优先级 2：实时完整头部 link 位姿可用
        # 合成基座到 head_link 的 SE(3) 后右乘选定头摄外参（urdf_cad / live_ba / virtual_c_star）
        return make_se3(quat_xyzw_to_rotmat(head_quat), head_pos) @ T_head_to_opt

    obs_neck = getattr(obs, "neck_deg", None)  # 读取实时颈部关节角（度）
    neck_use = obs_neck if obs_neck is not None else neck_deg_fallback  # 优先级 3：优先实时颈部角，否则用回退值
    if neck_use is None:  # 若无显式矩阵、无实时头位姿且无任何颈部角则无法求解相机位姿
        # 抛出缺少头部相机位姿来源的明确错误
        raise ValueError(
            "canonical_c_e_star_20d requires live obs.head_pos/head_quat_xyzw, obs.neck_deg, "
            "explicit T_B_C_robot, or --neck-deg-fallback."
        )

    obs_lw = getattr(obs, "leg_waist_deg", None)  # 读取实时 4 轴腿腰关节角（度）
    lw_use = obs_lw if obs_lw is not None else leg_waist_deg_fallback  # 优先实时腿腰角，否则用回退值
    if lw_use is None:  # 缺失腿腰关节角时按严格模式或告警回退策略处理
        if require_full_head_pose:  # 标定实机模式下严禁静默假设零腿腰角（下蹲误差约 93 mm）
            # 拒绝静默零腰位回退并提示需要实时姿态或回退参数
            raise ValueError(
                "Calibrated live canonical_c_e_star_20d requires live obs.head_pos/head_quat_xyzw "
                "or obs.leg_waist_deg (or --leg-waist-deg-fallback); refusing silent zero-waist crouch bias (~93 mm)."
            )
        if not _WARNED_MISSING_LEG_WAIST:  # 非严格模式下仅首次告警，避免高频控制环刷屏
            # 提示正在以零腿腰角计算前额相机 FK，下蹲姿态下会引入高度偏差
            _LOGGER.warning(
                "RobotObservation has neither live head_pose nor leg_waist_deg; "
                "falling back to leg_waist_deg=(0,0,0,0) for forehead camera FK. "
                "If the robot is crouching, sync robot_safety/ros2_parsers.py or pass --leg-waist-deg-fallback."
            )
            _WARNED_MISSING_LEG_WAIST = True  # 置位去重标志，后续步不再重复告警
        lw_use = (0.0, 0.0, 0.0, 0.0)  # 回退至直立零位腿腰角（度）
    return compute_autolife_head_link_pose(neck_use, leg_waist_deg=lw_use) @ T_head_to_opt


def encode_robot_observation_state_20d(
    obs: Any,
    *,
    mode: str = "umi_ego",
    T_B_C_robot: Any | None = None,
    neck_deg_fallback: Any | None = None,
    leg_waist_deg: Any | None = None,
    reference: str = "pad_bbox_center",
    extra_joints_deg: dict[str, float] | None = None,
    kin: Any | None = None,
    camera_link: str = DEFAULT_CAMERA_LINK,
    base_link: str = DEFAULT_BASE_LINK,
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
    neck_use = None
    if mode == "umi_ego" and T_B_C_robot is None:
        obs_neck = getattr(obs, "neck_deg", None)
        neck_use = obs_neck if obs_neck is not None else neck_deg_fallback
    return encode_autolife_state_20d(
        T_B_wl,
        g_l_m,
        T_B_wr,
        g_r_m,
        mode=mode,
        T_B_C_robot=T_B_C_robot,
        neck_deg=neck_use,
        leg_waist_deg=leg_waist_deg,
        reference=reference,
        extra_joints_deg=extra_joints_deg,
        kin=kin,
        camera_link=camera_link,
        base_link=base_link,
        clip_gripper=clip_gripper,
        max_open_m=max(DEFAULT_PIKA_MAX_OPEN_M, autolife_max_open_m),
    )


def observation_to_state_vector(
    obs: Any,  # 当前帧 C1 RobotObservation 观测对象
    state_format: str = "eef20d",  # 目标状态格式（默认基座系 eef20d）
    *,  # 以下均为关键字参数
    reference: str = "pad_bbox_center",  # 规范化 20D 编码的末端参考点定义
    T_B_C_robot: Any | None = None,  # 显式头部相机外参（仅 ego 20D 格式使用）
    neck_deg_fallback: Any | None = None,  # 颈部关节角回退值（度，仅 ego 20D 使用）
    leg_waist_deg_fallback: Any | None = None,  # 腿腰关节角回退值（度，仅 ego 20D 使用）
    require_full_head_pose: bool = False,  # 是否强制要求完整头部/腿腰位姿（禁止静默零腰回退）
    init_anchor_obs: Any | None = None,  # 首帧锚定格式使用的参考初始观测（默认取当前帧）
    head_extrinsic_preset: str = "urdf_cad",  # 头摄外参预设：urdf_cad | live_ba | virtual_c_star
    embodiment_config_path: str | Path | None = None,  # 可选自定义 config/ 标定配置路径
) -> np.ndarray:  # 返回连续内存的一维 float32 状态向量
    """把 C1 ``RobotObservation`` 编码为有限的一维 float32 策略状态向量。"""
    if state_format == "zeros32":  # 占位格式直接返回 32 维全零向量
        return np.zeros((32,), dtype=np.float32)  # 无需读取观测字段

    left_pos = as_finite_vec(obs.left_pos, 3, "obs.left_pos")
    right_pos = as_finite_vec(obs.right_pos, 3, "obs.right_pos")
    left_q = as_finite_vec(obs.left_quat_xyzw, 4, "obs.left_quat_xyzw")
    right_q = as_finite_vec(obs.right_quat_xyzw, 4, "obs.right_quat_xyzw")
    left_g = as_finite_float(obs.left_gripper_01, "obs.left_gripper_01")
    right_g = as_finite_float(obs.right_gripper_01, "obs.right_gripper_01")

    if state_format in CANONICAL_STATE_FORMATS:  # 规范化相对坐标系 20D 状态分支（夹爪统一为 1:1 真实物理开度米数）
        al_lo_m, al_hi_m, pol_hi_m = resolve_autolife_gripper_bounds_m(embodiment_config_path=embodiment_config_path)
        left_g_m = autolife_gripper_01_to_m(
            left_g, "obs.left_gripper_01", min_close_m=al_lo_m, max_open_m=al_hi_m, clip=False
        )
        right_g_m = autolife_gripper_01_to_m(
            right_g, "obs.right_gripper_01", min_close_m=al_lo_m, max_open_m=al_hi_m, clip=False
        )
        T_B_wl = make_se3(quat_xyzw_to_rotmat(left_q), left_pos)  # 构造左腕 4x4 位姿 T_{B <- wl}
        T_B_wr = make_se3(quat_xyzw_to_rotmat(right_q), right_pos)  # 构造右腕 4x4 位姿 T_{B <- wr}
        if state_format == CANONICAL_INIT_STATE_FORMAT:  # 子分支 1：首帧锚定相对坐标系 20D
            anchor = obs if init_anchor_obs is None else init_anchor_obs  # 未传锚点时以当前帧自身为首帧锚点
            T_B_wl_0 = make_se3(  # 构造锚定时刻左腕初始位姿 T_{B <- wl,0}
                quat_xyzw_to_rotmat(np.asarray(anchor.left_quat_xyzw, dtype=np.float64).reshape(4)),
                np.asarray(anchor.left_pos, dtype=np.float64).reshape(3),
            )
            T_B_wr_0 = make_se3(  # 构造锚定时刻右腕初始位姿 T_{B <- wr,0}
                quat_xyzw_to_rotmat(np.asarray(anchor.right_quat_xyzw, dtype=np.float64).reshape(4)),
                np.asarray(anchor.right_pos, dtype=np.float64).reshape(3),
            )
            vec64 = encode_autolife_init_anchored_state_20d(
                T_B_wl,
                left_g_m,
                T_B_wr,
                right_g_m,
                T_B_wl_init=T_B_wl_0,
                T_B_wr_init=T_B_wr_0,
                reference=reference,
                max_open_m=pol_hi_m,
            )
        elif state_format == CANONICAL_C_STATE_FORMAT:  # 子分支 2：头部相机相对系 ego 20D
            T_BC = resolve_head_camera_pose_from_obs(
                obs,
                T_B_C_robot=T_B_C_robot,
                neck_deg_fallback=neck_deg_fallback,
                leg_waist_deg_fallback=leg_waist_deg_fallback,
                require_full_head_pose=require_full_head_pose,
                head_extrinsic_preset=head_extrinsic_preset,
                embodiment_config_path=embodiment_config_path,
            )
            vec64 = encode_autolife_state_20d(
                T_B_wl,
                left_g_m,
                T_B_wr,
                right_g_m,
                mode="umi_ego",
                T_B_C_robot=T_BC,
                reference=reference,
                max_open_m=pol_hi_m,
            )
        else:  # 子分支 3：标准 UMI 规范化 20D 状态（不依赖实时头相机）
            vec64 = encode_autolife_state_20d(
                T_B_wl, left_g_m, T_B_wr, right_g_m, mode="umi", reference=reference, max_open_m=pol_hi_m
            )
        return np.ascontiguousarray(vec64, dtype=np.float32)  # 转为内存连续的 float32 数组供网络序列化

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
    "VALID_HEAD_EXTRINSIC_PRESETS",
    "VALID_STATE_FORMATS",
    "encode_robot_observation_state_20d",
    "evaluate_state_distribution",
    "load_runtime_gripper_config",
    "load_runtime_virtual_camera_config",
    "observation_to_state_vector",
    "resolve_autolife_gripper_bounds_m",
    "resolve_head_camera_pose_from_obs",
    "resolve_head_link_to_optical_extrinsic",
]
