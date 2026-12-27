"""Pika 原生采集数据 → π0.5 微调就绪 LeRobot v3.0 纯格式转换器（inter_hand + 虚拟相机）。

严格复用下层模块，零重复实现：
- ``data_pipeline.raw_sync``：目录发现、对齐切段（因果 ZOH 桥接 + 双击裁剪）、通道流/夹爪/指令读取
- ``se3_math`` / ``embodiment_specs`` / ``gripper_mapping`` / ``policy_contract``：SE(3) 几何、Pika 规范外参与 20D 状态/动作编码
- ``spatial_calibration`` / ``virtual_camera``：单帧位姿 JSON、手眼外参 YAML 加载与三路虚拟相机重映射
- ``data_pipeline.umi_strip``：50 步块锚定统计、标定指纹、路径防重叠与 JSON 落盘
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
import os
from pathlib import Path
import re
from typing import Any

import numpy as np

from data_pipeline.raw_sync.channel_loader import (
    discover_episode_dirs,
    load_gripper_json_distance_m,
    load_raw_channel,
    read_episode_instruction,
)
from data_pipeline.raw_sync.double_click_trim import DEFAULT_DOUBLE_CLICK_TRIM_CONFIG, DoubleClickTrimConfig
from data_pipeline.raw_sync.episode_aligner import align_and_filter_episode
from data_pipeline.raw_sync.models import FilterConfig
from data_pipeline.raw_sync.timestamp_cadence import nearest_indices, parse_timestamp_ns
from data_pipeline.table_poses import table_segment_summary, write_table_poses
from data_pipeline.umi_strip.chunk_stats import compute_chunk_anchored_stats_from_episodes
from data_pipeline.umi_strip.meta_pass import compute_calibration_fingerprint
from data_pipeline.umi_strip.parquet_io import (
    check_non_overlapping_paths,
    resolve_dataset_destination,
    staged_dataset,
    write_json,
)
from embodiment_specs import (
    HEAD_POSE_CHANNEL,
    HEAD_RAW_CHANNEL,
    LEFT_GRIPPER_CHANNEL,
    LEFT_POSE_CHANNEL,
    LEFT_RAW_CHANNEL,
    RIGHT_GRIPPER_CHANNEL,
    RIGHT_POSE_CHANNEL,
    RIGHT_RAW_CHANNEL,
    VALID_ARM_SIDES,
    get_nominal_pika_canonical_transform,
    pika_pose_to_canonical,
)
from gripper_mapping import DEFAULT_PIKA_MAX_OPEN_M, clamp_gripper_m
from policy_contract import (
    ACTION_20D_NAMES,
    CANONICAL_C_STATE_FORMAT,
    CANONICAL_INIT_STATE_FORMAT,
    CANONICAL_INTER_HAND_STATE_FORMAT,
    DEFAULT_UMI_EGO_STATE_FORMAT,
    EXPECTED_CAMERA_FEATURE_MAP_BY_MODE,
    EXPECTED_EMPTY_CAMERAS_BY_MODE,
    EXPECTED_GRIPPER_UNIT,
    SCHEME_A_ACTION_FIELDS,
    STATE_20D_NAMES,
    compose_step_deltas_to_chunk_anchored,
    encode_pika_episode_init_anchored_states_20d,
    encode_pika_state_20d,
    encode_trajectory_step_actions_20d,
    pack_state_20d_from_se3,
    resolve_effective_state_format,
    validate_state_mode,
)
from relative_pose import express_pose_in_reference
from se3_math import as_strict_bool, pose9d_col_major_to_se3, se3_error, validate_se3
from spatial_calibration import load_calibrated_pivot_translation, load_pose_json_se3
from virtual_camera import (
    DEFAULT_VIRTUAL_CAMERA_CONFIG_PATH, VirtualCameraConfig, load_ego_extrinsics_se3, load_virtual_camera_config,
)

DEFAULT_PI05_CHUNK_SIZE: int = 50
DEFAULT_VIRTUAL_CAMERA_MODE = "legacy_close_head_leveled"
VALID_VIRTUAL_CAMERA_MODES: tuple[str, ...] = ("none", "unified", "legacy_close_head_leveled")
_MAX_HEAD_POSE_ROLL_SYNC_NS = 100_000_000


@dataclass(frozen=True)
class Stage1Config:
    mode: str = "umi_ego"
    target_fps: float = 30.0
    min_segment_frames: int = 30
    require_head_pose: bool | None = None

    def filter_config(self, *, trim_double_click: bool) -> FilterConfig:
        return FilterConfig(
            mode=validate_state_mode(self.mode),
            require_head_pose=self.require_head_pose if self.require_head_pose is not None else self.mode == "umi_ego",
            target_fps=float(self.target_fps),
            min_segment_frames=self.min_segment_frames,
            bridge_single_frame_drops=True,
            trim_double_click=trim_double_click,
            drop_idle_tail_fragments=True,
        )


@dataclass(frozen=True)
class AlignedSegment:
    start: int
    end: int
    length: int
    matched_files: dict[str, list[str]]


def align_trim_and_segment_episode(
    episode_dir: Path | str,
    stage1_cfg: Stage1Config | None = None,
    trim_cfg: DoubleClickTrimConfig | None = None,
) -> dict[str, Any]:
    s1 = stage1_cfg or Stage1Config()
    tc = trim_cfg or DEFAULT_DOUBLE_CLICK_TRIM_CONFIG
    plan = align_and_filter_episode(Path(episode_dir), s1.filter_config(trim_double_click=tc.enabled), trim_cfg=tc)
    return {
        "plan": plan,
        "kept_segments": [
            AlignedSegment(seg.start, seg.end, seg.length, mf)
            for seg, mf in zip(plan.kept_segments, plan.segment_matched_files)
        ],
    }


def resolve_state_format(mode: str, state_format: str | None = None, *, legacy_default_c: bool = False) -> str:
    as_strict_bool(legacy_default_c, "legacy_default_c")
    resolved_mode = validate_state_mode(mode)
    if state_format is None or state_format == "auto":
        if resolved_mode == "umi":
            return CANONICAL_INTER_HAND_STATE_FORMAT
        return CANONICAL_C_STATE_FORMAT if legacy_default_c and state_format is None else DEFAULT_UMI_EGO_STATE_FORMAT
    return resolve_effective_state_format(resolved_mode, state_format, caller="pi05_export")


def compute_pi05_segment_state_action(
    T_W_pika_l: list[np.ndarray],
    T_W_pika_r: list[np.ndarray],
    grip_l_m: list[float],
    grip_r_m: list[float],
    *,
    mode: str,
    state_format: str | None = None,
    T_W_head: list[np.ndarray] | None = None,
    T_head_from_C: np.ndarray | None = None,
    T_pika_l_from_E: np.ndarray | None = None,
    T_pika_r_from_E: np.ndarray | None = None,
    max_open_m: float = DEFAULT_PIKA_MAX_OPEN_M,
) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
    canonical = _canonical_measurements(
        T_W_pika_l, T_W_pika_r, grip_l_m, grip_r_m, T_pika_l_from_E, T_pika_r_from_E, max_open_m
    )
    return _encode_canonical(
        *canonical, resolve_state_format(mode, state_format, legacy_default_c=True), T_W_head, T_head_from_C, max_open_m
    )


def _canonical_measurements(
    T_W_pika_l: list[np.ndarray], T_W_pika_r: list[np.ndarray], grip_l_m: list[float], grip_r_m: list[float],
    T_pika_l_from_E: np.ndarray | None, T_pika_r_from_E: np.ndarray | None, max_open_m: float,
) -> tuple[list[np.ndarray], list[np.ndarray], list[float], list[float]]:
    L = len(T_W_pika_l)
    if L < 2 or not (len(T_W_pika_r) == len(grip_l_m) == len(grip_r_m) == L):
        raise ValueError(f"Mismatched or too-short segment arrays (L={L})")
    T_pl_E = get_nominal_pika_canonical_transform("left") if T_pika_l_from_E is None else validate_se3(T_pika_l_from_E)
    T_pr_E = get_nominal_pika_canonical_transform("right") if T_pika_r_from_E is None else validate_se3(T_pika_r_from_E)
    T_W_El = [pika_pose_to_canonical(T_W_pika_l[t], "left", T_pika_E=T_pl_E) for t in range(L)]
    T_W_Er = [pika_pose_to_canonical(T_W_pika_r[t], "right", T_pika_E=T_pr_E) for t in range(L)]
    g_l = [clamp_gripper_m(d, max_open_m=max_open_m) for d in grip_l_m]
    g_r = [clamp_gripper_m(d, max_open_m=max_open_m) for d in grip_r_m]

    return T_W_El, T_W_Er, g_l, g_r


def _encode_canonical(
    T_W_El: list[np.ndarray], T_W_Er: list[np.ndarray], g_l: list[float], g_r: list[float],
    resolved_sf: str, T_W_head: list[np.ndarray] | None, T_head_from_C: np.ndarray | None, max_open_m: float,
) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
    L = len(T_W_El)
    if resolved_sf == CANONICAL_INIT_STATE_FORMAT:
        states_f64 = encode_pika_episode_init_anchored_states_20d(
            T_W_El, g_l, T_W_Er, g_r, max_open_m=max_open_m
        )
    elif resolved_sf == CANONICAL_C_STATE_FORMAT:
        if T_W_head is None or len(T_W_head) != L or T_head_from_C is None:
            raise ValueError("canonical_c_e_star_20d requires T_W_head (length L) and T_head_from_C")
        T_hC = validate_se3(T_head_from_C)
        states_f64 = np.stack(
            [
                encode_pika_state_20d(
                    T_W_El[t], g_l[t], T_W_Er[t], g_r[t],
                    mode="umi_ego", T_W_head=T_W_head[t], T_head_C=T_hC, max_open_m=max_open_m,
                )
                for t in range(L)
            ],
            axis=0,
        )
    else:
        states_f64 = np.stack(
            [
                encode_pika_state_20d(T_W_El[t], g_l[t], T_W_Er[t], g_r[t], mode="umi", max_open_m=max_open_m)
                for t in range(L)
            ],
            axis=0,
        )

    actions_f64 = encode_trajectory_step_actions_20d(T_W_El, g_l, T_W_Er, g_r, max_open_m=max_open_m)
    max_pos_err_m = 0.0
    max_rot_err_deg = 0.0
    for T_series, col_offset in ((T_W_El, 0), (T_W_Er, 10)):
        T_rec = T_series[0].copy()
        for t in range(L - 1):
            T_rec = T_rec @ pose9d_col_major_to_se3(actions_f64[t, col_offset : col_offset + 9])
            err = se3_error(T_rec, T_series[t + 1])
            max_pos_err_m = max(max_pos_err_m, err["pos_err_m"])
            max_rot_err_deg = max(max_rot_err_deg, err["rot_err_deg"])
    if max_pos_err_m > 1e-6 or max_rot_err_deg > 1e-4:
        raise RuntimeError(
            f"Stage 3 round-trip check failed: max_pos_err={max_pos_err_m:.3e} m, max_rot_err={max_rot_err_deg:.3e} deg"
        )
    states_f32 = states_f64.astype(np.float32)
    actions_f32 = actions_f64.astype(np.float32)
    if not (np.all(np.isfinite(states_f32)) and np.all(np.isfinite(actions_f32))):
        raise ValueError("Non-finite values produced in 20D state/action")
    return (
        states_f32,
        actions_f32,
        {
            "roundtrip_max_pos_err_m": max_pos_err_m,
            "roundtrip_max_rot_err_deg": max_rot_err_deg,
            "left_grip_min_m": float(np.min(states_f32[:, 9])),
            "left_grip_max_m": float(np.max(states_f32[:, 9])),
            "right_grip_min_m": float(np.min(states_f32[:, 19])),
            "right_grip_max_m": float(np.max(states_f32[:, 19])),
        },
    )


def infer_mode(requested_mode: str, sample_episode: Path) -> str:
    if requested_mode in ("umi_ego", "umi"):
        return requested_mode
    return "umi_ego" if (sample_episode / HEAD_RAW_CHANNEL).is_dir() else "umi"


def load_segment_measurements(
    ep_dir: Path,
    matched_files: dict[str, list[str]],
    *,
    include_head: bool,
    pose_loader: Callable[[Path], np.ndarray] = load_pose_json_se3,
    grip_loader: Callable[[Path], float] = load_gripper_json_distance_m,
) -> tuple[list[np.ndarray], list[np.ndarray], list[float], list[float], list[np.ndarray] | None]:
    """按过滤计划的顺序读取各通道；外部导出器对照时使用被验证版本自己的解析器。"""
    def poses(channel: str) -> list[np.ndarray]:
        return [pose_loader(ep_dir / channel / fn) for fn in matched_files[channel]]

    def grips(channel: str) -> list[float]:
        return [grip_loader(ep_dir / channel / fn) for fn in matched_files[channel]]

    return (
        poses(LEFT_POSE_CHANNEL), poses(RIGHT_POSE_CHANNEL),
        grips(LEFT_GRIPPER_CHANNEL), grips(RIGHT_GRIPPER_CHANNEL),
        poses(HEAD_POSE_CHANNEL) if include_head else None,
    )


def _encode_segment(
    ep_dir: Path,
    matched_files: dict[str, list[str]],
    *,
    T_W_table: np.ndarray | None,
    resolved_state_format: str,
    T_pl_E: np.ndarray,
    T_pr_E: np.ndarray,
    T_head_from_C: np.ndarray | None,
    max_open_m: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    T_W_pika_l, T_W_pika_r, g_l_m, g_r_m, T_W_head = load_segment_measurements(
        ep_dir, matched_files, include_head=resolved_state_format == CANONICAL_C_STATE_FORMAT
    )
    canonical = _canonical_measurements(T_W_pika_l, T_W_pika_r, g_l_m, g_r_m, T_pl_E, T_pr_E, max_open_m)
    states, actions, _ = _encode_canonical(*canonical, resolved_state_format, T_W_head, T_head_from_C, max_open_m)
    table_poses = None
    if T_W_table is not None:
        table_poses = np.stack([
            pack_state_20d_from_se3(
                express_pose_in_reference(T_W_table, left), gl,
                express_pose_in_reference(T_W_table, right), gr, max_open_m=max_open_m,
            )
            for left, right, gl, gr in zip(*canonical, strict=True)
        ])
    return states, actions, table_poses


def _build_virtual_camera_tools(
    *,
    resolved_mode: str,
    virtual_camera_mode: str,
    emb_cfg: VirtualCameraConfig | None,
    pika_head_fx_star: float | None,
    image_width: int,
    image_height: int,
) -> tuple[Any, Any, dict[str, Any] | None]:
    if virtual_camera_mode == "none":
        return None, None, None
    from virtual_camera import PikaGravityLeveledHeadRemapper, build_virtual_camera_rig

    if emb_cfg is None:
        raise ValueError("Missing virtual camera configuration")
    if (image_width, image_height) != (emb_cfg.virtual_camera_layer.width, emb_cfg.virtual_camera_layer.height):
        raise ValueError(
            f"Virtual camera resolution {(emb_cfg.virtual_camera_layer.width, emb_cfg.virtual_camera_layer.height)} "
            f"mismatches requested export {(image_width, image_height)}."
        )
    vc_rig = build_virtual_camera_rig(emb_cfg, profile="pika")
    head_remapper = None
    if virtual_camera_mode == "legacy_close_head_leveled" and resolved_mode == "umi_ego":
        head_remapper = PikaGravityLeveledHeadRemapper(emb_cfg, head_fx_star=pika_head_fx_star)
        head_fx: float | None = float(head_remapper.fx_star)
    elif resolved_mode == "umi_ego":
        head_fx = float(vc_rig.views["head"].K_star[0, 0])
    else:
        head_fx = None
    summary = {
        "mode": virtual_camera_mode,
        "embodiment_config": str(emb_cfg.source_path),
        "head_fx_star": head_fx,
        "wrist_fx_star": float(vc_rig.views["left_wrist"].K_star[0, 0]),
        "head_gravity_roll_leveled": bool(head_remapper is not None),
    }
    return vc_rig, head_remapper, summary


def _load_head_roll_poses(
    ep_dir: Path,
    cam_h_files: list[str],
    head_stream: Any,
    head_remapper: Any,
) -> tuple[list[np.ndarray], dict[str, float]]:
    cam_h_ts = np.fromiter(
        (parse_timestamp_ns(Path(fn).stem) for fn in cam_h_files),
        dtype=np.int64,
        count=len(cam_h_files),
    )
    near_idx = nearest_indices(cam_h_ts, head_stream.timestamps_ns)
    max_dt_ns = int(np.max(np.abs(cam_h_ts - head_stream.timestamps_ns[near_idx])))
    if max_dt_ns > _MAX_HEAD_POSE_ROLL_SYNC_NS:
        raise ValueError(f"{ep_dir.name}: head pose gap {max_dt_ns / 1e6:.2f} ms exceeds 100 ms.")
    cache: dict[str, np.ndarray] = {}
    poses: list[np.ndarray] = []
    rolls: list[float] = []
    for idx_h in near_idx.tolist():
        fn_h = head_stream.filenames[idx_h]
        if fn_h not in cache:
            cache[fn_h] = load_pose_json_se3(ep_dir / HEAD_POSE_CHANNEL / fn_h)
        T_h = cache[fn_h]
        poses.append(T_h)
        rolls.append(head_remapper.extract_head_optical_roll_deg(T_h))
    return poses, {
        "min_deg": round(float(np.min(rolls)), 3),
        "median_deg": round(float(np.median(rolls)), 3),
        "max_deg": round(float(np.max(rolls)), 3),
    }


def build_autolife_deploy_meta(
    *,
    mode: str,
    fps: int,
    chunk_size: int,
    handeye_yaml: Path | None = None,
    pika_left_offset_m: tuple[float, float, float] = (0.0, 0.0, 0.0),
    pika_right_offset_m: tuple[float, float, float] = (0.0, 0.0, 0.0),
    pika_offset_calibrated: bool | None = None,
    max_open_m: float = DEFAULT_PIKA_MAX_OPEN_M,
    camera_feature_map: dict[str, str],
    state_format: str | None = None,
    virtual_camera_mode: str = "none",
    virtual_camera_summary: dict[str, Any] | None = None,
    legacy_default_c: bool = True,
) -> dict[str, Any]:
    resolved_state_format = resolve_state_format(mode, state_format, legacy_default_c=legacy_default_c)
    head_pose_used = resolved_state_format == CANONICAL_C_STATE_FORMAT
    effective_handeye_yaml = Path(handeye_yaml) if (head_pose_used and handeye_yaml is not None) else None
    vc_head_fx = (
        float(virtual_camera_summary["head_fx_star"])
        if isinstance(virtual_camera_summary, dict) and virtual_camera_summary.get("head_fx_star") is not None
        else None
    )
    calibrated = (
        any(abs(v) > 1e-9 for v in (*pika_left_offset_m, *pika_right_offset_m))
        if pika_offset_calibrated is None
        else bool(pika_offset_calibrated)
    )
    meta: dict[str, Any] = {
        "schema_version": "1.0",
        **SCHEME_A_ACTION_FIELDS,
        "expected_state_format": resolved_state_format,
        "head_pose_used": head_pose_used,
        "empty_cameras": EXPECTED_EMPTY_CAMERAS_BY_MODE[mode],
        "mode": mode,
        "state_dim": 20,
        "action_dim": 20,
        "control_hz": float(fps),
        "chunk_size": int(chunk_size),
        "recommended_bringup_hz": 10.0,
        "recommended_bringup_k_exec": 10,
        "gripper_max_open_m": float(max_open_m),
        "pika_left_offset_m": [float(v) for v in pika_left_offset_m],
        "pika_right_offset_m": [float(v) for v in pika_right_offset_m],
        "pika_offset_calibrated": calibrated,
        "handeye_yaml": str(effective_handeye_yaml) if effective_handeye_yaml is not None else None,
        "camera_feature_map": dict(camera_feature_map),
        "calibration_fingerprint": compute_calibration_fingerprint(
            mode=mode,
            handeye_yaml=effective_handeye_yaml,
            pika_left_offset_m=pika_left_offset_m,
            pika_right_offset_m=pika_right_offset_m,
            max_open_m=max_open_m,
            state_format=resolved_state_format,
            virtual_camera_mode=virtual_camera_mode,
            virtual_head_fx_star=vc_head_fx,
        ),
    }
    if virtual_camera_mode != "none":
        meta["virtual_camera_enabled"] = True
        meta["virtual_camera_mode"] = virtual_camera_mode
        if virtual_camera_summary is not None:
            meta["virtual_camera_summary"] = virtual_camera_summary
    return meta


def export_dataset_to_pi05_lerobot(
    *,
    raw_dir: Path | str,
    target_dir: Path | str,
    dataset_name: str,
    task_prompt: str = "",
    episode_name: str = "",
    mode: str = "auto",
    state_format: str = "auto",
    handeye_yaml: Path | str | None = None,
    trim_double_click: bool = True,
    pika_left_offset_m: tuple[float, float, float] = (0.0, 0.0, 0.0),
    pika_right_offset_m: tuple[float, float, float] = (0.0, 0.0, 0.0),
    max_open_m: float = DEFAULT_PIKA_MAX_OPEN_M,
    fps: int = 30,
    chunk_size: int = DEFAULT_PI05_CHUNK_SIZE,
    image_width: int = 640,
    image_height: int = 480,
    min_segment_frames: int = 30,
    virtual_camera_mode: str = DEFAULT_VIRTUAL_CAMERA_MODE,
    embodiment_config_path: Path | str | None = None,
    pika_head_fx_star: float | None = None,
    table_calibration: Path | str | None = None,
    pika_pivot_reports: tuple[Path | str, Path | str] | None = None,
    dry_run: bool = False,
    overwrite: bool = True,
) -> dict[str, Any]:
    """将 Pika 原生采集目录转换为 π0.5 微调就绪 LeRobot v3.0 数据集（inter_hand + 虚拟相机）。"""
    raw_path = Path(raw_dir).expanduser().resolve()
    out_path = resolve_dataset_destination(target_dir)
    check_non_overlapping_paths(raw_path, out_path)
    output = None if dry_run else staged_dataset(out_path, overwrite=overwrite)
    if virtual_camera_mode not in VALID_VIRTUAL_CAMERA_MODES:
        raise ValueError(f"Unsupported virtual_camera_mode={virtual_camera_mode!r}; expected {VALID_VIRTUAL_CAMERA_MODES}")

    emb_cfg = None
    if table_calibration is not None or pika_pivot_reports is not None or virtual_camera_mode != "none":
        cfg_path = Path(embodiment_config_path or DEFAULT_VIRTUAL_CAMERA_CONFIG_PATH).expanduser().resolve()
        check_non_overlapping_paths(cfg_path / "virtual_camera.yaml" if cfg_path.is_dir() else cfg_path, out_path)
        emb_cfg = load_virtual_camera_config(cfg_path)
    table = None
    T_W_table = None
    if table_calibration is not None:
        from data_pipeline.table_calibration import load_table_calibration

        table_path = Path(table_calibration).expanduser().resolve()
        check_non_overlapping_paths(table_path, out_path)
        table = load_table_calibration(table_path, config=emb_cfg)
        T_W_table = np.asarray(table["T_world_from_table"], dtype=np.float64)

    episodes = discover_episode_dirs(raw_path, episode_name=episode_name)
    resolved_mode = validate_state_mode(infer_mode(mode, episodes[0]))
    resolved_state_format = resolve_state_format(resolved_mode, state_format, legacy_default_c=False)
    head_pose_used = resolved_state_format == CANONICAL_C_STATE_FORMAT
    resolved_handeye: Path | None = None
    T_head_from_C: np.ndarray | None = None
    if head_pose_used:
        if handeye_yaml is None:
            raise FileNotFoundError("ego_extrinsics.yaml is required when state_format='canonical_c_e_star_20d'.")
        resolved_handeye = Path(handeye_yaml).expanduser().resolve()
        T_head_from_C = load_ego_extrinsics_se3(resolved_handeye)

    vc_rig, head_remapper, vc_summary = _build_virtual_camera_tools(
        resolved_mode=resolved_mode,
        virtual_camera_mode=virtual_camera_mode,
        emb_cfg=emb_cfg,
        pika_head_fx_star=pika_head_fx_star,
        image_width=image_width,
        image_height=image_height,
    )

    if pika_pivot_reports is not None:
        if any(v != 0 for v in (*pika_left_offset_m, *pika_right_offset_m)):
            raise ValueError("Cannot combine explicit offsets with Pivot reports")
        reference = emb_cfg.gripper_reference
        offsets = []
        for side, path in zip(VALID_ARM_SIDES, pika_pivot_reports, strict=True):
            pivot_path = Path(path).expanduser().resolve()
            check_non_overlapping_paths(pivot_path, out_path)
            translation = load_calibrated_pivot_translation(
                pivot_path, side, expected_reference=reference, require_measured=True,
            )
            offsets.append(tuple(translation.tolist()))
        pika_left_offset_m, pika_right_offset_m = offsets

    T_pl_E = get_nominal_pika_canonical_transform("left", t_override_m=pika_left_offset_m)
    T_pr_E = get_nominal_pika_canonical_transform("right", t_override_m=pika_right_offset_m)
    sync_cfg = Stage1Config(
        mode=resolved_mode, target_fps=fps, min_segment_frames=min_segment_frames, require_head_pose=head_pose_used
    ).filter_config(trim_double_click=trim_double_click)
    episode_plans: list[dict[str, Any]] = []
    export_segments: list[dict[str, Any]] = []

    for ep_dir in episodes:
        plan = align_and_filter_episode(ep_dir, sync_cfg)
        print(
            f"[PI05] {ep_dir.name}: kept={plan.kept_frames}/{plan.total_grid_frames} "
            f"({plan.kept_ratio*100:.1f}%) segs={len(plan.kept_segments)} "
            f"bridged={plan.total_bridged_camera_frames}f trimmed={plan.trimmed_ref_frames}f",
            flush=True,
        )
        ep_prompt = task_prompt.strip() or read_episode_instruction(ep_dir) or dataset_name or "pika_task"
        head_stream = None
        if head_remapper is not None and (ep_dir / HEAD_POSE_CHANNEL).is_dir():
            try:
                head_stream = load_raw_channel(ep_dir, HEAD_POSE_CHANNEL)
            except ValueError:
                head_stream = None
        seg_summaries: list[dict[str, Any]] = []

        for seg_idx, (seg, matched_files) in enumerate(zip(plan.kept_segments, plan.segment_matched_files)):
            states, actions, table_poses = _encode_segment(
                ep_dir,
                matched_files,
                T_W_table=T_W_table,
                resolved_state_format=resolved_state_format,
                T_pl_E=T_pl_E,
                T_pr_E=T_pr_E,
                T_head_from_C=T_head_from_C,
                max_open_m=max_open_m,
            )
            head_roll_poses, head_roll_stats = (
                _load_head_roll_poses(ep_dir, matched_files[HEAD_RAW_CHANNEL], head_stream, head_remapper)
                if (head_stream is not None and head_remapper is not None)
                else (None, None)
            )
            seg_entry: dict[str, Any] = {
                "export_episode_index": len(export_segments),
                "source_episode": ep_dir.name,
                "segment_index": seg_idx,
                "ref_start": seg.start,
                "ref_end": seg.end,
                "length": seg.length,
                "task": ep_prompt,
            }
            if table_poses is not None:
                seg_entry.update(table_segment_summary(table_poses))
            if head_roll_stats is not None:
                seg_entry["head_gravity_roll_leveled_deg"] = head_roll_stats
            seg_summaries.append(seg_entry)
            export_segments.append(
                {
                    **seg_entry,
                    "episode_dir": ep_dir,
                    "matched_files": matched_files,
                    "table_poses": table_poses,
                    "states": states,
                    "actions": actions,
                    "head_roll_poses": head_roll_poses,
                }
            )
        episode_plans.append(
            {
                "episode_name": ep_dir.name,
                "kept_frames": plan.kept_frames,
                "total_ref_frames": plan.total_ref_frames,
                "total_grid_frames": plan.total_grid_frames,
                "trimmed_ref_frames": plan.trimmed_ref_frames,
                "trimmed_double_click": plan.trimmed_double_click,
                "total_bridged_camera_frames": plan.total_bridged_camera_frames,
                "bridged_camera_frames_by_channel": plan.bridged_camera_frames_by_channel,
                "verdict": plan.verdict,
                "exported_segments": seg_summaries,
            }
        )

    if not export_segments:
        raise RuntimeError("No valid aligned segments found to export.")

    camera_feature_map = dict(EXPECTED_CAMERA_FEATURE_MAP_BY_MODE[resolved_mode])
    chunk_stats = compute_chunk_anchored_stats_from_episodes(
        [(s["export_episode_index"], s["states"], s["actions"]) for s in export_segments],
        chunk_size=chunk_size,
        lock_identity_left_pose=(resolved_state_format == CANONICAL_INTER_HAND_STATE_FORMAT),
        max_open_m=max_open_m,
    )
    deploy_meta = build_autolife_deploy_meta(
        mode=resolved_mode,
        fps=fps,
        chunk_size=chunk_size,
        handeye_yaml=resolved_handeye,
        pika_left_offset_m=pika_left_offset_m,
        pika_right_offset_m=pika_right_offset_m,
        pika_offset_calibrated=True if pika_pivot_reports is not None else None,
        max_open_m=max_open_m,
        camera_feature_map=camera_feature_map,
        state_format=resolved_state_format,
        virtual_camera_mode=virtual_camera_mode,
        virtual_camera_summary=vc_summary,
        legacy_default_c=False,
    )
    state_frame_map = {
        CANONICAL_INTER_HAND_STATE_FORMAT: "inter_hand_relative_E_left",
        CANONICAL_INIT_STATE_FORMAT: "episode_init_anchored_E_star_t0",
        CANONICAL_C_STATE_FORMAT: "head_camera_optical_C",
    }
    report: dict[str, Any] = {
        "schema": "pika_pi05_canonical_e_star_20d_v1",
        "mode": resolved_mode,
        "expected_state_format": resolved_state_format,
        "head_pose_used": head_pose_used,
        "empty_cameras": EXPECTED_EMPTY_CAMERAS_BY_MODE[resolved_mode],
        "alignment_policy": "causal_zoh_single_frame_bridge",
        "raw_dir": str(raw_path),
        "target_dir": str(out_path),
        "task_prompt_override": task_prompt.strip() or None,
        "fps": fps,
        "chunk_size": chunk_size,
        "image_size": [image_width, image_height],
        "camera_feature_map": camera_feature_map,
        "state_dim": 20,
        "action_dim": 20,
        "state_frame": state_frame_map[resolved_state_format],
        **SCHEME_A_ACTION_FIELDS,
        "gripper_normalization": {
            "unit": EXPECTED_GRIPPER_UNIT,
            "normalized": False,
            "min_m": 0.0,
            "max_open_m": max_open_m,
            "range": [0.0, max_open_m],
        },
        "handeye_yaml": str(resolved_handeye) if resolved_handeye is not None else None,
        "pika_left_offset_m": list(pika_left_offset_m),
        "pika_right_offset_m": list(pika_right_offset_m),
        "pika_offset_calibrated": deploy_meta["pika_offset_calibrated"],
        "calibration_fingerprint": deploy_meta["calibration_fingerprint"],
        "virtual_camera_mode": virtual_camera_mode,
        "virtual_camera_summary": vc_summary,
        "trim_double_click_enabled": trim_double_click,
        "total_source_episodes": len(episodes),
        "total_exported_episodes": len(export_segments),
        "total_exported_frames": sum(s["length"] for s in export_segments),
        "total_double_click_trimmed_frames": sum(p["trimmed_ref_frames"] for p in episode_plans),
        "total_bridged_camera_frames": sum(p["total_bridged_camera_frames"] for p in episode_plans),
        "chunk_anchored_stats_meta": chunk_stats["_meta"],
        "autolife_deploy_meta": deploy_meta,
        "episodes": episode_plans,
    }
    if pika_pivot_reports is not None:
        report["pika_pivot_reference"] = reference
    if table is not None:
        report["table_calibration"] = table
    if output is None:
        return report

    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    import cv2
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    features: dict[str, dict[str, Any]] = {
        "observation.state": {"dtype": "float32", "shape": (20,), "names": list(STATE_20D_NAMES)},
        "action": {"dtype": "float32", "shape": (20,), "names": list(ACTION_20D_NAMES)},
    }
    for cam_key in camera_feature_map.values():
        features[cam_key] = {"dtype": "video", "shape": (3, image_height, image_width), "names": ["channels", "height", "width"]}

    safe_repo_id = re.sub(r"[^A-Za-z0-9._/-]+", "_", f"{dataset_name}_pi05").strip("_") or "pika_pi05"
    with output as root:
        dataset = LeRobotDataset.create(
            repo_id=safe_repo_id,
            root=root,
            fps=fps,
            robot_type="pika_autolife_e_star_20d",
            features=features,
            use_videos=True,
            tolerance_s=0.0001,
            image_writer_processes=4,
            image_writer_threads=4,
        )
        try:
            for seg in export_segments:
                ep_dir = seg["episode_dir"]
                for i in range(seg["length"]):
                    frame = {"observation.state": seg["states"][i], "action": seg["actions"][i], "task": seg["task"]}
                    for ch, cam_key in camera_feature_map.items():
                        img_path = ep_dir / ch / seg["matched_files"][ch][i]
                        bgr = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
                        if bgr is None:
                            raise FileNotFoundError(f"Failed to read camera frame: {img_path}")
                        if vc_rig is not None:
                            if ch == HEAD_RAW_CHANNEL:
                                if head_remapper is not None:
                                    T_h_i = seg["head_roll_poses"][i] if seg["head_roll_poses"] is not None else None
                                    bgr, _, _ = head_remapper.remap(bgr, T_h_i, border_mode=cv2.BORDER_REPLICATE)
                                else:
                                    bgr = vc_rig.views["head"].remap(bgr, border_mode=cv2.BORDER_REPLICATE)
                            elif ch == LEFT_RAW_CHANNEL:
                                bgr = vc_rig.views["left_wrist"].remap(bgr, border_mode=cv2.BORDER_REPLICATE)
                            elif ch == RIGHT_RAW_CHANNEL:
                                bgr = vc_rig.views["right_wrist"].remap(bgr, border_mode=cv2.BORDER_REPLICATE)
                        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                        if rgb.shape[:2] != (image_height, image_width):
                            rgb = cv2.resize(rgb, (image_width, image_height), interpolation=cv2.INTER_AREA)
                        frame[cam_key] = rgb
                    dataset.add_frame(frame)
                dataset.save_episode()
        finally:
            dataset.finalize()

        meta_dir = root / "meta"
        (meta_dir / "episode_list.txt").write_text(
            "\n".join(f"{s['source_episode']}_seg{s['segment_index']} [{s['ref_start']}:{s['ref_end']})" for s in export_segments) + "\n",
            encoding="utf-8",
        )
        if table is not None:
            write_table_poses(meta_dir, export_segments, table)
        write_json(meta_dir / "pi05_export_report.json", report, indent=2, allow_nan=False)
        write_json(meta_dir / "pi05_chunk_anchored_stats.json", chunk_stats, indent=2, allow_nan=False)
        write_json(meta_dir / "autolife_deploy_meta.json", deploy_meta, indent=2, allow_nan=False)
    return report


__all__ = [
    "AlignedSegment",
    "CANONICAL_C_STATE_FORMAT",
    "CANONICAL_INIT_STATE_FORMAT",
    "CANONICAL_INTER_HAND_STATE_FORMAT",
    "DEFAULT_PI05_CHUNK_SIZE",
    "DEFAULT_PIKA_MAX_OPEN_M",
    "DEFAULT_VIRTUAL_CAMERA_MODE",
    "DoubleClickTrimConfig",
    "EXPECTED_GRIPPER_UNIT",
    "Stage1Config",
    "VALID_VIRTUAL_CAMERA_MODES",
    "align_trim_and_segment_episode",
    "build_autolife_deploy_meta",
    "clamp_gripper_m",
    "compose_step_deltas_to_chunk_anchored",
    "compute_calibration_fingerprint",
    "compute_pi05_segment_state_action",
    "export_dataset_to_pi05_lerobot",
    "infer_mode",
    "load_gripper_json_distance_m",
    "load_segment_measurements",
    "load_pose_json_se3",
    "resolve_state_format",
]
