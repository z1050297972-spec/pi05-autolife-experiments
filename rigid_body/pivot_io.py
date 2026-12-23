"""松灵 Pika 定点旋转位姿目录 / 捕捉 JSON 加载器与合成仿真基准数据构造。

与 ``rigid_body.pivot_solver`` 解耦：将磁盘 JSON 读取与合成基准数据生成集中在独立 IO 模块中。
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from rigid_body.pika_extrinsics import REFERENCE_SETBACK_M
from rigid_body.pivot_solver import solve_pivot_calibration
from se3_math.axis_angle import axis_angle_to_rotmat
from se3_math.euler_rpy import rpy_to_rotmat
from se3_math.quaternion import quat_xyzw_to_rotmat_euclidean


def _parse_numeric_vector(raw: Any, expected_len: int, label: str) -> np.ndarray:
    """严格解析定长有限实数向量，拒绝布尔值、非数字元素与非列表输入。"""
    if not isinstance(raw, (list, tuple)) or len(raw) != expected_len:
        raise ValueError(f"Expected {expected_len}-element numeric list for {label}, got {raw!r}.")
    vals: list[float] = []
    for v in raw:
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            raise ValueError(f"Non-numeric value in {label}: {v!r}.")
        fv = float(v)
        if not math.isfinite(fv):
            raise ValueError(f"Non-finite value in {label}: {v!r}.")
        vals.append(fv)
    return np.asarray(vals, dtype=np.float64)


def load_pika_pose_dir(pose_dir: Path | str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """读取松灵 Pika 采集目录 ``localization/pose/pika_{l,r}`` 下的全部时间戳 JSON 位姿帧。"""
    pdir = Path(pose_dir)
    if not pdir.is_dir():
        raise FileNotFoundError(f"Pose directory not found: {pdir}")
    files = sorted(pdir.glob("[0-9]*.json"), key=lambda p: float(p.stem))
    if not files:
        raise ValueError(f"No timestamped pose JSON files found in {pdir}")
    ts_list: list[float] = []
    pos_list: list[np.ndarray] = []
    rot_list: list[np.ndarray] = []
    for p in files:
        d = json.loads(p.read_text(encoding="utf-8"))
        if not isinstance(d, dict):
            raise ValueError(f"Pose JSON is not an object: {p}")
        vals = _parse_numeric_vector([d.get(k) for k in ("x", "y", "z", "roll", "pitch", "yaw")], 6, str(p))
        ts_list.append(float(p.stem))
        pos_list.append(vals[:3])
        rot_list.append(rpy_to_rotmat(float(vals[3]), float(vals[4]), float(vals[5])))
    return (
        np.asarray(ts_list, dtype=np.float64),
        np.asarray(pos_list, dtype=np.float64),
        np.asarray(rot_list, dtype=np.float64),
    )


def load_pivot_capture_with_metadata(
    json_path: Path | str,
    *,
    expected_side: str | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    """读取离线定点旋转捕捉 JSON（严格校验布尔/非有限值与 ``side`` / ``pivot_point`` 元数据）。"""
    path = Path(json_path)
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not isinstance(data.get("poses"), list) or not data["poses"]:
        raise ValueError(f"Expected JSON object with non-empty 'poses' list: {path}")

    meta_side = data.get("side")
    if meta_side is not None:
        if meta_side not in ("left", "right"):
            raise ValueError(f"Invalid 'side' metadata in {path}: {meta_side!r}.")
        if expected_side is not None and meta_side != expected_side:
            raise ValueError(
                f"Capture file {path} belongs to side={meta_side!r}, conflicts with requested side={expected_side!r}."
            )

    meta_pivot_point = data.get("pivot_point")
    if meta_pivot_point is not None and meta_pivot_point not in REFERENCE_SETBACK_M:
        raise ValueError(f"Invalid 'pivot_point' metadata in {path}: {meta_pivot_point!r}.")

    ts_list: list[float] = []
    pos_list: list[np.ndarray] = []
    rot_list: list[np.ndarray] = []
    for i, item in enumerate(data["poses"]):
        if not isinstance(item, dict):
            raise ValueError(f"Pose entry #{i} is not an object.")
        raw_t = item.get("t", i * 0.004)
        if isinstance(raw_t, bool) or not isinstance(raw_t, (int, float)) or not math.isfinite(float(raw_t)):
            raise ValueError(f"Pose entry #{i} has invalid timestamp: {raw_t!r}.")
        ts_list.append(float(raw_t))
        pos = _parse_numeric_vector(item.get("position"), 3, f"poses[{i}].position")
        if "quat_xyzw" in item:
            q = _parse_numeric_vector(item["quat_xyzw"], 4, f"poses[{i}].quat_xyzw")
            R = quat_xyzw_to_rotmat_euclidean(q)
        elif "rpy_rad" in item:
            r, p_ang, y = _parse_numeric_vector(item["rpy_rad"], 3, f"poses[{i}].rpy_rad")
            R = rpy_to_rotmat(float(r), float(p_ang), float(y))
        else:
            raise ValueError(f"Pose entry #{i} must provide 'quat_xyzw' or 'rpy_rad'.")
        pos_list.append(pos)
        rot_list.append(R)

    meta = {
        "side": meta_side,
        "pivot_point": meta_pivot_point,
        "topic": data.get("topic"),
    }
    return (
        np.asarray(ts_list, dtype=np.float64),
        np.asarray(pos_list, dtype=np.float64),
        np.asarray(rot_list, dtype=np.float64),
        meta,
    )


def load_pivot_capture_json(json_path: Path | str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """读取离线定点旋转捕捉 JSON，返回 ``(timestamps, positions, rotations)``。"""
    ts, pos, rot, _ = load_pivot_capture_with_metadata(json_path)
    return ts, pos, rot


def run_synthetic_pivot_benchmark(
    true_residual_m: tuple[float, float, float] = (0.0185, -0.0024, -0.0072),
    *,
    n_frames: int = 360,
    pos_noise_std_m: float = 0.0005,
    rot_noise_std_deg: float = 0.2,
    outlier_fraction: float = 0.05,
    seed: int = 42,
) -> tuple[dict[str, Any], np.ndarray, np.ndarray]:
    """构造带真实测量噪声与突发跳变的 3D 定点旋转仿真基准，用于验证求解精度。"""
    rng = np.random.default_rng(seed)
    t_true = np.asarray(true_residual_m, dtype=np.float64)
    p_pivot_true = np.array([0.45, 0.20, 0.85], dtype=np.float64)

    ts = np.linspace(0.0, 12.0, n_frames)
    rotations = np.empty((n_frames, 3, 3), dtype=np.float64)
    positions = np.empty((n_frames, 3), dtype=np.float64)
    for i, tau in enumerate(ts):
        roll = math.radians(32.0 * math.sin(0.9 * tau))
        pitch = math.radians(28.0 * math.cos(0.7 * tau))
        yaw = math.radians(38.0 * math.sin(0.55 * tau + 0.6))
        R_clean = rpy_to_rotmat(roll, pitch, yaw)
        p_clean = p_pivot_true - R_clean @ t_true
        noise_axis = rng.normal(size=3)
        noise_ang = math.radians(float(rng.normal(0.0, rot_noise_std_deg)))
        rotations[i] = axis_angle_to_rotmat(noise_axis, noise_ang) @ R_clean
        positions[i] = p_clean + rng.normal(0.0, pos_noise_std_m, size=3)

    n_out = int(round(n_frames * outlier_fraction))
    if n_out > 0:
        out_idx = rng.choice(n_frames, size=n_out, replace=False)
        for idx in out_idx:
            jump_dir = rng.normal(size=3)
            jump_dir /= np.linalg.norm(jump_dir)
            positions[idx] += jump_dir * float(rng.uniform(0.06, 0.12))

    res = solve_pivot_calibration(
        positions,
        rotations,
        timestamps=ts,
        pivot_point_name="distal_tip",
        tip_to_canonical_setback_m=0.0,
    )
    t_est = np.asarray(res["t_pika_from_pivot_point_m"], dtype=np.float64)
    res["true_residual_m"] = t_true.tolist()
    res["estimation_error_mm"] = round(float(np.linalg.norm(t_est - t_true) * 1000.0), 4)
    return res, positions, rotations


__all__ = [
    "load_pika_pose_dir",
    "load_pivot_capture_json",
    "load_pivot_capture_with_metadata",
    "run_synthetic_pivot_benchmark",
]
