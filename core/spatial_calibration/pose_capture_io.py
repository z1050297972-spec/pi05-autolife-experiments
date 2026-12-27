"""通用单帧/目录位姿 JSON 解析、Pivot 捕捉与标定报告加载及合成仿真基准模块。"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from se3_math import (
    as_finite_float,
    as_finite_int,
    as_finite_vec,
    as_strict_bool,
    axis_angle_to_rotmat,
    make_validated_se3,
    quat_xyzw_to_rotmat,
    rpy_to_rotmat,
)
from spatial_calibration.pivot_solver import solve_pivot_calibration

_VALID_SIDES: tuple[str, str] = ("left", "right")
_QUAT_KEYS: tuple[str, str, str, str] = ("qx", "qy", "qz", "qw")
_RPY_KEYS: tuple[str, str, str] = ("roll", "pitch", "yaw")


def _validate_side_label(side: Any, name: str = "side") -> str:
    if not isinstance(side, str) or side not in _VALID_SIDES:
        raise ValueError(f"{name} must be one of {_VALID_SIDES}, got {side!r}.")
    return side


def _read_json_object(path: Path | str, label: str) -> tuple[Path, dict[str, Any]]:
    resolved = Path(path)
    if not resolved.is_file():
        raise FileNotFoundError(f"{label} not found: {resolved}")
    try:
        payload = json.loads(resolved.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ValueError(f"Failed to parse {label} {resolved}: {exc}") from exc
    if not isinstance(payload, dict):
        raise ValueError(f"{label} {resolved} root must be a JSON object.")
    return resolved, payload


def load_pose_json_se3(path: Path | str) -> np.ndarray:
    """读取单帧位姿 JSON（``{x, y, z}`` + ``{qx, qy, qz, qw}`` 或弧度制 ``{roll, pitch, yaw}``），返回 ``4x4 SE(3)``。"""
    p, d = _read_json_object(path, "Pose JSON")
    for k in ("x", "y", "z"):
        if k not in d:
            raise ValueError(f"Pose JSON {p} missing translation key {k!r}.")
    t = as_finite_vec([d["x"], d["y"], d["z"]], 3, f"{p}.xyz")

    present_q = [k for k in _QUAT_KEYS if k in d and d[k] is not None]
    if present_q:
        if len(present_q) != 4:
            raise ValueError(f"Pose JSON {p} has incomplete quaternion fields {present_q!r}.")
        q = as_finite_vec([d[k] for k in _QUAT_KEYS], 4, f"{p}.quat_xyzw")
        R = quat_xyzw_to_rotmat(q, name=f"{p}.quat_xyzw", norm_metric="l2")
    elif all(k in d and d[k] is not None for k in _RPY_KEYS):
        rpy = as_finite_vec([d[k] for k in _RPY_KEYS], 3, f"{p}.rpy_rad")
        R = rpy_to_rotmat(float(rpy[0]), float(rpy[1]), float(rpy[2]))
    else:
        raise ValueError(f"Pose JSON {p} must provide ('qx', 'qy', 'qz', 'qw') or ('roll', 'pitch', 'yaw').")

    return make_validated_se3(R, t)


def load_pose_dir(pose_dir: Path | str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """读取目录中全部数字时间戳命名的单帧位姿 JSON，返回 ``(timestamps_s, positions_m, rotations)``。"""
    pdir = Path(pose_dir)
    if not pdir.is_dir():
        raise FileNotFoundError(f"Pose directory not found: {pdir}")

    stamped_files: list[tuple[float, Path]] = []
    for p in pdir.glob("[0-9]*.json"):
        try:
            ts_val = float(p.stem)
        except ValueError as exc:
            raise ValueError(f"Invalid numeric timestamp filename in {pdir}: {p.name}") from exc
        if not math.isfinite(ts_val):
            raise ValueError(f"Non-finite timestamp filename in {pdir}: {p.name}")
        stamped_files.append((ts_val, p))

    if not stamped_files:
        raise ValueError(f"No timestamped pose JSON files found in {pdir}")
    stamped_files.sort(key=lambda item: (item[0], item[1].name))

    ts_list: list[float] = []
    pos_list: list[np.ndarray] = []
    rot_list: list[np.ndarray] = []
    for ts_val, p in stamped_files:
        T = load_pose_json_se3(p)
        ts_list.append(ts_val)
        pos_list.append(T[:3, 3])
        rot_list.append(T[:3, :3])

    return (
        np.asarray(ts_list, dtype=np.float64),
        np.asarray(pos_list, dtype=np.float64),
        np.asarray(rot_list, dtype=np.float64),
    )


def load_pivot_capture_with_metadata(
    json_path: Path | str,
    *,
    expected_side: str | None = None,
    allowed_references: Sequence[str] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    """读取离线定点旋转捕捉 JSON，严格校验位姿数值与可选 ``side`` / 参考点元数据。"""
    if expected_side is not None:
        _validate_side_label(expected_side, "expected_side")
    allowed_set: set[str] | None = None
    if allowed_references is not None:
        if isinstance(allowed_references, (str, bytes)):
            raise ValueError("allowed_references must be a sequence of reference names, not a bare string.")
        allowed_set = set(allowed_references)
        if not allowed_set or any(not isinstance(r, str) or not r.strip() for r in allowed_set):
            raise ValueError("allowed_references must contain non-empty strings.")

    path, data = _read_json_object(json_path, "Pivot capture JSON")
    poses = data.get("poses")
    if not isinstance(poses, list) or not poses:
        raise ValueError(f"Expected JSON object with non-empty 'poses' list: {path}")

    meta_side = data.get("side")
    if meta_side is not None:
        _validate_side_label(meta_side, f"{path}.side")
        if expected_side is not None and meta_side != expected_side:
            raise ValueError(
                f"Capture file {path} belongs to side={meta_side!r}, conflicts with requested side={expected_side!r}."
            )

    raw_ref_name = data.get("reference_name")
    raw_pivot_pt = data.get("pivot_point")
    if raw_ref_name is not None and raw_pivot_pt is not None and raw_ref_name != raw_pivot_pt:
        raise ValueError(
            f"Capture file {path} has conflicting reference_name={raw_ref_name!r} and pivot_point={raw_pivot_pt!r}."
        )
    meta_ref = raw_ref_name if raw_ref_name is not None else raw_pivot_pt
    if meta_ref is not None:
        if not isinstance(meta_ref, str) or not meta_ref.strip():
            raise ValueError(f"Invalid reference metadata in {path}: {meta_ref!r}.")
        if allowed_set is not None and meta_ref not in allowed_set:
            raise ValueError(
                f"Invalid reference metadata in {path}: {meta_ref!r}; allowed={sorted(allowed_set)}."
            )

    ts_list: list[float] = []
    pos_list: list[np.ndarray] = []
    rot_list: list[np.ndarray] = []
    for i, item in enumerate(poses):
        if not isinstance(item, dict):
            raise ValueError(f"Pose entry #{i} in {path} is not an object.")
        t_val = as_finite_float(item.get("t", i * 0.004), f"poses[{i}].t")
        pos = as_finite_vec(item.get("position"), 3, f"poses[{i}].position")
        if "quat_xyzw" in item and (item["quat_xyzw"] is not None or "rpy_rad" not in item):
            q = as_finite_vec(item["quat_xyzw"], 4, f"poses[{i}].quat_xyzw")
            R = quat_xyzw_to_rotmat(q, name=f"poses[{i}].quat_xyzw", norm_metric="l2")
        elif "rpy_rad" in item:
            rpy = as_finite_vec(item["rpy_rad"], 3, f"poses[{i}].rpy_rad")
            R = rpy_to_rotmat(float(rpy[0]), float(rpy[1]), float(rpy[2]))
        else:
            raise ValueError(f"Pose entry #{i} in {path} must provide 'quat_xyzw' or 'rpy_rad'.")
        ts_list.append(t_val)
        pos_list.append(pos)
        rot_list.append(R)

    meta = {
        "side": meta_side,
        "reference_name": meta_ref,
        "pivot_point": meta_ref,
        "topic": data.get("topic"),
    }
    return (
        np.asarray(ts_list, dtype=np.float64),
        np.asarray(pos_list, dtype=np.float64),
        np.asarray(rot_list, dtype=np.float64),
        meta,
    )


def load_pivot_capture_json(
    json_path: Path | str,
    *,
    expected_side: str | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """读取离线定点旋转捕捉 JSON，返回 ``(timestamps_s, positions_m, rotations)``。"""
    ts, pos, rot, _ = load_pivot_capture_with_metadata(json_path, expected_side=expected_side)
    return ts, pos, rot


def load_calibrated_pivot_translation(
    calibration_json_path: Path | str,
    side: str,
    *,
    expected_reference: str | None = None,
    expected_setback_m: float | None = None,
    setback_tol_m: float = 1e-6,
    allow_warn: bool = False,
    require_measured: bool = False,
) -> np.ndarray:
    """从单手或双臂汇总 Pivot 标定报告 JSON 读取平移向量，并按需校验 ``side`` / ``reference`` / ``setback_m``。"""
    valid_side = _validate_side_label(side, "side")
    as_strict_bool(allow_warn, "allow_warn")
    as_strict_bool(require_measured, "require_measured")
    tol_m = as_finite_float(setback_tol_m, "setback_tol_m", min_val=0.0)
    exp_sb = None if expected_setback_m is None else as_finite_float(expected_setback_m, "expected_setback_m")
    if expected_reference is not None and (not isinstance(expected_reference, str) or not expected_reference.strip()):
        raise ValueError(f"expected_reference must be a non-empty string, got {expected_reference!r}.")

    path, payload = _read_json_object(calibration_json_path, "Pivot calibration JSON")

    rec: dict[str, Any]
    if "pivot_calibration" in payload:
        piv_map = payload["pivot_calibration"]
        if not isinstance(piv_map, dict) or valid_side not in piv_map or not isinstance(piv_map[valid_side], dict):
            raise ValueError(f"Combined pivot report {path} lacks dict entry pivot_calibration[{valid_side!r}].")
        rec = piv_map[valid_side]
    elif "arms" in payload and isinstance(payload["arms"], dict):
        piv_map = payload["arms"]
        if valid_side not in piv_map or not isinstance(piv_map[valid_side], dict):
            raise ValueError(f"Combined pivot report {path} lacks dict entry arms[{valid_side!r}].")
        rec = piv_map[valid_side]
    elif "status" not in payload and any(k in payload for k in _VALID_SIDES):
        if valid_side not in payload or not isinstance(payload[valid_side], dict):
            raise ValueError(f"Combined pivot report {path} lacks dict entry {valid_side!r}.")
        rec = payload[valid_side]
    else:
        rec = payload

    rec_side = rec.get("side")
    if require_measured:
        if payload.get("status", "PASS") != "PASS":
            raise ValueError(f"Pivot report {path} did not pass overall validation.")
        if rec is payload and rec_side is None:
            raise ValueError(f"Single pivot report {path} must identify its side.")
        if any(k in doc for doc in (payload, rec) for k in ("true_residual_m", "estimation_error_mm")):
            raise ValueError(f"Synthetic pivot benchmark cannot calibrate physical poses: {path}")
    if rec_side is not None:
        _validate_side_label(rec_side, f"{path}.side")
        if rec_side != valid_side:
            raise ValueError(
                f"Pivot calibration JSON {path} side mismatch: record side={rec_side!r}, requested side={valid_side!r}."
            )

    status = rec.get("status")
    allowed_statuses = {"PASS", "WARN"} if allow_warn else {"PASS"}
    if status not in allowed_statuses:
        raise ValueError(
            f"Pivot calibration JSON {path} has status={status!r} (allowed: {sorted(allowed_statuses)})."
        )

    raw_ref_name = rec.get("reference_name")
    raw_ref_alt = rec.get("reference")
    if raw_ref_name is not None and raw_ref_alt is not None and raw_ref_name != raw_ref_alt:
        raise ValueError(
            f"Pivot calibration JSON {path} has conflicting reference_name={raw_ref_name!r} and reference={raw_ref_alt!r}."
        )
    rec_ref = raw_ref_name if raw_ref_name is not None else raw_ref_alt
    if rec_ref is None and not require_measured:
        rec_ref = rec.get("pivot_point_name")
    if rec_ref is not None and (not isinstance(rec_ref, str) or not rec_ref.strip()):
        raise ValueError(f"Pivot calibration JSON {path} has invalid reference label {rec_ref!r}.")
    if expected_reference is not None:
        if rec_ref is None:
            raise ValueError(
                f"Pivot calibration JSON {path} is missing reference metadata (expected {expected_reference!r})."
            )
        if rec_ref != expected_reference:
            raise ValueError(
                f"Pivot calibration JSON {path} reference mismatch: got {rec_ref!r}, expected {expected_reference!r}."
            )

    has_sb = "setback_m" in rec and rec["setback_m"] is not None
    has_legacy_sb = "tip_to_canonical_setback_m" in rec and rec["tip_to_canonical_setback_m"] is not None
    rec_sb: float | None = None
    if has_sb and has_legacy_sb:
        sb_a = as_finite_float(rec["setback_m"], "setback_m")
        sb_b = as_finite_float(rec["tip_to_canonical_setback_m"], "tip_to_canonical_setback_m")
        if abs(sb_a - sb_b) > 1e-12:
            raise ValueError(
                f"Pivot calibration JSON {path} has conflicting setback_m={sb_a} and tip_to_canonical_setback_m={sb_b}."
            )
        rec_sb = sb_a
    elif has_sb:
        rec_sb = as_finite_float(rec["setback_m"], "setback_m")
    elif has_legacy_sb:
        rec_sb = as_finite_float(rec["tip_to_canonical_setback_m"], "tip_to_canonical_setback_m")

    if exp_sb is not None:
        if rec_sb is None:
            raise ValueError(f"Pivot calibration JSON {path} is missing 'setback_m' (expected {exp_sb:.6f} m).")
        if abs(rec_sb - exp_sb) > tol_m:
            raise ValueError(
                f"Pivot calibration JSON {path} setback mismatch: got {rec_sb:.6f} m, "
                f"expected {exp_sb:.6f} m (tol={tol_m:.6e} m)."
            )

    has_t_ref = "t_body_from_reference_m" in rec and rec["t_body_from_reference_m"] is not None
    has_t_xyz = "translation_xyz_m" in rec and rec["translation_xyz_m"] is not None
    if has_t_ref and has_t_xyz:
        t_a = as_finite_vec(rec["t_body_from_reference_m"], 3, "t_body_from_reference_m")
        t_b = as_finite_vec(rec["translation_xyz_m"], 3, "translation_xyz_m")
        if float(np.linalg.norm(t_a - t_b)) > 1e-12:
            raise ValueError(
                f"Pivot calibration JSON {path} has conflicting t_body_from_reference_m and translation_xyz_m."
            )
        return t_a
    if has_t_ref:
        return as_finite_vec(rec["t_body_from_reference_m"], 3, "t_body_from_reference_m")
    if has_t_xyz:
        return as_finite_vec(rec["translation_xyz_m"], 3, "translation_xyz_m")
    raise ValueError(f"Pivot calibration JSON {path} is missing 't_body_from_reference_m'.")


def run_synthetic_pivot_benchmark(
    true_residual_m: Sequence[float] = (0.0185, -0.0024, -0.0072),
    *,
    n_frames: int = 360,
    pos_noise_std_m: float = 0.0005,
    rot_noise_std_deg: float = 0.2,
    outlier_fraction: float = 0.05,
    setback_m: float = 0.0,
    reference_name: str = "tip",
    seed: int = 42,
) -> tuple[dict[str, Any], np.ndarray, np.ndarray]:
    """构造含测量高斯噪声与突发跳变外点的 3D 球窝定点旋转合成基准，验证求解精度与抗跳变鲁棒性。"""
    t_true = as_finite_vec(true_residual_m, 3, "true_residual_m")
    n_f = as_finite_int(n_frames, "n_frames", min_val=20)
    pos_std = as_finite_float(pos_noise_std_m, "pos_noise_std_m", min_val=0.0)
    rot_std = as_finite_float(rot_noise_std_deg, "rot_noise_std_deg", min_val=0.0)
    out_frac = as_finite_float(outlier_fraction, "outlier_fraction", min_val=0.0, max_val=0.9)
    sb_m = as_finite_float(setback_m, "setback_m")
    seed_i = as_finite_int(seed, "seed")

    rng = np.random.default_rng(seed_i)
    p_pivot_true = np.array([0.45, 0.20, 0.85], dtype=np.float64)

    ts = np.linspace(0.0, 12.0, n_f)
    rotations = np.empty((n_f, 3, 3), dtype=np.float64)
    positions = np.empty((n_f, 3), dtype=np.float64)
    for i, tau in enumerate(ts):
        roll = math.radians(32.0 * math.sin(0.9 * tau))
        pitch = math.radians(28.0 * math.cos(0.7 * tau))
        yaw = math.radians(38.0 * math.sin(0.55 * tau + 0.6))
        R_clean = rpy_to_rotmat(roll, pitch, yaw)
        p_clean = p_pivot_true - R_clean @ t_true
        noise_axis = rng.normal(size=3)
        while float(np.linalg.norm(noise_axis)) <= 1e-12:
            noise_axis = rng.normal(size=3)
        noise_ang = math.radians(float(rng.normal(0.0, rot_std)))
        rotations[i] = axis_angle_to_rotmat(noise_axis, noise_ang) @ R_clean
        positions[i] = p_clean + rng.normal(0.0, pos_std, size=3)

    n_out = int(round(n_f * out_frac))
    if n_out > 0:
        out_idx = rng.choice(n_f, size=n_out, replace=False)
        for idx in out_idx:
            jump_dir = rng.normal(size=3)
            while float(np.linalg.norm(jump_dir)) <= 1e-12:
                jump_dir = rng.normal(size=3)
            jump_dir /= float(np.linalg.norm(jump_dir))
            positions[idx] += jump_dir * float(rng.uniform(0.06, 0.12))

    res = solve_pivot_calibration(
        positions,
        rotations,
        timestamps=ts,
        setback_m=sb_m,
        reference_name=reference_name,
    )
    t_est = np.asarray(res["t_body_from_pivot_m"], dtype=np.float64)
    res["true_residual_m"] = t_true.tolist()
    res["estimation_error_mm"] = round(float(np.linalg.norm(t_est - t_true) * 1000.0), 4)
    return res, positions, rotations


__all__ = [
    "load_calibrated_pivot_translation",
    "load_pivot_capture_json",
    "load_pivot_capture_with_metadata",
    "load_pose_dir",
    "load_pose_json_se3",
    "run_synthetic_pivot_benchmark",
]
