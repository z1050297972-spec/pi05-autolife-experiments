"""单文件手眼外参 YAML 与针孔相机内参 JSON 加载及交叉校验工具（归属 ``virtual_camera`` 相机域）。"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from se3_math.quaternion import quat_xyzw_to_rotmat
from se3_math.rotation_matrix import geodesic_angle_deg
from se3_math.se3_transform import validate_se3
from se3_math.validators import as_float_array, as_positive_int, as_real_numeric_array


def load_ego_extrinsics_se3(
    yaml_path: Path | str,
    *,
    key: str = "T_tracker_to_camera_h_color_optical",
) -> np.ndarray:
    """从手眼外参 YAML 读取并严格校验 SE(3) 变换（含可选平移/四元数冗余字段交叉核验）。"""
    import yaml

    path = Path(yaml_path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Hand-eye extrinsics YAML not found: {path}")
    try:
        payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as exc:
        raise ValueError(f"Failed to parse hand-eye YAML {path}: {exc}") from exc
    if not isinstance(payload, dict):
        raise ValueError(f"Hand-eye YAML {path} root must be a mapping, got {type(payload).__name__}.")
    entry = payload.get(key)
    if not isinstance(entry, dict):
        raise ValueError(f"Hand-eye YAML {path} missing mapping key {key!r}.")
    if "matrix_4x4" not in entry:
        raise ValueError(f"Hand-eye YAML {path} entry {key!r} missing 'matrix_4x4'.")
    T = validate_se3(entry["matrix_4x4"])

    # 若同时提供 translation_xyz_m / quaternion_xyzw，交叉核验与 matrix_4x4 一致，防止人工半改文件静默通过
    if entry.get("translation_xyz_m") is not None:
        t_vec = as_float_array(entry["translation_xyz_m"], (3,), f"{key}.translation_xyz_m")
        t_diff = float(np.linalg.norm(t_vec - T[:3, 3]))
        if t_diff > 1e-4:
            raise ValueError(
                f"Hand-eye YAML {path} {key}.translation_xyz_m disagrees with matrix_4x4 by {t_diff:.3e} m."
            )
    if entry.get("quaternion_xyzw") is not None:
        R_q = quat_xyzw_to_rotmat(
            entry["quaternion_xyzw"],
            name=f"{key}.quaternion_xyzw",
            norm_metric="l2",
        )
        r_diff = float(geodesic_angle_deg(R_q, T[:3, :3]))
        if r_diff > 1e-2:
            raise ValueError(
                f"Hand-eye YAML {path} {key}.quaternion_xyzw disagrees with matrix_4x4 by {r_diff:.3f} deg."
            )
    return T


def load_camera_intrinsics(config_json_path: Path | str) -> dict[str, Any]:
    """读取并严格校验针孔相机内参 JSON（``K, D, width, height``）。"""
    path = Path(config_json_path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Camera intrinsics config not found: {path}")
    try:
        cfg = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ValueError(f"Failed to parse camera config {path}: {exc}") from exc
    if not isinstance(cfg, dict):
        raise ValueError(f"Camera config {path} root must be a JSON object.")

    K_raw = cfg.get("K")
    D_raw = cfg.get("D")
    if K_raw is None or D_raw is None:
        raise ValueError(f"Camera config {path} missing 'K' or 'D'.")
    K_arr = as_real_numeric_array(K_raw, "K", dtype=np.float64, copy=True)
    if K_arr.size != 9:
        raise ValueError(f"Camera config {path} has malformed K shape {K_arr.shape}; expected 9 elements.")
    K = K_arr.reshape(3, 3)
    D = as_real_numeric_array(D_raw, "D", dtype=np.float64, copy=True).reshape(-1)
    if K[0, 0] <= 0.0 or K[1, 1] <= 0.0:
        raise ValueError(f"Camera config {path} must have positive focal lengths fx, fy.")
    width = as_positive_int(cfg.get("width"), "width")
    height = as_positive_int(cfg.get("height"), "height")
    raw_model = cfg.get("distortion_model", "plumb_bob")
    dist_model = "plumb_bob" if raw_model is None else str(raw_model)
    return {
        "K": K.copy(),
        "D": D.copy(),
        "width": width,
        "height": height,
        "distortion_model": dist_model,
        "path": str(path),
    }


__all__ = [
    "load_camera_intrinsics",
    "load_ego_extrinsics_se3",
]
