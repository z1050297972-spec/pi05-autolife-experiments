"""松灵 Pika 离线手眼外参、相机内参与 Pivot 标定残余平移加载器。

本模块属于工作站离线标定与数据加载层（严禁在 ``rigid_body/__init__.py`` 顶层导入）：
- ``load_ego_extrinsics_se3``：延迟导入 ``yaml`` 读取手眼外参 ``T_{head <- C}``，并交叉核验
  ``matrix_4x4`` 与可选 ``translation_xyz_m`` / ``quaternion_xyzw`` 的一致性；
- ``load_camera_intrinsics``：严格解析针孔相机内参 ``config.json``（``K, D, width, height``）；
- ``load_pika_pivot_translation`` / ``get_pika_canonical_transform``：读取单手或汇总 Pivot 标定
  报告并强制校验参考点 ``pivot_point_name`` + ``tip_to_canonical_setback_m`` 防错配。
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from rigid_body.autolife_extrinsics import validate_gripper_ref, validate_side
from rigid_body.rigid_attachment import get_pika_canonical_rotation
from se3_math.quaternion import quat_xyzw_to_rotmat_euclidean
from se3_math.rotation_matrix import geodesic_angle_deg
from se3_math.se3_transform import make_validated_se3, validate_se3
from se3_math.validators import as_finite_float, as_float_array, reject_booleans

# 推荐默认 E* 距指尖最前端（distal_tip）沿 -X_E* 后退量（精确匹配 AutoLife 25.00 mm 接触面几何中点）
DEFAULT_PAD_CENTER_SETBACK_M: float = 0.0125
REFERENCE_SETBACK_M: dict[str, float] = {
    "distal_tip": 0.0,
    "pad_bbox_center": DEFAULT_PAD_CENTER_SETBACK_M,
    "pad_area_centroid": 0.014617,
}

# 松灵 Pika 驱动 three_locator_node 内部写死的标称变换常量
PIKA_DRIVER_ROT_RPY_DEG: tuple[float, float, float] = (0.0, 70.0, 180.0)
PIKA_DRIVER_TRANS_M: np.ndarray = np.array([0.172, 0.0, -0.076], dtype=np.float64)
PIKA_DRIVER_TRANS_M.setflags(write=False)


def load_ego_extrinsics_se3(
    yaml_path: Path | str,
    *,
    key: str = "T_tracker_to_camera_h_color_optical",
) -> np.ndarray:
    """从 ``ego_extrinsics.yaml`` 读取并严格校验 SE(3) 手眼外参 ``T_{head <- C}``。"""
    import yaml

    path = Path(yaml_path).resolve()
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

    # 若同时提供了 translation_xyz_m / quaternion_xyzw，交叉核验与 matrix_4x4 一致，防止人工半改文件静默通过
    if "translation_xyz_m" in entry and entry["translation_xyz_m"] is not None:
        t_vec = as_float_array(entry["translation_xyz_m"], (3,), f"{key}.translation_xyz_m")
        t_diff = float(np.linalg.norm(t_vec - T[:3, 3]))
        if t_diff > 1e-4:
            raise ValueError(
                f"Hand-eye YAML {path} {key}.translation_xyz_m disagrees with matrix_4x4 by {t_diff:.3e} m."
            )
    if "quaternion_xyzw" in entry and entry["quaternion_xyzw"] is not None:
        reject_booleans(entry["quaternion_xyzw"], f"{key}.quaternion_xyzw")
        R_q = quat_xyzw_to_rotmat_euclidean(entry["quaternion_xyzw"])
        r_diff = float(geodesic_angle_deg(R_q, T[:3, :3]))
        if r_diff > 1e-2:
            raise ValueError(
                f"Hand-eye YAML {path} {key}.quaternion_xyzw disagrees with matrix_4x4 by {r_diff:.3f} deg."
            )
    return T


def load_camera_intrinsics(config_json_path: Path | str) -> dict[str, Any]:
    """读取并严格校验针孔相机内参 JSON（``K, D, width, height``）。"""
    path = Path(config_json_path).resolve()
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
    w_raw = cfg.get("width")
    h_raw = cfg.get("height")
    if K_raw is None or D_raw is None:
        raise ValueError(f"Camera config {path} missing 'K' or 'D'.")
    reject_booleans(K_raw, "K")
    reject_booleans(D_raw, "D")
    try:
        K = np.asarray(K_raw, dtype=np.float64).reshape(3, 3)
        D = np.asarray(D_raw, dtype=np.float64).reshape(-1)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Camera config {path} has malformed K or D: {exc}") from exc
    if not (np.all(np.isfinite(K)) and np.all(np.isfinite(D))):
        raise ValueError(f"Camera config {path} has non-finite K or D.")
    if K[0, 0] <= 0.0 or K[1, 1] <= 0.0:
        raise ValueError(f"Camera config {path} must have positive focal lengths fx, fy.")
    if isinstance(w_raw, bool) or not isinstance(w_raw, int) or w_raw <= 0:
        raise ValueError(f"Camera config {path} invalid width={w_raw!r}.")
    if isinstance(h_raw, bool) or not isinstance(h_raw, int) or h_raw <= 0:
        raise ValueError(f"Camera config {path} invalid height={h_raw!r}.")
    return {
        "K": K.copy(),
        "D": D.copy(),
        "width": int(w_raw),
        "height": int(h_raw),
        "distortion_model": str(cfg.get("distortion_model", "plumb_bob")),
        "path": str(path),
    }


def load_pika_pivot_translation(
    pivot_calibration_json: Path | str,
    side: str,
    *,
    reference: str = "pad_bbox_center",
    allow_warn: bool = False,
    setback_tol_m: float = 5e-4,
) -> tuple[np.ndarray, dict[str, Any]]:
    """从单手 Pivot 报告或 Stage 2.2 汇总报告读取并严格校验 ``t_{pika <- E*}``。

    同时核验报告中的 ``pivot_point_name`` 与 ``tip_to_canonical_setback_m`` 是否与调用方请求的
    ``reference``（``pad_bbox_center`` / ``pad_area_centroid`` / ``distal_tip``）一致，
    防止 12.5 mm 基准错配静默通过。
    """
    valid_side = validate_side(side)
    valid_ref = validate_gripper_ref(reference)
    tol_m = as_finite_float(setback_tol_m, "setback_tol_m")
    if tol_m < 0.0:
        raise ValueError(f"setback_tol_m must be >= 0, got {tol_m}.")
    path = Path(pivot_calibration_json).resolve()
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ValueError(f"Failed to read pivot calibration JSON {path}: {exc}") from exc
    if not isinstance(payload, dict):
        raise ValueError(f"Pivot calibration JSON {path} must be a JSON object.")

    # 兼容 Stage 2.2 汇总报告（pika_pivot_calibration[side]）与 pivot_cli.py 单手报告
    if "pika_pivot_calibration" in payload and isinstance(payload["pika_pivot_calibration"], dict):
        piv_map = payload["pika_pivot_calibration"]
        if valid_side not in piv_map or not isinstance(piv_map[valid_side], dict):
            raise ValueError(
                f"Combined Stage 2.2 report {path} lacks dict entry pika_pivot_calibration[{valid_side!r}]."
            )
        rec = piv_map[valid_side]
        if rec.get("status") == "PENDING_PIVOT_CAPTURE":
            raise ValueError(
                f"Pika {valid_side} pivot calibration in {path} is still PENDING_PIVOT_CAPTURE; "
                "run pivot calibration first or omit pivot_calibration_json to use nominal zero."
            )
        rec_side = rec.get("side")
        if rec_side is not None and rec_side != valid_side:
            raise ValueError(
                f"Combined report {path} entry {valid_side!r} has conflicting side={rec_side!r}."
            )
        status = rec.get("status")
    else:
        rec = payload
        rec_side = rec.get("side")
        if rec_side is not None and rec_side != valid_side:
            raise ValueError(
                f"Pivot calibration JSON {path} is for side={rec_side!r}, cannot apply to side={valid_side!r}."
            )
        status = rec.get("status")

    allowed_statuses = {"PASS", "WARN"} if allow_warn else {"PASS"}
    if status not in allowed_statuses:
        raise ValueError(
            f"Pivot calibration JSON {path} has status={status!r} (allowed: {sorted(allowed_statuses)})."
        )

    pivot_point_name = rec.get("pivot_point_name")
    if pivot_point_name not in REFERENCE_SETBACK_M:
        raise ValueError(
            f"Pivot calibration JSON {path} has missing/invalid pivot_point_name={pivot_point_name!r}; "
            f"expected one of {tuple(REFERENCE_SETBACK_M.keys())}."
        )
    if "tip_to_canonical_setback_m" not in rec:
        raise ValueError(f"Pivot calibration JSON {path} is missing 'tip_to_canonical_setback_m'.")
    setback_m = as_finite_float(rec["tip_to_canonical_setback_m"], "tip_to_canonical_setback_m")
    expected_setback_m = float(REFERENCE_SETBACK_M[valid_ref] - REFERENCE_SETBACK_M[pivot_point_name])
    if abs(setback_m - expected_setback_m) > tol_m:
        raise ValueError(
            f"Pivot calibration JSON {path} reference mismatch for requested reference={valid_ref!r}: "
            f"pivot_point_name={pivot_point_name!r} has tip_to_canonical_setback_m={setback_m * 1000.0:.3f} mm, "
            f"expected {expected_setback_m * 1000.0:.3f} mm."
        )

    if "t_pika_from_canonical_m" not in rec:
        raise ValueError(f"Pivot calibration JSON {path} is missing 't_pika_from_canonical_m'.")
    t_vec = as_float_array(rec["t_pika_from_canonical_m"], (3,), "t_pika_from_canonical_m")
    residuals = rec.get("residuals_mm")
    rms_mm = residuals.get("rms") if isinstance(residuals, dict) else rec.get("inlier_rms_mm")
    meta = {
        "source": "pivot_calibration_json",
        "path": str(path),
        "side": valid_side,
        "status": status,
        "reference": valid_ref,
        "pivot_point_name": pivot_point_name,
        "tip_to_canonical_setback_m": setback_m,
        "rms_mm": rms_mm,
    }
    return t_vec, meta


def get_pika_canonical_transform(
    side: str,
    *,
    reference: str = "pad_bbox_center",
    pivot_calibration_json: Path | str | None = None,
    t_override_m: Any | None = None,
    allow_warn: bool = False,
) -> np.ndarray:
    """返回松灵 Pika 驱动输出系到规范指尖系 ``E*`` 的 4x4 常数外参 ``T_{pika <- E*}``。

    - 旋转部分：``R_{pika <- E*} = I_3``（``three_locator_node`` 已内置 ``M_rot(0, +70°, 180°)``）；
    - 平移部分：优先使用已通过 PASS 门禁且参考点匹配的实机 Pivot 标定结果或显式 ``t_override_m``；
      均未提供时退回标称零向量 ``[0, 0, 0]``（驱动已内置 ``M_trans(+0.172, 0, -0.076)`` m，禁止二次叠加）。
    """
    valid_side = validate_side(side)
    valid_ref = validate_gripper_ref(reference)
    if pivot_calibration_json is not None and t_override_m is not None:
        raise ValueError("Specify at most one of pivot_calibration_json and t_override_m, not both.")
    R_pe = get_pika_canonical_rotation(valid_side)
    if pivot_calibration_json is not None:
        t_pe, _ = load_pika_pivot_translation(
            pivot_calibration_json,
            valid_side,
            reference=valid_ref,
            allow_warn=allow_warn,
        )
    elif t_override_m is not None:
        t_pe = as_float_array(t_override_m, (3,), "t_override_m")
    else:
        t_pe = np.zeros(3, dtype=np.float64)
    return make_validated_se3(R_pe, t_pe)


__all__ = [
    "DEFAULT_PAD_CENTER_SETBACK_M",
    "PIKA_DRIVER_ROT_RPY_DEG",
    "PIKA_DRIVER_TRANS_M",
    "REFERENCE_SETBACK_M",
    "get_pika_canonical_transform",
    "load_camera_intrinsics",
    "load_ego_extrinsics_se3",
    "load_pika_pivot_translation",
]
