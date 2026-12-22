"""Stage 2.3 严格 SE(3) 原语、双端 4x4 外参组装与推理侧相似变换核心库。"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from common.autolife import AUTOLIFE_CANONICAL_TRANSLATION_M
from common.contract import VALID_GRIPPER_REFS, GripperRef
from common.geometry import (
    axis_angle_to_rotmat,
    geodesic_angle_deg,
    reject_booleans,
    validate_rotation_matrix,
)
from stage_2.canonical_frames import (
    ArmSide,
    get_autolife_canonical_rotation,
    get_pika_canonical_rotation,
    validate_side,
)
from stage_2.pivot_solver import REFERENCE_SETBACK_M


# ---------------------------------------------------------------------------
# 严格 SE(3) 基础原语（拒绝布尔值、NaN/Inf、非正交与非法齐次底行）
# ---------------------------------------------------------------------------


def _parse_vec3(vec: Any, name: str = "vector") -> np.ndarray:
    reject_booleans(vec, name)
    try:
        arr = np.asarray(vec, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a numeric 3-vector: {exc}") from exc
    if arr.shape != (3,):
        raise ValueError(f"{name} must have shape (3,), got {arr.shape}.")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must be finite, got {arr.tolist()}.")
    return arr.copy()


def _parse_finite_scalar(val: Any, name: str) -> float:
    reject_booleans(val, name)
    if not isinstance(val, (int, float, np.integer, np.floating)):
        raise ValueError(f"{name} must be a finite real number, got {type(val).__name__}.")
    fv = float(val)
    if not math.isfinite(fv):
        raise ValueError(f"{name} must be finite, got {val!r}.")
    return fv


def validate_gripper_ref(reference: str) -> GripperRef:
    if reference not in VALID_GRIPPER_REFS:
        raise ValueError(f"Unsupported reference {reference!r}; expected one of {VALID_GRIPPER_REFS}.")
    return reference  # type: ignore[return-value]


def validate_se3(T: Any, *, atol: float = 1e-5) -> np.ndarray:
    """校验输入是否为合法 4x4 SE(3) 齐次变换矩阵，返回 float64 副本。"""
    reject_booleans(T, "SE(3) matrix")
    try:
        arr = np.asarray(T, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Expected numeric 4x4 SE(3) matrix: {exc}") from exc
    if arr.shape != (4, 4):
        raise ValueError(f"Expected 4x4 SE(3) matrix, got shape {arr.shape}.")
    if not np.all(np.isfinite(arr)):
        raise ValueError("SE(3) matrix contains non-finite values.")
    validate_rotation_matrix(arr[:3, :3], atol=atol)
    bottom_expected = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
    if not np.allclose(arr[3, :], bottom_expected, atol=atol, rtol=0.0):
        raise ValueError(f"Invalid SE(3) bottom row {arr[3, :].tolist()}; expected [0, 0, 0, 1].")
    out = arr.copy()
    out[3, :] = bottom_expected
    return out


def make_se3(R: Any, t: Any) -> np.ndarray:
    """由合法 SO(3) 旋转矩阵 R 与有限 3 维平移向量 t 构造 4x4 SE(3) 矩阵。"""
    reject_booleans(R, "rotation matrix R")
    Rm = validate_rotation_matrix(R)
    tv = _parse_vec3(t, "translation vector t")
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = Rm
    T[:3, 3] = tv
    return T


def invert_se3(T: Any) -> np.ndarray:
    """解析求逆 SE(3) 刚体变换：[[R^T, -R^T t], [0, 1]]，严格保持旋转正交性。"""
    Tm = validate_se3(T)
    Rt = Tm[:3, :3].T
    out = np.eye(4, dtype=np.float64)
    out[:3, :3] = Rt
    out[:3, 3] = -(Rt @ Tm[:3, 3])
    return out


def se3_error(T_a: Any, T_b: Any) -> dict[str, float]:
    """计算两个 SE(3) 位姿之间的欧氏位置误差与测地旋转角误差。"""
    Ta = validate_se3(T_a)
    Tb = validate_se3(T_b)
    pos_err_m = float(np.linalg.norm(Ta[:3, 3] - Tb[:3, 3]))
    rot_err_deg = float(geodesic_angle_deg(Ta[:3, :3], Tb[:3, :3]))
    return {
        "pos_err_m": pos_err_m,
        "pos_err_mm": pos_err_m * 1000.0,
        "rot_err_deg": rot_err_deg,
    }


def delta_se3_from_axis_angle(
    axis: Any,
    angle_deg: float,
    translation_m: Any = (0.0, 0.0, 0.0),
) -> np.ndarray:
    """在规范系 E* 下构造局部 SE(3) 增量 Delta_T（先旋转后平移，局部右乘约定）。"""
    ax = _parse_vec3(axis, "rotation axis")
    ang = _parse_finite_scalar(angle_deg, "angle_deg")
    tv = _parse_vec3(translation_m, "translation_m")
    Rm = axis_angle_to_rotmat(ax, math.radians(ang))
    return make_se3(Rm, tv)


# ---------------------------------------------------------------------------
# 双端常数外参 T_{robot <- E*} 与 T_{pika <- E*} 的构建与校验
# ---------------------------------------------------------------------------


def get_autolife_canonical_transform(
    side: str,
    *,
    reference: str = "pad_bbox_center",
    t_override_m: Any | None = None,
) -> np.ndarray:
    """返回 AutoLife 310 手腕接口系到规范指尖系 E* 的 4x4 常数外参 T_{robot <- E*}。

    - 旋转部分：R_{robot <- E*} = Rx(+90°)（Stage 2.1）
    - 平移部分：t_{robot <- E*}（Stage 2.2，默认闭合接触面中心 pad_bbox_center）
    """
    valid_side = validate_side(side)
    valid_ref = validate_gripper_ref(reference)
    R_re = get_autolife_canonical_rotation(valid_side)
    if t_override_m is not None:
        t_re = _parse_vec3(t_override_m, "t_override_m")
    else:
        t_re = np.asarray(AUTOLIFE_CANONICAL_TRANSLATION_M[valid_side][valid_ref], dtype=np.float64)
    return make_se3(R_re, t_re)


def load_pika_pivot_translation(
    pivot_calibration_json: Path,
    side: str,
    *,
    reference: str = "pad_bbox_center",
    allow_warn: bool = False,
    setback_tol_m: float = 5e-4,
) -> tuple[np.ndarray, dict[str, Any]]:
    """从 stage_2/pivot_calibration.py 或 stage_2_2_report.json 读取并严格校验 t_{pika <- E*}。

    同时核验标定报告中的 `pivot_point_name` 与 `tip_to_canonical_setback_m` 是否与调用方请求的
    `reference`（pad_bbox_center / pad_area_centroid / distal_tip）一致，防止 12.5 mm 基准错配静默通过。
    """
    valid_side = validate_side(side)
    valid_ref = validate_gripper_ref(reference)
    path = Path(pivot_calibration_json).resolve()
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ValueError(f"Failed to read pivot calibration JSON {path}: {exc}") from exc
    if not isinstance(payload, dict):
        raise ValueError(f"Pivot calibration JSON {path} must be a JSON object.")

    # 兼容 Stage 2.2 汇总报告（pika_pivot_calibration[side]）与 stage_2/pivot_calibration.py 单手报告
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
                "run stage_2/pivot_calibration.py first or omit pivot_calibration_json to use nominal zero."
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

    # 严格核验基准参考点一致性（pivot_point_name + tip_to_canonical_setback_m 必须匹配请求的 reference）
    pivot_point_name = rec.get("pivot_point_name")
    if pivot_point_name not in REFERENCE_SETBACK_M:
        raise ValueError(
            f"Pivot calibration JSON {path} has missing/invalid pivot_point_name={pivot_point_name!r}; "
            f"expected one of {tuple(REFERENCE_SETBACK_M.keys())}."
        )
    if "tip_to_canonical_setback_m" not in rec:
        raise ValueError(f"Pivot calibration JSON {path} is missing 'tip_to_canonical_setback_m'.")
    setback_m = _parse_finite_scalar(rec["tip_to_canonical_setback_m"], "tip_to_canonical_setback_m")
    expected_setback_m = float(REFERENCE_SETBACK_M[valid_ref] - REFERENCE_SETBACK_M[pivot_point_name])
    if abs(setback_m - expected_setback_m) > setback_tol_m:
        raise ValueError(
            f"Pivot calibration JSON {path} reference mismatch for requested reference={valid_ref!r}: "
            f"pivot_point_name={pivot_point_name!r} has tip_to_canonical_setback_m={setback_m * 1000.0:.3f} mm, "
            f"expected {expected_setback_m * 1000.0:.3f} mm."
        )

    if "t_pika_from_canonical_m" not in rec:
        raise ValueError(f"Pivot calibration JSON {path} is missing 't_pika_from_canonical_m'.")
    t_vec = _parse_vec3(rec["t_pika_from_canonical_m"], "t_pika_from_canonical_m")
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
    pivot_calibration_json: Path | None = None,
    t_override_m: Any | None = None,
    allow_warn: bool = False,
) -> np.ndarray:
    """返回松灵 Pika 驱动输出系到规范指尖系 E* 的 4x4 常数外参 T_{pika <- E*}。

    - 旋转部分：R_{pika <- E*} = I_3（three_locator_node 已内置 M_rot(0, +70°, 180°)）
    - 平移部分：优先使用已通过 PASS 门禁且参考点匹配的实机 Pivot 标定结果或显式 t_override_m；
      均未提供时退回标称零向量 [0, 0, 0]（驱动内置 M_trans(+0.172, 0, -0.076) m，禁止二次叠加）。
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
        t_pe = _parse_vec3(t_override_m, "t_override_m")
    else:
        t_pe = np.zeros(3, dtype=np.float64)
    return make_se3(R_pe, t_pe)


# ---------------------------------------------------------------------------
# 正反坐标系转换与推理侧 SE(3) 相似变换（核心部署接口）
# ---------------------------------------------------------------------------


def pika_pose_to_canonical(
    T_W_pika: Any,
    side: str,
    *,
    T_pika_E: Any | None = None,
) -> np.ndarray:
    """松灵原始位姿 -> 规范指尖系：T_{W <- E*} = T_{W <- pika} @ T_{pika <- E*}。"""
    validate_side(side)
    T_wp = validate_se3(T_W_pika)
    T_pe = get_pika_canonical_transform(side) if T_pika_E is None else validate_se3(T_pika_E)
    return validate_se3(T_wp @ T_pe)


def canonical_pose_to_pika(
    T_W_E: Any,
    side: str,
    *,
    T_pika_E: Any | None = None,
) -> np.ndarray:
    """规范指尖系 -> 松灵驱动系：T_{W <- pika} = T_{W <- E*} @ inv(T_{pika <- E*})。"""
    validate_side(side)
    T_we = validate_se3(T_W_E)
    T_pe = get_pika_canonical_transform(side) if T_pika_E is None else validate_se3(T_pika_E)
    return validate_se3(T_we @ invert_se3(T_pe))


def autolife_wrist_to_canonical(
    T_B_robot: Any,
    side: str,
    *,
    T_robot_E: Any | None = None,
    reference: str = "pad_bbox_center",
) -> np.ndarray:
    """AutoLife 手腕位姿 -> 规范指尖系：T_{B <- E*} = T_{B <- robot} @ T_{robot <- E*}。"""
    validate_side(side)
    T_br = validate_se3(T_B_robot)
    T_re = (
        get_autolife_canonical_transform(side, reference=reference)
        if T_robot_E is None
        else validate_se3(T_robot_E)
    )
    return validate_se3(T_br @ T_re)


def canonical_to_autolife_wrist(
    T_B_E: Any,
    side: str,
    *,
    T_robot_E: Any | None = None,
    reference: str = "pad_bbox_center",
) -> np.ndarray:
    """规范指尖系 -> AutoLife 目标手腕位姿：T_{B <- robot} = T_{B <- E*} @ inv(T_{robot <- E*})。"""
    validate_side(side)
    T_be = validate_se3(T_B_E)
    T_re = (
        get_autolife_canonical_transform(side, reference=reference)
        if T_robot_E is None
        else validate_se3(T_robot_E)
    )
    return validate_se3(T_be @ invert_se3(T_re))


def apply_canonical_delta_se3(
    T_ref_body: Any,
    Delta_T_E: Any,
    T_body_E: Any,
) -> np.ndarray:
    """通用 SE(3) 相似变换：进 E* -> 右乘局部动作 Delta_T_E -> 退回刚体接口系。

        T_{ref <- body}^{cmd} = T_{ref <- body} @ T_{body <- E*} @ Delta_T_E @ inv(T_{body <- E*})
    """
    T_rb = validate_se3(T_ref_body)
    dT = validate_se3(Delta_T_E)
    T_be = validate_se3(T_body_E)
    return validate_se3(T_rb @ T_be @ dT @ invert_se3(T_be))


def apply_canonical_delta_to_autolife_wrist(
    T_B_robot: Any,
    Delta_T_E: Any,
    side: str,
    *,
    T_robot_E: Any | None = None,
    reference: str = "pad_bbox_center",
) -> np.ndarray:
    """AutoLife 310 推理侧核心相似变换：由当前手腕位姿与 E* 局部增量反推目标手腕指令。

        T_{B <- robot}^{cmd} = T_{B <- robot}(t) @ T_{robot <- E*} @ Delta_T_E @ inv(T_{robot <- E*})
    """
    validate_side(side)
    T_re = (
        get_autolife_canonical_transform(side, reference=reference)
        if T_robot_E is None
        else validate_se3(T_robot_E)
    )
    return apply_canonical_delta_se3(T_B_robot, Delta_T_E, T_re)


__all__ = [
    "AUTOLIFE_CANONICAL_TRANSLATION_M",
    "ArmSide",
    "GripperRef",
    "VALID_GRIPPER_REFS",
    "apply_canonical_delta_se3",
    "apply_canonical_delta_to_autolife_wrist",
    "autolife_wrist_to_canonical",
    "canonical_pose_to_pika",
    "canonical_to_autolife_wrist",
    "delta_se3_from_axis_angle",
    "get_autolife_canonical_transform",
    "get_pika_canonical_transform",
    "invert_se3",
    "load_pika_pivot_translation",
    "make_se3",
    "pika_pose_to_canonical",
    "se3_error",
    "validate_gripper_ref",
    "validate_se3",
]
