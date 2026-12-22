#!/usr/bin/env python3
"""Stage 2.3: 规范指尖系 E* 组装、SE(3) 相似变换与绕指尖原地旋转闭环验证。

本模块将 Stage 2.1（末端三轴朝向旋转对齐 R）与 Stage 2.2（末端刚体杠杆臂平移对齐 t）
正式组装为松灵 Pika 与 AutoLife 310 双端 4x4 齐次外参矩阵 T_{pika <- E*} / T_{robot <- E*}，
并实现推理侧「进 E* -> 叠局部增量 Delta_T -> 退回手腕系」的 SE(3) 相似变换：

    T_{B <- robot}^{cmd} = T_{B <- robot}(t) @ T_{robot <- E*} @ Delta_T @ inv(T_{robot <- E*})

核心符号约定（与数据处理方法.md 及 Stage 2.1/2.2 严格一致）：
- T_{A <- B} 表示坐标系 B 在参考系 A 下的 4x4 齐次变换矩阵，满足链式消元：
      T_{A <- B} @ T_{B <- C} = T_{A <- C}
- 规范夹爪系 E*（Canonical TCP，右手定则）：
      原点：两指闭合时的中性接触面中心（pad_bbox_center，距指尖最前端 12.50 mm）
      +X（红）：夹爪正前方；+Y（绿）：沿两指开合连线向左；+Z（蓝）：夹爪正上方
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Literal

import numpy as np

import sys

if __package__ in (None, ""):  # 以脚本直接运行时，将实验根目录加入导入路径
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from stage_2 import orientation as s21
from stage_2 import translation as s22
from common.paths import artifacts_dir

ARTIFACTS_DIR = artifacts_dir("stage_2")

ArmSide = s21.ArmSide
GripperRef = Literal["pad_bbox_center", "pad_area_centroid", "distal_tip"]

VALID_GRIPPER_REFS: tuple[GripperRef, ...] = (
    "pad_bbox_center",
    "pad_area_centroid",
    "distal_tip",
)

# ---------------------------------------------------------------------------
# 已由 Stage 2.2 URDF + 实机 SHA-256 一致 STL 精确提取的 AutoLife 310 刚体平移外参（米）
# 在 Link_{Left,Right}_Wrist_Lower_to_Gripper 手腕坐标系下表达；
# verify_stage_2_3_alignment() 会与实时 URDF+STL 重算做 < 1e-9 m 逐项比对。
# ---------------------------------------------------------------------------

AUTOLIFE_CANONICAL_TRANSLATION_M: dict[ArmSide, dict[GripperRef, tuple[float, float, float]]] = {
    "left": {
        "pad_bbox_center": (
            0.22907424175898206,
            -0.00015571863955842532,
            -0.030346590809375563,
        ),
        "pad_area_centroid": (
            0.2269606598535814,
            -0.00016311606529709286,
            -0.030346619606097233,
        ),
        "distal_tip": (
            0.24157912753873617,
            -0.00015571863955842532,
            -0.0303464163866801,
        ),
    },
    "right": {
        "pad_bbox_center": (
            0.22907953667163328,
            3.4392409222535475e-07,
            -0.030349602039538143,
        ),
        "pad_area_centroid": (
            0.2269621659939862,
            3.8777724394155214e-07,
            -0.03034960949103057,
        ),
        "distal_tip": (
            0.2415795779260545,
            3.4392409222535475e-07,
            -0.030349556124463405,
        ),
    },
}

DEFAULT_URDF = s22.DEFAULT_URDF
DEFAULT_STAGE_2_3_DIR = Path(__file__).resolve().parent
DEFAULT_SAMPLE_EPISODE = Path("/home/shawn/pika_datasets/bottle_transfer_3camera_1/episode3")


# ---------------------------------------------------------------------------
# 严格 SE(3) 基础原语（拒绝布尔值、NaN/Inf、非正交与非法齐次底行）
# ---------------------------------------------------------------------------


def _reject_booleans(obj: Any, name: str) -> None:
    if isinstance(obj, bool) or isinstance(obj, np.bool_):
        raise ValueError(f"{name} must be numeric, not boolean.")
    if isinstance(obj, np.ndarray):
        if obj.dtype == np.bool_:
            raise ValueError(f"{name} must have numeric dtype, not bool.")
        if obj.dtype == object:
            for item in obj.flat:
                _reject_booleans(item, name)
        return
    if isinstance(obj, (list, tuple)):
        for item in obj:
            _reject_booleans(item, name)


def _parse_vec3(vec: Any, name: str = "vector") -> np.ndarray:
    _reject_booleans(vec, name)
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
    _reject_booleans(val, name)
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
    _reject_booleans(T, "SE(3) matrix")
    try:
        arr = np.asarray(T, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Expected numeric 4x4 SE(3) matrix: {exc}") from exc
    if arr.shape != (4, 4):
        raise ValueError(f"Expected 4x4 SE(3) matrix, got shape {arr.shape}.")
    if not np.all(np.isfinite(arr)):
        raise ValueError("SE(3) matrix contains non-finite values.")
    s21.validate_rotation_matrix(arr[:3, :3], atol=atol)
    bottom_expected = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
    if not np.allclose(arr[3, :], bottom_expected, atol=atol, rtol=0.0):
        raise ValueError(f"Invalid SE(3) bottom row {arr[3, :].tolist()}; expected [0, 0, 0, 1].")
    out = arr.copy()
    out[3, :] = bottom_expected
    return out


def make_se3(R: Any, t: Any) -> np.ndarray:
    """由合法 SO(3) 旋转矩阵 R 与有限 3 维平移向量 t 构造 4x4 SE(3) 矩阵。"""
    _reject_booleans(R, "rotation matrix R")
    Rm = s21.validate_rotation_matrix(R)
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
    rot_err_deg = float(s21.geodesic_angle_deg(Ta[:3, :3], Tb[:3, :3]))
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
    Rm = s21.axis_angle_to_rotmat(ax, math.radians(ang))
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
    valid_side = s21.validate_side(side)
    valid_ref = validate_gripper_ref(reference)
    R_re = s21.get_autolife_canonical_rotation(valid_side)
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
    valid_side = s21.validate_side(side)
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
    if pivot_point_name not in s22.REFERENCE_SETBACK_M:
        raise ValueError(
            f"Pivot calibration JSON {path} has missing/invalid pivot_point_name={pivot_point_name!r}; "
            f"expected one of {tuple(s22.REFERENCE_SETBACK_M.keys())}."
        )
    if "tip_to_canonical_setback_m" not in rec:
        raise ValueError(f"Pivot calibration JSON {path} is missing 'tip_to_canonical_setback_m'.")
    setback_m = _parse_finite_scalar(rec["tip_to_canonical_setback_m"], "tip_to_canonical_setback_m")
    expected_setback_m = float(s22.REFERENCE_SETBACK_M[valid_ref] - s22.REFERENCE_SETBACK_M[pivot_point_name])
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
    valid_side = s21.validate_side(side)
    valid_ref = validate_gripper_ref(reference)
    if pivot_calibration_json is not None and t_override_m is not None:
        raise ValueError("Specify at most one of pivot_calibration_json and t_override_m, not both.")
    R_pe = s21.get_pika_canonical_rotation(valid_side)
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
    s21.validate_side(side)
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
    s21.validate_side(side)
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
    s21.validate_side(side)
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
    s21.validate_side(side)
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
    s21.validate_side(side)
    T_re = (
        get_autolife_canonical_transform(side, reference=reference)
        if T_robot_E is None
        else validate_se3(T_robot_E)
    )
    return apply_canonical_delta_se3(T_B_robot, Delta_T_E, T_re)


# ---------------------------------------------------------------------------
# 绕指尖旋转数值验证 + 消融对照 + 群结构/跨本体验证
# ---------------------------------------------------------------------------


def verify_in_place_fingertip_rotation(
    T_B_robot_init: Any,
    side: str,
    *,
    axis_E: tuple[float, float, float] = (0.0, 0.0, 1.0),
    angle_deg: float = 90.0,
    n_steps: int = 90,
    reference: str = "pad_bbox_center",
    T_robot_E: Any | None = None,
    pos_tol_m: float = 1e-6,
    rot_tol_deg: float = 1e-6,
) -> dict[str, Any]:
    """对「指尖原地绕 axis_E 旋转 angle_deg」做逐度圆弧轨迹与三组消融定量验证。

    验收标准（数据处理方法.md Stage 2）：
      - 完整 SE(3) 对齐后：目标指尖位置误差 < 1e-6 m（且旋转轴/角度精确吻合），
        同时目标手腕严格沿半径 r_perp = ||(I - u u^T) t_in_E|| 的圆弧平滑移动；
      - 消融对照：完整展示 (1) 完全不对齐 I_4、(2) 仅旋转不加平移 t=0、
        (3) 仅前向平移漏掉 -30.35 mm 侧偏 时指尖被甩偏的真实物理误差。
    """
    valid_side = s21.validate_side(side)
    if isinstance(n_steps, bool) or not isinstance(n_steps, int) or n_steps < 1:
        raise ValueError(f"n_steps must be a positive integer, got {n_steps!r}.")
    T_br0 = validate_se3(T_B_robot_init)
    T_re_true = (
        get_autolife_canonical_transform(valid_side, reference=reference)
        if T_robot_E is None
        else validate_se3(T_robot_E)
    )
    ax = _parse_vec3(axis_E, "axis_E")
    ax_norm = float(np.linalg.norm(ax))
    if ax_norm < 1e-12:
        raise ValueError("axis_E must be non-zero.")
    ax_unit = ax / ax_norm
    total_deg = _parse_finite_scalar(angle_deg, "angle_deg")

    T_be0 = autolife_wrist_to_canonical(T_br0, valid_side, T_robot_E=T_re_true)
    p_e0 = T_be0[:3, 3]
    p_w0 = T_br0[:3, 3]
    u_B = T_be0[:3, :3] @ ax_unit  # 旋转轴在基座系 B 下的单位方向

    # 解析圆弧半径：杠杆臂在 E* 下的向量 t_in_E = R_re^T @ t_re，在垂直旋转轴平面上的投影长度
    t_in_E = T_re_true[:3, :3].T @ T_re_true[:3, 3]
    r_expected_m = float(np.linalg.norm(t_in_E - float(np.dot(t_in_E, ax_unit)) * ax_unit))
    axial_0 = float(np.dot(p_w0 - p_e0, u_B))

    # 消融基准所使用的“错误”外参矩阵
    T_re_naive = np.eye(4, dtype=np.float64)
    T_re_rot_only = make_se3(T_re_true[:3, :3], np.zeros(3, dtype=np.float64))
    T_re_no_ecc = make_se3(T_re_true[:3, :3], np.array([T_re_true[0, 3], 0.0, 0.0], dtype=np.float64))

    max_tip_pos_err_m = 0.0
    max_tip_rot_err_deg = 0.0
    max_radius_err_m = 0.0
    max_axial_drift_m = 0.0
    max_chord_err_m = 0.0

    angles = np.linspace(0.0, total_deg, n_steps + 1)
    for theta in angles:
        dT = delta_se3_from_axis_angle(ax_unit, float(theta))
        T_br_cmd = apply_canonical_delta_se3(T_br0, dT, T_re_true)
        T_be_actual = validate_se3(T_br_cmd @ T_re_true)
        T_be_expected = validate_se3(T_be0 @ dT)

        err = se3_error(T_be_actual, T_be_expected)
        max_tip_pos_err_m = max(max_tip_pos_err_m, err["pos_err_m"])
        max_tip_rot_err_deg = max(max_tip_rot_err_deg, err["rot_err_deg"])

        # 检查手腕是否严格走在绕指尖轴线的平面圆弧上
        rel_w = T_br_cmd[:3, 3] - p_e0
        axial = float(np.dot(rel_w, u_B))
        radial = float(np.linalg.norm(rel_w - axial * u_B))
        chord = float(np.linalg.norm(T_br_cmd[:3, 3] - p_w0))
        chord_expected = 2.0 * r_expected_m * abs(math.sin(math.radians(float(theta)) / 2.0))

        max_radius_err_m = max(max_radius_err_m, abs(radial - r_expected_m))
        max_axial_drift_m = max(max_axial_drift_m, abs(axial - axial_0))
        max_chord_err_m = max(max_chord_err_m, abs(chord - chord_expected))

    # 终点角度 total_deg 的完整结果与三组消融真值误差（均用真实物理 T_re_true 求真实指尖落点）
    dT_end = delta_se3_from_axis_angle(ax_unit, total_deg)
    T_be_target = validate_se3(T_be0 @ dT_end)
    T_br_aligned = apply_canonical_delta_se3(T_br0, dT_end, T_re_true)
    wrist_disp_m = float(np.linalg.norm(T_br_aligned[:3, 3] - p_w0))
    wrist_disp_expected_m = 2.0 * r_expected_m * abs(math.sin(math.radians(total_deg) / 2.0))

    def _eval_ablation(T_re_assumed: np.ndarray) -> dict[str, float]:
        T_br_bad = apply_canonical_delta_se3(T_br0, dT_end, T_re_assumed)
        T_be_phys = validate_se3(T_br_bad @ T_re_true)
        e = se3_error(T_be_phys, T_be_target)
        return {
            "fingertip_pos_err_mm": round(e["pos_err_mm"], 3),
            "fingertip_pos_err_m": e["pos_err_m"],
            "fingertip_rot_err_deg": round(e["rot_err_deg"], 4),
            "wrist_disp_mm": round(float(np.linalg.norm(T_br_bad[:3, 3] - p_w0)) * 1000.0, 3),
        }

    passed = (
        max_tip_pos_err_m < pos_tol_m
        and max_tip_rot_err_deg < rot_tol_deg
        and max_radius_err_m < 1e-10
        and max_axial_drift_m < 1e-10
        and max_chord_err_m < 1e-10
    )

    return {
        "side": valid_side,
        "axis_E": ax_unit.tolist(),
        "angle_deg": total_deg,
        "n_steps": n_steps,
        "status": "PASS" if passed else "FAIL",
        "max_fingertip_pos_err_m": max_tip_pos_err_m,
        "max_fingertip_pos_err_mm": max_tip_pos_err_m * 1000.0,
        "max_fingertip_rot_err_deg": max_tip_rot_err_deg,
        "wrist_arc_radius_mm": round(r_expected_m * 1000.0, 4),
        "max_wrist_arc_radius_err_m": max_radius_err_m,
        "max_wrist_axial_drift_m": max_axial_drift_m,
        "wrist_end_chord_mm": round(wrist_disp_m * 1000.0, 4),
        "wrist_end_chord_expected_mm": round(wrist_disp_expected_m * 1000.0, 4),
        "max_wrist_chord_err_m": max_chord_err_m,
        "ablations_at_end_angle": {
            "full_stage_2_3_aligned": _eval_ablation(T_re_true),
            "naive_unaligned_I4": _eval_ablation(T_re_naive),
            "rotation_only_no_translation": _eval_ablation(T_re_rot_only),
            "forward_x_only_no_lateral_eccentricity": _eval_ablation(T_re_no_ecc),
        },
    }


def _load_pose_json_se3(path: Path) -> np.ndarray:
    d = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(d, dict):
        raise ValueError(f"Pose JSON {path} must be an object.")
    R_wp = s21.rpy_to_rotmat(
        _parse_finite_scalar(d["roll"], "roll"),
        _parse_finite_scalar(d["pitch"], "pitch"),
        _parse_finite_scalar(d["yaw"], "yaw"),
    )
    t_wp = np.array(
        [
            _parse_finite_scalar(d["x"], "x"),
            _parse_finite_scalar(d["y"], "y"),
            _parse_finite_scalar(d["z"], "z"),
        ],
        dtype=np.float64,
    )
    return make_se3(R_wp, t_wp)


def verify_stage_2_3_alignment(
    *,
    urdf_path: Path = DEFAULT_URDF,
    reference: str = "pad_bbox_center",
    pika_pivot_left_json: Path | None = None,
    pika_pivot_right_json: Path | None = None,
    sample_episode_dir: Path | None = DEFAULT_SAMPLE_EPISODE,
) -> dict[str, Any]:
    """执行 Stage 2.3 全套数值与运动学闭环验收，生成可审计报告。"""
    urdf_path = Path(urdf_path).resolve()
    valid_ref = validate_gripper_ref(reference)

    # 1. 与 Stage 2.2 URDF+STL 实时重算做 < 1e-9 m 常量一致性校验 + 实机 SHA-256 核验
    s22_auto = s22.compute_autolife_translation_offsets(urdf_path)
    const_max_diff_m = 0.0
    for side in ("left", "right"):
        for ref_name in VALID_GRIPPER_REFS:
            t_live = np.asarray(
                s22_auto["arms"][side]["references"][ref_name]["t_robot_from_canonical_m"],
                dtype=np.float64,
            )
            t_const = np.asarray(AUTOLIFE_CANONICAL_TRANSLATION_M[side][ref_name], dtype=np.float64)
            const_max_diff_m = max(const_max_diff_m, float(np.linalg.norm(t_live - t_const)))

    kin = s21.load_urdf_kinematics(urdf_path)
    q_reach = {"Joint_Left_Elbow": 90.0, "Joint_Right_Elbow": -90.0}
    R_rand = s21.rpy_to_rotmat(0.41, -0.63, 1.27)
    T_general = make_se3(R_rand, [0.55, -0.22, 1.08])

    # 2. 双臂多姿态、三正交轴 90° 原地绕指尖旋转测试（< 1e-6 m 门禁）
    arm_reports: dict[str, Any] = {}
    all_checks_ok = bool(s22_auto["onboard_sha256_all_matched"]) and (const_max_diff_m < 1e-9)

    for side in ("left", "right"):
        cap = side.capitalize()
        wrist_link = f"Link_{cap}_Wrist_Lower_to_Gripper"
        T_re = get_autolife_canonical_transform(side, reference=valid_ref)
        T_B_w_reach = kin.fk(wrist_link, q_reach, base_link="Link_Zero_Point")
        T_B_w_zero = kin.fk(wrist_link, base_link="Link_Zero_Point")

        yaw_reach = verify_in_place_fingertip_rotation(
            T_B_w_reach, side, axis_E=(0.0, 0.0, 1.0), angle_deg=90.0, n_steps=90, reference=valid_ref
        )
        pitch_reach = verify_in_place_fingertip_rotation(
            T_B_w_reach, side, axis_E=(0.0, 1.0, 0.0), angle_deg=90.0, n_steps=30, reference=valid_ref
        )
        roll_reach = verify_in_place_fingertip_rotation(
            T_B_w_reach, side, axis_E=(1.0, 0.0, 0.0), angle_deg=90.0, n_steps=30, reference=valid_ref
        )
        yaw_zero = verify_in_place_fingertip_rotation(
            T_B_w_zero, side, axis_E=(0.0, 0.0, 1.0), angle_deg=90.0, n_steps=30, reference=valid_ref
        )
        yaw_general = verify_in_place_fingertip_rotation(
            T_general, side, axis_E=(0.0, 0.0, 1.0), angle_deg=90.0, n_steps=30, reference=valid_ref
        )

        # 3. 一般 6DoF 局部增量 + 群复合律 + 可逆往返律校验
        dT_1 = delta_se3_from_axis_angle((0.3, -0.5, 0.8), 37.5, (0.045, -0.028, 0.019))
        dT_2 = delta_se3_from_axis_angle((-0.7, 0.2, 0.6), -52.0, (-0.015, 0.032, -0.024))
        T_step1 = apply_canonical_delta_to_autolife_wrist(T_B_w_reach, dT_1, side, reference=valid_ref)
        T_step12 = apply_canonical_delta_to_autolife_wrist(T_step1, dT_2, side, reference=valid_ref)
        T_direct = apply_canonical_delta_to_autolife_wrist(
            T_B_w_reach, validate_se3(dT_1 @ dT_2), side, reference=valid_ref
        )
        comp_err = se3_error(T_step12, T_direct)

        T_roundtrip = apply_canonical_delta_to_autolife_wrist(
            T_step1, invert_se3(dT_1), side, reference=valid_ref
        )
        inv_err = se3_error(T_roundtrip, T_B_w_reach)

        T_be_cmd = autolife_wrist_to_canonical(T_step1, side, reference=valid_ref)
        T_be_exp = validate_se3(autolife_wrist_to_canonical(T_B_w_reach, side, reference=valid_ref) @ dT_1)
        gen_6dof_err = se3_error(T_be_cmd, T_be_exp)

        # Pika 侧组装状态（支持接入实机 Pivot 标定 JSON，强制校验与 reference 一致；未标定时标称零平移并明示状态）
        pika_json = pika_pivot_left_json if side == "left" else pika_pivot_right_json
        if pika_json is not None:
            t_pika, pika_meta = load_pika_pivot_translation(pika_json, side, reference=valid_ref)
            T_pe = make_se3(s21.get_pika_canonical_rotation(side), t_pika)
        else:
            T_pe = get_pika_canonical_transform(side, reference=valid_ref)
            pika_meta = {
                "source": "nominal_zero_pending_pivot",
                "status": "PENDING_PIVOT_CAPTURE",
                "reference": valid_ref,
                "note": "驱动已内置 (+172, 0, -76) mm；实机 Pivot 采集完成后传入 --pika-pivot-{left,right} 无缝热替换。",
            }

        sub_ok = (
            all(c["status"] == "PASS" for c in (yaw_reach, pitch_reach, roll_reach, yaw_zero, yaw_general))
            and comp_err["pos_err_m"] < 1e-12
            and comp_err["rot_err_deg"] < 1e-10
            and inv_err["pos_err_m"] < 1e-12
            and inv_err["rot_err_deg"] < 1e-10
            and gen_6dof_err["pos_err_m"] < 1e-12
            and gen_6dof_err["rot_err_deg"] < 1e-10
        )
        all_checks_ok = all_checks_ok and sub_ok

        arm_reports[side] = {
            "status": "PASS" if sub_ok else "FAIL",
            "wrist_link": wrist_link,
            "T_robot_from_canonical": T_re.tolist(),
            "T_pika_from_canonical": T_pe.tolist(),
            "pika_translation_meta": pika_meta,
            "in_place_90deg_yaw_reach": yaw_reach,
            "in_place_90deg_pitch_reach": pitch_reach,
            "in_place_90deg_roll_reach": roll_reach,
            "in_place_90deg_yaw_q_zero": yaw_zero,
            "in_place_90deg_yaw_arbitrary_3d_base": yaw_general,
            "group_laws": {
                "general_6dof_tcp_pos_err_m": gen_6dof_err["pos_err_m"],
                "general_6dof_tcp_rot_err_deg": gen_6dof_err["rot_err_deg"],
                "composition_pos_err_m": comp_err["pos_err_m"],
                "composition_rot_err_deg": comp_err["rot_err_deg"],
                "inverse_roundtrip_pos_err_m": inv_err["pos_err_m"],
                "inverse_roundtrip_rot_err_deg": inv_err["rot_err_deg"],
            },
        }

    # 4. 真实 Pika 轨迹片段 -> E* 增量 -> AutoLife 相似变换跨本体等价性验证（可选样本）
    cross_embodiment: dict[str, Any] = {"status": "SKIPPED"}
    if sample_episode_dir is not None and Path(sample_episode_dir).is_dir():
        ep_dir = Path(sample_episode_dir).resolve()
        side_results: dict[str, Any] = {}
        cross_ok = True
        for side, pkey in (("left", "pika_l"), ("right", "pika_r")):
            pose_files = sorted((ep_dir / "localization" / "pose" / pkey).glob("*.json"))
            if len(pose_files) < 20:
                cross_ok = False
                side_results[side] = {"status": "FAIL", "reason": "insufficient_pose_files"}
                continue
            sample_indices = np.linspace(0, len(pose_files) - 1, 11, dtype=int)
            # 使用该手实际解析出的 T_{pika<-E*}（已含外部传入的 Pivot 标定，若未传则为标称零）并额外叠加非零合成杠杆臂做双验证
            max_pos_active = 0.0
            max_rot_active = 0.0
            max_pos_syn = 0.0
            max_rot_syn = 0.0
            T_pe_active = np.asarray(arm_reports[side]["T_pika_from_canonical"], dtype=np.float64)
            T_pe_syn = get_pika_canonical_transform(
                side, reference=valid_ref, t_override_m=[0.020, -0.015, 0.010]
            )
            wrist_link = f"Link_{side.capitalize()}_Wrist_Lower_to_Gripper"
            T_br_start = kin.fk(wrist_link, q_reach, base_link="Link_Zero_Point")

            for idx_a, idx_b in zip(sample_indices[:-1], sample_indices[1:]):
                T_wp_a = _load_pose_json_se3(pose_files[int(idx_a)])
                T_wp_b = _load_pose_json_se3(pose_files[int(idx_b)])
                for T_pe_use, is_syn in ((T_pe_active, False), (T_pe_syn, True)):
                    T_we_a = pika_pose_to_canonical(T_wp_a, side, T_pika_E=T_pe_use)
                    T_we_b = pika_pose_to_canonical(T_wp_b, side, T_pika_E=T_pe_use)
                    dT_E = validate_se3(invert_se3(T_we_a) @ T_we_b)
                    T_br_cmd = apply_canonical_delta_to_autolife_wrist(
                        T_br_start, dT_E, side, reference=valid_ref
                    )
                    T_be_0 = autolife_wrist_to_canonical(T_br_start, side, reference=valid_ref)
                    T_be_1 = autolife_wrist_to_canonical(T_br_cmd, side, reference=valid_ref)
                    dT_auto_actual = validate_se3(invert_se3(T_be_0) @ T_be_1)
                    err = se3_error(dT_auto_actual, dT_E)
                    if is_syn:
                        max_pos_syn = max(max_pos_syn, err["pos_err_m"])
                        max_rot_syn = max(max_rot_syn, err["rot_err_deg"])
                    else:
                        max_pos_active = max(max_pos_active, err["pos_err_m"])
                        max_rot_active = max(max_rot_active, err["rot_err_deg"])

            s_ok = max(max_pos_active, max_pos_syn) < 1e-12 and max(max_rot_active, max_rot_syn) < 1e-10
            cross_ok = cross_ok and s_ok
            side_results[side] = {
                "status": "PASS" if s_ok else "FAIL",
                "n_transitions": len(sample_indices) - 1,
                "active_pika_source": arm_reports[side]["pika_translation_meta"]["source"],
                "active_t_pika_from_canonical_m": T_pe_active[:3, 3].tolist(),
                "active_t_pika_max_pos_err_m": max_pos_active,
                "active_t_pika_max_rot_err_deg": max_rot_active,
                "nonzero_t_pika_20_-15_10mm_max_pos_err_m": max_pos_syn,
                "nonzero_t_pika_20_-15_10mm_max_rot_err_deg": max_rot_syn,
            }
        all_checks_ok = all_checks_ok and cross_ok
        cross_embodiment = {
            "status": "PASS" if cross_ok else "FAIL",
            "episode_dir": str(ep_dir),
            "arms": side_results,
        }

    return {
        "stage": "2.3",
        "overall_status": "PASS" if all_checks_ok else "FAIL",
        "reference": valid_ref,
        "urdf_path": str(urdf_path),
        "onboard_sha256_all_matched": bool(s22_auto["onboard_sha256_all_matched"]),
        "constant_vs_live_urdf_max_diff_m": const_max_diff_m,
        "fixed_tcp_opening_note": {
            "neutral_reference": valid_ref,
            "autolife_4bar_retraction_at_45mm_mm": s22_auto["arms"]["right"]["mid_45mm_x_retraction_vs_closed_mm"],
            "autolife_4bar_retraction_at_90mm_mm": s22_auto["arms"]["right"]["open_90mm_state"]["x_retraction_vs_closed_mm"],
            "pika_linear_rail_retraction_mm": 0.0,
        },
        "arms": arm_reports,
        "cross_embodiment_real_trajectory": cross_embodiment,
    }


# ---------------------------------------------------------------------------
# Rerun 3D 动画验证台：AutoLife URDF 绕指尖原地转 90° 手腕圆弧 + 消融对照
# ---------------------------------------------------------------------------


def _build_closed_gripper_mesh_in_wrist(
    kin: s21.UrdfKinematics,
    mesh_dir: Path,
    side: ArmSide,
    q_closed_deg: float,
) -> tuple[np.ndarray, np.ndarray]:
    """将闭合状态下的单侧夹爪全部 STL 网格合并到 Link_{Side}_Wrist_Lower_to_Gripper 局部系。

    注意：主驱动关节为 `Joint_{Side}_Gripper`（其余 5 个四连杆关节均为其 URDF mimic 关节，
    其中 Left_Finger 乘子为 -1），必须驱动主关节而非直接写子关节。
    """
    cap = side.capitalize()
    wrist_link = f"Link_{cap}_Wrist_Lower_to_Gripper"
    q_map = {f"Joint_{cap}_Gripper": float(q_closed_deg)}
    link_names = [
        wrist_link,
        f"Link_{cap}_Gripper",
        f"Link_{cap}_Gripper_Left_Finger",
        f"Link_{cap}_Gripper_Right_Finger",
        f"Link_{cap}_Gripper_Left_Inner_Knuckle",
        f"Link_{cap}_Gripper_Right_Inner_Knuckle",
        f"Link_{cap}_Gripper_Right_Outer_Knuckle",
    ]
    all_verts: list[np.ndarray] = []
    all_faces: list[np.ndarray] = []
    v_offset = 0
    for ln in link_names:
        stl_path = mesh_dir / f"{ln}.STL"
        if not stl_path.is_file():
            continue
        tris = s22.read_binary_stl_triangles(stl_path)  # (N, 3, 3)
        T_w_l = kin.fk(ln, q_map, base_link=wrist_link)
        pts = tris.reshape(-1, 3)
        pts_w = (T_w_l[:3, :3] @ pts.T).T + T_w_l[:3, 3]
        n_tris = tris.shape[0]
        faces = np.arange(v_offset, v_offset + 3 * n_tris, dtype=np.uint32).reshape(n_tris, 3)
        all_verts.append(pts_w.astype(np.float32))
        all_faces.append(faces)
        v_offset += 3 * n_tris
    return np.vstack(all_verts), np.vstack(all_faces)


def generate_stage_2_3_rerun(
    out_rrd: Path,
    *,
    urdf_path: Path = DEFAULT_URDF,
    reference: str = "pad_bbox_center",
    n_steps: int = 90,
) -> dict[str, Any]:
    """生成 Stage 2.3 Rerun 3D 验证台：AutoLife URDF 夹爪绕指尖 E* 原地转 90° 圆弧动画与消融对照。"""
    import rerun as rr
    import rerun.blueprint as rrb

    out_rrd = Path(out_rrd).resolve()
    out_rrd.parent.mkdir(parents=True, exist_ok=True)
    urdf_path = Path(urdf_path).resolve()
    valid_ref = validate_gripper_ref(reference)
    mesh_dir = (urdf_path.parent / "../meshes/robot_v2_2").resolve()

    kin = s21.load_urdf_kinematics(urdf_path)
    s22_auto = s22.compute_autolife_translation_offsets(urdf_path)
    q_reach = {"Joint_Left_Elbow": 90.0, "Joint_Right_Elbow": -90.0}

    # 按当前 reference 动态计算蓝图标题误差数值，杜绝写死 326.8 mm
    T_re_right = get_autolife_canonical_transform("right", reference=valid_ref)
    t_right_in_E = T_re_right[:3, :3].T @ T_re_right[:3, 3]
    bp_flung_mm = float(math.hypot(t_right_in_E[0], t_right_in_E[1])) * math.sqrt(2.0) * 1000.0
    bp_ecc_mm = abs(float(t_right_in_E[1])) * math.sqrt(2.0) * 1000.0

    bp = rrb.Blueprint(
        rrb.Horizontal(
            rrb.Spatial3DView(
                origin="autolife",
                name=f"1. AutoLife 310 URDF ({valid_ref}): In-Place 90 deg E* Yaw (Green=SE3 Arc, Orange=No-t Flung {bp_flung_mm:.1f} mm)",
            ),
            rrb.Vertical(
                rrb.TimeSeriesView(
                    origin="metrics/fingertip_err_mm",
                    name=f"2. Fingertip Position Error (mm): Aligned 0.000 vs No-Ecc {bp_ecc_mm:.1f} vs No-t {bp_flung_mm:.1f}",
                ),
                rrb.TimeSeriesView(
                    origin="metrics/wrist_arc_mm",
                    name="3. Wrist Circular Arc Chord & Radius Stability (mm)",
                ),
                row_shares=[1, 1],
            ),
            column_shares=[3, 2],
        ),
        collapse_panels=True,
    )

    rec = rr.RecordingStream("stage_2_3_se3_arc_verify")
    rec.save(out_rrd, default_blueprint=bp)

    # 1. 静态底座机器人 URDF（entity_path_prefix 必须为单段 "autolife"，避免 Rerun 路径转义导致蓝图选空）
    tree = rr.urdf.UrdfTree.from_file_path(
        urdf_path,
        entity_path_prefix="autolife",
        frame_prefix="autolife/",
    )
    tree.log_urdf_to_recording(rec)
    rec.log("autolife", rr.ViewCoordinates.RIGHT_HAND_Z_UP, static=True)

    # 在第 0 帧以时间序列覆盖静态 URDF 的默认零位（避免与 UrdfTree 内置静态关节产生重复 child_frame 冲突）
    rec.set_time("yaw_deg", sequence=0)
    j_le = tree.get_joint_by_name("Joint_Left_Elbow")
    j_re = tree.get_joint_by_name("Joint_Right_Elbow")
    rec.log("autolife/pose_joints/left_elbow", j_le.compute_transform(math.radians(90.0)))
    rec.log("autolife/pose_joints/right_elbow", j_re.compute_transform(math.radians(-90.0)))
    gripper_mimics = (
        ("", 1.0),
        ("_Left_Inner_Knuckle", 1.0),
        ("_Left_Finger", -1.0),
        ("_Right_Outer_Knuckle", -1.0),
        ("_Right_Inner_Knuckle", -1.0),
        ("_Right_Finger", 1.0),
    )
    for side in ("left", "right"):
        cap = side.capitalize()
        q_closed_rad = math.radians(float(s22_auto["arms"][side]["closed_state"]["q_deg"]))
        for sfx, mult in gripper_mimics:
            jname = f"Joint_{cap}_Gripper{sfx}"
            jnt = tree.get_joint_by_name(jname)
            rec.log(
                f"autolife/pose_joints/{jname}",
                jnt.compute_transform(q_closed_rad * mult, clamp=False),
            )
        # 为 6 条轨迹实体预先静态绑定坐标系，避免第 0 帧尚未写入线段时缺少 CoordinateFrame 报错
        for trail_name in ("wrist_circular_arc", "rot_only_tip_flung", "no_ecc_tip_drift"):
            rec.log(
                f"autolife/trails/{side}_{trail_name}",
                rr.CoordinateFrame("autolife/Link_Zero_Point"),
                static=True,
            )

    # 2. 预加载左右侧闭合夹爪刚体网格（静态各存一份：绿色=Stage 2.3 对齐，橙色=仅旋转无平移消融）
    side_ctx: dict[str, dict[str, Any]] = {}
    for side in ("left", "right"):
        cap = side.capitalize()
        wrist_link = f"Link_{cap}_Wrist_Lower_to_Gripper"
        q_closed_deg = float(s22_auto["arms"][side]["closed_state"]["q_deg"])
        verts, faces = _build_closed_gripper_mesh_in_wrist(kin, mesh_dir, side, q_closed_deg)

        T_br0 = kin.fk(wrist_link, q_reach, base_link="Link_Zero_Point")
        T_re = get_autolife_canonical_transform(side, reference=valid_ref)
        T_re_rot_only = make_se3(T_re[:3, :3], np.zeros(3, dtype=np.float64))
        T_re_no_ecc = make_se3(T_re[:3, :3], np.array([T_re[0, 3], 0.0, 0.0], dtype=np.float64))
        T_be0 = autolife_wrist_to_canonical(T_br0, side, T_robot_E=T_re)

        # 绿色实心网格：完整 Stage 2.3 SE(3) 对齐（显式绑定 child_frame 避免帧树歧义）
        aligned_frame = f"autolife/sim_aligned_{side}_wrist"
        rot_only_frame = f"autolife/sim_rot_only_{side}_wrist"
        rec.log(
            f"autolife/sim_aligned/{side}_gripper/mesh",
            rr.CoordinateFrame(aligned_frame),
            rr.Mesh3D(
                vertex_positions=verts,
                triangle_indices=faces,
                albedo_factor=[70, 225, 130, 235],
            ),
            static=True,
        )
        # 橙色半透明网格：仅旋转无平移消融（展示指尖被甩飞）
        rec.log(
            f"autolife/sim_rot_only/{side}_gripper/mesh",
            rr.CoordinateFrame(rot_only_frame),
            rr.Mesh3D(
                vertex_positions=verts,
                triangle_indices=faces,
                albedo_factor=[245, 125, 50, 125],
            ),
            static=True,
        )
        # 静态标注：初始手腕原位点 + 钉死目标指尖 E* 锚点
        rec.log(
            f"autolife/anchors/{side}_E_star_pin",
            rr.CoordinateFrame("autolife/Link_Zero_Point"),
            rr.Points3D(
                positions=[T_be0[:3, 3].tolist()],
                colors=[[255, 235, 50]],
                radii=[0.0085],
                labels=[f"{cap[0]}_E*_target_pin"],
            ),
            static=True,
        )
        rec.log(
            f"autolife/anchors/{side}_wrist_start",
            rr.CoordinateFrame("autolife/Link_Zero_Point"),
            rr.Points3D(
                positions=[T_br0[:3, 3].tolist()],
                colors=[[120, 200, 255]],
                radii=[0.0065],
                labels=[f"{cap[0]}_wrist_t0"],
            ),
            static=True,
        )
        t_in_E = T_re[:3, :3].T @ T_re[:3, 3]
        arc_r_mm = float(math.hypot(t_in_E[0], t_in_E[1])) * 1000.0
        flung_mm = arc_r_mm * math.sqrt(2.0)
        ecc_mm = abs(float(t_in_E[1])) * math.sqrt(2.0) * 1000.0
        side_ctx[side] = {
            "T_br0": T_br0,
            "T_re": T_re,
            "T_re_rot_only": T_re_rot_only,
            "T_re_no_ecc": T_re_no_ecc,
            "T_be0": T_be0,
            "aligned_frame": aligned_frame,
            "rot_only_frame": rot_only_frame,
            "arc_r_mm": arc_r_mm,
            "flung_mm": flung_mm,
            "ecc_mm": ecc_mm,
            "wrist_arc_pts": [],
            "rot_only_tip_pts": [],
            "no_ecc_tip_pts": [],
        }

    # 3. 逐帧动画（frame = 0..n_steps 对应绕 +Z_E* 旋转 0° -> +90°）
    angles = np.linspace(0.0, 90.0, n_steps + 1)
    for frame_idx, theta in enumerate(angles):
        rec.set_time("yaw_deg", sequence=frame_idx)
        dT = delta_se3_from_axis_angle((0.0, 0.0, 1.0), float(theta))

        for side in ("left", "right"):
            cap = side.capitalize()
            ctx = side_ctx[side]
            T_br0 = ctx["T_br0"]
            T_re = ctx["T_re"]
            T_be0 = ctx["T_be0"]

            # 完整 Stage 2.3 SE(3) 对齐
            T_br_cmd = apply_canonical_delta_se3(T_br0, dT, T_re)
            T_be_actual = validate_se3(T_br_cmd @ T_re)
            # 消融 1：仅旋转不加平移
            T_br_rot = apply_canonical_delta_se3(T_br0, dT, ctx["T_re_rot_only"])
            T_be_rot = validate_se3(T_br_rot @ T_re)
            # 消融 2：漏掉 -30.35 mm 侧偏
            T_br_no_ecc = apply_canonical_delta_se3(T_br0, dT, ctx["T_re_no_ecc"])
            T_be_no_ecc = validate_se3(T_br_no_ecc @ T_re)

            # 更新对齐夹爪与消融夹爪刚体位姿（在 Link_Zero_Point 基座系下，显式指定 child_frame）
            rec.log(
                f"autolife/sim_aligned/{side}_gripper",
                rr.Transform3D(
                    translation=T_br_cmd[:3, 3],
                    mat3x3=T_br_cmd[:3, :3],
                    parent_frame="autolife/Link_Zero_Point",
                    child_frame=ctx["aligned_frame"],
                ),
            )
            rec.log(
                f"autolife/sim_rot_only/{side}_gripper",
                rr.Transform3D(
                    translation=T_br_rot[:3, 3],
                    mat3x3=T_br_rot[:3, :3],
                    parent_frame="autolife/Link_Zero_Point",
                    child_frame=ctx["rot_only_frame"],
                ),
            )

            # 绘制对齐后 E* 三轴（钉死在目标指尖中心原地旋转）+ 杠杆臂连线（手腕 -> 指尖）
            p_e = T_be_actual[:3, 3]
            R_e = T_be_actual[:3, :3]
            p_w = T_br_cmd[:3, 3]
            axis_len = 0.09
            rec.log(
                f"autolife/sim_aligned/{side}_E_star_axes",
                rr.CoordinateFrame("autolife/Link_Zero_Point"),
                rr.Arrows3D(
                    origins=[p_e.tolist()] * 3,
                    vectors=[(R_e[:, 0] * axis_len).tolist(), (R_e[:, 1] * axis_len).tolist(), (R_e[:, 2] * axis_len).tolist()],
                    colors=[[255, 45, 45], [40, 235, 75], [45, 135, 255]],
                    labels=[f"{cap[0]}_E*+X", f"{cap[0]}_E*+Y", f"{cap[0]}_E*+Z"],
                    radii=0.0036,
                ),
            )
            rec.log(
                f"autolife/sim_aligned/{side}_lever_arm",
                rr.CoordinateFrame("autolife/Link_Zero_Point"),
                rr.Arrows3D(
                    origins=[p_w.tolist()],
                    vectors=[(p_e - p_w).tolist()],
                    colors=[[255, 220, 40]],
                    radii=0.0032,
                ),
            )

            ctx["wrist_arc_pts"].append(p_w.tolist())
            ctx["rot_only_tip_pts"].append(T_be_rot[:3, 3].tolist())
            ctx["no_ecc_tip_pts"].append(T_be_no_ecc[:3, 3].tolist())

            if len(ctx["wrist_arc_pts"]) >= 2:
                rec.log(
                    f"autolife/trails/{side}_wrist_circular_arc",
                    rr.LineStrips3D(
                        strips=[ctx["wrist_arc_pts"]],
                        colors=[[0, 230, 255]],
                        radii=[0.0035],
                        labels=[f"{cap[0]}_wrist_arc_{ctx['arc_r_mm']:.0f}mm"],
                    ),
                )
                rec.log(
                    f"autolife/trails/{side}_rot_only_tip_flung",
                    rr.LineStrips3D(
                        strips=[ctx["rot_only_tip_pts"]],
                        colors=[[255, 100, 35]],
                        radii=[0.0030],
                        labels=[f"{cap[0]}_rot_only_flung_{ctx['flung_mm']:.0f}mm"],
                    ),
                )
                rec.log(
                    f"autolife/trails/{side}_no_ecc_tip_drift",
                    rr.LineStrips3D(
                        strips=[ctx["no_ecc_tip_pts"]],
                        colors=[[255, 200, 60]],
                        radii=[0.0025],
                        labels=[f"{cap[0]}_no_ecc_drift_{ctx['ecc_mm']:.0f}mm"],
                    ),
                )

            if side == "right":
                err_aligned_mm = float(np.linalg.norm(p_e - T_be0[:3, 3])) * 1000.0
                err_rot_mm = float(np.linalg.norm(T_be_rot[:3, 3] - T_be0[:3, 3])) * 1000.0
                err_no_ecc_mm = float(np.linalg.norm(T_be_no_ecc[:3, 3] - T_be0[:3, 3])) * 1000.0
                chord_mm = float(np.linalg.norm(p_w - T_br0[:3, 3])) * 1000.0
                u_B = T_be0[:3, :3][:, 2]
                rel_w = p_w - T_be0[:3, 3]
                radius_mm = float(np.linalg.norm(rel_w - float(np.dot(rel_w, u_B)) * u_B)) * 1000.0

                rec.log("metrics/fingertip_err_mm/stage_2_3_aligned", rr.Scalars(err_aligned_mm))
                rec.log("metrics/fingertip_err_mm/no_lateral_eccentricity", rr.Scalars(err_no_ecc_mm))
                rec.log("metrics/fingertip_err_mm/rotation_only_no_t", rr.Scalars(err_rot_mm))
                rec.log("metrics/wrist_arc_mm/wrist_chord_disp", rr.Scalars(chord_mm))
                rec.log("metrics/wrist_arc_mm/wrist_arc_radius", rr.Scalars(radius_mm))

    rec.flush()
    rec.disconnect()
    return {
        "rrd_path": str(out_rrd),
        "frames": int(n_steps + 1),
        "size_mb": round(out_rrd.stat().st_size / (1024 * 1024), 3),
    }


def generate_stage_2_3_arc_svg(
    out_svg: Path,
    report: dict[str, Any],
    *,
    urdf_path: Path = DEFAULT_URDF,
    reference: str = "pad_bbox_center",
) -> Path:
    """生成清晰的俯视图 SVG 示意图（手腕圆弧 231.08 mm vs 指尖钉死 0.000 mm vs 消融甩偏 326.8 / 42.9 mm）。"""
    out_svg = Path(out_svg).resolve()
    out_svg.parent.mkdir(parents=True, exist_ok=True)
    kin = s21.load_urdf_kinematics(Path(urdf_path).resolve())
    q_reach = {"Joint_Left_Elbow": 90.0, "Joint_Right_Elbow": -90.0}
    T_br0 = kin.fk("Link_Right_Wrist_Lower_to_Gripper", q_reach, base_link="Link_Zero_Point")
    T_re = get_autolife_canonical_transform("right", reference=reference)
    T_re_rot = make_se3(T_re[:3, :3], np.zeros(3, dtype=np.float64))
    T_re_no_ecc = make_se3(T_re[:3, :3], np.array([T_re[0, 3], 0.0, 0.0], dtype=np.float64))
    T_be0 = autolife_wrist_to_canonical(T_br0, "right", T_robot_E=T_re)

    # 转换到初始 E*_0 水平面 (X_E 前向, Y_E 向左)，便于零歧义俯视展示
    inv_be0 = invert_se3(T_be0)
    angles = np.linspace(0.0, 90.0, 46)
    w_pts = []
    rot_pts = []
    ne_pts = []
    for th in angles:
        dT = delta_se3_from_axis_angle((0.0, 0.0, 1.0), float(th))
        p_w = (inv_be0 @ apply_canonical_delta_se3(T_br0, dT, T_re))[:3, 3] * 1000.0
        p_r = (inv_be0 @ apply_canonical_delta_se3(T_br0, dT, T_re_rot) @ T_re)[:3, 3] * 1000.0
        p_n = (inv_be0 @ apply_canonical_delta_se3(T_br0, dT, T_re_no_ecc) @ T_re)[:3, 3] * 1000.0
        w_pts.append((float(p_w[0]), float(p_w[1])))
        rot_pts.append((float(p_r[0]), float(p_r[1])))
        ne_pts.append((float(p_n[0]), float(p_n[1])))

    # SVG 坐标映射：横轴为 -Y_E（向右为右，向左为左），纵轴为 -X_E（向上为夹爪前方 +X_E）
    W, H = 900, 540
    cx, cy = 410.0, 280.0
    scale = 0.78  # px / mm

    def to_px(x_fwd: float, y_left: float) -> tuple[float, float]:
        return cx - y_left * scale, cy - x_fwd * scale

    def poly_str(pts: list[tuple[float, float]]) -> str:
        return " ".join(f"{to_px(x, y)[0]:.1f},{to_px(x, y)[1]:.1f}" for x, y in pts)

    p_e_px = to_px(0.0, 0.0)
    p_w0_px = to_px(*w_pts[0])
    p_w90_px = to_px(*w_pts[-1])
    p_rot90_px = to_px(*rot_pts[-1])
    p_ne90_px = to_px(*ne_pts[-1])

    yaw_r = report["arms"]["right"]["in_place_90deg_yaw_reach"]
    aligned_err = yaw_r["max_fingertip_pos_err_m"]
    rot_err_mm = yaw_r["ablations_at_end_angle"]["rotation_only_no_translation"]["fingertip_pos_err_mm"]
    ne_err_mm = yaw_r["ablations_at_end_angle"]["forward_x_only_no_lateral_eccentricity"]["fingertip_pos_err_mm"]
    r_mm = yaw_r["wrist_arc_radius_mm"]

    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" style="background:#0f172a;font-family:sans-serif">
  <text x="24" y="34" fill="#f8fafc" font-size="17" font-weight="700">Stage 2.3 俯视图：指尖 E* 原地绕 +Z 逆时针转 90°（右手，E*0 平面）</text>
  <text x="24" y="56" fill="#94a3b8" font-size="12.5">完整 SE(3) 对齐指尖最大误差 = {aligned_err:.2e} m (&lt; 1e-6 m PASS) ｜ 手腕圆弧半径 R = {r_mm:.2f} mm</text>

  <!-- 坐标轴参考 -->
  <line x1="{cx-260:.1f}" y1="{cy:.1f}" x2="{cx+300:.1f}" y2="{cy:.1f}" stroke="#334155" stroke-dasharray="4 4"/>
  <line x1="{cx:.1f}" y1="75" x2="{cx:.1f}" y2="{H-25}" stroke="#334155" stroke-dasharray="4 4"/>
  <text x="{cx+6:.1f}" y="90" fill="#ef4444" font-size="12">+X_E*0（前向）</text>
  <text x="{cx-255:.1f}" y="{cy-8:.1f}" fill="#22c55e" font-size="12">+Y_E*0（左向）</text>

  <!-- 圆弧与消融轨迹 -->
  <polyline fill="none" stroke="#06b6d4" stroke-width="3.2" points="{poly_str(w_pts)}"/>
  <polyline fill="none" stroke="#f97316" stroke-width="2.6" stroke-dasharray="6 4" points="{poly_str(rot_pts)}"/>
  <polyline fill="none" stroke="#facc15" stroke-width="2.4" stroke-dasharray="3 3" points="{poly_str(ne_pts)}"/>

  <!-- 杠杆臂 t=0 与 t=90° -->
  <line x1="{p_w0_px[0]:.1f}" y1="{p_w0_px[1]:.1f}" x2="{p_e_px[0]:.1f}" y2="{p_e_px[1]:.1f}" stroke="#38bdf8" stroke-width="2.2"/>
  <line x1="{p_w90_px[0]:.1f}" y1="{p_w90_px[1]:.1f}" x2="{p_e_px[0]:.1f}" y2="{p_e_px[1]:.1f}" stroke="#22c55e" stroke-width="2.6"/>

  <!-- 关键点 -->
  <circle cx="{p_e_px[0]:.1f}" cy="{p_e_px[1]:.1f}" r="7" fill="#22c55e" stroke="#ffffff" stroke-width="2"/>
  <circle cx="{p_w0_px[0]:.1f}" cy="{p_w0_px[1]:.1f}" r="6" fill="#38bdf8"/>
  <circle cx="{p_w90_px[0]:.1f}" cy="{p_w90_px[1]:.1f}" r="6" fill="#06b6d4" stroke="#ffffff" stroke-width="1.5"/>
  <circle cx="{p_rot90_px[0]:.1f}" cy="{p_rot90_px[1]:.1f}" r="6" fill="#f97316"/>
  <circle cx="{p_ne90_px[0]:.1f}" cy="{p_ne90_px[1]:.1f}" r="5" fill="#facc15"/>

  <!-- 标注（分区错开并附引导线，杜绝文字与曲线/文字重叠及裁边） -->
  <line x1="{p_e_px[0]:.1f}" y1="{p_e_px[1]:.1f}" x2="{p_e_px[0]+24:.1f}" y2="{p_e_px[1]-34:.1f}" stroke="#4ade80" stroke-width="1.2" stroke-dasharray="2 2"/>
  <text x="{p_e_px[0]+28:.1f}" y="{p_e_px[1]-32:.1f}" fill="#4ade80" font-size="13" font-weight="700">E* 指尖中心（钉死 0.000 mm）</text>
  <line x1="{p_ne90_px[0]:.1f}" y1="{p_ne90_px[1]:.1f}" x2="{p_ne90_px[0]-36:.1f}" y2="{p_ne90_px[1]-52:.1f}" stroke="#fde047" stroke-width="1.2" stroke-dasharray="2 2"/>
  <text x="{max(20.0, p_ne90_px[0]-255.0):.1f}" y="{p_ne90_px[1]-56:.1f}" fill="#fde047" font-size="12.5" font-weight="700">消融2：漏侧偏 → 指尖偏 {ne_err_mm:.1f} mm</text>
  <text x="{p_w0_px[0]-8:.1f}" y="{p_w0_px[1]+26:.1f}" fill="#38bdf8" font-size="12">手腕起点 (0°)</text>
  <text x="{p_w90_px[0]+14:.1f}" y="{p_w90_px[1]+5:.1f}" fill="#22d3ee" font-size="12.5" font-weight="700">目标手腕 (+90°，弦长 {yaw_r['wrist_end_chord_mm']:.1f} mm)</text>
  <line x1="{p_rot90_px[0]:.1f}" y1="{p_rot90_px[1]:.1f}" x2="{p_rot90_px[0]-18:.1f}" y2="{p_rot90_px[1]+28:.1f}" stroke="#fb923c" stroke-width="1.2" stroke-dasharray="2 2"/>
  <text x="20.0" y="{p_rot90_px[1]+44:.1f}" fill="#fb923c" font-size="12.5" font-weight="700">消融1：无平移 t=0 → 指尖甩偏 {rot_err_mm:.1f} mm</text>
</svg>
"""
    out_svg.write_text(svg, encoding="utf-8")
    return out_svg


def main() -> int:
    parser = argparse.ArgumentParser(description="Stage 2.3: SE(3) canonical TCP alignment & 90-deg arc verification")
    parser.add_argument("--urdf", type=Path, default=DEFAULT_URDF)
    parser.add_argument("--reference", choices=VALID_GRIPPER_REFS, default="pad_bbox_center")
    parser.add_argument("--pika-pivot-left", type=Path, default=None)
    parser.add_argument("--pika-pivot-right", type=Path, default=None)
    parser.add_argument("--sample-episode", type=Path, default=DEFAULT_SAMPLE_EPISODE)
    parser.add_argument("--out-report", type=Path, default=ARTIFACTS_DIR / "stage_2_3_report.json")
    parser.add_argument("--out-rrd", type=Path, default=ARTIFACTS_DIR / "stage_2_3_verify.rrd")
    parser.add_argument("--out-svg", type=Path, default=ARTIFACTS_DIR / "images" / "stage_2_3_se3_arc_proof.svg")
    parser.add_argument("--skip-rerun", action="store_true")
    args = parser.parse_args()

    ep_dir = args.sample_episode if (args.sample_episode and args.sample_episode.is_dir()) else None
    report = verify_stage_2_3_alignment(
        urdf_path=args.urdf,
        reference=args.reference,
        pika_pivot_left_json=args.pika_pivot_left,
        pika_pivot_right_json=args.pika_pivot_right,
        sample_episode_dir=ep_dir,
    )

    if not args.skip_rerun:
        rrd_info = generate_stage_2_3_rerun(args.out_rrd, urdf_path=args.urdf, reference=args.reference)
        report["rerun_artifact"] = rrd_info

    svg_path = generate_stage_2_3_arc_svg(args.out_svg, report, urdf_path=args.urdf, reference=args.reference)
    report["arc_diagram_svg"] = str(svg_path)

    args.out_report.parent.mkdir(parents=True, exist_ok=True)
    args.out_report.write_text(
        json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )

    print(f"[Stage 2.3] overall_status={report['overall_status']} | ref={report['reference']}")
    print(f"  const_vs_live_urdf_max_diff = {report['constant_vs_live_urdf_max_diff_m']:.3e} m")
    for side in ("left", "right"):
        yr = report["arms"][side]["in_place_90deg_yaw_reach"]
        ab = yr["ablations_at_end_angle"]
        print(
            f"  [{side:5s}] 90deg yaw tip_err={yr['max_fingertip_pos_err_m']:.3e} m "
            f"| wrist_arc_R={yr['wrist_arc_radius_mm']:.2f} mm, chord={yr['wrist_end_chord_mm']:.2f} mm "
            f"| ablations: naive={ab['naive_unaligned_I4']['fingertip_pos_err_mm']:.1f}mm/{ab['naive_unaligned_I4']['fingertip_rot_err_deg']:.1f}deg, "
            f"rot_only={ab['rotation_only_no_translation']['fingertip_pos_err_mm']:.1f}mm, "
            f"no_ecc={ab['forward_x_only_no_lateral_eccentricity']['fingertip_pos_err_mm']:.1f}mm"
        )
    if "rerun_artifact" in report:
        print(f"  RRD saved: {report['rerun_artifact']['rrd_path']} ({report['rerun_artifact']['size_mb']} MB)")
    print(f"  Report saved: {args.out_report}")
    return 0 if report["overall_status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
