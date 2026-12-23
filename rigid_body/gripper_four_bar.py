"""AutoLife 310 四连杆平行夹爪接触面几何提取与 361 点单调开合运动学。

仅依赖标准库、``numpy``、``se3_math``、``relative_pose.contract_20d`` 与同包刚体模块，
不顶层硬依赖 ``robot_safety`` 或 ``stage_5``：
- ``compute_autolife_translation_offsets``：由 URDF + 双指二进制 STL 精确二分求解闭合/满开状态、
  内侧平面接触面几何（``pad_bbox_center`` / ``pad_area_centroid`` / ``distal_tip``）与回缩曲线；
- ``AutolifeGripperKinematics``：实现 0..360 deg 电机指令 ↔ 90..0 mm 物理间距 ↔ URDF 主关节角
  与 6 个 ``<mimic>`` 关节展开，支持注入外部 ``gripper_mapper`` 或默认 4 点实测分段线性标定。
"""

from __future__ import annotations

import hashlib
import math
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from relative_pose.contract_20d import ArmSide, VALID_GRIPPER_REFS, validate_side
from rigid_body.autolife_extrinsics import AUTOLIFE_R_ROBOT_FROM_E_STAR
from rigid_body.stl_mesh import read_binary_stl_triangles
from rigid_body.urdf_loader import UrdfKinematics, load_urdf_kinematics
from se3_math.validators import as_finite_float

DEFAULT_AUTOLIFE_URDF_PATH: Path = (
    Path(__file__).resolve().parents[1] / "assets" / "autolife_s2_urdf" / "descriptions" / "urdfs" / "robot_v2_2.urdf"
)

# AutoLife 310 真机（10.1.244.50）机载 SDK 实测 SHA-256 摘要（2026-12-18 只读核对留存）
ONBOARD_310_SDK_SHA256: dict[str, str] = {
    "urdfs/robot_v2_2.urdf": "0a2c883e19aa1af25c04fa91b6f669a46640f181ceba631fa1b78d2fa138cae0",
    "meshes/robot_v2_2/Link_Left_Gripper_Left_Finger.STL": "aa7acd7ba602993674bbbcd3699dc3e9e291363cf6f7b9ac7690d592e3e8c644",
    "meshes/robot_v2_2/Link_Left_Gripper_Right_Finger.STL": "13e28d9bb3a25e5d1d53d201df588c2c8419c07e6b74ea841fa828c5a1b95029",
    "meshes/robot_v2_2/Link_Right_Gripper_Left_Finger.STL": "27ccc64cde0c23a249a7c6d053b8bab50ff9f3871d863713edc5226de8059bea",
    "meshes/robot_v2_2/Link_Right_Gripper_Right_Finger.STL": "f28cb7d6f18a14c69a2968111ce325e08734d6effd3ccebb378a0306647881a3",
}

AUTOLIFE_GRIPPER_MIMICS: tuple[tuple[str, float], ...] = (
    ("", 1.0),
    ("_Left_Inner_Knuckle", 1.0),
    ("_Left_Finger", -1.0),
    ("_Right_Outer_Knuckle", -1.0),
    ("_Right_Inner_Knuckle", -1.0),
    ("_Right_Finger", 1.0),
)

# 与 AutoLife 310 实测 4 点分段线性标定表严格一致：0↔9.00cm, 150↔5.25cm, 250↔2.25cm, 360↔0.00cm
DEFAULT_GRIPPER_CALIBRATION_KNOTS: tuple[tuple[float, float], ...] = (
    (0.0, 9.00),
    (150.0, 5.25),
    (250.0, 2.25),
    (360.0, 0.00),
)
_KNOT_MOTOR_DEG = np.array([k[0] for k in DEFAULT_GRIPPER_CALIBRATION_KNOTS], dtype=np.float64)
_KNOT_GAP_CM = np.array([k[1] for k in DEFAULT_GRIPPER_CALIBRATION_KNOTS], dtype=np.float64)
_KNOT_G_ASC = np.array([0.0, 2.25 / 9.0, 5.25 / 9.0, 1.0], dtype=np.float64)
_KNOT_DEG_ASC = _KNOT_MOTOR_DEG[::-1].copy()


def _req_finite_float(
    value: Any,
    name: str,
    *,
    min_val: float | None = None,
    max_val: float | None = None,
) -> float:
    if isinstance(value, np.ndarray):
        raise ValueError(f"{name} must be finite real, got {type(value).__name__}: {value!r}")
    fv = as_finite_float(value, name)
    if min_val is not None and fv < min_val:
        raise ValueError(f"{name}={fv} must be >= {min_val}.")
    if max_val is not None and fv > max_val:
        raise ValueError(f"{name}={fv} must be <= {max_val}.")
    return fv


def default_motor_deg_to_gap_cm(motor_deg: float, *, clamp: bool = False) -> float:
    """默认 4 点分段线性标定：AutoLife 夹爪电机角 ``[0, 360]`` deg → 物理间距 ``[9.0, 0.0]`` cm。"""
    deg = _req_finite_float(motor_deg, "motor_deg")
    if clamp:
        deg = max(0.0, min(360.0, deg))
    elif not (0.0 <= deg <= 360.0):
        raise ValueError(f"motor_deg={deg} outside [0.0, 360.0].")
    return float(np.interp(deg, _KNOT_MOTOR_DEG, _KNOT_GAP_CM))


def default_gripper_01_to_motor_deg(g_01: float, *, clamp: bool = False) -> float:
    """默认 4 点分段线性标定：归一化开合度 ``[0, 1]`` → 电机角 ``[360, 0]`` deg。"""
    g = _req_finite_float(g_01, "g_01")
    if clamp:
        g = max(0.0, min(1.0, g))
    elif not (0.0 <= g <= 1.0):
        raise ValueError(f"g_01={g} outside [0.0, 1.0].")
    return float(np.interp(g, _KNOT_G_ASC, _KNOT_DEG_ASC))


def default_motor_deg_to_gripper_01(motor_deg: float, *, encoder_overshoot_tol_deg: float = 0.0) -> float:
    """默认 4 点分段线性标定：电机角 ``[0, 360]`` deg（含容差）→ 归一化开合度 ``[1.0, 0.0]``。"""
    deg = _req_finite_float(motor_deg, "motor_deg")
    tol = _req_finite_float(encoder_overshoot_tol_deg, "encoder_overshoot_tol_deg", min_val=0.0, max_val=30.0)
    if deg < -tol or deg > 360.0 + tol:
        raise ValueError(f"motor_deg={deg} outside allowed encoder range [{-tol}, {360.0 + tol}].")
    gap = float(np.interp(max(0.0, min(360.0, deg)), _KNOT_MOTOR_DEG, _KNOT_GAP_CM))
    return max(0.0, min(1.0, gap / 9.0))


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _eval_autolife_gripper_at_angle(
    kin: UrdfKinematics,
    side: str,
    q_deg: float,
    left_tris: np.ndarray,
    right_tris: np.ndarray,
    *,
    pad_front_window_m: float = 0.027,
    plane_tol_m: float = 1e-4,
) -> dict[str, Any]:
    """在指定 ``Joint_{Side}_Gripper`` 角度下，精确计算双指内侧平面接触面几何。"""
    cap = validate_side(side).capitalize()
    wrist_link = f"Link_{cap}_Wrist_Lower_to_Gripper"
    jname = f"Joint_{cap}_Gripper"
    R_re = AUTOLIFE_R_ROBOT_FROM_E_STAR

    finger_data: dict[str, dict[str, Any]] = {}
    for fside, tris in (("left", left_tris), ("right", right_tris)):
        flink = f"Link_{cap}_Gripper_{fside.capitalize()}_Finger"
        T_wf = kin.fk(flink, {jname: float(q_deg)}, base_link=wrist_link)
        pts = tris.reshape(-1, 3)
        pts_w = (T_wf[:3, :3] @ pts.T).T + T_wf[:3, 3]
        pts_c = (R_re.T @ pts_w.T).T.reshape(-1, 3, 3)

        x_tip = float(pts_c[:, :, 0].max())
        x_cut = x_tip - pad_front_window_m
        front_verts = pts_c[pts_c[:, :, 0] >= x_cut]
        if front_verts.size == 0:
            raise ValueError(f"No front pad vertices found for {flink} at q={q_deg} deg.")
        y_inner = float(front_verts[:, 1].min() if fside == "left" else front_verts[:, 1].max())

        on_pad = np.all(np.abs(pts_c[:, :, 1] - y_inner) <= plane_tol_m, axis=1) & np.all(
            pts_c[:, :, 0] >= x_cut, axis=1
        )
        t_pad = pts_c[on_pad]
        if len(t_pad) == 0:
            raise ValueError(f"Failed to isolate inner contact pad triangles for {flink} at q={q_deg} deg.")

        v0, v1, v2 = t_pad[:, 0], t_pad[:, 1], t_pad[:, 2]
        areas = 0.5 * np.linalg.norm(np.cross(v1 - v0, v2 - v0), axis=1)
        area_tot = float(areas.sum())
        if area_tot <= 0.0:
            raise ValueError(f"Degenerate zero-area contact pad on {flink}.")
        ctrs = (v0 + v1 + v2) / 3.0
        area_ctr = (areas[:, None] * ctrs).sum(axis=0) / area_tot
        pad_verts = t_pad.reshape(-1, 3)
        bb_min, bb_max = pad_verts.min(axis=0), pad_verts.max(axis=0)
        bb_ctr = 0.5 * (bb_min + bb_max)

        finger_data[fside] = {
            "y_inner_m": y_inner,
            "x_tip_m": x_tip,
            "pad_x_range_m": [float(bb_min[0]), float(bb_max[0])],
            "pad_z_range_m": [float(bb_min[2]), float(bb_max[2])],
            "pad_area_mm2": area_tot * 1e6,
            "pad_triangle_count": int(len(t_pad)),
            "area_centroid_canon_m": area_ctr,
            "bbox_center_canon_m": bb_ctr,
        }

    fl, fr = finger_data["left"], finger_data["right"]
    gap_m = fl["y_inner_m"] - fr["y_inner_m"]
    pad_bbox_c = 0.5 * (fl["bbox_center_canon_m"] + fr["bbox_center_canon_m"])
    pad_area_c = 0.5 * (fl["area_centroid_canon_m"] + fr["area_centroid_canon_m"])
    distal_tip_c = np.array(
        [
            0.5 * (fl["pad_x_range_m"][1] + fr["pad_x_range_m"][1]),
            0.5 * (fl["y_inner_m"] + fr["y_inner_m"]),
            float(pad_bbox_c[2]),
        ],
        dtype=np.float64,
    )
    return {
        "q_deg": float(q_deg),
        "q_rad": math.radians(q_deg),
        "gap_m": float(gap_m),
        "pad_bbox_center_canon_m": pad_bbox_c,
        "pad_area_centroid_canon_m": pad_area_c,
        "distal_tip_canon_m": distal_tip_c,
        "pad_bbox_center_wrist_m": R_re @ pad_bbox_c,
        "pad_area_centroid_wrist_m": R_re @ pad_area_c,
        "distal_tip_wrist_m": R_re @ distal_tip_c,
        "left_finger": fl,
        "right_finger": fr,
    }


def _bisect_gripper_angle_for_gap(
    kin: UrdfKinematics,
    side: str,
    target_gap_m: float,
    left_tris: np.ndarray,
    right_tris: np.ndarray,
    *,
    q_lo_deg: float = -30.0,
    q_hi_deg: float = 40.0,
    tol_m: float = 1e-7,
) -> dict[str, Any]:
    """在单调区间内二分求解使两指内侧间距等于 ``target_gap_m`` 的精确关节角。"""
    g_lo = _eval_autolife_gripper_at_angle(kin, side, q_lo_deg, left_tris, right_tris)["gap_m"]
    g_hi = _eval_autolife_gripper_at_angle(kin, side, q_hi_deg, left_tris, right_tris)["gap_m"]
    if not (g_lo <= target_gap_m <= g_hi):
        raise ValueError(
            f"Target gap {target_gap_m * 1000:.2f} mm not bracketed by [{g_lo * 1000:.2f}, {g_hi * 1000:.2f}] mm."
        )
    lo, hi = q_lo_deg, q_hi_deg
    rec: dict[str, Any] | None = None
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        rec = _eval_autolife_gripper_at_angle(kin, side, mid, left_tris, right_tris)
        if abs(rec["gap_m"] - target_gap_m) <= tol_m:
            return rec
        if rec["gap_m"] < target_gap_m:
            lo = mid
        else:
            hi = mid
    assert rec is not None
    return rec


def compute_autolife_translation_offsets(
    urdf_path: Path | str = DEFAULT_AUTOLIFE_URDF_PATH,
    *,
    onboard_hashes: dict[str, str] | None = ONBOARD_310_SDK_SHA256,
    default_reference: str = "pad_bbox_center",
) -> dict[str, Any]:
    """从 ``robot_v2_2.urdf`` 与左右手指 STL 精确提取 AutoLife 310 的 ``t_{robot <- E*}``。"""
    if default_reference not in VALID_GRIPPER_REFS:
        raise ValueError(f"Unsupported default_reference: {default_reference!r}")

    up = Path(urdf_path)
    kin = load_urdf_kinematics(up)
    mesh_dir = up.parent.parent / "meshes/robot_v2_2"
    R_re = AUTOLIFE_R_ROBOT_FROM_E_STAR
    expected_hashes = onboard_hashes or {}

    sha_checks: dict[str, dict[str, Any]] = {}
    urdf_sha = _sha256_file(up)
    sha_checks["urdfs/robot_v2_2.urdf"] = {
        "local_sha256": urdf_sha,
        "matches_onboard_310": (urdf_sha == expected_hashes["urdfs/robot_v2_2.urdf"])
        if "urdfs/robot_v2_2.urdf" in expected_hashes
        else None,
    }

    arms_out: dict[str, Any] = {}
    for side in ("left", "right"):
        cap = side.capitalize()
        lf_file = mesh_dir / f"Link_{cap}_Gripper_Left_Finger.STL"
        rf_file = mesh_dir / f"Link_{cap}_Gripper_Right_Finger.STL"
        for fpath in (lf_file, rf_file):
            rel = f"meshes/robot_v2_2/{fpath.name}"
            h = _sha256_file(fpath)
            sha_checks[rel] = {
                "local_sha256": h,
                "matches_onboard_310": (h == expected_hashes[rel]) if rel in expected_hashes else None,
            }

        left_tris = read_binary_stl_triangles(lf_file)
        right_tris = read_binary_stl_triangles(rf_file)

        curve_gaps_mm = (0, 10, 20, 30, 40, 45, 50, 60, 75, 90)
        bisected = {
            g_mm: _bisect_gripper_angle_for_gap(kin, side, g_mm / 1000.0, left_tris, right_tris)
            for g_mm in curve_gaps_mm
        }
        closed, mid45, open90 = bisected[0], bisected[45], bisected[90]

        opening_curve = [
            {
                "gap_mm": float(g_mm),
                "q_deg": round(bisected[g_mm]["q_deg"], 4),
                "pad_bbox_x_mm": round(float(bisected[g_mm]["pad_bbox_center_canon_m"][0] * 1000.0), 3),
                "distal_tip_x_mm": round(float(bisected[g_mm]["distal_tip_canon_m"][0] * 1000.0), 3),
                "x_retraction_from_closed_mm": round(
                    float((bisected[g_mm]["pad_bbox_center_canon_m"][0] - closed["pad_bbox_center_canon_m"][0]) * 1000.0),
                    3,
                ),
                "lateral_y_canon_mm": round(float(bisected[g_mm]["pad_bbox_center_canon_m"][1] * 1000.0), 3),
            }
            for g_mm in curve_gaps_mm
        ]

        wrist_link = f"Link_{cap}_Wrist_Lower_to_Gripper"
        T_w_cam = kin.fk(f"Link_Camera_Gripper_{cap}", {}, base_link=wrist_link)
        cam_canon_m = R_re.T @ T_w_cam[:3, 3]

        refs = {
            "pad_bbox_center": {
                "t_robot_from_canonical_m": closed["pad_bbox_center_wrist_m"].tolist(),
                "t_in_canonical_dirs_m": closed["pad_bbox_center_canon_m"].tolist(),
                "setback_from_distal_tip_mm": round(
                    float((closed["distal_tip_canon_m"][0] - closed["pad_bbox_center_canon_m"][0]) * 1000.0), 3
                ),
            },
            "pad_area_centroid": {
                "t_robot_from_canonical_m": closed["pad_area_centroid_wrist_m"].tolist(),
                "t_in_canonical_dirs_m": closed["pad_area_centroid_canon_m"].tolist(),
                "setback_from_distal_tip_mm": round(
                    float((closed["distal_tip_canon_m"][0] - closed["pad_area_centroid_canon_m"][0]) * 1000.0), 3
                ),
            },
            "distal_tip": {
                "t_robot_from_canonical_m": closed["distal_tip_wrist_m"].tolist(),
                "t_in_canonical_dirs_m": closed["distal_tip_canon_m"].tolist(),
                "setback_from_distal_tip_mm": 0.0,
            },
        }
        chosen_wrist = np.asarray(refs[default_reference]["t_robot_from_canonical_m"], dtype=np.float64)
        chosen_canon = np.asarray(refs[default_reference]["t_in_canonical_dirs_m"], dtype=np.float64)
        lateral_err_90_mm = math.sqrt(2.0) * abs(float(chosen_canon[1])) * 1000.0
        full_lever_err_90_mm = math.sqrt(2.0) * math.hypot(float(chosen_canon[0]), float(chosen_canon[1])) * 1000.0

        arms_out[side] = {
            "wrist_link": wrist_link,
            "default_reference": default_reference,
            "t_robot_from_canonical_m": chosen_wrist.tolist(),
            "t_in_canonical_dirs_m": chosen_canon.tolist(),
            "references": refs,
            "contact_pad_geometry": {
                "length_x_mm": round(
                    float((closed["left_finger"]["pad_x_range_m"][1] - closed["left_finger"]["pad_x_range_m"][0]) * 1000.0),
                    3,
                ),
                "height_z_mm": round(
                    float((closed["left_finger"]["pad_z_range_m"][1] - closed["left_finger"]["pad_z_range_m"][0]) * 1000.0),
                    3,
                ),
                "area_per_finger_mm2": round(float(closed["left_finger"]["pad_area_mm2"]), 2),
                "triangles_per_finger": closed["left_finger"]["pad_triangle_count"],
            },
            "closed_state": {
                "q_deg": round(closed["q_deg"], 6),
                "q_rad": round(closed["q_rad"], 6),
                "residual_gap_mm": round(closed["gap_m"] * 1000.0, 4),
            },
            "open_90mm_state": {
                "q_deg": round(open90["q_deg"], 6),
                "q_rad": round(open90["q_rad"], 6),
                "gap_mm": round(open90["gap_m"] * 1000.0, 4),
                "x_retraction_vs_closed_mm": round(
                    float((open90["pad_bbox_center_canon_m"][0] - closed["pad_bbox_center_canon_m"][0]) * 1000.0), 3
                ),
            },
            "mid_45mm_x_retraction_vs_closed_mm": round(
                float((mid45["pad_bbox_center_canon_m"][0] - closed["pad_bbox_center_canon_m"][0]) * 1000.0), 3
            ),
            "opening_curve": opening_curve,
            "wrist_camera_origin_in_canonical_dirs_m": cam_canon_m.tolist(),
            "lever_arm_90deg_yaw_error_if_ignored_mm": {
                "ignore_entire_t": round(full_lever_err_90_mm, 2),
                "ignore_lateral_eccentricity_only": round(lateral_err_90_mm, 2),
            },
        }

    t_l = np.asarray(arms_out["left"]["t_robot_from_canonical_m"], dtype=np.float64)
    t_r = np.asarray(arms_out["right"]["t_robot_from_canonical_m"], dtype=np.float64)
    lr_diff_mm = float(np.linalg.norm(t_l - t_r) * 1000.0)
    all_onboard_matched = all(v["matches_onboard_310"] is True for v in sha_checks.values()) if expected_hashes else None

    return {
        "urdf_path": str(up),
        "default_reference": default_reference,
        "R_robot_from_canonical": R_re.tolist(),
        "left_right_diff_mm": round(lr_diff_mm, 4),
        "left_right_symmetric_within_0_5mm": lr_diff_mm < 0.5,
        "onboard_sha256_all_matched": all_onboard_matched,
        "sha256_checks": sha_checks,
        "arms": arms_out,
        "notes": [
            "t_{robot <- E*} 表示规范指尖原点 E* 在 ROS 2 上报连杆 Link_{Left,Right}_Wrist_Lower_to_Gripper 坐标系中的 3D 位置。",
            "左右臂存在恒定 -30.350 mm 侧向偏心（腕系 -Z = 规范系 -Y）；若忽略该偏心，绕指尖转 90° 会产生 42.92 mm 指尖甩偏。",
            "AutoLife 为四连杆平行夹爪：张开 0 -> 45 mm 前向仅回缩 3.27 mm，满开至 90 mm 时回缩 18.08 mm；侧向与竖直偏移恒定不变。",
        ],
    }


class AutolifeGripperKinematics:
    """AutoLife 310 4 连杆夹爪：电机指令 ``[0..360 deg]`` ↔ 物理间距 ``[90..0 mm]`` ↔ URDF 主关节角。"""

    def __init__(
        self,
        s22_offsets: Mapping[str, Any],
        *,
        gripper_mapper: Any | None = None,
    ) -> None:
        self._gripper_mapper = gripper_mapper
        self._curves: dict[ArmSide, tuple[np.ndarray, np.ndarray]] = {}
        for side in ("left", "right"):
            curve = s22_offsets["arms"][side]["opening_curve"]
            gaps_mm = np.array([_req_finite_float(pt["gap_mm"], "gap_mm") for pt in curve], dtype=np.float64)
            q_deg = np.array([_req_finite_float(pt["q_deg"], "q_deg") for pt in curve], dtype=np.float64)
            if len(gaps_mm) < 2 or not np.all(np.diff(gaps_mm) > 0.0) or not np.all(np.diff(q_deg) > 0.0):
                raise ValueError(f"AutoLife {side} opening_curve must be strictly increasing in gap_mm and q_deg.")
            self._curves[side] = (gaps_mm, q_deg)

    def _motor_deg_to_gap_cm(self, motor_deg: float) -> float:
        if self._gripper_mapper is not None:
            return float(self._gripper_mapper.motor_deg_to_gap_cm(motor_deg, clamp=False))
        return default_motor_deg_to_gap_cm(motor_deg, clamp=False)

    def _gripper_01_to_motor_deg(self, g_01: float) -> float:
        if self._gripper_mapper is not None:
            return float(self._gripper_mapper.gripper_01_to_motor_deg(g_01, clamp=False))
        return default_gripper_01_to_motor_deg(g_01, clamp=False)

    def motor_deg_to_urdf_master_deg(self, side: ArmSide, motor_deg: float) -> tuple[float, float]:
        valid_side = validate_side(side)
        m_val = _req_finite_float(motor_deg, "motor_deg")
        gap_cm = self._motor_deg_to_gap_cm(m_val)
        gaps_mm, q_deg = self._curves[valid_side]
        gap_mm = max(float(gaps_mm[0]), min(float(gaps_mm[-1]), gap_cm * 10.0))
        urdf_q_deg = float(np.interp(gap_mm, gaps_mm, q_deg))
        return urdf_q_deg, gap_cm

    def gripper_01_to_urdf_master_deg(self, side: ArmSide, gripper_01: float) -> tuple[float, float, float]:
        g_val = _req_finite_float(gripper_01, "gripper_01", min_val=0.0, max_val=1.0)
        motor_deg = self._gripper_01_to_motor_deg(g_val)
        urdf_q_deg, gap_cm = self.motor_deg_to_urdf_master_deg(side, motor_deg)
        return urdf_q_deg, motor_deg, gap_cm

    def verify_full_361_monotonicity(self, side: ArmSide) -> dict[str, Any]:
        """全量校验 0..360 deg 全部 361 个电机档位的物理间距与 URDF 主关节角严格单调递减。"""
        gaps: list[float] = []
        qs: list[float] = []
        for m_deg in range(361):
            u_q, gap_cm = self.motor_deg_to_urdf_master_deg(side, float(m_deg))
            gaps.append(gap_cm)
            qs.append(u_q)
        g_arr = np.asarray(gaps, dtype=np.float64)
        q_arr = np.asarray(qs, dtype=np.float64)
        strict_gap = bool(np.all(np.diff(g_arr) < 0.0))
        strict_q = bool(np.all(np.diff(q_arr) < 0.0))
        ok = strict_gap and strict_q and abs(gaps[0] - 9.0) < 1e-6 and abs(gaps[-1] - 0.0) < 1e-6
        return {
            "status": "PASS" if ok else "FAIL",
            "points_checked": 361,
            "strict_gap_decreasing": strict_gap,
            "strict_urdf_q_decreasing": strict_q,
            "open_motor_0deg": {"gap_cm": round(gaps[0], 3), "urdf_q_deg": round(qs[0], 4)},
            "closed_motor_360deg": {"gap_cm": round(gaps[-1], 3), "urdf_q_deg": round(qs[-1], 4)},
        }

    @staticmethod
    def expand_mimic_joints_rad(side: ArmSide, master_q_deg: float) -> dict[str, float]:
        cap = validate_side(side).capitalize()
        q_val = _req_finite_float(master_q_deg, "master_q_deg")
        master_rad = math.radians(q_val)
        return {f"Joint_{cap}_Gripper{sfx}": master_rad * mult for sfx, mult in AUTOLIFE_GRIPPER_MIMICS}


__all__ = [
    "AUTOLIFE_GRIPPER_MIMICS",
    "AutolifeGripperKinematics",
    "DEFAULT_AUTOLIFE_URDF_PATH",
    "DEFAULT_GRIPPER_CALIBRATION_KNOTS",
    "ONBOARD_310_SDK_SHA256",
    "compute_autolife_translation_offsets",
    "default_gripper_01_to_motor_deg",
    "default_motor_deg_to_gap_cm",
    "default_motor_deg_to_gripper_01",
]
