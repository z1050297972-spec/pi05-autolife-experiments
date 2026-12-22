"""Stage 2.2 零环底层：AutoLife 310 四连杆平行夹爪接触面几何、开度二分与刚体平移提取。

本模块仅依赖 ``common.paths``、``stage_2.canonical_frames`` 与 ``stage_2.urdf_kinematics``，
供 ``stage_2.translation``、``stage_2.translation_viz`` 与 ``stage_2.se3_viz`` 共享，
彻底消除可视化模块对门面模块的反向循环导入。
"""

from __future__ import annotations

import hashlib
import math
from pathlib import Path
from typing import Any

import numpy as np

from common.paths import URDF_PATH
from stage_2.canonical_frames import R_AUTOLIFE_FROM_CANONICAL
from stage_2.urdf_kinematics import UrdfKinematics, load_urdf_kinematics, read_binary_stl_triangles

# AutoLife 310 真机（10.1.244.50）机载 SDK 实测 SHA-256 摘要（2026-12-18 只读核对留存）
ONBOARD_310_SDK_SHA256: dict[str, str] = {
    "urdfs/robot_v2_2.urdf": "0a2c883e19aa1af25c04fa91b6f669a46640f181ceba631fa1b78d2fa138cae0",
    "meshes/robot_v2_2/Link_Left_Gripper_Left_Finger.STL": "aa7acd7ba602993674bbbcd3699dc3e9e291363cf6f7b9ac7690d592e3e8c644",
    "meshes/robot_v2_2/Link_Left_Gripper_Right_Finger.STL": "13e28d9bb3a25e5d1d53d201df588c2c8419c07e6b74ea841fa828c5a1b95029",
    "meshes/robot_v2_2/Link_Right_Gripper_Left_Finger.STL": "27ccc64cde0c23a249a7c6d053b8bab50ff9f3871d863713edc5226de8059bea",
    "meshes/robot_v2_2/Link_Right_Gripper_Right_Finger.STL": "f28cb7d6f18a14c69a2968111ce325e08734d6effd3ccebb378a0306647881a3",
}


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
    """在指定 Joint_{Side}_Gripper 角度下，精确计算双指内侧平面接触面几何。"""
    cap = side.capitalize()
    wrist_link = f"Link_{cap}_Wrist_Lower_to_Gripper"
    jname = f"Joint_{cap}_Gripper"
    R_re = R_AUTOLIFE_FROM_CANONICAL

    finger_data: dict[str, dict[str, Any]] = {}
    for fside, tris in (("left", left_tris), ("right", right_tris)):
        flink = f"Link_{cap}_Gripper_{fside.capitalize()}_Finger"
        T_wf = kin.fk(flink, {jname: float(q_deg)}, base_link=wrist_link)
        pts = tris.reshape(-1, 3)
        pts_w = (T_wf[:3, :3] @ pts.T).T + T_wf[:3, 3]
        # 投影到与 E* 平行的规范方向（原点仍在手腕接口系）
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
        bb_min = pad_verts.min(axis=0)
        bb_max = pad_verts.max(axis=0)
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

    fl = finger_data["left"]
    fr = finger_data["right"]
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
    """在单调区间内二分求解使两指内侧间距等于 target_gap_m 的精确关节角。"""
    g_lo = _eval_autolife_gripper_at_angle(kin, side, q_lo_deg, left_tris, right_tris)["gap_m"]
    g_hi = _eval_autolife_gripper_at_angle(kin, side, q_hi_deg, left_tris, right_tris)["gap_m"]
    if not (g_lo <= target_gap_m <= g_hi):
        raise ValueError(
            f"Target gap {target_gap_m*1000:.2f} mm not bracketed by [{g_lo*1000:.2f}, {g_hi*1000:.2f}] mm."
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
    urdf_path: Path = URDF_PATH,
    *,
    onboard_hashes: dict[str, str] | None = ONBOARD_310_SDK_SHA256,
    default_reference: str = "pad_bbox_center",
) -> dict[str, Any]:
    """从 robot_v2_2.urdf 与左右手指 STL 精确提取 AutoLife 310 的 t_{robot <- E*}。

    default_reference 可选:
      - 'pad_bbox_center'   : 闭合内侧接触面几何中点（距最前端后退 12.500 mm，推荐默认）
      - 'pad_area_centroid' : 闭合梯形接触面面积质心（距最前端后退 14.617 mm）
      - 'distal_tip'        : 闭合指尖最前端捏合边缘（最便于实物定点接触标定）
    """
    if default_reference not in ("pad_bbox_center", "pad_area_centroid", "distal_tip"):
        raise ValueError(f"Unsupported default_reference: {default_reference!r}")

    urdf_path = Path(urdf_path)
    kin = load_urdf_kinematics(urdf_path)
    mesh_dir = urdf_path.parent.parent / "meshes/robot_v2_2"
    R_re = R_AUTOLIFE_FROM_CANONICAL

    expected_hashes = onboard_hashes or {}

    sha_checks: dict[str, dict[str, Any]] = {}
    urdf_sha = _sha256_file(urdf_path)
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

        # 单次二分求解 0 -> 90 mm 全部 10 个开度档位，并直接复用 0 / 45 / 90 mm 结果
        curve_gaps_mm = (0, 10, 20, 30, 40, 45, 50, 60, 75, 90)
        bisected = {
            g_mm: _bisect_gripper_angle_for_gap(kin, side, g_mm / 1000.0, left_tris, right_tris)
            for g_mm in curve_gaps_mm
        }
        closed = bisected[0]
        mid45 = bisected[45]
        open90 = bisected[90]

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

        # 核对腕部相机相对闭合接触面中点的位置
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

        # 量化忽略侧向偏心（-30.35 mm）或整段杠杆臂在「绕指尖 Z 轴转 90°」时的甩偏误差
        # 绕指尖转 90° 时，若误差向量为 e，目标指尖位置误差为 ||(I - R_z(90°)) e_xy|| = sqrt(2) * ||e_xy||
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
        "urdf_path": str(urdf_path),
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


__all__ = [
    "ONBOARD_310_SDK_SHA256",
    "compute_autolife_translation_offsets",
]
