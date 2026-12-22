#!/usr/bin/env python3
"""Stage 2.2：末端刚体参考点平移差距高精度标定（t_{robot <- E*} 与 t_{pika <- E*}）。

核心范围（严格承接 Stage 2.1 旋转结论，仅求解刚体平移向量 t，完整 SE(3) 相似变换留给 Stage 2.3）：
1. AutoLife 310 端（t_{robot <- E*}）：
   - 直接从机载同源（SHA-256 已验）的 robot_v2_2.urdf + 左右手指二进制 STL 网格精算；
   - 通过完整 <mimic> 四连杆正运动学二分求得严格闭合角 q_closed（gap = 0.000 mm）与满开角 q_open（90 mm）；
   - 提取两指内侧平面接触面三角形（463.29 mm²/指），同步输出：
     * pad_bbox_center（推荐默认 E*：指尖接触面中点，距最前端后退 12.500 mm）
     * pad_area_centroid（梯形接触面面积质心，距最前端后退 14.617 mm）
     * distal_tip（闭合指尖最前端捏合边缘，便于物理定点接触标定）
   - 精确量化 AutoLife 四连杆张开 0 -> 45 -> 90 mm 的前向回缩曲线，以及 -30.350 mm 侧向偏心。
2. 松灵 Pika 端（t_{pika <- E*}）：
   - 二进制实证 three_locator_node 已内置 M_rot(0, +70°, 180°) @ M_trans(+0.172, 0, -0.076) m；
   - 提供 < 1 mm 物理精度 3D 定点旋转标定（Pivot Calibration）求解器：
     3-frame 确定性 RANSAC 抗跳变初值 + 精确 3x3 Schur 补加权 Huber IRLS + 三轴激励特征值检验
     + 前后时序滑移检验 + 标定前后球面半径收敛对比。
3. 3D 可视化验收：
   - 输出 stage_2_2_verify.rrd：AutoLife S2 URDF 夹爪 0 -> 90 -> 0 mm 四连杆开合动画、
     手腕原点 -> E* 刚体杠杆臂 3D 矢量与 -30.35 mm 侧偏展示、以及 Pika 定点旋转收敛演示。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import struct
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
if __package__ in (None, ""):  # 以脚本直接运行时，将实验根目录加入导入路径
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from common.paths import URDF_PATH, artifacts_dir

ARTIFACTS_DIR = artifacts_dir("stage_2")

STAGE_2_DIR = Path(__file__).resolve().parent

from stage_2 import orientation as s21

DEFAULT_URDF = URDF_PATH
DEFAULT_THREE_LOCATOR_BIN = Path("/home/shawn/pika_ros/install/pika_locator/lib/pika_locator/three_locator_node")

# AutoLife 310 真机（10.1.244.50）机载 SDK 实测 SHA-256 摘要（2026-12-18 只读核对留存）
ONBOARD_310_SDK_SHA256: dict[str, str] = {
    "urdfs/robot_v2_2.urdf": "0a2c883e19aa1af25c04fa91b6f669a46640f181ceba631fa1b78d2fa138cae0",
    "meshes/robot_v2_2/Link_Left_Gripper_Left_Finger.STL": "aa7acd7ba602993674bbbcd3699dc3e9e291363cf6f7b9ac7690d592e3e8c644",
    "meshes/robot_v2_2/Link_Left_Gripper_Right_Finger.STL": "13e28d9bb3a25e5d1d53d201df588c2c8419c07e6b74ea841fa828c5a1b95029",
    "meshes/robot_v2_2/Link_Right_Gripper_Left_Finger.STL": "27ccc64cde0c23a249a7c6d053b8bab50ff9f3871d863713edc5226de8059bea",
    "meshes/robot_v2_2/Link_Right_Gripper_Right_Finger.STL": "f28cb7d6f18a14c69a2968111ce325e08734d6effd3ccebb378a0306647881a3",
}

# 推荐默认 E* 距指尖最前端（distal_tip）沿 -X_E* 后退量（精确匹配 AutoLife 25.00 mm 接触面几何中点）
DEFAULT_PAD_CENTER_SETBACK_M = 0.0125
REFERENCE_SETBACK_M: dict[str, float] = {
    "distal_tip": 0.0,
    "pad_bbox_center": DEFAULT_PAD_CENTER_SETBACK_M,
    "pad_area_centroid": 0.014617,
}

# 松灵 Pika 驱动 three_locator_node 内部写死的标称变换常量
PIKA_DRIVER_ROT_RPY_DEG = (0.0, 70.0, 180.0)
PIKA_DRIVER_TRANS_M = np.array([0.172, 0.0, -0.076], dtype=np.float64)
PIKA_DRIVER_TRANS_M.setflags(write=False)


# ---------------------------------------------------------------------------
# 二进制 STL 三角形网格读取与 SHA-256 校验
# ---------------------------------------------------------------------------


def read_binary_stl_triangles(stl_path: Path) -> np.ndarray:
    """读取二进制 STL 的全部三角形顶点，返回 shape=(N_tri, 3, 3) float64（米）。"""
    raw = Path(stl_path).read_bytes()
    if len(raw) < 84:
        raise ValueError(f"STL file too small ({len(raw)} bytes): {stl_path}")
    tri_count = struct.unpack_from("<I", raw, 80)[0]
    expected_bytes = 84 + tri_count * 50
    if len(raw) != expected_bytes:
        raise ValueError(
            f"Unsupported or corrupt binary STL {stl_path}: expected {expected_bytes} bytes, got {len(raw)}."
        )
    if tri_count == 0:
        raise ValueError(f"STL contains zero triangles: {stl_path}")
    # 二进制 STL 每条记录 50 字节：3 float normal + 9 float vertices + 2 byte attr
    rec_dtype = np.dtype([("normal", "<3f4"), ("verts", "<9f4"), ("attr", "<u2")])
    records = np.frombuffer(raw, dtype=rec_dtype, offset=84, count=tri_count)
    tris = records["verts"].reshape(tri_count, 3, 3).astype(np.float64)
    if not np.all(np.isfinite(tris)):
        raise ValueError(f"Non-finite vertex coordinates in STL: {stl_path}")
    return tris


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


# ---------------------------------------------------------------------------
# Part A: AutoLife 310 高精度刚体平移提取（< 0.1 mm，URDF + STL）
# ---------------------------------------------------------------------------


def _eval_autolife_gripper_at_angle(
    kin: s21.UrdfKinematics,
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
    R_re = s21.R_AUTOLIFE_FROM_CANONICAL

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
    kin: s21.UrdfKinematics,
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
    urdf_path: Path = DEFAULT_URDF,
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
    kin = s21.load_urdf_kinematics(urdf_path)
    mesh_dir = urdf_path.parent.parent / "meshes/robot_v2_2"
    R_re = s21.R_AUTOLIFE_FROM_CANONICAL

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


# ---------------------------------------------------------------------------
# Part B: 松灵 Pika 驱动二进制偏移核验 + < 1 mm 3D 定点旋转标定（Pivot Calibration）
# ---------------------------------------------------------------------------


def _verify_publish_pose_mul_order(disasm: str) -> bool:
    """校验 publish_pose 反汇编确实先以 0x400(M_rot) 为右操作数执行首乘，再以 0x480(M_trans) 执行次乘。"""
    m_rot = re.search(r"lea\s+0x400\(%r\w+\),(%r\w+)", disasm)
    m_tr = re.search(r"lea\s+0x480\(%r\w+\),(%r\w+)", disasm)
    mul_calls = [m.start() for m in re.finditer(r"::operator\*<", disasm)]
    if m_rot is None or m_tr is None or len(mul_calls) < 2:
        return False
    reg_rot, reg_tr = m_rot.group(1), m_tr.group(1)
    if reg_rot == reg_tr:
        return False
    first_slice = disasm[m_rot.end() : mul_calls[0]]
    second_slice = disasm[mul_calls[0] : mul_calls[1]]
    rot_used_first = bool(re.search(rf"mov\s+{re.escape(reg_rot)},%(?:rsi|rdx)\b", first_slice))
    tr_used_first = bool(re.search(rf"mov\s+{re.escape(reg_tr)},%(?:rsi|rdx)\b", first_slice))
    tr_used_second = bool(re.search(rf"mov\s+{re.escape(reg_tr)},%(?:rsi|rdx)\b", second_slice))
    rot_used_second = bool(re.search(rf"mov\s+{re.escape(reg_rot)},%(?:rsi|rdx)\b", second_slice))
    return rot_used_first and not tr_used_first and tr_used_second and not rot_used_second


def inspect_pika_driver_offset(binary_path: Path = DEFAULT_THREE_LOCATOR_BIN) -> dict[str, Any]:
    """检查 three_locator_node 二进制 .rodata 常量，验证驱动已内置 (+0.172, 0, -0.076) m 与 (0, +70°, 180°)。"""
    binary_path = Path(binary_path)
    out: dict[str, Any] = {
        "binary_path": str(binary_path),
        "binary_exists": binary_path.is_file(),
        "expected_rot_rpy_deg": list(PIKA_DRIVER_ROT_RPY_DEG),
        "expected_trans_m": PIKA_DRIVER_TRANS_M.tolist(),
        "multiplication_order": "T_pub = T_tracker_optical @ M_rot(0, +70deg, 180deg) @ M_trans(+0.172, 0, -0.076)",
        "constants_verified_in_binary": False,
        "pika_linear_rail_x_retraction_mm": 0.0,
    }
    if not binary_path.is_file():
        return out

    raw = binary_path.read_bytes()
    targets = {
        "pitch_70deg_rad": math.radians(70.0),
        "yaw_180deg_rad": math.pi,
        "trans_x_m": 0.172,
        "trans_z_m": -0.076,
    }
    found: dict[str, bool] = {}
    for name, val in targets.items():
        packed = struct.pack("<d", val)
        found[name] = packed in raw
    out["binary_sha256"] = hashlib.sha256(raw).hexdigest()
    out["constant_presence"] = found
    out["constants_verified_in_binary"] = all(found.values())

    # 用 objdump 验证构造函数写入 0x400(M_rot) 与 0x480(M_trans)，且 publish_pose 依次右乘 M_rot、M_trans
    try:
        res_ctor = subprocess.run(
            ["objdump", "-d", "-C", "--start-address=0x13c30", "--stop-address=0x13d00", str(binary_path)],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        res_pub = subprocess.run(
            ["objdump", "-d", "-C", "--start-address=0x16e50", "--stop-address=0x16ec0", str(binary_path)],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        out["constructor_xyzrpy2mat_calls"] = res_ctor.stdout.count("ThreeLocator::xyzrpy2Mat")
        out["multiplication_order_verified_in_binary"] = _verify_publish_pose_mul_order(res_pub.stdout)
    except OSError:
        out["constructor_xyzrpy2mat_calls"] = None
        out["multiplication_order_verified_in_binary"] = False
    return out


def _weighted_pivot_solve(
    positions: np.ndarray,
    rotations: np.ndarray,
    weights: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """用精确 3x3 Schur 补正规方程求解加权定点旋转问题 min_{t, c} sum w_i ||p_i + R_i t - c||^2。

    返回 (t_local, p_pivot_world, H_norm, eigvals_desc)。
    """
    w_sum = float(weights.sum())
    if w_sum <= 0.0 or not math.isfinite(w_sum):
        raise ValueError("Total pivot calibration weight must be finite and positive.")
    wn = weights / w_sum  # sum(wn) == 1
    p_bar = np.einsum("i,ij->j", wn, positions)
    R_bar = np.einsum("i,ijk->jk", wn, rotations)
    dR = rotations - R_bar[None, :, :]
    dp = positions - p_bar[None, :]

    # H_norm = sum wn_i * dR_i^T dR_i（3x3 对称半正定，尺度与样本数无关）
    H_norm = np.einsum("i,ija,ijb->ab", wn, dR, dR)
    H_norm = 0.5 * (H_norm + H_norm.T)
    g_norm = -np.einsum("i,ija,ij->a", wn, dR, dp)

    eigvals = np.linalg.eigvalsh(H_norm)[::-1]
    eigvals = np.maximum(eigvals, 0.0)
    if eigvals[2] <= 1e-12:
        # 退化场景：返回最小范数解供诊断，由调用方按 min_excitation_eig 判定 FAIL
        t_local, *_ = np.linalg.lstsq(H_norm, g_norm, rcond=None)
    else:
        t_local = np.linalg.solve(H_norm, g_norm)
    p_pivot = p_bar + R_bar @ t_local
    return t_local, p_pivot, H_norm, eigvals


def _ransac_pivot_seed(
    positions: np.ndarray,
    rotations: np.ndarray,
    *,
    inlier_thresh_m: float = 0.010,
    max_trials: int = 240,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """3 帧确定性 RANSAC 求抗跳变初值（可抵抗高达 ~40% 突发定位跳变）。"""
    n = len(positions)
    # 先抽取姿态有区分度的候选下标，避免开头长时间静止浪费采样
    cand_idx = [0]
    last_R = rotations[0]
    for i in range(1, n):
        # 用 Frobenius 距离快速近似旋转差：||R_i - R_last||_F >= 0.05 约等于 2°
        if float(np.linalg.norm(rotations[i] - last_R)) >= 0.05:
            cand_idx.append(i)
            last_R = rotations[i]
    if len(cand_idx) < 6:
        cand_idx = list(range(n))
    if len(cand_idx) > 400:
        step = max(1, len(cand_idx) // 400)
        cand_idx = cand_idx[::step]
    cand = np.asarray(cand_idx, dtype=np.int64)

    # 用于快速评分的子集（最多 600 帧，均匀抽取）
    eval_stride = max(1, n // 600)
    pos_eval = positions[::eval_stride]
    rot_eval = rotations[::eval_stride]

    rng = np.random.default_rng(seed)
    best_score = (-1, float("inf"))
    best_t, best_c, _, _ = _weighted_pivot_solve(positions, rotations, np.ones(n, dtype=np.float64))

    m = len(cand)
    if m < 3:
        return best_t, best_c

    w3 = np.ones(3, dtype=np.float64)
    for _ in range(max_trials):
        tri = cand[rng.choice(m, size=3, replace=False)]
        t_try, c_try, _, eigs = _weighted_pivot_solve(positions[tri], rotations[tri], w3)
        if eigs[2] < 1e-3:
            continue
        preds = pos_eval + np.einsum("nij,j->ni", rot_eval, t_try)
        errs = np.linalg.norm(preds - c_try[None, :], axis=1)
        inl = errs <= inlier_thresh_m
        cnt = int(inl.sum())
        if cnt < 3:
            continue
        med_err = float(np.median(errs[inl]))
        score = (cnt, -med_err)
        if score > best_score:
            best_score = score
            best_t, best_c = t_try, c_try
    return best_t, best_c


def solve_pivot_calibration(
    positions: np.ndarray,
    rotations: np.ndarray,
    *,
    timestamps: np.ndarray | None = None,
    pivot_point_name: str = "distal_tip",
    tip_to_canonical_setback_m: float = DEFAULT_PAD_CENTER_SETBACK_M,
    R_pika_from_canonical: np.ndarray | None = None,
    min_frames: int = 20,
    min_excitation_eig: float = 0.015,
    max_pass_rms_mm: float = 1.5,
    max_warn_rms_mm: float = 3.0,
    max_pass_p90_mm: float = 2.5,
    max_pass_slip_mm: float = 1.5,
    max_warn_slip_mm: float = 2.5,
    min_pass_inlier_ratio: float = 0.85,
    min_warn_inlier_ratio: float = 0.70,
) -> dict[str, Any]:
    """高精度 3D 定点旋转标定（Pivot Calibration）。

    求解刚体方程 p_i + R_i @ t_{pika <- pivot} = p_pivot^W：
    1. 确定性 3-frame RANSAC 获取抗突发跳变初值 + 硬门控剔除离群跳变帧；
    2. 在内点上执行精确 3x3 Schur 补加权 Huber IRLS，求得全局一致解；
    3. 检验三轴旋转激励特征值（防止单轴退化）、前后半程定点滑移、拆半稳定性与标定前后球面收敛倍数；
    4. 按显式 setback 将实测 pivot 点（如 distal_tip）换算至统一规范 TCP E*（如 pad_bbox_center）。
    """
    pos = np.asarray(positions, dtype=np.float64)
    rot = np.asarray(rotations, dtype=np.float64)
    if pos.ndim != 2 or pos.shape[1] != 3:
        raise ValueError(f"Expected positions shape (N, 3), got {pos.shape}.")
    if rot.ndim != 3 or rot.shape[1:] != (3, 3) or len(rot) != len(pos):
        raise ValueError(f"Expected rotations shape (N, 3, 3) matching positions, got {rot.shape}.")
    n = len(pos)
    if n < min_frames:
        raise ValueError(f"Need at least {min_frames} poses for pivot calibration, got {n}.")
    if not (np.all(np.isfinite(pos)) and np.all(np.isfinite(rot))):
        raise ValueError("Positions and rotations must contain only finite numbers.")
    if not math.isfinite(tip_to_canonical_setback_m):
        raise ValueError("tip_to_canonical_setback_m must be finite.")

    # 向量化快速检验全部旋转矩阵属于 SO(3)
    rtr = np.einsum("nji,njk->nik", rot, rot)
    ortho_err = float(np.max(np.abs(rtr - np.eye(3)[None, :, :])))
    dets = np.linalg.det(rot)
    if ortho_err > 1e-3 or float(np.min(dets)) < 0.99 or float(np.max(dets)) > 1.01:
        raise ValueError(
            f"Input rotations are not valid SO(3) matrices (max ortho_err={ortho_err:.3e}, det range=[{dets.min():.4f}, {dets.max():.4f}])."
        )

    if timestamps is not None:
        ts = np.asarray(timestamps, dtype=np.float64)
        if ts.shape != (n,) or not np.all(np.isfinite(ts)):
            raise ValueError("timestamps must be a finite 1D array of length N.")
        if np.any(np.diff(ts) < 0.0):
            raise ValueError("timestamps must be monotonically non-decreasing.")
        duration_s: float | None = float(ts[-1] - ts[0])
    else:
        duration_s = None

    R_pe = s21.R_PIKA_FROM_CANONICAL if R_pika_from_canonical is None else s21.validate_rotation_matrix(R_pika_from_canonical)

    # Step 1: RANSAC 初值 + 离群硬门控（剔除 Lighthouse 瞬时大跳变）
    t_seed, c_seed = _ransac_pivot_seed(pos, rot)
    seed_errs = np.linalg.norm(pos + np.einsum("nij,j->ni", rot, t_seed) - c_seed[None, :], axis=1)
    seed_mad = float(1.4826 * np.median(seed_errs))
    hard_gate_m = max(6.0 * seed_mad, 0.015)
    inlier_mask = seed_errs <= hard_gate_m
    if int(inlier_mask.sum()) < max(min_frames // 2, 6):
        # 若全部帧均散乱（例如根本没做定点旋转），退回全帧以便诚实暴露大残差并判 FAIL
        inlier_mask = np.ones(n, dtype=bool)

    pos_in = pos[inlier_mask]
    rot_in = rot[inlier_mask]
    m_in = len(pos_in)

    # Step 2: 在内点上执行精确 3x3 Schur 补加权 Huber IRLS
    w = np.ones(m_in, dtype=np.float64)
    t_hat, c_hat, H_norm, eigvals = _weighted_pivot_solve(pos_in, rot_in, w)
    for _ in range(25):
        preds = pos_in + np.einsum("nij,j->ni", rot_in, t_hat)
        r = np.linalg.norm(preds - c_hat[None, :], axis=1)
        mad = float(1.4826 * np.median(r))
        delta = max(2.0 * mad, 0.001)  # 至少 1 mm Huber 拐点，避免零噪数据时除零
        w_new = np.where(r <= delta, 1.0, delta / np.maximum(r, 1e-12))
        t_next, c_next, H_norm, eigvals = _weighted_pivot_solve(pos_in, rot_in, w_new)
        step = float(np.linalg.norm(t_next - t_hat))
        t_hat, c_hat, w = t_next, c_next, w_new
        if step < 1e-9:
            break

    # Step 3: 残差统计与标定前（t=0）球面散度对比
    all_pivot_pts = pos + np.einsum("nij,j->ni", rot, t_hat)
    inlier_pts = all_pivot_pts[inlier_mask]
    inlier_errs_m = np.linalg.norm(inlier_pts - c_hat[None, :], axis=1)
    all_errs_m = np.linalg.norm(all_pivot_pts - c_hat[None, :], axis=1)

    rms_mm = float(math.sqrt(float(np.mean(inlier_errs_m**2))) * 1000.0)
    median_mm = float(np.median(inlier_errs_m) * 1000.0)
    p90_mm = float(np.percentile(inlier_errs_m, 90) * 1000.0)
    max_inlier_mm = float(np.max(inlier_errs_m) * 1000.0)
    inlier_ratio = float(m_in / n)

    raw_center = np.mean(pos_in, axis=0)
    raw_errs_m = np.linalg.norm(pos_in - raw_center[None, :], axis=1)
    raw_rms_mm = float(math.sqrt(float(np.mean(raw_errs_m**2))) * 1000.0)
    raw_p90_mm = float(np.percentile(raw_errs_m, 90) * 1000.0)

    # Step 4: 三轴可观测性、条件数与保守不确定度估计
    observable_3axis = bool(eigvals[2] >= min_excitation_eig)
    cond_number = float(math.sqrt(eigvals[0] / eigvals[2])) if eigvals[2] > 1e-12 else float("inf")

    # 3D 旋转覆盖范围（相对首帧与均值方向的最大角）
    rel_ang_deg = np.array(
        [s21._geodesic_angle_deg_unchecked(rot_in[0], rot_in[i]) for i in range(0, m_in, max(1, m_in // 200))],
        dtype=np.float64,
    )
    max_rot_span_deg = float(np.max(rel_ang_deg)) if len(rel_ang_deg) else 0.0

    # 多窗口时序滑移检测（每窗至少 4 帧、最多 6 窗：20 帧取 5 窗、>=24 帧取 6 窗，兼顾抗噪与拦截往返滑移）
    n_windows = min(6, max(2, m_in // 4))
    win_bounds = np.linspace(0, m_in, n_windows + 1, dtype=int)
    win_centers = np.array(
        [np.median(inlier_pts[win_bounds[k] : win_bounds[k + 1]], axis=0) for k in range(n_windows)],
        dtype=np.float64,
    )
    pair_dists = np.linalg.norm(win_centers[:, None, :] - win_centers[None, :, :], axis=-1)
    pivot_slip_mm = float(np.max(pair_dists) * 1000.0)

    # 偶/奇交错拆半稳定度（检验拟合对采样扰动的敏感度）
    t_even, _, _, e_even = _weighted_pivot_solve(pos_in[0::2], rot_in[0::2], w[0::2])
    t_odd, _, _, e_odd = _weighted_pivot_solve(pos_in[1::2], rot_in[1::2], w[1::2])
    split_even_odd_mm = (
        float(np.linalg.norm(t_even - t_odd) * 1000.0)
        if (e_even[2] >= 1e-6 and e_odd[2] >= 1e-6)
        else None
    )

    # 保守单轴几何敏感度（~ 1 个独立观测周期尺度的误差放大系数：rms * sqrt(diag(H_norm^-1))）
    if eigvals[2] > 1e-12:
        H_inv = np.linalg.inv(H_norm)
        per_axis_sensitivity_mm = (np.sqrt(np.maximum(np.diag(H_inv), 0.0)) * rms_mm).tolist()
    else:
        per_axis_sensitivity_mm = [float("inf"), float("inf"), float("inf")]

    # Step 5: 换算至统一规范 TCP E*（若实测碰触点为 distal_tip，则沿 -X_E* 后退 setback）
    shift_canon = np.array([-tip_to_canonical_setback_m, 0.0, 0.0], dtype=np.float64)
    t_pika_canonical = t_hat + R_pe @ shift_canon
    t_total_from_tracker = PIKA_DRIVER_TRANS_M + t_pika_canonical

    # Step 6: 明确的分级判定（PASS / WARN / FAIL）
    reasons: list[str] = []
    if not observable_3axis:
        reasons.append(f"旋转激励不足以唯一约束三轴（λ_min={eigvals[2]:.4f} < {min_excitation_eig}，请至少绕两个正交轴各摆动 ±20° 以上）")
    if inlier_ratio < min_warn_inlier_ratio:
        reasons.append(f"有效内点占比过低（{inlier_ratio*100:.1f}% < {min_warn_inlier_ratio*100:.0f}%）")
    if rms_mm > max_warn_rms_mm:
        reasons.append(f"定点 3D RMS 残差超限（{rms_mm:.2f} mm > {max_warn_rms_mm:.1f} mm）")
    if pivot_slip_mm > max_warn_slip_mm:
        reasons.append(f"前后半程定点发生明显滑移（{pivot_slip_mm:.2f} mm > {max_warn_slip_mm:.1f} mm）")

    if reasons:
        status = "FAIL"
    elif (
        rms_mm <= max_pass_rms_mm
        and p90_mm <= max_pass_p90_mm
        and pivot_slip_mm <= max_pass_slip_mm
        and inlier_ratio >= min_pass_inlier_ratio
    ):
        status = "PASS"
    else:
        status = "WARN"
        if rms_mm > max_pass_rms_mm:
            reasons.append(f"RMS 残差 {rms_mm:.2f} mm 介于 {max_pass_rms_mm:.1f}~{max_warn_rms_mm:.1f} mm")
        if p90_mm > max_pass_p90_mm:
            reasons.append(f"P90 残差 {p90_mm:.2f} mm > {max_pass_p90_mm:.1f} mm")
        if pivot_slip_mm > max_pass_slip_mm:
            reasons.append(f"前后滑移 {pivot_slip_mm:.2f} mm 介于 {max_pass_slip_mm:.1f}~{max_warn_slip_mm:.1f} mm")
        if inlier_ratio < min_pass_inlier_ratio:
            reasons.append(f"内点占比 {inlier_ratio*100:.1f}% < {min_pass_inlier_ratio*100:.0f}%")

    return {
        "status": status,
        "reasons": reasons,
        "pivot_point_name": pivot_point_name,
        "tip_to_canonical_setback_m": float(tip_to_canonical_setback_m),
        "t_pika_from_pivot_point_m": t_hat.tolist(),
        "t_pika_from_canonical_m": t_pika_canonical.tolist(),
        "t_tracker_total_to_canonical_m": t_total_from_tracker.tolist(),
        "p_pivot_world_m": c_hat.tolist(),
        "frames_total": int(n),
        "frames_inlier": int(m_in),
        "inlier_ratio": round(inlier_ratio, 4),
        "duration_s": None if duration_s is None else round(duration_s, 3),
        "observable_3axis": observable_3axis,
        "excitation_eigvals": [round(float(v), 6) for v in eigvals],
        "condition_number": None if not math.isfinite(cond_number) else round(cond_number, 3),
        "max_rot_span_deg": round(max_rot_span_deg, 2),
        "residuals_mm": {
            "rms": round(rms_mm, 4),
            "median": round(median_mm, 4),
            "p90": round(p90_mm, 4),
            "max_inlier": round(max_inlier_mm, 4),
            "all_frames_p95": round(float(np.percentile(all_errs_m, 95) * 1000.0), 4),
        },
        "raw_driver_origin_scatter_mm": {
            "rms": round(raw_rms_mm, 4),
            "p90": round(raw_p90_mm, 4),
            "reduction_factor": round(raw_rms_mm / max(rms_mm, 1e-6), 2),
        },
        "stability_mm": {
            "chronological_pivot_slip": round(pivot_slip_mm, 4),
            "slip_window_count": int(n_windows),
            "even_odd_split_diff": None if split_even_odd_mm is None else round(split_even_odd_mm, 4),
            "single_sample_axis_sensitivity": [
                None if not math.isfinite(v) else round(float(v), 4) for v in per_axis_sensitivity_mm
            ],
        },
    }


def load_pika_pose_dir(pose_dir: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """读取松灵 Pika 采集目录 localization/pose/pika_{l,r} 下的全部 JSON 位姿帧（严格拒绝布尔与非有限数）。"""
    pose_dir = Path(pose_dir)
    if not pose_dir.is_dir():
        raise FileNotFoundError(f"Pose directory not found: {pose_dir}")
    files = sorted(pose_dir.glob("[0-9]*.json"), key=lambda p: float(p.stem))
    if not files:
        raise ValueError(f"No timestamped pose JSON files found in {pose_dir}")
    ts_list: list[float] = []
    pos_list: list[np.ndarray] = []
    rot_list: list[np.ndarray] = []
    for p in files:
        d = json.loads(p.read_text(encoding="utf-8"))
        if not isinstance(d, dict):
            raise ValueError(f"Pose JSON is not an object: {p}")
        vals = _parse_numeric_vector([d.get(k) for k in ("x", "y", "z", "roll", "pitch", "yaw")], 6, str(p))
        pos = vals[:3]
        R = s21.rpy_to_rotmat(float(vals[3]), float(vals[4]), float(vals[5]))
        ts_list.append(float(p.stem))
        pos_list.append(pos)
        rot_list.append(R)
    return (
        np.asarray(ts_list, dtype=np.float64),
        np.asarray(pos_list, dtype=np.float64),
        np.asarray(rot_list, dtype=np.float64),
    )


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


def load_pivot_capture_with_metadata(
    json_path: Path,
    *,
    expected_side: str | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    """读取 stage_2/pivot_calibration.py 保存的离线捕捉 JSON（严格校验布尔/非有限值与 side/pivot_point 元数据）。"""
    data = json.loads(Path(json_path).read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not isinstance(data.get("poses"), list) or not data["poses"]:
        raise ValueError(f"Expected JSON object with non-empty 'poses' list: {json_path}")

    meta_side = data.get("side")
    if meta_side is not None:
        if meta_side not in ("left", "right"):
            raise ValueError(f"Invalid 'side' metadata in {json_path}: {meta_side!r}.")
        if expected_side is not None and meta_side != expected_side:
            raise ValueError(
                f"Capture file {json_path} belongs to side={meta_side!r}, conflicts with requested side={expected_side!r}."
            )

    meta_pivot_point = data.get("pivot_point")
    if meta_pivot_point is not None and meta_pivot_point not in REFERENCE_SETBACK_M:
        raise ValueError(f"Invalid 'pivot_point' metadata in {json_path}: {meta_pivot_point!r}.")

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
            R = s21.quat_xyzw_to_rotmat(q)
        elif "rpy_rad" in item:
            r, p, y = _parse_numeric_vector(item["rpy_rad"], 3, f"poses[{i}].rpy_rad")
            R = s21.rpy_to_rotmat(float(r), float(p), float(y))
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


def load_pivot_capture_json(json_path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """读取离线定点旋转捕捉 JSON，返回 (timestamps, positions, rotations)。"""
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
    """构造带真实噪声与 5% 定位跳变的 3D 定点旋转仿真基准，用于验证求解精度并驱动 Rerun 3D 展示。"""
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
        R_clean = s21.rpy_to_rotmat(roll, pitch, yaw)
        p_clean = p_pivot_true - R_clean @ t_true
        # 加轻微测量噪声
        noise_axis = rng.normal(size=3)
        noise_ang = math.radians(float(rng.normal(0.0, rot_noise_std_deg)))
        R_meas = s21.axis_angle_to_rotmat(noise_axis, noise_ang) @ R_clean
        p_meas = p_clean + rng.normal(0.0, pos_noise_std_m, size=3)
        rotations[i] = R_meas
        positions[i] = p_meas

    # 注入突发 Lighthouse 跳变（5% 帧瞬移 60~120 mm）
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


# ---------------------------------------------------------------------------
# Part C: Rerun 3D 可视化验证台（AutoLife 夹爪四连杆开合 + 刚体杠杆臂 + Pivot 收敛演示）
# ---------------------------------------------------------------------------


def _log_axes_3d(
    rec: Any,
    entity_path: str,
    origin: np.ndarray,
    R: np.ndarray,
    *,
    length: float = 0.055,
    radius: float = 0.0025,
    dimmed: bool = False,
) -> None:
    import rerun as rr

    colors = (
        [[180, 90, 90], [90, 170, 90], [90, 120, 190]]
        if dimmed
        else [[255, 50, 50], [40, 230, 80], [50, 140, 255]]
    )
    rec.log(
        entity_path,
        rr.Arrows3D(
            origins=np.repeat(origin[None, :], 3, axis=0).astype(np.float32),
            vectors=(R.T * length).astype(np.float32),
            colors=np.asarray(colors, dtype=np.uint8),
            radii=np.full(3, radius, dtype=np.float32),
        ),
    )


def generate_stage_2_2_rerun(
    out_rrd: Path,
    autolife_report: dict[str, Any],
    *,
    urdf_path: Path = DEFAULT_URDF,
    pivot_positions: np.ndarray | None = None,
    pivot_rotations: np.ndarray | None = None,
    pivot_result: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """生成 Stage 2.2 Rerun 3D 交互验证台（AutoLife 四连杆开合 + 杠杆臂矢量 + Pika Pivot 收敛演示）。"""
    import rerun as rr
    import rerun.blueprint as rrb

    out_rrd = Path(out_rrd).resolve()
    out_rrd.parent.mkdir(parents=True, exist_ok=True)
    urdf_path = Path(urdf_path).resolve()
    R_re = s21.R_AUTOLIFE_FROM_CANONICAL

    bp = rrb.Blueprint(
        rrb.Horizontal(
            rrb.Spatial3DView(
                origin="autolife",
                name="1. AutoLife S2 URDF: Wrist Origin -> Closed Pad Center E* (0-90 mm)",
            ),
            rrb.Vertical(
                rrb.Spatial3DView(
                    origin="pika_pivot_demo",
                    name="2. Pika Pivot Calibration Demo: Driver Origin (Orange) -> Tip (Green)",
                ),
                rrb.TimeSeriesView(
                    origin="curves",
                    name="3. AutoLife 4-Bar Gap & Forward Retraction Curves (mm)",
                ),
                row_shares=[3, 2],
            ),
            column_shares=[3, 2],
        ),
        collapse_panels=True,
    )

    rec = rr.RecordingStream("stage_2_2_translation_verify")
    rec.save(out_rrd, default_blueprint=bp)

    tree = rr.urdf.UrdfTree.from_file_path(
        urdf_path,
        entity_path_prefix="autolife",
        frame_prefix="autolife/",
    )
    tree.log_urdf_to_recording(rec)
    rec.log("autolife", rr.ViewCoordinates.RIGHT_HAND_Z_UP, static=True)
    rec.log("pika_pivot_demo", rr.ViewCoordinates.RIGHT_HAND_Z_UP, static=True)

    # 在左右手腕系内静态绑定：原手腕三轴（暗色）、闭合接触面中心 E*_pad（亮色）、指尖前端 E*_tip（青点）、刚体杠杆臂（黄箭）
    for side in ("left", "right"):
        cap = side.capitalize()
        wrist_frame = f"autolife/Link_{cap}_Wrist_Lower_to_Gripper"
        e_pad_frame = f"autolife/{side}_canonical_E_pad"
        t_pad = np.asarray(autolife_report["arms"][side]["references"]["pad_bbox_center"]["t_robot_from_canonical_m"])
        t_tip = np.asarray(autolife_report["arms"][side]["references"]["distal_tip"]["t_robot_from_canonical_m"])

        rec.log(
            f"autolife/stage22/{side}_wrist_raw_axes",
            rr.CoordinateFrame(wrist_frame),
            rr.Arrows3D(
                origins=[[0, 0, 0]] * 3,
                vectors=[[0.06, 0, 0], [0, 0.06, 0], [0, 0, 0.06]],
                colors=[[170, 90, 90], [90, 160, 90], [90, 120, 185]],
                labels=[f"{cap[0]}_w+X", f"{cap[0]}_w+Y", f"{cap[0]}_w+Z"],
                radii=0.002,
            ),
            static=True,
        )
        rec.log(
            f"autolife/stage22/{side}_lever_arm_t",
            rr.CoordinateFrame(wrist_frame),
            rr.Arrows3D(
                origins=[[0.0, 0.0, 0.0]],
                vectors=[t_pad.tolist()],
                colors=[[255, 220, 40]],
                labels=[f"{cap[0]}_t_wrist->E*"],
                radii=0.0032,
            ),
            static=True,
        )
        rec.log(
            f"autolife/stage22/{side}_canonical_E_pad",
            rr.Transform3D(
                translation=t_pad,
                mat3x3=R_re,
                parent_frame=wrist_frame,
                child_frame=e_pad_frame,
            ),
            rr.CoordinateFrame(e_pad_frame),
            rr.Arrows3D(
                origins=[[0, 0, 0]] * 3,
                vectors=[[0.085, 0, 0], [0, 0.085, 0], [0, 0, 0.085]],
                colors=[[255, 40, 40], [35, 235, 70], [40, 135, 255]],
                labels=[f"{cap[0]}_E*+X", f"{cap[0]}_E*+Y", f"{cap[0]}_E*+Z"],
                radii=0.0035,
            ),
            static=True,
        )
        rec.log(
            f"autolife/stage22/{side}_distal_tip_E_tip",
            rr.CoordinateFrame(wrist_frame),
            rr.Points3D([t_tip.tolist()], colors=[[40, 240, 255]], radii=0.0045, labels=[f"{cap[0]}_E*_tip"]),
            static=True,
        )

    # 静态记录 Pika Pivot 演示的原始球壳点云（橙）与标定后指尖汇聚点云（绿）
    p_raw_vis: np.ndarray | None = None
    p_cal_vis: np.ndarray | None = None
    if pivot_positions is not None and pivot_rotations is not None and pivot_result is not None:
        t_piv = np.asarray(pivot_result["t_pika_from_pivot_point_m"], dtype=np.float64)
        c_piv = np.asarray(pivot_result["p_pivot_world_m"], dtype=np.float64)
        p_raw_vis = pivot_positions - c_piv[None, :]
        p_cal_vis = pivot_positions + np.einsum("nij,j->ni", pivot_rotations, t_piv) - c_piv[None, :]
        inl_vis = np.linalg.norm(p_cal_vis, axis=1) <= 0.015
        rec.log(
            "pika_pivot_demo/raw_driver_origin_cloud",
            rr.Points3D(p_raw_vis[inl_vis].astype(np.float32), colors=[[255, 140, 40]], radii=0.0012),
            static=True,
        )
        rec.log(
            "pika_pivot_demo/calibrated_fingertip_cloud",
            rr.Points3D(p_cal_vis[inl_vis].astype(np.float32), colors=[[40, 240, 120]], radii=0.0016),
            static=True,
        )
        rec.log(
            "pika_pivot_demo/pivot_pin",
            rr.Points3D([[0.0, 0.0, 0.0]], colors=[[255, 255, 60]], radii=0.0028, labels=["Fixed Pivot Pin"]),
            static=True,
        )

    # 获取双肘与双爪全部 12 个四连杆关节（含 mimic 乘子）
    j_le = tree.get_joint_by_name("Joint_Left_Elbow")
    j_re = tree.get_joint_by_name("Joint_Right_Elbow")
    gripper_mimics = [
        ("", 1.0),
        ("_Left_Inner_Knuckle", 1.0),
        ("_Left_Finger", -1.0),
        ("_Right_Outer_Knuckle", -1.0),
        ("_Right_Inner_Knuckle", -1.0),
        ("_Right_Finger", 1.0),
    ]
    g_joints = {
        side: [(tree.get_joint_by_name(f"Joint_{side.capitalize()}_Gripper{sfx}"), mult) for sfx, mult in gripper_mimics]
        for side in ("left", "right")
    }

    kin = s21.load_urdf_kinematics(urdf_path)
    mesh_dir = urdf_path.parent.parent / "meshes/robot_v2_2"
    r_left_tris = read_binary_stl_triangles(mesh_dir / "Link_Right_Gripper_Left_Finger.STL")
    r_right_tris = read_binary_stl_triangles(mesh_dir / "Link_Right_Gripper_Right_Finger.STL")
    x_closed_mm = float(autolife_report["arms"]["right"]["references"]["pad_bbox_center"]["t_in_canonical_dirs_m"][0] * 1000.0)

    q_closed_l = autolife_report["arms"]["left"]["closed_state"]["q_deg"]
    q_open_l = autolife_report["arms"]["left"]["open_90mm_state"]["q_deg"]
    q_closed_r = autolife_report["arms"]["right"]["closed_state"]["q_deg"]
    q_open_r = autolife_report["arms"]["right"]["open_90mm_state"]["q_deg"]

    n_steps = 90
    for step in range(n_steps):
        rec.set_time("step", sequence=step)
        rec.log("autolife/anim/left_elbow", j_le.compute_transform(math.radians(90.0)))
        rec.log("autolife/anim/right_elbow", j_re.compute_transform(math.radians(-90.0)))

        # 0 -> 1 -> 0 平滑余弦开合曲线
        u = 0.5 * (1.0 - math.cos(2.0 * math.pi * step / (n_steps - 1)))
        ql_deg = q_closed_l + u * (q_open_l - q_closed_l)
        qr_deg = q_closed_r + u * (q_open_r - q_closed_r)
        for side, q_deg in (("left", ql_deg), ("right", qr_deg)):
            q_rad = math.radians(q_deg)
            for idx_j, (j_obj, mult) in enumerate(g_joints[side]):
                rec.log(f"autolife/anim/{side}_gripper_{idx_j}", j_obj.compute_transform(mult * q_rad))

        # 同步记录当前开度与四连杆前向回缩曲线
        cur = _eval_autolife_gripper_at_angle(kin, "right", qr_deg, r_left_tris, r_right_tris)
        rec.log("curves/gap_mm", rr.Scalars(cur["gap_m"] * 1000.0))
        rec.log(
            "curves/x_retraction_mm",
            rr.Scalars(float(cur["pad_bbox_center_canon_m"][0] * 1000.0) - x_closed_mm),
        )

        # 同步滚动显示 Pika Pivot 演示帧
        if p_raw_vis is not None and p_cal_vis is not None and pivot_rotations is not None:
            k = (step * len(p_raw_vis)) // n_steps
            _log_axes_3d(
                rec,
                "pika_pivot_demo/moving_driver_frame",
                p_raw_vis[k],
                pivot_rotations[k],
                length=0.025,
                radius=0.001,
                dimmed=True,
            )
            _log_axes_3d(
                rec,
                "pika_pivot_demo/calibrated_fingertip_frame",
                p_cal_vis[k],
                pivot_rotations[k],
                length=0.032,
                radius=0.0014,
            )
            rec.log(
                "pika_pivot_demo/residual_lever_arm",
                rr.Arrows3D(
                    origins=p_raw_vis[k][None, :].astype(np.float32),
                    vectors=(p_cal_vis[k] - p_raw_vis[k])[None, :].astype(np.float32),
                    colors=[[255, 220, 40]],
                    radii=[0.0012],
                ),
            )

    size_mb = out_rrd.stat().st_size / (1024.0 * 1024.0)
    return {
        "rrd_path": str(out_rrd),
        "rrd_size_mb": round(size_mb, 2),
        "frames_logged": n_steps,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 2.2 末端刚体平移偏移高精度标定与验证")
    parser.add_argument("--urdf", type=Path, default=DEFAULT_URDF, help="AutoLife S2 URDF 路径")
    parser.add_argument(
        "--reference",
        choices=("pad_bbox_center", "pad_area_centroid", "distal_tip"),
        default="pad_bbox_center",
        help="AutoLife 默认 E* 参考点定义（推荐 pad_bbox_center）",
    )
    parser.add_argument("--pika-pivot-left", type=Path, default=None, help="可选：左 Pika 实测定点旋转位姿目录或 JSON")
    parser.add_argument("--pika-pivot-right", type=Path, default=None, help="可选：右 Pika 实测定点旋转位姿目录或 JSON")
    parser.add_argument("--out-json", type=Path, default=ARTIFACTS_DIR / "stage_2_2_report.json")
    parser.add_argument("--out-rrd", type=Path, default=ARTIFACTS_DIR / "stage_2_2_verify.rrd")
    args = parser.parse_args()

    autolife = compute_autolife_translation_offsets(args.urdf, default_reference=args.reference)
    pika_driver = inspect_pika_driver_offset()
    synth_res, synth_pos, synth_rot = run_synthetic_pivot_benchmark()

    pika_live: dict[str, Any] = {}
    for side, src_path in (("left", args.pika_pivot_left), ("right", args.pika_pivot_right)):
        if src_path is None:
            pika_live[side] = {
                "status": "PENDING_PIVOT_CAPTURE",
                "nominal_t_pika_from_canonical_m": [0.0, 0.0, 0.0],
                "note": "three_locator_node 内部已内置 (+172, 0, -76) mm 标称指尖平移；运行 stage_2/pivot_calibration.py 完成 15 秒定点旋转即可获得 <1 mm 实机残差。",
            }
        else:
            if src_path.is_dir():
                ts, pos, rot = load_pika_pose_dir(src_path)
                pivot_point = "distal_tip"
            else:
                ts, pos, rot, meta = load_pivot_capture_with_metadata(src_path, expected_side=side)
                pivot_point = meta["pivot_point"] or "distal_tip"
            setback = REFERENCE_SETBACK_M[args.reference] - REFERENCE_SETBACK_M[pivot_point]
            pika_live[side] = solve_pivot_calibration(
                pos,
                rot,
                timestamps=ts,
                pivot_point_name=pivot_point,
                tip_to_canonical_setback_m=setback,
            )

    rv = generate_stage_2_2_rerun(
        args.out_rrd,
        autolife,
        urdf_path=args.urdf,
        pivot_positions=synth_pos,
        pivot_rotations=synth_rot,
        pivot_result=synth_res,
    )

    report = {
        "stage": "2.2",
        "autolife_translation": autolife,
        "pika_driver_dissection": pika_driver,
        "pika_pivot_calibration": pika_live,
        "pika_pivot_synthetic_benchmark": synth_res,
        "rerun_visualization": rv,
    }
    args.out_json.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    print("=== Stage 2.2 刚体平移标定汇总 ===")
    for side in ("left", "right"):
        a = autolife["arms"][side]
        tw = np.asarray(a["t_robot_from_canonical_m"]) * 1000.0
        tc = np.asarray(a["t_in_canonical_dirs_m"]) * 1000.0
        print(
            f"[AutoLife {side:5s}] {args.reference}: wrist={np.round(tw, 3).tolist()} mm | "
            f"canon(前,左,上)={np.round(tc, 3).tolist()} mm | 满开回缩={a['open_90mm_state']['x_retraction_vs_closed_mm']:.2f} mm"
        )
    print(f"[AutoLife 对称性] 左右臂差={autolife['left_right_diff_mm']:.4f} mm | 机载 SHA-256 一致={autolife['onboard_sha256_all_matched']}")
    print(f"[Pika 驱动内置] constants_verified={pika_driver['constants_verified_in_binary']} | trans={pika_driver['expected_trans_m']} m")
    print(f"[Pivot 仿真检验] status={synth_res['status']} | 恢复误差={synth_res['estimation_error_mm']:.4f} mm | 残差 RMS={synth_res['residuals_mm']['rms']:.4f} mm")
    print(f"[Rerun 3D] {rv['rrd_path']} ({rv['rrd_size_mb']} MB, {rv['frames_logged']} 帧)")


if __name__ == "__main__":
    main()
