#!/usr/bin/env python3
"""Stage 2.2：末端刚体参考点平移差距高精度标定（t_{robot <- E*} 与 t_{pika <- E*}）。

核心范围（严格承接 Stage 2.1 旋转结论，仅求解刚体平移向量 t，完整 SE(3) 相似变换留给 Stage 2.3）：
1. AutoLife 310 端（t_{robot <- E*}）：
   - 直接从机载同源（SHA-256 已验）的 robot_v2_2.urdf + 左右手指二进制 STL 网格精算；
   - 通过完整 <mimic> 四连杆正运动学二分求得严格闭合角 q_closed（gap = 0.000 mm）与满开角 q_open（90 mm）；
   - 提取两指内侧平面接触面三角形（463.29 mm²/指），同步输出 pad_bbox_center / pad_area_centroid / distal_tip；
   - 精确量化 AutoLife 四连杆张开 0 -> 45 -> 90 mm 的前向回缩曲线，以及 -30.350 mm 侧向偏心。
2. 松灵 Pika 端（t_{pika <- E*}）：
   - 二进制实证 three_locator_node 已内置 M_rot(0, +70°, 180°) @ M_trans(+0.172, 0, -0.076) m；
   - 经由 `stage_2.pivot_solver` 提供 < 1 mm 物理精度 3D 定点旋转标定（Pivot Calibration）求解器。
3. 3D 可视化验收：
   - 经由 `stage_2.translation_viz` 输出 stage_2_2_verify.rrd。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import re
import struct
import subprocess
import sys
from typing import Any

import numpy as np

if __package__ in (None, ""):  # 以脚本直接运行时，将实验根目录加入导入路径
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from common.paths import URDF_PATH, artifacts_dir
from stage_2 import orientation as s21
from stage_2.pivot_solver import (
    DEFAULT_PAD_CENTER_SETBACK_M,
    PIKA_DRIVER_ROT_RPY_DEG,
    PIKA_DRIVER_TRANS_M,
    REFERENCE_SETBACK_M,
    _parse_numeric_vector,
    _ransac_pivot_seed,
    _weighted_pivot_solve,
    load_pika_pose_dir,
    load_pivot_capture_json,
    load_pivot_capture_with_metadata,
    run_synthetic_pivot_benchmark,
    solve_pivot_calibration,
)
from stage_2.translation_viz import _log_axes_3d, generate_stage_2_2_rerun
from stage_2.urdf_kinematics import read_binary_stl_triangles

ARTIFACTS_DIR = artifacts_dir("stage_2")
STAGE_2_DIR = Path(__file__).resolve().parent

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
# Part B: 松灵 Pika 驱动二进制偏移核验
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


__all__ = [
    "ARTIFACTS_DIR",
    "DEFAULT_PAD_CENTER_SETBACK_M",
    "DEFAULT_THREE_LOCATOR_BIN",
    "DEFAULT_URDF",
    "ONBOARD_310_SDK_SHA256",
    "PIKA_DRIVER_ROT_RPY_DEG",
    "PIKA_DRIVER_TRANS_M",
    "REFERENCE_SETBACK_M",
    "STAGE_2_DIR",
    "URDF_PATH",
    "artifacts_dir",
    "compute_autolife_translation_offsets",
    "generate_stage_2_2_rerun",
    "inspect_pika_driver_offset",
    "load_pika_pose_dir",
    "load_pivot_capture_json",
    "load_pivot_capture_with_metadata",
    "main",
    "read_binary_stl_triangles",
    "run_synthetic_pivot_benchmark",
    "s21",
    "solve_pivot_calibration",
]

if __name__ == "__main__":
    main()
