#!/usr/bin/env python3
"""Stage 2.1: 末端三轴朝向统一（松灵 Pika 与 AutoLife 310 -> 规范朝向系 E*）。

本模块严格聚焦【末端旋转朝向对齐 R】，不混入刚体平移偏移（留待 Stage 2.2）：
- 规范夹爪朝向系 E* 定义（右手定则）：
    +X（红）：沿夹爪指向正前方
    +Y（绿）：沿两指开合连线指向正左方
    +Z（蓝）：夹爪正上方（+X × +Y = +Z）
- 矩阵符号约定：
    R_{A <- B} 表示坐标系 B 的三根基轴在参考系 A 下的列向量矩阵，
    满足链式右乘对齐：R_{A <- E*} = R_{A <- B} @ R_{B <- E*}。
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
from typing import Any, Literal

import numpy as np

if __package__ in (None, ""):  # 以脚本直接运行时，将实验根目录加入导入路径
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from common.autolife import AUTOLIFE_R_ROBOT_FROM_E_STAR as R_AUTOLIFE_FROM_CANONICAL
from common.geometry import (
    axis_angle_to_rotmat,
    geodesic_angle_deg,
    quat_xyzw_to_rotmat,
    rotmat_to_quat_xyzw,
    rotmat_to_rotvec,
    rpy_to_rotmat,
    validate_rotation_matrix,
)
from common.paths import HANDEYE_YAML, STAGE_1_FILTER_PLAN_JSON, URDF_PATH
from stage_2.axxb_handeye import (
    R_CANONICAL_FROM_WRIST_OPTICAL,
    _load_pose_json,
    _octahedral_signed_permutations,
    _select_episode_from_plan,
    _slerp_rotmat,
    _solve_park_martin_X,
    collect_upstream_uncertainty_warnings,
    solve_axxb_rotation_pairs,
    verify_pika_static_axes,
    verify_pika_wrist_handeye_axxb,
)
from stage_2.orientation_viz import (
    _project_points_cv2,
    draw_pika_canonical_axes_on_head_rgb,
    generate_stage_2_1_rerun,
)
from stage_2.urdf_kinematics import (
    UrdfJointSpec,
    UrdfKinematics,
    compute_urdf_fk,
    load_urdf_kinematics,
    read_binary_stl_vertices,
)

ArmSide = Literal["left", "right"]

# ---------------------------------------------------------------------------
# 已实证的硬件旋转外参常数（仅旋转部分，Stage 2.1 范围）
# ---------------------------------------------------------------------------

# 松灵 three_locator_node 二进制驱动内部在发布 /pika_pose_l, /pika_pose_r 前
# 已固定右乘 M_rot(roll=0, pitch=+70°, yaw=180°) 与 M_trans(+0.172, 0, -0.076)。
# 因此驱动输出的 pika_l / pika_r 标称朝向即为「+X前、+Y左、+Z上」（与 E* 同向）。
THREE_LOCATOR_BAKED_RPY_DEG: tuple[float, float, float] = (0.0, 70.0, 180.0)
THREE_LOCATOR_BAKED_TRANS_M: tuple[float, float, float] = (0.172, 0.0, -0.076)

R_PIKA_FROM_CANONICAL: np.ndarray = np.eye(3, dtype=np.float64)
R_PIKA_FROM_CANONICAL.setflags(write=False)

# AutoLife S2 ROS 2 关节反馈字段到 URDF 关节名的精确映射（见 void-cog/robots/autolife_s2/asset/test_pkl_actions.py）
AUTOLIFE_JOINT_GROUPS: dict[str, tuple[str, ...]] = {
    "leg_waist_joint_state": (
        "Joint_Ankle",
        "Joint_Knee",
        "Joint_Waist_Pitch",
        "Joint_Waist_Yaw",
    ),
    "left_arm_joint_state": (
        "Joint_Left_Shoulder_Inner",
        "Joint_Left_Shoulder_Outer",
        "Joint_Left_UpperArm",
        "Joint_Left_Elbow",
        "Joint_Left_Forearm",
        "Joint_Left_Wrist_Upper",
        "Joint_Left_Wrist_Lower",
    ),
    "right_arm_joint_state": (
        "Joint_Right_Shoulder_Inner",
        "Joint_Right_Shoulder_Outer",
        "Joint_Right_UpperArm",
        "Joint_Right_Elbow",
        "Joint_Right_Forearm",
        "Joint_Right_Wrist_Upper",
        "Joint_Right_Wrist_Lower",
    ),
    "neck_joint_state": (
        "Joint_Neck_Roll",
        "Joint_Neck_Pitch",
        "Joint_Neck_Yaw",
    ),
}


# ---------------------------------------------------------------------------
# 基础 SO(3) 数学原语（纯 NumPy，零外部依赖）
# ---------------------------------------------------------------------------


def validate_side(side: str) -> ArmSide:
    """校验左右臂标识，仅允许 'left' 或 'right'。"""
    if side not in ("left", "right"):
        raise ValueError(f"Unsupported arm side {side!r}; expected 'left' or 'right'.")
    return side  # type: ignore[return-value]


def rotmat_to_rpy_deg(R: np.ndarray) -> tuple[float, float, float]:
    """将 3x3 旋转矩阵分解为外旋 XYZ / 内旋 ZYX 欧拉角 (roll, pitch, yaw，度)。"""
    m = validate_rotation_matrix(R)
    sp = max(-1.0, min(1.0, -float(m[2, 0])))
    pitch = math.asin(sp)
    if abs(abs(sp) - 1.0) < 1e-12:
        roll = 0.0
        yaw = math.atan2(-float(m[0, 1]), float(m[1, 1]))
    else:
        roll = math.atan2(float(m[2, 1]), float(m[2, 2]))
        yaw = math.atan2(float(m[1, 0]), float(m[0, 0]))
    return (math.degrees(roll), math.degrees(pitch), math.degrees(yaw))


def _geodesic_angle_deg_unchecked(R_a: np.ndarray, R_b: np.ndarray) -> float:
    """内部高速 SO(3) 测地夹角（调用方已保证 R_a, R_b 为有效旋转矩阵）。"""
    R_err = R_a.T @ R_b
    sin_vec = 0.5 * np.array(
        [R_err[2, 1] - R_err[1, 2], R_err[0, 2] - R_err[2, 0], R_err[1, 0] - R_err[0, 1]],
        dtype=np.float64,
    )
    sin_theta = float(np.linalg.norm(sin_vec))
    cos_theta = 0.5 * (float(np.trace(R_err)) - 1.0)
    return math.degrees(math.atan2(sin_theta, cos_theta))


# ---------------------------------------------------------------------------
# Stage 2.1 核心朝向对齐接口
# ---------------------------------------------------------------------------


def get_pika_canonical_rotation(side: ArmSide) -> np.ndarray:
    """返回松灵 Pika 端常数旋转外参 R_{pika <- E*}（左右手标称值均为 I_3）。"""
    validate_side(side)
    return R_PIKA_FROM_CANONICAL.copy()


def get_autolife_canonical_rotation(side: ArmSide) -> np.ndarray:
    """返回 AutoLife 310 端常数旋转外参 R_{robot <- E*}（左右手均为 Rx(+90°)）。"""
    validate_side(side)
    return R_AUTOLIFE_FROM_CANONICAL.copy()


def pika_rot_to_canonical(R_world_pika: np.ndarray, side: ArmSide = "left") -> np.ndarray:
    """将 Pika 定位器发布的朝向 R_{W <- pika} 右乘对齐到规范指尖朝向 R_{W <- E*}。"""
    R_wp = validate_rotation_matrix(R_world_pika)
    return R_wp @ get_pika_canonical_rotation(side)


def canonical_rot_to_pika(R_world_canonical: np.ndarray, side: ArmSide = "left") -> np.ndarray:
    """将规范指尖朝向 R_{W <- E*} 还原为 Pika 坐标系朝向 R_{W <- pika}。"""
    R_we = validate_rotation_matrix(R_world_canonical)
    return R_we @ get_pika_canonical_rotation(side).T


def autolife_rot_to_canonical(R_base_robot: np.ndarray, side: ArmSide = "left") -> np.ndarray:
    """将 AutoLife 310 手腕朝向 R_{B <- robot} 右乘对齐到规范指尖朝向 R_{B <- E*}。"""
    R_br = validate_rotation_matrix(R_base_robot)
    return R_br @ get_autolife_canonical_rotation(side)


def canonical_rot_to_autolife(R_base_canonical: np.ndarray, side: ArmSide = "left") -> np.ndarray:
    """将规范指尖朝向 R_{B <- E*} 还原为 AutoLife 310 手腕朝向 R_{B <- robot}。"""
    R_be = validate_rotation_matrix(R_base_canonical)
    return R_be @ get_autolife_canonical_rotation(side).T


def apply_canonical_delta_rotation(
    R_base_robot: np.ndarray,
    delta_R_canonical: np.ndarray,
    side: ArmSide = "left",
) -> np.ndarray:
    """纯旋转相似变换：进 E* -> 叠加规范局部旋转增量 delta_R -> 退回 AutoLife 手腕。

    公式：R_{B <- robot}^{cmd} = R_{B <- robot} @ R_{robot <- E*} @ delta_R @ R_{robot <- E*}^T
    """
    R_br = validate_rotation_matrix(R_base_robot)
    dR = validate_rotation_matrix(delta_R_canonical)
    R_re = get_autolife_canonical_rotation(side)
    return R_br @ R_re @ dR @ R_re.T


# ---------------------------------------------------------------------------
# AutoLife URDF 几何朝向验证 & 真机 EEF 反馈核对
# ---------------------------------------------------------------------------


def verify_autolife_urdf_orientation(urdf_path: Path) -> dict[str, Any]:
    """基于 AutoLife S2 URDF 与双指/腕相机 STL 网格，全面验证 R_{robot <- E*} = Rx(+90°)。"""
    urdf_path = Path(urdf_path).resolve()
    kin = load_urdf_kinematics(urdf_path)
    mesh_dir = (urdf_path.parent / "../meshes/robot_v2_2").resolve()
    q_reach = {"Joint_Left_Elbow": 90.0, "Joint_Right_Elbow": -90.0}

    results: dict[str, Any] = {
        "urdf_path": str(urdf_path),
        "R_robot_from_canonical": R_AUTOLIFE_FROM_CANONICAL.tolist(),
        "hardware_live_verification_status": "MODEL_ONLY",
        "arms": {},
    }

    for side in ("left", "right"):
        Side = side.capitalize()
        wrist_link = f"Link_{Side}_Wrist_Lower_to_Gripper"
        lf_link = f"Link_{Side}_Gripper_Left_Finger"
        rf_link = f"Link_{Side}_Gripper_Right_Finger"
        cam_link = f"Link_Camera_Gripper_{Side}"

        T_B_w_zero = kin.fk(wrist_link, base_link="Link_Zero_Point")
        T_B_w_reach = kin.fk(wrist_link, q_reach, base_link="Link_Zero_Point")
        R_B_E_zero = autolife_rot_to_canonical(T_B_w_zero[:3, :3], side=side)
        R_B_E_reach = autolife_rot_to_canonical(T_B_w_reach[:3, :3], side=side)

        def _mesh_center_in_wrist(link_name: str) -> np.ndarray:
            T_rel = kin.fk(link_name, base_link=wrist_link)
            pts = read_binary_stl_vertices(mesh_dir / f"{link_name}.STL")
            pts_w = (T_rel[:3, :3] @ pts.T).T + T_rel[:3, 3]
            return 0.5 * (pts_w.min(axis=0) + pts_w.max(axis=0))

        c_left = _mesh_center_in_wrist(lf_link)
        c_right = _mesh_center_in_wrist(rf_link)
        c_cam = _mesh_center_in_wrist(cam_link)
        c_mid = 0.5 * (c_left + c_right)

        # 由四连杆外/内铰链中点连线得到纯粹的夹爪前伸几何轴，再与 (左指 - 右指) 正交化
        p_out_mid = 0.5 * (
            kin.fk(f"Link_{Side}_Gripper", base_link=wrist_link)[:3, 3]
            + kin.fk(f"Link_{Side}_Gripper_Right_Outer_Knuckle", base_link=wrist_link)[:3, 3]
        )
        p_in_mid = 0.5 * (
            kin.fk(f"Link_{Side}_Gripper_Left_Inner_Knuckle", base_link=wrist_link)[:3, 3]
            + kin.fk(f"Link_{Side}_Gripper_Right_Inner_Knuckle", base_link=wrist_link)[:3, 3]
        )
        y_geom = c_left - c_right
        y_geom /= np.linalg.norm(y_geom)
        x_raw = p_in_mid - p_out_mid
        if float(np.dot(x_raw, c_mid - p_out_mid)) < 0.0:
            x_raw = -x_raw
        x_geom = x_raw - np.dot(x_raw, y_geom) * y_geom
        x_geom /= np.linalg.norm(x_geom)
        z_geom = np.cross(x_geom, y_geom)
        z_geom /= np.linalg.norm(z_geom)
        R_geom = np.column_stack([x_geom, y_geom, z_geom])

        cam_rel_E = R_AUTOLIFE_FROM_CANONICAL.T @ (c_cam - c_mid)

        results["arms"][side] = {
            "wrist_link": wrist_link,
            "q_zero_wrist_axes_in_base": T_B_w_zero[:3, :3].tolist(),
            "q_zero_canonical_axes_in_base": R_B_E_zero.tolist(),
            "q_reach_wrist_axes_in_base": T_B_w_reach[:3, :3].tolist(),
            "q_reach_canonical_axes_in_base": R_B_E_reach.tolist(),
            "q_reach_canonical_vs_base_I_deg": geodesic_angle_deg(R_B_E_reach, np.eye(3)),
            "finger_left_minus_right_in_wrist_m": (c_left - c_right).tolist(),
            "finger_left_minus_right_in_canonical_m": (R_AUTOLIFE_FROM_CANONICAL.T @ (c_left - c_right)).tolist(),
            "R_wrist_from_finger_geometry": R_geom.tolist(),
            "geom_derived_vs_Rx90_deg": geodesic_angle_deg(R_geom, R_AUTOLIFE_FROM_CANONICAL),
            "wrist_camera_offset_from_finger_mid_in_canonical_m": cam_rel_E.tolist(),
        }

    return results


def parse_autolife_joints_status(
    joints_payload: dict[str, Any],
    *,
    required_groups: tuple[str, ...] = (
        "leg_waist_joint_state",
        "left_arm_joint_state",
        "right_arm_joint_state",
    ),
) -> dict[str, float]:
    """将 /topic_arm_whole_body_and_gripper_current_joints_status_0_310 JSON 转为 URDF 关节角字典（度）。

    对所有影响双臂末端 FK 的必备关节组（腰腿 + 左臂 + 右臂）强制要求完整存在，拒绝非对象、非列表字符串或缺失补 0。
    """
    if not isinstance(joints_payload, dict):
        raise ValueError(f"Expected JSON object for joints status payload, got {type(joints_payload).__name__}.")
    q_deg: dict[str, float] = {}
    for field, names in AUTOLIFE_JOINT_GROUPS.items():
        grp = joints_payload.get(field)
        if grp is None:
            if field in required_groups:
                raise ValueError(f"Missing required joint group {field!r} in joints status payload.")
            continue
        if not isinstance(grp, dict) or "position" not in grp:
            raise ValueError(f"Malformed joint group {field!r}: expected dict with 'position'.")
        vals = grp["position"]
        if not isinstance(vals, (list, tuple)):
            raise ValueError(f"Field {field!r}.position must be a numeric array, got {type(vals).__name__}.")
        if len(vals) != len(names):
            raise ValueError(f"Field {field!r} expected {len(names)} joint values, got {len(vals)}.")
        for nm, v in zip(names, vals):
            if isinstance(v, bool) or not isinstance(v, (int, float)):
                raise ValueError(f"Non-numeric joint value for {nm!r}: {v!r}.")
            fv = float(v)
            if not math.isfinite(fv):
                raise ValueError(f"Non-finite joint value for {nm!r}: {v}.")
            q_deg[nm] = fv
    return q_deg


def autolife_sync_skew_sec(eef: dict[str, Any], joints: dict[str, Any]) -> float | None:
    """310 在两条消息中写入同一时基的秒数。无采样时间时不能用接收时刻替代。"""
    a, b = eef.get("timestamp"), joints.get("timestamp")
    if a is None or b is None:
        return None
    for t in (a, b):
        if isinstance(t, bool) or not isinstance(t, (int, float)) or not math.isfinite(t) or t <= 0:
            raise ValueError("Invalid AutoLife source timestamp (seconds).")
    return abs(a - b)


def verify_autolife_eef_feedback(
    eef_payload: dict[str, Any],
    *,
    urdf_path: Path | None = None,
    joints_payload: dict[str, Any] | None = None,
    fk_rot_tol_deg: float = 2.0,
    fk_pos_tol_mm: float = 1.0,
    flat_reach_tol_deg: float = 10.0,
    max_sync_skew_sec: float = 0.005,
) -> dict[str, Any]:
    """检查手腕 FK、模型夹爪轴与平伸条件。PASS 仅表示数值条件满足。

    即使平伸，ROS 反馈和 URDF 也不能独立测量实物夹爪的安装方向。
    """
    if not isinstance(eef_payload, dict):
        raise ValueError(f"Expected JSON object for EEF payload, got {type(eef_payload).__name__}.")
    if (joints_payload is not None) and (urdf_path is None):
        raise ValueError("urdf_path must be provided when joints_payload is supplied for FK verification.")
    for tol in (fk_rot_tol_deg, fk_pos_tol_mm, flat_reach_tol_deg, max_sync_skew_sec):
        if not math.isfinite(tol) or tol < 0:
            raise ValueError("Tolerances must be finite and non-negative.")
    kin = load_urdf_kinematics(urdf_path) if (urdf_path is not None and joints_payload is not None) else None
    q_deg = parse_autolife_joints_status(joints_payload) if (kin is not None and joints_payload is not None) else None
    geom = verify_autolife_urdf_orientation(urdf_path)["arms"] if kin is not None else {}
    skew = autolife_sync_skew_sec(eef_payload, joints_payload) if joints_payload is not None else None
    sync_status = "UNVERIFIED" if skew is None else ("PASS" if skew <= max_sync_skew_sec else "FAIL")

    arms_out: dict[str, Any] = {}
    for side in ("left", "right"):
        key = f"{side}_eef_pose"
        side_data = eef_payload.get(key)
        if not isinstance(side_data, dict):
            raise ValueError(f"Missing or malformed {key!r} in EEF payload.")
        raw_pos = side_data.get("position")
        raw_rot = side_data.get("rotation")
        if not isinstance(raw_pos, (list, tuple)) or any(isinstance(v, bool) or not isinstance(v, (int, float)) for v in raw_pos):
            raise ValueError(f"Invalid position array in {key!r}: {raw_pos!r}.")
        if not isinstance(raw_rot, (list, tuple)) or any(isinstance(v, bool) or not isinstance(v, (int, float)) for v in raw_rot):
            raise ValueError(f"Invalid rotation array in {key!r}: {raw_rot!r}.")
        pos = np.asarray(raw_pos, dtype=np.float64)
        if pos.shape != (3,) or not np.all(np.isfinite(pos)):
            raise ValueError(f"Invalid position in {key!r}: {raw_pos!r}.")
        R_br = quat_xyzw_to_rotmat(raw_rot)
        R_be = autolife_rot_to_canonical(R_br, side=side)
        flat_err_deg = _geodesic_angle_deg_unchecked(R_be, np.eye(3))
        flat_ok = flat_err_deg <= flat_reach_tol_deg
        entry: dict[str, Any] = {
            "position_m": pos.tolist(),
            "quat_xyzw": [float(v) for v in raw_rot],
            "R_base_robot": R_br.tolist(),
            "R_base_canonical": R_be.tolist(),
            "canonical_rpy_deg": [round(v, 3) for v in rotmat_to_rpy_deg(R_be)],
            "flat_reach_vs_I_deg": round(flat_err_deg, 4),
            "flat_reach_ok": flat_ok,
            "flat_reach_status": "FLAT_POSE" if flat_ok else "NON_FLAT_POSE",
            "fk_status": "UNVERIFIED",
            "geometry_status": "UNVERIFIED",
        }
        if kin is not None and q_deg is not None:
            wrist_link = f"Link_{side.capitalize()}_Wrist_Lower_to_Gripper"
            T_fk = kin.fk(wrist_link, q_deg, base_link="Link_Zero_Point")
            fk_rot_err = _geodesic_angle_deg_unchecked(R_br, T_fk[:3, :3])
            fk_pos_err_mm = float(np.linalg.norm(pos - T_fk[:3, 3]) * 1000.0)
            entry["urdf_fk_rot_err_deg"] = fk_rot_err
            entry["urdf_fk_pos_err_mm"] = fk_pos_err_mm
            entry["urdf_fk_rot_ok"] = fk_rot_err <= fk_rot_tol_deg
            entry["urdf_fk_pos_ok"] = fk_pos_err_mm <= fk_pos_tol_mm
            entry["fk_status"] = "PASS" if entry["urdf_fk_rot_ok"] and entry["urdf_fk_pos_ok"] else "FAIL"
            # 直接从两指及铰链推导参考轴。只对比手腕 R_br 与 FK 无法发现 E* 符号翻转。
            R_geom = np.asarray(geom[side]["R_wrist_from_finger_geometry"])
            geom_err = geodesic_angle_deg(R_be, R_br @ R_geom)
            entry["geometry_err_deg"] = geom_err
            entry["geometry_status"] = "PASS" if geom_err <= fk_rot_tol_deg else "FAIL"
        arms_out[side] = entry

    if kin is None:
        overall_status = "ORIENTATION_ONLY_UNVERIFIED_VS_FK"
    elif sync_status == "FAIL" or any(
        a["fk_status"] == "FAIL" or a["geometry_status"] == "FAIL" for a in arms_out.values()
    ):
        overall_status = "FAIL"
    elif sync_status != "PASS":
        overall_status = "PENDING_TIMESTAMPS"
    elif not all(a["flat_reach_ok"] for a in arms_out.values()):
        overall_status = "PENDING_FLAT_POSE"
    else:
        overall_status = "PASS"

    return {
        "overall_status": overall_status,
        "status_scope": "NUMERICAL_FLAT_POSE_CHECK",
        "physical_axes_status": "UNVERIFIED",
        "sync_status": sync_status,
        "source_skew_ms": None if skew is None else skew * 1000,
        "max_sync_skew_ms": max_sync_skew_sec * 1000,
        "fk_rot_tol_deg": fk_rot_tol_deg,
        "fk_pos_tol_mm": fk_pos_tol_mm,
        "flat_reach_tol_deg": flat_reach_tol_deg,
        "arms": arms_out,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 2.1: 末端三轴朝向统一与独立验证工具")
    parser.add_argument("--urdf", type=Path, default=URDF_PATH)
    parser.add_argument("--episode", type=Path, default=Path("/home/shawn/pika_datasets/test/episode0"))
    parser.add_argument("--filter-plan", type=Path, default=STAGE_1_FILTER_PLAN_JSON)
    parser.add_argument("--extrinsics", type=Path, default=HANDEYE_YAML)
    parser.add_argument("--out-rrd", type=Path, default=None, help="若提供路径，则生成 Rerun 3D 可视化文件")
    parser.add_argument("--out-json", type=Path, default=None, help="若提供路径，则导出严格 JSON 报告")
    args = parser.parse_args()

    urdf_res = verify_autolife_urdf_orientation(args.urdf)
    axxb_res = verify_pika_wrist_handeye_axxb(args.episode, args.filter_plan)
    pika_static_res = verify_pika_static_axes(args.episode, args.filter_plan)
    uncertainty = collect_upstream_uncertainty_warnings(args.episode, args.filter_plan, args.extrinsics)

    summary: dict[str, Any] = {
        "autolife_urdf_verification": urdf_res,
        "pika_independent_axxb_verification": axxb_res,
        "pika_static_axis_diagnostic": pika_static_res,
        "upstream_uncertainty_warnings": uncertainty,
    }
    if args.out_rrd is not None:
        summary["rerun_visualization"] = generate_stage_2_1_rerun(
            args.urdf, args.episode, args.filter_plan, args.extrinsics, args.out_rrd
        )

    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")

    print("=== Stage 2.1 末端三轴朝向独立验证摘要 ===")
    for side in ("left", "right"):
        a = urdf_res["arms"][side]
        print(
            f"[AutoLife {side:5s}] 平伸 90° E* vs I_3={a['q_reach_canonical_vs_base_I_deg']:.4f}° | "
            f"STL 几何推导 vs Rx(+90°)={a['geom_derived_vs_Rx90_deg']:.4f}°"
        )
    for side in ("left", "right"):
        ax = axxb_res["arms"][side]
        r_e, p_e, y_e = ax["candidate_error_rpy_deg"]
        print(
            f"[Pika AX=XB {side:5s}] {ax['status']} | 实测 vs I_3={ax['candidate_error_deg']:.2f}° "
            f"(r={r_e:+.2f}°, p={p_e:+.2f}°, y={y_e:+.2f}°) | 中位残差={ax['pair_residual_median_deg']:.2f}° "
            f"拆半(奇偶/时序)={ax['split_half_even_odd_deg']}°/{ax['split_half_chronological_deg']}° | "
            f"最优轴={ax['best_signed_axis_perm']} (裕度 +{ax['margin_to_second_perm_deg']:.1f}°, 内点 {ax['inlier_pairs']}/{ax['total_pairs']})"
        )
    pika_h_retained = uncertainty["stage1_retained_residual_jump_counts"].get("localization/pose/pika_h", 0)
    pika_h_raw = uncertainty["stage1_raw_pose_jump_counts"].get("localization/pose/pika_h", 0)
    print(
        f"[上游提示] Stage 1 结论={uncertainty['stage1_verdict']} (pika_h 保留片段内残留跳变={pika_h_retained}/{pika_h_raw} 处) | "
        f"手眼标定全帧 RMSE={uncertainty.get('handeye_reproj_rmse_px')} px (LOOCV={uncertainty.get('handeye_loocv_reproj_rmse_px')} px)"
    )
    if "rerun_visualization" in summary:
        rv = summary["rerun_visualization"]
        print(f"[Rerun] 已生成 {rv['rrd_path']} ({rv['rrd_size_mb']} MB, {rv['frames_logged']} 帧, 含全 {rv['segments_included']} 段)")


__all__ = [
    "AUTOLIFE_JOINT_GROUPS",
    "ArmSide",
    "HANDEYE_YAML",
    "R_AUTOLIFE_FROM_CANONICAL",
    "R_CANONICAL_FROM_WRIST_OPTICAL",
    "R_PIKA_FROM_CANONICAL",
    "STAGE_1_FILTER_PLAN_JSON",
    "THREE_LOCATOR_BAKED_RPY_DEG",
    "THREE_LOCATOR_BAKED_TRANS_M",
    "URDF_PATH",
    "UrdfJointSpec",
    "UrdfKinematics",
    "apply_canonical_delta_rotation",
    "autolife_rot_to_canonical",
    "autolife_sync_skew_sec",
    "axis_angle_to_rotmat",
    "canonical_rot_to_autolife",
    "canonical_rot_to_pika",
    "collect_upstream_uncertainty_warnings",
    "compute_urdf_fk",
    "draw_pika_canonical_axes_on_head_rgb",
    "generate_stage_2_1_rerun",
    "geodesic_angle_deg",
    "get_autolife_canonical_rotation",
    "get_pika_canonical_rotation",
    "load_urdf_kinematics",
    "main",
    "parse_autolife_joints_status",
    "pika_rot_to_canonical",
    "quat_xyzw_to_rotmat",
    "read_binary_stl_vertices",
    "rotmat_to_quat_xyzw",
    "rotmat_to_rotvec",
    "rotmat_to_rpy_deg",
    "rpy_to_rotmat",
    "solve_axxb_rotation_pairs",
    "validate_rotation_matrix",
    "validate_side",
    "verify_autolife_eef_feedback",
    "verify_autolife_urdf_orientation",
    "verify_pika_static_axes",
    "verify_pika_wrist_handeye_axxb",
]

if __name__ == "__main__":
    main()
