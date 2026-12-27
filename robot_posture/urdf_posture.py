"""离线验证固定基座系双腕目标的可达性、实际 FK 与桌面净空。"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from embodiment_specs import (
    AUTOLIFE_LEG_WAIST_JOINTS,
    AUTOLIFE_NECK_JOINTS,
    DEFAULT_BASE_LINK,
    make_autolife_bimanual_ik_spec_kwargs,
)
from gripper_mapping import build_gripper_mapper
from robot_posture.config_loader import RobotPostureConfig
from robot_safety import RobotObservation, validate_observation_numerics
from robot_safety.workspace_clamp import lowest_fingertip_z
from se3_math import (
    bound_scalar,
    freeze_array,
    pose_to_se3,
    rotmat_to_optical_angles_deg,
    rotmat_to_quat_xyzw,
    se3_error,
)


def _freeze_side_map(src: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
    return {side: freeze_array(src[side]) for side in ("left", "right")}


@dataclass(frozen=True)
class UrdfModelPostureSolution:
    """AutoLife 3D URDF 模型初始位姿解（专用于 Rerun / 仿真，使用 ``urdf_cad`` + 7-DOF 离线 IK）。"""

    urdf_path: Path
    extrinsic_preset: str
    leg_waist_deg: dict[str, float]
    leg_waist_vec_deg: np.ndarray
    neck_deg: np.ndarray
    arm_joints_deg: dict[str, np.ndarray]
    arm_ik_pos_err_mm: dict[str, float]
    arm_ik_rot_err_deg: dict[str, float]
    T_B_head_link: np.ndarray
    T_B_Ch: np.ndarray
    head_optical_angles_deg: tuple[float, float, float]
    urdf_head_cam_fk_parity_pos_mm: float
    urdf_head_cam_fk_parity_rot_deg: float
    T_B_E: dict[str, np.ndarray]
    T_B_wrist_target: dict[str, np.ndarray]
    T_B_wrist_achieved: dict[str, np.ndarray]
    T_B_wrist_cam: dict[str, np.ndarray]
    wrist_cam_optical_angles_deg: dict[str, tuple[float, float, float]]
    gripper_01: dict[str, float]
    gripper_motor_deg: dict[str, float]
    mean_fingertip_floor_z_m: float
    min_fingertip_table_clearance_m: float
    knee_front_clearance_to_table_m: float
    elbow_pos_m: dict[str, np.ndarray]
    elbow_table_clearance_m: dict[str, float]
    elbow_bend_deg: dict[str, float]
    collision_free: bool
    collision_warnings: tuple[str, ...]
    mean_wrist_x_m: float
    bimanual_tip_sep_m: float
    bimanual_wrist_sep_m: float
    within_workspace: bool
    clears_table: bool
    clears_bimanual_sep: bool

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "leg_waist_deg", {k: float(self.leg_waist_deg[k]) for k in AUTOLIFE_LEG_WAIST_JOINTS}
        )
        object.__setattr__(self, "leg_waist_vec_deg", freeze_array(self.leg_waist_vec_deg))
        object.__setattr__(self, "neck_deg", freeze_array(self.neck_deg))
        object.__setattr__(self, "arm_joints_deg", _freeze_side_map(self.arm_joints_deg))
        object.__setattr__(self, "arm_ik_pos_err_mm", {s: float(self.arm_ik_pos_err_mm[s]) for s in ("left", "right")})
        object.__setattr__(self, "arm_ik_rot_err_deg", {s: float(self.arm_ik_rot_err_deg[s]) for s in ("left", "right")})
        object.__setattr__(self, "T_B_head_link", freeze_array(self.T_B_head_link))
        object.__setattr__(self, "T_B_Ch", freeze_array(self.T_B_Ch))
        object.__setattr__(self, "T_B_E", _freeze_side_map(self.T_B_E))
        object.__setattr__(self, "T_B_wrist_target", _freeze_side_map(self.T_B_wrist_target))
        object.__setattr__(self, "T_B_wrist_achieved", _freeze_side_map(self.T_B_wrist_achieved))
        object.__setattr__(self, "T_B_wrist_cam", _freeze_side_map(self.T_B_wrist_cam))
        object.__setattr__(self, "elbow_pos_m", _freeze_side_map(self.elbow_pos_m))
        object.__setattr__(
            self, "elbow_table_clearance_m", {s: float(self.elbow_table_clearance_m[s]) for s in ("left", "right")}
        )
        object.__setattr__(self, "elbow_bend_deg", {s: float(self.elbow_bend_deg[s]) for s in ("left", "right")})
        object.__setattr__(self, "collision_warnings", tuple(str(w) for w in self.collision_warnings))
        object.__setattr__(self, "gripper_01", {s: float(self.gripper_01[s]) for s in ("left", "right")})
        object.__setattr__(self, "gripper_motor_deg", {s: float(self.gripper_motor_deg[s]) for s in ("left", "right")})

    def summary_dict(self) -> dict[str, Any]:
        return {
            "urdf_path": str(self.urdf_path),
            "extrinsic_preset": self.extrinsic_preset,
            "leg_waist_deg": dict(self.leg_waist_deg),
            "neck_deg": self.neck_deg.tolist(),
            "arm_joints_deg": {s: self.arm_joints_deg[s].tolist() for s in ("left", "right")},
            "arm_ik_pos_err_mm": dict(self.arm_ik_pos_err_mm),
            "arm_ik_rot_err_deg": dict(self.arm_ik_rot_err_deg),
            "head_cam_xyz_m": self.T_B_Ch[:3, 3].tolist(),
            "head_optical_angles_deg": list(self.head_optical_angles_deg),
            "urdf_head_cam_fk_parity_pos_mm": self.urdf_head_cam_fk_parity_pos_mm,
            "urdf_head_cam_fk_parity_rot_deg": self.urdf_head_cam_fk_parity_rot_deg,
            "fingertip_xyz_m": {s: self.T_B_E[s][:3, 3].tolist() for s in ("left", "right")},
            "wrist_pos_m": {s: self.T_B_wrist_achieved[s][:3, 3].tolist() for s in ("left", "right")},
            "wrist_quat_xyzw": {
                s: rotmat_to_quat_xyzw(self.T_B_wrist_achieved[s][:3, :3]).tolist() for s in ("left", "right")
            },
            "wrist_cam_xyz_m": {s: self.T_B_wrist_cam[s][:3, 3].tolist() for s in ("left", "right")},
            "wrist_cam_optical_angles_deg": {
                s: list(self.wrist_cam_optical_angles_deg[s]) for s in ("left", "right")
            },
            "gripper_01": dict(self.gripper_01),
            "gripper_motor_deg": dict(self.gripper_motor_deg),
            "mean_fingertip_floor_z_m": self.mean_fingertip_floor_z_m,
            "min_fingertip_table_clearance_m": self.min_fingertip_table_clearance_m,
            "knee_front_clearance_to_table_m": self.knee_front_clearance_to_table_m,
            "elbow_pos_m": {s: self.elbow_pos_m[s].tolist() for s in ("left", "right")},
            "elbow_table_clearance_m": dict(self.elbow_table_clearance_m),
            "elbow_bend_deg": dict(self.elbow_bend_deg),
            "collision_free": self.collision_free,
            "collision_warnings": list(self.collision_warnings),
            "mean_wrist_x_m": self.mean_wrist_x_m,
            "bimanual_tip_sep_m": self.bimanual_tip_sep_m,
            "bimanual_wrist_sep_m": self.bimanual_wrist_sep_m,
            "within_workspace": self.within_workspace,
            "clears_table": self.clears_table,
            "clears_bimanual_sep": self.clears_bimanual_sep,
        }


def _eval_urdf_arm_elbow_forearm_pos(
    urdf_kin: Any,
    base_q_deg: Mapping[str, float],
    arm_joint_names: Sequence[str],
    side: str,
    q_arm_rad: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """委托 ``UrdfKinematics.fk`` 计算肘关节与前臂原点在 ``Link_Zero_Point`` 下的三维坐标。"""
    cap = side.capitalize()
    q_map_deg = dict(base_q_deg)
    for jn, val in zip(arm_joint_names, q_arm_rad):
        q_map_deg[jn] = math.degrees(float(val))
    p_elb = urdf_kin.fk(f"Link_{cap}_Elbow_to_Forearm", q_map_deg, base_link=DEFAULT_BASE_LINK)[:3, 3].copy()
    p_fa = urdf_kin.fk(f"Link_{cap}_Forearm_to_Wrist_Upper", q_map_deg, base_link=DEFAULT_BASE_LINK)[:3, 3].copy()
    return p_elb, p_fa


def solve_urdf_model_posture(
    cfg: RobotPostureConfig,
    target: RobotObservation,
    *,
    max_arm_ik_pos_err_mm: float = 1.0,
    max_arm_ik_rot_err_deg: float = 0.5,
) -> UrdfModelPostureSolution:
    """求解 AutoLife 3D URDF 模型完整全身关节角（``urdf_cad`` + ``Bimanual7DofArmIK`` + 肘部防穿模零空间优选）。"""
    from robot_kinematics import (
        Bimanual7DofArmIK,
        Bimanual7DofArmSpec,
        load_urdf_kinematics,
    )

    target = validate_observation_numerics(target)
    if target.leg_waist_deg is None or target.neck_deg is None:
        raise ValueError("URDF preview requires leg_waist_deg and neck_deg.")
    ak = cfg.autolife_kinematics
    ip = cfg.initial_posture_solver
    model_exts = cfg.active_autolife_model_extrinsics
    wrists = {s: pose_to_se3(*target.get_arm_pose(s)) for s in ("left", "right")}
    lw_dict = dict(zip(AUTOLIFE_LEG_WAIST_JOINTS, target.leg_waist_deg))
    base_q_deg = {**lw_dict, **dict(zip(AUTOLIFE_NECK_JOINTS, target.neck_deg))}
    for name, angle in base_q_deg.items():
        key = "Joint_Neck_Pitch_model" if name == "Joint_Neck_Pitch" else name
        bound_scalar(angle, *ak.joint_limits_deg[key], name=key)
    T_B_head_link = ak.body_fk(target.leg_waist_deg, target.neck_deg)
    T_B_Ch = T_B_head_link @ model_exts["head"].T_parent_from_optical
    knee = ak.body_fk(target.leg_waist_deg, target.neck_deg, stop_at_joint_origin="Joint_Knee")
    knee_clearance = ip.table_front_x_m - float(knee[0, 3]) - ip.knee_front_radius_m
    table_z = ip.table_height_m - ak.real_ground_z_offset_m

    ik_kwargs = make_autolife_bimanual_ik_spec_kwargs()
    ik_kwargs["urdf_path"] = ak.model_urdf_path
    ik_kwargs["default_rest_deg"] = ip.model_arm_rest_deg
    ik = Bimanual7DofArmIK(
        Bimanual7DofArmSpec(**ik_kwargs),
        neck_deg=target.neck_deg,
        base_body_joints_deg=lw_dict,
    )
    T_B_Ch_urdf = ik.head_camera_pose()
    parity = se3_error(T_B_Ch, T_B_Ch_urdf)
    if parity["pos_err_mm"] > 0.1 or parity["rot_err_deg"] > 0.01:
        raise ValueError(
            "URDF independent head camera FK disagrees with active model extrinsic "
            f"(pos_err={parity['pos_err_mm']:.4f}mm, rot_err={parity['rot_err_deg']:.4f}deg)."
        )

    urdf_kin = load_urdf_kinematics(ak.model_urdf_path)
    arm_joints_deg: dict[str, np.ndarray] = {}
    arm_pos_err_mm: dict[str, float] = {}
    arm_rot_err_deg: dict[str, float] = {}
    T_B_wrist_ach: dict[str, np.ndarray] = {}
    T_B_E_ach: dict[str, np.ndarray] = {}
    T_B_wrist_cam: dict[str, np.ndarray] = {}
    wrist_cam_angles: dict[str, tuple[float, float, float]] = {}
    elbow_pos_m: dict[str, np.ndarray] = {}
    elbow_table_clearance_m: dict[str, float] = {}
    elbow_bend_deg: dict[str, float] = {}
    collision_warnings: list[str] = []

    if knee_clearance < 0.0:
        collision_warnings.append(
            f"knee_under_table(clearance={knee_clearance * 100.0:.1f}cm)"
        )

    def _eval_arm_clearance(
        side: str, q_vec: np.ndarray
    ) -> tuple[np.ndarray, float, float, float, float]:
        p_elb, p_fa = _eval_urdf_arm_elbow_forearm_pos(
            urdf_kin, base_q_deg, ik.arm_joint_names(side), side, q_vec
        )
        tbl_clr = min(
            float(p_elb[2]) - ip.elbow_link_radius_m,
            float(p_fa[2]) - 0.5 * ip.elbow_link_radius_m,
        ) - table_z
        lat_y = float(p_elb[1]) if side == "left" else -float(p_elb[1])
        bend = abs(math.degrees(float(q_vec[3])))
        viol = (
            max(0.0, ip.min_elbow_table_clearance_m - tbl_clr) * 10.0
            + max(0.0, ip.min_elbow_torso_lateral_y_m - lat_y) * 5.0
            + max(0.0, bend - ip.max_elbow_bend_deg) * 0.05
        )
        return p_elb, tbl_clr, lat_y, bend, viol

    for side, slot in (("left", "left_wrist"), ("right", "right_wrist")):
        q_rad, T_ach, pe_mm, re_deg = ik.solve_initial(side, wrists[side])
        if float(pe_mm) > max_arm_ik_pos_err_mm or float(re_deg) > max_arm_ik_rot_err_deg:
            raise ValueError(
                f"URDF 7-DOF IK failed to converge for {side!r} arm: "
                f"pos_err={float(pe_mm):.4f}mm (max {max_arm_ik_pos_err_mm}mm), "
                f"rot_err={float(re_deg):.4f}deg (max {max_arm_ik_rot_err_deg}deg)."
            )
        p_elb, tbl_clr, lat_y, bend, viol = _eval_arm_clearance(side, q_rad)

        # 仅在肘部越界时搜索同一双腕目标的其他关节解。
        if viol > 0.0:
            lo, hi = ik.joint_limits_rad(side)
            sgn = 1.0 if side == "left" else -1.0
            best_tuple = (
                viol,
                -min(tbl_clr, lat_y - ip.min_elbow_torso_lateral_y_m),
                q_rad,
                T_ach,
                pe_mm,
                re_deg,
                p_elb,
                tbl_clr,
                lat_y,
                bend,
            )
            for sr_deg in (-15.0, 15.0, 45.0):
                for ur_deg in (20.0, 45.0, 65.0):
                    sd = np.radians(
                        np.array(
                            [-10.0 * sgn, -sr_deg * sgn, ur_deg * sgn, 85.0 * sgn, 0.0, -25.0 * sgn, 0.0],
                            dtype=np.float64,
                        )
                    )
                    sd = np.clip(sd, lo + 0.02, hi - 0.02)
                    q_try, T_try, pe_try, re_try = ik.solve_ik(
                        side,
                        wrists[side],
                        sd,
                        max_iter=180,
                        damping=0.008,
                        w_posture=0.002,
                        w_limit=0.005,
                    )
                    swivel_pos_cap = min(max_arm_ik_pos_err_mm, max(0.10, float(pe_mm) * 2.0))
                    swivel_rot_cap = min(max_arm_ik_rot_err_deg, max(0.02, float(re_deg) * 2.0))
                    if float(pe_try) > swivel_pos_cap or float(re_try) > swivel_rot_cap:
                        continue
                    pe_b, tc_b, ly_b, bd_b, vl_b = _eval_arm_clearance(side, q_try)
                    cand_tuple = (
                        vl_b,
                        -min(tc_b, ly_b - ip.min_elbow_torso_lateral_y_m),
                        q_try,
                        T_try,
                        pe_try,
                        re_try,
                        pe_b,
                        tc_b,
                        ly_b,
                        bd_b,
                    )
                    if cand_tuple[:2] < best_tuple[:2]:
                        best_tuple = cand_tuple
            _, _, q_rad, T_ach, pe_mm, re_deg, p_elb, tbl_clr, lat_y, bend = best_tuple

        if tbl_clr < ip.min_elbow_table_clearance_m:
            collision_warnings.append(
                f"{side}_elbow_low(clearance={tbl_clr * 100.0:.1f}cm<{ip.min_elbow_table_clearance_m * 100.0:.1f}cm)"
            )
        if lat_y < ip.min_elbow_torso_lateral_y_m:
            collision_warnings.append(
                f"{side}_elbow_inward(|Y|={lat_y * 100.0:.1f}cm<{ip.min_elbow_torso_lateral_y_m * 100.0:.1f}cm)"
            )
        if bend > ip.max_elbow_bend_deg:
            collision_warnings.append(
                f"{side}_elbow_overbent({bend:.1f}deg>{ip.max_elbow_bend_deg:.1f}deg)"
            )

        arm_joints_deg[side] = np.degrees(q_rad)
        arm_pos_err_mm[side] = float(pe_mm)
        arm_rot_err_deg[side] = float(re_deg)
        T_B_wrist_ach[side] = T_ach
        T_B_E_ach[side] = T_ach @ ak.T_wrist_from_e_star(side, cfg.gripper_reference)
        T_cam = T_ach @ model_exts[slot].T_parent_from_optical
        T_B_wrist_cam[side] = T_cam
        wrist_cam_angles[side] = rotmat_to_optical_angles_deg(T_cam[:3, :3])
        elbow_pos_m[side] = p_elb
        elbow_table_clearance_m[side] = tbl_clr
        elbow_bend_deg[side] = bend

    gm = build_gripper_mapper(cfg)
    grip_01 = {s: target.get_gripper_01(s) for s in ("left", "right")}
    grip_deg = {side: gm.autolife.gripper_01_to_motor_deg(grip_01[side]) for side in ("left", "right")}

    mean_tip_floor_z = 0.5 * float(T_B_E_ach["left"][2, 3] + T_B_E_ach["right"][2, 3])
    min_tip_clearance = float(
        min(T_B_E_ach["left"][2, 3], T_B_E_ach["right"][2, 3]) - table_z
    )
    mean_wrist_x = 0.5 * float(T_B_wrist_ach["left"][0, 3] + T_B_wrist_ach["right"][0, 3])
    tip_sep = float(np.linalg.norm(T_B_E_ach["left"][:3, 3] - T_B_E_ach["right"][:3, 3]))
    wrist_sep = float(np.linalg.norm(T_B_wrist_ach["left"][:3, 3] - T_B_wrist_ach["right"][:3, 3]))
    ws_min_eff = ak.ws_min_m.copy()
    ws_min_eff[2] = max(float(ws_min_eff[2]), float(table_z))
    within_ws = all(
        bool(
            np.all(T_B_wrist_ach[s][:3, 3] >= ws_min_eff - 1e-9)
            and np.all(T_B_wrist_ach[s][:3, 3] <= ak.ws_max_m + 1e-9)
        )
        for s in ("left", "right")
    )
    clears_table = True
    for side, tip in T_B_E_ach.items():
        clearance = lowest_fingertip_z(tip[:3, 3], T_B_wrist_ach[side][:3, :3]) - table_z
        if clearance < -1e-9:
            clears_table = False
            collision_warnings.append(f"{side}_distal_or_tip_low(clearance={clearance * 1000:.2f}mm)")
    clears_sep = min(tip_sep, wrist_sep) >= ak.min_bimanual_tip_sep_m - 1e-9
    collision_free = bool(within_ws and clears_table and clears_sep and len(collision_warnings) == 0)

    return UrdfModelPostureSolution(
        urdf_path=ak.model_urdf_path,
        extrinsic_preset=cfg.autolife_model_extrinsic_preset,
        leg_waist_deg=lw_dict,
        leg_waist_vec_deg=target.leg_waist_deg,
        neck_deg=target.neck_deg,
        arm_joints_deg=arm_joints_deg,
        arm_ik_pos_err_mm=arm_pos_err_mm,
        arm_ik_rot_err_deg=arm_rot_err_deg,
        T_B_head_link=T_B_head_link,
        T_B_Ch=T_B_Ch,
        head_optical_angles_deg=rotmat_to_optical_angles_deg(T_B_Ch[:3, :3]),
        urdf_head_cam_fk_parity_pos_mm=parity["pos_err_mm"],
        urdf_head_cam_fk_parity_rot_deg=parity["rot_err_deg"],
        T_B_E=T_B_E_ach,
        T_B_wrist_target=wrists,
        T_B_wrist_achieved=T_B_wrist_ach,
        T_B_wrist_cam=T_B_wrist_cam,
        wrist_cam_optical_angles_deg=wrist_cam_angles,
        gripper_01=grip_01,
        gripper_motor_deg=grip_deg,
        mean_fingertip_floor_z_m=mean_tip_floor_z + ak.real_ground_z_offset_m,
        min_fingertip_table_clearance_m=min_tip_clearance,
        knee_front_clearance_to_table_m=knee_clearance,
        elbow_pos_m=elbow_pos_m,
        elbow_table_clearance_m=elbow_table_clearance_m,
        elbow_bend_deg=elbow_bend_deg,
        collision_free=collision_free,
        collision_warnings=tuple(collision_warnings),
        mean_wrist_x_m=mean_wrist_x,
        bimanual_tip_sep_m=tip_sep,
        bimanual_wrist_sep_m=wrist_sep,
        within_workspace=within_ws,
        clears_table=clears_table,
        clears_bimanual_sep=clears_sep,
    )
