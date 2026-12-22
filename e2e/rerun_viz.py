"""Rerun 3D AutoLife 310 全臂+4连杆夹爪交互回放台与四组曲线多标签页 `.rrd` 生成器（100% 纯 ASCII）。

Rerun / OpenCV 按需延迟导入，保持纯 NumPy 核心零图形依赖。
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from e2e.dataset_loader import DATASET_NATIVE_FPS, decode_lerobot_camera_frames
from e2e.kinematics import AUTOLIFE_LEG_WAIST_JOINTS, AutolifeGripperKinematics
from e2e.metrics import verify_quat_stream_continuity
from e2e.validation import assert_pure_ascii, parse_finite_vec, req_finite_float, req_strict_int
from stage_2 import se3_alignment as s23
from stage_4 import state_camera as s4
from stage_5 import ArmSide, VALID_ARM_SIDES

__all__ = [
    "generate_stage_1_to_5_rerun",
]

# 静态时间序列样式（100% 纯 ASCII，四组曲线配色清晰区分 Raw vs Processed）
_SERIES_SPECS: tuple[tuple[str, str, list[int], float], ...] = (
    # Tab 1A: Raw World/Base XYZ (Right arm X/Y/Z as representative)
    ("curves/tab1_raw_xyz/1_raw_pika_R_x", "1_raw_pika_R_X_W", [255, 110, 110], 1.8),
    ("curves/tab1_raw_xyz/1_raw_pika_R_y", "1_raw_pika_R_Y_W", [255, 175, 90], 1.8),
    ("curves/tab1_raw_xyz/1_raw_pika_R_z", "1_raw_pika_R_Z_W", [255, 225, 100], 1.8),
    ("curves/tab1_raw_xyz/2_raw_auto_R_x", "2_raw_auto_R_X_B", [85, 175, 255], 1.8),
    ("curves/tab1_raw_xyz/2_raw_auto_R_y", "2_raw_auto_R_Y_B", [120, 230, 255], 1.8),
    ("curves/tab1_raw_xyz/2_raw_auto_R_z", "2_raw_auto_R_Z_B", [185, 140, 255], 1.8),
    # Tab 1B / 2B: Processed Stage 2-3 E* Translation Step (mm)
    ("curves/tab1_proc_estar_dp/3_proc_pika_R_dx", "3_proc_pika_R_dX", [255, 100, 100], 2.6),
    ("curves/tab1_proc_estar_dp/3_proc_pika_R_dy", "3_proc_pika_R_dY", [70, 230, 110], 2.6),
    ("curves/tab1_proc_estar_dp/3_proc_pika_R_dz", "3_proc_pika_R_dZ", [80, 160, 255], 2.6),
    ("curves/tab1_proc_estar_dp/4_proc_auto_R_dx", "4_proc_auto_R_dX", [255, 220, 70], 1.4),
    ("curves/tab1_proc_estar_dp/4_proc_auto_R_dy", "4_proc_auto_R_dY", [235, 115, 255], 1.4),
    ("curves/tab1_proc_estar_dp/4_proc_auto_R_dz", "4_proc_auto_R_dZ", [90, 245, 245], 1.4),
    # Tab 1C: Raw Gripper (Pika mm vs AutoLife Motor deg)
    ("curves/tab1_raw_gripper/1_raw_pika_L_mm", "1_raw_pika_L_mm", [255, 150, 80], 2.0),
    ("curves/tab1_raw_gripper/1_raw_pika_R_mm", "1_raw_pika_R_mm", [255, 95, 95], 2.0),
    ("curves/tab1_raw_gripper/2_raw_auto_L_deg", "2_raw_auto_L_deg", [80, 200, 255], 2.0),
    ("curves/tab1_raw_gripper/2_raw_auto_R_deg", "2_raw_auto_R_deg", [190, 120, 255], 2.0),
    # Tab 1D: Processed Gripper [0..1]
    ("curves/tab1_proc_gripper/3_proc_pika_L_g01", "3_proc_pika_L_g01", [55, 235, 110], 2.8),
    ("curves/tab1_proc_gripper/4_proc_auto_L_g01", "4_proc_auto_L_g01", [255, 225, 70], 1.4),
    ("curves/tab1_proc_gripper/3_proc_pika_R_g01", "3_proc_pika_R_g01", [235, 85, 235], 2.8),
    ("curves/tab1_proc_gripper/4_proc_auto_R_g01", "4_proc_auto_R_g01", [80, 240, 250], 1.4),
    # Tab 2A: Raw Local Trans Step (mm)
    ("curves/tab2_raw_local_dp/1_raw_pika_R_dy", "1_raw_pika_R_dY", [70, 230, 110], 2.0),
    ("curves/tab2_raw_local_dp/1_raw_pika_R_dz", "1_raw_pika_R_dZ", [80, 160, 255], 2.0),
    ("curves/tab2_raw_local_dp/2_raw_auto_R_dy", "2_raw_auto_R_dY", [255, 140, 60], 2.0),
    ("curves/tab2_raw_local_dp/2_raw_auto_R_dz", "2_raw_auto_R_dZ", [245, 90, 210], 2.0),
    # Tab 2C: Raw Local Rot Step (deg)
    ("curves/tab2_raw_local_dr/1_raw_pika_R_dp", "1_raw_pika_R_dPitch", [70, 230, 110], 2.0),
    ("curves/tab2_raw_local_dr/1_raw_pika_R_dy", "1_raw_pika_R_dYaw", [80, 160, 255], 2.0),
    ("curves/tab2_raw_local_dr/2_raw_auto_R_dp", "2_raw_auto_R_dPitch", [255, 140, 60], 2.0),
    ("curves/tab2_raw_local_dr/2_raw_auto_R_dy", "2_raw_auto_R_dYaw", [245, 90, 210], 2.0),
    # Tab 2D: Processed E* Rot Step (deg)
    ("curves/tab2_proc_estar_dr/3_proc_pika_R_dp", "3_proc_pika_R_dPitch", [70, 230, 110], 2.6),
    ("curves/tab2_proc_estar_dr/3_proc_pika_R_dy", "3_proc_pika_R_dYaw", [80, 160, 255], 2.6),
    ("curves/tab2_proc_estar_dr/4_proc_auto_R_dp", "4_proc_auto_R_dPitch", [255, 220, 70], 1.4),
    ("curves/tab2_proc_estar_dr/4_proc_auto_R_dy", "4_proc_auto_R_dYaw", [90, 245, 245], 1.4),
    # Tab 3A: Stage 4 Cam C XYZ (m)
    ("curves/tab3_proc_cam_xyz/3_proc_pika_R_x", "3_proc_pika_R_xC", [255, 95, 95], 2.6),
    ("curves/tab3_proc_cam_xyz/3_proc_pika_R_y", "3_proc_pika_R_yC", [70, 230, 110], 2.6),
    ("curves/tab3_proc_cam_xyz/3_proc_pika_R_z", "3_proc_pika_R_zC", [80, 160, 255], 2.6),
    ("curves/tab3_proc_cam_xyz/4_proc_auto_R_x", "4_proc_auto_R_xC", [255, 220, 70], 1.4),
    ("curves/tab3_proc_cam_xyz/4_proc_auto_R_y", "4_proc_auto_R_yC", [235, 115, 255], 1.4),
    ("curves/tab3_proc_cam_xyz/4_proc_auto_R_z", "4_proc_auto_R_zC", [90, 245, 245], 1.4),
    # Tab 3B: Stage 4 Inter-Hand H_t XYZ (m)
    ("curves/tab3_proc_inter_hand/3_proc_pika_H_x", "3_proc_pika_Hx", [255, 95, 95], 2.6),
    ("curves/tab3_proc_inter_hand/3_proc_pika_H_y", "3_proc_pika_Hy", [70, 230, 110], 2.6),
    ("curves/tab3_proc_inter_hand/3_proc_pika_H_z", "3_proc_pika_Hz", [80, 160, 255], 2.6),
    ("curves/tab3_proc_inter_hand/4_proc_auto_H_x", "4_proc_auto_Hx", [255, 220, 70], 1.4),
    ("curves/tab3_proc_inter_hand/4_proc_auto_H_y", "4_proc_auto_Hy", [235, 115, 255], 1.4),
    ("curves/tab3_proc_inter_hand/4_proc_auto_H_z", "4_proc_auto_Hz", [90, 245, 245], 1.4),
    # Tab 3C & 3D: Stage 4 Cam C RPY (deg)
    ("curves/tab3_proc_cam_rpy_l/3_pika_r", "3_pika_L_Roll", [255, 95, 95], 2.6),
    ("curves/tab3_proc_cam_rpy_l/3_pika_p", "3_pika_L_Pitch", [70, 230, 110], 2.6),
    ("curves/tab3_proc_cam_rpy_l/3_pika_y", "3_pika_L_Yaw", [80, 160, 255], 2.6),
    ("curves/tab3_proc_cam_rpy_l/4_auto_r", "4_auto_L_Roll", [255, 220, 70], 1.4),
    ("curves/tab3_proc_cam_rpy_l/4_auto_p", "4_auto_L_Pitch", [235, 115, 255], 1.4),
    ("curves/tab3_proc_cam_rpy_l/4_auto_y", "4_auto_L_Yaw", [90, 245, 245], 1.4),
    ("curves/tab3_proc_cam_rpy_r/3_pika_r", "3_pika_R_Roll", [255, 95, 95], 2.6),
    ("curves/tab3_proc_cam_rpy_r/3_pika_p", "3_pika_R_Pitch", [70, 230, 110], 2.6),
    ("curves/tab3_proc_cam_rpy_r/3_pika_y", "3_pika_R_Yaw", [80, 160, 255], 2.6),
    ("curves/tab3_proc_cam_rpy_r/4_auto_r", "4_auto_R_Roll", [255, 220, 70], 1.4),
    ("curves/tab3_proc_cam_rpy_r/4_auto_p", "4_auto_R_Pitch", [235, 115, 255], 1.4),
    ("curves/tab3_proc_cam_rpy_r/4_auto_y", "4_auto_R_Yaw", [90, 245, 245], 1.4),
    # Tab 4: Stage 5 ROS2 Quaternions, Gripper Motor & IK Err
    ("metrics/quat_left/qx", "L_qx", [245, 85, 85], 2.0),
    ("metrics/quat_left/qy", "L_qy", [70, 225, 110], 2.0),
    ("metrics/quat_left/qz", "L_qz", [75, 155, 255], 2.0),
    ("metrics/quat_left/qw", "L_qw", [245, 210, 70], 2.0),
    ("metrics/quat_right/qx", "R_qx", [245, 85, 85], 2.0),
    ("metrics/quat_right/qy", "R_qy", [70, 225, 110], 2.0),
    ("metrics/quat_right/qz", "R_qz", [75, 155, 255], 2.0),
    ("metrics/quat_right/qw", "R_qw", [245, 210, 70], 2.0),
    ("metrics/gripper_motor_deg/left", "L_motor_deg", [55, 235, 110], 2.0),
    ("metrics/gripper_motor_deg/right", "R_motor_deg", [235, 85, 235], 2.0),
    ("metrics/ik_err_mm/left", "L_ik_pos_err_mm", [55, 235, 110], 2.0),
    ("metrics/ik_err_mm/right", "R_ik_pos_err_mm", [235, 85, 235], 2.0),
)


def _build_blueprint(rrb: Any, *, ref_name: str, flips_l: int, flips_r: int, has_video: bool) -> Any:
    """构建 100% 纯 ASCII 的 Rerun 3D + 相机 + 4-Tab 曲线布局。"""
    t_3d = assert_pure_ascii(f"AutoLife 310 3D URDF (Stage 2-5 Closed-Loop, {ref_name})", "t_3d")
    t_head = assert_pure_ascii("Head RGB (base_0_rgb)", "t_head")
    t_lw = assert_pure_ascii("Left Wrist RGB", "t_lw")
    t_rw = assert_pure_ascii("Right Wrist RGB", "t_rw")

    tab1 = rrb.Vertical(
        rrb.Horizontal(
            rrb.TimeSeriesView(
                origin="curves/tab1_raw_xyz",
                name=assert_pure_ascii("1A. RAW XYZ [Unprocessed: Pika W vs AutoLife B] (m)"),
            ),
            rrb.TimeSeriesView(
                origin="curves/tab1_proc_estar_dp",
                name=assert_pure_ascii("1B. PROCESSED Stage 2-3 E* Step [Pika vs AutoLife] (mm)"),
            ),
        ),
        rrb.Horizontal(
            rrb.TimeSeriesView(
                origin="curves/tab1_raw_gripper",
                name=assert_pure_ascii("1C. RAW Gripper [Pika mm vs AutoLife Motor deg]"),
            ),
            rrb.TimeSeriesView(
                origin="curves/tab1_proc_gripper",
                name=assert_pure_ascii("1D. PROCESSED Gripper [Pika g01 vs AutoLife g01]"),
            ),
        ),
        name=assert_pure_ascii("1. 4-Curve Overview (Raw vs Processed)"),
    )
    tab2 = rrb.Vertical(
        rrb.Horizontal(
            rrb.TimeSeriesView(
                origin="curves/tab2_raw_local_dp",
                name=assert_pure_ascii("2A. RAW Local Trans Step [Pika vs AutoLife Wrist] (mm)"),
            ),
            rrb.TimeSeriesView(
                origin="curves/tab1_proc_estar_dp",
                name=assert_pure_ascii("2B. PROCESSED E* Trans Step [Pika vs AutoLife] (mm)"),
            ),
        ),
        rrb.Horizontal(
            rrb.TimeSeriesView(
                origin="curves/tab2_raw_local_dr",
                name=assert_pure_ascii("2C. RAW Local Rot Step [Rx(+90) Swapped] (deg)"),
            ),
            rrb.TimeSeriesView(
                origin="curves/tab2_proc_estar_dr",
                name=assert_pure_ascii("2D. PROCESSED E* Rot Step [Aligned] (deg)"),
            ),
        ),
        name=assert_pure_ascii("2. Stage 2 Proof (Raw Wrist vs E*)"),
    )
    tab3 = rrb.Vertical(
        rrb.Horizontal(
            rrb.TimeSeriesView(
                origin="curves/tab3_proc_cam_xyz",
                name=assert_pure_ascii("3A. PROCESSED Stage 4 Cam C XYZ [Pika vs AutoLife] (m)"),
            ),
            rrb.TimeSeriesView(
                origin="curves/tab3_proc_inter_hand",
                name=assert_pure_ascii("3B. PROCESSED Stage 4 Inter-Hand H_t [Pika vs AutoLife] (m)"),
            ),
        ),
        rrb.Horizontal(
            rrb.TimeSeriesView(
                origin="curves/tab3_proc_cam_rpy_l",
                name=assert_pure_ascii("3C. PROCESSED Stage 4 Left RPY in C [Pika vs AutoLife] (deg)"),
            ),
            rrb.TimeSeriesView(
                origin="curves/tab3_proc_cam_rpy_r",
                name=assert_pure_ascii("3D. PROCESSED Stage 4 Right RPY in C [Pika vs AutoLife] (deg)"),
            ),
        ),
        name=assert_pure_ascii("3. Stage 4 Proof (Cam C & Inter-Hand)"),
    )
    tab4 = rrb.Vertical(
        rrb.Horizontal(
            rrb.TimeSeriesView(
                origin="metrics/quat_left",
                name=assert_pure_ascii(f"4A. Stage 5 ROS2 Quat Left (flips={flips_l})"),
            ),
            rrb.TimeSeriesView(
                origin="metrics/quat_right",
                name=assert_pure_ascii(f"4B. Stage 5 ROS2 Quat Right (flips={flips_r})"),
            ),
        ),
        rrb.Horizontal(
            rrb.TimeSeriesView(
                origin="metrics/gripper_motor_deg",
                name=assert_pure_ascii("4C. Stage 5 Gripper Motor [0=Open, 360=Closed deg]"),
            ),
            rrb.TimeSeriesView(
                origin="metrics/ik_err_mm",
                name=assert_pure_ascii("4D. 7-DOF URDF IK Tracking Error (mm)"),
            ),
        ),
        name=assert_pure_ascii("4. Stage 5 Proof (ROS2 Quats & IK)"),
    )

    right_rows: list[Any] = []
    if has_video:
        right_rows.append(
            rrb.Horizontal(
                rrb.Spatial2DView(origin="video/head_rgb", name=t_head),
                rrb.Vertical(
                    rrb.Spatial2DView(origin="video/left_wrist_rgb", name=t_lw),
                    rrb.Spatial2DView(origin="video/right_wrist_rgb", name=t_rw),
                ),
                column_shares=[3, 2],
            )
        )
    right_rows.append(rrb.Tabs(tab1, tab2, tab3, tab4))

    return rrb.Blueprint(
        rrb.Horizontal(
            rrb.Spatial3DView(origin="autolife", name=t_3d),
            rrb.Vertical(*right_rows, row_shares=[3, 5] if has_video else [1]),
            column_shares=[5, 6],
        ),
        collapse_panels=True,
    )


def _log_static_scene(
    rr: Any,
    rec: Any,
    urdf_tree: Any,
    T_B_C: np.ndarray,
    ws_min: np.ndarray,
    ws_max: np.ndarray,
) -> None:
    """记录静态 URDF、序列样式、前额相机光学系 C_robot 与 Stage 5 安全工作空间线框。"""
    urdf_tree.log_urdf_to_recording(rec)
    rec.log("autolife", rr.ViewCoordinates.RIGHT_HAND_Z_UP, static=True)

    for path_s, name_s, rgb, width in _SERIES_SPECS:
        rec.log(
            path_s,
            rr.SeriesLines(colors=[rgb], names=[assert_pure_ascii(name_s, path_s)], widths=[width]),
            static=True,
        )

    p_cam, R_cam = T_B_C[:3, 3], T_B_C[:3, :3]
    rec.log(
        "autolife/head_camera/C_robot_axes",
        rr.CoordinateFrame("autolife/Link_Zero_Point"),
        rr.Arrows3D(
            origins=[p_cam.tolist()] * 3,
            vectors=[(R_cam[:, 0] * 0.12).tolist(), (R_cam[:, 1] * 0.12).tolist(), (R_cam[:, 2] * 0.12).tolist()],
            colors=[[255, 60, 60], [50, 230, 90], [60, 150, 255]],
            labels=[assert_pure_ascii("C_+X_Right"), assert_pure_ascii("C_+Y_Down"), assert_pure_ascii("C_+Z_Fwd")],
            radii=0.0035,
        ),
        static=True,
    )
    x0, y0, z0 = [float(v) for v in ws_min]
    x1, y1, z1 = [float(v) for v in ws_max]
    bc = [
        [x0, y0, z0], [x1, y0, z0], [x1, y1, z0], [x0, y1, z0],
        [x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1],
    ]
    box_strips = [
        [bc[0], bc[1], bc[2], bc[3], bc[0]],
        [bc[4], bc[5], bc[6], bc[7], bc[4]],
        [bc[0], bc[4]], [bc[1], bc[5]], [bc[2], bc[6]], [bc[3], bc[7]],
    ]
    rec.log(
        "autolife/stage5_safety_box",
        rr.CoordinateFrame("autolife/Link_Zero_Point"),
        rr.LineStrips3D(strips=box_strips, colors=[[230, 200, 70]] * len(box_strips), radii=[0.0018] * len(box_strips)),
        static=True,
    )

    for side in VALID_ARM_SIDES:
        rec.log(f"autolife/e_star/{side}_axes", rr.CoordinateFrame("autolife/Link_Zero_Point"), static=True)
        for tname in ("fingertip_trail", "wrist_trail"):
            rec.log(f"autolife/trails/{side}_{tname}", rr.CoordinateFrame("autolife/Link_Zero_Point"), static=True)


def _log_four_curve_scalars(rr: Any, rec: Any, four_curves: Mapping[str, Any], task_f: int) -> None:
    """按任务帧号记录 Tab 1-3 的 4 组对比曲线标量。"""
    fc_l = four_curves["left"]
    fc_r = four_curves["right"]
    fc_hl = four_curves["inter_hand_pika_xyz_m"]
    fc_ha = four_curves["inter_hand_autolife_xyz_m"]

    for ax_i, ax_c in enumerate(("x", "y", "z")):
        rec.log(f"curves/tab1_raw_xyz/1_raw_pika_R_{ax_c}", rr.Scalars(float(fc_r["raw_pika_world_xyz_m"][task_f, ax_i])))
        rec.log(f"curves/tab1_raw_xyz/2_raw_auto_R_{ax_c}", rr.Scalars(float(fc_r["raw_autolife_base_xyz_m"][task_f, ax_i])))
        rec.log(f"curves/tab1_proc_estar_dp/3_proc_pika_R_d{ax_c}", rr.Scalars(float(fc_r["proc_pika_estar_dp_mm"][task_f, ax_i])))
        rec.log(f"curves/tab1_proc_estar_dp/4_proc_auto_R_d{ax_c}", rr.Scalars(float(fc_r["proc_autolife_estar_dp_mm"][task_f, ax_i])))
        rec.log(f"curves/tab3_proc_cam_xyz/3_proc_pika_R_{ax_c}", rr.Scalars(float(fc_r["proc_pika_cam_xyz_m"][task_f, ax_i])))
        rec.log(f"curves/tab3_proc_cam_xyz/4_proc_auto_R_{ax_c}", rr.Scalars(float(fc_r["proc_autolife_cam_xyz_m"][task_f, ax_i])))
        rec.log(f"curves/tab3_proc_inter_hand/3_proc_pika_H_{ax_c}", rr.Scalars(float(fc_hl[task_f, ax_i])))
        rec.log(f"curves/tab3_proc_inter_hand/4_proc_auto_H_{ax_c}", rr.Scalars(float(fc_ha[task_f, ax_i])))

    rec.log("curves/tab1_raw_gripper/1_raw_pika_L_mm", rr.Scalars(float(fc_l["raw_pika_gripper_mm"][task_f])))
    rec.log("curves/tab1_raw_gripper/1_raw_pika_R_mm", rr.Scalars(float(fc_r["raw_pika_gripper_mm"][task_f])))
    rec.log("curves/tab1_raw_gripper/2_raw_auto_L_deg", rr.Scalars(float(fc_l["raw_autolife_motor_deg"][task_f])))
    rec.log("curves/tab1_raw_gripper/2_raw_auto_R_deg", rr.Scalars(float(fc_r["raw_autolife_motor_deg"][task_f])))

    rec.log("curves/tab1_proc_gripper/3_proc_pika_L_g01", rr.Scalars(float(fc_l["proc_pika_gripper_01"][task_f])))
    rec.log("curves/tab1_proc_gripper/4_proc_auto_L_g01", rr.Scalars(float(fc_l["proc_autolife_gripper_01"][task_f])))
    rec.log("curves/tab1_proc_gripper/3_proc_pika_R_g01", rr.Scalars(float(fc_r["proc_pika_gripper_01"][task_f])))
    rec.log("curves/tab1_proc_gripper/4_proc_auto_R_g01", rr.Scalars(float(fc_r["proc_autolife_gripper_01"][task_f])))

    rec.log("curves/tab2_raw_local_dp/1_raw_pika_R_dy", rr.Scalars(float(fc_r["raw_pika_local_dp_mm"][task_f, 1])))
    rec.log("curves/tab2_raw_local_dp/1_raw_pika_R_dz", rr.Scalars(float(fc_r["raw_pika_local_dp_mm"][task_f, 2])))
    rec.log("curves/tab2_raw_local_dp/2_raw_auto_R_dy", rr.Scalars(float(fc_r["raw_autolife_wrist_dp_mm"][task_f, 1])))
    rec.log("curves/tab2_raw_local_dp/2_raw_auto_R_dz", rr.Scalars(float(fc_r["raw_autolife_wrist_dp_mm"][task_f, 2])))

    rec.log("curves/tab2_raw_local_dr/1_raw_pika_R_dp", rr.Scalars(float(fc_r["raw_pika_local_dr_deg"][task_f, 1])))
    rec.log("curves/tab2_raw_local_dr/1_raw_pika_R_dy", rr.Scalars(float(fc_r["raw_pika_local_dr_deg"][task_f, 2])))
    rec.log("curves/tab2_raw_local_dr/2_raw_auto_R_dp", rr.Scalars(float(fc_r["raw_autolife_wrist_dr_deg"][task_f, 1])))
    rec.log("curves/tab2_raw_local_dr/2_raw_auto_R_dy", rr.Scalars(float(fc_r["raw_autolife_wrist_dr_deg"][task_f, 2])))

    rec.log("curves/tab2_proc_estar_dr/3_proc_pika_R_dp", rr.Scalars(float(fc_r["proc_pika_estar_dr_deg"][task_f, 1])))
    rec.log("curves/tab2_proc_estar_dr/3_proc_pika_R_dy", rr.Scalars(float(fc_r["proc_pika_estar_dr_deg"][task_f, 2])))
    rec.log("curves/tab2_proc_estar_dr/4_proc_auto_R_dp", rr.Scalars(float(fc_r["proc_autolife_estar_dr_deg"][task_f, 1])))
    rec.log("curves/tab2_proc_estar_dr/4_proc_auto_R_dy", rr.Scalars(float(fc_r["proc_autolife_estar_dr_deg"][task_f, 2])))

    for ax_i, ax_c in enumerate(("r", "p", "y")):
        rec.log(f"curves/tab3_proc_cam_rpy_l/3_pika_{ax_c}", rr.Scalars(float(fc_l["proc_pika_cam_rpy_deg"][task_f, ax_i])))
        rec.log(f"curves/tab3_proc_cam_rpy_l/4_auto_{ax_c}", rr.Scalars(float(fc_l["proc_autolife_cam_rpy_deg"][task_f, ax_i])))
        rec.log(f"curves/tab3_proc_cam_rpy_r/3_pika_{ax_c}", rr.Scalars(float(fc_r["proc_pika_cam_rpy_deg"][task_f, ax_i])))
        rec.log(f"curves/tab3_proc_cam_rpy_r/4_auto_{ax_c}", rr.Scalars(float(fc_r["proc_autolife_cam_rpy_deg"][task_f, ax_i])))


def _log_video_frame(
    rr: Any,
    cv2: Any,
    rec: Any,
    *,
    g_id: int,
    head_imgs: Mapping[int, np.ndarray],
    lw_imgs: Mapping[int, np.ndarray],
    rw_imgs: Mapping[int, np.ndarray],
    fs: Mapping[str, Any],
    preroll_only_mode: bool,
    idx_f: int,
    n_prep: int,
    ds_time_s: float,
    vid_task_idx: int,
    k_exec: int,
    jq_val: int,
    video_counts: dict[str, int],
) -> None:
    """绘制纯 ASCII HUD 并记录三路相机 JPEG 画面。"""
    if g_id in head_imgs:
        canvas = head_imgs[g_id].copy()
        if preroll_only_mode or idx_f < n_prep:
            hud = assert_pure_ascii(
                f"PRE-ROLL {idx_f:02d}/{n_prep:02d} ({ds_time_s:+4.1f}s) -> EP0 | "
                f"L:{fs['left']['motor_deg']:5.1f}deg ({fs['left']['gap_cm']:.1f}cm) "
                f"R:{fs['right']['motor_deg']:5.1f}deg ({fs['right']['gap_cm']:.1f}cm)",
                "video_hud",
            )
        else:
            chunk_no = max(0, (vid_task_idx - 1) // k_exec) if vid_task_idx > 0 else 0
            hud = assert_pure_ascii(
                f"TASK F{vid_task_idx:03d} ({vid_task_idx / DATASET_NATIVE_FPS:4.1f}s) C{chunk_no:02d} | "
                f"L:{fs['left']['motor_deg']:5.1f}deg ({fs['left']['gap_cm']:.1f}cm) "
                f"R:{fs['right']['motor_deg']:5.1f}deg ({fs['right']['gap_cm']:.1f}cm)",
                "video_hud",
            )
        cv2.rectangle(canvas, (0, 0), (canvas.shape[1], 28), (18, 22, 30), -1)
        cv2.putText(canvas, hud, (8, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (240, 246, 252), 1, cv2.LINE_AA)
        ok, buf = cv2.imencode(".jpg", canvas, [cv2.IMWRITE_JPEG_QUALITY, jq_val])
        if ok:
            rec.log("video/head_rgb", rr.EncodedImage(contents=buf.tobytes(), media_type="image/jpeg"))
            video_counts["head"] += 1

    wrist_q = max(1, min(jq_val, jq_val - 6)) if jq_val > 6 else jq_val
    for cam_tag, imgs_dict, ent in (
        ("left_wrist", lw_imgs, "video/left_wrist_rgb"),
        ("right_wrist", rw_imgs, "video/right_wrist_rgb"),
    ):
        if g_id in imgs_dict:
            ok, buf = cv2.imencode(".jpg", imgs_dict[g_id], [cv2.IMWRITE_JPEG_QUALITY, wrist_q])
            if ok:
                rec.log(ent, rr.EncodedImage(contents=buf.tobytes(), media_type="image/jpeg"))
                video_counts[cam_tag] += 1


def generate_stage_1_to_5_rerun(
    out_rrd: Path | str,
    trace: Mapping[str, Any],
    *,
    stride: int = 2,
    include_video: bool = True,
    jpeg_quality: int = 78,
) -> dict[str, Any]:
    """生成 AutoLife 310 全臂+夹爪 3D 验证台与 4 组曲线多标签页对比（100% 纯 ASCII，零告警）。"""
    import cv2
    import rerun as rr
    import rerun.blueprint as rrb

    st_val = req_strict_int(stride, "stride", min_val=1)
    jq_val = req_strict_int(jpeg_quality, "jpeg_quality", min_val=1, max_val=100)
    if not isinstance(include_video, bool):
        raise TypeError(f"include_video must be bool, got {type(include_video).__name__}")

    up = Path(trace["urdf_path"]).resolve()
    if not up.is_file():
        raise FileNotFoundError(f"AutoLife URDF not found: {up}")
    nk = parse_finite_vec(trace["neck_deg"], 3, "neck_deg")
    raw_extra = trace.get("extra_joints_deg")
    extra_joints_deg: dict[str, float] = {}
    if raw_extra is not None:
        if not isinstance(raw_extra, Mapping):
            raise ValueError("extra_joints_deg in trace must be a mapping.")
        allowed_body = set(AUTOLIFE_LEG_WAIST_JOINTS)
        for jname, jval in raw_extra.items():
            jn = str(jname)
            if jn not in allowed_body:
                raise ValueError(
                    f"extra_joints_deg in trace only permits revolute leg/waist joints {AUTOLIFE_LEG_WAIST_JOINTS}, got {jn!r}."
                )
            extra_joints_deg[jn] = req_finite_float(jval, f"extra_joints_deg[{jn!r}]")

    T_B_C = np.asarray(trace["T_B_C_robot"], dtype=np.float64)
    ws_min = np.asarray(trace["ws_min_m"], dtype=np.float64)
    ws_max = np.asarray(trace["ws_max_m"], dtype=np.float64)
    frame_states: list[dict[str, Any]] = trace["frame_states"]
    pub_eef: list[dict[str, list[float]]] = trace["published_eef_commands"]
    arm_joint_names: dict[ArmSide, tuple[str, ...]] = trace["arm_joint_names"]
    ref_name = str(trace["reference"])
    control_hz = float(trace["control_hz"])
    k_exec = int(trace["k_exec"])
    n_prep = req_strict_int(trace.get("preroll_steps", 0), "preroll_steps", min_val=0)
    raw_preroll_aborted = trace.get("preroll_aborted", False)
    if not isinstance(raw_preroll_aborted, bool):
        raise TypeError(
            f"trace['preroll_aborted'] must be strict bool, got {type(raw_preroll_aborted).__name__}: {raw_preroll_aborted!r}"
        )
    preroll_aborted_flag = raw_preroll_aborted
    if len(frame_states) < 1:
        raise ValueError("frame_states must contain at least 1 frame.")
    if not preroll_aborted_flag and n_prep >= len(frame_states):
        raise ValueError(f"preroll_steps={n_prep} must be < len(frame_states)={len(frame_states)}.")

    global_indices = np.asarray(trace["global_indices"], dtype=np.int64)
    dataset_dir: Path | None = trace.get("dataset_dir")
    four_curves: Mapping[str, Any] = trace["four_curves"]
    q_cont = trace.get("quat_continuity") or verify_quat_stream_continuity(pub_eef)

    out_path = Path(out_rrd).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)

    n_states = len(frame_states)
    preroll_only_mode = preroll_aborted_flag or n_prep >= n_states
    if preroll_only_mode:
        # 前置过渡中断/限幅导致未进入任务段：忠实回放已执行前置帧，绝不误标为任务第 0 帧或零时间戳
        prep_sample_idx = list(range(0, n_states, st_val))
        if prep_sample_idx[-1] != n_states - 1:
            prep_sample_idx.append(n_states - 1)
        task_local_idx: list[int] = []
        sample_idx = prep_sample_idx
    else:
        n_task_states = n_states - n_prep
        prep_sample_idx = list(range(0, n_prep, st_val)) if n_prep > 0 else []
        task_local_idx = list(range(0, n_task_states, st_val))
        if task_local_idx[-1] != n_task_states - 1:
            task_local_idx.append(n_task_states - 1)
        sample_idx = prep_sample_idx + [n_prep + k for k in task_local_idx]

    has_video = bool(include_video and dataset_dir is not None and (dataset_dir / "videos").is_dir())
    head_imgs: dict[int, np.ndarray] = {}
    lw_imgs: dict[int, np.ndarray] = {}
    rw_imgs: dict[int, np.ndarray] = {}
    if has_video and dataset_dir is not None:
        g_list = sorted({int(global_indices[max(0, i - n_prep)]) for i in sample_idx if max(0, i - n_prep) < len(global_indices)})
        head_imgs = decode_lerobot_camera_frames(dataset_dir, "base_0_rgb", g_list, resize_wh=(640, 480))
        lw_imgs = decode_lerobot_camera_frames(dataset_dir, "left_wrist_0_rgb", g_list, resize_wh=(320, 240))
        rw_imgs = decode_lerobot_camera_frames(dataset_dir, "right_wrist_0_rgb", g_list, resize_wh=(320, 240))
        has_video = len(head_imgs) > 0

    bp = _build_blueprint(
        rrb,
        ref_name=ref_name,
        flips_l=int(q_cont["left"]["sign_flips"]),
        flips_r=int(q_cont["right"]["sign_flips"]),
        has_video=has_video,
    )
    rec = rr.RecordingStream("stage_1_to_5_e2e_autolife")
    rec.save(out_path, default_blueprint=bp)

    urdf_tree = rr.urdf.UrdfTree.from_file_path(up, entity_path_prefix="autolife", frame_prefix="autolife/")
    _log_static_scene(rr, rec, urdf_tree, T_B_C, ws_min, ws_max)

    tip_trails: dict[ArmSide, list[list[float]]] = {"left": [], "right": []}
    wrist_trails: dict[ArmSide, list[list[float]]] = {"left": [], "right": []}
    video_counts = {"head": 0, "left_wrist": 0, "right_wrist": 0}
    urdf_joints_logged: set[str] = set()
    fc_n = int(four_curves["n_frames"])

    for seq_i, idx_f in enumerate(sample_idx):
        rec.set_time("frame", sequence=seq_i)
        if preroll_only_mode:
            ds_time_s = -float(max(n_prep, n_states) - idx_f) / control_hz
        elif idx_f < n_prep:
            ds_time_s = -float(n_prep - idx_f) / control_hz
        else:
            ds_time_s = float(idx_f - n_prep) / DATASET_NATIVE_FPS
        rec.set_time("dataset_time_s", duration=ds_time_s)
        rec.set_time("sim_time_s", duration=float(idx_f) / control_hz)
        fs = frame_states[idx_f]

        if seq_i == 0:
            # 同步实机下肢/腰部与颈部姿态关节（时间序列 frame=0 覆盖，杜绝静态重复 child_frame 告警）
            for jname in sorted(extra_joints_deg):
                ang_deg = extra_joints_deg[jname]
                if abs(ang_deg) > 1e-12:
                    rec.log(
                        f"autolife/anim_joints/{jname}",
                        urdf_tree.get_joint_by_name(jname).compute_transform(math.radians(ang_deg), clamp=False),
                    )
                    urdf_joints_logged.add(jname)
            for jname, ang_deg in zip(s4.AUTOLIFE_NECK_JOINTS, nk):
                if abs(float(ang_deg)) > 1e-12:
                    rec.log(
                        f"autolife/anim_joints/{jname}",
                        urdf_tree.get_joint_by_name(jname).compute_transform(math.radians(float(ang_deg)), clamp=False),
                    )
                    urdf_joints_logged.add(jname)

        for side in VALID_ARM_SIDES:
            sd = fs[side]
            for jname, qv in zip(arm_joint_names[side], np.asarray(sd["q_rad"], dtype=np.float64)):
                rec.log(
                    f"autolife/anim_joints/{jname}",
                    urdf_tree.get_joint_by_name(jname).compute_transform(float(qv), clamp=False),
                )
                urdf_joints_logged.add(jname)

            for jname, qv in AutolifeGripperKinematics.expand_mimic_joints_rad(side, float(sd["urdf_gripper_deg"])).items():
                rec.log(
                    f"autolife/anim_joints/{jname}",
                    urdf_tree.get_joint_by_name(jname).compute_transform(float(qv), clamp=False),
                )
                urdf_joints_logged.add(jname)

            T_w = np.asarray(sd["T_wrist"], dtype=np.float64)
            T_e = s23.autolife_wrist_to_canonical(T_w, side, reference=ref_name)
            p_e, R_e = T_e[:3, 3], T_e[:3, :3]
            cap_ch = side[0].upper()
            rec.log(
                f"autolife/e_star/{side}_axes",
                rr.Arrows3D(
                    origins=[p_e.tolist()] * 3,
                    vectors=[(R_e[:, 0] * 0.075).tolist(), (R_e[:, 1] * 0.075).tolist(), (R_e[:, 2] * 0.075).tolist()],
                    colors=[[255, 50, 50], [45, 235, 80], [50, 140, 255]],
                    labels=[
                        assert_pure_ascii(f"{cap_ch}_E*+X"),
                        assert_pure_ascii(f"{cap_ch}_E*+Y"),
                        assert_pure_ascii(f"{cap_ch}_E*+Z"),
                    ],
                    radii=0.003,
                ),
            )
            tip_trails[side].append(p_e.tolist())
            wrist_trails[side].append(T_w[:3, 3].tolist())
            if len(tip_trails[side]) >= 2:
                rec.log(
                    f"autolife/trails/{side}_fingertip_trail",
                    rr.LineStrips3D(
                        strips=[tip_trails[side]],
                        colors=[[55, 235, 110] if side == "left" else [235, 85, 235]],
                        radii=[0.0032],
                    ),
                )
                rec.log(
                    f"autolife/trails/{side}_wrist_trail",
                    rr.LineStrips3D(
                        strips=[wrist_trails[side]],
                        colors=[[40, 210, 245] if side == "left" else [255, 155, 50]],
                        radii=[0.0020],
                    ),
                )

            if idx_f == 0 or not pub_eef:
                q_cmd = np.asarray(sd["quat_xyzw"], dtype=np.float64)
            else:
                q_cmd = np.asarray(pub_eef[min(idx_f - 1, len(pub_eef) - 1)][f"quat_{side}_in_robot"], dtype=np.float64)
            rec.log(f"metrics/quat_{side}/qx", rr.Scalars(float(q_cmd[0])))
            rec.log(f"metrics/quat_{side}/qy", rr.Scalars(float(q_cmd[1])))
            rec.log(f"metrics/quat_{side}/qz", rr.Scalars(float(q_cmd[2])))
            rec.log(f"metrics/quat_{side}/qw", rr.Scalars(float(q_cmd[3])))
            rec.log(f"metrics/gripper_motor_deg/{side}", rr.Scalars(float(sd["motor_deg"])))
            rec.log(f"metrics/ik_err_mm/{side}", rr.Scalars(float(sd["pos_err_mm"])))

        if (not preroll_only_mode) and idx_f >= n_prep:
            task_f = idx_f - n_prep
            if task_f < fc_n:
                _log_four_curve_scalars(rr, rec, four_curves, task_f)

        vid_task_idx = 0 if preroll_only_mode else max(0, idx_f - n_prep)
        if has_video and vid_task_idx < len(global_indices):
            _log_video_frame(
                rr,
                cv2,
                rec,
                g_id=int(global_indices[vid_task_idx]),
                head_imgs=head_imgs,
                lw_imgs=lw_imgs,
                rw_imgs=rw_imgs,
                fs=fs,
                preroll_only_mode=preroll_only_mode,
                idx_f=idx_f,
                n_prep=n_prep,
                ds_time_s=ds_time_s,
                vid_task_idx=vid_task_idx,
                k_exec=k_exec,
                jq_val=jq_val,
                video_counts=video_counts,
            )

    rec.flush()
    rec.disconnect()
    size_mb = out_path.stat().st_size / (1024.0 * 1024.0)
    return {
        "rrd_path": str(out_path),
        "stride": st_val,
        "preroll_frames_logged": len(prep_sample_idx),
        "task_frames_logged": len(task_local_idx),
        "frames_logged": len(sample_idx),
        "animated_urdf_joints_count": len(urdf_joints_logged),
        "animated_urdf_joints": sorted(urdf_joints_logged),
        "video_frames_logged": video_counts,
        "size_mb": round(size_mb, 3),
    }
