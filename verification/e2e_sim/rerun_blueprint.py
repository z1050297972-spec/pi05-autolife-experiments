"""Rerun 3D AutoLife 310 验证台蓝图布局、时间序列样式表与静态场景注册（100% 纯 ASCII）。"""

from __future__ import annotations

from typing import Any

import numpy as np

from robot_safety import VALID_ARM_SIDES
from verification.ascii_json import assert_pure_ascii

__all__ = [
    "SERIES_SPECS",
    "build_blueprint",
    "log_static_scene",
]

# 静态时间序列样式（100% 纯 ASCII，四组曲线配色清晰区分 Raw vs Processed）
SERIES_SPECS: tuple[tuple[str, str, list[int], float], ...] = (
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


def build_blueprint(rrb: Any, *, ref_name: str, flips_l: int, flips_r: int, has_video: bool) -> Any:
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


def log_static_scene(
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

    for path_s, name_s, rgb, width in SERIES_SPECS:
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
