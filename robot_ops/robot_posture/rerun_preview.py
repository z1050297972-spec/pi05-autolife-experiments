"""AutoLife 310 初始位姿 Rerun 3D 交互预览生成器（100% 纯 ASCII，仅本地工作站使用，不随 310 同步）。"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np

from embodiment_specs import (
    AUTOLIFE_ARM_JOINT_NAMES,
    AUTOLIFE_LEG_WAIST_JOINTS,
    AUTOLIFE_NECK_JOINTS,
    make_autolife_gripper_geom_spec_kwargs,
)
from gripper_mapping import build_gripper_mapper
from robot_posture.config_loader import RobotPostureConfig
from robot_posture.urdf_posture import UrdfModelPostureSolution


def _ascii(text: str) -> str:
    return text.encode("ascii", errors="replace").decode("ascii")


def _build_pose_markdown(model: UrdfModelPostureSolution, table_z: float) -> str:
    lines = [
        "# AutoLife 310 fixed wrist targets",
        f"- Table Z = {table_z:.3f} m in the robot base frame",
        f"- Collision-free = {model.collision_free}",
        f"- Warnings = {list(model.collision_warnings)}",
        f"- Knee clearance = {model.knee_front_clearance_to_table_m * 100:.1f} cm",
        f"- Leg and waist (deg) = {model.leg_waist_vec_deg.round(2).tolist()}",
        f"- Neck (deg) = {model.neck_deg.round(2).tolist()}",
        f"- Head camera XYZ (m) = {model.T_B_Ch[:3, 3].round(4).tolist()}",
    ]
    for side in ("left", "right"):
        lines.extend([
            f"## {side.capitalize()} arm",
            f"- Joints (deg) = {model.arm_joints_deg[side].round(2).tolist()}",
            f"- Wrist target (m) = {model.T_B_wrist_target[side][:3, 3].round(4).tolist()}",
            f"- Achieved wrist (m) = {model.T_B_wrist_achieved[side][:3, 3].round(4).tolist()}",
            f"- IK error = {model.arm_ik_pos_err_mm[side]:.4f} mm, {model.arm_ik_rot_err_deg[side]:.4f} deg",
            f"- Elbow clearance = {model.elbow_table_clearance_m[side] * 100:.1f} cm",
            f"- Elbow bend = {model.elbow_bend_deg[side]:.1f} deg",
            f"- Tip (m) = {model.T_B_E[side][:3, 3].round(4).tolist()}",
            f"- Tip clearance = {(model.T_B_E[side][2, 3] - table_z) * 100:.2f} cm",
        ])
    return _ascii("\n".join(lines))


def _log_axes(
    rr: Any,
    rec: Any,
    entity_path: str,
    T: np.ndarray,
    *,
    length: float,
    labels: tuple[str, str, str],
    radius: float = 0.003,
) -> None:
    p = T[:3, 3]
    R = T[:3, :3]
    rec.log(
        entity_path,
        rr.CoordinateFrame("autolife/Link_Zero_Point"),
        rr.Arrows3D(
            origins=[p.tolist()] * 3,
            vectors=[(R[:, 0] * length).tolist(), (R[:, 1] * length).tolist(), (R[:, 2] * length).tolist()],
            colors=[[255, 65, 65], [55, 230, 95], [65, 155, 255]],
            labels=[_ascii(x) for x in labels],
            show_labels=False,
            radii=radius,
        ),
    )


def generate_initial_posture_rerun(
    out_rrd: Path | str,
    cfg: RobotPostureConfig,
    *,
    model: UrdfModelPostureSolution,
) -> Path:
    """将求解得到的 AutoLife 310 初始位姿与桌面/三路光轴渲染导出为 Rerun ``.rrd`` 文件。"""
    import rerun as rr
    import rerun.blueprint as rrb

    from robot_kinematics import (
        ParallelFourBarGripperKinematics,
        ParallelGripperSpec,
        extract_parallel_gripper_translation_offsets,
    )

    urdf_path = cfg.autolife_kinematics.model_urdf_path
    geom_kwargs = make_autolife_gripper_geom_spec_kwargs()
    geom_kwargs["urdf_path"] = urdf_path
    gripper_spec = ParallelGripperSpec(**geom_kwargs)
    extract_parallel_gripper_translation_offsets(
        gripper_spec,
        urdf_path=urdf_path,
        default_reference=cfg.gripper_reference,
    )
    motor_curve = build_gripper_mapper(cfg).autolife.curve
    gripper_kin = ParallelFourBarGripperKinematics(
        gripper_spec,
        motor_to_gap_curve=motor_curve,
        urdf_path=urdf_path,
    )

    out_path = Path(out_rrd).expanduser().resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)

    bp = rrb.Blueprint(
        rrb.Horizontal(
            rrb.Spatial3DView(
                origin="autolife",
                name=_ascii("AutoLife 310 Fixed Wrists and Camera Axes"),
            ),
            rrb.TextDocumentView(
                origin="summary/posture_report",
                name=_ascii("AutoLife Snapshot and Model IK"),
            ),
            column_shares=[7, 4],
        ),
        collapse_panels=True,
    )

    rec = rr.RecordingStream("autolife_initial_posture_preview")
    rec.save(out_path, default_blueprint=bp)

    urdf_tree = rr.urdf.UrdfTree.from_file_path(urdf_path, entity_path_prefix="autolife", frame_prefix="autolife/")
    urdf_tree.log_urdf_to_recording(rec)
    rec.log("autolife", rr.ViewCoordinates.RIGHT_HAND_Z_UP, static=True)

    ip_static = cfg.initial_posture_solver
    table_z = ip_static.table_height_m - cfg.autolife_kinematics.real_ground_z_offset_m
    table_thickness = float(ip_static.table_thickness_m)
    table_front_x = float(ip_static.table_front_x_m)
    table_depth = float(ip_static.table_depth_m)
    table_width = float(ip_static.table_width_m)
    rec.log(
        "autolife/scene/tabletop",
        rr.CoordinateFrame("autolife/Link_Zero_Point"),
        rr.Boxes3D(
            centers=[[table_front_x + 0.5 * table_depth, 0.0, table_z - 0.5 * table_thickness]],
            half_sizes=[[0.5 * table_depth, 0.5 * table_width, 0.5 * table_thickness]],
            colors=[[165, 130, 95, 165]],
            fill_mode=rr.components.FillMode.Solid,
            labels=[_ascii(f"Tabletop Z={table_z:.2f}m X>={table_front_x:.2f}m")],
            show_labels=False,
        ),
        static=True,
    )
    floor_z = -cfg.autolife_kinematics.real_ground_z_offset_m
    floor_lines: list[list[list[float]]] = []
    for v in np.linspace(-0.8, 1.2, 11):
        floor_lines.append([[float(v), -0.8, floor_z], [float(v), 0.8, floor_z]])
    for v in np.linspace(-0.8, 0.8, 9):
        floor_lines.append([[-0.8, float(v), floor_z], [1.2, float(v), floor_z]])
    rec.log(
        "autolife/scene/floor_grid",
        rr.CoordinateFrame("autolife/Link_Zero_Point"),
        rr.LineStrips3D(strips=floor_lines, colors=[[95, 105, 120]] * len(floor_lines), radii=[0.0012] * len(floor_lines)),
        static=True,
    )

    x0, y0, z0 = [float(v) for v in cfg.autolife_kinematics.ws_min_m]
    x1, y1, z1 = [float(v) for v in cfg.autolife_kinematics.ws_max_m]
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
        "autolife/scene/c1_workspace_box",
        rr.CoordinateFrame("autolife/Link_Zero_Point"),
        rr.LineStrips3D(strips=box_strips, colors=[[235, 200, 70]] * len(box_strips), radii=[0.0016] * len(box_strips)),
        static=True,
    )

    for jname in AUTOLIFE_LEG_WAIST_JOINTS:
        ang_deg = float(model.leg_waist_deg[jname])
        rec.log(
            f"autolife/anim_joints/{jname}",
            urdf_tree.get_joint_by_name(jname).compute_transform(math.radians(ang_deg), clamp=False),
        )
    for jname, ang_deg in zip(AUTOLIFE_NECK_JOINTS, model.neck_deg):
        rec.log(
            f"autolife/anim_joints/{jname}",
            urdf_tree.get_joint_by_name(jname).compute_transform(math.radians(float(ang_deg)), clamp=False),
        )
    for side in ("left", "right"):
        for jname, ang_deg in zip(AUTOLIFE_ARM_JOINT_NAMES[side], model.arm_joints_deg[side]):
            rec.log(
                f"autolife/anim_joints/{jname}",
                urdf_tree.get_joint_by_name(jname).compute_transform(math.radians(float(ang_deg)), clamp=False),
            )
        for jname, q_rad in gripper_kin.joint_angles_rad_for_gripper_01(
            side, float(model.gripper_01[side])
        ).items():
            rec.log(
                f"autolife/anim_joints/{jname}",
                urdf_tree.get_joint_by_name(jname).compute_transform(float(q_rad), clamp=False),
            )

    _log_axes(
        rr,
        rec,
        "autolife/cameras/head_optical_axes",
        model.T_B_Ch,
        length=0.14,
        labels=("Head_+X_Right", "Head_+Y_Down", "Head_+Z_Fwd"),
        radius=0.0035,
    )
    p_h = model.T_B_Ch[:3, 3]
    z_h = model.T_B_Ch[:3, 2]
    ray_len = (table_z - float(p_h[2])) / float(z_h[2]) if float(z_h[2]) < -1e-4 else 0.70
    ray_len = max(0.20, min(1.50, ray_len))
    p_hit = p_h + z_h * ray_len
    rec.log(
        "autolife/cameras/head_gaze_ray",
        rr.CoordinateFrame("autolife/Link_Zero_Point"),
        rr.LineStrips3D(strips=[[p_h.tolist(), p_hit.tolist()]], colors=[[50, 225, 255]], radii=[0.0024]),
    )
    rec.log(
        "autolife/cameras/real_live_ba_head_center",
        rr.CoordinateFrame("autolife/Link_Zero_Point"),
        rr.Points3D(
            positions=[(model.T_B_head_link @ cfg.active_autolife_real_extrinsics["head"].T_parent_from_optical)[:3, 3].tolist()],
            colors=[[255, 145, 40]],
            radii=[0.012],
            labels=[_ascii("Real_BA_Head_Cam")],
            show_labels=False,
        ),
    )

    drop_strips: list[list[list[float]]] = []
    for side, tag in (("left", "L"), ("right", "R")):
        T_wcam = model.T_B_wrist_cam[side]
        _log_axes(
            rr,
            rec,
            f"autolife/cameras/{side}_wrist_optical_axes",
            T_wcam,
            length=0.08,
            labels=(f"{tag}Cam_+X", f"{tag}Cam_+Y", f"{tag}Cam_+Z"),
            radius=0.0022,
        )
        p_wc = T_wcam[:3, 3]
        rec.log(
            f"autolife/cameras/{side}_wrist_sightline",
            rr.CoordinateFrame("autolife/Link_Zero_Point"),
            rr.LineStrips3D(
                strips=[[p_wc.tolist(), (p_wc + T_wcam[:3, 2] * 0.28).tolist()]],
                colors=[[90, 240, 140] if side == "left" else [240, 110, 240]],
                radii=[0.0018],
            ),
        )
        T_e = model.T_B_E[side]
        _log_axes(
            rr,
            rec,
            f"autolife/e_star/{side}_axes",
            T_e,
            length=0.075,
            labels=(f"{tag}_E*_+X", f"{tag}_E*_+Y", f"{tag}_E*_+Z"),
            radius=0.0028,
        )
        p_e = T_e[:3, 3]
        drop_strips.append([p_e.tolist(), [float(p_e[0]), float(p_e[1]), table_z]])

    rec.log(
        "autolife/e_star/table_clearance_drops",
        rr.CoordinateFrame("autolife/Link_Zero_Point"),
        rr.LineStrips3D(strips=drop_strips, colors=[[255, 255, 110], [255, 255, 110]], radii=[0.0020, 0.0020]),
    )
    rec.log(
        "summary/posture_report",
        rr.TextDocument(_build_pose_markdown(model, table_z), media_type=rr.MediaType.MARKDOWN),
    )

    return out_path


__all__ = [
    "generate_initial_posture_rerun",
]
