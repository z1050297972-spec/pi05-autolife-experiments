"""Stage 2.2 Rerun 3D 可视化：AutoLife 四连杆夹爪开合动画、刚体杠杆臂与 Pika Pivot 收敛演示。"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np

from common.paths import URDF_PATH
from stage_2.canonical_frames import R_AUTOLIFE_FROM_CANONICAL
from stage_2.gripper_geometry import _eval_autolife_gripper_at_angle
from stage_2.urdf_kinematics import load_urdf_kinematics, read_binary_stl_triangles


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
    urdf_path: Path = URDF_PATH,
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
    R_re = R_AUTOLIFE_FROM_CANONICAL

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

    kin = load_urdf_kinematics(urdf_path)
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
