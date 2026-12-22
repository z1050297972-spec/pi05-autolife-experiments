"""Stage 2.1 可视化：头摄 2D 规范三轴投影绘制与 AutoLife/Pika Rerun 3D 验证台生成。"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from common.geometry import axis_angle_to_rotmat
from stage_2.axxb_handeye import _load_pose_json, _select_episode_from_plan
from stage_2.canonical_frames import (
    ArmSide,
    R_AUTOLIFE_FROM_CANONICAL,
    apply_canonical_delta_rotation,
    autolife_rot_to_canonical,
    pika_rot_to_canonical,
)
from stage_2.urdf_kinematics import load_urdf_kinematics


def _project_points_cv2(pts_cam: np.ndarray, K: np.ndarray, D: np.ndarray) -> np.ndarray:
    """使用针孔内参 K 与畸变系数 D 将相机系 3D 点投影到像素平面 (N, 2)。"""
    import cv2

    pts = np.asarray(pts_cam, dtype=np.float64).reshape(-1, 1, 3)
    img_pts, _ = cv2.projectPoints(
        pts,
        np.zeros(3, dtype=np.float64),
        np.zeros(3, dtype=np.float64),
        np.asarray(K, dtype=np.float64),
        np.asarray(D, dtype=np.float64),
    )
    return img_pts.reshape(-1, 2)


def draw_pika_canonical_axes_on_head_rgb(
    img_bgr: np.ndarray,
    T_world_head: np.ndarray,
    T_head_cam: np.ndarray,
    K: np.ndarray,
    D: np.ndarray,
    poses_world: dict[ArmSide, tuple[np.ndarray, np.ndarray]],
    *,
    axis_len_m: float = 0.10,
) -> np.ndarray:
    """在头部 RGB 画面上绘制左右手 Pika 规范朝向三轴（红+X前 / 绿+Y左 / 蓝+Z上）。"""
    import cv2

    canvas = img_bgr.copy()
    T_cam_world = np.linalg.inv(T_world_head @ T_head_cam)
    R_cw = T_cam_world[:3, :3]
    t_cw = T_cam_world[:3, 3]

    axis_colors = [
        ((0, 0, 255), "+X"),
        ((0, 220, 0), "+Y"),
        ((255, 80, 0), "+Z"),
    ]
    for side, (p_w, R_wp) in poses_world.items():
        R_we = pika_rot_to_canonical(R_wp, side=side)
        o_c = R_cw @ p_w + t_cw
        if o_c[2] <= 0.05:
            continue
        pts_c = np.vstack(
            [
                o_c,
                o_c + axis_len_m * (R_cw @ R_we[:, 0]),
                o_c + axis_len_m * (R_cw @ R_we[:, 1]),
                o_c + axis_len_m * (R_cw @ R_we[:, 2]),
            ]
        )
        if np.any(pts_c[:, 2] <= 0.02):
            continue
        uv = _project_points_cv2(pts_c, K, D)
        po = (int(round(uv[0, 0])), int(round(uv[0, 1])))
        tag = "L" if side == "left" else "R"
        cv2.circle(canvas, po, 5, (0, 255, 255), -1)
        cv2.putText(canvas, tag, (po[0] + 6, po[1] - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2, cv2.LINE_AA)
        for k, (bgr, ax_lbl) in enumerate(axis_colors, start=1):
            pe = (int(round(uv[k, 0])), int(round(uv[k, 1])))
            cv2.arrowedLine(canvas, po, pe, bgr, 3, tipLength=0.22, line_type=cv2.LINE_AA)
            cv2.putText(canvas, f"{tag}{ax_lbl}", pe, cv2.FONT_HERSHEY_SIMPLEX, 0.45, bgr, 2, cv2.LINE_AA)
    return canvas


def generate_stage_2_1_rerun(
    urdf_path: Path,
    episode_dir: Path,
    filter_plan_path: Path,
    extrinsics_yaml: Path,
    out_rrd_path: Path,
    *,
    pika_stride: int = 3,
) -> dict[str, Any]:
    """生成 Stage 2.1 Rerun 3D 可视化文件：AutoLife URDF 朝向对比台 + 全部 3 段 Pika 三轴验证。"""
    import cv2
    import rerun as rr
    import rerun.blueprint as rrb
    import yaml

    urdf_path = Path(urdf_path).resolve()
    episode_dir = Path(episode_dir).resolve()
    out_rrd_path = Path(out_rrd_path).resolve()
    out_rrd_path.parent.mkdir(parents=True, exist_ok=True)

    ext = yaml.safe_load(Path(extrinsics_yaml).read_text(encoding="utf-8"))
    T_h_C = np.array(ext["T_tracker_to_camera_h_color_optical"]["matrix_4x4"], dtype=np.float64)
    cfg_h = json.loads((episode_dir / "camera/color/pikaDepthCamera_h/config.json").read_text(encoding="utf-8"))
    K = np.array(cfg_h["K"], dtype=np.float64).reshape(3, 3)
    D = np.array(cfg_h["D"], dtype=np.float64)

    plan = json.loads(Path(filter_plan_path).read_text(encoding="utf-8"))
    ep_rep = _select_episode_from_plan(plan, episode_dir)
    seg_files: list[dict[str, list[str]]] = ep_rep["segment_matched_files"]

    # 串联全部有效分段（seg0 + seg1 + seg2），覆盖左右手全部前/左/上运动与完整视觉视野
    timeline_items: list[tuple[int, int, dict[str, list[str]]]] = []
    stride = max(1, pika_stride)
    for seg_idx, seg in enumerate(seg_files):
        n_seg = len(seg["localization/pose/pika_l"])
        for local_idx in range(0, n_seg, stride):
            timeline_items.append((seg_idx, local_idx, seg))

    bp = rrb.Blueprint(
        rrb.Horizontal(
            rrb.Spatial3DView(
                origin="autolife",
                name="1. AutoLife S2 URDF: Raw Wrist vs Canonical E* Axes",
            ),
            rrb.Vertical(
                rrb.Spatial2DView(
                    origin="pika/head_rgb_with_E_axes",
                    name="2. Pika Head RGB (All 3 Segs): E* Axes (R=+X Fwd, G=+Y Left, B=+Z Up)",
                ),
                rrb.Spatial3DView(
                    origin="pika_world",
                    name="3. Pika 3D Canonical E* Pose (libsurvive_world)",
                ),
                row_shares=[3, 2],
            ),
            column_shares=[3, 2],
        ),
        collapse_panels=True,
    )

    rec = rr.RecordingStream("stage_2_1_orientation_verify")
    rec.save(out_rrd_path, default_blueprint=bp)

    tree = rr.urdf.UrdfTree.from_file_path(
        urdf_path,
        entity_path_prefix="autolife",
        frame_prefix="autolife/",
    )
    tree.log_urdf_to_recording(rec)
    rec.log("autolife", rr.ViewCoordinates.RIGHT_HAND_Z_UP, static=True)
    rec.log("pika_world", rr.ViewCoordinates.RIGHT_HAND_Z_UP, static=True)

    for side in ("left", "right"):
        Side = side.capitalize()
        wrist_frame = f"autolife/Link_{Side}_Wrist_Lower_to_Gripper"
        canon_frame = f"autolife/{side}_canonical_E_star_orient"
        rec.log(
            f"autolife/orient_compare/{side}_wrist_raw_axes",
            rr.CoordinateFrame(wrist_frame),
            rr.TransformAxes3D(0.10),
            rr.Arrows3D(
                origins=[[0, 0, 0]] * 3,
                vectors=[[0.11, 0, 0], [0, 0.11, 0], [0, 0, 0.11]],
                colors=[[180, 90, 90], [90, 180, 90], [90, 120, 200]],
                labels=[f"{Side[0]}_wrist+X", f"{Side[0]}_wrist+Y", f"{Side[0]}_wrist+Z"],
                radii=0.0025,
            ),
            static=True,
        )
        rec.log(
            f"autolife/orient_compare/{side}_canonical_E_star",
            rr.Transform3D(
                mat3x3=R_AUTOLIFE_FROM_CANONICAL,
                parent_frame=wrist_frame,
                child_frame=canon_frame,
            ),
            rr.CoordinateFrame(canon_frame),
            rr.TransformAxes3D(0.18),
            rr.Arrows3D(
                origins=[[0, 0, 0]] * 3,
                vectors=[[0.19, 0, 0], [0, 0.19, 0], [0, 0, 0.19]],
                colors=[[255, 30, 30], [30, 235, 60], [30, 130, 255]],
                labels=[f"{Side[0]}_E*+X(Fwd)", f"{Side[0]}_E*+Y(Left)", f"{Side[0]}_E*+Z(Up)"],
                radii=0.005,
            ),
            static=True,
        )

    rec.log(
        "autolife/orient_compare/base_zero_axes",
        rr.CoordinateFrame("autolife/Link_Zero_Point"),
        rr.Arrows3D(
            origins=[[0, 0, 0]] * 3,
            vectors=[[0.28, 0, 0], [0, 0.28, 0], [0, 0, 0.28]],
            colors=[[255, 80, 80], [80, 230, 80], [80, 150, 255]],
            labels=["Base+X(Fwd)", "Base+Y(Left)", "Base+Z(Up)"],
            radii=0.006,
        ),
        static=True,
    )

    kin = load_urdf_kinematics(urdf_path)
    j_le = tree.get_joint_by_name("Joint_Left_Elbow")
    j_re = tree.get_joint_by_name("Joint_Right_Elbow")
    n_steps = len(timeline_items)

    for step, (seg_idx, idx, seg) in enumerate(timeline_items):
        rec.set_time("step", sequence=step)

        # 前 30 步双肘从 0° 平滑抬至 90° 平伸，之后在平伸态下演示绕 E* +Z 的纯旋转相似变换
        elbow_deg = 90.0 * min(1.0, step / 29.0)
        rec.log("autolife/anim/left_elbow", j_le.compute_transform(math.radians(elbow_deg)))
        rec.log("autolife/anim/right_elbow", j_re.compute_transform(math.radians(-elbow_deg)))

        # 从 step=0 起始终记录 demo_rot_z 坐标系与有效变换路径，彻底杜绝 Rerun "No transform path" 告警
        if step < 30:
            angle_rad = 0.0
        else:
            phase = (step - 30) / max(1, n_steps - 31)
            angle_rad = math.radians(45.0 * math.sin(2.0 * math.pi * phase))
        dR = axis_angle_to_rotmat((0.0, 0.0, 1.0), angle_rad)
        for side in ("left", "right"):
            Side = side.capitalize()
            wrist_link = f"Link_{Side}_Wrist_Lower_to_Gripper"
            T_B_w = kin.fk(
                wrist_link,
                {"Joint_Left_Elbow": elbow_deg, "Joint_Right_Elbow": -elbow_deg},
                base_link="Link_Zero_Point",
            )
            R_cmd_robot = apply_canonical_delta_rotation(T_B_w[:3, :3], dR, side=side)
            R_cmd_E = autolife_rot_to_canonical(R_cmd_robot, side=side)
            demo_pos = T_B_w[:3, 3] + np.array([0.30, 0.0, 0.0])
            demo_frame = f"autolife/demo_rot_z_{side}_E"
            rec.log(
                f"autolife/demo_rot_z/{side}_target_E",
                rr.Transform3D(
                    translation=demo_pos,
                    mat3x3=R_cmd_E,
                    parent_frame="autolife/Link_Zero_Point",
                    child_frame=demo_frame,
                ),
                rr.CoordinateFrame(demo_frame),
                rr.TransformAxes3D(0.12),
            )

        p_h, R_h = _load_pose_json(episode_dir / "localization/pose/pika_h" / seg["localization/pose/pika_h"][idx])
        p_l, R_l = _load_pose_json(episode_dir / "localization/pose/pika_l" / seg["localization/pose/pika_l"][idx])
        p_r, R_r = _load_pose_json(episode_dir / "localization/pose/pika_r" / seg["localization/pose/pika_r"][idx])
        T_wh = np.eye(4, dtype=np.float64)
        T_wh[:3, :3] = R_h
        T_wh[:3, 3] = p_h

        head_img_path = episode_dir / "camera/color/pikaDepthCamera_h" / seg["camera/color/pikaDepthCamera_h"][idx]
        img_bgr = cv2.imread(str(head_img_path), cv2.IMREAD_COLOR)
        if img_bgr is not None:
            overlay_bgr = draw_pika_canonical_axes_on_head_rgb(
                img_bgr,
                T_wh,
                T_h_C,
                K,
                D,
                {"left": (p_l, R_l), "right": (p_r, R_r)},
            )
            cv2.putText(
                overlay_bgr,
                f"seg{seg_idx}[{idx}] | E* axes (R=+X fwd, G=+Y left, B=+Z up)",
                (10, 24),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )
            ok_enc, jpg_buf = cv2.imencode(".jpg", overlay_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
            if ok_enc:
                rec.log("pika/head_rgb_with_E_axes", rr.EncodedImage(contents=jpg_buf.tobytes(), media_type="image/jpeg"))

        rec.log(
            "pika_world/pika_l_E_star",
            rr.Transform3D(translation=p_l, mat3x3=pika_rot_to_canonical(R_l, "left")),
            rr.TransformAxes3D(0.12),
        )
        rec.log(
            "pika_world/pika_r_E_star",
            rr.Transform3D(translation=p_r, mat3x3=pika_rot_to_canonical(R_r, "right")),
            rr.TransformAxes3D(0.12),
        )
        rec.log(
            "pika_world/pika_h_cam",
            rr.Transform3D(translation=(T_wh @ T_h_C)[:3, 3], mat3x3=(T_wh @ T_h_C)[:3, :3]),
            rr.TransformAxes3D(0.08),
        )

    rec.flush()
    rec.disconnect()
    return {
        "rrd_path": str(out_rrd_path),
        "rrd_size_mb": round(out_rrd_path.stat().st_size / (1024.0 * 1024.0), 2),
        "frames_logged": n_steps,
        "segments_included": len(seg_files),
    }
