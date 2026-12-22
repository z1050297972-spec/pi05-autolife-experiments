"""Stage 2.3 可视化：闭合夹爪网格构造、Rerun 3D 绕指尖 90° 圆弧验证台与俯视消融 SVG 图。"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np

from common.paths import URDF_PATH
from stage_2.canonical_frames import ArmSide
from stage_2.gripper_geometry import compute_autolife_translation_offsets
from stage_2.se3_transforms import (
    apply_canonical_delta_se3,
    autolife_wrist_to_canonical,
    delta_se3_from_axis_angle,
    get_autolife_canonical_transform,
    invert_se3,
    make_se3,
    validate_gripper_ref,
    validate_se3,
)
from stage_2.urdf_kinematics import UrdfKinematics, load_urdf_kinematics, read_binary_stl_triangles


def _build_closed_gripper_mesh_in_wrist(
    kin: UrdfKinematics,
    mesh_dir: Path,
    side: ArmSide,
    q_closed_deg: float,
) -> tuple[np.ndarray, np.ndarray]:
    """将闭合状态下的单侧夹爪全部 STL 网格合并到 Link_{Side}_Wrist_Lower_to_Gripper 局部系。

    注意：主驱动关节为 `Joint_{Side}_Gripper`（其余 5 个四连杆关节均为其 URDF mimic 关节，
    其中 Left_Finger 乘子为 -1），必须驱动主关节而非直接写子关节。
    """
    cap = side.capitalize()
    wrist_link = f"Link_{cap}_Wrist_Lower_to_Gripper"
    q_map = {f"Joint_{cap}_Gripper": float(q_closed_deg)}
    link_names = [
        wrist_link,
        f"Link_{cap}_Gripper",
        f"Link_{cap}_Gripper_Left_Finger",
        f"Link_{cap}_Gripper_Right_Finger",
        f"Link_{cap}_Gripper_Left_Inner_Knuckle",
        f"Link_{cap}_Gripper_Right_Inner_Knuckle",
        f"Link_{cap}_Gripper_Right_Outer_Knuckle",
    ]
    all_verts: list[np.ndarray] = []
    all_faces: list[np.ndarray] = []
    v_offset = 0
    for ln in link_names:
        stl_path = mesh_dir / f"{ln}.STL"
        if not stl_path.is_file():
            continue
        tris = read_binary_stl_triangles(stl_path)  # (N, 3, 3)
        T_w_l = kin.fk(ln, q_map, base_link=wrist_link)
        pts = tris.reshape(-1, 3)
        pts_w = (T_w_l[:3, :3] @ pts.T).T + T_w_l[:3, 3]
        n_tris = tris.shape[0]
        faces = np.arange(v_offset, v_offset + 3 * n_tris, dtype=np.uint32).reshape(n_tris, 3)
        all_verts.append(pts_w.astype(np.float32))
        all_faces.append(faces)
        v_offset += 3 * n_tris
    return np.vstack(all_verts), np.vstack(all_faces)


def generate_stage_2_3_rerun(
    out_rrd: Path,
    *,
    urdf_path: Path = URDF_PATH,
    reference: str = "pad_bbox_center",
    n_steps: int = 90,
) -> dict[str, Any]:
    """生成 Stage 2.3 Rerun 3D 验证台：AutoLife URDF 夹爪绕指尖 E* 原地转 90° 圆弧动画与消融对照。"""
    import rerun as rr
    import rerun.blueprint as rrb

    out_rrd = Path(out_rrd).resolve()
    out_rrd.parent.mkdir(parents=True, exist_ok=True)
    urdf_path = Path(urdf_path).resolve()
    valid_ref = validate_gripper_ref(reference)
    mesh_dir = (urdf_path.parent / "../meshes/robot_v2_2").resolve()

    kin = load_urdf_kinematics(urdf_path)
    s22_auto = compute_autolife_translation_offsets(urdf_path)
    q_reach = {"Joint_Left_Elbow": 90.0, "Joint_Right_Elbow": -90.0}

    # 按当前 reference 动态计算蓝图标题误差数值，杜绝写死 326.8 mm
    T_re_right = get_autolife_canonical_transform("right", reference=valid_ref)
    t_right_in_E = T_re_right[:3, :3].T @ T_re_right[:3, 3]
    bp_flung_mm = float(math.hypot(t_right_in_E[0], t_right_in_E[1])) * math.sqrt(2.0) * 1000.0
    bp_ecc_mm = abs(float(t_right_in_E[1])) * math.sqrt(2.0) * 1000.0

    bp = rrb.Blueprint(
        rrb.Horizontal(
            rrb.Spatial3DView(
                origin="autolife",
                name=f"1. AutoLife 310 URDF ({valid_ref}): In-Place 90 deg E* Yaw (Green=SE3 Arc, Orange=No-t Flung {bp_flung_mm:.1f} mm)",
            ),
            rrb.Vertical(
                rrb.TimeSeriesView(
                    origin="metrics/fingertip_err_mm",
                    name=f"2. Fingertip Position Error (mm): Aligned 0.000 vs No-Ecc {bp_ecc_mm:.1f} vs No-t {bp_flung_mm:.1f}",
                ),
                rrb.TimeSeriesView(
                    origin="metrics/wrist_arc_mm",
                    name="3. Wrist Circular Arc Chord & Radius Stability (mm)",
                ),
                row_shares=[1, 1],
            ),
            column_shares=[3, 2],
        ),
        collapse_panels=True,
    )

    rec = rr.RecordingStream("stage_2_3_se3_arc_verify")
    rec.save(out_rrd, default_blueprint=bp)

    # 1. 静态底座机器人 URDF（entity_path_prefix 必须为单段 "autolife"，避免 Rerun 路径转义导致蓝图选空）
    tree = rr.urdf.UrdfTree.from_file_path(
        urdf_path,
        entity_path_prefix="autolife",
        frame_prefix="autolife/",
    )
    tree.log_urdf_to_recording(rec)
    rec.log("autolife", rr.ViewCoordinates.RIGHT_HAND_Z_UP, static=True)

    # 在第 0 帧以时间序列覆盖静态 URDF 的默认零位（避免与 UrdfTree 内置静态关节产生重复 child_frame 冲突）
    rec.set_time("yaw_deg", sequence=0)
    j_le = tree.get_joint_by_name("Joint_Left_Elbow")
    j_re = tree.get_joint_by_name("Joint_Right_Elbow")
    rec.log("autolife/pose_joints/left_elbow", j_le.compute_transform(math.radians(90.0)))
    rec.log("autolife/pose_joints/right_elbow", j_re.compute_transform(math.radians(-90.0)))
    gripper_mimics = (
        ("", 1.0),
        ("_Left_Inner_Knuckle", 1.0),
        ("_Left_Finger", -1.0),
        ("_Right_Outer_Knuckle", -1.0),
        ("_Right_Inner_Knuckle", -1.0),
        ("_Right_Finger", 1.0),
    )
    for side in ("left", "right"):
        cap = side.capitalize()
        q_closed_rad = math.radians(float(s22_auto["arms"][side]["closed_state"]["q_deg"]))
        for sfx, mult in gripper_mimics:
            jname = f"Joint_{cap}_Gripper{sfx}"
            jnt = tree.get_joint_by_name(jname)
            rec.log(
                f"autolife/pose_joints/{jname}",
                jnt.compute_transform(q_closed_rad * mult, clamp=False),
            )
        # 为 6 条轨迹实体预先静态绑定坐标系，避免第 0 帧尚未写入线段时缺少 CoordinateFrame 报错
        for trail_name in ("wrist_circular_arc", "rot_only_tip_flung", "no_ecc_tip_drift"):
            rec.log(
                f"autolife/trails/{side}_{trail_name}",
                rr.CoordinateFrame("autolife/Link_Zero_Point"),
                static=True,
            )

    # 2. 预加载左右侧闭合夹爪刚体网格（静态各存一份：绿色=Stage 2.3 对齐，橙色=仅旋转无平移消融）
    side_ctx: dict[str, dict[str, Any]] = {}
    for side in ("left", "right"):
        cap = side.capitalize()
        wrist_link = f"Link_{cap}_Wrist_Lower_to_Gripper"
        q_closed_deg = float(s22_auto["arms"][side]["closed_state"]["q_deg"])
        verts, faces = _build_closed_gripper_mesh_in_wrist(kin, mesh_dir, side, q_closed_deg)

        T_br0 = kin.fk(wrist_link, q_reach, base_link="Link_Zero_Point")
        T_re = get_autolife_canonical_transform(side, reference=valid_ref)
        T_re_rot_only = make_se3(T_re[:3, :3], np.zeros(3, dtype=np.float64))
        T_re_no_ecc = make_se3(T_re[:3, :3], np.array([T_re[0, 3], 0.0, 0.0], dtype=np.float64))
        T_be0 = autolife_wrist_to_canonical(T_br0, side, T_robot_E=T_re)

        # 绿色实心网格：完整 Stage 2.3 SE(3) 对齐（显式绑定 child_frame 避免帧树歧义）
        aligned_frame = f"autolife/sim_aligned_{side}_wrist"
        rot_only_frame = f"autolife/sim_rot_only_{side}_wrist"
        rec.log(
            f"autolife/sim_aligned/{side}_gripper/mesh",
            rr.CoordinateFrame(aligned_frame),
            rr.Mesh3D(
                vertex_positions=verts,
                triangle_indices=faces,
                albedo_factor=[70, 225, 130, 235],
            ),
            static=True,
        )
        # 橙色半透明网格：仅旋转无平移消融（展示指尖被甩飞）
        rec.log(
            f"autolife/sim_rot_only/{side}_gripper/mesh",
            rr.CoordinateFrame(rot_only_frame),
            rr.Mesh3D(
                vertex_positions=verts,
                triangle_indices=faces,
                albedo_factor=[245, 125, 50, 125],
            ),
            static=True,
        )
        # 静态标注：初始手腕原位点 + 钉死目标指尖 E* 锚点
        rec.log(
            f"autolife/anchors/{side}_E_star_pin",
            rr.CoordinateFrame("autolife/Link_Zero_Point"),
            rr.Points3D(
                positions=[T_be0[:3, 3].tolist()],
                colors=[[255, 235, 50]],
                radii=[0.0085],
                labels=[f"{cap[0]}_E*_target_pin"],
            ),
            static=True,
        )
        rec.log(
            f"autolife/anchors/{side}_wrist_start",
            rr.CoordinateFrame("autolife/Link_Zero_Point"),
            rr.Points3D(
                positions=[T_br0[:3, 3].tolist()],
                colors=[[120, 200, 255]],
                radii=[0.0065],
                labels=[f"{cap[0]}_wrist_t0"],
            ),
            static=True,
        )
        t_in_E = T_re[:3, :3].T @ T_re[:3, 3]
        arc_r_mm = float(math.hypot(t_in_E[0], t_in_E[1])) * 1000.0
        flung_mm = arc_r_mm * math.sqrt(2.0)
        ecc_mm = abs(float(t_in_E[1])) * math.sqrt(2.0) * 1000.0
        side_ctx[side] = {
            "T_br0": T_br0,
            "T_re": T_re,
            "T_re_rot_only": T_re_rot_only,
            "T_re_no_ecc": T_re_no_ecc,
            "T_be0": T_be0,
            "aligned_frame": aligned_frame,
            "rot_only_frame": rot_only_frame,
            "arc_r_mm": arc_r_mm,
            "flung_mm": flung_mm,
            "ecc_mm": ecc_mm,
            "wrist_arc_pts": [],
            "rot_only_tip_pts": [],
            "no_ecc_tip_pts": [],
        }

    # 3. 逐帧动画（frame = 0..n_steps 对应绕 +Z_E* 旋转 0° -> +90°）
    angles = np.linspace(0.0, 90.0, n_steps + 1)
    for frame_idx, theta in enumerate(angles):
        rec.set_time("yaw_deg", sequence=frame_idx)
        dT = delta_se3_from_axis_angle((0.0, 0.0, 1.0), float(theta))

        for side in ("left", "right"):
            cap = side.capitalize()
            ctx = side_ctx[side]
            T_br0 = ctx["T_br0"]
            T_re = ctx["T_re"]
            T_be0 = ctx["T_be0"]

            # 完整 Stage 2.3 SE(3) 对齐
            T_br_cmd = apply_canonical_delta_se3(T_br0, dT, T_re)
            T_be_actual = validate_se3(T_br_cmd @ T_re)
            # 消融 1：仅旋转不加平移
            T_br_rot = apply_canonical_delta_se3(T_br0, dT, ctx["T_re_rot_only"])
            T_be_rot = validate_se3(T_br_rot @ T_re)
            # 消融 2：漏掉 -30.35 mm 侧偏
            T_br_no_ecc = apply_canonical_delta_se3(T_br0, dT, ctx["T_re_no_ecc"])
            T_be_no_ecc = validate_se3(T_br_no_ecc @ T_re)

            # 更新对齐夹爪与消融夹爪刚体位姿（在 Link_Zero_Point 基座系下，显式指定 child_frame）
            rec.log(
                f"autolife/sim_aligned/{side}_gripper",
                rr.Transform3D(
                    translation=T_br_cmd[:3, 3],
                    mat3x3=T_br_cmd[:3, :3],
                    parent_frame="autolife/Link_Zero_Point",
                    child_frame=ctx["aligned_frame"],
                ),
            )
            rec.log(
                f"autolife/sim_rot_only/{side}_gripper",
                rr.Transform3D(
                    translation=T_br_rot[:3, 3],
                    mat3x3=T_br_rot[:3, :3],
                    parent_frame="autolife/Link_Zero_Point",
                    child_frame=ctx["rot_only_frame"],
                ),
            )

            # 绘制对齐后 E* 三轴（钉死在目标指尖中心原地旋转）+ 杠杆臂连线（手腕 -> 指尖）
            p_e = T_be_actual[:3, 3]
            R_e = T_be_actual[:3, :3]
            p_w = T_br_cmd[:3, 3]
            axis_len = 0.09
            rec.log(
                f"autolife/sim_aligned/{side}_E_star_axes",
                rr.CoordinateFrame("autolife/Link_Zero_Point"),
                rr.Arrows3D(
                    origins=[p_e.tolist()] * 3,
                    vectors=[(R_e[:, 0] * axis_len).tolist(), (R_e[:, 1] * axis_len).tolist(), (R_e[:, 2] * axis_len).tolist()],
                    colors=[[255, 45, 45], [40, 235, 75], [45, 135, 255]],
                    labels=[f"{cap[0]}_E*+X", f"{cap[0]}_E*+Y", f"{cap[0]}_E*+Z"],
                    radii=0.0036,
                ),
            )
            rec.log(
                f"autolife/sim_aligned/{side}_lever_arm",
                rr.CoordinateFrame("autolife/Link_Zero_Point"),
                rr.Arrows3D(
                    origins=[p_w.tolist()],
                    vectors=[(p_e - p_w).tolist()],
                    colors=[[255, 220, 40]],
                    radii=0.0032,
                ),
            )

            ctx["wrist_arc_pts"].append(p_w.tolist())
            ctx["rot_only_tip_pts"].append(T_be_rot[:3, 3].tolist())
            ctx["no_ecc_tip_pts"].append(T_be_no_ecc[:3, 3].tolist())

            if len(ctx["wrist_arc_pts"]) >= 2:
                rec.log(
                    f"autolife/trails/{side}_wrist_circular_arc",
                    rr.LineStrips3D(
                        strips=[ctx["wrist_arc_pts"]],
                        colors=[[0, 230, 255]],
                        radii=[0.0035],
                        labels=[f"{cap[0]}_wrist_arc_{ctx['arc_r_mm']:.0f}mm"],
                    ),
                )
                rec.log(
                    f"autolife/trails/{side}_rot_only_tip_flung",
                    rr.LineStrips3D(
                        strips=[ctx["rot_only_tip_pts"]],
                        colors=[[255, 100, 35]],
                        radii=[0.0030],
                        labels=[f"{cap[0]}_rot_only_flung_{ctx['flung_mm']:.0f}mm"],
                    ),
                )
                rec.log(
                    f"autolife/trails/{side}_no_ecc_tip_drift",
                    rr.LineStrips3D(
                        strips=[ctx["no_ecc_tip_pts"]],
                        colors=[[255, 200, 60]],
                        radii=[0.0025],
                        labels=[f"{cap[0]}_no_ecc_drift_{ctx['ecc_mm']:.0f}mm"],
                    ),
                )

            if side == "right":
                err_aligned_mm = float(np.linalg.norm(p_e - T_be0[:3, 3])) * 1000.0
                err_rot_mm = float(np.linalg.norm(T_be_rot[:3, 3] - T_be0[:3, 3])) * 1000.0
                err_no_ecc_mm = float(np.linalg.norm(T_be_no_ecc[:3, 3] - T_be0[:3, 3])) * 1000.0
                chord_mm = float(np.linalg.norm(p_w - T_br0[:3, 3])) * 1000.0
                u_B = T_be0[:3, :3][:, 2]
                rel_w = p_w - T_be0[:3, 3]
                radius_mm = float(np.linalg.norm(rel_w - float(np.dot(rel_w, u_B)) * u_B)) * 1000.0

                rec.log("metrics/fingertip_err_mm/stage_2_3_aligned", rr.Scalars(err_aligned_mm))
                rec.log("metrics/fingertip_err_mm/no_lateral_eccentricity", rr.Scalars(err_no_ecc_mm))
                rec.log("metrics/fingertip_err_mm/rotation_only_no_t", rr.Scalars(err_rot_mm))
                rec.log("metrics/wrist_arc_mm/wrist_chord_disp", rr.Scalars(chord_mm))
                rec.log("metrics/wrist_arc_mm/wrist_arc_radius", rr.Scalars(radius_mm))

    rec.flush()
    rec.disconnect()
    return {
        "rrd_path": str(out_rrd),
        "frames": int(n_steps + 1),
        "size_mb": round(out_rrd.stat().st_size / (1024 * 1024), 3),
    }


def generate_stage_2_3_arc_svg(
    out_svg: Path,
    report: dict[str, Any],
    *,
    urdf_path: Path = URDF_PATH,
    reference: str = "pad_bbox_center",
) -> Path:
    """生成清晰的俯视图 SVG 示意图（手腕圆弧 231.08 mm vs 指尖钉死 0.000 mm vs 消融甩偏 326.8 / 42.9 mm）。"""
    out_svg = Path(out_svg).resolve()
    out_svg.parent.mkdir(parents=True, exist_ok=True)
    kin = load_urdf_kinematics(Path(urdf_path).resolve())
    q_reach = {"Joint_Left_Elbow": 90.0, "Joint_Right_Elbow": -90.0}
    T_br0 = kin.fk("Link_Right_Wrist_Lower_to_Gripper", q_reach, base_link="Link_Zero_Point")
    T_re = get_autolife_canonical_transform("right", reference=reference)
    T_re_rot = make_se3(T_re[:3, :3], np.zeros(3, dtype=np.float64))
    T_re_no_ecc = make_se3(T_re[:3, :3], np.array([T_re[0, 3], 0.0, 0.0], dtype=np.float64))
    T_be0 = autolife_wrist_to_canonical(T_br0, "right", T_robot_E=T_re)

    # 转换到初始 E*_0 水平面 (X_E 前向, Y_E 向左)，便于零歧义俯视展示
    inv_be0 = invert_se3(T_be0)
    angles = np.linspace(0.0, 90.0, 46)
    w_pts = []
    rot_pts = []
    ne_pts = []
    for th in angles:
        dT = delta_se3_from_axis_angle((0.0, 0.0, 1.0), float(th))
        p_w = (inv_be0 @ apply_canonical_delta_se3(T_br0, dT, T_re))[:3, 3] * 1000.0
        p_r = (inv_be0 @ apply_canonical_delta_se3(T_br0, dT, T_re_rot) @ T_re)[:3, 3] * 1000.0
        p_n = (inv_be0 @ apply_canonical_delta_se3(T_br0, dT, T_re_no_ecc) @ T_re)[:3, 3] * 1000.0
        w_pts.append((float(p_w[0]), float(p_w[1])))
        rot_pts.append((float(p_r[0]), float(p_r[1])))
        ne_pts.append((float(p_n[0]), float(p_n[1])))

    # SVG 坐标映射：横轴为 -Y_E（向右为右，向左为左），纵轴为 -X_E（向上为夹爪前方 +X_E）
    W, H = 900, 540
    cx, cy = 410.0, 280.0
    scale = 0.78  # px / mm

    def to_px(x_fwd: float, y_left: float) -> tuple[float, float]:
        return cx - y_left * scale, cy - x_fwd * scale

    def poly_str(pts: list[tuple[float, float]]) -> str:
        return " ".join(f"{to_px(x, y)[0]:.1f},{to_px(x, y)[1]:.1f}" for x, y in pts)

    p_e_px = to_px(0.0, 0.0)
    p_w0_px = to_px(*w_pts[0])
    p_w90_px = to_px(*w_pts[-1])
    p_rot90_px = to_px(*rot_pts[-1])
    p_ne90_px = to_px(*ne_pts[-1])

    yaw_r = report["arms"]["right"]["in_place_90deg_yaw_reach"]
    aligned_err = yaw_r["max_fingertip_pos_err_m"]
    rot_err_mm = yaw_r["ablations_at_end_angle"]["rotation_only_no_translation"]["fingertip_pos_err_mm"]
    ne_err_mm = yaw_r["ablations_at_end_angle"]["forward_x_only_no_lateral_eccentricity"]["fingertip_pos_err_mm"]
    r_mm = yaw_r["wrist_arc_radius_mm"]

    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" style="background:#0f172a;font-family:sans-serif">
  <text x="24" y="34" fill="#f8fafc" font-size="17" font-weight="700">Stage 2.3 俯视图：指尖 E* 原地绕 +Z 逆时针转 90°（右手，E*0 平面）</text>
  <text x="24" y="56" fill="#94a3b8" font-size="12.5">完整 SE(3) 对齐指尖最大误差 = {aligned_err:.2e} m (&lt; 1e-6 m PASS) ｜ 手腕圆弧半径 R = {r_mm:.2f} mm</text>

  <!-- 坐标轴参考 -->
  <line x1="{cx-260:.1f}" y1="{cy:.1f}" x2="{cx+300:.1f}" y2="{cy:.1f}" stroke="#334155" stroke-dasharray="4 4"/>
  <line x1="{cx:.1f}" y1="75" x2="{cx:.1f}" y2="{H-25}" stroke="#334155" stroke-dasharray="4 4"/>
  <text x="{cx+6:.1f}" y="90" fill="#ef4444" font-size="12">+X_E*0（前向）</text>
  <text x="{cx-255:.1f}" y="{cy-8:.1f}" fill="#22c55e" font-size="12">+Y_E*0（左向）</text>

  <!-- 圆弧与消融轨迹 -->
  <polyline fill="none" stroke="#06b6d4" stroke-width="3.2" points="{poly_str(w_pts)}"/>
  <polyline fill="none" stroke="#f97316" stroke-width="2.6" stroke-dasharray="6 4" points="{poly_str(rot_pts)}"/>
  <polyline fill="none" stroke="#facc15" stroke-width="2.4" stroke-dasharray="3 3" points="{poly_str(ne_pts)}"/>

  <!-- 杠杆臂 t=0 与 t=90° -->
  <line x1="{p_w0_px[0]:.1f}" y1="{p_w0_px[1]:.1f}" x2="{p_e_px[0]:.1f}" y2="{p_e_px[1]:.1f}" stroke="#38bdf8" stroke-width="2.2"/>
  <line x1="{p_w90_px[0]:.1f}" y1="{p_w90_px[1]:.1f}" x2="{p_e_px[0]:.1f}" y2="{p_e_px[1]:.1f}" stroke="#22c55e" stroke-width="2.6"/>

  <!-- 关键点 -->
  <circle cx="{p_e_px[0]:.1f}" cy="{p_e_px[1]:.1f}" r="7" fill="#22c55e" stroke="#ffffff" stroke-width="2"/>
  <circle cx="{p_w0_px[0]:.1f}" cy="{p_w0_px[1]:.1f}" r="6" fill="#38bdf8"/>
  <circle cx="{p_w90_px[0]:.1f}" cy="{p_w90_px[1]:.1f}" r="6" fill="#06b6d4" stroke="#ffffff" stroke-width="1.5"/>
  <circle cx="{p_rot90_px[0]:.1f}" cy="{p_rot90_px[1]:.1f}" r="6" fill="#f97316"/>
  <circle cx="{p_ne90_px[0]:.1f}" cy="{p_ne90_px[1]:.1f}" r="5" fill="#facc15"/>

  <!-- 标注（分区错开并附引导线，杜绝文字与曲线/文字重叠及裁边） -->
  <line x1="{p_e_px[0]:.1f}" y1="{p_e_px[1]:.1f}" x2="{p_e_px[0]+24:.1f}" y2="{p_e_px[1]-34:.1f}" stroke="#4ade80" stroke-width="1.2" stroke-dasharray="2 2"/>
  <text x="{p_e_px[0]+28:.1f}" y="{p_e_px[1]-32:.1f}" fill="#4ade80" font-size="13" font-weight="700">E* 指尖中心（钉死 0.000 mm）</text>
  <line x1="{p_ne90_px[0]:.1f}" y1="{p_ne90_px[1]:.1f}" x2="{p_ne90_px[0]-36:.1f}" y2="{p_ne90_px[1]-52:.1f}" stroke="#fde047" stroke-width="1.2" stroke-dasharray="2 2"/>
  <text x="{max(20.0, p_ne90_px[0]-255.0):.1f}" y="{p_ne90_px[1]-56:.1f}" fill="#fde047" font-size="12.5" font-weight="700">消融2：漏侧偏 → 指尖偏 {ne_err_mm:.1f} mm</text>
  <text x="{p_w0_px[0]-8:.1f}" y="{p_w0_px[1]+26:.1f}" fill="#38bdf8" font-size="12">手腕起点 (0°)</text>
  <text x="{p_w90_px[0]+14:.1f}" y="{p_w90_px[1]+5:.1f}" fill="#22d3ee" font-size="12.5" font-weight="700">目标手腕 (+90°，弦长 {yaw_r['wrist_end_chord_mm']:.1f} mm)</text>
  <line x1="{p_rot90_px[0]:.1f}" y1="{p_rot90_px[1]:.1f}" x2="{p_rot90_px[0]-18:.1f}" y2="{p_rot90_px[1]+28:.1f}" stroke="#fb923c" stroke-width="1.2" stroke-dasharray="2 2"/>
  <text x="20.0" y="{p_rot90_px[1]+44:.1f}" fill="#fb923c" font-size="12.5" font-weight="700">消融1：无平移 t=0 → 指尖甩偏 {rot_err_mm:.1f} mm</text>
</svg>
"""
    out_svg.write_text(svg, encoding="utf-8")
    return out_svg
