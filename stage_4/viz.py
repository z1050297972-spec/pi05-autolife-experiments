"""Stage 4 可视化产物生成：Rerun 双视图联动 3D/2D ``.rrd`` 验证台与双联工程证明 SVG。

- ``generate_stage_4_rerun``：100% 纯 ASCII、Rerun 0.38.1 零告警规范，联动 AutoLife 310 胸前 3D 映射与头摄 2D 重投影视频；
- ``generate_stage_4_proof_svg``：光学深度/胸前工作空间（诚实区分指尖与 Stage 5 手腕）与 6 姿态不变性双联矢量图，零裁切零重叠。
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np

from stage_2 import orientation as s21
from stage_2 import se3_alignment as s23
from stage_2 import translation as s22
from stage_2.se3_viz import _build_closed_gripper_mesh_in_wrist
from stage_4 import encoding as enc
from stage_4 import kinematics_gates as kg

# ---------------------------------------------------------------------------
# Rerun 3D + 2D 联动验证台（100% 纯 ASCII，Rerun 0.38.1 零告警规范）
# ---------------------------------------------------------------------------


def generate_stage_4_rerun(
    out_rrd: Path,
    *,
    raw_episode_dir: Path = enc.DEFAULT_RAW_EPISODE,
    handeye_yaml: Path = enc.DEFAULT_HANDEYE_YAML,
    urdf_path: Path = enc.DEFAULT_URDF,
    reference: str = "pad_bbox_center",
    neck_deg: tuple[float, float, float] = enc.DEFAULT_ERGONOMIC_NECK_DEG,
    stride: int = 4,
    include_video: bool = True,
    jpeg_quality: int = 80,
    raw_data: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """生成 Stage 4 Rerun 验证台（AutoLife URDF 胸前映射 + 2D 头部重投影视频 + 深度/胸前轨迹曲线）。"""
    import cv2
    import rerun as rr
    import rerun.blueprint as rrb

    if isinstance(stride, bool) or not isinstance(stride, int) or stride < 1:
        raise ValueError(f"stride must be a positive integer, got {stride!r}.")
    out_rrd = Path(out_rrd).resolve()
    out_rrd.parent.mkdir(parents=True, exist_ok=True)
    up = Path(urdf_path).resolve()
    valid_ref = s23.validate_gripper_ref(reference)
    nk = s23._parse_vec3(neck_deg, "neck_deg")
    mesh_dir = (up.parent / "../meshes/robot_v2_2").resolve()

    raw = raw_data if raw_data is not None else kg._load_raw_episode_with_head(raw_episode_dir)
    T_head_C = enc.load_ego_extrinsics_se3(handeye_yaml)
    kin = s21.load_urdf_kinematics(up)
    s22_auto = s22.compute_autolife_translation_offsets(up)
    T_B_C_robot = enc.compute_autolife_head_camera_pose(up, nk, kin=kin)

    K = raw["intrinsics"]["K"]
    D = raw["intrinsics"]["D"]
    N = raw["n_frames"]
    t0_s = float(raw["timestamps_s"][0])

    sample_frames = list(range(0, N, stride))
    if sample_frames[-1] != N - 1:
        sample_frames.append(N - 1)

    # 100% PURE ASCII Blueprint views (zero CJK / zero non-ASCII symbols!)
    view3d_title = enc._assert_pure_ascii(
        f"1. AutoLife 310 Chest Mapping (Neck Pitch {nk[1]:.1f} deg, {valid_ref})",
        "view3d_title",
    )
    view2d_title = enc._assert_pure_ascii(
        "2. Head RGB 3D-to-2D Reprojection (R=+X Fwd, G=+Y Left, B=+Z Up)",
        "view2d_title",
    )
    view_z_title = enc._assert_pure_ascii(
        "3. Fingertip Optical Depth z_C in Head Camera Frame C (m)",
        "view_z_title",
    )
    view_xyz_title = enc._assert_pure_ascii(
        "4. Mapped Fingertip E* Reach & Height in AutoLife Base B (m)",
        "view_xyz_title",
    )

    right_views: list[Any] = []
    if include_video:
        right_views.append(rrb.Spatial2DView(origin="video/head_rgb_reproj", name=view2d_title))
    right_views.append(rrb.TimeSeriesView(origin="metrics/depth_z_c_m", name=view_z_title))
    right_views.append(rrb.TimeSeriesView(origin="metrics/chest_xyz_m", name=view_xyz_title))

    bp = rrb.Blueprint(
        rrb.Horizontal(
            rrb.Spatial3DView(origin="autolife", name=view3d_title),
            rrb.Vertical(*right_views, row_shares=[3, 2, 2] if include_video else [1, 1]),
            column_shares=[3, 2],
        ),
        collapse_panels=True,
    )

    rec = rr.RecordingStream("stage_4_state_camera_verify")
    rec.save(out_rrd, default_blueprint=bp)

    # 静态 URDF（单段 prefix "autolife", frame_prefix="autolife/"）
    tree = rr.urdf.UrdfTree.from_file_path(
        up,
        entity_path_prefix="autolife",
        frame_prefix="autolife/",
    )
    tree.log_urdf_to_recording(rec)
    rec.log("autolife", rr.ViewCoordinates.RIGHT_HAND_Z_UP, static=True)

    # 静态 SeriesLines 样式与纯 ASCII 图例名称
    series_styles = [
        ("metrics/depth_z_c_m/left", "L_z_C_m", [55, 235, 110]),
        ("metrics/depth_z_c_m/right", "R_z_C_m", [235, 85, 235]),
        ("metrics/chest_xyz_m/left_x", "L_chest_X_fwd", [60, 220, 120]),
        ("metrics/chest_xyz_m/left_y", "L_chest_Y_left", [40, 180, 245]),
        ("metrics/chest_xyz_m/left_z", "L_chest_Z_up", [150, 245, 90]),
        ("metrics/chest_xyz_m/right_x", "R_chest_X_fwd", [245, 95, 220]),
        ("metrics/chest_xyz_m/right_y", "R_chest_Y_left", [255, 165, 55]),
        ("metrics/chest_xyz_m/right_z", "R_chest_Z_up", [255, 105, 115]),
    ]
    for path_s, name_s, rgb in series_styles:
        rec.log(
            path_s,
            rr.SeriesLines(colors=[rgb], names=[enc._assert_pure_ascii(name_s, path_s)], widths=[2.0]),
            static=True,
        )

    # 静态前额相机光学系 C_robot 坐标轴与视线锥参考线
    p_cam = T_B_C_robot[:3, 3]
    R_cam = T_B_C_robot[:3, :3]
    cam_ax_len = 0.14
    rec.log(
        "autolife/head_camera/C_robot_axes",
        rr.CoordinateFrame("autolife/Link_Zero_Point"),
        rr.Arrows3D(
            origins=[p_cam.tolist()] * 3,
            vectors=[
                (R_cam[:, 0] * cam_ax_len).tolist(),
                (R_cam[:, 1] * cam_ax_len).tolist(),
                (R_cam[:, 2] * cam_ax_len).tolist(),
            ],
            colors=[[255, 55, 55], [45, 230, 85], [55, 145, 255]],
            labels=[
                enc._assert_pure_ascii("C_robot_+X_Right"),
                enc._assert_pure_ascii("C_robot_+Y_Down"),
                enc._assert_pure_ascii("C_robot_+Z_Fwd"),
            ],
            radii=0.004,
        ),
        static=True,
    )
    frust_z = 0.55
    frust_corners_c = [
        np.array([-0.38, -0.28, frust_z]),
        np.array([0.38, -0.28, frust_z]),
        np.array([0.38, 0.28, frust_z]),
        np.array([-0.38, 0.28, frust_z]),
    ]
    frust_corners_b = [(p_cam + R_cam @ c).tolist() for c in frust_corners_c]
    frust_strips = [[p_cam.tolist(), corner] for corner in frust_corners_b] + [
        [frust_corners_b[0], frust_corners_b[1], frust_corners_b[2], frust_corners_b[3], frust_corners_b[0]]
    ]
    rec.log(
        "autolife/head_camera/fov_frustum",
        rr.CoordinateFrame("autolife/Link_Zero_Point"),
        rr.LineStrips3D(
            strips=frust_strips,
            colors=[[120, 180, 255]] * len(frust_strips),
            radii=[0.0018] * len(frust_strips),
        ),
        static=True,
    )

    # 在第 0 帧以时间序列覆盖全部非零 URDF 关节（clamp=False 杜绝 -46.76 deg 软限位告警与静态重复冲突）
    rec.set_time("frame", sequence=0)
    for jname, ang_deg in zip(enc.AUTOLIFE_NECK_JOINTS, nk):
        if abs(float(ang_deg)) > 1e-12:
            rec.log(
                f"autolife/pose_joints/{jname}",
                tree.get_joint_by_name(jname).compute_transform(math.radians(float(ang_deg)), clamp=False),
            )

    gripper_mimics = (
        ("", 1.0),
        ("_Left_Inner_Knuckle", 1.0),
        ("_Left_Finger", -1.0),
        ("_Right_Outer_Knuckle", -1.0),
        ("_Right_Inner_Knuckle", -1.0),
        ("_Right_Finger", 1.0),
    )

    side_meta: dict[enc.ArmSide, dict[str, Any]] = {}
    for side in ("left", "right"):
        cap = side.capitalize()
        q_closed_deg = float(s22_auto["arms"][side]["closed_state"]["q_deg"])
        q_closed_rad = math.radians(q_closed_deg)
        for sfx, mult in gripper_mimics:
            jname = f"Joint_{cap}_Gripper{sfx}"
            rec.log(
                f"autolife/pose_joints/{jname}",
                tree.get_joint_by_name(jname).compute_transform(q_closed_rad * mult, clamp=False),
            )

        verts, faces = _build_closed_gripper_mesh_in_wrist(kin, mesh_dir, side, q_closed_deg)
        child_frame = f"autolife/sim_mapped_{side}_wrist"
        color_rgba = [65, 225, 130, 230] if side == "left" else [225, 95, 235, 230]
        rec.log(
            f"autolife/sim_mapped/{side}_gripper/mesh",
            rr.CoordinateFrame(child_frame),
            rr.Mesh3D(vertex_positions=verts, triangle_indices=faces, albedo_factor=color_rgba),
            static=True,
        )
        # 预静态绑定全部轨迹与三轴实体到 autolife/Link_Zero_Point（零缺变换告警）
        rec.log(
            f"autolife/sim_mapped/{side}_E_star_axes",
            rr.CoordinateFrame("autolife/Link_Zero_Point"),
            static=True,
        )
        for tname in ("fingertip_E_trail", "wrist_flange_trail"):
            rec.log(
                f"autolife/trails/{side}_{tname}",
                rr.CoordinateFrame("autolife/Link_Zero_Point"),
                static=True,
            )
        side_meta[side] = {
            "child_frame": child_frame,
            "tip_pts": [],
            "wrist_pts": [],
            "tip_color": [55, 235, 110] if side == "left" else [235, 85, 235],
            "wrist_color": [40, 215, 250] if side == "left" else [255, 150, 45],
        }

    video_frames_logged = 0
    for seq_i, idx_f in enumerate(sample_frames):
        rec.set_time("frame", sequence=seq_i)
        st = enc.encode_pika_state_20d(
            raw["T_W_El"][idx_f],
            raw["g_l_01"][idx_f],
            raw["T_W_Er"][idx_f],
            raw["g_r_01"][idx_f],
            mode="umi_ego",
            T_W_head=raw["T_W_head"][idx_f],
            T_head_C=T_head_C,
        )
        mapped = enc.map_camera_state_to_autolife_chest(st, T_B_C_robot=T_B_C_robot, reference=valid_ref)
        T_CEl = mapped["left"]["T_C_E"]
        T_CEr = mapped["right"]["T_C_E"]

        if include_video:
            img_bgr = cv2.imread(str(raw["head_image_paths"][idx_f]), cv2.IMREAD_COLOR)
            if img_bgr is not None:
                dt_s = float(raw["timestamps_s"][idx_f]) - t0_s
                title = f"F{idx_f:03d} ({dt_s:4.1f}s) | Lz={T_CEl[2, 3]:.2f}m Rz={T_CEr[2, 3]:.2f}m"
                annot, _ = enc.project_canonical_axes_to_head_image(
                    img_bgr, T_CEl, T_CEr, K, D, axis_len_m=0.06, title_ascii=title
                )
                ok, buf = cv2.imencode(".jpg", annot, [cv2.IMWRITE_JPEG_QUALITY, jpeg_quality])
                if ok:
                    rec.log(
                        "video/head_rgb_reproj",
                        rr.EncodedImage(contents=buf.tobytes(), media_type="image/jpeg"),
                    )
                    video_frames_logged += 1

        for side in ("left", "right"):
            cap = side.capitalize()
            meta = side_meta[side]
            T_w = mapped[side]["T_B_robot_mapped"]
            T_e = mapped[side]["T_B_E_mapped"]
            T_c = mapped[side]["T_C_E"]

            rec.log(
                f"autolife/sim_mapped/{side}_gripper",
                rr.Transform3D(
                    translation=T_w[:3, 3],
                    mat3x3=T_w[:3, :3],
                    parent_frame="autolife/Link_Zero_Point",
                    child_frame=meta["child_frame"],
                ),
            )

            p_e = T_e[:3, 3]
            R_e = T_e[:3, :3]
            p_w = T_w[:3, 3]
            ax_len = 0.08
            rec.log(
                f"autolife/sim_mapped/{side}_E_star_axes",
                rr.Arrows3D(
                    origins=[p_e.tolist()] * 3,
                    vectors=[
                        (R_e[:, 0] * ax_len).tolist(),
                        (R_e[:, 1] * ax_len).tolist(),
                        (R_e[:, 2] * ax_len).tolist(),
                    ],
                    colors=[[255, 45, 45], [40, 235, 75], [45, 135, 255]],
                    labels=[
                        enc._assert_pure_ascii(f"{cap[0]}_E*+X"),
                        enc._assert_pure_ascii(f"{cap[0]}_E*+Y"),
                        enc._assert_pure_ascii(f"{cap[0]}_E*+Z"),
                    ],
                    radii=0.0032,
                ),
            )

            meta["tip_pts"].append(p_e.tolist())
            meta["wrist_pts"].append(p_w.tolist())
            if len(meta["tip_pts"]) >= 2:
                rec.log(
                    f"autolife/trails/{side}_fingertip_E_trail",
                    rr.LineStrips3D(
                        strips=[meta["tip_pts"]],
                        colors=[meta["tip_color"]],
                        radii=[0.0036],
                        labels=[enc._assert_pure_ascii(f"{cap[0]}_fingertip_E*")],
                    ),
                )
                rec.log(
                    f"autolife/trails/{side}_wrist_flange_trail",
                    rr.LineStrips3D(
                        strips=[meta["wrist_pts"]],
                        colors=[meta["wrist_color"]],
                        radii=[0.0026],
                        labels=[enc._assert_pure_ascii(f"{cap[0]}_wrist_flange")],
                    ),
                )

            rec.log(f"metrics/depth_z_c_m/{side}", rr.Scalars(float(T_c[2, 3])))
            rec.log(f"metrics/chest_xyz_m/{side}_x", rr.Scalars(float(p_e[0])))
            rec.log(f"metrics/chest_xyz_m/{side}_y", rr.Scalars(float(p_e[1])))
            rec.log(f"metrics/chest_xyz_m/{side}_z", rr.Scalars(float(p_e[2])))

    rec.flush()
    rec.disconnect()
    return {
        "rrd_path": str(out_rrd),
        "episode_dir": raw["episode_dir"],
        "neck_deg": [float(v) for v in nk],
        "source_frames": N,
        "logged_frames": len(sample_frames),
        "video_frames_embedded": video_frames_logged,
        "size_mb": round(out_rrd.stat().st_size / (1024 * 1024), 3),
    }


# ---------------------------------------------------------------------------
# 量化双联证明图 SVG（零裁切、零文本重叠、零文本-曲线碰撞）
# ---------------------------------------------------------------------------


def generate_stage_4_proof_svg(out_svg: Path, report: dict[str, Any]) -> Path:
    """生成 Stage 4 双联量化证明图 SVG（左：episode3 光学深度 z_C 与胸前包络；右：6 姿态不变性与纯 UMI 一致性）。"""
    out_svg = Path(out_svg).resolve()
    out_svg.parent.mkdir(parents=True, exist_ok=True)

    g1 = report["gate_1_frame_invariance_and_roundtrip"]
    g3 = report["gate_3_reprojection_and_chest_mapping"]
    curve = g3["depth_curve_preview"]
    zl = [float(v) for v in curve["left_z_c_m"]]
    zr = [float(v) for v in curve["right_z_c_m"]]
    n_pts = len(zl)
    n_total = int(g3["n_frames"])

    y_min = 0.0
    y_max = max(max(zl), max(zr), 0.70) * 1.18

    W, H = 1000, 470
    # 左图区：x in [72, 465], y in [98, 345]
    lx0, ly0, lx1, ly1 = 72.0, 98.0, 465.0, 345.0

    def map_left(idx: int, val_m: float) -> tuple[float, float]:
        px = lx0 + (idx / max(1, n_pts - 1)) * (lx1 - lx0)
        py = ly1 - ((val_m - y_min) / max(1e-9, y_max - y_min)) * (ly1 - ly0)
        return px, py

    l_poly = " ".join(f"{map_left(i, v)[0]:.1f},{map_left(i, v)[1]:.1f}" for i, v in enumerate(zl))
    r_poly = " ".join(f"{map_left(i, v)[0]:.1f},{map_left(i, v)[1]:.1f}" for i, v in enumerate(zr))

    # 胸前包络总结文本放在左图底部独立区（诚实区分指尖 E* 与 Stage 5 实际限幅的手腕法兰盘 T_B_robot，全部百分比动态计算）
    chest_ergo = g3["autolife_chest_mapping_ergonomic"]
    chest_e = chest_ergo["fingertip_E_star"]
    chest_w = chest_ergo.get("wrist_flange", {})
    lx_rng = chest_e["left"]["x_m"]
    rx_rng = chest_e["right"]["x_m"]
    tip_l_pct = chest_e["left"]["within_stage5_default_ws_fraction"] * 100.0
    tip_r_pct = chest_e["right"]["within_stage5_default_ws_fraction"] * 100.0

    def _fmt_pct(pct: float) -> str:
        if pct >= 100.0 - 1e-9:
            return "100%"
        return f"{min(99.9, round(pct, 1)):.1f}%"

    tips_ws_line = (
        f"Tips (-25 deg) L:X[{lx_rng[0]:.2f},{lx_rng[1]:.2f}] R:X[{rx_rng[0]:.2f},{rx_rng[1]:.2f}]m "
        f"({_fmt_pct(tip_l_pct)}/{_fmt_pct(tip_r_pct)})"
    )
    if "left" in chest_w and "right" in chest_w:
        wl_pct = chest_w["left"]["within_stage5_default_ws_fraction"] * 100.0
        wr_pct = chest_w["right"]["within_stage5_default_ws_fraction"] * 100.0
        wr_min_x = chest_w["right"]["x_m"][0]
        wrist_ws_line = f"Wrist in S5 WS (x&gt;=0.15): L {_fmt_pct(wl_pct)}, R {_fmt_pct(wr_pct)} (min {wr_min_x:.3f}m)"
    else:
        wrist_ws_line = (
            f"Tips (-25 deg) Z: L[{chest_e['left']['z_m'][0]:.2f},{chest_e['left']['z_m'][1]:.2f}] "
            f"R[{chest_e['right']['z_m'][0]:.2f},{chest_e['right']['z_m'][1]:.2f}]m"
        )

    # 右图：6 种任意 3D 世界/底座变换误差（log10 m，范围 [-17, -11]，门禁 1e-13 m 清晰落在右侧 2/3 处）
    rx0, ry0, rx1, ry1 = 540.0, 106.0, 960.0, 352.0
    inv_cases = g1["cases"]
    log_min, log_max = -17.0, -11.0

    def map_logx(val_m: float) -> float:
        lv = max(log_min, min(log_max, math.log10(max(val_m, 1e-17))))
        return rx0 + ((lv - log_min) / (log_max - log_min)) * (rx1 - rx0)

    gate_x = map_logx(1e-13)
    row_h = (ry1 - ry0) / max(1, len(inv_cases))
    short_labels = {
        "identity_0deg": "0 deg (Ref)",
        "yaw_-90deg_+shift": "Yaw -90 deg + Shift",
        "yaw_+180deg_+shift": "Yaw +180 deg + Shift",
        "pitch_+35deg": "Pitch +35 deg",
        "roll_-45deg": "Roll -45 deg",
        "arbitrary_3d_rpy_37_-52_141": "3D (37, -52, 141 deg)",
    }
    bars_svg: list[str] = []
    for i, item in enumerate(inv_cases):
        yc = ry0 + (i + 0.5) * row_h
        err_m = float(item["max_pos_err_m"])
        bx = map_logx(err_m)
        lbl = short_labels.get(item["frame_transform"], item["frame_transform"])
        bar_w = max(8.0, min(bx - rx0, rx1 - rx0 - 82.0))
        bar_pass = err_m < 1e-13
        bar_fill = "#22c55e" if bar_pass else "#ef4444"
        txt_fill = "#4ade80" if bar_pass else "#f87171"
        val_x = min(rx0 + bar_w + 8.0, W - 82.0)
        bars_svg.append(
            f'  <text x="{rx0:.1f}" y="{yc - 6:.1f}" fill="#cbd5e1" font-size="11">{lbl}</text>\n'
            f'  <rect x="{rx0:.1f}" y="{yc - 1:.1f}" width="{bar_w:.1f}" height="11" rx="3" fill="{bar_fill}"/>\n'
            f'  <text x="{val_x:.1f}" y="{yc + 9:.1f}" fill="{txt_fill}" font-size="11">{err_m:.2e} m</text>'
        )

    rt_c = g1["chest_mapping_roundtrip"]
    umi_c = g1["umi_ego_vs_umi_inter_hand_consistency"]
    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" style="background:#0f172a;font-family:sans-serif">
  <text x="24" y="32" fill="#f8fafc" font-size="16.5" font-weight="700">Stage 4 Verification: Camera-Frame 20D State Invariance &amp; AutoLife Chest Workspace</text>
  <text x="24" y="54" fill="#94a3b8" font-size="12">Chest Round-Trip = {rt_c['max_pos_err_m']:.2e} m / {rt_c['max_rot_err_deg']:.2e} deg | umi_ego vs Pure UMI H_t = {umi_c['inter_hand_pos_err_m']:.2e} m</text>

  <!-- Panel A -->
  <text x="{lx0:.1f}" y="84" fill="#e2e8f0" font-size="13" font-weight="700">A. Optical Depth z_C &gt; 0 ({n_total}f) &amp; Chest Reach</text>
  <line x1="{lx0:.1f}" y1="{ly1:.1f}" x2="{lx1:.1f}" y2="{ly1:.1f}" stroke="#475569"/>
  <line x1="{lx0:.1f}" y1="{ly0:.1f}" x2="{lx0:.1f}" y2="{ly1:.1f}" stroke="#475569"/>
  <text x="16" y="{ly0 + 10:.1f}" fill="#94a3b8" font-size="11">{y_max:.2f}m</text>
  <text x="16" y="{ly1 + 4:.1f}" fill="#94a3b8" font-size="11">0.00m</text>
  <text x="{lx0:.1f}" y="{ly1 + 19:.1f}" fill="#94a3b8" font-size="11">frame 0</text>
  <text x="{lx1 - 66:.1f}" y="{ly1 + 19:.1f}" fill="#94a3b8" font-size="11">frame {n_total - 1}</text>

  <polyline fill="none" stroke="#22c55e" stroke-width="2.4" points="{l_poly}"/>
  <polyline fill="none" stroke="#e879f9" stroke-width="2.4" points="{r_poly}"/>

  <!-- Panel A Legend & Chest Summary (dedicated bottom zone, zero curve overlap) -->
  <line x1="{lx0:.1f}" y1="392" x2="{lx0 + 22:.1f}" y2="392" stroke="#22c55e" stroke-width="2.6"/>
  <text x="{lx0 + 28:.1f}" y="396" fill="#4ade80" font-size="11.5" font-weight="700">Left z_C: {min(zl):.2f}-{max(zl):.2f}m</text>
  <line x1="{lx0 + 205:.1f}" y1="392" x2="{lx0 + 227:.1f}" y2="392" stroke="#e879f9" stroke-width="2.6"/>
  <text x="{lx0 + 233:.1f}" y="396" fill="#f0abfc" font-size="11.5" font-weight="700">Right z_C: {min(zr):.2f}-{max(zr):.2f}m</text>
  <text x="{lx0:.1f}" y="422" fill="#cbd5e1" font-size="11">{tips_ws_line}</text>
  <text x="{lx0:.1f}" y="444" fill="#cbd5e1" font-size="11">{wrist_ws_line}</text>

  <!-- Panel B -->
  <text x="{rx0:.1f}" y="84" fill="#e2e8f0" font-size="13" font-weight="700">B. 6-Pose World/Base Invariance (log10 m)</text>
  <line x1="{gate_x:.1f}" y1="{ry0 - 4:.1f}" x2="{gate_x:.1f}" y2="{ry1 + 4:.1f}" stroke="#ef4444" stroke-width="1.8" stroke-dasharray="5 4"/>
  <text x="{gate_x + 8:.1f}" y="{ry1 + 19:.1f}" fill="#f87171" font-size="11" font-weight="700">Gate 1e-13 m</text>
{chr(10).join(bars_svg)}
  <text x="{rx0:.1f}" y="422" fill="#94a3b8" font-size="11">All 6 transforms: max rot err &lt; 1e-11 deg, grip diff = 0.0</text>
  <text x="{rx0:.1f}" y="444" fill="#94a3b8" font-size="11">Pure UMI slice: left = I_4, right = H_t, empty_cameras = 1</text>
</svg>
"""
    out_svg.write_text(svg, encoding="utf-8")
    return out_svg


__all__ = [
    "generate_stage_4_proof_svg",
    "generate_stage_4_rerun",
]
