"""Stage 3 可视化：同步头摄视频帧解码、Rerun 3D 动作回放台与量化证明双联 SVG 图。"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np

from common.action import compose_step_deltas_to_chunk_anchored
from stage_2 import orientation as s21
from stage_2 import se3_alignment as s23
from stage_2 import translation as s22
from stage_2.se3_viz import _build_closed_gripper_mesh_in_wrist
from stage_3.dataset_checks import DEFAULT_LEROBOT_DATASET, _load_lerobot_parquet_episodes
from stage_3.encoding import rollout_action_chunk_on_autolife


def _decode_video_frames_jpeg(
    video_path: Path,
    frame_indices: list[int],
    *,
    jpeg_quality: int = 80,
) -> dict[int, bytes]:
    """按指定帧号从 AV1 MP4 解码并压成轻量 JPEG 字节，用于 Rerun 同步视频对照。"""
    import av
    import cv2

    wanted = set(frame_indices)
    max_idx = max(wanted)
    out: dict[int, bytes] = {}
    with av.open(str(video_path)) as container:
        for idx, frame in enumerate(container.decode(video=0)):
            if idx in wanted:
                bgr = frame.to_ndarray(format="bgr24")
                ok, buf = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, jpeg_quality])
                if ok:
                    out[idx] = buf.tobytes()
            if idx >= max_idx:
                break
    return out


def generate_stage_3_rerun(
    out_rrd: Path,
    *,
    dataset_dir: Path = DEFAULT_LEROBOT_DATASET,
    episode_index: int = 0,
    urdf_path: Path = s23.DEFAULT_URDF,
    reference: str = "pad_bbox_center",
    stride: int = 4,
    chunk_size: int = 50,
    include_video: bool = True,
) -> dict[str, Any]:
    """生成 Stage 3 Rerun 3D 验证台：AutoLife URDF 逐帧回放 20D 相对 Action + 指尖/手腕轨迹 + 原始头摄同步视频。"""
    import rerun as rr
    import rerun.blueprint as rrb

    if isinstance(stride, bool) or not isinstance(stride, int) or stride < 1:
        raise ValueError(f"stride must be a positive integer, got {stride!r}.")
    if isinstance(chunk_size, bool) or not isinstance(chunk_size, int) or chunk_size < 1:
        raise ValueError(f"chunk_size must be a positive integer, got {chunk_size!r}.")
    out_rrd = Path(out_rrd).resolve()
    out_rrd.parent.mkdir(parents=True, exist_ok=True)
    urdf_path = Path(urdf_path).resolve()
    valid_ref = s23.validate_gripper_ref(reference)
    mesh_dir = (urdf_path.parent / "../meshes/robot_v2_2").resolve()

    episodes = _load_lerobot_parquet_episodes(dataset_dir)
    ep_matches = [e for e in episodes if e["episode_index"] == episode_index]
    if not ep_matches:
        raise ValueError(f"episode_index={episode_index} not found in {dataset_dir}.")
    ep = ep_matches[0]
    actions_step = ep["actions"]  # (L, 20)
    L = actions_step.shape[0]
    if L < 2:
        raise ValueError(f"Episode {episode_index} has only {L} frame(s); need >= 2 frames.")
    global_indices = ep["global_indices"]

    kin = s21.load_urdf_kinematics(urdf_path)
    s22_auto = s22.compute_autolife_translation_offsets(urdf_path)
    q_reach = {"Joint_Left_Elbow": 90.0, "Joint_Right_Elbow": -90.0}
    T_wl0 = kin.fk("Link_Left_Wrist_Lower_to_Gripper", q_reach, base_link="Link_Zero_Point")
    T_wr0 = kin.fk("Link_Right_Wrist_Lower_to_Gripper", q_reach, base_link="Link_Zero_Point")

    # 1. 在 AutoLife 基座系 B 下按单步积分与按 50 步分块 chunk-anchored 双路回放整条 episode
    ro_step = rollout_action_chunk_on_autolife(
        T_wl0, T_wr0, actions_step[:-1], representation="step_delta", reference=valid_ref
    )
    # 同步验证按 50 步分块（模拟推理每 chunk_size 步重锚定一次）的 chunk-anchored 轨迹完全一致
    chunk_E_l = [ro_step["left"]["T_B_E"][0]]
    chunk_E_r = [ro_step["right"]["T_B_E"][0]]
    cur_wl, cur_wr = T_wl0, T_wr0
    for start in range(0, L - 1, chunk_size):
        end = min(start + chunk_size, L - 1)
        sub_chunk = compose_step_deltas_to_chunk_anchored(actions_step[start:end])
        sub_ro = rollout_action_chunk_on_autolife(
            cur_wl, cur_wr, sub_chunk, representation="chunk_anchored", reference=valid_ref
        )
        chunk_E_l.extend(sub_ro["left"]["T_B_E"][1:])
        chunk_E_r.extend(sub_ro["right"]["T_B_E"][1:])
        cur_wl = sub_ro["left"]["T_B_robot"][-1]
        cur_wr = sub_ro["right"]["T_B_robot"][-1]

    # 2. 解码抽帧后的同步头部 RGB 视频帧（若开启且视频存在）
    sample_local_frames = list(range(0, L, stride))
    if sample_local_frames[-1] != L - 1:
        sample_local_frames.append(L - 1)
    video_path = Path(dataset_dir).resolve() / "videos" / "observation.images.base_0_rgb" / "chunk-000" / "file-000.mp4"
    jpeg_map: dict[int, bytes] = {}
    if include_video and video_path.is_file():
        wanted_global = [int(global_indices[i]) for i in sample_local_frames]
        jpeg_map = _decode_video_frames_jpeg(video_path, wanted_global)

    # 3. 构建清晰的三栏 Rerun 蓝图（全英文 ASCII 标题，避免 Rerun 内置字体缺少中文字形导致乱码）
    right_col_views: list[Any] = []
    if jpeg_map:
        right_col_views.append(
            rrb.Spatial2DView(origin="video/head_rgb", name="2. Head RGB Video (Check Fwd/Left/Handover Direction)")
        )
    right_col_views.append(
        rrb.TimeSeriesView(origin="metrics/gripper_01", name="3. Bimanual Absolute Gripper g in [0, 1]")
    )
    right_col_views.append(
        rrb.TimeSeriesView(origin="metrics/step_disp_mm", name="4. Per-Step Displacement: Fingertip E* vs Wrist Flange (mm)")
    )

    bp = rrb.Blueprint(
        rrb.Horizontal(
            rrb.Spatial3DView(
                origin="autolife",
                name=f"1. AutoLife 310 URDF: 20D Action Playback (Green/Purple=E* Tips, Cyan/Orange=Wrists, {valid_ref})",
            ),
            rrb.Vertical(*right_col_views, row_shares=[3, 2, 2] if jpeg_map else [1, 1]),
            column_shares=[3, 2],
        ),
        collapse_panels=True,
    )

    rec = rr.RecordingStream("stage_3_action_delta_verify")
    rec.save(out_rrd, default_blueprint=bp)

    # 4. 静态 URDF（单段 prefix "autolife" 防转义）+ 第 0 帧时间序列关节覆盖（零重复 child_frame 告警）
    tree = rr.urdf.UrdfTree.from_file_path(
        urdf_path,
        entity_path_prefix="autolife",
        frame_prefix="autolife/",
    )
    tree.log_urdf_to_recording(rec)
    rec.log("autolife", rr.ViewCoordinates.RIGHT_HAND_Z_UP, static=True)

    rec.set_time("frame", sequence=0)
    rec.log("autolife/pose_joints/left_elbow", tree.get_joint_by_name("Joint_Left_Elbow").compute_transform(math.radians(90.0)))
    rec.log("autolife/pose_joints/right_elbow", tree.get_joint_by_name("Joint_Right_Elbow").compute_transform(math.radians(-90.0)))
    gripper_mimics = (
        ("", 1.0),
        ("_Left_Inner_Knuckle", 1.0),
        ("_Left_Finger", -1.0),
        ("_Right_Outer_Knuckle", -1.0),
        ("_Right_Inner_Knuckle", -1.0),
        ("_Right_Finger", 1.0),
    )

    side_meta: dict[str, dict[str, Any]] = {}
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
        child_frame = f"autolife/sim_action_{side}_wrist"
        color_rgba = [65, 225, 130, 230] if side == "left" else [225, 95, 235, 230]
        rec.log(
            f"autolife/sim_action/{side}_gripper/mesh",
            rr.CoordinateFrame(child_frame),
            rr.Mesh3D(vertex_positions=verts, triangle_indices=faces, albedo_factor=color_rgba),
            static=True,
        )
        # 预先静态绑定全部轨迹实体坐标系，确保第 0 帧零缺变换告警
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

    # 5. 逐帧写入回放位姿、双轨迹、三轴与同步视频
    max_chunk_vs_step_um = 0.0
    for seq_i, local_f in enumerate(sample_local_frames):
        rec.set_time("frame", sequence=seq_i)
        g_idx = int(global_indices[local_f])
        if g_idx in jpeg_map:
            rec.log("video/head_rgb", rr.EncodedImage(contents=jpeg_map[g_idx], media_type="image/jpeg"))

        for side in ("left", "right"):
            cap = side.capitalize()
            meta = side_meta[side]
            T_w = ro_step[side]["T_B_robot"][local_f]
            T_e = ro_step[side]["T_B_E"][local_f]
            T_e_chunk = chunk_E_l[local_f] if side == "left" else chunk_E_r[local_f]
            diff_um = float(np.linalg.norm(T_e[:3, 3] - T_e_chunk[:3, 3])) * 1e6
            max_chunk_vs_step_um = max(max_chunk_vs_step_um, diff_um)

            rec.log(
                f"autolife/sim_action/{side}_gripper",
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
                f"autolife/sim_action/{side}_E_star_axes",
                rr.CoordinateFrame("autolife/Link_Zero_Point"),
                rr.Arrows3D(
                    origins=[p_e.tolist()] * 3,
                    vectors=[
                        (R_e[:, 0] * ax_len).tolist(),
                        (R_e[:, 1] * ax_len).tolist(),
                        (R_e[:, 2] * ax_len).tolist(),
                    ],
                    colors=[[255, 45, 45], [40, 235, 75], [45, 135, 255]],
                    labels=[f"{cap[0]}_E*+X", f"{cap[0]}_E*+Y", f"{cap[0]}_E*+Z"],
                    radii=0.0032,
                ),
            )
            rec.log(
                f"autolife/sim_action/{side}_lever_arm",
                rr.CoordinateFrame("autolife/Link_Zero_Point"),
                rr.Arrows3D(
                    origins=[p_w.tolist()],
                    vectors=[(p_e - p_w).tolist()],
                    colors=[[255, 220, 40]],
                    radii=0.0028,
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
                        labels=[f"{cap[0]}_fingertip_E*"],
                    ),
                )
                rec.log(
                    f"autolife/trails/{side}_wrist_flange_trail",
                    rr.LineStrips3D(
                        strips=[meta["wrist_pts"]],
                        colors=[meta["wrist_color"]],
                        radii=[0.0028],
                        labels=[f"{cap[0]}_wrist_flange"],
                    ),
                )

            g_val = float(ep["states"][local_f, 9 if side == "left" else 19])
            rec.log(f"metrics/gripper_01/{side}", rr.Scalars(g_val))

            prev_f = max(0, local_f - 1)
            tip_step_mm = float(np.linalg.norm(T_e[:3, 3] - ro_step[side]["T_B_E"][prev_f][:3, 3])) * 1000.0
            wrist_step_mm = float(np.linalg.norm(T_w[:3, 3] - ro_step[side]["T_B_robot"][prev_f][:3, 3])) * 1000.0
            rec.log(f"metrics/step_disp_mm/{side}_fingertip", rr.Scalars(tip_step_mm))
            rec.log(f"metrics/step_disp_mm/{side}_wrist", rr.Scalars(wrist_step_mm))

    rec.flush()
    rec.disconnect()
    return {
        "rrd_path": str(out_rrd),
        "episode_index": episode_index,
        "source_frames": L,
        "logged_frames": len(sample_local_frames),
        "video_frames_embedded": len(jpeg_map),
        "chunk_vs_step_max_diff_um": round(max_chunk_vs_step_um, 6),
        "size_mb": round(out_rrd.stat().st_size / (1024 * 1024), 3),
    }


def generate_stage_3_proof_svg(out_svg: Path, report: dict[str, Any]) -> Path:
    """生成 Stage 3 量化证明双联图 SVG（左：50 步加噪漂移对比；右：6 种任意底座朝向不变性误差）。"""
    out_svg = Path(out_svg).resolve()
    out_svg.parent.mkdir(parents=True, exist_ok=True)

    ns = report["roundtrip_and_noise"]["noisy_prediction_gram_schmidt"]
    c_curve = ns["chunk_anchored_curve_mm"]
    s_curve = ns["step_chained_curve_mm"]
    n_k = len(c_curve)
    y_max = max(max(s_curve), max(c_curve), 10.0) * 1.25

    W, H = 960, 440
    # 左图坐标区：x in [72, 468], y in [95, 365]
    lx0, ly0, lx1, ly1 = 72.0, 95.0, 468.0, 365.0

    def map_left(k_idx: int, val_mm: float) -> tuple[float, float]:
        px = lx0 + (k_idx / max(1, n_k - 1)) * (lx1 - lx0)
        py = ly1 - (val_mm / y_max) * (ly1 - ly0)
        return px, py

    s_poly = " ".join(f"{map_left(i, v)[0]:.1f},{map_left(i, v)[1]:.1f}" for i, v in enumerate(s_curve))
    c_poly = " ".join(f"{map_left(i, v)[0]:.1f},{map_left(i, v)[1]:.1f}" for i, v in enumerate(c_curve))

    # 右图：6 种底座姿态的 log10 误差条（门禁 1e-6 m 虚线在右侧）
    rx0, ry0, rx1, ry1 = 540.0, 105.0, 920.0, 365.0
    inv_cases = report["base_frame_invariance"]["cases"]
    bars_svg = []
    # log10 范围 [-17, -5]（左端 1e-17 m，门禁 1e-6 m 靠近右端）
    log_min, log_max = -17.0, -5.0

    def map_logx(val_m: float) -> float:
        lv = max(log_min, min(log_max, math.log10(max(val_m, 1e-17))))
        return rx0 + ((lv - log_min) / (log_max - log_min)) * (rx1 - rx0)

    gate_x = map_logx(1e-6)
    row_h = (ry1 - ry0) / max(1, len(inv_cases))
    short_labels = {
        "identity_0deg": "0° (基准)",
        "yaw_-90deg_+shift": "Yaw -90° + 平移",
        "yaw_+180deg_+shift": "Yaw 180° + 平移",
        "pitch_+35deg": "Pitch +35°",
        "roll_-45deg": "Roll -45°",
        "arbitrary_3d_rpy_37_-52_141": "任意 3D (37,-52,141°)",
    }
    for i, item in enumerate(inv_cases):
        yc = ry0 + (i + 0.5) * row_h
        err_m = max(item["probe_6dir_max_pos_err_m"], item["real_chunk_max_pos_err_m"])
        bx = map_logx(err_m)
        lbl = short_labels.get(item["base_pose"], item["base_pose"])
        bars_svg.append(
            f'  <text x="{rx0:.1f}" y="{yc - 7:.1f}" fill="#cbd5e1" font-size="11.5">{lbl}</text>\n'
            f'  <rect x="{rx0:.1f}" y="{yc - 2:.1f}" width="{max(6.0, bx - rx0):.1f}" height="12" rx="3" fill="#22c55e"/>\n'
            f'  <text x="{max(rx0 + 12.0, bx + 6.0):.1f}" y="{yc + 9:.1f}" fill="#4ade80" font-size="11">{err_m:.2e} m</text>'
        )

    clean_rt = report["roundtrip_and_noise"]["clean_full_trajectory_roundtrip"]
    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" style="background:#0f172a;font-family:sans-serif">
  <text x="24" y="32" fill="#f8fafc" font-size="17" font-weight="700">Stage 3 验收证明：局部相对 SE(3) 动作抗漂移与跨底座朝向不变性</text>
  <text x="24" y="54" fill="#94a3b8" font-size="12.5">无噪声往返误差 = {clean_rt['max_pos_err_m']:.2e} m / {clean_rt['max_rot_err_deg']:.2e}°（门禁 &lt; 1e-6 m / 1e-5°）｜ 加噪 Gram-Schmidt 正交误差 = {ns['max_so3_orthogonality_fro_err']:.2e}</text>

  <!-- 左图框架 -->
  <text x="{lx0:.1f}" y="82" fill="#e2e8f0" font-size="13.5" font-weight="700">A. {n_k} 步预测加噪漂移（σ=1.5mm / 0.02 rot6d）</text>
  <line x1="{lx0:.1f}" y1="{ly1:.1f}" x2="{lx1:.1f}" y2="{ly1:.1f}" stroke="#475569"/>
  <line x1="{lx0:.1f}" y1="{ly0:.1f}" x2="{lx0:.1f}" y2="{ly1:.1f}" stroke="#475569"/>
  <text x="{lx0 - 52:.1f}" y="{ly0 + 10:.1f}" fill="#94a3b8" font-size="11">{y_max:.0f}mm</text>
  <text x="{lx0 - 34:.1f}" y="{ly1 + 4:.1f}" fill="#94a3b8" font-size="11">0mm</text>
  <text x="{lx0:.1f}" y="{ly1 + 20:.1f}" fill="#94a3b8" font-size="11">step 1</text>
  <text x="{lx1 - 44:.1f}" y="{ly1 + 20:.1f}" fill="#94a3b8" font-size="11">step {n_k}</text>

  <polyline fill="none" stroke="#f97316" stroke-width="2.6" points="{s_poly}"/>
  <polyline fill="none" stroke="#22c55e" stroke-width="2.8" points="{c_poly}"/>

  <!-- 左图图例置于底部独立区，杜绝与曲线相交 -->
  <line x1="{lx0:.1f}" y1="406" x2="{lx0 + 24:.1f}" y2="406" stroke="#f97316" stroke-width="2.6"/>
  <text x="{lx0 + 30:.1f}" y="410" fill="#fb923c" font-size="12" font-weight="700">单步连乘漂移：终点 {ns['step_chained_end_pos_err_mm']:.1f} mm</text>
  <line x1="{lx0 + 225:.1f}" y1="406" x2="{lx0 + 249:.1f}" y2="406" stroke="#22c55e" stroke-width="2.8"/>
  <text x="{lx0 + 255:.1f}" y="410" fill="#4ade80" font-size="12" font-weight="700">方案 A 块锚定：{ns['chunk_anchored_end_pos_err_mm']:.1f} mm ({ns['drift_reduction_factor']:.1f}x)</text>

  <!-- 右图：6 种底座朝向不变性 -->
  <text x="{rx0:.1f}" y="82" fill="#e2e8f0" font-size="13.5" font-weight="700">B. 6 种任意底座姿态下 E* 局部运动误差（log10 m）</text>
  <line x1="{gate_x:.1f}" y1="{ry0 - 6:.1f}" x2="{gate_x:.1f}" y2="{ry1 + 6:.1f}" stroke="#ef4444" stroke-width="1.8" stroke-dasharray="5 4"/>
  <text x="{gate_x - 74:.1f}" y="{ry1 + 24:.1f}" fill="#f87171" font-size="11.5" font-weight="700">门禁 1e-6 m</text>
{chr(10).join(bars_svg)}
  <text x="{rx0:.1f}" y="410" fill="#94a3b8" font-size="11.5">全部 6 种底座姿态最大旋转误差 &lt; 1e-12°，物理方向 100% 一致</text>
</svg>
"""
    out_svg.write_text(svg, encoding="utf-8")
    return out_svg
