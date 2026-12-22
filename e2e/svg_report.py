"""6 面板 Stage 1->5 闭环与四组曲线对比工程证明 SVG 绘制（精确坐标轴缩放、0 步安全、零文本碰撞）。"""

from __future__ import annotations

import html
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

__all__ = [
    "fmt_pct",
    "generate_stage_1_to_5_svg",
]


def fmt_pct(frac: float) -> str:
    """保留小数精度并保证任何严格小于 1.0 的比例（含 nextafter(1,0)）绝不误显为 100%。"""
    f = float(frac)
    if f >= 1.0:
        return "100%"
    if f <= 0.0:
        return "0%"
    pct = 100.0 * f
    if round(pct, 1) >= 100.0:
        return f"{min(99.99, math.floor(pct * 100.0) / 100.0):.2f}%"
    return f"{pct:.1f}%"


def _polyline_points(
    xs: np.ndarray,
    ys: np.ndarray,
    x0: float,
    y0: float,
    pw: float,
    ph: float,
    y_min: float,
    y_max: float,
) -> str:
    n = len(ys)
    if n == 0:
        return ""
    step = max(1, n // 360)
    idxs = list(range(0, n, step))
    if idxs[-1] != n - 1:
        idxs.append(n - 1)
    pts: list[str] = []
    span = max(1e-9, y_max - y_min)
    x_span = max(1.0, float(xs[-1] - xs[0])) if n > 1 else 1.0
    for i in idxs:
        px = x0 + (((float(xs[i]) - float(xs[0])) / x_span) * pw if n > 1 else 0.5 * pw)
        py = y0 + ph - ((float(ys[i]) - y_min) / span) * ph
        py = max(y0, min(y0 + ph, py))
        pts.append(f"{px:.1f},{py:.1f}")
    return " ".join(pts)


def _append_card_scaffold(
    lines: list[str],
    *,
    px0: int,
    py0: int,
    pw_card: int,
    ph_card: int,
    gx: int,
    gy: int,
    gw: int,
    gh: int,
    title: str,
    legend_items: Sequence[tuple[str, str]],
    legend_step_x: int,
    legend_line_len: int,
    legend_text_dx: int,
    legend_y_off: int = 48,
    legend_stroke_w: float = 2.4,
) -> None:
    lines.append(f'<rect x="{px0}" y="{py0}" width="{pw_card}" height="{ph_card}" rx="10" fill="#161b22" stroke="#30363d"/>')
    lines.append(f'<text x="{px0 + 18}" y="{py0 + 28}" class="ptitle">{html.escape(title)}</text>')
    for ci, (lbl, col) in enumerate(legend_items):
        lx = px0 + 18 + ci * legend_step_x
        ly = py0 + legend_y_off
        lines.append(
            f'<line x1="{lx}" y1="{ly}" x2="{lx + legend_line_len}" y2="{ly}" stroke="{col}" stroke-width="{legend_stroke_w}"/>'
        )
        lines.append(f'<text x="{lx + legend_text_dx}" y="{ly + 4}" class="leg">{lbl}</text>')
    lines.append(f'<rect x="{gx}" y="{gy}" width="{gw}" height="{gh}" fill="#0d1117" stroke="#21262d"/>')


def _append_y_ticks(
    lines: list[str],
    *,
    gx: int,
    gy: int,
    gw: int,
    gh: int,
    y_min: float,
    y_max: float,
    tick_values: Sequence[float],
    fmt: str,
) -> None:
    span = max(1e-9, y_max - y_min)
    for yv in tick_values:
        yy = gy + gh - ((yv - y_min) / span) * gh
        lines.append(f'<line x1="{gx}" y1="{yy:.1f}" x2="{gx + gw}" y2="{yy:.1f}" stroke="#21262d" stroke-dasharray="3,3"/>')
        lines.append(f'<text x="{gx - 8}" y="{yy + 4:.1f}" text-anchor="end" class="tick">{format(yv, fmt)}</text>')


def _auto_bounds(values: np.ndarray, *, default_lo: float, default_hi: float) -> tuple[float, float]:
    if values.size == 0:
        return default_lo, default_hi
    lo = math.floor((float(values.min()) - 0.05) * 10.0) / 10.0
    hi = math.ceil((float(values.max()) + 0.05) * 10.0) / 10.0
    if hi - lo < 0.2:
        lo, hi = lo - 0.1, hi + 0.1
    return lo, hi


def generate_stage_1_to_5_svg(
    out_svg: Path | str,
    report: Mapping[str, Any],
    trace: Mapping[str, Any],
) -> dict[str, Any]:
    """生成 6 面板 Stage 1->5 闭环与四组曲线对比 SVG（覆盖 Stage 2/3/4/5，零硬编码、零碰撞）。"""
    out_path = Path(out_svg).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)

    W, H = 1440, 1280
    pub_eef = trace.get("published_eef_commands") or []
    n_cmd = len(pub_eef)
    q_l = np.array([c["quat_left_in_robot"] for c in pub_eef], dtype=np.float64).reshape(-1, 4)
    q_r = np.array([c["quat_right_in_robot"] for c in pub_eef], dtype=np.float64).reshape(-1, 4)

    fc = trace["four_curves"]
    fc_l, fc_r = fc["left"], fc["right"]
    n_fc = int(fc["n_frames"])
    xs_fc = np.arange(n_fc, dtype=np.float64)
    xs_cmd = np.arange(n_cmd, dtype=np.float64)

    s1r = report["stage_1_data_filter"]
    s3r = report["stage_3_action_chunks"]
    s4r = report["stage_4_head_camera_and_state_loop"]
    s5r = report["stage_5_safe_motion_and_7dof_ik"]
    fc_m = report["four_curve_stage2_to_4_proof"]

    ws_l_pct = fmt_pct(s4r["wrist_workspace_bounds"]["left"]["within_stage5_default_ws_fraction"])
    ws_r_pct = fmt_pct(s4r["wrist_workspace_bounds"]["right"]["within_stage5_default_ws_fraction"])
    estop_cnt = 1 if s5r.get("estop_triggered") else 0
    total_flips = (
        int(s5r["quaternion_continuity"]["left"]["sign_flips"])
        + int(s5r["quaternion_continuity"]["right"]["sign_flips"])
    )

    sub_text = (
        f"S1:{s1r['verdict']} ({s1r['kept_frames']}/{s1r['total_ref_frames']}) | "
        f"S3:{s3r['n_chunks']} chunks (k={s3r['k_exec']}) | "
        f"S4 WS:({ws_l_pct}/{ws_r_pct}) | "
        f"S5:{s5r['published_steps']}/{s5r['requested_transitions']} steps, "
        f"{estop_cnt} E-Stops, {total_flips} Flips"
    )
    badge_color = "#3fb950" if report["overall_status"] == "PASS" else "#f85149"
    lines: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
        "<defs><style>",
        'text { font-family: "DejaVu Sans", Arial, sans-serif; }',
        ".title { font-size: 20px; font-weight: 700; fill: #f0f6fc; }",
        ".sub { font-size: 13px; fill: #9fb3c8; }",
        ".ptitle { font-size: 14px; font-weight: 700; fill: #e6edf3; }",
        ".tick { font-size: 11px; fill: #8b949e; }",
        ".leg { font-size: 11px; fill: #d0d7de; }",
        ".badge { font-size: 12px; font-weight: 700; fill: #0d1117; }",
        "</style></defs>",
        f'<rect width="{W}" height="{H}" fill="#0d1117"/>',
        f'<rect x="20" y="16" width="{W - 40}" height="74" rx="10" fill="#161b22" stroke="#30363d"/>',
        f'<text x="38" y="45" class="title">{html.escape("Stage 1 -> Stage 5 AutoLife 310 Verification & 4-Curve Proof")}</text>',
        f'<text x="38" y="72" class="sub">{html.escape(sub_text)}</text>',
        f'<rect x="{W - 166}" y="32" width="128" height="38" rx="8" fill="{badge_color}"/>',
        f'<text x="{W - 102}" y="56" text-anchor="middle" class="badge">{html.escape(str(report["overall_status"]))}</text>',
    ]

    # Row 1 Panel 1: RAW vs PROCESSED Stage 2-3 Right dY Step (mm)
    px0, py0, pw_card, ph_card = 20, 108, 690, 360
    gx, gy, gw, gh = px0 + 62, py0 + 68, pw_card - 90, 240
    r_pika_dy = fc_r["raw_pika_local_dp_mm"][:, 1]
    r_auto_dy = fc_r["raw_autolife_wrist_dp_mm"][:, 1]
    p_pika_dy = fc_r["proc_pika_estar_dp_mm"][:, 1]
    p_auto_dy = fc_r["proc_autolife_estar_dp_mm"][:, 1]
    raw_dy_exact = float(np.max(np.abs(r_pika_dy - r_auto_dy))) if n_fc > 1 else 0.0
    proc_dy_exact = float(np.max(np.abs(p_pika_dy - p_auto_dy))) if n_fc > 1 else 0.0
    y_abs = (
        max(2.0, float(np.max(np.abs(np.concatenate([r_pika_dy, r_auto_dy, p_pika_dy, p_auto_dy])))) * 1.15)
        if n_fc > 0
        else 5.0
    )
    _append_card_scaffold(
        lines,
        px0=px0, py0=py0, pw_card=pw_card, ph_card=ph_card,
        gx=gx, gy=gy, gw=gw, gh=gh,
        title=f"1. Stage 2-3 4-Curve Right dY (mm): Raw {raw_dy_exact:.2f}mm -> Proc {proc_dy_exact:.4f}mm",
        legend_items=(
            ("1_raw_pika", "#ff8787"), ("2_raw_auto", "#74c0fc"),
            ("3_proc_pika", "#51cf66"), ("4_proc_auto", "#ffd43b"),
        ),
        legend_step_x=155, legend_line_len=18, legend_text_dx=24,
    )
    _append_y_ticks(lines, gx=gx, gy=gy, gw=gw, gh=gh, y_min=-y_abs, y_max=y_abs,
                    tick_values=[f * y_abs for f in (-1.0, -0.5, 0.0, 0.5, 1.0)], fmt="+.1f")
    if n_fc > 0:
        for arr, col, sw, extra in (
            (r_pika_dy, "#ff8787", "1.5", ' stroke-opacity="0.7"'),
            (r_auto_dy, "#74c0fc", "1.5", ' stroke-opacity="0.7"'),
            (p_pika_dy, "#51cf66", "2.6", ""),
            (p_auto_dy, "#ffd43b", "1.3", ""),
        ):
            lines.append(
                f'<polyline fill="none" stroke="{col}" stroke-width="{sw}"{extra} '
                f'points="{_polyline_points(xs_fc, arr, gx, gy, gw, gh, -y_abs, y_abs)}"/>'
            )
    lines.append(f'<text x="{gx + gw / 2:.1f}" y="{py0 + ph_card - 14}" text-anchor="middle" class="tick">Episode Frame Index (0 .. {max(0, n_fc - 1)})</text>')

    # Row 1 Panel 2: 4-Curve Right Gripper
    px0, py0, pw_card, ph_card = 730, 108, 690, 360
    gx, gy, gw, gh = px0 + 62, py0 + 68, pw_card - 90, 240
    _append_card_scaffold(
        lines,
        px0=px0, py0=py0, pw_card=pw_card, ph_card=ph_card,
        gx=gx, gy=gy, gw=gw, gh=gh,
        title=(
            f"2. 4-Curve Gripper Right: Raw r={fc_m['right']['raw_gripper_pearson_corr']:+.3f}"
            f" -> Proc r={fc_m['right']['proc_gripper_pearson_corr']:+.4f} "
            f"(diff={fc_m['right']['proc_gripper_01_max_abs_diff']:.4f})"
        ),
        legend_items=(
            ("1_raw_pika(mm/100)", "#ff8787"), ("2_raw_auto(deg/360)", "#74c0fc"),
            ("3_proc_pika(g01)", "#51cf66"), ("4_proc_auto(g01)", "#ffd43b"),
        ),
        legend_step_x=165, legend_line_len=16, legend_text_dx=21,
    )
    _append_y_ticks(lines, gx=gx, gy=gy, gw=gw, gh=gh, y_min=0.0, y_max=1.0,
                    tick_values=(0.0, 0.25, 0.5, 0.75, 1.0), fmt=".2f")
    if n_fc > 0:
        for arr, col, sw, extra in (
            (fc_r["raw_pika_gripper_mm"] / 100.0, "#ff8787", "1.6", ' stroke-dasharray="5,3"'),
            (fc_r["raw_autolife_motor_deg"] / 360.0, "#74c0fc", "1.8", ' stroke-dasharray="4,3"'),
            (fc_r["proc_pika_gripper_01"], "#51cf66", "2.8", ""),
            (fc_r["proc_autolife_gripper_01"], "#ffd43b", "1.3", ""),
        ):
            lines.append(
                f'<polyline fill="none" stroke="{col}" stroke-width="{sw}"{extra} '
                f'points="{_polyline_points(xs_fc, arr, gx, gy, gw, gh, 0.0, 1.0)}"/>'
            )
    lines.append(f'<text x="{gx + gw / 2:.1f}" y="{py0 + ph_card - 14}" text-anchor="middle" class="tick">Episode Frame Index (0 .. {max(0, n_fc - 1)})</text>')

    # Row 2 Panel 3: Stage 4 Head Camera Frame C Depth z_C (m)
    px0, py0, pw_card, ph_card = 20, 488, 690, 360
    gx, gy, gw, gh = px0 + 62, py0 + 68, pw_card - 90, 240
    if n_fc > 0:
        z_pl = np.asarray(fc_l["proc_pika_cam_xyz_m"], dtype=np.float64).reshape(n_fc, 3)[:, 2]
        z_al = np.asarray(fc_l["proc_autolife_cam_xyz_m"], dtype=np.float64).reshape(n_fc, 3)[:, 2]
        z_pr = np.asarray(fc_r["proc_pika_cam_xyz_m"], dtype=np.float64).reshape(n_fc, 3)[:, 2]
        z_ar = np.asarray(fc_r["proc_autolife_cam_xyz_m"], dtype=np.float64).reshape(n_fc, 3)[:, 2]
        z_lo, z_hi = _auto_bounds(np.concatenate([z_pl, z_al, z_pr, z_ar]), default_lo=0.0, default_hi=1.0)
    else:
        z_pl = z_al = z_pr = z_ar = np.zeros(0, dtype=np.float64)
        z_lo, z_hi = 0.0, 1.0
    _append_card_scaffold(
        lines,
        px0=px0, py0=py0, pw_card=pw_card, ph_card=ph_card,
        gx=gx, gy=gy, gw=gw, gh=gh,
        title=(
            f"3. Stage 4 Cam C Depth z_C (m): "
            f"L err={fc_m['left']['proc_cam_c_max_pos_diff_mm']:.4f}mm, "
            f"R err={fc_m['right']['proc_cam_c_max_pos_diff_mm']:.4f}mm"
        ),
        legend_items=(
            ("3_pika_L_zC", "#51cf66"), ("4_auto_L_zC", "#ffd43b"),
            ("3_pika_R_zC", "#e879f9"), ("4_auto_R_zC", "#4dabf7"),
        ),
        legend_step_x=155, legend_line_len=18, legend_text_dx=24,
    )
    _append_y_ticks(lines, gx=gx, gy=gy, gw=gw, gh=gh, y_min=z_lo, y_max=z_hi,
                    tick_values=[z_lo + (z_hi - z_lo) * (ti / 4.0) for ti in range(5)], fmt=".2f")
    if n_fc > 0:
        for arr, col, sw in ((z_pl, "#51cf66", "2.6"), (z_al, "#ffd43b", "1.3"), (z_pr, "#e879f9", "2.6"), (z_ar, "#4dabf7", "1.3")):
            lines.append(f'<polyline fill="none" stroke="{col}" stroke-width="{sw}" points="{_polyline_points(xs_fc, arr, gx, gy, gw, gh, z_lo, z_hi)}"/>')
    lines.append(f'<text x="{gx + gw / 2:.1f}" y="{py0 + ph_card - 14}" text-anchor="middle" class="tick">Episode Frame Index (0 .. {max(0, n_fc - 1)})</text>')

    # Row 2 Panel 4: Stage 4 Inter-Hand Relative H_t = inv(T_EL)@T_ER (m)
    px0, py0, pw_card, ph_card = 730, 488, 690, 360
    gx, gy, gw, gh = px0 + 62, py0 + 68, pw_card - 90, 240
    h_p, h_a = fc["inter_hand_pika_xyz_m"], fc["inter_hand_autolife_xyz_m"]
    h_lo, h_hi = _auto_bounds(
        np.concatenate([h_p.ravel(), h_a.ravel()]) if n_fc > 0 else np.zeros(0),
        default_lo=-0.5,
        default_hi=0.5,
    )
    _append_card_scaffold(
        lines,
        px0=px0, py0=py0, pw_card=pw_card, ph_card=ph_card,
        gx=gx, gy=gy, gw=gw, gh=gh,
        title=f"4. Stage 4 Inter-Hand H_t=inv(T_EL)@T_ER (m): Max Err={fc_m['inter_hand_H_t_max_pos_diff_mm']:.4f}mm",
        legend_items=(
            ("3_pika_Hx", "#ff6b6b"), ("3_pika_Hy", "#51cf66"), ("3_pika_Hz", "#4dabf7"),
            ("4_auto_Hx", "#ffd43b"), ("4_auto_Hy", "#e879f9"), ("4_auto_Hz", "#66d9e8"),
        ),
        legend_step_x=108, legend_line_len=14, legend_text_dx=18, legend_stroke_w=2.2,
    )
    _append_y_ticks(lines, gx=gx, gy=gy, gw=gw, gh=gh, y_min=h_lo, y_max=h_hi,
                    tick_values=[h_lo + (h_hi - h_lo) * (ti / 4.0) for ti in range(5)], fmt="+.2f")
    if n_fc > 0:
        for ci, (cp, ca) in enumerate((("#ff6b6b", "#ffd43b"), ("#51cf66", "#e879f9"), ("#4dabf7", "#66d9e8"))):
            lines.append(f'<polyline fill="none" stroke="{cp}" stroke-width="2.6" points="{_polyline_points(xs_fc, h_p[:, ci], gx, gy, gw, gh, h_lo, h_hi)}"/>')
            lines.append(f'<polyline fill="none" stroke="{ca}" stroke-width="1.3" points="{_polyline_points(xs_fc, h_a[:, ci], gx, gy, gw, gh, h_lo, h_hi)}"/>')
    lines.append(f'<text x="{gx + gw / 2:.1f}" y="{py0 + ph_card - 14}" text-anchor="middle" class="tick">Episode Frame Index (0 .. {max(0, n_fc - 1)})</text>')

    # Row 3 Panels 5 & 6: Stage 5 ROS 2 Quaternions Left & Right (strict [-1.05, +1.05])
    q_colors = ("#ff6b6b", "#51cf66", "#4dabf7", "#ffd43b")
    q_names = ("qx", "qy", "qz", "qw")
    q_ymin, q_ymax = -1.05, 1.05
    for p_idx, (side_lbl, q_arr, px0) in enumerate((("Left", q_l, 20), ("Right", q_r, 730))):
        pw_card, ph_card = 690, 392
        py0 = 868
        gx, gy, gw, gh = px0 + 62, py0 + 70, pw_card - 90, 270
        cont = s5r["quaternion_continuity"][side_lbl.lower()]
        ik_arm = s5r["ik_7dof_kinematics"][side_lbl.lower()]
        _append_card_scaffold(
            lines,
            px0=px0, py0=py0, pw_card=pw_card, ph_card=ph_card,
            gx=gx, gy=gy, gw=gw, gh=gh,
            title=(
                f"{p_idx + 5}. Stage 5 ROS2 Quat {side_lbl} "
                f"(flips={cont['sign_flips']}, min_dot={cont['min_adjacent_dot']:.5f}, "
                f"IK={ik_arm['max_pos_err_mm']:.4f}mm)"
            ),
            legend_items=list(zip(q_names, q_colors)),
            legend_step_x=86, legend_line_len=20, legend_text_dx=26, legend_y_off=49, legend_stroke_w=2.5,
        )
        _append_y_ticks(lines, gx=gx, gy=gy, gw=gw, gh=gh, y_min=q_ymin, y_max=q_ymax,
                        tick_values=(-1.0, -0.5, 0.0, 0.5, 1.0), fmt="+.1f")
        if n_cmd > 0:
            for ci, qc in enumerate(q_colors):
                pts = _polyline_points(xs_cmd, q_arr[:, ci], gx, gy, gw, gh, q_ymin, q_ymax)
                lines.append(f'<polyline fill="none" stroke="{qc}" stroke-width="2.0" points="{pts}"/>')
        else:
            lines.append(
                f'<text x="{gx + gw / 2:.1f}" y="{gy + gh / 2:.1f}" text-anchor="middle" class="sub">'
                "No published ROS2 EEF commands (0 steps)</text>"
            )
        lines.append(f'<text x="{gx + gw / 2:.1f}" y="{py0 + ph_card - 14}" text-anchor="middle" class="tick">Published ROS2 Step Index (0 .. {max(0, n_cmd - 1)})</text>')

    lines.append("</svg>")
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {"svg_path": str(out_path), "width": W, "height": H, "size_bytes": out_path.stat().st_size}
