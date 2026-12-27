"""AutoLife 310 真机 ``live_ba`` 标定外参 3D->2D 视觉叠画与三路虚拟相机拼图（零 ``verification`` 依赖）。"""

from __future__ import annotations

from typing import Any, Mapping

import numpy as np

from gripper_mapping import build_gripper_mapper
from robot_posture.config_loader import RobotPostureConfig
from robot_posture.e_star_subdivider import SubdividedTrajectory
from robot_safety.safety_types import RobotObservation
from se3_math import (
    invert_validated_se3,
    pose_to_se3,
    validate_se3,
)
from virtual_camera import (
    CAMERA_SLOTS,
    CameraIntrinsics,
    build_virtual_camera_rig,
    head_camera_extrinsic,
    project_points_in_camera_to_raw_uv,
)


def resolve_head_link_pose_from_obs(obs: RobotObservation, cfg: RobotPostureConfig) -> tuple[np.ndarray, str]:
    if obs.head_pos is not None and obs.head_quat_xyzw is not None:
        return pose_to_se3(obs.head_pos, obs.head_quat_xyzw), "obs.head_pose"
    if obs.leg_waist_deg is not None and obs.neck_deg is not None:
        return cfg.autolife_kinematics.body_fk(obs.leg_waist_deg, obs.neck_deg), "obs.joints_fk"
    raise ValueError("Need head pose or leg/waist and neck feedback.")


def _assert_ascii(text: str, name: str) -> None:
    if not text.isascii():
        raise ValueError(f"{name} must be pure ASCII for OpenCV rendering, got {text!r}.")


def _resolve_head_extrinsic(cfg: RobotPostureConfig, *, use_cad: bool, head_rectified_to_shell: bool) -> np.ndarray:
    if use_cad:
        return cfg.active_autolife_model_extrinsics["head"].T_parent_from_optical
    return head_camera_extrinsic(cfg, "autolife_real", rectify_to_shell=head_rectified_to_shell)


def _in_canvas(u: float, v: float, w: int, h: int, margin: int = 0) -> bool:
    return bool(-margin <= u < w + margin and -margin <= v < h + margin)


def _draw_e_star_triad(
    cv2_mod: Any,
    canvas: np.ndarray,
    T_C_E: np.ndarray,
    cam: CameraIntrinsics,
    *,
    tag: str,
    origin_bgr: tuple[int, int, int],
    axis_len_m: float,
) -> dict[str, Any]:
    h, w = int(canvas.shape[0]), int(canvas.shape[1])
    o_c = T_C_E[:3, 3]
    R_ce = T_C_E[:3, :3]
    pts = np.vstack([o_c, o_c + axis_len_m * R_ce[:, 0], o_c + axis_len_m * R_ce[:, 1], o_c + axis_len_m * R_ce[:, 2]])
    uv, valid = project_points_in_camera_to_raw_uv(pts, cam)

    info: dict[str, Any] = {
        "xyz_cam_m": [float(x) for x in o_c],
        "z_cam_m": float(o_c[2]),
        "origin_valid": bool(valid[0]),
        "origin_uv_px": [float(uv[0, 0]), float(uv[0, 1])] if valid[0] else None,
        "in_bounds": bool(valid[0] and _in_canvas(float(uv[0, 0]), float(uv[0, 1]), w, h)),
        "axes_uv_px": {},
    }
    if not valid[0] or not _in_canvas(float(uv[0, 0]), float(uv[0, 1]), w, h, margin=w):
        return info

    p0 = (int(round(float(uv[0, 0]))), int(round(float(uv[0, 1]))))
    axis_specs = ((1, (0, 0, 255), "+X"), (2, (0, 220, 0), "+Y"), (3, (255, 120, 0), "+Z"))
    for idx, bgr, lbl in axis_specs:
        if not valid[idx] or not _in_canvas(float(uv[idx, 0]), float(uv[idx, 1]), w, h, margin=w):
            continue
        p1 = (int(round(float(uv[idx, 0]))), int(round(float(uv[idx, 1]))))
        info["axes_uv_px"][lbl] = [float(uv[idx, 0]), float(uv[idx, 1])]
        cv2_mod.arrowedLine(canvas, p0, p1, bgr, 2, tipLength=0.22, line_type=cv2_mod.LINE_AA)
        if 4 <= p1[0] <= w - 42 and 16 <= p1[1] <= h - 6:
            cv2_mod.putText(
                canvas, f"{tag}{lbl}", (p1[0] + 3, p1[1] - 3), cv2_mod.FONT_HERSHEY_SIMPLEX, 0.42, bgr, 1, cv2_mod.LINE_AA
            )
    if info["in_bounds"]:
        cv2_mod.circle(canvas, p0, 6, (0, 0, 0), -1, lineType=cv2_mod.LINE_AA)
        cv2_mod.circle(canvas, p0, 4, origin_bgr, -1, lineType=cv2_mod.LINE_AA)
        cv2_mod.putText(
            canvas, f"{tag}_E*", (p0[0] + 7, p0[1] + 13), cv2_mod.FONT_HERSHEY_SIMPLEX, 0.44, origin_bgr, 1, cv2_mod.LINE_AA
        )
    return info


def render_head_ar_overlay(
    head_bgr: np.ndarray,
    obs: RobotObservation,
    cfg: RobotPostureConfig,
    *,
    planned_traj: SubdividedTrajectory | None = None,
    after_obs: RobotObservation | None = None,
    active_arms: tuple[str, ...] = ("left", "right"),
    head_rectified_to_shell: bool = False,
    compare_cad_extrinsic: bool = False,
    axis_len_m: float = 0.06,
    title_ascii: str = "AutoLife 310 Live-BA E* Paper-to-Real Overlay",
) -> tuple[np.ndarray, dict[str, Any]]:
    """在原生 640x480 头摄 BGR 画面上叠画 ``live_ba`` 规范指尖系 ``E*``、预测手腕圆弧与实测落点。"""
    import cv2

    _assert_ascii(title_ascii, "title_ascii")
    arr = np.asarray(head_bgr)
    cam_head = cfg.autolife_cameras["head"]
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError(f"head_bgr must be HxWx3 BGR image, got shape={arr.shape}.")
    if (int(arr.shape[0]), int(arr.shape[1])) != (cam_head.height, cam_head.width):
        raise ValueError(
            f"head_bgr resolution {(arr.shape[1], arr.shape[0])} does not match calibrated head {(cam_head.width, cam_head.height)}."
        )

    canvas = arr.copy()
    h, w = int(canvas.shape[0]), int(canvas.shape[1])
    T_B_head, head_src = resolve_head_link_pose_from_obs(obs, cfg)
    T_B_Ch_real = T_B_head @ _resolve_head_extrinsic(cfg, use_cad=False, head_rectified_to_shell=head_rectified_to_shell)
    T_Ch_B_real = invert_validated_se3(validate_se3(T_B_Ch_real))

    T_Ch_B_cad: np.ndarray | None = None
    if compare_cad_extrinsic:
        T_B_Ch_cad = T_B_head @ _resolve_head_extrinsic(cfg, use_cad=True, head_rectified_to_shell=False)
        T_Ch_B_cad = invert_validated_se3(validate_se3(T_B_Ch_cad))

    ak = cfg.autolife_kinematics
    origin_colors = {"left": (110, 245, 70), "right": (245, 95, 245)}
    diagnostics: dict[str, Any] = {
        "head_pose_source": head_src,
        "extrinsic_preset": cfg.autolife_real_extrinsic_preset,
        "image_size": [w, h],
        "arms": {},
    }

    if planned_traj is not None:
        for side in active_arms:
            w_pts_b = np.stack([T[:3, 3] for T in planned_traj.wrist_targets_se3[side]], axis=0)
            housing_pts_b = np.stack(
                [(T @ np.array([-0.11, 0.0, 0.0, 1.0], dtype=np.float64))[:3] for T in planned_traj.tip_targets_se3[side]],
                axis=0,
            )
            e_pts_b = np.stack([T[:3, 3] for T in planned_traj.tip_targets_se3[side]], axis=0)
            for arc_pts_b, line_bgr in ((w_pts_b, (0, 215, 255)), (housing_pts_b, (0, 235, 255))):
                arc_pts_c = arc_pts_b @ T_Ch_B_real[:3, :3].T + T_Ch_B_real[:3, 3]
                a_uv, a_ok = project_points_in_camera_to_raw_uv(arc_pts_c, cam_head)
                prev_ap: tuple[int, int] | None = None
                for idx in range(a_uv.shape[0]):
                    if a_ok[idx] and _in_canvas(float(a_uv[idx, 0]), float(a_uv[idx, 1]), w, h, margin=w):
                        pt = (int(round(float(a_uv[idx, 0]))), int(round(float(a_uv[idx, 1]))))
                        if prev_ap is not None:
                            cv2.line(canvas, prev_ap, pt, line_bgr, 2, cv2.LINE_AA)
                        cv2.circle(canvas, pt, 2, line_bgr, -1, cv2.LINE_AA)
                        prev_ap = pt
                    else:
                        prev_ap = None
            e_pts_c = e_pts_b @ T_Ch_B_real[:3, :3].T + T_Ch_B_real[:3, 3]
            e_uv, e_ok = project_points_in_camera_to_raw_uv(e_pts_c, cam_head)
            prev_ep: tuple[int, int] | None = None
            for idx in range(e_uv.shape[0]):
                if e_ok[idx] and _in_canvas(float(e_uv[idx, 0]), float(e_uv[idx, 1]), w, h, margin=w):
                    pt = (int(round(float(e_uv[idx, 0]))), int(round(float(e_uv[idx, 1]))))
                    if prev_ep is not None:
                        cv2.line(canvas, prev_ep, pt, (255, 255, 255), 1, cv2.LINE_AA)
                    prev_ep = pt
                else:
                    prev_ep = None
            if e_ok[-1] and _in_canvas(float(e_uv[-1, 0]), float(e_uv[-1, 1]), w, h):
                tgt_pt = (int(round(float(e_uv[-1, 0]))), int(round(float(e_uv[-1, 1]))))
                cv2.circle(canvas, tgt_pt, 9, (0, 180, 255), 2, cv2.LINE_AA)
                tag_s = "L" if side == "left" else "R"
                cv2.putText(
                    canvas, f"{tag_s}_GOAL", (tgt_pt[0] + 10, tgt_pt[1] - 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.40, (0, 200, 255), 1, cv2.LINE_AA,
                )

    for side in ("left", "right"):
        tag = "L" if side == "left" else "R"
        wp, wq = obs.get_arm_pose(side)
        T_B_w = pose_to_se3(wp, wq)
        T_we = ak.T_wrist_from_e_star(side, cfg.gripper_reference)
        T_B_E = T_B_w @ T_we
        T_C_E = T_Ch_B_real @ T_B_E
        arm_diag = _draw_e_star_triad(
            cv2, canvas, T_C_E, cam_head, tag=tag, origin_bgr=origin_colors[side], axis_len_m=axis_len_m
        )

        if T_Ch_B_cad is not None:
            o_cad = (T_Ch_B_cad @ T_B_E)[:3, 3].reshape(1, 3)
            uv_cad, ok_cad = project_points_in_camera_to_raw_uv(o_cad, cam_head)
            if ok_cad[0]:
                u_c, v_c = float(uv_cad[0, 0]), float(uv_cad[0, 1])
                arm_diag["cad_origin_uv_px"] = [u_c, v_c]
                if arm_diag["origin_uv_px"] is not None:
                    du = arm_diag["origin_uv_px"][0] - u_c
                    dv = arm_diag["origin_uv_px"][1] - v_c
                    arm_diag["live_ba_minus_cad_uv_px"] = [float(du), float(dv)]
                    arm_diag["live_ba_minus_cad_norm_px"] = float(np.hypot(du, dv))
                if _in_canvas(u_c, v_c, w, h, margin=w):
                    pc = (int(round(u_c)), int(round(v_c)))
                    cv2.circle(canvas, pc, 5, (165, 165, 165), 1, cv2.LINE_AA)
                    cv2.putText(canvas, f"{tag}_CAD", (pc[0] + 6, pc[1] - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (175, 175, 175), 1, cv2.LINE_AA)
                    if arm_diag["origin_uv_px"] is not None:
                        pr = (int(round(arm_diag["origin_uv_px"][0])), int(round(arm_diag["origin_uv_px"][1])))
                        cv2.line(canvas, pc, pr, (150, 150, 150), 1, cv2.LINE_AA)

        if after_obs is not None:
            ap, aq = after_obs.get_arm_pose(side)
            T_B_E_after = pose_to_se3(ap, aq) @ T_we
            o_after_c = (T_Ch_B_real @ T_B_E_after)[:3, 3].reshape(1, 3)
            uv_aft, ok_aft = project_points_in_camera_to_raw_uv(o_after_c, cam_head)
            if ok_aft[0]:
                ua, va = float(uv_aft[0, 0]), float(uv_aft[0, 1])
                arm_diag["after_origin_uv_px"] = [ua, va]
                if _in_canvas(ua, va, w, h):
                    pa = (int(round(ua)), int(round(va)))
                    cv2.drawMarker(canvas, pa, (255, 255, 0), cv2.MARKER_CROSS, 14, 2, cv2.LINE_AA)
                    cv2.putText(canvas, f"{tag}_MEAS", (pa[0] + 8, pa[1] + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (255, 255, 0), 1, cv2.LINE_AA)

        diagnostics["arms"][side] = arm_diag

    banner = canvas.copy()
    cv2.rectangle(banner, (0, 0), (w, 46), (18, 18, 18), -1)
    cv2.addWeighted(banner, 0.72, canvas, 0.28, 0.0, canvas)
    cv2.putText(canvas, title_ascii, (10, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (240, 240, 240), 1, cv2.LINE_AA)
    legend = "Axes:+X(Red) +Y(Grn) +Z(Blu) | WristArc(Yel) Goal(Org) Settled(Cyn+)"
    if compare_cad_extrinsic:
        legend += " CAD(Gry)"
    cv2.putText(canvas, legend, (10, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (200, 220, 240), 1, cv2.LINE_AA)
    return canvas, diagnostics


def render_virtual_camera_2x3_grid(
    raw_bgr_by_slot: Mapping[str, np.ndarray],
    cfg: RobotPostureConfig,
    *,
    obs: RobotObservation | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """生成上排原生三路 BGR（叠画实测指尖开口刻度）与下排统一虚拟相机重映射结果的 ``2x3`` 拼图。"""
    import cv2

    rig_real = build_virtual_camera_rig(cfg, profile="autolife_real")
    remapped = rig_real.remap_all(raw_bgr_by_slot)
    gm = build_gripper_mapper(cfg)
    ak = cfg.autolife_kinematics
    real_exts = cfg.active_autolife_real_extrinsics

    cell_w, cell_h = int(cfg.virtual_camera_layer.width), int(cfg.virtual_camera_layer.height)
    top_tiles: list[np.ndarray] = []
    bot_tiles: list[np.ndarray] = []
    grid_diag: dict[str, Any] = {"profile": "autolife_real", "slots": {}}

    for slot in CAMERA_SLOTS:
        raw_tile = np.asarray(raw_bgr_by_slot[slot]).copy()
        src_h, src_w = int(raw_tile.shape[0]), int(raw_tile.shape[1])
        virt_tile = np.asarray(remapped[slot]).copy()
        view = rig_real.views[slot]

        cx_v = int(round(float(view.K_star[0, 2])))
        cy_v = int(round(float(view.K_star[1, 2])))
        cv2.drawMarker(virt_tile, (cx_v, cy_v), (0, 230, 255), cv2.MARKER_CROSS, 24, 1, cv2.LINE_AA)

        slot_info: dict[str, Any] = {
            "raw_resolution": [src_w, src_h],
            "virtual_in_bounds_ratio": float(view.in_bounds_ratio),
        }
        if slot in ("left_wrist", "right_wrist") and obs is not None:
            side = "left" if slot == "left_wrist" else "right"
            g_01 = obs.get_gripper_01(side)
            open_m = gm.autolife.gripper_01_to_opening_m(g_01)
            T_we = ak.T_wrist_from_e_star(side, cfg.gripper_reference)
            T_wc = real_exts[slot].T_parent_from_optical
            T_ce = invert_validated_se3(T_wc) @ T_we
            pts_e = np.array([[0.0, 0.0, 0.0], [0.0, 0.5 * open_m, 0.0], [0.0, -0.5 * open_m, 0.0]], dtype=np.float64)
            pts_c = pts_e @ T_ce[:3, :3].T + T_ce[:3, 3]
            uv_w, ok_w = project_points_in_camera_to_raw_uv(pts_c, cfg.autolife_cameras[slot])
            slot_info["gripper_opening_mm"] = float(open_m * 1000.0)
            if bool(np.all(ok_w)):
                p_mid = (int(round(float(uv_w[0, 0]))), int(round(float(uv_w[0, 1]))))
                p_pos = (int(round(float(uv_w[1, 0]))), int(round(float(uv_w[1, 1]))))
                p_neg = (int(round(float(uv_w[2, 0]))), int(round(float(uv_w[2, 1]))))
                cv2.line(raw_tile, p_neg, p_pos, (0, 255, 180), 2, cv2.LINE_AA)
                cv2.circle(raw_tile, p_mid, 5, (0, 0, 255), -1, cv2.LINE_AA)
                cv2.circle(raw_tile, p_pos, 4, (0, 255, 0), -1, cv2.LINE_AA)
                cv2.circle(raw_tile, p_neg, 4, (0, 255, 0), -1, cv2.LINE_AA)
                slot_info["raw_e_star_uv_px"] = [float(uv_w[0, 0]), float(uv_w[0, 1])]

        if (src_h, src_w) != (cell_h, cell_w):
            raw_tile = cv2.resize(raw_tile, (cell_w, cell_h), interpolation=cv2.INTER_LINEAR)

        cv2.rectangle(raw_tile, (0, 0), (cell_w, 28), (20, 20, 20), -1)
        cv2.putText(
            raw_tile, f"RAW {slot} ({src_w}x{src_h})", (10, 20),
            cv2.FONT_HERSHEY_SIMPLEX, 0.52, (235, 235, 235), 1, cv2.LINE_AA,
        )
        cv2.rectangle(virt_tile, (0, 0), (cell_w, 28), (20, 20, 20), -1)
        cv2.putText(
            virt_tile, f"VIRTUAL C* {slot} (valid={view.in_bounds_ratio * 100.0:.1f}%)", (10, 20),
            cv2.FONT_HERSHEY_SIMPLEX, 0.50, (120, 245, 255), 1, cv2.LINE_AA,
        )
        top_tiles.append(raw_tile)
        bot_tiles.append(virt_tile)
        grid_diag["slots"][slot] = slot_info

    grid = np.vstack([np.hstack(top_tiles), np.hstack(bot_tiles)])
    return grid, grid_diag


__all__ = [
    "project_points_in_camera_to_raw_uv",
    "render_head_ar_overlay",
    "render_virtual_camera_2x3_grid",
]
