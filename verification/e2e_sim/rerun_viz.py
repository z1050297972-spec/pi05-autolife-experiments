"""Rerun 3D AutoLife 310 逐帧多时间轴、四组曲线标量与三路相机画面 `.rrd` 记录器（100% 纯 ASCII）。

Rerun / OpenCV 按需延迟导入，蓝图与静态场景注册委托 ``verification.e2e_sim.rerun_blueprint``。
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from relative_pose.canonical_frame import autolife_wrist_to_canonical
from rigid_body.autolife_extrinsics import AUTOLIFE_LEG_WAIST_JOINTS, AUTOLIFE_NECK_JOINTS
from rigid_body.gripper_four_bar import AutolifeGripperKinematics
from robot_safety import ArmSide, VALID_ARM_SIDES
from verification.ascii_json import assert_pure_ascii
from verification.e2e_sim.curve_builder import verify_quat_stream_continuity
from verification.e2e_sim.dataset_episode_loader import DATASET_NATIVE_FPS
from verification.e2e_sim.rerun_blueprint import build_blueprint, log_static_scene
from verification.e2e_sim.sim_clock import parse_finite_vec, req_finite_float, req_strict_int
from verification.e2e_sim.video_frame_decoder import decode_lerobot_camera_frames

__all__ = [
    "generate_stage_1_to_5_rerun",
    "log_four_curve_scalars",
    "log_video_frame",
]


def log_four_curve_scalars(rr: Any, rec: Any, four_curves: Mapping[str, Any], task_f: int) -> None:
    """按任务帧号记录 Tab 1-3 的 4 组对比曲线标量。"""
    fc_l = four_curves["left"]
    fc_r = four_curves["right"]
    fc_hl = four_curves["inter_hand_pika_xyz_m"]
    fc_ha = four_curves["inter_hand_autolife_xyz_m"]

    for ax_i, ax_c in enumerate(("x", "y", "z")):
        rec.log(f"curves/tab1_raw_xyz/1_raw_pika_R_{ax_c}", rr.Scalars(float(fc_r["raw_pika_world_xyz_m"][task_f, ax_i])))
        rec.log(f"curves/tab1_raw_xyz/2_raw_auto_R_{ax_c}", rr.Scalars(float(fc_r["raw_autolife_base_xyz_m"][task_f, ax_i])))
        rec.log(
            f"curves/tab1_proc_estar_dp/3_proc_pika_R_d{ax_c}",
            rr.Scalars(float(fc_r["proc_pika_estar_dp_mm"][task_f, ax_i])),
        )
        rec.log(
            f"curves/tab1_proc_estar_dp/4_proc_auto_R_d{ax_c}",
            rr.Scalars(float(fc_r["proc_autolife_estar_dp_mm"][task_f, ax_i])),
        )
        rec.log(f"curves/tab3_proc_cam_xyz/3_proc_pika_R_{ax_c}", rr.Scalars(float(fc_r["proc_pika_cam_xyz_m"][task_f, ax_i])))
        rec.log(
            f"curves/tab3_proc_cam_xyz/4_proc_auto_R_{ax_c}",
            rr.Scalars(float(fc_r["proc_autolife_cam_xyz_m"][task_f, ax_i])),
        )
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
        rec.log(
            f"curves/tab3_proc_cam_rpy_l/4_auto_{ax_c}",
            rr.Scalars(float(fc_l["proc_autolife_cam_rpy_deg"][task_f, ax_i])),
        )
        rec.log(f"curves/tab3_proc_cam_rpy_r/3_pika_{ax_c}", rr.Scalars(float(fc_r["proc_pika_cam_rpy_deg"][task_f, ax_i])))
        rec.log(
            f"curves/tab3_proc_cam_rpy_r/4_auto_{ax_c}",
            rr.Scalars(float(fc_r["proc_autolife_cam_rpy_deg"][task_f, ax_i])),
        )


def log_video_frame(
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
        g_list = sorted(
            {int(global_indices[max(0, i - n_prep)]) for i in sample_idx if max(0, i - n_prep) < len(global_indices)}
        )
        head_imgs = decode_lerobot_camera_frames(dataset_dir, "base_0_rgb", g_list, resize_wh=(640, 480))
        lw_imgs = decode_lerobot_camera_frames(dataset_dir, "left_wrist_0_rgb", g_list, resize_wh=(320, 240))
        rw_imgs = decode_lerobot_camera_frames(dataset_dir, "right_wrist_0_rgb", g_list, resize_wh=(320, 240))
        has_video = len(head_imgs) > 0

    bp = build_blueprint(
        rrb,
        ref_name=ref_name,
        flips_l=int(q_cont["left"]["sign_flips"]),
        flips_r=int(q_cont["right"]["sign_flips"]),
        has_video=has_video,
    )
    rec = rr.RecordingStream("stage_1_to_5_e2e_autolife")
    rec.save(out_path, default_blueprint=bp)

    urdf_tree = rr.urdf.UrdfTree.from_file_path(up, entity_path_prefix="autolife", frame_prefix="autolife/")
    log_static_scene(rr, rec, urdf_tree, T_B_C, ws_min, ws_max)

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
            for jname in sorted(extra_joints_deg):
                ang_deg = extra_joints_deg[jname]
                if abs(ang_deg) > 1e-12:
                    rec.log(
                        f"autolife/anim_joints/{jname}",
                        urdf_tree.get_joint_by_name(jname).compute_transform(math.radians(ang_deg), clamp=False),
                    )
                    urdf_joints_logged.add(jname)
            for jname, ang_deg in zip(AUTOLIFE_NECK_JOINTS, nk):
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

            for jname, qv in AutolifeGripperKinematics.expand_mimic_joints_rad(
                side, float(sd["urdf_gripper_deg"])
            ).items():
                rec.log(
                    f"autolife/anim_joints/{jname}",
                    urdf_tree.get_joint_by_name(jname).compute_transform(float(qv), clamp=False),
                )
                urdf_joints_logged.add(jname)

            T_w = np.asarray(sd["T_wrist"], dtype=np.float64)
            T_e = autolife_wrist_to_canonical(T_w, side, reference=ref_name)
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
                log_four_curve_scalars(rr, rec, four_curves, task_f)

        vid_task_idx = 0 if preroll_only_mode else max(0, idx_f - n_prep)
        if has_video and vid_task_idx < len(global_indices):
            log_video_frame(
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
