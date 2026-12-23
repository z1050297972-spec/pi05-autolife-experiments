"""Stage 1 -> Stage 5 端到端闭环主编排 ``run_stage_1_to_5_e2e``。"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from relative_pose.camera_relative_state import (
    encode_robot_observation_state_20d,
    map_camera_state_to_autolife_chest,
)
from relative_pose.contract_20d import validate_gripper_ref
from rigid_body import urdf_loader
from rigid_body.arm_ik_7dof import Autolife7DofArmIK, DEFAULT_NECK_DEG, DEFAULT_URDF
from rigid_body.autolife_extrinsics import AUTOLIFE_NECK_JOINTS
from rigid_body.rollout_init_pose import DEFAULT_INIT_POSE_JSON, load_rollout_init_pose_json
from robot_safety import (
    CanonicalEStar20DAdapter,
    ExecutionMode,
    RobotObservation,
    SafetyConfig,
    VALID_ARM_SIDES,
)
from se3_math.quaternion import rotmat_to_quat_xyzw
from se3_math.se3_transform import invert_se3
from verification.ascii_json import sanitize_finite_json
from verification.e2e_sim import dataset_episode_loader
from verification.e2e_sim.closed_loop_gates import evaluate_closed_loop_reports
from verification.e2e_sim.curve_builder import build_four_curve_series
from verification.e2e_sim.dataset_episode_loader import (
    DEFAULT_CHUNK_SIZE,
    DEFAULT_K_EXEC,
    DEFAULT_LEROBOT_DATASET,
    DEFAULT_PIKA_EXPORTER,
    DEFAULT_RAW_EPISODE,
)
from verification.e2e_sim.preroll_executor import (
    build_preroll_step_deltas,
    run_closed_loop_execution,
    run_quat_flip_stress_test,
)
from verification.e2e_sim.sim_clock import parse_finite_vec, req_finite_float, req_strict_int
from verification.e2e_sim.upstream_gates import (
    build_chunk_anchored_window,
    resolve_source_identity,
    verify_init_pose_fk,
    verify_stage_1,
    verify_stage_2,
    verify_stage_3,
)

_UNSET_INIT_POSE: object = object()
# 配合实机 rollout_init_pose.json 下肢微屈与颈部低头位姿，沿 +X_B 前移 12 cm，
# 使双臂在桌面高度（Z≈1.07-1.17 m）保持充裕 7-DOF 关节限位裕度且追踪精度达 0.007 mm。
DEFAULT_READY_OFFSET_M: tuple[float, float, float] = (0.12, 0.0, 0.0)
# 8.0 Hz 安全联调回放频率（<= recommended_bringup_hz=10.0 Hz），保证 728 帧全序列满足
# robot_v2_2.urdf 夹爪 1.0 rad/s 速度硬限（实测峰值 0.958 rad/s < 1.0 rad/s）且零夹爪限幅。
DEFAULT_CONTROL_HZ: float = 8.0
DEFAULT_PREROLL_STEPS: int = 24

__all__ = [
    "DEFAULT_CONTROL_HZ",
    "DEFAULT_PREROLL_STEPS",
    "DEFAULT_READY_OFFSET_M",
    "build_chunk_anchored_window",
    "build_preroll_step_deltas",
    "run_stage_1_to_5_e2e",
]


def run_stage_1_to_5_e2e(
    *,
    urdf_path: Path | str = DEFAULT_URDF,
    raw_episode_dir: Path | str | None = DEFAULT_RAW_EPISODE,
    lerobot_dataset_dir: Path | str | None = DEFAULT_LEROBOT_DATASET,
    pika_exporter_path: Path | str = DEFAULT_PIKA_EXPORTER,
    init_pose_json: Path | str | None | object = _UNSET_INIT_POSE,
    episode_index: int = 0,
    reference: str = "pad_bbox_center",
    neck_deg: Sequence[float] | None = None,
    extra_joints_deg: Mapping[str, float] | None = None,
    start_offset_m: Sequence[float] = DEFAULT_READY_OFFSET_M,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    k_exec: int = DEFAULT_K_EXEC,
    control_hz: float = DEFAULT_CONTROL_HZ,
    preroll_steps: int | None = None,
    allow_offline_synthetic: bool = False,
    synthetic_frames: int = 80,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """运行 Stage 1 -> Stage 5 全链路闭环验证与四组曲线生成，返回 ``(report_dict, playback_trace_dict)``。"""
    up = Path(urdf_path).resolve()
    if not up.is_file():
        raise FileNotFoundError(f"AutoLife URDF not found: {up}")
    valid_ref = validate_gripper_ref(reference)

    offline_any = raw_episode_dir is None or lerobot_dataset_dir is None
    if offline_any and not allow_offline_synthetic:
        raise ValueError("raw_episode_dir and lerobot_dataset_dir are required unless allow_offline_synthetic=True.")

    init_pose_data: dict[str, Any] | None = None
    if init_pose_json is _UNSET_INIT_POSE:
        use_init_json: Path | str | None = None if offline_any else DEFAULT_INIT_POSE_JSON
    else:
        use_init_json = init_pose_json  # type: ignore[assignment]
    if use_init_json is not None:
        init_pose_data = load_rollout_init_pose_json(use_init_json)

    nk_src = (
        neck_deg
        if neck_deg is not None
        else (init_pose_data["neck_deg"] if init_pose_data is not None else DEFAULT_NECK_DEG)
    )
    nk = parse_finite_vec(nk_src, 3, "neck_deg")
    merged_extra_deg: dict[str, float] = {}
    if init_pose_data is not None:
        merged_extra_deg.update(init_pose_data["leg_waist_deg"])
    if extra_joints_deg is not None:
        for k, v in extra_joints_deg.items():
            merged_extra_deg[str(k)] = req_finite_float(v, f"extra_joints_deg[{k!r}]")
    arm_rest_deg = init_pose_data["arm_rest_deg"] if init_pose_data is not None else None

    shift_m = parse_finite_vec(start_offset_m, 3, "start_offset_m")
    ep_idx = req_strict_int(episode_index, "episode_index", min_val=0)
    cs = req_strict_int(chunk_size, "chunk_size", min_val=1)
    ke = req_strict_int(k_exec, "k_exec", min_val=1, max_val=cs)
    hz_val = req_finite_float(control_hz, "control_hz", min_val=0.5, max_val=100.0)
    syn_nf = req_strict_int(synthetic_frames, "synthetic_frames", min_val=2)
    if preroll_steps is None:
        n_prep = DEFAULT_PREROLL_STEPS if init_pose_data is not None else 0
    else:
        n_prep = req_strict_int(preroll_steps, "preroll_steps", min_val=0, max_val=200)
        if n_prep > 0 and init_pose_data is None:
            raise ValueError("preroll_steps > 0 requires init_pose_json.")

    for lbl, pval in (("raw_episode_dir", raw_episode_dir), ("lerobot_dataset_dir", lerobot_dataset_dir)):
        if pval is not None:
            p = Path(pval).resolve()
            if not p.is_dir():
                raise FileNotFoundError(f"{lbl} not found: {p}")

    stage_1_report = verify_stage_1(raw_episode_dir, syn_nf)
    stage_2_report, T_re, gripper_kin = verify_stage_2(up, valid_ref)

    if lerobot_dataset_dir is not None:
        ep_data = dataset_episode_loader.load_lerobot_episode_strict(Path(lerobot_dataset_dir), episode_index=ep_idx)
    else:
        ep_data = dataset_episode_loader.build_synthetic_e2e_episode(
            urdf_path=up,
            neck_deg=nk,
            extra_joints_deg=merged_extra_deg or None,
            reference=valid_ref,
            n_frames=syn_nf,
        )
    states: np.ndarray = ep_data["states"]
    actions: np.ndarray = ep_data["actions"]
    n_frames = int(ep_data["n_frames"])

    source_identity_ok, source_identity_info, raw_aligned = resolve_source_identity(
        ep_data=ep_data,
        raw_episode_dir=raw_episode_dir,
        lerobot_dataset_dir=lerobot_dataset_dir,
        pika_exporter_path=pika_exporter_path,
        ep_idx=ep_idx,
    )

    ik_solver = Autolife7DofArmIK(up, neck_deg=nk, extra_joints_deg=merged_extra_deg, arm_rest_deg=arm_rest_deg)
    init_pose_fk_errs = verify_init_pose_fk(ik_solver, init_pose_data)

    kin_urdf = urdf_loader.load_urdf_kinematics(up)
    T_B_C_robot = urdf_loader.compute_urdf_head_camera_pose(
        up, neck_deg=nk, extra_joints_deg=merged_extra_deg or None, kin=kin_urdf
    )
    T_B_C_indep = ik_solver.compute_independent_head_camera_optical_pose()
    t_bc_parity_max = float(np.max(np.abs(T_B_C_robot - T_B_C_indep)))
    T_C_B_indep = invert_se3(T_B_C_indep)

    mapped_0 = map_camera_state_to_autolife_chest(states[0], T_B_C_robot=T_B_C_robot, reference=valid_ref)
    obs0_unshifted = RobotObservation(
        ts_ns=1_797_702_252_000_000_000,
        left_pos=mapped_0["left"]["T_B_robot_mapped"][:3, 3].copy(),
        left_quat_xyzw=rotmat_to_quat_xyzw(mapped_0["left"]["T_B_robot_mapped"][:3, :3]),
        right_pos=mapped_0["right"]["T_B_robot_mapped"][:3, 3].copy(),
        right_quat_xyzw=rotmat_to_quat_xyzw(mapped_0["right"]["T_B_robot_mapped"][:3, :3]),
        left_gripper_01=float(mapped_0["left"]["gripper_01"]),
        right_gripper_01=float(mapped_0["right"]["gripper_01"]),
        neck_deg=nk.copy(),
    )
    st0_reencoded = encode_robot_observation_state_20d(
        obs0_unshifted,
        mode="umi_ego",
        kin=kin_urdf,
        neck_deg_fallback=nk,
        extra_joints_deg=merged_extra_deg or None,
        reference=valid_ref,
    )
    st0_unshifted_max_diff = float(np.max(np.abs(st0_reencoded - states[0])))

    stage_3_report, T_B_E_ref, T_B_W_ref, g_ref, chunks_composed = verify_stage_3(
        ep_data=ep_data,
        raw_aligned=raw_aligned,
        source_identity_ok=source_identity_ok,
        source_identity_info=source_identity_info,
        mapped_0=mapped_0,
        shift_m=shift_m,
        valid_ref=valid_ref,
        ep_idx=ep_idx,
        cs=cs,
        ke=ke,
    )

    fk_parity_max_m = 0.0
    for side in VALID_ARM_SIDES:
        cap = side.capitalize()
        q_probe = np.radians(np.array([-15.0, -10.0, 20.0, 60.0 if side == "left" else -60.0, 10.0, -5.0, 12.0]))
        T_ours = ik_solver.fk(side, q_probe)
        jmap = dict(merged_extra_deg)
        for jname, ang in zip(AUTOLIFE_NECK_JOINTS, nk):
            jmap[jname] = float(ang)
        for jname, qv in zip(ik_solver.arm_joint_names(side), q_probe):
            jmap[jname] = math.degrees(float(qv))
        T_ref_fk = kin_urdf.fk(f"Link_{cap}_Wrist_Lower_to_Gripper", jmap, base_link="Link_Zero_Point")
        fk_parity_max_m = max(fk_parity_max_m, float(np.max(np.abs(T_ours - T_ref_fk))))

    adapter = CanonicalEStar20DAdapter(
        T_left_robot_from_e_star=T_re["left"],
        T_right_robot_from_e_star=T_re["right"],
        couple_step_limits=True,
    )
    cfg_s5 = SafetyConfig(
        mode=ExecutionMode.CLOSED_LOOP_SAFE,
        active_arms=("left", "right"),
        install_signal_handlers=False,
        enable_runtime_kinematic_fuses=True,
        command_timeout_s=1.0,
        obs_max_age_s=1.0,
        anchor_max_age_s=3.0,
    )

    backend, clock, full_T_E_ref, full_g_ref, exec_stats = run_closed_loop_execution(
        urdf_path=up,
        ik_solver=ik_solver,
        gripper_kin=gripper_kin,
        adapter=adapter,
        cfg_s5=cfg_s5,
        valid_ref=valid_ref,
        nk=nk,
        merged_extra_deg=merged_extra_deg,
        T_C_B_indep=T_C_B_indep,
        states=states,
        T_B_E_ref=T_B_E_ref,
        T_B_W_ref=T_B_W_ref,
        g_ref=g_ref,
        chunks_composed=chunks_composed,
        n_prep=n_prep,
        init_pose_data=init_pose_data,
        hz_val=hz_val,
    )
    flip_stress_ok, flip_stress_report = run_quat_flip_stress_test(
        ik_solver=ik_solver,
        gripper_kin=gripper_kin,
        adapter=adapter,
        cfg_s5=cfg_s5,
        T_B_W_ref=T_B_W_ref,
        g_ref=g_ref,
        actions=actions,
        nk=nk,
        cs=cs,
        ke=ke,
        hz_val=hz_val,
    )

    frame_states = backend.frame_states
    pub_eef = backend.published_eef_commands
    pub_grip = backend.published_gripper_commands

    stage_4_report, stage_5_report, trace_metrics = evaluate_closed_loop_reports(
        urdf_path=up,
        ik_solver=ik_solver,
        cfg_s5=cfg_s5,
        valid_ref=valid_ref,
        hz_val=hz_val,
        nk=nk,
        shift_m=shift_m,
        merged_extra_deg=merged_extra_deg,
        init_pose_data=init_pose_data,
        init_pose_fk_errs=init_pose_fk_errs,
        t_bc_parity_max=t_bc_parity_max,
        T_C_B_indep=T_C_B_indep,
        st0_unshifted_max_diff=st0_unshifted_max_diff,
        fk_parity_max_m=fk_parity_max_m,
        n_prep=n_prep,
        n_frames=n_frames,
        n_chunks=len(chunks_composed),
        states=states,
        T_B_E_ref=T_B_E_ref,
        g_ref=g_ref,
        full_T_E_ref=full_T_E_ref,
        full_g_ref=full_g_ref,
        frame_states=frame_states,
        pub_eef=pub_eef,
        pub_grip=pub_grip,
        exec_stats=exec_stats,
        flip_stress_ok=flip_stress_ok,
        flip_stress_report=flip_stress_report,
        wall_ns_now=clock.wall_ns_now(),
    )

    preroll_aborted = bool(exec_stats["preroll_aborted"])
    task_frame_states = [] if preroll_aborted else (frame_states[n_prep:] if len(frame_states) > n_prep else [])
    four_curves, four_curve_metrics = build_four_curve_series(
        raw_aligned=raw_aligned,
        actions=actions,
        states=states,
        frame_states=task_frame_states,
        T_B_E_ref=T_B_E_ref,
        T_B_C_robot=T_B_C_indep,
        reference=valid_ref,
    )

    overall_ok = all(
        rep_sec["status"] == "PASS"
        for rep_sec in (stage_1_report, stage_2_report, stage_3_report, stage_4_report, stage_5_report)
    )
    report = sanitize_finite_json(
        {
            "pipeline": "stage_1_to_5_e2e_autolife",
            "overall_status": "PASS" if overall_ok else "FAIL",
            "offline_synthetic_mode": bool(offline_any),
            "stage_1_data_filter": stage_1_report,
            "stage_2_se3_and_gripper": stage_2_report,
            "stage_3_action_chunks": stage_3_report,
            "stage_4_head_camera_and_state_loop": stage_4_report,
            "stage_5_safe_motion_and_7dof_ik": stage_5_report,
            "four_curve_stage2_to_4_proof": four_curve_metrics,
        }
    )

    trace = {
        "urdf_path": up,
        "dataset_dir": None if lerobot_dataset_dir is None else Path(lerobot_dataset_dir).resolve(),
        "episode_index": ep_idx,
        "global_indices": ep_data["global_indices"],
        "reference": valid_ref,
        "neck_deg": nk,
        "extra_joints_deg": dict(merged_extra_deg),
        "T_B_C_robot": T_B_C_indep,
        "T_re": T_re,
        "ws_min_m": trace_metrics["ws_min_m"],
        "ws_max_m": trace_metrics["ws_max_m"],
        "control_hz": hz_val,
        "k_exec": ke,
        "preroll_steps": n_prep,
        "preroll_aborted": preroll_aborted,
        "frame_states": frame_states,
        "published_eef_commands": pub_eef,
        "published_gripper_commands": pub_grip,
        "arm_joint_names": {s: ik_solver.arm_joint_names(s) for s in VALID_ARM_SIDES},
        "ik_pos_err_mm": trace_metrics["ik_pos_err_mm"],
        "ik_max_dq_deg": trace_metrics["ik_max_dq_deg"],
        "motor_deg_all": trace_metrics["motor_deg_all"],
        "urdf_grip_deg_all": trace_metrics["urdf_grip_deg_all"],
        "four_curves": four_curves,
        "quat_continuity": trace_metrics["quat_continuity"],
    }
    return report, trace
