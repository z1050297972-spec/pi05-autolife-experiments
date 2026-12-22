"""Stage 1 -> Stage 5 端到端闭环编排：前置平滑过渡、Stage 5 执行器步进与反号压力测试。"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from common.action import compose_step_deltas_to_chunk_anchored
from common.geometry import axis_angle_to_rotmat, invert_se3, make_se3, rotmat_to_quat_xyzw, rotmat_to_rotvec
from e2e import dataset_loader
from e2e.dataset_loader import (
    DEFAULT_CHUNK_SIZE,
    DEFAULT_K_EXEC,
    DEFAULT_LEROBOT_DATASET,
    DEFAULT_PIKA_EXPORTER,
    DEFAULT_RAW_EPISODE,
)
from e2e.kinematics import (
    Autolife7DofArmIK,
    AutolifeGripperKinematics,
    DEFAULT_INIT_POSE_JSON,
    DEFAULT_NECK_DEG,
    DEFAULT_URDF,
    load_rollout_init_pose_json,
)
from e2e.metrics import (
    build_four_curve_series,
    evaluate_closed_loop_reports,
    verify_quat_stream_continuity,
)
from e2e.sim_backend import AutolifeUrdfSimBackend, VirtualClock
from e2e.stage_checks import (
    build_chunk_anchored_window,
    resolve_source_identity,
    verify_init_pose_fk,
    verify_stage_1,
    verify_stage_2,
    verify_stage_3,
)
from e2e.validation import parse_finite_vec, req_finite_float, req_strict_int, sanitize_json_strict, se3_error
from stage_2 import orientation as s21
from stage_2 import se3_alignment as s23
from stage_3 import action_delta as s3
from stage_4 import state_camera as s4
from stage_5 import (
    ActionChunkInput,
    ArmSide,
    CanonicalEStar20DAdapter,
    DEFAULT_GRIPPER_MAPPER,
    ExecutionMode,
    ObservationReadError,
    RobotObservation,
    SafeMotionExecutor,
    SafetyConfig,
    VALID_ARM_SIDES,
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


def build_preroll_step_deltas(
    T_E_start: Mapping[ArmSide, np.ndarray],
    g_start: Mapping[ArmSide, float],
    T_E_target: Mapping[ArmSide, np.ndarray],
    g_target: Mapping[ArmSide, float],
    n_steps: int,
) -> tuple[np.ndarray, dict[ArmSide, list[np.ndarray]], dict[ArmSide, list[float]]]:
    """构造从真机初始双臂位姿平滑过渡到任务起手位姿的余弦缓动 20D canonical E* 局部步进增量。"""
    ns = req_strict_int(n_steps, "preroll_steps", min_val=0, max_val=200)
    T_seq: dict[ArmSide, list[np.ndarray]] = {s: [T_E_start[s].copy()] for s in VALID_ARM_SIDES}
    g_seq: dict[ArmSide, list[float]] = {s: [float(g_start[s])] for s in VALID_ARM_SIDES}
    if ns == 0:
        return np.zeros((0, 20), dtype=np.float64), T_seq, g_seq

    prep_steps = np.zeros((ns, 20), dtype=np.float64)
    rel_rv: dict[ArmSide, np.ndarray] = {}
    rel_ang: dict[ArmSide, float] = {}
    for s in VALID_ARM_SIDES:
        rv = rotmat_to_rotvec(T_E_start[s][:3, :3].T @ T_E_target[s][:3, :3])
        rel_rv[s] = rv
        rel_ang[s] = float(np.linalg.norm(rv))

    for k in range(1, ns + 1):
        u = float(k) / float(ns)
        alpha = 0.5 * (1.0 - math.cos(math.pi * u))
        dT: dict[ArmSide, np.ndarray] = {}
        g_cur: dict[ArmSide, float] = {}
        for s in VALID_ARM_SIDES:
            p_k = (1.0 - alpha) * T_E_start[s][:3, 3] + alpha * T_E_target[s][:3, 3]
            ang = rel_ang[s]
            if ang > 1e-12:
                R_k = T_E_start[s][:3, :3] @ axis_angle_to_rotmat(rel_rv[s] / ang, alpha * ang)
            else:
                R_k = T_E_start[s][:3, :3].copy()
            T_k = make_se3(R_k, p_k)
            dT[s] = s3.compute_local_delta_se3(T_seq[s][-1], T_k)
            T_seq[s].append(T_k)
            gv = (1.0 - alpha) * float(g_start[s]) + alpha * float(g_target[s])
            g_cur[s] = gv
            g_seq[s].append(gv)
        prep_steps[k - 1] = s3.pack_bimanual_action_20d(dT["left"], g_cur["left"], dT["right"], g_cur["right"])
    return prep_steps, T_seq, g_seq


def _run_closed_loop_execution(
    *,
    urdf_path: Path,
    ik_solver: Autolife7DofArmIK,
    gripper_kin: AutolifeGripperKinematics,
    adapter: CanonicalEStar20DAdapter,
    cfg_s5: SafetyConfig,
    valid_ref: str,
    nk: np.ndarray,
    merged_extra_deg: Mapping[str, float],
    T_C_B_indep: np.ndarray,
    states: np.ndarray,
    T_B_E_ref: Mapping[ArmSide, list[np.ndarray]],
    T_B_W_ref: Mapping[ArmSide, list[np.ndarray]],
    g_ref: Mapping[ArmSide, list[float]],
    chunks_composed: Sequence[tuple[int, int, np.ndarray]],
    n_prep: int,
    init_pose_data: Mapping[str, Any] | None,
    hz_val: float,
) -> tuple[AutolifeUrdfSimBackend, VirtualClock, dict[ArmSide, list[np.ndarray]], dict[ArmSide, list[float]], dict[str, Any]]:
    """执行 Phase 1（实机初姿平滑前置过渡）+ Phase 2（Stage 5 闭环 chunks 与每边界 Stage 4 重编码核验）。"""
    clock = VirtualClock()
    prep_steps_20d: np.ndarray | None = None
    if n_prep > 0:
        assert init_pose_data is not None
        init_q_rad: dict[ArmSide, np.ndarray] = {
            s: np.radians(init_pose_data["arm_rest_deg"][s]) for s in VALID_ARM_SIDES
        }
        init_T_wrist_start: dict[ArmSide, np.ndarray] = {s: ik_solver.fk(s, init_q_rad[s]) for s in VALID_ARM_SIDES}
        init_T_E_start: dict[ArmSide, np.ndarray] = {
            s: s23.autolife_wrist_to_canonical(init_T_wrist_start[s], s, reference=valid_ref) for s in VALID_ARM_SIDES
        }
        init_g_start: dict[ArmSide, float] = dict(init_pose_data["initial_gripper_01"])
        prep_steps_20d, prep_T_E_ref, prep_g_ref = build_preroll_step_deltas(
            init_T_E_start,
            init_g_start,
            {s: T_B_E_ref[s][0] for s in VALID_ARM_SIDES},
            {s: g_ref[s][0] for s in VALID_ARM_SIDES},
            n_prep,
        )
        backend = AutolifeUrdfSimBackend(
            ik_solver,
            gripper_kin,
            initial_T_wrist=init_T_wrist_start,
            initial_gripper_01=init_g_start,
            initial_q_rad=init_q_rad,
            neck_deg=nk,
            clock=clock,
            gripper_mapper=DEFAULT_GRIPPER_MAPPER,
            read_only=False,
            inject_feedback_quat_flip=False,
        )
        full_T_E_ref: dict[ArmSide, list[np.ndarray]] = {
            s: prep_T_E_ref[s][:-1] + T_B_E_ref[s] for s in VALID_ARM_SIDES
        }
        full_g_ref: dict[ArmSide, list[float]] = {s: prep_g_ref[s][:-1] + g_ref[s] for s in VALID_ARM_SIDES}
    else:
        backend = AutolifeUrdfSimBackend(
            ik_solver,
            gripper_kin,
            initial_T_wrist={"left": T_B_W_ref["left"][0], "right": T_B_W_ref["right"][0]},
            initial_gripper_01={"left": g_ref["left"][0], "right": g_ref["right"][0]},
            neck_deg=nk,
            clock=clock,
            gripper_mapper=DEFAULT_GRIPPER_MAPPER,
            read_only=False,
            inject_feedback_quat_flip=False,
        )
        full_T_E_ref = dict(T_B_E_ref)
        full_g_ref = dict(g_ref)

    stats: dict[str, Any] = {
        "chunk_boundary_inter_pos_mm": [],
        "chunk_boundary_inter_rot_deg": [],
        "chunk_boundary_cam_pos_mm": [],
        "chunk_boundary_cam_rot_deg": [],
        "chunk_boundary_grip_errs": [],
        "total_executed": 0,
        "total_published": 0,
        "total_clamped": 0,
        "total_rejected": 0,
        "total_partial": 0,
        "aborted_chunks": 0,
        "estop_seen": False,
        "estop_reason": None,
        "preroll_published": 0,
        "preroll_clamped": 0,
        "preroll_aborted": False,
    }

    with SafeMotionExecutor(
        cfg_s5,
        backend=backend,
        adapters={"canonical_e_star_20d": adapter},
        gripper_mapper=DEFAULT_GRIPPER_MAPPER,
        monotonic_ns_fn=clock.monotonic_ns,
        wall_ns_fn=clock.wall_ns_now,
        sleep_fn=clock.sleep,
    ) as executor:
        next_frame_seq = 0
        # Phase 1：逐拍（k_exec=1）闭环执行前置过渡，彻底杜绝单锚点 3s 过期与限幅后继续下发后续步
        if n_prep > 0 and prep_steps_20d is not None:
            for p_idx in range(n_prep):
                if p_idx > 0:
                    clock.sleep(1.0 / hz_val)
                try:
                    prep_obs = executor.read_observation(timeout_s=1.0)
                    prep_anchored = compose_step_deltas_to_chunk_anchored(
                        prep_steps_20d[p_idx : p_idx + 1], clip_gripper=False
                    )
                    prep_rep = executor.execute_chunk(
                        ActionChunkInput(
                            frame_seq=next_frame_seq,
                            anchor_obs=prep_obs,
                            raw_chunk=prep_anchored,
                            action_semantics="canonical_e_star_20d",
                        ),
                        k_exec=1,
                        hz=hz_val,
                    )
                    next_frame_seq += 1
                    stats["total_executed"] += prep_rep.executed_steps
                    stats["total_published"] += prep_rep.published_steps
                    stats["total_clamped"] += prep_rep.clamped_steps
                    stats["total_rejected"] += prep_rep.rejected_steps
                    stats["total_partial"] += prep_rep.partial_publish_steps
                    stats["preroll_published"] += prep_rep.published_steps
                    stats["preroll_clamped"] += prep_rep.clamped_steps
                    if (
                        prep_rep.aborted
                        or prep_rep.estop_active
                        or prep_rep.clamped_steps > 0
                        or prep_rep.rejected_steps > 0
                        or prep_rep.partial_publish_steps > 0
                    ):
                        stats["preroll_aborted"] = True
                        if prep_rep.aborted:
                            stats["aborted_chunks"] += 1
                        if prep_rep.estop_active:
                            stats["estop_seen"] = True
                            stats["estop_reason"] = prep_rep.estop_reason
                        break
                except (RuntimeError, ObservationReadError) as exc:
                    stats["preroll_aborted"] = True
                    stats["aborted_chunks"] += 1
                    stats["estop_seen"] = bool(executor.is_estopped)
                    stats["estop_reason"] = executor.estop_reason or str(exc)
                    break

        # Phase 2：执行完整任务 episode chunks（若前置过渡发生限幅或中止，严禁进入任务段）
        for chunk_idx, (t0, k_req, raw_chunk) in enumerate(chunks_composed):
            if stats["preroll_aborted"]:
                break
            if chunk_idx > 0 or n_prep > 0:
                clock.sleep(1.0 / hz_val)
            try:
                live_obs = executor.read_observation(timeout_s=1.0)
            except (RuntimeError, ObservationReadError) as exc:
                stats["aborted_chunks"] += 1
                stats["estop_seen"] = bool(executor.is_estopped)
                stats["estop_reason"] = executor.estop_reason or str(exc)
                break

            # 独立调用 encode_robot_observation_state_20d（不传缓存 T_B_C_robot），并直接与 Parquet states[t0] 核对夹爪
            reencoded_st = s4.encode_robot_observation_state_20d(
                live_obs,
                mode="umi_ego",
                urdf_path=urdf_path,
                neck_deg_fallback=nk,
                extra_joints_deg=dict(merged_extra_deg) or None,
                reference=valid_ref,
            )
            unp_re = s4.unpack_state_20d(reencoded_st)
            H_live = invert_se3(unp_re["left"][0]) @ unp_re["right"][0]
            unp_pq = s4.unpack_state_20d(states[t0])
            H_pq = invert_se3(unp_pq["left"][0]) @ unp_pq["right"][0]
            pe_h, re_h = se3_error(H_pq, H_live)
            stats["chunk_boundary_inter_pos_mm"].append(pe_h)
            stats["chunk_boundary_inter_rot_deg"].append(re_h)
            for side in VALID_ARM_SIDES:
                pe_c, re_c = se3_error(T_C_B_indep @ T_B_E_ref[side][t0], unp_re[side][0])
                stats["chunk_boundary_cam_pos_mm"].append(pe_c)
                stats["chunk_boundary_cam_rot_deg"].append(re_c)
            stats["chunk_boundary_grip_errs"].append(
                max(abs(unp_re["left"][1] - unp_pq["left"][1]), abs(unp_re["right"][1] - unp_pq["right"][1]))
            )

            rep = executor.execute_chunk(
                ActionChunkInput(
                    frame_seq=next_frame_seq,
                    anchor_obs=live_obs,
                    raw_chunk=raw_chunk,
                    action_semantics="canonical_e_star_20d",
                ),
                k_exec=k_req,
                hz=hz_val,
            )
            next_frame_seq += 1
            stats["total_executed"] += rep.executed_steps
            stats["total_published"] += rep.published_steps
            stats["total_clamped"] += rep.clamped_steps
            stats["total_rejected"] += rep.rejected_steps
            stats["total_partial"] += rep.partial_publish_steps
            if rep.aborted:
                stats["aborted_chunks"] += 1
            if rep.estop_active:
                stats["estop_seen"] = True
                stats["estop_reason"] = rep.estop_reason
            if rep.aborted or rep.estop_active:
                break

    return backend, clock, full_T_E_ref, full_g_ref, stats


def _run_quat_flip_stress_test(
    *,
    ik_solver: Autolife7DofArmIK,
    gripper_kin: AutolifeGripperKinematics,
    adapter: CanonicalEStar20DAdapter,
    cfg_s5: SafetyConfig,
    T_B_W_ref: Mapping[ArmSide, Sequence[np.ndarray]],
    g_ref: Mapping[ArmSide, Sequence[float]],
    actions: np.ndarray,
    nk: np.ndarray,
    cs: int,
    ke: int,
    hz_val: float,
) -> tuple[bool, dict[str, Any]]:
    """独立压力测试：注入反馈四元数隔帧反号，核验 Stage 5 依然输出零符号翻转。"""
    n_trans = actions.shape[0] - 1
    flip_clock = VirtualClock()
    flip_backend = AutolifeUrdfSimBackend(
        ik_solver,
        gripper_kin,
        initial_T_wrist={"left": T_B_W_ref["left"][0], "right": T_B_W_ref["right"][0]},
        initial_gripper_01={"left": g_ref["left"][0], "right": g_ref["right"][0]},
        neck_deg=nk,
        clock=flip_clock,
        gripper_mapper=DEFAULT_GRIPPER_MAPPER,
        read_only=False,
        inject_feedback_quat_flip=True,
    )
    flip_k = min(ke, n_trans)
    flip_chunk, _ = build_chunk_anchored_window(actions, 0, cs)
    with SafeMotionExecutor(
        cfg_s5,
        backend=flip_backend,
        adapters={"canonical_e_star_20d": adapter},
        gripper_mapper=DEFAULT_GRIPPER_MAPPER,
        monotonic_ns_fn=flip_clock.monotonic_ns,
        wall_ns_fn=flip_clock.wall_ns_now,
        sleep_fn=flip_clock.sleep,
    ) as flip_ex:
        try:
            flip_obs0 = flip_ex.read_observation()
            flip_rep = flip_ex.execute_chunk(
                ActionChunkInput(0, flip_obs0, flip_chunk, "canonical_e_star_20d"),
                k_exec=flip_k,
                hz=hz_val,
            )
            flip_aborted = flip_rep.aborted or flip_rep.estop_active
            flip_pub_steps = flip_rep.published_steps
        except (RuntimeError, ObservationReadError):
            flip_aborted = True
            flip_pub_steps = 0
    flip_cont = verify_quat_stream_continuity(flip_backend.published_eef_commands, expected_commands=flip_k)
    ok = (
        not flip_aborted
        and flip_pub_steps == flip_k
        and len(flip_backend.published_eef_commands) == flip_k
        and flip_cont["status"] == "PASS"
    )
    return ok, {
        "status": "PASS" if ok else "FAIL",
        "steps_tested": flip_k,
        "published_steps": flip_pub_steps,
        "continuity": flip_cont,
    }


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
    valid_ref = s23.validate_gripper_ref(reference)

    offline_any = raw_episode_dir is None or lerobot_dataset_dir is None
    if offline_any and not allow_offline_synthetic:
        raise ValueError("raw_episode_dir and lerobot_dataset_dir are required unless allow_offline_synthetic=True.")

    # 若显式指定（或真实模式默认存在）rollout_init_pose.json，则同步其真实下肢/腰部/颈部与双臂休止姿态
    init_pose_data: dict[str, Any] | None = None
    if init_pose_json is _UNSET_INIT_POSE:
        use_init_json: Path | str | None = None if offline_any else DEFAULT_INIT_POSE_JSON
    else:
        use_init_json = init_pose_json  # type: ignore[assignment]
    if use_init_json is not None:
        init_pose_data = load_rollout_init_pose_json(use_init_json)

    nk_src = neck_deg if neck_deg is not None else (init_pose_data["neck_deg"] if init_pose_data is not None else DEFAULT_NECK_DEG)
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

    # Stage 1 & Stage 2
    stage_1_report = verify_stage_1(raw_episode_dir, syn_nf)
    stage_2_report, T_re, gripper_kin = verify_stage_2(up, valid_ref)

    # 加载 episode 与跨源身份核验
    if lerobot_dataset_dir is not None:
        ep_data = dataset_loader.load_lerobot_episode_strict(Path(lerobot_dataset_dir), episode_index=ep_idx)
    else:
        ep_data = dataset_loader.build_synthetic_e2e_episode(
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

    # 独立重建 T_B_C_robot 并与 Stage 4 交叉核验
    ik_solver = Autolife7DofArmIK(up, neck_deg=nk, extra_joints_deg=merged_extra_deg, arm_rest_deg=arm_rest_deg)
    init_pose_fk_errs = verify_init_pose_fk(ik_solver, init_pose_data)

    kin_s21 = s21.load_urdf_kinematics(up)
    T_B_C_robot = s4.compute_autolife_head_camera_pose(
        up, neck_deg=nk, extra_joints_deg=merged_extra_deg or None, kin=kin_s21
    )
    T_B_C_indep = ik_solver.compute_independent_head_camera_optical_pose()
    t_bc_parity_max = float(np.max(np.abs(T_B_C_robot - T_B_C_indep)))
    T_C_B_indep = invert_se3(T_B_C_indep)

    mapped_0 = s4.map_camera_state_to_autolife_chest(states[0], T_B_C_robot=T_B_C_robot, reference=valid_ref)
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
    st0_reencoded = s4.encode_robot_observation_state_20d(
        obs0_unshifted,
        mode="umi_ego",
        urdf_path=up,
        neck_deg_fallback=nk,
        extra_joints_deg=merged_extra_deg or None,
        reference=valid_ref,
    )
    st0_unshifted_max_diff = float(np.max(np.abs(st0_reencoded - states[0])))

    # Stage 3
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

    # FK 与 Stage 2.1 一致性交叉核验
    fk_parity_max_m = 0.0
    for side in VALID_ARM_SIDES:
        cap = side.capitalize()
        q_probe = np.radians(np.array([-15.0, -10.0, 20.0, 60.0 if side == "left" else -60.0, 10.0, -5.0, 12.0]))
        T_ours = ik_solver.fk(side, q_probe)
        jmap = dict(merged_extra_deg)
        for jname, ang in zip(s4.AUTOLIFE_NECK_JOINTS, nk):
            jmap[jname] = float(ang)
        for jname, qv in zip(ik_solver.arm_joint_names(side), q_probe):
            jmap[jname] = math.degrees(float(qv))
        T_s21 = kin_s21.fk(f"Link_{cap}_Wrist_Lower_to_Gripper", jmap, base_link="Link_Zero_Point")
        fk_parity_max_m = max(fk_parity_max_m, float(np.max(np.abs(T_ours - T_s21))))

    # Stage 5 + Stage 4 闭环执行与反号压力测试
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

    backend, clock, full_T_E_ref, full_g_ref, exec_stats = _run_closed_loop_execution(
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
    flip_stress_ok, flip_stress_report = _run_quat_flip_stress_test(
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
    report = sanitize_json_strict(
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
