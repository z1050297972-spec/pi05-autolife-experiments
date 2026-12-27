"""Unit tests for paper-to-real onboard verification: E* subdivider, AR overlay, mock execution, and 310 sync."""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pytest

import se3_math as sm
from robot_posture import (
    live_probe_cli,
    load_posture_config,
    ros2_prepare_cli,
    run_live_probe,
    subdivide_bimanual_e_star_delta,
)
from robot_posture.rollout_init_pose import (
    DEFAULT_INIT_POSE_JSON,
    load_rollout_observation,
)
from robot_safety import (
    ActionChunkInput,
    CanonicalEStar20DAdapter,
    ExecutionMode,
    MockRobotBackend,
    RobotObservation,
    SafeMotionExecutor,
    SafetyConfig,
)

EXP_ROOT = Path(__file__).resolve().parents[3]


def test_e_star_subdivider_90deg_pivot_zero_tip_drift_and_zero_safety_clamp() -> None:
    cfg = load_posture_config()
    ak = cfg.autolife_kinematics
    ref = cfg.gripper_reference
    T_we_l = ak.T_wrist_from_e_star("left", ref)
    T_we_r = ak.T_wrist_from_e_star("right", ref)

    real = load_rollout_observation(DEFAULT_INIT_POSE_JSON)
    T_wl_0 = sm.pose_to_se3(*real.get_arm_pose("left"))
    T_wr_0 = sm.pose_to_se3(*real.get_arm_pose("right"))
    dT_rot90 = sm.delta_se3_from_axis_angle([0.0, 0.0, 1.0], 90.0, (0.0, 0.0, 0.0))

    traj = subdivide_bimanual_e_star_delta(
        T_wl_0,
        T_wr_0,
        0.045,
        0.045,
        T_wrist_from_e_star_left=T_we_l,
        T_wrist_from_e_star_right=T_we_r,
        dT_e_star_right=dT_rot90,
        max_wrist_substep_m=0.008,
        max_rot_substep_deg=2.5,
    )
    assert traj.num_substeps >= 36
    assert traj.max_wrist_step_m <= 0.008 + 1e-9
    assert traj.max_wrist_rot_deg <= 2.5 + 1e-9
    assert traj.total_wrist_chord_m["right"] > 0.30
    assert traj.total_wrist_arc_m["right"] > traj.total_wrist_chord_m["right"]
    assert traj.total_tip_chord_m["right"] < 1e-12
    assert traj.max_tip_line_deviation_m["right"] < 1e-12

    init_obs = RobotObservation(
        ts_ns=1_000_000_000,
        left_pos=T_wl_0[:3, 3].copy(),
        left_quat_xyzw=sm.rotmat_to_quat_xyzw(T_wl_0[:3, :3]),
        right_pos=T_wr_0[:3, 3].copy(),
        right_quat_xyzw=sm.rotmat_to_quat_xyzw(T_wr_0[:3, :3]),
        left_gripper_01=0.5,
        right_gripper_01=0.5,
        neck_deg=real.neck_deg.copy(),
        left_arm_deg=np.zeros(7),
        right_arm_deg=np.zeros(7),
        recv_monotonic_ns=1_000_000_000,
        source_eef_ts_s=1.0,
        source_joints_ts_s=1.0,
        leg_waist_deg=real.leg_waist_deg.copy(),
    )
    clock_ns = [1_000_000_000]

    def _adv(dt: float) -> None:
        clock_ns[0] += int(round(dt * 1e9))

    safety_cfg = SafetyConfig(
        mode=ExecutionMode.CLOSED_LOOP_SAFE,
        active_arms=("left", "right"),
        max_step_m=0.015,
        max_rot_deg=5.0,
        ws_min_m=(0.06, -0.60, 0.45),
        ws_max_m=(0.70, 0.60, 1.30),
        command_timeout_s=2.0,
        anchor_max_age_s=20.0,
        install_signal_handlers=False,
        enable_runtime_kinematic_fuses=False,
    )
    adapter = CanonicalEStar20DAdapter(
        T_left_robot_from_e_star=T_we_l,
        T_right_robot_from_e_star=T_we_r,
        couple_step_limits=True,
    )

    # 1) 未细分单步直发 90° 会被单步限幅直接截断在 1 小步
    raw_1step = traj.chunk_anchored_20d[-1:, :]
    b_unsub = MockRobotBackend(
        initial_obs=init_obs, read_only=False, wall_ns_fn=lambda: clock_ns[0], monotonic_ns_fn=lambda: clock_ns[0]
    )
    with SafeMotionExecutor(
        safety_cfg,
        backend=b_unsub,
        adapters={"canonical_e_star_20d": adapter},
        wall_ns_fn=lambda: clock_ns[0],
        monotonic_ns_fn=lambda: clock_ns[0],
        sleep_fn=_adv,
    ) as ex_unsub:
        rep_unsub = ex_unsub.execute_chunk(
            ActionChunkInput(1, ex_unsub.read_observation(), raw_1step, "canonical_e_star_20d"),
            k_exec=1,
            hz=20.0,
        )
        obs_unsub = ex_unsub.read_observation()
    assert rep_unsub.clamped_steps == 1
    T_wr_unsub = sm.pose_to_se3(*obs_unsub.get_arm_pose("right"))
    assert sm.se3_error(T_wr_unsub, traj.wrist_targets_se3["right"][-1])["rot_err_deg"] > 80.0

    # 2) E* 测地细分子步后：0 步触发限幅，手腕走完 ~324mm 圆弧精确抵达 90°，指尖零位移
    b_sub = MockRobotBackend(
        initial_obs=init_obs, read_only=False, wall_ns_fn=lambda: clock_ns[0], monotonic_ns_fn=lambda: clock_ns[0]
    )
    with SafeMotionExecutor(
        safety_cfg,
        backend=b_sub,
        adapters={"canonical_e_star_20d": adapter},
        wall_ns_fn=lambda: clock_ns[0],
        monotonic_ns_fn=lambda: clock_ns[0],
        sleep_fn=_adv,
    ) as ex_sub:
        rep_sub = ex_sub.execute_chunk(
            ActionChunkInput(2, ex_sub.read_observation(), traj.chunk_anchored_20d, "canonical_e_star_20d"),
            k_exec=traj.num_substeps,
            hz=20.0,
        )
        obs_sub = ex_sub.read_observation()

    assert not rep_sub.aborted
    assert rep_sub.clamped_steps == 0
    assert rep_sub.published_steps == traj.num_substeps
    T_wr_end = sm.pose_to_se3(*obs_sub.get_arm_pose("right"))
    err_end = sm.se3_error(T_wr_end, traj.wrist_targets_se3["right"][-1])
    assert err_end["pos_err_mm"] < 1e-6
    assert err_end["rot_err_deg"] < 1e-5
    T_Er_0 = T_wr_0 @ T_we_r
    T_Er_end = T_wr_end @ T_we_r
    assert float(np.linalg.norm(T_Er_end[:3, 3] - T_Er_0[:3, 3])) < 1e-9


def test_onboard_mock_isolation_without_urdf_or_7dof_ik(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setitem(sys.modules, "robot_kinematics", None)
    monkeypatch.setitem(sys.modules, "robot_kinematics.serial_arm_ik", None)
    monkeypatch.setitem(sys.modules, "robot_kinematics.urdf_loader", None)
    monkeypatch.setitem(sys.modules, "robot_posture.rollout_init_pose", None)

    monkeypatch.setitem(sys.modules, "robot_posture.urdf_posture", None)
    out_plan = tmp_path / "mock_plan.json"
    rc = ros2_prepare_cli.main(["--ros2-mode", "mock", "--export-json", str(out_plan)])
    assert rc == 0
    data = json.loads(out_plan.read_text(encoding="utf-8"))
    assert data["urdf_model"] is None
    assert data["ros2_execution"]["converged"] is True

    with pytest.raises(SystemExit) as err:
        ros2_prepare_cli.main(["--ros2-mode", "mock", "--export-model-init-pose", str(tmp_path / "m.json")])
    assert err.value.code == 2 and not (tmp_path / "m.json").exists()


@pytest.mark.parametrize("check", ["tip_forward", "tip_pivot_arc"])
def test_pose_only_probe_keeps_zero_degree_feedback_without_sending(monkeypatch, check):
    original = SafeMotionExecutor.from_mock

    def from_open_gripper(config, *, initial_obs, **kwargs):
        initial_obs.right_gripper_01 = 1.0
        return original(config, initial_obs=initial_obs, **kwargs)

    monkeypatch.setattr(SafeMotionExecutor, "from_mock", from_open_gripper)

    def unexpected_gripper_command(self, payload):
        pytest.fail(f"Unexpected gripper command during {check}: {payload}")

    monkeypatch.setattr(MockRobotBackend, "publish_gripper", unexpected_gripper_command)
    report = run_live_probe(check=check, exec_mode="mock", arm="right", output_fn=lambda _: None)
    assert report["overall_pass"] and len(report["segments"]) == 2
    for segment in report["segments"]:
        arm = segment["arms"]["right"]
        assert segment["published_steps"] > 0
        assert arm["command_motor_deg"] is None and arm["command_autolife_open_mm"] is None
        assert arm["paper_autolife_open_mm"] == arm["settled_autolife_open_mm"] == 90.0
        assert arm["autolife_open_err_mm"] == arm["command_saturation_mm"] == 0.0


def test_live_probe_all_three_gates_and_ar_overlay_artifacts(tmp_path: Path) -> None:
    # Gate 1: Eye AR (zero motion + live_ba vs CAD comparison + 2x3 virtual camera grid)
    table_path = tmp_path / "table.json"
    table_path.write_text(json.dumps({
        "schema": "autolife_table_v1", "translation_unit": "m", "base_link": "Link_Zero_Point",
        "axes": ["into_table", "left", "up"], "origin_m": [0.3, 0.0, 0.76],
        "x_point_m": [0.4, 0.0, 0.76], "y_point_m": [0.3, 0.1, 0.76],
    }))
    dir_eye = tmp_path / "gate1_eye"
    rc_eye = live_probe_cli.main(
        [
            "--check", "eye_ar",
            "--table-calibration", str(table_path),
            "--exec-mode", "mock",
            "--camera", "mock",
            "--compare-cad-extrinsic",
            "--out-dir", str(dir_eye),
        ]
    )
    assert rc_eye == 0
    rep_eye = json.loads((dir_eye / "probe_report.json").read_text(encoding="utf-8"))
    assert rep_eye["overall_pass"] is True
    paper = rep_eye["initial_paper_state"]
    assert set(paper["states_20d"]) == {"canonical_table_e_star_20d"}
    state = paper["states_20d"]["canonical_table_e_star_20d"]
    for side, offset in (("left", 0), ("right", 10)):
        arm = paper["arms"][side]
        np.testing.assert_allclose(state[offset:offset + 3], np.asarray(arm["e_star_pos_m"]) - [0.3, 0, 0.76])
        assert state[offset + 9] == pytest.approx(arm["gripper_m"])
    assert rep_eye["initial_paper_state"]["calibration"]["head_cam_live_ba_vs_cad_shift_mm"] == pytest.approx(
        48.96, abs=1.5
    )
    head_ar = cv2.imread(str(dir_eye / "head_ar_overlay.jpg"), cv2.IMREAD_COLOR)
    grid_2x3 = cv2.imread(str(dir_eye / "virtual_cameras_2x3.jpg"), cv2.IMREAD_COLOR)
    assert head_ar is not None and head_ar.shape == (480, 640, 3)
    assert grid_2x3 is not None and grid_2x3.shape == (960, 1920, 3)
    right_diag = rep_eye["visual_diagnostics"]["before_head_ar"]["arms"]["right"]
    assert right_diag["in_bounds"] is True
    assert right_diag["live_ba_minus_cad_norm_px"] > 20.0

    # 96.7 mm 对应 90 mm 标定上限，执行端止于 10° 对应的 87.5 mm。
    rep_grip = run_live_probe(
        check="gripper_ruler",
        exec_mode="mock",
        arm="right",
        pika_mm_seq="96.7,60.0,45.0,0.0",
        output_fn=lambda _s: None,
    )
    assert rep_grip["overall_pass"] is True
    assert rep_grip["initial_paper_state"]["states_20d"] == {}
    assert [s["arms"]["right"]["paper_autolife_open_mm"] for s in rep_grip["segments"]] == pytest.approx(
        [90.0, 60.0, 45.0, 0.0], abs=1e-9,
    )
    expected_al_mm = [87.5, 60.0, 45.0, 0.0]
    for seg, exp_mm in zip(rep_grip["segments"], expected_al_mm):
        assert seg["arms"]["right"]["command_autolife_open_mm"] == pytest.approx(exp_mm, abs=1e-9)
        assert seg["arms"]["right"]["settled_autolife_open_mm"] == pytest.approx(exp_mm, abs=1e-9)
        assert seg["arms"]["right"]["settled_wrist_shift_mm"] < 1e-9

    # Gate 3a & 3b: Tip forward (+30mm) & Tip pivot arc (+20 deg) + Interactive
    dir_arc = tmp_path / "gate3_arc"
    rc_arc = live_probe_cli.main(
        [
            "--check", "tip_pivot_arc",
            "--exec-mode", "mock",
            "--camera", "mock",
            "--arm", "right",
            "--angle-deg", "20",
            "--table-height-m", "0.76",
            "--out-dir", str(dir_arc),
        ]
    )
    assert rc_arc == 0
    rep_arc = json.loads((dir_arc / "probe_report.json").read_text(encoding="utf-8"))
    assert rep_arc["overall_pass"] is True
    outbound = rep_arc["segments"][0]
    assert outbound["clamped_steps"] == 0
    assert outbound["arms"]["right"]["settled_wrist_shift_mm"] > 75.0
    assert outbound["arms"]["right"]["settled_tip_shift_mm"] < 1e-6
    ba_img = cv2.imread(str(dir_arc / "before_after_ar.jpg"), cv2.IMREAD_COLOR)
    assert ba_img is not None and ba_img.shape == (480, 1280, 3)

    rep_inter = run_live_probe(
        check="interactive",
        exec_mode="mock",
        arm="both",
        input_fn=lambda _p: "20 0 0 0 0 10 45.0",
        output_fn=lambda _s: None,
    )
    assert rep_inter["overall_pass"] is True
    assert len(rep_inter["segments"]) == 2


def test_sync_to_310_local_dest_includes_decoupled_modules_and_cleans_legacy(tmp_path: Path) -> None:
    staged = tmp_path / "staged_310_root"
    # Pre-seed retired embodiment_prep/ and protected inference/rollouts/ to verify legacy cleanup + rollout protection
    (staged / "robot_posture").mkdir(parents=True)
    (staged / "robot_posture" / "posture_solver.py").write_text("raise RuntimeError('legacy')\n")
    (staged / "embodiment_prep").mkdir(parents=True)
    (staged / "embodiment_prep" / "old_legacy.py").write_text("# retired\n", encoding="utf-8")
    (staged / "inference" / "rollouts").mkdir(parents=True)
    (staged / "inference" / "rollouts" / "keep.jsonl").write_text('{"ok": true}\n', encoding="utf-8")

    sync_script = EXP_ROOT / "scripts" / "sync_to_310.sh"
    proc = subprocess.run(
        ["bash", str(sync_script), "--local-dest", str(staged)],
        cwd=str(EXP_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"sync_to_310 failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert not (staged / "embodiment_prep").exists()
    assert (staged / "inference" / "rollouts" / "keep.jsonl").is_file()
    assert (staged / "config" / "virtual_camera.yaml").is_file()
    assert (staged / "config" / "gripper_mapping.yaml").is_file()
    assert (staged / "config" / "robot_posture.yaml").is_file()
    assert (staged / "config" / "robot_autolife_umi_ego.yaml").is_file()
    assert not (staged / "config" / "workstation_pi05.yaml").exists()
    assert not (staged / "inference" / "configs" / "workstation_pi05.yaml").exists()
    assert not (staged / "inference" / "configs" / "robot_autolife_umi_ego.yaml").exists()
    assert (staged / "virtual_camera" / "rig.py").is_file()
    assert (staged / "gripper_mapping" / "mapper.py").is_file()
    assert not (staged / "gripper_mapping" / "onboard_gripper_agent.py").exists()
    assert (staged / "device_connect" / "onboard_gripper_agent.py").is_file()
    assert not (staged / "device_connect" / "pika_link.py").exists()
    assert (staged / "robot_posture" / "live_probe_cli.py").is_file()
    assert not (staged / "robot_posture" / "posture_solver.py").exists()
    assert not (staged / "robot_posture" / "urdf_posture.py").exists()
    assert not (staged / "robot_posture" / "rerun_preview.py").exists()
    assert not (staged / "robot_posture" / "rollout_init_pose.py").exists()
    assert not (staged / "verification").exists()
    assert not (staged / "assets").exists()

    # 在仅挂载 staged_310_root 的纯净隔离进程中执行 live_probe_cli 与 ros2_prepare_cli，证明零未同步依赖
    isolated_out = tmp_path / "isolated_probe_out"
    env = dict(os.environ)
    env["PYTHONPATH"] = str(staged)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    probe_proc = subprocess.run(
        [
            sys.executable,
            "-m", "robot_posture.live_probe_cli",
            "--check", "tip_pivot_arc",
            "--exec-mode", "mock",
            "--camera", "mock",
            "--compare-cad-extrinsic",
            "--out-dir", str(isolated_out),
        ],
        cwd=str(tmp_path),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert probe_proc.returncode == 0, f"Isolated onboard probe failed:\n{probe_proc.stderr}"
    assert (isolated_out / "probe_report.json").is_file()
    assert (isolated_out / "before_after_ar.jpg").is_file()

    prep_proc = subprocess.run(
        [sys.executable, "-m", "robot_posture.ros2_prepare_cli", "--ros2-mode", "mock"],
        cwd=str(tmp_path),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert prep_proc.returncode == 0, f"Isolated onboard ros2_prepare_cli failed:\n{prep_proc.stderr}"
    assert "skipped (synthetic mock)" in prep_proc.stdout

    # 机载无 rerun_preview.py / robot_kinematics 时执行 import *、仅提供机载功能
    star_proc = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import robot_posture as rp; "
                "from virtual_camera import *; from gripper_mapping import *; "
                "from device_connect import *; from robot_posture import *; "
                "assert 'run_live_probe' in globals() and 'parse_autolife_gripper_feedback' in globals(); "
                "assert 'solve_urdf_model_posture' not in rp.__all__; "
                "assert 'load_exported_urdf_model_init_pose_json' not in rp.__all__; "
                "assert not hasattr(rp, 'solve_embodiment_initial_posture'); "
                "assert not hasattr(rp, 'solve_real_robot_posture'); "
                "assert not hasattr(rp, 'compute_real_wrist_targets_from_live_obs'); "
                "assert rp.load_posture_config().autolife_kinematics.ws_min_m.shape == (3,)"
            ),
        ],
        cwd=str(tmp_path),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert star_proc.returncode == 0, f"Onboard star import / mock isolation failed:\n{star_proc.stderr}"

    # 即使机载磁盘上存在真实 URDF 文件，缺乏 robot_kinematics 时 ros2_prepare_cli 仍能独立运行模拟验证
    dummy_urdf = tmp_path / "onboard_factory.urdf"
    dummy_urdf.write_text("<robot name='dummy'/>\n", encoding="utf-8")
    custom_rp_yaml = (staged / "config" / "robot_posture.yaml").read_text(encoding="utf-8").replace(
        'model_urdf_path: "assets/autolife_s2_urdf/descriptions/urdfs/robot_v2_2.urdf"',
        f'model_urdf_path: "{dummy_urdf.as_posix()}"',
    )
    custom_rp_path = tmp_path / "custom_onboard_posture.yaml"
    custom_rp_path.write_text(custom_rp_yaml, encoding="utf-8")
    prep_existing_urdf_proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "robot_posture.ros2_prepare_cli",
            "--config",
            str(custom_rp_path),
            "--virtual-camera-config",
            str(staged / "config" / "virtual_camera.yaml"),
            "--gripper-config",
            str(staged / "config" / "gripper_mapping.yaml"),
            "--ros2-mode",
            "mock",
        ],
        cwd=str(tmp_path),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert prep_existing_urdf_proc.returncode == 0, (
        f"Isolated onboard ros2_prepare_cli with existing URDF file failed:\n{prep_existing_urdf_proc.stderr}"
    )
    assert "skipped (synthetic mock)" in prep_existing_urdf_proc.stdout


def test_review_regressions_signed_180deg_hz_bounds_stale_camera_and_shm_dtype(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg = load_posture_config()
    ak = cfg.autolife_kinematics
    ref = cfg.gripper_reference
    T_we_l = ak.T_wrist_from_e_star("left", ref)
    T_we_r = ak.T_wrist_from_e_star("right", ref)
    real = load_rollout_observation(DEFAULT_INIT_POSE_JSON)
    T_wl_0 = sm.pose_to_se3(*real.get_arm_pose("left"))
    T_wr_0 = sm.pose_to_se3(*real.get_arm_pose("right"))

    # P0-2: +-180° 往返旋转必须沿相反方向退回（去程与返程中点手腕 Y 坐标位于对侧，禁止 +360° 同向绕线）
    rv_pos180 = np.array([0.0, 0.0, math.pi], dtype=np.float64)
    rv_neg180 = np.array([0.0, 0.0, -math.pi], dtype=np.float64)
    traj_pos = subdivide_bimanual_e_star_delta(
        T_wl_0, T_wr_0, 0.045, 0.045,
        T_wrist_from_e_star_left=T_we_l, T_wrist_from_e_star_right=T_we_r,
        rotvec_e_star_right=rv_pos180,
    )
    T_wr_180 = traj_pos.wrist_targets_se3["right"][-1]
    traj_ret = subdivide_bimanual_e_star_delta(
        T_wl_0, T_wr_180, 0.045, 0.045,
        T_wrist_from_e_star_left=T_we_l, T_wrist_from_e_star_right=T_we_r,
        rotvec_e_star_right=rv_neg180,
    )
    mid_pos = traj_pos.wrist_targets_se3["right"][traj_pos.num_substeps // 2][:3, 3]
    mid_ret = traj_ret.wrist_targets_se3["right"][traj_ret.num_substeps // 2][:3, 3]
    # 沿原圆弧原路退回时，去程中点与返程中点在空间上重合（若同向继续转 +180° 则中点在对径两侧相差 ~460mm）
    assert float(np.linalg.norm(mid_pos - mid_ret)) < 0.015
    assert sm.se3_error(traj_ret.wrist_targets_se3["right"][-1], T_wr_0)["pos_err_mm"] < 1e-9

    # P1-3: 非法 hz / settle_s / 超 180° 转角必须在建连前立即拒绝
    for bad_kwargs in (
        {"hz": 0.0},
        {"hz": -5.0},
        {"settle_s": -0.1},
        {"settle_s": float("inf")},
        {"check": "tip_pivot_arc", "angle_deg": 185.0},
    ):
        with pytest.raises(ValueError):
            run_live_probe(exec_mode="mock", output_fn=lambda _s: None, **bad_kwargs)  # type: ignore[arg-type]

    # P1-6: 冻结过期的相机帧（例如 2000ms > 500ms 上限）必须 Fail-Closed 抛出 CameraCaptureError
    from inference.robot.camera_image import CameraCaptureError
    from inference.robot.mock_camera import MockCameraRig

    monkeypatch.setattr(
        live_probe_cli,
        "_open_camera_rig",
        lambda *_a, **_kw: MockCameraRig(synthetic_age_ms=2000.0),
    )
    with pytest.raises(CameraCaptureError, match="Stale"):
        run_live_probe(check="eye_ar", exec_mode="mock", camera_mode="mock", output_fn=lambda _s: None)

    # P1-4: AutoLifeCameraRig.capture_native_bgr 必须拒绝 float32 脏帧并自动转换 4 通道 BGRA -> 3 通道 BGR
    from inference.robot.shm_camera import AutoLifeCameraRig

    class _FakeReader:
        def __init__(self, arr: np.ndarray) -> None:
            self._arr = arr

        def read_bgr_with_ts(self) -> tuple[np.ndarray, int]:
            return self._arr, time.time_ns()

        def close(self) -> None:
            pass

    rig = object.__new__(AutoLifeCameraRig)
    rig._labels = {"head": "rgbd_head", "left_wrist": "hand_left", "right_wrist": "hand_right"}
    rig._read_retries = 1
    rig._retry_sleep_s = 0.0
    rig._last_ts_ns = {}
    rig._last_change_mono_ns = {}
    rig._readers = {"head": _FakeReader(np.zeros((480, 640, 3), dtype=np.float32))}
    with pytest.raises(CameraCaptureError, match="uint8"):
        rig.capture_native_bgr(cameras=("head",))

    bgra = np.zeros((480, 640, 4), dtype=np.uint8)
    bgra[:, :, 1] = 123
    bgra[:, :, 3] = 255
    rig._readers = {"head": _FakeReader(bgra)}
    bundle = rig.capture_native_bgr(cameras=("head",))
    assert bundle.bgr_images["head"].shape == (480, 640, 3)
    assert int(bundle.bgr_images["head"][0, 0, 1]) == 123


def test_benchmark_20_pika_groups_end_to_end_and_stats(tmp_path: Path) -> None:
    out_dir = tmp_path / "bench20"
    rc = live_probe_cli.main(
        [
            "--check", "benchmark_20",
            "--exec-mode", "mock",
            "--camera", "mock",
            "--arm", "right",
            "--table-height-m", "0.76",
            "--compare-cad-extrinsic",
            "--out-dir", str(out_dir),
        ]
    )
    assert rc == 0
    rep = json.loads((out_dir / "probe_report.json").read_text(encoding="utf-8"))
    assert rep["overall_pass"] is True
    assert len(rep["segments"]) == 20
    b20 = rep["benchmark_20"]
    assert b20["num_planned_groups"] == 20
    assert b20["num_completed_groups"] == 20
    r_sum = b20["summary_by_arm"]["right"]
    full_open = b20["groups"][0]["arms"]["right"]
    assert full_open["paper_expected"]["autolife_open_mm"] == pytest.approx(90.0, abs=1e-9)
    assert full_open["command_target"]["autolife_motor_deg"] == 10.0
    assert full_open["real_measured"]["autolife_open_mm"] == pytest.approx(87.5, abs=1e-9)
    assert full_open["errors"]["command_saturation_mm"] == pytest.approx(2.5, abs=1e-9)
    assert r_sum["algorithm_20d_rot6d_roundtrip"]["max_pos_err_mm"] < 1e-9
    assert r_sum["algorithm_20d_rot6d_roundtrip"]["max_rot_err_deg"] < 1e-9
    assert r_sum["gripper_autolife_open_err_mm_all_20"]["max"] < 1e-9
    assert r_sum["fingertip_pos_err_mm_all_20"]["max"] < 1e-6
    assert r_sum["fingertip_rot_err_deg_all_20"]["max"] < 1e-5
    assert r_sum["gripper_hysteresis_45mm"]["hysteresis_abs_diff_mm"] < 1e-9
    assert r_sum["final_t0_return_residual"]["tip_pos_err_mm"] < 1e-6
    assert r_sum["final_t0_return_residual"]["autolife_open_err_mm"] < 1e-9

    kf_img = cv2.imread(str(out_dir / "benchmark_20_keyframes_ar.jpg"), cv2.IMREAD_COLOR)
    assert kf_img is not None and kf_img.shape == (960, 1280, 3)


