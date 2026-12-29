"""``robot_safety`` 四重安全围栏、三道实测物理熔断、解耦零造轮子门禁与 ROS 2 桥接回归测试。"""

from __future__ import annotations

import ast
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import threading
import time
import types
from typing import Any

import numpy as np
import pytest

EXP_ROOT = Path(__file__).resolve().parents[3]
ROBOT_SAFETY_DIR = EXP_ROOT / "robot_ops" / "robot_safety"

from device_connect import autolife_ros2_protocol as ros2_proto
from embodiment_specs import (
    DEFAULT_MIN_BIMANUAL_TIP_SEP_M,
    DEFAULT_SAFE_WS_MAX_M,
    DEFAULT_SAFE_WS_MIN_M,
    get_autolife_T_robot_from_e_star,
)
import gripper_mapping
from gripper_mapping import (
    AutolifeGripperConfig,
    AutolifeGripperRangeMapper,
    DEFAULT_AUTOLIFE_CALIBRATION_KNOTS_DEG_M,
    DEFAULT_AUTOLIFE_GRIPPER_MAPPER,
    DEFAULT_UNIFIED_GRIPPER_MAPPER,
)
import robot_safety
from robot_safety import (
    ActionAdapter,
    ActionChunkInput,
    CanonicalEStar20DAdapter,
    ChunkExecutionReport,
    DEFAULT_NODE_ID,
    DeltaEef7DAdapter,
    ESTOP_MANUAL_RESET_ACK,
    ExecutionMode,
    FACTORY_EEF_MAX_STEP_M,
    HARD_MAX_HZ,
    HARD_MIN_HZ,
    MockRobotBackend,
    ObservationReadError,
    REQUIRED_EEF_COMMAND_KEYS,
    ReadOnlyBackendView,
    ReadOnlyGuardView,
    RobotObservation,
    Ros2RobotBackend,
    SafeMotionExecutor,
    SafetyConfig,
    SafetyGuard,
    build_topic_names,
    combine_feedback_to_observation,
    make_default_safe_observation,
    parse_eef_pose_payload,
    parse_joints_status_payload,
    resolve_node_id,
    rot6d_col_major_to_rotmat,
    validate_eef_command_payload,
    validate_gripper_command_payload,
)
import robot_safety.dry_run_cli as dry_run_cli
from se3_math import (
    normalize_quat_xyzw,
    quat_geodesic_angle_deg,
    quat_mul_xyzw,
    quat_xyzw_to_rotmat,
    rotvec_to_quat_xyzw,
)

SNAPSHOT_EEF = EXP_ROOT / "assets" / "autolife_310" / "live_snapshot_eef.json"
SNAPSHOT_JOINTS = EXP_ROOT / "assets" / "autolife_310" / "live_snapshot_joints.json"

EXPECTED_SAFETY_EXPORTS: frozenset[str] = frozenset(
    {
        "ALLOWED_GRIPPER_COMMAND_KEYS",
        "ActionAdapter",
        "ActionChunkInput",
        "ActionSemantics",
        "ArmBubbleConstraint",
        "ArmCommandTarget",
        "ArmSide",
        "AutolifeGripperRangeMapper",
        "BaseUncalibratedTestAdapter",
        "CanonicalEStar20DAdapter",
        "ChunkExecutionReport",
        "DEFAULT_AUTOLIFE_GRIPPER_MAPPER",
        "DEFAULT_MIN_BIMANUAL_TIP_SEP_M",
        "DEFAULT_NODE_ID",
        "DEFAULT_SAFE_WS_MAX_M",
        "DEFAULT_SAFE_WS_MIN_M",
        "DeltaEef7DAdapter",
        "DesiredArmTargets",
        "ESTOP_MANUAL_RESET_ACK",
        "ExecutionMode",
        "FACTORY_EEF_MAX_STEP_M",
        "FACTORY_EEF_WS_MAX_M",
        "FACTORY_EEF_WS_MIN_M",
        "GripperStepClampResult",
        "HARD_MAX_HZ",
        "HARD_MAX_ROT_DEG",
        "HARD_MAX_TEST_SCALE_M",
        "HARD_MIN_HZ",
        "KinematicFuseMonitor",
        "MAX_FUTURE_SKEW_S",
        "MockRobotBackend",
        "ObservationReadError",
        "PublishAbortedError",
        "REQUIRED_EEF_COMMAND_KEYS",
        "ReadOnlyBackendView",
        "ReadOnlyGuardView",
        "RobotBackend",
        "RobotObservation",
        "Ros2RobotBackend",
        "SafeMotionExecutor",
        "SafeStepResult",
        "SafetyConfig",
        "SafetyGuard",
        "VALID_ACTION_SEMANTICS",
        "VALID_ARM_SIDES",
        "build_topic_names",
        "combine_feedback_to_observation",
        "create_default_adapters",
        "format_step_confirm_prompt",
        "install_process_signal_handlers",
        "make_default_safe_observation",
        "parse_eef_pose_payload",
        "parse_joints_status_payload",
        "resolve_autolife_gripper_mapper",
        "resolve_node_id",
        "restore_process_signal_handlers",
        "rot6d_col_major_to_rotmat",
        "validate_eef_command_payload",
        "validate_gripper_command_payload",
        "validate_observation_numerics",
    }
)

FORBIDDEN_QUAT_REEXPORTS: frozenset[str] = frozenset(
    {
        "align_quat_hemisphere",
        "normalize_quat_xyzw",
        "quat_geodesic_angle_deg",
        "quat_geodesic_angle_rad",
        "quat_mul_xyzw",
        "quat_slerp_xyzw",
        "quat_xyzw_to_rotmat",
        "rotmat_to_quat_xyzw",
        "rotvec_to_quat_xyzw",
    }
)


class _FakeClock:
    def __init__(self, mono_s: float = 100.0, wall_s: float = 1_797_600_000.0) -> None:
        self.mono_ns = int(round(mono_s * 1e9))
        self.wall_ns = int(round(wall_s * 1e9))

    def mono(self) -> int:
        return self.mono_ns

    def wall(self) -> int:
        return self.wall_ns

    def advance(self, dt_s: float) -> None:
        d = int(round(dt_s * 1e9))
        self.mono_ns += d
        self.wall_ns += d

    def sleep(self, dt_s: float) -> None:
        self.advance(max(0.0, dt_s))


def _make_obs(clk: _FakeClock | None = None, **overrides: Any) -> RobotObservation:
    obs = make_default_safe_observation(
        ts_ns=None if clk is None else clk.wall(),
        recv_monotonic_ns=None if clk is None else clk.mono(),
    )
    for k, v in overrides.items():
        setattr(obs, k, v)
    return obs


# ---------------------------------------------------------------------------
# 1. 架构解耦门禁：零重复造轮子、零重依赖导入与干净公开导出
# ---------------------------------------------------------------------------


def test_decoupling_ast_hygiene_zero_heavy_deps_and_clean_exports() -> None:
    assert not (ROBOT_SAFETY_DIR / "gripper_mapper.py").exists(), (
        "Duplicate robot_safety/gripper_mapper.py must be deleted in favor of gripper_mapping."
    )

    probe = "\n".join(
        [
            "import importlib.abc, sys",
            "OFFLINE = {'device_connect.pika_link', 'device_connect.autolife_ssh', 'device_connect.pika_ros2_capture'}",
            "class _Onboard310Finder(importlib.abc.MetaPathFinder):",
            "    def find_spec(self, fullname, path, target=None):",
            "        if fullname in OFFLINE:",
            "            raise ModuleNotFoundError(f'Onboard 310 simulation blocks {fullname}', name=fullname)",
            "        return None",
            "sys.meta_path.insert(0, _Onboard310Finder())",
            "import robot_safety, robot_safety.dry_run_cli, robot_safety.ros2_bridge",
            "banned = (",
            "    'torch', 'lerobot', 'rclpy', 'aiohttp', 'scipy', 'cv2', 'rerun', 'yaml',",
            "    'robot_kinematics', 'spatial_calibration', 'common', 'stage_5', 'verification',",
            "    'device_connect.pika_link', 'device_connect.autolife_ssh', 'device_connect.pika_ros2_capture'",
            ")",
            "print(','.join(m for m in banned if m in sys.modules))",
        ]
    )
    sub_env = {
        **os.environ,
        "PYTHONPATH": os.pathsep.join(
            str(EXP_ROOT / s) if s else str(EXP_ROOT)
            for s in ("", "core", "embodiment", "policy", "robot_ops")
        ),
        "PYTHONDONTWRITEBYTECODE": "1",
    }
    out = subprocess.run(
        [sys.executable, "-c", probe],
        cwd=EXP_ROOT,
        env=sub_env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert out.stdout.strip() == "", f"robot_safety imported forbidden modules: {out.stdout.strip()}"

    allowed_non_stdlib_roots = {
        "numpy",
        "se3_math",
        "rigid_body",
        "relative_pose",
        "embodiment_specs",
        "device_connect",
        "gripper_mapping",
        "policy_contract",
        "robot_safety",
        "rclpy",
        "std_msgs",
    }
    stdlib_names = set(sys.stdlib_module_names)
    forbidden_helper_defs = {
        "_as_strict_bool",
        "_as_strict_int",
        "_as_strict_float_array",
        "_validate_se3_matrix",
        "_bound",
        "_strict_bool",
        "_req_finite_float",
        "_frozen_vec",
        "_parse_ts",
    }

    for py_file in sorted(ROBOT_SAFETY_DIR.glob("*.py")):
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for top_node in tree.body:
            if isinstance(top_node, ast.Import):
                for a in top_node.names:
                    assert a.name.split(".")[0] not in ("rclpy", "std_msgs"), (
                        f"Top-level ROS import in {py_file.name}"
                    )
            elif isinstance(top_node, ast.ImportFrom) and top_node.module:
                assert top_node.module.split(".")[0] not in ("rclpy", "std_msgs"), (
                    f"Top-level ROS from-import in {py_file.name}"
                )

        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef):
                assert node.name not in forbidden_helper_defs, (
                    f"Reinvented helper {node.name!r} found in {py_file.name}"
                )
            elif isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                assert node.func.attr != "interp", (
                    f"Private np.interp call found in {py_file.name}; use gripper_mapping."
                )
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".")[0]
                    assert top in stdlib_names or top in allowed_non_stdlib_roots, (
                        f"Disallowed import {alias.name!r} in {py_file.name}"
                    )
                    if top == "device_connect":
                        assert alias.name == "device_connect.autolife_ros2_protocol", (
                            f"Only autolife_ros2_protocol allowed from device_connect in {py_file.name}"
                        )
            elif isinstance(node, ast.ImportFrom) and node.module:
                top = node.module.split(".")[0]
                assert top in stdlib_names or top in allowed_non_stdlib_roots, (
                    f"Disallowed from-import {node.module!r} in {py_file.name}"
                )
                if top == "device_connect":
                    assert node.module == "device_connect.autolife_ros2_protocol", (
                        f"Only autolife_ros2_protocol allowed from device_connect in {py_file.name}"
                    )

    exports = set(robot_safety.__all__)
    assert exports == EXPECTED_SAFETY_EXPORTS
    assert exports.isdisjoint(FORBIDDEN_QUAT_REEXPORTS)
    for sym in robot_safety.__all__:
        assert hasattr(robot_safety, sym), f"Missing export: {sym}"

    # 核验单一真源对象引用同一性
    assert robot_safety.AutolifeGripperRangeMapper is gripper_mapping.AutolifeGripperRangeMapper
    assert robot_safety.DEFAULT_AUTOLIFE_GRIPPER_MAPPER is DEFAULT_AUTOLIFE_GRIPPER_MAPPER
    assert robot_safety.GripperStepClampResult is gripper_mapping.GripperStepClampResult
    assert robot_safety.validate_eef_command_payload is ros2_proto.validate_eef_command_payload
    assert robot_safety.parse_eef_pose_payload is ros2_proto.parse_eef_pose_payload
    assert robot_safety.build_topic_names is ros2_proto.build_topic_names
    assert robot_safety.resolve_node_id is ros2_proto.resolve_node_id

    cli_help = subprocess.run(
        [sys.executable, str(ROBOT_SAFETY_DIR / "dry_run_cli.py"), "--help"],
        cwd="/tmp",
        capture_output=True,
        text=True,
        check=False,
    )
    assert cli_help.returncode == 0, cli_help.stderr

    cfg = SafetyConfig()
    assert cfg.mode is ExecutionMode.DRY_RUN
    assert cfg.active_arms == ("right",)
    assert cfg.inactive_arms == ("left",)
    assert cfg.ws_min_m == DEFAULT_SAFE_WS_MIN_M
    assert cfg.ws_max_m == DEFAULT_SAFE_WS_MAX_M
    assert cfg.min_bimanual_tip_sep_m == DEFAULT_MIN_BIMANUAL_TIP_SEP_M
    assert 0.0 < cfg.max_step_m < FACTORY_EEF_MAX_STEP_M
    assert cfg.enable_runtime_kinematic_fuses is True


def test_safety_config_nested_workspace_and_validation() -> None:
    cfg_tbl = SafetyConfig(
        table_height_m=0.60,
        table_clearance_m=0.08,
        install_signal_handlers=False,
    )
    assert cfg_tbl.ws_min_m[2] == pytest.approx(0.68)

    with pytest.raises(Exception):
        cfg_tbl.max_step_m = 0.04  # type: ignore[misc]

    with pytest.raises(ValueError):
        SafetyConfig(max_step_m=0.05)
    with pytest.raises(ValueError):
        SafetyConfig(max_step_m=math.nan)
    with pytest.raises(ValueError):
        SafetyConfig(ws_min_m=(0.01, -0.5, 0.45))
    with pytest.raises(ValueError):
        SafetyConfig(ws_max_m=(0.85, 0.5, 1.30))
    with pytest.raises(ValueError):
        SafetyConfig(active_arms=())
    with pytest.raises(ValueError):
        SafetyConfig(max_consecutive_tracking_stall=0)
    with pytest.raises(ValueError):
        SafetyConfig(tracking_stall_min_progress_m=0.0)
    with pytest.raises(ValueError):
        SafetyConfig(install_signal_handlers="yes")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        SafetyConfig(install_signal_handlers=1)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# 2. 安全层 6D 旋转阈值、四元数零范数边界与 AutolifeGripperRangeMapper 复用
# ---------------------------------------------------------------------------


def test_safety_rot6d_and_p0_02_quaternion_zero_norm_zero_publish() -> None:
    assert np.allclose(rot6d_col_major_to_rotmat([1e-7, 0.0, 0.0, 0.0, 1.0, 0.0]), np.eye(3), atol=1e-12)
    for bad_rot6d in (
        [1.0, 0.0, 0.0, 2.0, 0.0, 0.0],
        [1.0, 0.0, 0.0, 1.0, 1e-7, 0.0],
        [1.0, 0.0, 0.0, 1.0, -1e-7, 0.0],
        ["1", "0", "0", "0", "1", "0"],
        np.ma.masked_array([1.0, 0.0, 0.0, 0.0, 1.0, 0.0], mask=[0, 0, 0, 0, 0, 0]),
        np.array([1.0 + 1j, 0.0, 0.0, 0.0, 1.0, 0.0]),
        [True, 0.0, 0.0, 0.0, 1.0, 0.0],
        np.array([1, 0, 0, 0, 1, 0], dtype=object),
    ):
        with pytest.raises(ValueError):
            rot6d_col_major_to_rotmat(bad_rot6d)  # type: ignore[arg-type]

    assert np.allclose(normalize_quat_xyzw([1e-12, 0.0, 0.0, 0.0]), [1.0, 0.0, 0.0, 0.0], atol=1e-15)
    bad_q = np.array([6e-13, 6e-13, 6e-13, 6e-13], dtype=np.float64)
    with pytest.raises(ValueError, match="near-zero norm"):
        normalize_quat_xyzw(bad_q)

    clk = _FakeClock()
    cfg = SafetyConfig(
        mode=ExecutionMode.CLOSED_LOOP_SAFE,
        active_arms=("right",),
        command_timeout_s=2.0,
        install_signal_handlers=False,
    )
    good_obs = _make_obs(clk)
    bad_fb_obs = _make_obs(clk, right_quat_xyzw=bad_q.copy())

    b_fb = MockRobotBackend(
        initial_obs=bad_fb_obs,
        read_only=False,
        wall_ns_fn=clk.wall,
        monotonic_ns_fn=clk.mono,
    )
    with SafeMotionExecutor(cfg, backend=b_fb, wall_ns_fn=clk.wall, monotonic_ns_fn=clk.mono) as ex:
        with pytest.raises(ValueError, match="near-zero norm"):
            ex.read_observation()
        r_fb = ex.validate_and_step(
            bad_fb_obs,
            delta_poses={"right": (np.array([0.005, 0.0, 0.0]), np.array([0.0, 0.0, 0.0, 1.0]))},
            target_grippers_01={"right": 0.5},
        )
        assert not r_fb.accepted and not r_fb.published
        assert "near-zero norm" in (r_fb.rejection_reason or "")
        assert len(b_fb.published_eef_commands) == 0
        assert len(b_fb.published_gripper_commands) == 0

    b_tgt = MockRobotBackend(
        initial_obs=good_obs,
        read_only=False,
        wall_ns_fn=clk.wall,
        monotonic_ns_fn=clk.mono,
    )
    with SafeMotionExecutor(cfg, backend=b_tgt, wall_ns_fn=clk.wall, monotonic_ns_fn=clk.mono) as ex:
        r_tgt = ex.validate_and_step(
            good_obs,
            target_poses={"right": (good_obs.right_pos.copy(), bad_q.copy())},
            target_grippers_01={"right": 0.5},
        )
        assert not r_tgt.accepted and not r_tgt.published
        assert "near-zero norm" in (r_tgt.rejection_reason or "")
        assert not ex.is_estopped

        r_delta = ex.validate_and_step(
            good_obs,
            delta_poses={"right": (np.zeros(3), bad_q.copy())},
            target_grippers_01={"right": 0.5},
        )
        assert not r_delta.accepted and not r_delta.published
        assert "near-zero norm" in (r_delta.rejection_reason or "")
        assert len(b_tgt.published_eef_commands) == 0
        assert len(b_tgt.published_gripper_commands) == 0


def test_gripper_mapping_4pt_calibration_rate_limit_and_executor_knot_guard() -> None:
    gm = DEFAULT_AUTOLIFE_GRIPPER_MAPPER
    for deg, open_m in DEFAULT_AUTOLIFE_CALIBRATION_KNOTS_DEG_M:
        g = gm.motor_deg_to_01(deg, encoder_overshoot_tol_deg=0.0)
        assert gm.gripper_01_to_motor_deg(g) == pytest.approx(deg, abs=1e-12)
        assert gm.gripper_01_to_opening_m(g) == pytest.approx(open_m, abs=1e-12)
        assert gm.gripper_01_to_gap_cm(g) == pytest.approx(open_m * 100.0, abs=1e-12)
        assert gm.gap_cm_to_motor_deg(open_m * 100.0) == pytest.approx(deg, abs=1e-12)

    prev_deg = 361.0
    for g in np.linspace(0.0, 1.0, 1001):
        d = gm.gripper_01_to_motor_deg(float(g))
        assert d < prev_deg
        prev_deg = d
        assert gm.motor_deg_to_01(d, encoder_overshoot_tol_deg=0.0) == pytest.approx(float(g), abs=1e-12)

    with pytest.raises(ValueError):
        gm.motor_deg_to_01(370.0, encoder_overshoot_tol_deg=5.0)
    assert gm.motor_deg_to_01(364.0, encoder_overshoot_tol_deg=5.0) == pytest.approx(0.0)
    assert gm.motor_deg_to_01_saturated(500.0) == pytest.approx(0.0)
    assert gm.opening_m_to_01(0.0967, clip=True) == pytest.approx(1.0)
    assert gm.opening_m_to_01(0.045, clip=True) == pytest.approx(0.5)

    res = gm.clamp_step(0.8, -0.5, 0.15, prev_cmd_01=0.75)
    assert res.range_clamped is True
    assert res.step_clamped is True
    assert res.clamped_target_01 == pytest.approx(0.65)
    assert res.target_gap_cm == pytest.approx(res.target_opening_m * 100.0)

    # 校验 SafeMotionExecutor 既兼容 UnifiedGripperMapper，又严格拦截前后端标定表冲突
    cfg = SafetyConfig(mode=ExecutionMode.DRY_RUN, install_signal_handlers=False)
    with SafeMotionExecutor(cfg, gripper_mapper=DEFAULT_UNIFIED_GRIPPER_MAPPER) as ex_u:
        assert ex_u.backend.is_read_only

    alt_gm = AutolifeGripperRangeMapper(
        AutolifeGripperConfig(
            motor_min_deg=0.0,
            motor_max_deg=360.0,
            encoder_overshoot_tol_deg=5.0,
            calibration_knots_deg_m=((0.0, 0.090), (180.0, 0.045), (360.0, 0.0)),
        )
    )
    b_default = MockRobotBackend(read_only=True, gripper_mapper=gm)
    with pytest.raises(ValueError, match="knots mismatch"):
        SafeMotionExecutor(cfg, backend=b_default, gripper_mapper=alt_gm)


# ---------------------------------------------------------------------------
# 3. Fail-Closed 校验、工作空间/防碰净空、双重限幅与非活动臂锁死
# ---------------------------------------------------------------------------


def test_fail_closed_validation_clearance_and_resting_pose_rejection() -> None:
    clk = _FakeClock()
    cfg = SafetyConfig(
        mode=ExecutionMode.DRY_RUN,
        max_consecutive_stale_obs=3,
        install_signal_handlers=False,
    )
    b = MockRobotBackend(
        initial_obs=_make_obs(clk),
        read_only=True,
        wall_ns_fn=clk.wall,
        monotonic_ns_fn=clk.mono,
    )
    with SafeMotionExecutor(cfg, backend=b, wall_ns_fn=clk.wall, monotonic_ns_fn=clk.mono) as ex:
        obs = _make_obs(clk)
        for bad_dp in (
            np.array([np.nan, 0.0, 0.0]),
            np.array([np.inf, 0.0, 0.0]),
            np.ma.array([0.005, 0.0, 0.0], mask=[True, False, False]),
            [True, 0.0, 0.0],
        ):
            r = ex.validate_and_step(
                obs,
                delta_poses={"right": (bad_dp, np.array([0, 0, 0, 1]))},  # type: ignore[arg-type]
            )
            assert not r.accepted

        r_zq = ex.validate_and_step(obs, delta_poses={"right": (np.zeros(3), np.zeros(4))})
        assert not r_zq.accepted

        rest_obs = _make_obs(clk, right_pos=np.array([0.0215, -0.1776, 0.7647]))
        r_rest = ex.validate_and_step(
            rest_obs,
            delta_poses={"right": (np.zeros(3), np.array([0, 0, 0, 1]))},
        )
        assert not r_rest.accepted
        assert "outside workspace" in (r_rest.rejection_reason or "")

        b.set_stale_age(5.0)
        for _ in range(3):
            with pytest.raises(ValueError):
                ex.read_observation()
        assert ex.is_estopped is True

    # 校验指尖桌面净空与双臂最小防碰撞间距
    T_re_l = get_autolife_T_robot_from_e_star("left")
    T_re_r = get_autolife_T_robot_from_e_star("right")
    adp20 = CanonicalEStar20DAdapter(
        T_left_robot_from_e_star=T_re_l,
        T_right_robot_from_e_star=T_re_r,
    )
    cfg_tbl = SafetyConfig(
        mode=ExecutionMode.DRY_RUN,
        active_arms=("left", "right"),
        table_height_m=0.60,
        table_clearance_m=0.05,
        min_bimanual_tip_sep_m=0.05,
        install_signal_handlers=False,
    )
    with SafeMotionExecutor(
        cfg_tbl,
        adapters={"canonical_e_star_20d": adp20},
        wall_ns_fn=clk.wall,
        monotonic_ns_fn=clk.mono,
    ) as ex_c:
        pitch_down = rotvec_to_quat_xyzw([0.0, math.radians(90.0), 0.0])
        obs_low = _make_obs(
            clk,
            left_pos=np.array([0.35, 0.25, 0.80]),
            right_pos=np.array([0.35, -0.25, 0.70]),
            right_quat_xyzw=pitch_down,
        )
        r_tbl = ex_c.validate_and_step(
            obs_low,
            delta_poses={
                "left": (np.zeros(3), np.array([0.0, 0.0, 0.0, 1.0])),
                "right": (np.zeros(3), np.array([0.0, 0.0, 0.0, 1.0])),
            },
        )
        assert not r_tbl.accepted
        assert "violates table_height_m" in (r_tbl.rejection_reason or "")

        obs_close = _make_obs(
            clk,
            left_pos=np.array([0.35, 0.015, 0.90]),
            right_pos=np.array([0.35, -0.015, 0.90]),
        )
        r_col = ex_c.validate_and_step(
            obs_close,
            delta_poses={
                "left": (np.zeros(3), np.array([0.0, 0.0, 0.0, 1.0])),
                "right": (np.zeros(3), np.array([0.0, 0.0, 0.0, 1.0])),
            },
        )
        assert not r_col.accepted
        assert "collision risk" in (r_col.rejection_reason or "")


@pytest.mark.parametrize("deg,dim,enabled", [(0.0, 3, False), (9.595, 7, False), (0.0, 3, True)])
def test_frozen_gripper_preserves_feedback_during_wrist_motion(deg, dim, enabled):
    g = DEFAULT_AUTOLIFE_GRIPPER_MAPPER.motor_deg_to_01(deg)
    obs = _make_obs(right_gripper_01=g)
    cfg = SafetyConfig(mode=ExecutionMode.CLOSED_LOOP_SAFE, active_arms=("right",),
                       base_test_allow_gripper_motion=enabled, install_signal_handlers=False)
    backend = MockRobotBackend(initial_obs=obs, read_only=False)
    action = np.zeros(dim)
    action[0] = 0.1
    with SafeMotionExecutor(cfg, backend=backend) as ex:
        res = ex.validate_and_step(ex.read_observation(), raw_action=action, action_semantics="base_uncalibrated_test")
        assert res.accepted and res.eef_published and res.right.target_pos[0] > obs.right_pos[0]
        assert not res.gripper_published and res.gripper_payload is None
        assert backend.published_gripper_commands == []
        assert ex.read_observation().right_gripper_01 == g


def test_pose_only_step_does_not_replace_previous_gripper_command_with_feedback():
    obs = _make_obs(right_gripper_01=0.5)
    cfg = SafetyConfig(mode=ExecutionMode.DRY_RUN, active_arms=("right",),
                       max_gripper_step_01=0.1, install_signal_handlers=False)
    pose = {"right": obs.get_arm_pose("right")}
    with SafeMotionExecutor.from_mock(cfg, initial_obs=obs) as ex:
        first = ex.validate_and_step(obs, target_poses=pose, target_grippers_01={"right": 0.6})
        assert first.accepted and first.right.target_gripper_01 == pytest.approx(0.6)
        hold = ex.validate_and_step(obs, target_poses=pose)
        assert hold.accepted and hold.gripper_payload is None
        reverse = ex.validate_and_step(obs, target_poses=pose, target_grippers_01={"right": 0.4})
        assert reverse.accepted and reverse.right.target_gripper_01 == pytest.approx(0.5)


def test_full_open_command_preserves_feedback_and_intersects_slew_limits():
    obs = _make_obs(right_gripper_01=1.0)
    cfg = SafetyConfig(mode=ExecutionMode.DRY_RUN, active_arms=("right",), install_signal_handlers=False)
    target = {"right": obs.get_arm_pose("right")}
    with SafeMotionExecutor(cfg, backend=MockRobotBackend(initial_obs=obs, read_only=True)) as ex:
        res = ex.validate_and_step(obs, target_poses=target, target_grippers_01={"right": 1.0})
        assert res.accepted and res.right.gripper_step_clamped
        assert res.gripper_payload == {"right_gripper_target_joints_position": [10.0]}
        assert res.right.target_gripper_deg == 10.0
        assert res.right.target_gripper_01 == pytest.approx(87.5 / 90)
        assert obs.right_gripper_01 == 1.0

    narrow = SafetyConfig(mode=ExecutionMode.DRY_RUN, active_arms=("right",), max_gripper_step_01=0.01,
                          install_signal_handlers=False)
    with SafeMotionExecutor(narrow, backend=MockRobotBackend(initial_obs=obs, read_only=True)) as ex:
        res = ex.validate_and_step(obs, target_poses=target, target_grippers_01={"right": 1.0})
        assert not res.accepted and res.gripper_payload is None
        assert "Empty feasible gripper interval" in res.rejection_reason


def test_workspace_proportional_and_p2_01_dual_clamp_under_tracking_lag() -> None:
    clk = _FakeClock()
    cfg = SafetyConfig(
        mode=ExecutionMode.CLOSED_LOOP_SAFE,
        active_arms=("right",),
        max_step_m=0.015,
        max_rot_deg=5.0,
        command_timeout_s=2.0,
        install_signal_handlers=False,
    )
    init = _make_obs(clk, left_pos=np.array([0.0327, 0.2598, 0.7720]))
    b = MockRobotBackend(
        initial_obs=init,
        read_only=False,
        tracking_alpha=0.2,
        inject_feedback_quat_flip=True,
        wall_ns_fn=clk.wall,
        monotonic_ns_fn=clk.mono,
    )
    with SafeMotionExecutor(
        cfg,
        backend=b,
        wall_ns_fn=clk.wall,
        monotonic_ns_fn=clk.mono,
        sleep_fn=clk.sleep,
    ) as ex:
        anc = ex.read_observation()
        chunk = np.zeros((20, 7), dtype=np.float64)
        chunk[:10, 0] = 0.20
        chunk[:10, 5] = math.radians(40.0)
        chunk[10:, 0] = -0.20
        chunk[10:, 5] = -math.radians(40.0)
        chunk[:, 6] = 0.2
        rep = ex.execute_chunk(ActionChunkInput(1, anc, chunk, "delta_eef_7d"), k_exec=20, hz=10.0)
        assert not rep.aborted
        assert rep.published_steps == 20
        assert rep.clamped_steps == 20

        ws_min, ws_max = np.asarray(cfg.ws_min_m), np.asarray(cfg.ws_max_m)
        cmds = b.published_eef_commands
        assert len(cmds) == 20
        for i, cmd in enumerate(cmds):
            assert set(cmd.keys()) == set(REQUIRED_EEF_COMMAND_KEYS)
            rp = np.asarray(cmd["pos_right_in_robot"])
            rq = np.asarray(cmd["quat_right_in_robot"])
            lp = np.asarray(cmd["pos_left_in_robot"])
            assert np.all(rp >= ws_min - 1e-11) and np.all(rp <= ws_max + 1e-11)
            assert np.linalg.norm(lp - init.left_pos) < 1e-12
            if i > 0:
                prev_p = np.asarray(cmds[i - 1]["pos_right_in_robot"])
                prev_q = np.asarray(cmds[i - 1]["quat_right_in_robot"])
                assert float(np.linalg.norm(rp - prev_p)) <= cfg.max_step_m + 1e-9
                assert quat_geodesic_angle_deg(prev_q, rq) <= cfg.max_rot_deg + 1e-6
                assert float(np.dot(prev_q, rq)) >= 0.0


def test_inactive_arm_drift_triggers_estop_and_payload_validation() -> None:
    clk = _FakeClock()
    cfg = SafetyConfig(
        mode=ExecutionMode.CLOSED_LOOP_SAFE,
        active_arms=("right",),
        install_signal_handlers=False,
    )
    init = _make_obs(clk)
    b = MockRobotBackend(
        initial_obs=init,
        read_only=False,
        wall_ns_fn=clk.wall,
        monotonic_ns_fn=clk.mono,
    )
    with SafeMotionExecutor(cfg, backend=b, wall_ns_fn=clk.wall, monotonic_ns_fn=clk.mono) as ex:
        ex.read_observation()
        clk.advance(0.1)
        drifted = init.copy()
        drifted.left_pos = init.left_pos + np.array([0.03, 0.0, 0.0])
        b.set_state(drifted)
        with pytest.raises(RuntimeError, match="Inactive 'left' arm drifted"):
            ex.read_observation()
        assert ex.is_estopped is True

    with pytest.raises(ValueError):
        validate_eef_command_payload(
            {"pos_right_in_robot": [0.3, -0.2, 0.8], "quat_right_in_robot": [0, 0, 0, 1]}
        )
    with pytest.raises(ValueError):
        validate_gripper_command_payload({"right_gripper_target_joints_position": [400.0]})
    with pytest.raises(ValueError):
        validate_gripper_command_payload({"unknown_key": [100.0]})
    with pytest.raises(ValueError, match="communication_lost=True"):
        parse_joints_status_payload(
            {
                "left_gripper_state": {"position": [90.0], "communication_lost": True},
                "right_gripper_state": {"position": [90.0]},
            }
        )


# ---------------------------------------------------------------------------
# 4. E-Stop 状态机、无锁信号处理、看门狗、部分发布与并发代次安全
# ---------------------------------------------------------------------------


def test_estop_latch_signal_watchdog_partial_publish_and_epoch_safety() -> None:
    clk = _FakeClock()
    cfg = SafetyConfig(
        mode=ExecutionMode.CLOSED_LOOP_SAFE,
        command_timeout_s=0.3,
        install_signal_handlers=False,
    )
    b = MockRobotBackend(
        initial_obs=_make_obs(clk),
        read_only=False,
        wall_ns_fn=clk.wall,
        monotonic_ns_fn=clk.mono,
    )
    with SafeMotionExecutor(
        cfg,
        backend=b,
        wall_ns_fn=clk.wall,
        monotonic_ns_fn=clk.mono,
        sleep_fn=clk.sleep,
    ) as ex:
        assert isinstance(ex.guard, ReadOnlyGuardView)
        assert isinstance(ex.backend, ReadOnlyBackendView)

        ex.request_estop_from_signal("SIGTERM test")
        assert ex.is_estopped is True
        assert "SIGTERM" in (ex.estop_reason or "")

        with pytest.raises(ValueError):
            ex.reset_estop(operator_ack="BAD_TOKEN")
        assert ex.is_estopped is True
        ex.reset_estop(operator_ack=ESTOP_MANUAL_RESET_ACK, reason="operator_ok")
        assert ex.is_estopped is False

        o0 = ex.read_observation()
        r0 = ex.validate_and_step(
            o0,
            delta_poses={"right": (np.array([0.005, 0, 0]), np.array([0, 0, 0, 1]))},
        )
        assert r0.accepted and r0.published
        clk.advance(0.5)
        r_wd = ex.validate_and_step(
            o0,
            delta_poses={"right": (np.array([0.005, 0, 0]), np.array([0, 0, 0, 1]))},
        )
        assert not r_wd.accepted and r_wd.estop_triggered
        assert ex.is_estopped is True

        ex.reset_estop(operator_ack=ESTOP_MANUAL_RESET_ACK, reason="watchdog_reset")
        clk.advance(0.05)
        o1 = ex.read_observation()
        b.inject_publish_error(gripper_exc=RuntimeError("gripper bus down"))
        r_part = ex.validate_and_step(
            o1,
            delta_poses={"right": (np.array([0.005, 0, 0]), np.array([0, 0, 0, 1]))},
            target_grippers_01={"right": 0.65},
        )
        assert not r_part.accepted
        assert r_part.eef_published is True
        assert r_part.gripper_published is False
        assert r_part.partial_publish is True
        assert r_part.estop_triggered is True
        assert ex.is_estopped is True

    orig_sigterm = signal.getsignal(signal.SIGTERM)
    g1 = SafetyGuard(SafetyConfig(mode=ExecutionMode.DRY_RUN, install_signal_handlers=True))
    g2 = SafetyGuard(SafetyConfig(mode=ExecutionMode.DRY_RUN, install_signal_handlers=True))
    try:
        cur_handler = signal.getsignal(signal.SIGTERM)
        assert callable(cur_handler)
        cur_handler(signal.SIGTERM, None)
        assert g1.is_estopped and g2.is_estopped
    finally:
        g1.close()
        g2.close()
    assert signal.getsignal(signal.SIGTERM) is orig_sigterm


def test_concurrent_estop_and_reset_aborts_stale_chunk() -> None:
    cfg = SafetyConfig(
        mode=ExecutionMode.CLOSED_LOOP_SAFE,
        command_timeout_s=2.0,
        install_signal_handlers=False,
    )
    b = MockRobotBackend(read_only=False)
    with SafeMotionExecutor(cfg, backend=b) as ex:
        anc = ex.read_observation()
        chunk = np.zeros((20, 7), dtype=np.float64)
        chunk[:, 0] = 0.002
        chunk[:, 6] = 0.8

        rep_box: list[ChunkExecutionReport] = []

        def _worker() -> None:
            rep_box.append(
                ex.execute_chunk(ActionChunkInput(1, anc, chunk, "delta_eef_7d"), k_exec=20, hz=20.0)
            )

        t = threading.Thread(target=_worker)
        t.start()
        time.sleep(0.08)
        ex.trigger_estop("operator_pause")
        ex.reset_estop(operator_ack=ESTOP_MANUAL_RESET_ACK, reason="cleared")
        t.join(timeout=3.0)
        assert not t.is_alive()
        assert len(rep_box) == 1
        assert rep_box[0].aborted is True
        assert rep_box[0].published_steps < 20


# ---------------------------------------------------------------------------
# 5. 三道实测物理运动熔断（超速 / 7 轴甩肘 / 闭环堵转）及复位清零
# ---------------------------------------------------------------------------


def test_fuse_1_overspeed_deadzone_min_dt_and_reversal() -> None:
    clk = _FakeClock()
    cfg = SafetyConfig(
        mode=ExecutionMode.CLOSED_LOOP_SAFE,
        active_arms=("right",),
        min_vel_dt_s=0.02,
        vel_pos_deadzone_m=0.004,
        vel_rot_deadzone_deg=1.0,
        max_measured_eef_vel_mps=0.40,
        max_measured_eef_rot_vel_dps=90.0,
        install_signal_handlers=False,
    )
    init = _make_obs(clk)
    b = MockRobotBackend(
        initial_obs=init,
        read_only=False,
        wall_ns_fn=clk.wall,
        monotonic_ns_fn=clk.mono,
    )
    with SafeMotionExecutor(cfg, backend=b, wall_ns_fn=clk.wall, monotonic_ns_fn=clk.mono) as ex:
        ex.read_observation()
        for k in range(5):
            clk.advance(0.002)
            jitter = init.copy()
            jitter.right_pos = init.right_pos + np.array([0.003 if k % 2 == 0 else 0.0, 0.0, 0.0])
            b.set_state(jitter)
            ex.read_observation()
        assert not ex.is_estopped

        cur = init.copy()
        for _ in range(5):
            clk.advance(0.05)
            cur = cur.copy()
            cur.right_pos = cur.right_pos + np.array([0.005, 0.0, 0.0])
            b.set_state(cur)
            ex.read_observation()
        assert not ex.is_estopped

        clk.advance(0.05)
        fast = cur.copy()
        fast.right_pos = cur.right_pos + np.array([0.030, 0.0, 0.0])
        b.set_state(fast)
        with pytest.raises(RuntimeError, match="Overspeed E-Stop"):
            ex.read_observation()
        assert ex.is_estopped is True

        ex.reset_estop(operator_ack=ESTOP_MANUAL_RESET_ACK, reason="clear_linear")
        b.set_state(init)
        ex.read_observation()
        assert not ex.is_estopped

        tripped = False
        for dx in (-0.010, 0.0, 0.010):
            clk.advance(0.005)
            osc = init.copy()
            osc.right_pos = init.right_pos + np.array([dx, 0.0, 0.0])
            b.set_state(osc)
            try:
                ex.read_observation()
            except RuntimeError:
                tripped = ex.is_estopped
                break
        assert tripped is True

        ex.reset_estop(operator_ack=ESTOP_MANUAL_RESET_ACK, reason="clear_osc")
        b.set_state(init)
        ex.read_observation()
        clk.advance(0.05)
        rot_fast = init.copy()
        rot_fast.right_quat_xyzw = quat_mul_xyzw(
            rotvec_to_quat_xyzw([0, 0, math.radians(10.0)]),
            init.right_quat_xyzw,
        )
        b.set_state(rot_fast)
        with pytest.raises(RuntimeError, match="Overspeed E-Stop"):
            ex.read_observation()
        assert ex.is_estopped is True


def test_fuse_2_joint_whip_step_velocity_and_missing_joints() -> None:
    clk = _FakeClock()
    cfg = SafetyConfig(
        mode=ExecutionMode.CLOSED_LOOP_SAFE,
        active_arms=("right",),
        max_measured_joint_step_deg=15.0,
        max_measured_joint_vel_dps=90.0,
        joint_deadzone_deg=1.0,
        install_signal_handlers=False,
    )
    init = _make_obs(clk)
    b = MockRobotBackend(
        initial_obs=init,
        read_only=False,
        wall_ns_fn=clk.wall,
        monotonic_ns_fn=clk.mono,
    )
    with SafeMotionExecutor(cfg, backend=b, wall_ns_fn=clk.wall, monotonic_ns_fn=clk.mono) as ex:
        ex.read_observation()
        clk.advance(0.10)
        ok_j = init.copy()
        ok_j.right_arm_deg = np.array([0.0, 3.0, 0.0, 0.0, 0.0, 0.0, 0.0])
        b.set_state(ok_j)
        ex.read_observation()
        assert not ex.is_estopped

        clk.advance(0.50)
        whip_step = ok_j.copy()
        whip_step.right_arm_deg = np.array([0.0, 3.0, 18.0, 0.0, 0.0, 0.0, 0.0])
        b.set_state(whip_step)
        with pytest.raises(RuntimeError, match="Joint Whip E-Stop"):
            ex.read_observation()
        assert ex.is_estopped is True

        ex.reset_estop(operator_ack=ESTOP_MANUAL_RESET_ACK, reason="clear_whip")
        b.set_state(init)
        ex.read_observation()
        clk.advance(0.05)
        whip_vel = init.copy()
        whip_vel.right_arm_deg = np.array([0.0, 0.0, 8.0, 0.0, 0.0, 0.0, 0.0])
        b.set_state(whip_vel)
        with pytest.raises(RuntimeError, match="Joint Whip E-Stop"):
            ex.read_observation()
        assert ex.is_estopped is True

        ex.reset_estop(operator_ack=ESTOP_MANUAL_RESET_ACK, reason="clear_vel")
        no_j = init.copy()
        no_j.right_arm_deg = None
        b.set_state(no_j)
        with pytest.raises(ObservationReadError, match="Missing 7-DOF joints"):
            ex.read_observation()


def test_fuse_3_tracking_stall_converging_vs_blocked_and_reset() -> None:
    clk = _FakeClock()
    cfg = SafetyConfig(
        mode=ExecutionMode.CLOSED_LOOP_SAFE,
        active_arms=("right",),
        command_timeout_s=2.0,
        max_consecutive_tracking_stall=3,
        install_signal_handlers=False,
    )
    init = _make_obs(clk)
    b = MockRobotBackend(
        initial_obs=init,
        read_only=False,
        tracking_alpha=0.5,
        wall_ns_fn=clk.wall,
        monotonic_ns_fn=clk.mono,
    )
    with SafeMotionExecutor(
        cfg,
        backend=b,
        wall_ns_fn=clk.wall,
        monotonic_ns_fn=clk.mono,
        sleep_fn=clk.sleep,
    ) as ex:
        for _ in range(6):
            obs = ex.read_observation()
            clk.advance(0.10)
            r = ex.validate_and_step(
                obs,
                target_poses={"right": (init.right_pos + np.array([0.015, 0, 0]), init.right_quat_xyzw)},
            )
            assert r.accepted and r.published
        assert not ex.is_estopped

        b.set_state(init)
        tripped = False
        for k in range(6):
            obs = ex.read_observation()
            clk.advance(0.10)
            r = ex.validate_and_step(
                obs,
                delta_poses={"right": (np.array([0.010, 0.0, 0.0]), np.array([0, 0, 0, 1]))},
            )
            stuck = init.copy()
            stuck.right_pos = init.right_pos + np.array([0.0004 if k % 2 == 0 else 0.0, 0.0, 0.0])
            b.set_state(stuck)
            if not r.accepted and ex.is_estopped:
                tripped = "Tracking Stall E-Stop" in (ex.estop_reason or "")
                break
        assert tripped is True

        ex.reset_estop(operator_ack=ESTOP_MANUAL_RESET_ACK, reason="stall_cleared")
        assert ex.guard.tracking_stall_counts["right"] == 0


# ---------------------------------------------------------------------------
# 6. 三级执行门禁（DRY_RUN / STEP_CONFIRM / CLOSED_LOOP_SAFE）
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("mode", [ExecutionMode.STEP_CONFIRM, ExecutionMode.CLOSED_LOOP_SAFE])
def test_chunk_rejects_10mm_anchor_drift_before_confirmation_or_publish(mode):
    cfg = SafetyConfig(
        mode=mode, active_arms=("right",), max_step_m=0.008, max_test_scale_m=0.008,
        install_signal_handlers=False,
    )
    anchor = _make_obs()
    moved = anchor.copy()
    moved.right_pos[0] += 0.010
    chunk = ActionChunkInput(1, anchor, np.zeros((1, 32)), test_scale_m=0.008)
    with SafeMotionExecutor.from_mock(cfg, initial_obs=moved) as ex:
        report = ex.execute_chunk(chunk, k_exec=1, hz=20.0, confirm_fn=lambda _: pytest.fail("unexpected prompt"))
        assert report.aborted and report.published_steps == 0
        assert "drifted from anchor_obs before step 0" in report.abort_reason
        assert not ex.backend.published_eef_commands and not ex.backend.published_gripper_commands


def test_dry_run_step_confirm_drift_rejection_and_closed_loop_pacing() -> None:
    clk = _FakeClock()

    cfg_dry = SafetyConfig(mode=ExecutionMode.DRY_RUN, install_signal_handlers=False)
    b_dry = MockRobotBackend(
        initial_obs=_make_obs(clk),
        read_only=True,
        wall_ns_fn=clk.wall,
        monotonic_ns_fn=clk.mono,
    )
    with SafeMotionExecutor(cfg_dry, backend=b_dry, wall_ns_fn=clk.wall, monotonic_ns_fn=clk.mono) as ex:
        rep = ex.execute_chunk(
            ActionChunkInput(
                1,
                _make_obs(clk),
                np.zeros((10, 32), dtype=np.float32),
                "base_uncalibrated_test",
            ),
            k_exec=10,
            hz=10.0,
        )
        assert not rep.aborted and rep.executed_steps == 10 and rep.published_steps == 0
        assert len(b_dry.published_eef_commands) == 0
        with pytest.raises(PermissionError):
            b_dry.publish_eef_pose(
                {
                    "pos_left_in_robot": [0.3, 0.2, 0.8],
                    "quat_left_in_robot": [0, 0, 0, 1],
                    "pos_right_in_robot": [0.3, -0.2, 0.8],
                    "quat_right_in_robot": [0, 0, 0, 1],
                }
            )

    cfg_sc = SafetyConfig(mode=ExecutionMode.STEP_CONFIRM, install_signal_handlers=False)
    init = _make_obs(clk)
    b_sc = MockRobotBackend(
        initial_obs=init,
        read_only=False,
        wall_ns_fn=clk.wall,
        monotonic_ns_fn=clk.mono,
    )
    with SafeMotionExecutor(cfg_sc, backend=b_sc, wall_ns_fn=clk.wall, monotonic_ns_fn=clk.mono) as ex:
        r_decl = ex.validate_and_step(
            init,
            delta_poses={"right": (np.array([0.005, 0, 0]), np.array([0, 0, 0, 1]))},
            confirm_fn=lambda _: False,
        )
        assert not r_decl.accepted and not ex.is_estopped and len(b_sc.published_eef_commands) == 0

        def _drift_during_confirm(_prompt: str) -> bool:
            clk.advance(0.1)
            moved = init.copy()
            moved.right_pos = init.right_pos + np.array([0.010, 0.0, 0.0])
            b_sc.set_state(moved)
            return True

        r_drift = ex.validate_and_step(
            init,
            delta_poses={"right": (np.array([0.005, 0, 0]), np.array([0, 0, 0, 1]))},
            confirm_fn=_drift_during_confirm,
        )
        assert not r_drift.accepted and "drifted during STEP_CONFIRM" in (r_drift.rejection_reason or "")
        assert len(b_sc.published_eef_commands) == 0

        b_sc.set_state(init)
        clk.advance(0.1)
        r_ok = ex.validate_and_step(
            init,
            delta_poses={"right": (np.array([0.005, 0, 0]), np.array([0, 0, 0, 1]))},
            confirm_fn=lambda p: "STEP_CONFIRM" in p,
        )
        assert r_ok.accepted and r_ok.published and len(b_sc.published_eef_commands) == 1

        clk.advance(0.1)
        r_bad = ex.validate_and_step(
            init,
            delta_poses={"right": (np.zeros(3), np.array([0, 0, 0, 1]))},
            confirm_fn=lambda _: "yes",  # type: ignore[arg-type,return-value]
        )
        assert not r_bad.accepted and ex.is_estopped

    cfg_cl = SafetyConfig(
        mode=ExecutionMode.CLOSED_LOOP_SAFE,
        command_timeout_s=1.0,
        install_signal_handlers=False,
    )
    b_cl = MockRobotBackend(
        initial_obs=_make_obs(clk),
        read_only=False,
        wall_ns_fn=clk.wall,
        monotonic_ns_fn=clk.mono,
    )
    with SafeMotionExecutor(
        cfg_cl,
        backend=b_cl,
        wall_ns_fn=clk.wall,
        monotonic_ns_fn=clk.mono,
        sleep_fn=clk.sleep,
    ) as ex:
        t0 = clk.mono()
        anc = ex.read_observation()
        c1 = ActionChunkInput(1, anc, np.zeros((3, 32), dtype=np.float32), "base_uncalibrated_test")
        c2 = ActionChunkInput(2, anc, np.zeros((3, 32), dtype=np.float64), "base_uncalibrated_test")
        assert not ex.execute_chunk(c1, k_exec=3, hz=20.0).aborted
        assert not ex.execute_chunk(c2, k_exec=3, hz=20.0).aborted
        assert (clk.mono() - t0) / 1e9 >= 0.249
        with pytest.raises(ValueError):
            ex.execute_chunk(c1, k_exec=1, hz=HARD_MAX_HZ + 1.0)
        with pytest.raises(ValueError):
            ex.execute_chunk(c1, k_exec=1, hz=HARD_MIN_HZ / 2.0)


# ---------------------------------------------------------------------------
# 7. 三种 ActionAdapter（base_uncalibrated_test / delta_eef_7d / canonical_e_star_20d）
# ---------------------------------------------------------------------------


def test_base_uncalibrated_session_bubble_and_tight_rot_compat() -> None:
    clk = _FakeClock()
    cfg = SafetyConfig(mode=ExecutionMode.DRY_RUN, max_rot_deg=0.5, install_signal_handlers=False)
    with SafeMotionExecutor(cfg, wall_ns_fn=clk.wall, monotonic_ns_fn=clk.mono) as ex:
        anc = _make_obs(clk)
        p0, g0 = anc.right_pos.copy(), anc.right_gripper_01
        extreme = np.full((10, 32), 1e4, dtype=np.float64)
        for seq in range(3):
            rep = ex.execute_chunk(
                ActionChunkInput(seq, anc, extreme, "base_uncalibrated_test", test_scale_m=0.01),
                k_exec=10,
                hz=10.0,
            )
            assert not rep.aborted and rep.executed_steps == 10
            for r in rep.step_results:
                assert r.right is not None
                assert float(np.linalg.norm(r.right.target_pos - p0)) <= 0.01 + 1e-9
                assert abs(r.right.target_gripper_01 - g0) < 1e-12
            anc = anc.copy()
            anc.right_pos = rep.step_results[-1].right.target_pos.copy()  # type: ignore[union-attr]


def test_delta_eef_7d_and_canonical_e_star_coupled_fingertip_scaling() -> None:
    clk = _FakeClock()

    adp7 = DeltaEef7DAdapter(frame="eef", gripper_range="neg1_1", invert_gripper=True)
    obs = _make_obs(clk)
    cfg = SafetyConfig(mode=ExecutionMode.DRY_RUN, install_signal_handlers=False)
    des = adp7.decode_step(
        np.array([0.01, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]),
        anchor_obs=obs,
        current_obs=obs,
        active_arms=("right",),
        config=cfg,
    )
    assert des["right"][2] == pytest.approx(0.0)

    uncal = CanonicalEStar20DAdapter()
    with pytest.raises(NotImplementedError):
        uncal.validate_action_schema(20, active_arms=("right",), config=cfg)

    T_re = np.eye(4, dtype=np.float64)
    T_re[:3, 3] = np.array([0.0, 0.0, 0.16])
    adp20 = CanonicalEStar20DAdapter(T_right_robot_from_e_star=T_re, couple_step_limits=True)

    # 检验直接复用 opening_m_to_01(..., clip=True)：0.072m -> 0.8，Pika 全开 0.0967m -> 1.0 饱和
    id_act = np.zeros(20, dtype=np.float64)
    id_act[13], id_act[17] = 1.0, 1.0
    id_act[19] = 0.072
    assert adp20.decode_step(id_act, anchor_obs=obs, current_obs=obs, active_arms=("right",), config=cfg)[
        "right"
    ][2] == pytest.approx(0.8)
    id_act[19] = 0.0967
    assert adp20.decode_step(id_act, anchor_obs=obs, current_obs=obs, active_arms=("right",), config=cfg)[
        "right"
    ][2] == pytest.approx(1.0)

    cfg_cl = SafetyConfig(
        mode=ExecutionMode.CLOSED_LOOP_SAFE,
        command_timeout_s=2.0,
        install_signal_handlers=False,
    )
    b = MockRobotBackend(
        initial_obs=_make_obs(clk),
        read_only=False,
        tracking_alpha=0.2,
        wall_ns_fn=clk.wall,
        monotonic_ns_fn=clk.mono,
    )
    with SafeMotionExecutor(
        cfg_cl,
        backend=b,
        adapters={"canonical_e_star_20d": adp20},
        wall_ns_fn=clk.wall,
        monotonic_ns_fn=clk.mono,
        sleep_fn=clk.sleep,
    ) as ex:
        anc = ex.read_observation()
        tip0 = adp20.compute_fingertip_pos("right", anc.right_pos, anc.right_quat_xyzw)
        R45 = quat_xyzw_to_rotmat(rotvec_to_quat_xyzw([math.radians(45.0), 0.0, 0.0]))
        act = np.zeros((10, 20), dtype=np.float64)
        act[:, 13:19] = np.concatenate([R45[:, 0], R45[:, 1]])
        act[:, 19] = 0.072
        rep = ex.execute_chunk(
            ActionChunkInput(1, anc, act, "canonical_e_star_20d"),
            k_exec=10,
            hz=10.0,
        )
        assert not rep.aborted and rep.published_steps == 10 and rep.clamped_steps >= 1
        for cmd in b.published_eef_commands:
            tip_k = adp20.compute_fingertip_pos(
                "right",
                np.asarray(cmd["pos_right_in_robot"]),
                np.asarray(cmd["quat_right_in_robot"]),
            )
            assert float(np.linalg.norm(tip_k - tip0)) < 1e-9

    class _MutatingAdapter(ActionAdapter):
        semantics = "delta_eef_7d"  # type: ignore[assignment]

        def decode_step(
            self,
            raw_action: np.ndarray,
            *,
            anchor_obs: RobotObservation,
            current_obs: RobotObservation,
            **_: Any,
        ) -> Any:
            _ = (raw_action, anchor_obs)
            current_obs.right_pos[0] = 999.0
            return {"right": (current_obs.right_pos, current_obs.right_quat_xyzw, 0.5)}

    with SafeMotionExecutor(
        cfg,
        adapters={"delta_eef_7d": _MutatingAdapter()},
        wall_ns_fn=clk.wall,
        monotonic_ns_fn=clk.mono,
    ) as ex:
        r_mut = ex.validate_and_step(
            _make_obs(clk),
            raw_action=np.zeros(7),
            action_semantics="delta_eef_7d",
        )
        assert not r_mut.accepted and "read-only" in (r_mut.rejection_reason or "")


# ---------------------------------------------------------------------------
# 8. AutoLife 310 实机快照、伪造 rclpy 桥接与离线 CLI 端到端验收
# ---------------------------------------------------------------------------


def test_autolife_310_real_snapshots_and_dual_eef_formats() -> None:
    assert SNAPSHOT_EEF.exists() and SNAPSHOT_JOINTS.exists()
    eef_raw = json.loads(SNAPSHOT_EEF.read_text(encoding="utf-8"))
    jnt_raw = json.loads(SNAPSHOT_JOINTS.read_text(encoding="utf-8"))
    obs = combine_feedback_to_observation(eef_raw, jnt_raw, recv_monotonic_ns=time.monotonic_ns())
    assert obs.neck_deg is not None
    assert np.allclose(obs.neck_deg, jnt_raw["neck_joint_state"]["position"], atol=1e-9)
    assert obs.left_arm_deg is not None and np.allclose(
        obs.left_arm_deg, jnt_raw["left_arm_joint_state"]["position"], atol=1e-9
    )
    assert obs.right_arm_deg is not None and np.allclose(
        obs.right_arm_deg, jnt_raw["right_arm_joint_state"]["position"], atol=1e-9
    )
    assert obs.leg_waist_deg is not None and np.allclose(
        obs.leg_waist_deg, jnt_raw["leg_waist_joint_state"]["position"], atol=1e-9
    )
    assert obs.right_gripper_01 == pytest.approx(
        DEFAULT_AUTOLIFE_GRIPPER_MAPPER.motor_deg_to_01(jnt_raw["right_gripper_state"]["position"][0]),
        abs=1e-12,
    )
    assert 0.0 <= obs.left_gripper_01 <= 1.0 and 0.0 <= obs.right_gripper_01 <= 1.0

    flat = {
        "pos_left_in_robot": eef_raw["left_eef_pose"]["position"],
        "quat_left_in_robot": eef_raw["left_eef_pose"]["rotation"],
        "pos_right_in_robot": eef_raw["right_eef_pose"]["position"],
        "quat_right_in_robot": eef_raw["right_eef_pose"]["rotation"],
        "timestamp": eef_raw["timestamp"],
    }
    p_flat = parse_eef_pose_payload(flat)
    assert np.allclose(p_flat["right_pos"], obs.right_pos)
    assert resolve_node_id(None, env={"ROBOT_ID": "310", "ROS_DOMAIN_ID": "0"}) == DEFAULT_NODE_ID
    topics = build_topic_names("0_310")
    assert topics["eef_move"] == "/topic_arm_move_eef_pose_in_robot_frame_0_310"
    assert topics["gripper_target"] == "/topic_arm_gripper_target_joints_position_0_310"


def test_fake_ros2_bridge_dry_run_isolation_and_writable_sync(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    subs: dict[str, Any] = {}
    pubs: dict[str, list[str]] = {}

    class _FakeString:
        def __init__(self) -> None:
            self.data = ""

    class _FakePub:
        def __init__(self, topic: str) -> None:
            self._t = topic
            pubs[topic] = []

        def publish(self, msg: Any) -> None:
            pubs[self._t].append(msg.data)

    class _FakeNode:
        def create_subscription(self, _cls: Any, topic: str, cb: Any, _qos: int) -> None:
            subs[topic] = cb

        def create_publisher(self, _cls: Any, topic: str, _qos: int) -> _FakePub:
            return _FakePub(topic)

        def destroy_node(self) -> None:
            return

    class _FakeCtx:
        def init(self) -> None:
            return

        def shutdown(self) -> None:
            return

    class _FakeExec:
        def __init__(self, *, context: Any = None) -> None:
            _ = context

        def add_node(self, _node: Any) -> None:
            return

        def remove_node(self, _node: Any) -> None:
            return

        def spin_once(self, *, timeout_sec: float = 0.0) -> None:
            _ = timeout_sec

        def shutdown(self) -> None:
            return

    fake_rclpy = types.ModuleType("rclpy")
    fake_rclpy.Context = _FakeCtx  # type: ignore[attr-defined]
    fake_rclpy.executors = types.SimpleNamespace(SingleThreadedExecutor=_FakeExec)  # type: ignore[attr-defined]
    fake_rclpy.create_node = lambda _name, context=None: _FakeNode()  # type: ignore[attr-defined]
    fake_std_msgs = types.ModuleType("std_msgs")
    fake_std_msgs_msg = types.ModuleType("std_msgs.msg")
    fake_std_msgs_msg.String = _FakeString  # type: ignore[attr-defined]
    fake_std_msgs.msg = fake_std_msgs_msg  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "rclpy", fake_rclpy)
    monkeypatch.setitem(sys.modules, "std_msgs", fake_std_msgs)
    monkeypatch.setitem(sys.modules, "std_msgs.msg", fake_std_msgs_msg)

    rb_dry = Ros2RobotBackend(node_id="0_310", allow_publish=False, auto_connect=True)
    try:
        assert rb_dry.has_publishers is False and len(pubs) == 0
        with pytest.raises(PermissionError):
            rb_dry.publish_eef_pose(
                {
                    "pos_left_in_robot": [0.3, 0.2, 0.8],
                    "quat_left_in_robot": [0, 0, 0, 1],
                    "pos_right_in_robot": [0.3, -0.2, 0.8],
                    "quat_right_in_robot": [0, 0, 0, 1],
                }
            )
    finally:
        rb_dry.close()

    rb_w = Ros2RobotBackend(
        node_id="0_310",
        allow_publish=True,
        max_sync_skew_s=0.1,
        obs_max_age_s=1.0,
        auto_connect=True,
    )
    try:
        assert rb_w.has_publishers is True
        assert set(pubs.keys()) == {
            "/topic_arm_move_eef_pose_in_robot_frame_0_310",
            "/topic_arm_gripper_target_joints_position_0_310",
        }
        now_s = time.time()
        m_eef, m_jnt = _FakeString(), _FakeString()
        m_eef.data = json.dumps(
            {
                "timestamp": now_s,
                "left_eef_pose": {"position": [0.32, 0.25, 0.85], "rotation": [0, 0, 0, 1]},
                "right_eef_pose": {"position": [0.32, -0.25, 0.85], "rotation": [0, 0, 0, 1]},
            }
        )
        m_jnt.data = json.dumps(
            {
                "timestamp": now_s - 0.5,
                "left_gripper_state": {"position": [100.0]},
                "right_gripper_state": {"position": [100.0]},
                "left_arm_joint_state": {"position": [0.0] * 7},
                "right_arm_joint_state": {"position": [0.0] * 7},
            }
        )
        subs[rb_w.topics["eef_current"]](m_eef)
        subs[rb_w.topics["joints_status"]](m_jnt)
        with pytest.raises(ObservationReadError, match="sync skew"):
            rb_w.read_observation(timeout_s=0.05)

        m_jnt.data = json.dumps(
            {
                "timestamp": now_s,
                "left_gripper_state": {"position": [150.0]},
                "right_gripper_state": {"position": [150.0]},
                "left_arm_joint_state": {"position": [0.0] * 7},
                "right_arm_joint_state": {"position": [0.0] * 7},
                "neck_joint_state": {"position": [0.0, -46.763, 0.0]},
            }
        )
        subs[rb_w.topics["joints_status"]](m_jnt)
        # 两个回调已各自校验过有效载荷，读取配对快照不应再次解析。
        from robot_safety import ros2_parsers
        with monkeypatch.context() as patch:
            patch.setattr(ros2_parsers, "parse_eef_pose_payload", lambda *_: pytest.fail("reparsed EEF"))
            patch.setattr(ros2_parsers, "parse_joints_status_payload", lambda *a, **kw: pytest.fail("reparsed joints"))
            obs = rb_w.read_observation(timeout_s=0.05)
        assert obs.right_gripper_01 == pytest.approx(0.0525 / 0.0900, abs=1e-6)
        rb_w.publish_eef_pose(
            {
                "pos_left_in_robot": [0.32, 0.25, 0.85],
                "quat_left_in_robot": [0, 0, 0, 1],
                "pos_right_in_robot": [0.33, -0.25, 0.85],
                "quat_right_in_robot": [0, 0, 0, 1],
            }
        )
        rb_w.publish_gripper({"right_gripper_target_joints_position": [150.0]})
        assert len(pubs["/topic_arm_move_eef_pose_in_robot_frame_0_310"]) == 1
        assert len(pubs["/topic_arm_gripper_target_joints_position_0_310"]) == 1
    finally:
        rb_w.close()


def test_dry_run_cli_offline_verification_both_arms() -> None:
    for arm in ("right", "left"):
        rep = dry_run_cli.run_offline_mock_verification(
            steps=15,
            active_arm=arm,
            eef_snapshot_path=SNAPSHOT_EEF,
            joints_snapshot_path=SNAPSHOT_JOINTS,
        )
        assert rep["overall_pass"] is True
        encoded = json.dumps(rep, allow_nan=False)
        assert len(encoded) > 100
