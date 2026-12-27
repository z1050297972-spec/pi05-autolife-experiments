#!/usr/bin/env python3
"""``robot_safety`` 可交互终端调试沙盒：四重安全围栏与三道物理熔断阈值检视、单步手腕/20D 指尖增量限幅试算、急停锁存复位演练与 7 项离线验收。"""

from __future__ import annotations

import argparse
import builtins
from dataclasses import dataclass
import json
import math
from pathlib import Path
import sys
import time
from typing import Callable, Literal, Sequence

import numpy as np

if __package__ in (None, ""):
    _root = next(
        (
            p
            for p in Path(__file__).resolve().parents
            if (p / "pyproject.toml").is_file() or (p / "config" / "virtual_camera.yaml").is_file()
        ),
        Path(__file__).resolve().parents[2],
    )
    for _sub in ("robot_ops", "policy", "embodiment", "core", ""):
        _cand = _root / _sub if _sub else _root
        if _cand.is_dir() and str(_cand) not in sys.path:
            sys.path.insert(0, str(_cand))

from embodiment_specs import ArmSide, get_autolife_T_robot_from_e_star
from policy_contract import EXPECTED_ACTION_SEMANTICS, pack_bimanual_action_20d
from robot_safety import (
    ActionAdapter,
    ActionSemantics,
    CanonicalEStar20DAdapter,
    ESTOP_MANUAL_RESET_ACK,
    ExecutionMode,
    FACTORY_EEF_WS_MAX_M,
    FACTORY_EEF_WS_MIN_M,
    MockRobotBackend,
    RobotObservation,
    SafeMotionExecutor,
    SafeStepResult,
    SafetyConfig,
    combine_feedback_to_observation,
    make_default_safe_observation,
)
from robot_safety.dry_run_cli import (
    DEFAULT_SNAPSHOT_EEF,
    DEFAULT_SNAPSHOT_JOINTS,
    run_offline_mock_verification,
)
from se3_math import as_finite_float, make_validated_se3, rotvec_to_quat_xyzw, rpy_to_rotmat

InputFn = Callable[[str], str]
OutputFn = Callable[[str], None]


@dataclass(frozen=True)
class SelfCheckItem:
    name: str
    status: Literal["PASS", "FAIL", "SKIP"]
    detail: str


def _parse_floats(raw: str, expected_len: int) -> list[float]:
    toks = [t for t in raw.replace(",", " ").split() if t]
    if len(toks) != expected_len:
        raise ValueError(f"需要输入 {expected_len} 个数值，实际收到 {len(toks)} 个。")
    return [as_finite_float(float(t), f"val[{i}]") for i, t in enumerate(toks)]


def _refresh_obs(obs: RobotObservation) -> RobotObservation:
    fresh = obs.copy()
    now_wall = time.time_ns()
    fresh.ts_ns = now_wall
    fresh.recv_monotonic_ns = time.monotonic_ns()
    fresh.source_eef_ts_s = now_wall / 1e9
    fresh.source_joints_ts_s = now_wall / 1e9
    if fresh.left_arm_deg is None:
        fresh.left_arm_deg = np.zeros(7, dtype=np.float64)
    if fresh.right_arm_deg is None:
        fresh.right_arm_deg = np.zeros(7, dtype=np.float64)
    return fresh


def format_banner(cfg: SafetyConfig, estopped: bool, estop_reason: str | None) -> str:
    estop_tag = f"LATCHED ({estop_reason})" if estopped else "CLEAR"
    return "\n".join(
        [
            "=" * 86,
            "  Robot Safety 四重安全围栏与三道运动熔断交互式沙盒 (工作站离线)",
            f"  执行模式 / 激活臂 : mode={cfg.mode.value} | active_arms={cfg.active_arms} | E-Stop={estop_tag}",
            f"  单步限幅阈值      : 平移 <= {cfg.max_step_m * 1000.0:.1f} mm | 旋转 <= {cfg.max_rot_deg:.1f}° | 夹爪步长 <= {cfg.max_gripper_step_01:.2f}",
            f"  安全工作空间 (m)  : min={list(cfg.ws_min_m)} .. max={list(cfg.ws_max_m)} (指尖间距 >= {cfg.min_bimanual_tip_sep_m * 1000.0:.0f} mm)",
            f"  三道实测物理熔断  : 线速 <= {cfg.max_measured_eef_vel_mps:.2f} m/s | 角速 <= {cfg.max_measured_eef_rot_vel_dps:.0f}°/s | 关节跳变 <= {cfg.max_measured_joint_step_deg:.1f}°",
            "=" * 86,
        ]
    )


def format_safety_config_detail(cfg: SafetyConfig) -> str:
    return "\n".join(
        [
            "\n[SafetyConfig 完整边界与熔断配置]",
            f"  原厂物理极限盒 (m): min={list(FACTORY_EEF_WS_MIN_M)} .. max={list(FACTORY_EEF_WS_MAX_M)}",
            f"  当前受控安全盒 (m): min={list(cfg.ws_min_m)} .. max={list(cfg.ws_max_m)}",
            f"  单步硬限幅        : max_step={cfg.max_step_m * 1000.0:.2f} mm, max_rot={cfg.max_rot_deg:.2f}°, max_grip_01={cfg.max_gripper_step_01:.3f}",
            f"  时效与同步门禁    : obs_max_age={cfg.obs_max_age_s:.2f}s, anchor_max_age={cfg.anchor_max_age_s:.2f}s, max_sync_skew={cfg.max_sync_skew_s:.3f}s",
            f"  反馈跳变与堵转    : rot_jump <= {cfg.max_feedback_rot_jump_deg:.1f}°, stall_steps={cfg.max_consecutive_tracking_stall}",
            f"  人工急停复位口令  : {ESTOP_MANUAL_RESET_ACK}",
        ]
    )


def format_step_result(res: SafeStepResult) -> str:
    lines = [
        f"\n  [校验结果] accepted={res.accepted} | published={res.published} | clamped={res.clamped} | estop={res.estop_triggered}",
    ]
    if res.rejection_reason:
        lines.append(f"  [拒绝原因] {res.rejection_reason}")
    for side_label, arm in (("left", res.left), ("right", res.right)):
        if arm is None:
            continue
        raw_mm = np.asarray(arm.raw_delta_pos, dtype=np.float64) * 1000.0
        clp_mm = np.asarray(arm.clamped_delta_pos, dtype=np.float64) * 1000.0
        t_pos = np.asarray(arm.target_pos, dtype=np.float64)
        flags = [
            tag
            for cond, tag in (
                (arm.pos_step_clamped, "POS_STEP"),
                (arm.rot_step_clamped, "ROT_STEP"),
                (arm.ws_clamped, "WS_BOX"),
                (arm.gripper_step_clamped, "GRIP_STEP"),
                (arm.quat_sign_flipped, "QUAT_FLIP_ALIGN"),
            )
            if cond
        ]
        flag_str = ",".join(flags) if flags else "NONE(直通)"
        lines.append(
            f"  [{side_label:5s} | active={arm.active}] "
            f"d_pos: [{raw_mm[0]:+.1f},{raw_mm[1]:+.1f},{raw_mm[2]:+.1f}] -> [{clp_mm[0]:+.1f},{clp_mm[1]:+.1f},{clp_mm[2]:+.1f}] mm | "
            f"d_rot: {arm.raw_rot_deg:.2f}° -> {arm.clamped_rot_deg:.2f}°"
        )
        lines.append(
            f"          target_pos=[{t_pos[0]:+.4f}, {t_pos[1]:+.4f}, {t_pos[2]:+.4f}] m | "
            f"grip={arm.target_gripper_01:.4f} ({arm.target_gripper_deg:.2f}°) | 触发围栏={flag_str}"
        )
    return "\n".join(lines)


def run_offline_self_checks() -> tuple[bool, list[SelfCheckItem]]:
    rep = run_offline_mock_verification(
        steps=24,
        active_arm="right",
        eef_snapshot_path=DEFAULT_SNAPSHOT_EEF,
        joints_snapshot_path=DEFAULT_SNAPSHOT_JOINTS,
    )
    label_map = {
        "trajectory_and_quat_continuity": "DRY_RUN 零发布 + 闭环四元数连续性 + 非激活臂零漂移锁死",
        "workspace_and_proportional_clamp": "工作空间盒钳制 + 等比例平移/SLERP 旋转单步限幅",
        "fail_closed_and_estop_latch": "NaN/零四元数 Fail-Closed 拒收 + E-Stop 锁存与人工口令复位",
        "gripper_4pt_calibration": "夹爪 4 点分段线性标定零误差往返",
        "base_uncalibrated_test_adapter": "未标定测试适配器会话安全气泡 + 夹爪默认冻结",
        "autolife_live_snapshot_parse": "AutoLife 310 实机 EEF/Joints 快照联合解析",
        "runtime_kinematic_fuses": "三道实测物理熔断 (超速 / 7轴甩肘 / 闭环堵转) 触发与复位",
    }
    items: list[SelfCheckItem] = []
    for key, info in rep["checks"].items():
        passed = bool(info.get("pass"))
        st_raw = info.get("status")
        status: Literal["PASS", "FAIL", "SKIP"] = "SKIP" if st_raw == "SKIPPED" else ("PASS" if passed else "FAIL")
        items.append(SelfCheckItem(label_map.get(key, key), status, json.dumps(info, ensure_ascii=False)))
    return bool(rep["overall_pass"]), items


def format_self_check_report(all_ok: bool, items: Sequence[SelfCheckItem]) -> str:
    verdict = "PASS" if all_ok else "FAIL"
    lines = [f"\n=== Robot Safety 离线 7 项安全门禁自检 [{verdict}] ==="]
    for it in items:
        lines.append(f"  [{it.status:4s}] {it.name}")
    return "\n".join(lines)


def _make_calibrated_adapters() -> dict[ActionSemantics, ActionAdapter]:
    return {
        EXPECTED_ACTION_SEMANTICS: CanonicalEStar20DAdapter(
            T_left_robot_from_e_star=get_autolife_T_robot_from_e_star("left"),
            T_right_robot_from_e_star=get_autolife_T_robot_from_e_star("right"),
        )
    }


def _advance_obs_on_accept(
    cur_obs: RobotObservation,
    active_arms: tuple[ArmSide, ...],
    res: SafeStepResult,
) -> None:
    if not res.accepted:
        return
    for s in active_arms:
        arm_res = res.left if s == "left" else res.right
        if arm_res is not None:
            setattr(cur_obs, f"{s}_pos", arm_res.target_pos.copy())
            setattr(cur_obs, f"{s}_quat_xyzw", arm_res.target_quat_xyzw.copy())
            setattr(cur_obs, f"{s}_gripper_01", float(arm_res.target_gripper_01))


def run_interactive_session(
    *,
    input_fn: InputFn = builtins.input,
    output_fn: OutputFn = builtins.print,
) -> int:
    active_arms: tuple[ArmSide, ...] = ("right",)
    cfg = SafetyConfig(mode=ExecutionMode.DRY_RUN, active_arms=active_arms, install_signal_handlers=False)
    cur_obs = _refresh_obs(make_default_safe_observation())
    backend = MockRobotBackend(initial_obs=cur_obs, read_only=True)
    executor = SafeMotionExecutor(cfg, backend=backend, adapters=_make_calibrated_adapters())

    def _rebuild(new_arms: tuple[ArmSide, ...], new_obs: RobotObservation) -> None:
        nonlocal active_arms, cfg, cur_obs, backend, executor
        executor.close()
        active_arms = new_arms
        cfg = SafetyConfig(mode=ExecutionMode.DRY_RUN, active_arms=active_arms, install_signal_handlers=False)
        cur_obs = _refresh_obs(new_obs)
        backend = MockRobotBackend(initial_obs=cur_obs, read_only=True)
        executor = SafeMotionExecutor(cfg, backend=backend, adapters=_make_calibrated_adapters())

    try:
        output_fn(format_banner(cfg, executor.is_estopped, executor.estop_reason))
        while True:
            output_fn(
                "\n请选择安全围栏调试操作:\n"
                "  1) 查看当前 SafetyConfig 四重硬性边界与三道熔断阈值详情\n"
                "  2) 单步手腕 delta_poses 注入试算 (测试超步长等比缩步 / SLERP / 工作空间钳制)\n"
                "  3) canonical_e_star_20d 单步指尖增量试算 (测试杠杆臂耦合与夹爪物理米映射)\n"
                "  4) 故障注入与急停复位演练 (NaN 拒收 / 触发 E-Stop / 口令复位)\n"
                "  5) 切换激活手臂 (right / left / both) 或加载 310 实机快照重置初姿\n"
                "  6) 运行 7 项离线安全与运动熔断全量自检\n"
                "  0) 退出 (0 / q)"
            )
            try:
                choice = input_fn("请输入选项 [0-6]: ").strip().lower()
            except (EOFError, KeyboardInterrupt):
                output_fn("\n已退出 Robot Safety 交互沙盒。")
                return 0

            if choice in ("0", "q", "quit", "exit"):
                output_fn("已退出 Robot Safety 交互沙盒。")
                return 0
            try:
                if choice == "1":
                    output_fn(format_safety_config_detail(cfg))
                elif choice == "2":
                    side = active_arms[0]
                    raw_in = (
                        input_fn(
                            f"输入 {side} 腕部增量 dx dy dz(m) rx ry rz(deg) target_g01 [默认超限测试 0.04 0.0 0.0 0 0 15 0.2]: "
                        ).strip()
                        or "0.04 0.0 0.0 0 0 15 0.2"
                    )
                    dx, dy, dz, rx, ry, rz, g01 = _parse_floats(raw_in, 7)
                    dq = rotvec_to_quat_xyzw([math.radians(rx), math.radians(ry), math.radians(rz)])
                    cur_obs = _refresh_obs(cur_obs)
                    d_map = {s: (np.array([dx, dy, dz], dtype=np.float64), dq) for s in active_arms}
                    g_map = {s: g01 for s in active_arms}
                    res = executor.validate_and_step(cur_obs, delta_poses=d_map, target_grippers_01=g_map)
                    output_fn(format_step_result(res))
                    _advance_obs_on_accept(cur_obs, active_arms, res)
                elif choice == "3":
                    raw_in = (
                        input_fn(
                            "输入指尖局部 E* 增量 dx dy dz(m) roll pitch yaw(deg) gripper_m [默认 0.010 0.0 0.0 0 0 2 0.045]: "
                        ).strip()
                        or "0.010 0.0 0.0 0 0 2 0.045"
                    )
                    dx, dy, dz, r_d, p_d, y_d, g_m = _parse_floats(raw_in, 7)
                    dT = make_validated_se3(
                        rpy_to_rotmat(math.radians(r_d), math.radians(p_d), math.radians(y_d)),
                        [dx, dy, dz],
                    )
                    I4 = np.eye(4, dtype=np.float64)
                    act20 = pack_bimanual_action_20d(
                        dT if "left" in active_arms else I4,
                        g_m,
                        dT if "right" in active_arms else I4,
                        g_m,
                        clip_gripper=True,
                    )
                    cur_obs = _refresh_obs(cur_obs)
                    res = executor.validate_and_step(
                        cur_obs,
                        raw_action=act20,
                        action_semantics=EXPECTED_ACTION_SEMANTICS,  # type: ignore[arg-type]
                        anchor_obs=cur_obs,
                    )
                    output_fn(format_step_result(res))
                    _advance_obs_on_accept(cur_obs, active_arms, res)
                elif choice == "4":
                    sub = (
                        input_fn("选择演练: 1=注入 NaN 位移, 2=手动触发 E-Stop, 3=输入口令复位 E-Stop [默认 1]: ").strip()
                        or "1"
                    )
                    cur_obs = _refresh_obs(cur_obs)
                    if sub == "1":
                        d_nan = {s: (np.array([np.nan, 0.0, 0.0]), np.array([0.0, 0.0, 0.0, 1.0])) for s in active_arms}
                        output_fn(format_step_result(executor.validate_and_step(cur_obs, delta_poses=d_nan)))
                    elif sub == "2":
                        reason = input_fn("输入急停原因 [默认 manual_cli_drill]: ").strip() or "manual_cli_drill"
                        executor.trigger_estop(reason)
                        d_zero = {s: (np.zeros(3), np.array([0.0, 0.0, 0.0, 1.0])) for s in active_arms}
                        output_fn(format_step_result(executor.validate_and_step(cur_obs, delta_poses=d_zero)))
                    elif sub == "3":
                        ack = input_fn(f"请输入复位确认口令 ({ESTOP_MANUAL_RESET_ACK}): ").strip()
                        executor.reset_estop(operator_ack=ack, reason="interactive_cli_reset")
                        output_fn(f"  E-Stop 已复位，当前锁存状态: is_estopped={executor.is_estopped}")
                elif choice == "5":
                    arm_sel = input_fn("选择激活臂 (right / left / both) [默认 right]: ").strip().lower() or "right"
                    arms_map: dict[str, tuple[ArmSide, ...]] = {
                        "right": ("right",),
                        "left": ("left",),
                        "both": ("left", "right"),
                    }
                    if arm_sel not in arms_map:
                        raise ValueError(f"未知激活臂选项: {arm_sel!r}")
                    pose_sel = input_fn("选择初姿: 1=默认安全初姿, 2=310实机快照 [默认 1]: ").strip() or "1"
                    if pose_sel == "2" and DEFAULT_SNAPSHOT_EEF.is_file() and DEFAULT_SNAPSHOT_JOINTS.is_file():
                        obs_new = combine_feedback_to_observation(
                            json.loads(DEFAULT_SNAPSHOT_EEF.read_text(encoding="utf-8")),
                            json.loads(DEFAULT_SNAPSHOT_JOINTS.read_text(encoding="utf-8")),
                            recv_monotonic_ns=time.monotonic_ns(),
                        )
                    else:
                        obs_new = make_default_safe_observation()
                    _rebuild(arms_map[arm_sel], obs_new)
                    output_fn(format_banner(cfg, executor.is_estopped, executor.estop_reason))
                elif choice == "6":
                    ok, items = run_offline_self_checks()
                    output_fn(format_self_check_report(ok, items))
                else:
                    output_fn("无效选项，请输入 0-6。")
            except (EOFError, KeyboardInterrupt):
                output_fn("\n已退出 Robot Safety 交互沙盒。")
                return 0
            except Exception as exc:
                output_fn(f"  执行出错: {type(exc).__name__}: {exc}")
    finally:
        executor.close()


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Interactive safety guard & kinematic fuse sandbox for robot_safety."
    )
    parser.add_argument(
        "--self-check",
        action="store_true",
        help="Run the 7 deterministic offline safety & kinematic fuse checks and exit (0=PASS, 1=FAIL).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    try:
        if args.self_check:
            cfg = SafetyConfig(mode=ExecutionMode.DRY_RUN, install_signal_handlers=False)
            print(format_banner(cfg, False, None))
            ok, items = run_offline_self_checks()
            print(format_self_check_report(ok, items))
            return 0 if ok else 1
        return run_interactive_session()
    except (KeyboardInterrupt, EOFError):
        print("\n已中断并退出。")
        return 130


__all__ = [
    "SelfCheckItem",
    "build_arg_parser",
    "format_banner",
    "format_safety_config_detail",
    "format_self_check_report",
    "format_step_result",
    "main",
    "run_interactive_session",
    "run_offline_self_checks",
]


if __name__ == "__main__":
    raise SystemExit(main())
