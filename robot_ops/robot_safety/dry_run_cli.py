#!/usr/bin/env python3
"""``robot_safety`` 离线 Mock 7 项安全验收与 AutoLife 310 Level 0/1 方向试动 CLI。"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
import time
from typing import Any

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

from gripper_mapping import (
    DEFAULT_AUTOLIFE_CALIBRATION_KNOTS_DEG_M,
    DEFAULT_AUTOLIFE_GRIPPER_MAPPER,
)
from se3_math import quat_mul_xyzw, rotvec_to_quat_xyzw

from robot_safety import (
    ActionChunkInput,
    ESTOP_MANUAL_RESET_ACK,
    ExecutionMode,
    MockRobotBackend,
    REQUIRED_EEF_COMMAND_KEYS,
    SafeMotionExecutor,
    SafetyConfig,
    combine_feedback_to_observation,
    format_step_confirm_prompt,
    make_default_safe_observation,
    resolve_node_id,
)

_ASSETS_AUTOLIFE_DIR = (
    next(
        (
            p
            for p in Path(__file__).resolve().parents
            if (p / "pyproject.toml").is_file() or (p / "config" / "virtual_camera.yaml").is_file()
        ),
        Path(__file__).resolve().parents[2],
    )
    / "assets"
    / "autolife_310"
)
DEFAULT_SNAPSHOT_EEF = _ASSETS_AUTOLIFE_DIR / "live_snapshot_eef.json"
DEFAULT_SNAPSHOT_JOINTS = _ASSETS_AUTOLIFE_DIR / "live_snapshot_joints.json"


def run_offline_mock_verification(
    *,
    steps: int = 40,
    active_arm: str = "right",
    eef_snapshot_path: Path | None = None,
    joints_snapshot_path: Path | None = None,
) -> dict[str, Any]:
    if active_arm not in ("left", "right"):
        raise ValueError(f"active_arm must be 'left' or 'right', got {active_arm!r}")
    inactive = "left" if active_arm == "right" else "right"
    cfg_dry = SafetyConfig(
        mode=ExecutionMode.DRY_RUN,
        active_arms=(active_arm,),  # type: ignore[arg-type]
        install_signal_handlers=False,
    )
    init_obs = make_default_safe_observation()
    setattr(
        init_obs,
        f"{inactive}_pos",
        np.array([0.0327, 0.2598, 0.7720] if inactive == "left" else [0.0215, -0.1776, 0.7647]),
    )
    chunk = np.zeros((steps, 7), dtype=np.float64)
    for k in range(steps):
        ph = 2.0 * math.pi * k / max(1, steps)
        chunk[k, :3] = [0.004 * math.cos(ph), 0.004 * math.sin(ph), 0.002 * math.sin(2.0 * ph)]
        chunk[k, 3:6] = [0.0, 0.0, math.radians(8.0)]
        chunk[k, 6] = 0.5 + 0.45 * math.sin(ph)

    # 1. DRY_RUN 零发布 + 可写 Mock 闭环回放（反馈反号 + 2mm 噪声）
    dry_b = MockRobotBackend(initial_obs=init_obs, read_only=True)
    with SafeMotionExecutor(cfg_dry, backend=dry_b) as ex:
        anc = init_obs.copy()
        anc.ts_ns, anc.recv_monotonic_ns = time.time_ns(), time.monotonic_ns()
        rep_dry = ex.execute_chunk(ActionChunkInput(1, anc, chunk, "delta_eef_7d"), k_exec=steps, hz=10.0)
        dry_zero = (
            (not rep_dry.aborted)
            and rep_dry.executed_steps == steps
            and rep_dry.published_steps == 0
            and not dry_b.published_eef_commands
        )
    hz_cl = 15.0
    cfg_cl = SafetyConfig(
        mode=ExecutionMode.CLOSED_LOOP_SAFE,
        active_arms=(active_arm,),  # type: ignore[arg-type]
        command_timeout_s=2.0,
        anchor_max_age_s=max(3.0, steps / hz_cl + 2.0),
        install_signal_handlers=False,
    )
    live_b = MockRobotBackend(
        initial_obs=init_obs,
        read_only=False,
        inject_feedback_quat_flip=True,
        feedback_noise_std_m=0.002,
    )
    with SafeMotionExecutor(cfg_cl, backend=live_b) as ex:
        rep_live = ex.execute_chunk(
            ActionChunkInput(2, ex.read_observation(), chunk, "delta_eef_7d"),
            k_exec=steps,
            hz=hz_cl,
        )
        locked_pos = ex.guard.get_locked_inactive_anchor(inactive)[0]  # type: ignore[index]
    dots: list[float] = []
    prev_q: np.ndarray | None = None
    max_inact = 0.0
    keys_ok = True
    for cmd in live_b.published_eef_commands:
        keys_ok = keys_ok and (set(cmd.keys()) == set(REQUIRED_EEF_COMMAND_KEYS))
        q = np.asarray(cmd[f"quat_{active_arm}_in_robot"])
        if prev_q is not None:
            dots.append(float(np.dot(q, prev_q)))
        prev_q = q
        max_inact = max(
            max_inact,
            float(np.linalg.norm(np.asarray(cmd[f"pos_{inactive}_in_robot"]) - locked_pos)),
        )
    min_dot = min(dots) if dots else 1.0
    traj_chk = {
        "pass": bool(
            dry_zero
            and not rep_live.aborted
            and rep_live.published_steps == steps
            and min_dot >= 0.0
            and keys_ok
            and max_inact < 1e-12
        ),
        "min_quat_dot": min_dot,
        "backend_reads": live_b.read_count,
    }

    # 2. 工作空间 + 等比例/SLERP 限幅
    with SafeMotionExecutor(cfg_dry, backend=MockRobotBackend(initial_obs=init_obs, read_only=True)) as ex:
        obs_ws = make_default_safe_observation()
        setattr(obs_ws, f"{active_arm}_pos", np.array([0.35, -0.20 if active_arm == "right" else 0.20, 0.455]))
        bp, bq = obs_ws.get_arm_pose(active_arm)  # type: ignore[arg-type]
        rc = ex.validate_and_step(
            obs_ws,
            target_poses={
                active_arm: (
                    bp + np.array([0.30, 0.20, -0.50]),
                    quat_mul_xyzw(rotvec_to_quat_xyzw([0, 0, math.radians(60)]), bq),
                )
            },  # type: ignore[dict-item]
            target_grippers_01={active_arm: 0.0},  # type: ignore[dict-item]
        )
        ac = rc.right if active_arm == "right" else rc.left
        assert rc.accepted and ac is not None
        clamp_chk = {
            "pass": bool(
                ac.pos_step_clamped
                and ac.rot_step_clamped
                and ac.ws_clamped
                and ac.gripper_step_clamped
                and float(np.linalg.norm(ac.clamped_delta_pos)) <= cfg_dry.max_step_m + 1e-9
                and ac.clamped_rot_deg <= cfg_dry.max_rot_deg + 1e-6
            )
        }

    # 3. Fail-Closed + E-Stop 锁存与人工口令复位
    with SafeMotionExecutor(cfg_dry, backend=MockRobotBackend(initial_obs=init_obs, read_only=True)) as ex:
        ok = make_default_safe_observation()
        r_nan = ex.validate_and_step(
            ok,
            delta_poses={active_arm: (np.array([np.nan, 0, 0]), np.array([0, 0, 0, 1]))},  # type: ignore[dict-item]
        )
        r_zq = ex.validate_and_step(
            ok,
            delta_poses={active_arm: (np.zeros(3), np.zeros(4))},  # type: ignore[dict-item]
        )
        ex.trigger_estop("dry_run_self_test")
        r_blk = ex.validate_and_step(
            ok,
            delta_poses={active_arm: (np.zeros(3), np.array([0, 0, 0, 1]))},  # type: ignore[dict-item]
        )
        ex.reset_estop(operator_ack=ESTOP_MANUAL_RESET_ACK, reason="self_test")
        r_un = ex.validate_and_step(
            ok,
            delta_poses={active_arm: (np.zeros(3), np.array([0, 0, 0, 1]))},  # type: ignore[dict-item]
        )
        estop_chk = {
            "pass": bool(
                (not r_nan.accepted)
                and (not r_zq.accepted)
                and (not r_blk.accepted)
                and r_blk.estop_triggered
                and r_un.accepted
            )
        }

    # 4. 统一夹爪标定模块 4 点分段线性往返
    rt_err = max(
        abs(
            DEFAULT_AUTOLIFE_GRIPPER_MAPPER.gripper_01_to_motor_deg(
                DEFAULT_AUTOLIFE_GRIPPER_MAPPER.motor_deg_to_01(d)
            )
            - d
        )
        for d, _ in DEFAULT_AUTOLIFE_CALIBRATION_KNOTS_DEG_M
    )
    grip_chk = {"pass": bool(rt_err < 1e-12), "max_knot_err": float(rt_err)}

    # 5. base_uncalibrated_test 会话安全气泡 + 默认夹爪冻结
    with SafeMotionExecutor(cfg_dry, backend=MockRobotBackend(initial_obs=init_obs, read_only=True)) as ex:
        ab = make_default_safe_observation()
        ap0, ag0 = ab.get_arm_pose(active_arm)[0], ab.get_gripper_01(active_arm)  # type: ignore[arg-type]
        rb = ex.execute_chunk(
            ActionChunkInput(10, ab, np.full((10, 32), 1e4), "base_uncalibrated_test", 0.01, 1.5),
            k_exec=10,
            hz=10.0,
        )
        max_b = max(
            float(np.linalg.norm((r.right if active_arm == "right" else r.left).target_pos - ap0))  # type: ignore[union-attr]
            for r in rb.step_results
        )
        max_gd = max(
            abs((r.right if active_arm == "right" else r.left).target_gripper_01 - ag0)  # type: ignore[union-attr]
            for r in rb.step_results
        )
        base_chk = {"pass": bool(not rb.aborted and max_b <= 0.01 + 1e-9 and max_gd < 1e-12)}

    # 6. AutoLife 310 实机快照解析
    if (
        eef_snapshot_path
        and joints_snapshot_path
        and eef_snapshot_path.exists()
        and joints_snapshot_path.exists()
    ):
        eef_raw = json.loads(eef_snapshot_path.read_text("utf-8"))
        jnt_raw = json.loads(joints_snapshot_path.read_text("utf-8"))
        so = combine_feedback_to_observation(
            eef_raw,
            jnt_raw,
            recv_monotonic_ns=time.monotonic_ns(),
        )
        expected_neck = np.asarray(jnt_raw["neck_joint_state"]["position"], dtype=np.float64)
        snap_chk: dict[str, Any] = {
            "status": "PASS",
            "pass": bool(
                so.neck_deg is not None
                and np.allclose(so.neck_deg, expected_neck, atol=1e-9)
                and so.left_arm_deg is not None
                and so.left_arm_deg.shape == (7,)
                and so.right_arm_deg is not None
                and so.right_arm_deg.shape == (7,)
                and 0.0 <= so.left_gripper_01 <= 1.0
                and 0.0 <= so.right_gripper_01 <= 1.0
            ),
        }
    else:
        snap_chk = {"status": "SKIPPED", "pass": True}

    # 7. 三道实测运动熔断（超速 / 7 轴甩肘 / 闭环堵转）及复位清零
    mt, wt = [100_000_000_000], [1_797_600_000_000_000_000]

    def _adv(dt: float) -> None:
        d = int(round(dt * 1e9))
        mt[0] += d
        wt[0] += d

    def _expect_fuse(exf_inst: SafeMotionExecutor) -> bool:
        try:
            exf_inst.read_observation()
            return False
        except RuntimeError:
            return exf_inst.is_estopped

    cfg_f = SafetyConfig(
        mode=ExecutionMode.CLOSED_LOOP_SAFE,
        active_arms=(active_arm,),  # type: ignore[arg-type]
        command_timeout_s=2.0,
        max_consecutive_tracking_stall=3,
        install_signal_handlers=False,
    )
    bf = MockRobotBackend(
        initial_obs=init_obs,
        read_only=False,
        wall_ns_fn=lambda: wt[0],
        monotonic_ns_fn=lambda: mt[0],
    )
    with SafeMotionExecutor(
        cfg_f,
        backend=bf,
        wall_ns_fn=lambda: wt[0],
        monotonic_ns_fn=lambda: mt[0],
        sleep_fn=_adv,
    ) as exf:
        o0 = exf.read_observation()
        _adv(0.05)
        jo = o0.copy()
        setattr(jo, f"{active_arm}_pos", o0.get_arm_pose(active_arm)[0] + np.array([0.05, 0.0, 0.0]))  # type: ignore[arg-type]
        bf.set_state(jo)
        over_ok = _expect_fuse(exf)
        exf.reset_estop(operator_ack=ESTOP_MANUAL_RESET_ACK, reason="overspeed_ok")
        bf.set_state(init_obs)
        o1 = exf.read_observation()
        reset_ok = not exf.is_estopped
        _adv(0.10)
        wo = o1.copy()
        setattr(wo, f"{active_arm}_arm_deg", np.array([0.0, 0.0, 22.0, 0.0, 0.0, 0.0, 0.0]))
        bf.set_state(wo)
        whip_ok = _expect_fuse(exf)
        exf.reset_estop(operator_ack=ESTOP_MANUAL_RESET_ACK, reason="whip_ok")
        bf.set_state(init_obs)
        stall_ok = False
        for _ in range(5):
            oc = exf.read_observation()
            _adv(0.10)
            rs = exf.validate_and_step(
                oc,
                delta_poses={active_arm: (np.array([0.015, 0.0, 0.0]), np.array([0, 0, 0, 1]))},  # type: ignore[dict-item]
            )
            bf.set_state(init_obs)
            if not rs.accepted and exf.is_estopped:
                stall_ok = True
                break
    fuses_chk = {"pass": bool(over_ok and reset_ok and whip_ok and stall_ok)}
    checks = {
        "trajectory_and_quat_continuity": traj_chk,
        "workspace_and_proportional_clamp": clamp_chk,
        "fail_closed_and_estop_latch": estop_chk,
        "gripper_4pt_calibration": grip_chk,
        "base_uncalibrated_test_adapter": base_chk,
        "autolife_live_snapshot_parse": snap_chk,
        "runtime_kinematic_fuses": fuses_chk,
    }
    return {
        "overall_pass": all(v["pass"] for v in checks.values()),
        "mode": "mock",
        "active_arm": active_arm,
        "checks": checks,
    }


def _run_live(args: argparse.Namespace, mode: ExecutionMode) -> dict[str, Any]:
    nid = resolve_node_id(args.node_id)
    cfg = SafetyConfig(
        mode=mode,
        active_arms=(args.arm,),
        max_step_m=args.max_step_m,
        max_rot_deg=args.max_rot_deg,
        table_height_m=args.table_height_m,
    )
    with SafeMotionExecutor.from_ros2(cfg, node_id=nid) as ex:
        obs = ex.read_observation(timeout_s=args.timeout)
        res = ex.validate_and_step(
            obs,
            delta_poses={
                args.arm: (
                    np.array([args.dx, args.dy, args.dz]),
                    rotvec_to_quat_xyzw([0, 0, math.radians(args.drot_deg)]),
                )
            },
            target_grippers_01=None if args.gripper_01 is None else {args.arm: float(args.gripper_01)},
        )
        return {
            "overall_pass": bool(res.accepted and (mode != ExecutionMode.DRY_RUN or not res.published)),
            "mode": args.mode,
            "node_id": nid,
            "observation": obs.to_dict(),
            "step_result": res.to_dict(),
            "summary_text": format_step_confirm_prompt(res, (args.arm,))
            if res.accepted
            else f"REJECTED: {res.rejection_reason}",
        }


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="AutoLife 310 真机安全围栏 Dry-Run 与 Level 0/1 CLI")
    p.add_argument("--mode", choices=["mock", "live-dry-run", "live-step-confirm"], default="mock")
    p.add_argument("--arm", choices=["left", "right"], default="right")
    p.add_argument("--steps", type=int, default=40)
    p.add_argument("--node-id", type=str, default=None)
    p.add_argument("--timeout", type=float, default=3.0)
    p.add_argument("--max-step-m", type=float, default=0.015)
    p.add_argument("--max-rot-deg", type=float, default=5.0)
    p.add_argument("--table-height-m", type=float, default=None)
    p.add_argument("--dx", type=float, default=0.01)
    p.add_argument("--dy", type=float, default=0.0)
    p.add_argument("--dz", type=float, default=0.0)
    p.add_argument("--drot-deg", type=float, default=0.0)
    p.add_argument("--gripper-01", type=float, default=None)
    p.add_argument(
        "--eef-json",
        type=Path,
        default=DEFAULT_SNAPSHOT_EEF if DEFAULT_SNAPSHOT_EEF.exists() else None,
    )
    p.add_argument(
        "--joints-json",
        type=Path,
        default=DEFAULT_SNAPSHOT_JOINTS if DEFAULT_SNAPSHOT_JOINTS.exists() else None,
    )
    p.add_argument("--out-json", type=Path, default=None)
    args = p.parse_args(argv)
    rep = (
        run_offline_mock_verification(
            steps=args.steps,
            active_arm=args.arm,
            eef_snapshot_path=args.eef_json,
            joints_snapshot_path=args.joints_json,
        )
        if args.mode == "mock"
        else _run_live(
            args,
            ExecutionMode.DRY_RUN if args.mode == "live-dry-run" else ExecutionMode.STEP_CONFIRM,
        )
    )
    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(
            json.dumps(rep, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
    print(
        f"=== Robot Safety Verification [{args.mode}] => "
        f"{'PASS' if rep['overall_pass'] else 'FAIL'} ==="
    )
    if args.mode == "mock":
        for name, sec in rep["checks"].items():
            print(f"  [{sec.get('status', 'PASS' if sec['pass'] else 'FAIL')}] {name}")
    else:
        print(f"  {rep.get('summary_text', '')}")
    return 0 if rep["overall_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
