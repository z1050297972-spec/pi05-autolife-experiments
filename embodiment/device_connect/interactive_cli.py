#!/usr/bin/env python3
"""``device_connect`` 可交互终端诊断工具：Pika 串口/ROS 绑定探测、四连杆弧度与粘包帧解析、AutoLife 310 SSH 三步预检及原厂 ROS 2 协议核验。"""

from __future__ import annotations

import argparse
import builtins
from dataclasses import dataclass
import json
import math
from pathlib import Path
import subprocess
import sys
import time
from typing import Any, Callable, Literal, Sequence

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

from device_connect import (
    ALLOWED_GRIPPER_COMMAND_KEYS,
    DEFAULT_ROBOT_DIR,
    DEFAULT_ROBOT_HOST,
    DEFAULT_ROBOT_PYTHON,
    FACTORY_GRIPPER_MAX_MOTOR_DEG,
    FACTORY_GRIPPER_MIN_MOTOR_DEG,
    MockPikaReader,
    PIKA_MAX_ENCODER_RAD,
    PIKA_SERIAL_BAUD,
    REQUIRED_EEF_COMMAND_KEYS,
    build_topic_names,
    build_validated_gripper_command,
    detect_serial_holder,
    discover_pika_studio_binding,
    extract_json_objects_from_buffer,
    format_preflight_report,
    open_best_pika_reader,
    parse_and_validate_user_host,
    parse_eef_pose_payload,
    parse_joints_status_raw_payload,
    parse_pika_serial_json_frame,
    pika_rad_to_distance_m,
    resolve_node_id,
    run_autolife_preflight,
    validate_eef_command_payload,
    validate_gripper_command_payload,
)
from embodiment_specs import DEFAULT_NODE_ID, PIKA_LIVE_POSE_TOPICS, VALID_ARM_SIDES
from se3_math.validators import as_finite_float, reject_booleans

InputFn = Callable[[str], str]
OutputFn = Callable[[str], None]

_EXP_ROOT = next(
    (
        p
        for p in Path(__file__).resolve().parents
        if (p / "pyproject.toml").is_file() or (p / "config" / "virtual_camera.yaml").is_file()
    ),
    Path(__file__).resolve().parents[2],
)
_ASSETS_AUTOLIFE_DIR = _EXP_ROOT / "assets" / "autolife_310"
DEFAULT_SNAPSHOT_EEF = _ASSETS_AUTOLIFE_DIR / "live_snapshot_eef.json"
DEFAULT_SNAPSHOT_JOINTS = _ASSETS_AUTOLIFE_DIR / "live_snapshot_joints.json"


@dataclass(frozen=True)
class SelfCheckItem:
    name: str
    status: Literal["PASS", "FAIL", "SKIP"]
    detail: str


def _clean_path(raw: str) -> str:
    s = raw.strip()
    if len(s) >= 2 and s[0] == s[-1] and s[0] in ("'", '"'):
        return s[1:-1].strip()
    return s


def format_banner() -> str:
    return "\n".join(
        [
            "=" * 84,
            "  Device Connect 硬件链路与原厂协议交互式诊断工具 (工作站离线)",
            f"  Pika 串口规格 : {PIKA_SERIAL_BAUD} 8N1 | 编码器量程 0.00 ~ {PIKA_MAX_ENCODER_RAD:.2f} rad | 话题 {dict(PIKA_LIVE_POSE_TOPICS)}",
            f"  AutoLife 310  : 默认主机 {DEFAULT_ROBOT_HOST} | 远端目录 {DEFAULT_ROBOT_DIR}",
            f"  ROS 2 节点后缀: 默认 {DEFAULT_NODE_ID} | 夹爪电机量程 {FACTORY_GRIPPER_MIN_MOTOR_DEG:.0f}° ~ {FACTORY_GRIPPER_MAX_MOTOR_DEG:.0f}°",
            "=" * 84,
        ]
    )


def format_pika_binding_report(check_holders: bool = True) -> str:
    b = discover_pika_studio_binding()
    lines = [
        "\n[Pika Studio 本地硬件绑定诊断]",
        f"  配置命中 : {'已加载 ~/.config/pika_studio' if b.config_found else '未找到配置，回退默认软链'}",
        f"  Profile  : {b.profile_name} | Docker 容器: {b.docker_container} | ROS_DOMAIN_ID: {b.ros_domain_id}",
    ]
    for side in VALID_ARM_SIDES:
        sym = b.serial_symlinks[side]
        real_dev = b.resolved_devices.get(side)
        dev_desc = f"-> {real_dev} (在线)" if real_dev is not None else "(未检测到物理设备)"
        holder_desc = "跳过占口探测"
        if check_holders:
            busy, holder = detect_serial_holder(real_dev, docker_container=b.docker_container)
            holder_desc = f"占用中 ({holder})" if busy else "空闲"
        lines.append(f"  {side:5s} 臂 : {sym} {dev_desc} | 占口状态: {holder_desc}")
    return "\n".join(lines)


def inspect_autolife_snapshots(
    eef_path: Path = DEFAULT_SNAPSHOT_EEF,
    joints_path: Path = DEFAULT_SNAPSHOT_JOINTS,
    *,
    node_id: str | None = None,
) -> str:
    nid = resolve_node_id(node_id)
    topics = build_topic_names(nid)
    lines = [f"\n[AutoLife 310 原厂 ROS 2 话题与快照核验 | node_id={nid}]"]
    for k, v in topics.items():
        lines.append(f"  话题 {k:14s}: {v}")

    eef_raw = json.loads(eef_path.read_text(encoding="utf-8"))
    jnt_raw = json.loads(joints_path.read_text(encoding="utf-8"))
    eef = parse_eef_pose_payload(eef_raw)
    jnt = parse_joints_status_raw_payload(jnt_raw)

    for side in VALID_ARM_SIDES:
        pos = np.asarray(eef[f"{side}_pos"], dtype=np.float64)
        quat = np.asarray(eef[f"{side}_quat_xyzw"], dtype=np.float64)
        g_deg = float(jnt[f"{side}_gripper_deg"])
        lines.append(
            f"  {side:5s} 末端 : pos=[{pos[0]:+.4f}, {pos[1]:+.4f}, {pos[2]:+.4f}] m | "
            f"quat=[{quat[0]:+.4f}, {quat[1]:+.4f}, {quat[2]:+.4f}, {quat[3]:+.4f}] | 夹爪={g_deg:.2f}°"
        )
    if jnt["neck_deg"] is not None:
        neck = jnt["neck_deg"]
        lines.append(f"  颈部 3 轴  : [{neck[0]:+.2f}°, {neck[1]:+.2f}°, {neck[2]:+.2f}°]")
    return "\n".join(lines)


def _mock_preflight_runner(cmd: Sequence[str], **_kwargs: Any) -> subprocess.CompletedProcess[str]:
    prog = str(cmd[0]) if cmd else ""
    if prog == "ping":
        return subprocess.CompletedProcess(list(cmd), 0, "64 bytes: icmp_seq=1 ttl=64 time=0.84 ms\n", "")
    if prog == "ssh":
        remote_cmd = str(cmd[-1])
        if "READY" in remote_cmd:
            return subprocess.CompletedProcess(list(cmd), 0, "READY\n", "")
        probe_payload = {
            "ok": True,
            "topic": build_topic_names(DEFAULT_NODE_ID)["joints_status"],
            "left": {"deg": 175.0, "speed_dps": 0.0, "torque": 0.0, "comm_lost": False},
            "right": {"deg": 175.0, "speed_dps": 0.0, "torque": 0.0, "comm_lost": False},
        }
        return subprocess.CompletedProcess(list(cmd), 0, json.dumps(probe_payload) + "\n", "")
    return subprocess.CompletedProcess(list(cmd), 1, "", f"unexpected command {prog}")


def run_offline_self_checks(
    *,
    eef_snapshot_path: Path = DEFAULT_SNAPSHOT_EEF,
    joints_snapshot_path: Path = DEFAULT_SNAPSHOT_JOINTS,
) -> tuple[bool, list[SelfCheckItem]]:
    items: list[SelfCheckItem] = []

    # 1. Pika 四连杆弧度转换单调性与粘包半帧提取
    d0, r0, e0 = pika_rad_to_distance_m(0.0)
    d_mid, _, e_mid = pika_rad_to_distance_m(0.85)
    d_max, r_max, e_over = pika_rad_to_distance_m(PIKA_MAX_ENCODER_RAD + 0.2)
    stream = 'noise{"AS5047":{"rad":0.85}}{"motor":{"Position":1.20}}{"AS5047":{"rad":0.4'
    frames, rem = extract_json_objects_from_buffer(stream)
    parsed_f0 = parse_pika_serial_json_frame(frames[0]) if frames else None
    pika_ok = (
        abs(d0) < 1e-12
        and abs(r0) < 1e-12
        and (not e0)
        and (not e_mid)
        and e_over
        and abs(r_max - PIKA_MAX_ENCODER_RAD) < 1e-12
        and 0.0 < d_mid < d_max
        and len(frames) == 2
        and rem.startswith('{"AS5047"')
        and parsed_f0 is not None
        and abs(parsed_f0[0] - d_mid) < 1e-12
    )
    items.append(
        SelfCheckItem(
            "Pika 四连杆解析解与串口粘包流式解码",
            "PASS" if pika_ok else "FAIL",
            f"0rad={d0*1000:.2f}mm, 0.85rad={d_mid*1000:.2f}mm, max={d_max*1000:.2f}mm, 提取完整帧={len(frames)}",
        )
    )

    # 2. SSH 用户主机格式校验与选项注入拦截
    norm_uh, user, host = parse_and_validate_user_host(DEFAULT_ROBOT_HOST)
    inj_blocked = False
    try:
        parse_and_validate_user_host("-oProxyCommand=sh@10.0.0.1")
    except ValueError:
        inj_blocked = True
    ssh_ok, pre_steps, _ = run_autolife_preflight(DEFAULT_ROBOT_HOST, run_cmd_fn=_mock_preflight_runner)
    items.append(
        SelfCheckItem(
            "AutoLife SSH 地址防注入与三步预检状态机",
            "PASS" if (norm_uh == DEFAULT_ROBOT_HOST and user and host and inj_blocked and ssh_ok) else "FAIL",
            f"host={norm_uh}, 参数注入拦截={inj_blocked}, Mock预检={len(pre_steps)}步全绿={ssh_ok}",
        )
    )

    # 3. ROS 2 话题命名与非法 node_id 拦截
    nid = resolve_node_id(None, env={})
    topics = build_topic_names(nid)
    bad_nid_blocked = False
    try:
        resolve_node_id("bad/node;id")
    except ValueError:
        bad_nid_blocked = True
    topic_ok = len(topics) == 4 and all(v.endswith(f"_{nid}") for v in topics.values()) and bad_nid_blocked
    items.append(
        SelfCheckItem(
            "AutoLife ROS 2 节点后缀解析与 4 话题契约",
            "PASS" if topic_ok else "FAIL",
            f"default_node_id={nid}, 非法后缀拦截={bad_nid_blocked}",
        )
    )

    # 4. EEF 与 Gripper 下发指令白名单字段校验
    valid_eef = validate_eef_command_payload(
        {
            "pos_left_in_robot": [0.1, 0.2, 0.5],
            "quat_left_in_robot": [0.0, 0.0, 0.0, 1.0],
            "pos_right_in_robot": [0.1, -0.2, 0.5],
            "quat_right_in_robot": [0.0, 0.0, 0.0, 1.0],
        }
    )
    valid_grip = validate_gripper_command_payload({ALLOWED_GRIPPER_COMMAND_KEYS[0]: [180.0]})
    cmd_json = build_validated_gripper_command(120.0, 240.0)
    extra_key_blocked = False
    try:
        validate_eef_command_payload({**valid_eef, "extra": [1.0]})
    except ValueError:
        extra_key_blocked = True
    cmd_ok = (
        set(valid_eef.keys()) == set(REQUIRED_EEF_COMMAND_KEYS)
        and valid_grip[ALLOWED_GRIPPER_COMMAND_KEYS[0]] == [180.0]
        and set(cmd_json.keys()) == set(ALLOWED_GRIPPER_COMMAND_KEYS)
        and extra_key_blocked
    )
    items.append(
        SelfCheckItem(
            "原厂 EEF / 夹爪下发载荷键白名单与数值校验",
            "PASS" if cmd_ok else "FAIL",
            f"EEF键数={len(valid_eef)}, 越界/未知键拦截={extra_key_blocked}",
        )
    )

    # 5. 实机 EEF / Joints 快照线缆协议解析
    if eef_snapshot_path.is_file() and joints_snapshot_path.is_file():
        eef_parsed = parse_eef_pose_payload(json.loads(eef_snapshot_path.read_text(encoding="utf-8")))
        jnt_parsed = parse_joints_status_raw_payload(json.loads(joints_snapshot_path.read_text(encoding="utf-8")))
        snap_ok = (
            eef_parsed["left_pos"].shape == (3,)
            and eef_parsed["right_quat_xyzw"].shape == (4,)
            and math.isfinite(jnt_parsed["left_gripper_deg"])
            and math.isfinite(jnt_parsed["right_gripper_deg"])
        )
        items.append(
            SelfCheckItem(
                "AutoLife 310 实机快照线缆协议解析",
                "PASS" if snap_ok else "FAIL",
                f"L_grip={jnt_parsed['left_gripper_deg']:.2f}°, R_grip={jnt_parsed['right_gripper_deg']:.2f}°",
            )
        )
    else:
        items.append(SelfCheckItem("AutoLife 310 实机快照线缆协议解析", "SKIP", "本地快照文件不存在"))

    all_ok = all(it.status != "FAIL" for it in items)
    return all_ok, items


def format_self_check_report(all_ok: bool, items: Sequence[SelfCheckItem]) -> str:
    verdict = "PASS" if all_ok else "FAIL"
    lines = [f"\n=== Device Connect 离线自检报告 [{verdict}] ==="]
    for it in items:
        lines.append(f"  [{it.status:4s}] {it.name}: {it.detail}")
    return "\n".join(lines)


def run_interactive_session(
    *,
    input_fn: InputFn = builtins.input,
    output_fn: OutputFn = builtins.print,
) -> int:
    output_fn(format_banner())
    while True:
        output_fn(
            "\n请选择诊断操作:\n"
            "  1) 探测本地 Pika Studio 软链绑定与串口/容器占口状态\n"
            "  2) Pika 编码器弧度 / 串口 JSON 帧 -> 四连杆物理开度换算\n"
            "  3) AutoLife 310 ROS 2 话题命名与实机 EEF/Joints 快照解析\n"
            "  4) AutoLife 310 远端 SSH 三步连接预检 (支持真机 / Mock 演练)\n"
            "  5) Pika 双爪实时读数单次采样 (自动串口 / Docker ROS / Mock)\n"
            "  6) 运行 5 项离线确定性自检\n"
            "  0) 退出 (0 / q)"
        )
        try:
            choice = input_fn("请输入选项 [0-6]: ").strip().lower()
        except (EOFError, KeyboardInterrupt):
            output_fn("\n已退出 Device Connect 交互诊断工具。")
            return 0

        if choice in ("0", "q", "quit", "exit"):
            output_fn("已退出 Device Connect 交互诊断工具。")
            return 0
        try:
            if choice == "1":
                ans = input_fn("是否执行 docker/fuser 实时占口进程检测？[Y/n]: ").strip().lower()
                output_fn(format_pika_binding_report(check_holders=(ans not in ("n", "no"))))
            elif choice == "2":
                raw = input_fn(f"请输入编码器弧度 (0~{PIKA_MAX_ENCODER_RAD:.2f}) 或串口 JSON 帧: ").strip()
                if not raw:
                    output_fn("输入为空，已跳过。")
                    continue
                if raw.startswith("{"):
                    res = parse_pika_serial_json_frame(raw)
                    if res is None:
                        output_fn("无法从该 JSON 帧解析有效的 AS5047.rad 或 motor.Position。")
                    else:
                        dist_m, clamped_rad, has_err = res
                        output_fn(
                            f"  解析结果: 物理开度={dist_m:.6f} m ({dist_m*1000.0:.2f} mm) | "
                            f"钳制弧度={clamped_rad:.4f} rad | 越界告警={has_err}"
                        )
                else:
                    try:
                        val = float(raw)
                        reject_booleans(val, "angle_rad")
                        dist_m, clamped_rad, has_err = pika_rad_to_distance_m(as_finite_float(val, "angle_rad"))
                        output_fn(
                            f"  换算结果: 物理开度={dist_m:.6f} m ({dist_m*1000.0:.2f} mm) | "
                            f"钳制弧度={clamped_rad:.4f} rad | 越界告警={has_err}"
                        )
                    except Exception as exc:
                        output_fn(f"  输入非法: {exc}")
            elif choice == "3":
                nid_raw = input_fn(f"请输入 ROS 2 node_id [回车默认 {DEFAULT_NODE_ID}]: ").strip()
                eef_in = _clean_path(input_fn(f"EEF 快照路径 [回车默认 {DEFAULT_SNAPSHOT_EEF}]: "))
                jnt_in = _clean_path(input_fn(f"Joints 快照路径 [回车默认 {DEFAULT_SNAPSHOT_JOINTS}]: "))
                try:
                    report = inspect_autolife_snapshots(
                        Path(eef_in) if eef_in else DEFAULT_SNAPSHOT_EEF,
                        Path(jnt_in) if jnt_in else DEFAULT_SNAPSHOT_JOINTS,
                        node_id=nid_raw or None,
                    )
                    output_fn(report)
                except Exception as exc:
                    output_fn(f"  快照解析失败: {exc}")
            elif choice == "4":
                host_in = input_fn(f"目标机器人 user@host [回车默认 {DEFAULT_ROBOT_HOST}]: ").strip() or DEFAULT_ROBOT_HOST
                mode_in = input_fn("执行模式: 1=真机 Ping/SSH/ROS 探测, 2=离线 Mock 预演 [默认 2]: ").strip() or "2"
                try:
                    runner = subprocess.run if mode_in == "1" else _mock_preflight_runner
                    ok, steps, _ = run_autolife_preflight(
                        host_in,
                        robot_dir=DEFAULT_ROBOT_DIR,
                        robot_python=DEFAULT_ROBOT_PYTHON,
                        run_cmd_fn=runner,
                    )
                    output_fn(format_preflight_report(host_in, ok, steps))
                except Exception as exc:
                    output_fn(f"  预检失败: {exc}")
            elif choice == "5":
                use_mock = input_fn("采样源: 1=真实硬件自动选择(串口/容器ROS), 2=离线 Mock [默认 2]: ").strip() or "2"
                try:
                    if use_mock == "1":
                        reader, mode, note = open_best_pika_reader(("left", "right"))
                    else:
                        reader, mode, note = MockPikaReader(), "mock", "离线 MockPikaReader (双爪 45.0 mm)"
                    try:
                        snaps = reader.read_snapshot()
                        if use_mock == "1":
                            deadline = time.monotonic() + 1.8
                            while time.monotonic() < deadline and any(
                                snaps[s].effective_open_m is None for s in VALID_ARM_SIDES
                            ):
                                time.sleep(0.04)
                                snaps = reader.read_snapshot()
                    finally:
                        reader.close()
                    output_fn(f"  数据源模式: {mode} | {note}")
                    for side in VALID_ARM_SIDES:
                        sp = snaps[side]
                        eff_mm = "N/A" if sp.effective_open_m is None else f"{sp.effective_open_m * 1000.0:.2f} mm"
                        output_fn(f"    {side:5s}: 开度={eff_mm} | 端口={sp.port_label} | 频率={sp.hz:.1f} Hz")
                except Exception as exc:
                    output_fn(f"  采样失败: {exc}")
            elif choice == "6":
                ok, items = run_offline_self_checks()
                output_fn(format_self_check_report(ok, items))
            else:
                output_fn("无效选项，请输入 0-6。")
        except (EOFError, KeyboardInterrupt):
            output_fn("\n已退出 Device Connect 交互诊断工具。")
            return 0


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Interactive diagnostic CLI for device_connect (Pika link & AutoLife 310 SSH/ROS2 protocol)."
    )
    parser.add_argument(
        "--self-check",
        action="store_true",
        help="Run deterministic offline protocol and link self-checks and exit (0=PASS, 1=FAIL).",
    )
    parser.add_argument(
        "--inspect-snapshots",
        action="store_true",
        help="Parse and display local AutoLife 310 EEF/Joints snapshots and topic names, then exit.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    try:
        if args.self_check or args.inspect_snapshots:
            print(format_banner())
            rc = 0
            if args.inspect_snapshots:
                print(inspect_autolife_snapshots())
            if args.self_check:
                ok, items = run_offline_self_checks()
                print(format_self_check_report(ok, items))
                if not ok:
                    rc = 1
            return rc
        return run_interactive_session()
    except (KeyboardInterrupt, EOFError):
        print("\n已中断并退出。")
        return 130


__all__ = [
    "SelfCheckItem",
    "build_arg_parser",
    "format_banner",
    "format_pika_binding_report",
    "format_self_check_report",
    "inspect_autolife_snapshots",
    "main",
    "run_interactive_session",
    "run_offline_self_checks",
]


if __name__ == "__main__":
    raise SystemExit(main())
