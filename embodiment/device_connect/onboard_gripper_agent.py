#!/usr/bin/env python3
"""AutoLife 310 机载夹爪专属轻量 ROS 2 代理（统一同步至 ``/home/ubuntu/code/pi05_rollout/device_connect/``）。

仅依赖同包 ``autolife_ros2_protocol`` 与 ``se3_math``，仅订阅 ``joints_status`` 并按需发布 ``gripper_target``，
绝不创建任何机械臂末端或全身关节 Publisher。
"""

from __future__ import annotations

import argparse
import errno
import json
import os
from pathlib import Path
import select
import sys
import threading
import time
from typing import Any, Mapping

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

from device_connect.autolife_ros2_protocol import (
    FACTORY_GRIPPER_MAX_MOTOR_DEG,
    FACTORY_GRIPPER_MIN_MOTOR_DEG,
    build_topic_names,
    parse_joints_status_raw_payload,
    resolve_node_id,
    validate_gripper_command_payload,
    validate_motor_window,
)
from se3_math import as_finite_float, as_finite_vec


def parse_autolife_gripper_feedback(
    payload: Mapping[str, Any],
    *,
    min_motor_deg: float = FACTORY_GRIPPER_MIN_MOTOR_DEG,
    max_motor_deg: float = FACTORY_GRIPPER_MAX_MOTOR_DEG,
    encoder_overshoot_tol_deg: float = 5.0,
) -> dict[str, Any]:
    """校验 ``joints_status`` 断连标志与过冲窗口，提取左右夹爪角度、转速与力矩。"""
    base = parse_joints_status_raw_payload(
        payload,
        min_motor_deg=min_motor_deg,
        max_motor_deg=max_motor_deg,
        encoder_overshoot_tol_deg=encoder_overshoot_tol_deg,
    )
    out: dict[str, Any] = {"source_ts_s": base["source_joints_ts_s"]}
    for side, deg_key, grp_key in (
        ("left", "left_gripper_deg", "left_gripper_state"),
        ("right", "right_gripper_deg", "right_gripper_state"),
    ):
        grp = payload[grp_key]
        spd = float(as_finite_vec(grp["speed"], 1, f"{grp_key}.speed")[0]) if grp.get("speed") is not None else 0.0
        trq = float(as_finite_vec(grp["torque"], 1, f"{grp_key}.torque")[0]) if grp.get("torque") is not None else 0.0
        out[side] = {"deg": float(base[deg_key]), "speed_dps": spd, "torque": trq, "comm_lost": False}
    return out


def build_validated_gripper_command(
    left_deg: float | None = None,
    right_deg: float | None = None,
    *,
    min_motor_deg: float = FACTORY_GRIPPER_MIN_MOTOR_DEG,
    max_motor_deg: float = FACTORY_GRIPPER_MAX_MOTOR_DEG,
) -> dict[str, list[float]]:
    """组装并按电机角物理区间校验夹爪下发 JSON 负载。"""
    raw_cmd: dict[str, list[float]] = {}
    if left_deg is not None:
        raw_cmd["left_gripper_target_joints_position"] = [as_finite_float(left_deg, "left_deg")]
    if right_deg is not None:
        raw_cmd["right_gripper_target_joints_position"] = [as_finite_float(right_deg, "right_deg")]
    return validate_gripper_command_payload(
        raw_cmd,
        min_motor_deg=min_motor_deg,
        max_motor_deg=max_motor_deg,
    )


def drain_fd_lines(fd: int, buf: bytearray) -> tuple[list[str], bool]:
    """使用 ``os.read`` 直接排空底层 fd 字节并切分全部完整换行帧，避免 ``TextIOWrapper.readline`` 粘包滞留。"""
    try:
        chunk = os.read(fd, 4096)
    except OSError as exc:
        if exc.errno in (errno.EAGAIN, errno.EWOULDBLOCK):
            return [], False
        return [], True
    if not chunk:
        return [], True
    buf.extend(chunk)
    if len(buf) > 65536 and b"\n" not in buf:
        buf.clear()
        return [], False
    lines: list[str] = []
    while True:
        nl = buf.find(b"\n")
        if nl < 0:
            break
        raw_line = bytes(buf[:nl])
        del buf[: nl + 1]
        lines.append(raw_line.decode("utf-8", errors="replace").strip())
    return lines, False


def _emit(obj: Mapping[str, Any]) -> None:
    sys.stdout.write(json.dumps(obj, ensure_ascii=False) + "\n")
    sys.stdout.flush()


def run_probe_once(
    *,
    node_id: str | None,
    timeout_s: float,
    min_motor_deg: float = FACTORY_GRIPPER_MIN_MOTOR_DEG,
    max_motor_deg: float = FACTORY_GRIPPER_MAX_MOTOR_DEG,
    overshoot_tol_deg: float = 5.0,
) -> int:
    nid = resolve_node_id(node_id)
    topics = build_topic_names(nid)
    lo, hi, tol = validate_motor_window(min_motor_deg, max_motor_deg, overshoot_tol_deg)
    wait_s = max(0.2, as_finite_float(timeout_s, "timeout_s"))

    import rclpy  # type: ignore[import-not-found]
    from std_msgs.msg import String  # type: ignore[import-not-found]

    ctx = rclpy.Context()
    ctx.init()
    node = rclpy.create_node("pi05_gripper_preflight_probe", context=ctx)
    latest: dict[str, Any] = {}
    errs: list[str] = []

    def _on_msg(msg: Any) -> None:
        try:
            latest.update(
                parse_autolife_gripper_feedback(
                    json.loads(msg.data),
                    min_motor_deg=lo,
                    max_motor_deg=hi,
                    encoder_overshoot_tol_deg=tol,
                )
            )
        except Exception as exc:
            errs.append(str(exc))

    node.create_subscription(String, topics["joints_status"], _on_msg, 10)
    ex = rclpy.executors.SingleThreadedExecutor(context=ctx)
    ex.add_node(node)
    deadline = time.monotonic() + wait_s
    try:
        while time.monotonic() < deadline and not latest:
            ex.spin_once(timeout_sec=0.05)
    finally:
        ex.remove_node(node)
        node.destroy_node()
        ctx.shutdown()

    if not latest:
        _emit(
            {
                "ok": False,
                "node_id": nid,
                "topic": topics["joints_status"],
                "error": errs[-1] if errs else "超时未收到反馈",
            }
        )
        return 1
    _emit({"ok": True, "node_id": nid, "topic": topics["joints_status"], **latest})
    return 0


def run_stream_agent(
    *,
    node_id: str | None,
    rate_hz: float,
    allow_publish: bool = True,
    min_motor_deg: float = FACTORY_GRIPPER_MIN_MOTOR_DEG,
    max_motor_deg: float = FACTORY_GRIPPER_MAX_MOTOR_DEG,
    overshoot_tol_deg: float = 5.0,
    max_age_s: float = 1.0,
) -> int:
    nid = resolve_node_id(node_id)
    topics = build_topic_names(nid)
    lo, hi, tol = validate_motor_window(min_motor_deg, max_motor_deg, overshoot_tol_deg)
    fresh_limit_s = max(0.1, as_finite_float(max_age_s, "max_age_s"))
    hz = as_finite_float(rate_hz, "rate_hz")

    import rclpy  # type: ignore[import-not-found]
    from std_msgs.msg import String  # type: ignore[import-not-found]

    ctx = rclpy.Context()
    ctx.init()
    node = rclpy.create_node("pi05_onboard_gripper_only_agent", context=ctx)
    lock = threading.Lock()
    latest: dict[str, Any] | None = None
    latest_mono_s: float | None = None
    last_err: str | None = None

    def _on_msg(msg: Any) -> None:
        nonlocal latest, latest_mono_s, last_err
        try:
            parsed = parse_autolife_gripper_feedback(
                json.loads(msg.data),
                min_motor_deg=lo,
                max_motor_deg=hi,
                encoder_overshoot_tol_deg=tol,
            )
            with lock:
                latest, latest_mono_s, last_err = parsed, time.monotonic(), None
        except Exception as exc:
            with lock:
                latest, latest_mono_s, last_err = None, None, str(exc)

    node.create_subscription(String, topics["joints_status"], _on_msg, 10)
    pub_grip = node.create_publisher(String, topics["gripper_target"], 10) if allow_publish else None
    ex = rclpy.executors.SingleThreadedExecutor(context=ctx)
    ex.add_node(node)
    _emit({"type": "ready", "node_id": nid, "joints_topic": topics["joints_status"], "eef_publisher_created": False})

    stdin_fd = sys.stdin.fileno()
    in_buf = bytearray()
    period_s = 1.0 / max(1.0, min(60.0, hz))
    next_emit_s = time.monotonic()
    should_quit = False
    try:
        while not should_quit:
            ex.spin_once(timeout_sec=0.01)
            rlist, _, _ = select.select([stdin_fd], [], [], 0.0)
            if rlist:
                lines, is_eof = drain_fd_lines(stdin_fd, in_buf)
                for stripped in lines:
                    if not stripped:
                        continue
                    try:
                        cmd = json.loads(stripped)
                        if not isinstance(cmd, dict):
                            raise ValueError("command must be JSON object")
                        cmd_type = cmd.get("type")
                        if cmd_type == "quit":
                            should_quit = True
                            break
                        if cmd_type == "cmd":
                            if pub_grip is None:
                                raise RuntimeError("只读模式禁止下发")
                            now_cmd_s = time.monotonic()
                            with lock:
                                cur, cur_mono, err_txt = latest, latest_mono_s, last_err
                            if cur is None or cur_mono is None:
                                raise RuntimeError(f"当前无合法夹爪反馈 ({err_txt or '等待首帧'})，拒绝下发")
                            if (now_cmd_s - cur_mono) > fresh_limit_s:
                                raise RuntimeError(
                                    f"joints_status 反馈陈旧 ({now_cmd_s - cur_mono:.2f}s > {fresh_limit_s:.1f}s)，拒绝下发"
                                )
                            payload = build_validated_gripper_command(
                                left_deg=cmd.get("left_deg"),
                                right_deg=cmd.get("right_deg"),
                                min_motor_deg=lo,
                                max_motor_deg=hi,
                            )
                            msg_out = String()
                            msg_out.data = json.dumps(payload)
                            pub_grip.publish(msg_out)
                            _emit({"type": "ack", "published": payload})
                        else:
                            raise ValueError(f"Unsupported command type: {cmd_type!r}")
                    except Exception as exc:
                        _emit({"type": "cmd_error", "error": str(exc)})
                if is_eof:
                    break

            now_s = time.monotonic()
            if now_s >= next_emit_s:
                next_emit_s = now_s + period_s
                with lock:
                    snap = None if latest is None else dict(latest)
                    snap_mono = latest_mono_s
                    err_txt = last_err
                if snap is not None and snap_mono is not None and (now_s - snap_mono) <= fresh_limit_s:
                    _emit({"type": "state", "left": snap["left"], "right": snap["right"], "source_ts_s": snap["source_ts_s"]})
                elif snap is not None and snap_mono is not None:
                    _emit(
                        {
                            "type": "state_error",
                            "error": f"joints_status 话题超时未更新 ({now_s - snap_mono:.2f}s > {fresh_limit_s:.1f}s)",
                        }
                    )
                elif err_txt is not None:
                    _emit({"type": "state_error", "error": err_txt})
    finally:
        ex.remove_node(node)
        node.destroy_node()
        ctx.shutdown()
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="AutoLife 310 onboard gripper-only ROS 2 bridge agent.")
    p.add_argument("--node-id", type=str, default=None)
    p.add_argument("--probe-once", action="store_true")
    p.add_argument("--timeout-s", type=float, default=2.0)
    p.add_argument("--stream", action="store_true")
    p.add_argument("--rate-hz", type=float, default=20.0)
    p.add_argument("--read-only", action="store_true")
    p.add_argument("--min-motor-deg", type=float, default=FACTORY_GRIPPER_MIN_MOTOR_DEG)
    p.add_argument("--max-motor-deg", type=float, default=FACTORY_GRIPPER_MAX_MOTOR_DEG)
    p.add_argument("--overshoot-tol-deg", type=float, default=5.0)
    p.add_argument("--max-age-s", type=float, default=1.0)
    args = p.parse_args(argv)
    if args.probe_once:
        return run_probe_once(
            node_id=args.node_id,
            timeout_s=args.timeout_s,
            min_motor_deg=args.min_motor_deg,
            max_motor_deg=args.max_motor_deg,
            overshoot_tol_deg=args.overshoot_tol_deg,
        )
    if args.stream:
        return run_stream_agent(
            node_id=args.node_id,
            rate_hz=args.rate_hz,
            allow_publish=not args.read_only,
            min_motor_deg=args.min_motor_deg,
            max_motor_deg=args.max_motor_deg,
            overshoot_tol_deg=args.overshoot_tol_deg,
            max_age_s=args.max_age_s,
        )
    p.error("Must specify --probe-once or --stream.")
    return 2


__all__ = [
    "build_validated_gripper_command",
    "drain_fd_lines",
    "main",
    "parse_autolife_gripper_feedback",
    "run_probe_once",
    "run_stream_agent",
]


if __name__ == "__main__":
    raise SystemExit(main())
