"""工作站侧松灵 Pika ROS 2 ``PoseStamped`` 实时位姿流只读采集模块（延迟导入 ``rclpy``）。"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import contextmanager
import json
import math
import time
from typing import Any

import numpy as np

from device_connect.pika_link import (
    PIKA_MAX_ENCODER_RAD, discover_pika_studio_binding, pika_docker_command, pika_rad_to_distance_m,
)
from device_connect.umi_stream import open_channel, read_packet, write_packet
from embodiment_specs import PIKA_LIVE_POSE_TOPICS, VALID_ARM_SIDES, validate_side
from se3_math import as_finite_float, as_finite_int, as_finite_vec, as_strict_bool, quat_xyzw_to_rotmat


def unpack_pika_sample(sample: dict, *, max_open_m: float) -> dict:
    hands = {}
    for side in VALID_ARM_SIDES:
        hand = sample[side].copy()
        distance = as_finite_float(hand.pop("distance"), "distance", min_val=0.)
        expected, angle, invalid = pika_rad_to_distance_m(hand.pop("angle"))
        error = as_strict_bool(hand.pop("error"), "error")
        # 驱动在机械端点截断角度并置 error，只有端点与四连杆开度一致才可接受。
        if invalid or abs(expected - distance) > 1e-5 or (error and angle not in (0., PIKA_MAX_ENCODER_RAD)):
            raise ValueError(f"UMI {side} encoder mismatch")
        hand["opening_m"] = min(distance, max_open_m)
        hands[side] = hand
    return hands


def capture_live_pika_poses(
    topic: str | None = None,
    duration_sec: float = 15.0,
    *,
    side: str = "left",
    countdown_sec: int = 3,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[dict[str, Any]]]:
    """实时只读订阅 Pika ``PoseStamped`` 话题并返回 ``(timestamps_s, positions_m, rotations, raw_records)``。

    倒计时结束后再创建订阅，避免准备阶段静止/抖动帧混入拟合集；流内严格锁定单一时间源
    （``header`` 或 ``monotonic``），防止消息头零时间戳跳变扭曲时序滑移评估。
    """
    valid_side = validate_side(side)
    if topic is None:
        resolved_topic = PIKA_LIVE_POSE_TOPICS[valid_side]
    else:
        if not isinstance(topic, str) or not topic.strip():
            raise ValueError(f"topic must be a non-empty string, got {topic!r}.")
        resolved_topic = topic.strip()

    dur_s = as_finite_float(duration_sec, "duration_sec")
    if dur_s <= 0.0:
        raise ValueError(f"duration_sec must be > 0, got {dur_s!r}.")
    cd_sec = as_finite_int(countdown_sec, "countdown_sec", min_val=0)

    import rclpy  # type: ignore[import-not-found]
    from geometry_msgs.msg import PoseStamped  # type: ignore[import-not-found]
    from rclpy.node import Node  # type: ignore[import-not-found]
    from rclpy.qos import qos_profile_sensor_data  # type: ignore[import-not-found]

    print(
        f"准备采集 {resolved_topic}（时长 {dur_s:.1f}s）：请闭合夹爪并将指尖前端抵住固定尖点，"
        f"{cd_sec} 秒后开始缓慢多轴旋转..."
    )
    for sec in range(cd_sec, 0, -1):
        print(f"  倒计时 {sec}...", flush=True)
        time.sleep(1.0)

    raw_records: list[dict[str, Any]] = []
    ts_list: list[float] = []
    pos_list: list[np.ndarray] = []
    rot_list: list[np.ndarray] = []
    stamp_domain: str | None = None
    cb_error: list[Exception] = []

    def _cb(msg: Any) -> None:
        nonlocal stamp_domain
        if cb_error:
            return
        try:
            sec_f = as_finite_float(msg.header.stamp.sec, "header.stamp.sec")
            nsec_f = as_finite_float(msg.header.stamp.nanosec, "header.stamp.nanosec")
            if nsec_f < 0.0:
                raise ValueError(f"Negative ROS header.stamp.nanosec: {nsec_f!r}.")
            header_t = sec_f + nsec_f * 1e-9
            if not math.isfinite(header_t) or header_t < 0.0:
                raise ValueError(f"Invalid negative/non-finite ROS header timestamp ({header_t!r}).")

            if stamp_domain is None:
                stamp_domain = "header" if header_t > 0.0 else "monotonic"
            if stamp_domain == "header":
                if header_t <= 0.0:
                    raise ValueError(
                        f"Mixed invalid/zero ROS header timestamp ({header_t!r}) in header-stamped stream."
                    )
                if ts_list and header_t < ts_list[-1]:
                    raise ValueError(
                        f"Non-monotonic ROS header timestamp ({header_t!r} < {ts_list[-1]!r})."
                    )
                t = header_t
            else:
                if header_t > 0.0:
                    raise ValueError(
                        f"Mixed non-zero ROS header timestamp ({header_t!r}) in zero-stamped stream."
                    )
                t = time.monotonic()

            pos = as_finite_vec(
                [msg.pose.position.x, msg.pose.position.y, msg.pose.position.z],
                3,
                "pose.position",
            )
            q_vec = as_finite_vec(
                [msg.pose.orientation.x, msg.pose.orientation.y, msg.pose.orientation.z, msg.pose.orientation.w],
                4,
                "pose.orientation",
            )
            R = quat_xyzw_to_rotmat(q_vec, name="pose.orientation", norm_metric="l2")
            ts_list.append(t)
            pos_list.append(pos)
            rot_list.append(R)
            raw_records.append({"t": t, "position": pos.tolist(), "quat_xyzw": q_vec.tolist()})
        except Exception as exc:
            cb_error.append(exc)

    rclpy.init(args=["--ros-args", "--disable-external-lib-logs", "--disable-rosout-logs"])
    node: Any = None
    try:
        node = Node("pika_live_pose_capture", enable_rosout=False, start_parameter_services=False)
        node.create_subscription(PoseStamped, resolved_topic, _cb, qos_profile_sensor_data)
        print(">>> 开始采集！请保持指尖不动，缓慢做俯仰 / 偏航 / 滚转旋转...", flush=True)
        deadline = time.monotonic() + dur_s
        while time.monotonic() < deadline and not cb_error:
            rclpy.spin_once(node, timeout_sec=0.02)
    finally:
        if node is not None:
            node.destroy_node()
        rclpy.shutdown()

    if cb_error:
        raise cb_error[0]
    if not raw_records:
        raise TimeoutError(
            f"在 {dur_s:.1f}s 内未收到任何 {resolved_topic} 消息，请确认 three_locator_node 已启动。"
        )
    print(f"采集完成，共收到 {len(raw_records)} 帧（时间源: {stamp_domain}）。")
    return (
        np.asarray(ts_list, dtype=np.float64),
        np.asarray(pos_list, dtype=np.float64),
        np.asarray(rot_list, dtype=np.float64),
        raw_records,
    )


# 仅在 Pika 容器内执行，使用容器已编译的 data_msgs，不占用宿主机串口。
_HAND_TAP = """
import json, os, select, sys, time
import rclpy
from data_msgs.msg import Gripper
from geometry_msgs.msg import PoseStamped
from rclpy.qos import qos_profile_sensor_data

grips, poses, min_open_m = map(json.loads, sys.argv[1:])
rclpy.init(args=["--ros-args", "--disable-external-lib-logs", "--disable-rosout-logs"])
node = rclpy.create_node("umi_pika_read_only", enable_rosout=False, start_parameter_services=False)
hands = {side: {} for side in poses}
def callback(side):
    def receive(msg):
        h = hands[side]
        t = msg.header.stamp.sec * 10**9 + msg.header.stamp.nanosec
        if isinstance(msg, PoseStamped):
            p, q = msg.pose.position, msg.pose.orientation
            h.update(frame=msg.header.frame_id, pose_ns=t, pos=[p.x,p.y,p.z], quat=[q.x,q.y,q.z,q.w])
        else:
            if min_open_m is not None:
                if t <= h.get("grip_ns", 0):
                    raise ValueError(f"UMI {side}.grip_ns 时间戳重复或回退")
                if "distance" not in h or (msg.distance == min_open_m) != (h["distance"] == min_open_m):
                    h["grip_changed_ns"] = t
            h.update(grip_ns=t, distance=msg.distance, angle=msg.angle, error=msg.error)
    return receive

try:
    for side in poses:
        node.create_subscription(PoseStamped, poses[side], callback(side), qos_profile_sensor_data)
        node.create_subscription(Gripper, grips[side], callback(side), qos_profile_sensor_data)
    requested = None
    deadline = time.monotonic() + 8.
    while time.monotonic() < deadline:
        rclpy.spin_once(node, timeout_sec=.005)
        if select.select([0], [], [], 0)[0]:
            if not os.read(0, 64):
                break
            requested = time.monotonic()
        if requested is not None:
            missing = [t for s in poses for t,k in ((poses[s],"pose_ns"),(grips[s],"grip_ns"))
                       if k not in hands[s] or node.count_publishers(t) != 1]
            if missing:
                if time.monotonic() - requested < 2.:
                    continue
                print(json.dumps({"missing":missing}), flush=True)
                break
            print(json.dumps(hands, allow_nan=False), flush=True)
            requested = None
            deadline = time.monotonic() + 8.
finally:
    node.destroy_node()
    rclpy.shutdown()
"""


@contextmanager
def open_pika_hand_stream(*, max_open_m: float, min_open_m: float | None = None) -> Iterator[Callable[[float], dict]]:
    binding = discover_pika_studio_binding()
    cmd = pika_docker_command(
        binding, _HAND_TAP, json.dumps(PIKA_LIVE_POSE_TOPICS), json.dumps(min_open_m, allow_nan=False)
    )
    hint = f"请在 Pika Studio 中检查容器 {binding.docker_container} 是否已启动。"
    with open_channel(cmd, hint=hint) as (rx, tx):
        def sample(timeout_s: float) -> dict:
            write_packet(tx, {})
            packet = read_packet(rx, timeout_s)
            if "missing" in packet:
                raise RuntimeError(f"Pika 缺帧或发布者数量异常，检查 {packet['missing']}")
            return unpack_pika_sample(packet, max_open_m=max_open_m)

        yield sample


__all__ = [
    "capture_live_pika_poses",
    "open_pika_hand_stream",
    "unpack_pika_sample",
]
