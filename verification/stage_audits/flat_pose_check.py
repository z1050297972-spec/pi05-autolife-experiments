#!/usr/bin/env python3
"""AutoLife 310 真机平伸位姿与 URDF 朝向核对脚本（Stage 2.1 实机验收工具）。

用法 1（离线核对已保存的 ROS 2 JSON 快照，无需连机）:
    python3 verification/stage_audits/flat_pose_check.py \
        --eef-json /path/to/eef_snapshot.json \
        --joints-json /path/to/joints_snapshot.json

用法 2（在 AutoLife 310 真机 ROS 2 环境中实时订阅同步核对）:
    python3 verification/stage_audits/flat_pose_check.py --live --timeout 5.0 --urdf /path/to/robot_v2_2.urdf

退出码 0 表示平伸数值核对通过，1 表示冲突，3 表示证据或姿态不足。实物轴向须独立核验。
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time
from typing import Any

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from verification.paths import URDF_PATH
from verification.stage_audits.orientation_audit import (
    autolife_sync_skew_sec,
    verify_autolife_eef_feedback,
)

DEFAULT_URDF = URDF_PATH
TOPIC_EEF = "/topic_arm_current_robot_eef_pose_0_310"
TOPIC_JOINTS = "/topic_arm_whole_body_and_gripper_current_joints_status_0_310"


def _capture_live_ros2_snapshots(
    timeout_sec: float,
    max_sync_skew_sec: float = 0.005,
) -> tuple[dict[str, Any], dict[str, Any], float]:
    """在 AutoLife 310 本机同步订阅一对 EEF 位姿与全身关节状态。"""
    import rclpy
    from rclpy.node import Node
    from rclpy.qos import qos_profile_sensor_data
    from std_msgs.msg import String

    rclpy.init(args=["--ros-args", "--disable-external-lib-logs", "--disable-rosout-logs"])
    node = Node("stage_2_1_autolife_flat_pose_verifier", enable_rosout=False, start_parameter_services=False)
    latest: dict[str, tuple[float, dict[str, Any]] | None] = {"eef": None, "joints": None}

    def _on_eef(msg: String) -> None:
        parsed = json.loads(msg.data)
        if not isinstance(parsed, dict):
            raise ValueError(f"{TOPIC_EEF} payload must be a JSON object, got {type(parsed).__name__}.")
        latest["eef"] = (time.monotonic(), parsed)

    def _on_joints(msg: String) -> None:
        parsed = json.loads(msg.data)
        if not isinstance(parsed, dict):
            raise ValueError(f"{TOPIC_JOINTS} payload must be a JSON object, got {type(parsed).__name__}.")
        latest["joints"] = (time.monotonic(), parsed)

    node.create_subscription(String, TOPIC_EEF, _on_eef, qos_profile_sensor_data)
    node.create_subscription(String, TOPIC_JOINTS, _on_joints, qos_profile_sensor_data)
    deadline = time.monotonic() + timeout_sec
    synced_pair: tuple[dict[str, Any], dict[str, Any], float] | None = None
    try:
        while time.monotonic() < deadline:
            rclpy.spin_once(node, timeout_sec=0.02)
            e_rec = latest["eef"]
            j_rec = latest["joints"]
            if e_rec is not None and j_rec is not None:
                skew = abs(e_rec[0] - j_rec[0])
                src_skew = autolife_sync_skew_sec(e_rec[1], j_rec[1])
                if src_skew is not None and src_skew <= max_sync_skew_sec and skew <= max_sync_skew_sec:
                    synced_pair = (e_rec[1], j_rec[1], skew)
                    break
    finally:
        node.destroy_node()
        rclpy.shutdown()

    if synced_pair is None:
        raise TimeoutError(
            f"Timed out ({timeout_sec}s) waiting for synchronized {TOPIC_EEF} + {TOPIC_JOINTS} "
            f"(max_sync_skew_sec={max_sync_skew_sec})."
        )
    return synced_pair


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="AutoLife 310 真机平伸位姿与 URDF 朝向一致性核对")
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--eef-json", type=Path, help="离线 EEF 位姿 JSON 文件路径")
    src.add_argument("--live", action="store_true", help="实时订阅 AutoLife 310 ROS 2 话题（需同步获取关节与 EEF）")
    parser.add_argument("--joints-json", type=Path, default=None, help="离线全身关节状态 JSON（提供则强制做 URDF FK 对比）")
    parser.add_argument("--urdf", type=Path, default=DEFAULT_URDF, help="AutoLife S2 URDF 路径")
    parser.add_argument("--timeout", type=float, default=5.0, help="--live 模式等待超时（秒）")
    parser.add_argument("--max-sync-skew", type=float, default=0.005, help="EEF 与关节源时间差上限（秒）")
    parser.add_argument("--fk-pos-tol-mm", type=float, default=1.0, help="手腕位置与 URDF FK 的数值容差（毫米）")
    parser.add_argument("--out-json", type=Path, default=None, help="可选：保存核对结果 JSON")
    args = parser.parse_args(argv)

    live_skew_ms: float | None = None
    if args.live:
        if not args.urdf.exists():
            raise FileNotFoundError(f"URDF file required for --live FK verification not found: {args.urdf}")
        eef_payload, joints_payload, skew_s = _capture_live_ros2_snapshots(args.timeout, args.max_sync_skew)
        live_skew_ms = round(skew_s * 1000.0, 2)
        urdf_arg: Path | None = args.urdf
    else:
        eef_payload = json.loads(args.eef_json.read_text(encoding="utf-8"))
        if not isinstance(eef_payload, dict):
            raise ValueError(f"--eef-json must contain a JSON object, got {type(eef_payload).__name__}.")
        if args.joints_json is not None:
            if not args.urdf.exists():
                raise FileNotFoundError(f"URDF file required for FK verification not found: {args.urdf}")
            joints_payload = json.loads(args.joints_json.read_text(encoding="utf-8"))
            if not isinstance(joints_payload, dict):
                raise ValueError(f"--joints-json must contain a JSON object, got {type(joints_payload).__name__}.")
            urdf_arg = args.urdf
        else:
            joints_payload = None
            urdf_arg = None

    result = verify_autolife_eef_feedback(
        eef_payload,
        urdf_path=urdf_arg,
        joints_payload=joints_payload,
        fk_pos_tol_mm=args.fk_pos_tol_mm,
        max_sync_skew_sec=args.max_sync_skew,
    )
    if live_skew_ms is not None:
        result["live_eef_joints_sync_skew_ms"] = live_skew_ms

    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")

    print(f"=== AutoLife 310 平伸数值核对 [总状态: {result['overall_status']}] ===")
    print(f"实物三轴 [{result['physical_axes_status']}] 需独立观察两指朝向与开合轴。")
    if result["source_skew_ms"] is not None:
        print(f"源时间差 [{result['sync_status']}] {result['source_skew_ms']:.3f} ms")
    if live_skew_ms is not None:
        print(f"接收时间差 {live_skew_ms:.2f} ms")
    for side in ("left", "right"):
        a = result["arms"][side]
        r, p, y = a["canonical_rpy_deg"]
        fk_status = a["fk_status"]
        fk_info = (
            f" | 手腕 FK [{fk_status}] 旋转差={a['urdf_fk_rot_err_deg']:.4f}° 位置差={a['urdf_fk_pos_err_mm']:.3f} mm"
            f" | 夹爪模型轴 [{a['geometry_status']}] {a['geometry_err_deg']:.4f}°"
            if fk_status != "UNVERIFIED"
            else " | URDF FK [UNVERIFIED: 未提供关节快照]"
        )
        print(
            f"[{side:5s}] E* 欧拉角(r,p,y)=({r:+.2f}°, {p:+.2f}°, {y:+.2f}°) | "
            f"距平伸基准 I_3={a['flat_reach_vs_I_deg']:.3f}° ({a['flat_reach_status']}){fk_info}"
        )

    if result["overall_status"] == "FAIL":
        sys.exit(1)
    if result["overall_status"] != "PASS":
        sys.exit(3)


if __name__ == "__main__":
    main()
