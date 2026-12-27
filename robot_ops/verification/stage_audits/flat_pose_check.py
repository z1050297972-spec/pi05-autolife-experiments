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

from __future__ import annotations  # 启用延迟类型注解解析

import argparse  # 解析命令行参数
import json  # 序列化与反序列化 ROS/离线快照 JSON
from pathlib import Path  # 统一处理文件与目录路径
import sys  # 修改模块搜索路径并设置退出码
import time  # 记录单调接收时间戳与等待超时
from typing import Any  # 通用字典载荷类型注解

if __package__ in (None, ""):  # 支持直接作为脚本运行而非包导入
    _root = next(
        (
            p
            for p in Path(__file__).resolve().parents
            if (p / "pyproject.toml").is_file() or (p / "config" / "virtual_camera.yaml").is_file()
        ),
        Path(__file__).resolve().parents[3],
    )
    for _sub in ("robot_ops", "policy", "embodiment", "core", ""):
        _cand = _root / _sub if _sub else _root
        if _cand.is_dir() and str(_cand) not in sys.path:
            sys.path.insert(0, str(_cand))

from verification.paths import URDF_PATH  # 默认 AutoLife S2 URDF 文件路径
from verification.stage_audits.orientation_audit import (  # 复用源时间差计算与 EEF 核对主逻辑
    autolife_sync_skew_sec,  # 计算 EEF 与关节快照的源时间戳差（秒）
    verify_autolife_eef_feedback,  # 执行平伸朝向与 URDF FK 一致性校验
)

DEFAULT_URDF = URDF_PATH  # 命令行 --urdf 参数默认值
TOPIC_EEF = "/topic_arm_current_robot_eef_pose_0_310"  # AutoLife 310 当前末端位姿 ROS 2 话题
TOPIC_JOINTS = "/topic_arm_whole_body_and_gripper_current_joints_status_0_310"  # 全身关节与夹爪状态 ROS 2 话题


def _capture_live_ros2_snapshots(  # 实时订阅并抓取时间同步的 EEF 与关节快照
    timeout_sec: float,  # 最长等待超时时间（秒）
    max_sync_skew_sec: float = 0.005,  # 源时间差与接收时间差上限（默认 5ms）
) -> tuple[dict[str, Any], dict[str, Any], float]:  # 返回 (EEF载荷, 关节载荷, 接收时间差秒)
    """在 AutoLife 310 本机同步订阅一对 EEF 位姿与全身关节状态。"""
    import rclpy  # 延迟导入 ROS 2 Python 客户端，避免离线模式依赖
    from rclpy.node import Node  # ROS 2 节点基类
    from rclpy.qos import qos_profile_sensor_data  # 传感器数据 Best-Effort QoS 配置
    from std_msgs.msg import String  # 话题载荷使用 JSON 字符串消息

    # 初始化 ROS 2 上下文并禁用外部日志与 rosout 输出
    rclpy.init(args=["--ros-args", "--disable-external-lib-logs", "--disable-rosout-logs"])
    # 创建只读轻量验证节点，关闭 rosout 与参数服务减少开销
    node = Node("stage_2_1_autolife_flat_pose_verifier", enable_rosout=False, start_parameter_services=False)
    latest: dict[str, tuple[float, dict[str, Any]] | None] = {"eef": None, "joints": None}  # 缓存最新双话题记录

    def _on_eef(msg: String) -> None:  # EEF 位姿话题订阅回调
        parsed = json.loads(msg.data)  # 解析 JSON 字符串载荷
        if not isinstance(parsed, dict):  # 校验顶层必须为 JSON 对象
            # 载荷类型不符时抛出明确异常
            raise ValueError(f"{TOPIC_EEF} payload must be a JSON object, got {type(parsed).__name__}.")
        latest["eef"] = (time.monotonic(), parsed)  # 记录单调接收时间与最新 EEF 数据

    def _on_joints(msg: String) -> None:  # 关节状态话题订阅回调
        parsed = json.loads(msg.data)  # 解析 JSON 字符串载荷
        if not isinstance(parsed, dict):  # 校验顶层必须为 JSON 对象
            # 载荷类型不符时抛出明确异常
            raise ValueError(f"{TOPIC_JOINTS} payload must be a JSON object, got {type(parsed).__name__}.")
        latest["joints"] = (time.monotonic(), parsed)  # 记录单调接收时间与最新关节数据

    node.create_subscription(String, TOPIC_EEF, _on_eef, qos_profile_sensor_data)  # 订阅 EEF 位姿话题
    node.create_subscription(String, TOPIC_JOINTS, _on_joints, qos_profile_sensor_data)  # 订阅全身关节话题
    deadline = time.monotonic() + timeout_sec  # 计算单调时钟截止时间
    synced_pair: tuple[dict[str, Any], dict[str, Any], float] | None = None  # 初始化同步快照结果
    try:  # 确保退出循环或异常时均释放 ROS 2 资源
        while time.monotonic() < deadline:  # 超时前持续轮询消息队列
            rclpy.spin_once(node, timeout_sec=0.02)  # 单次非阻塞式处理回调（最长等 20ms）
            e_rec = latest["eef"]  # 读取当前缓存的最新 EEF 记录
            j_rec = latest["joints"]  # 读取当前缓存的最新关节记录
            if e_rec is not None and j_rec is not None:  # 两个话题均已至少收到一帧
                skew = abs(e_rec[0] - j_rec[0])  # 计算本机接收时刻差（秒）
                src_skew = autolife_sync_skew_sec(e_rec[1], j_rec[1])  # 计算消息源时间戳差（秒）
                # 源时间差与接收时间差同时满足阈值才认定同步配对成功
                if src_skew is not None and src_skew <= max_sync_skew_sec and skew <= max_sync_skew_sec:
                    synced_pair = (e_rec[1], j_rec[1], skew)  # 保存同步载荷与接收时间差
                    break  # 已获得合格配对，提前结束订阅等待
    finally:  # 无论成功或异常都销毁节点并关闭 rclpy
        node.destroy_node()  # 销毁订阅节点
        rclpy.shutdown()  # 关闭 ROS 2 上下文

    if synced_pair is None:  # 超时仍未凑齐满足同步要求的快照对
        raise TimeoutError(  # 抛出包含话题名与阈值信息的超时异常
            f"Timed out ({timeout_sec}s) waiting for synchronized {TOPIC_EEF} + {TOPIC_JOINTS} "  # 超时上下文描述
            f"(max_sync_skew_sec={max_sync_skew_sec})."  # 附带同步时间差上限
        )
    return synced_pair  # 返回同步后的双话题快照与接收偏差


def main(argv: list[str] | None = None) -> None:  # 命令行入口：支持离线 JSON 与真机实时核对
    parser = argparse.ArgumentParser(description="AutoLife 310 真机平伸位姿与 URDF 朝向一致性核对")  # 创建参数解析器
    src = parser.add_mutually_exclusive_group(required=True)  # 离线文件与实时订阅必须二选一
    src.add_argument("--eef-json", type=Path, help="离线 EEF 位姿 JSON 文件路径")  # 离线 EEF 快照参数
    src.add_argument("--live", action="store_true", help="实时订阅 AutoLife 310 ROS 2 话题（需同步获取关节与 EEF）")  # 实时模式开关
    # 可选离线关节状态快照（提供时强制对比 URDF FK）
    parser.add_argument("--joints-json", type=Path, default=None, help="离线全身关节状态 JSON（提供则强制做 URDF FK 对比）")
    parser.add_argument("--urdf", type=Path, default=DEFAULT_URDF, help="AutoLife S2 URDF 路径")  # URDF 文件路径参数
    parser.add_argument("--timeout", type=float, default=5.0, help="--live 模式等待超时（秒）")  # 实时等待超时参数
    parser.add_argument("--max-sync-skew", type=float, default=0.005, help="EEF 与关节源时间差上限（秒）")  # 同步偏差阈值参数
    parser.add_argument("--fk-pos-tol-mm", type=float, default=1.0, help="手腕位置与 URDF FK 的数值容差（毫米）")  # FK 位置容差参数
    parser.add_argument("--out-json", type=Path, default=None, help="可选：保存核对结果 JSON")  # 输出报告路径参数
    args = parser.parse_args(argv)  # 解析命令行参数列表

    live_skew_ms: float | None = None  # 仅实时模式下记录接收时间差（毫秒）
    if args.live:  # 实时 ROS 2 订阅核对分支
        if not args.urdf.exists():  # 实时模式强制要求 URDF 文件存在
            raise FileNotFoundError(f"URDF file required for --live FK verification not found: {args.urdf}")  # 文件缺失报错
        eef_payload, joints_payload, skew_s = _capture_live_ros2_snapshots(args.timeout, args.max_sync_skew)  # 抓包同步快照
        live_skew_ms = round(skew_s * 1000.0, 2)  # 秒转换为毫秒并保留两位小数
        urdf_arg: Path | None = args.urdf  # 传递 URDF 路径以启用 FK 核对
    else:  # 离线 JSON 快照核对分支
        eef_payload = json.loads(args.eef_json.read_text(encoding="utf-8"))  # 读取并解析离线 EEF JSON
        if not isinstance(eef_payload, dict):  # 校验 EEF JSON 顶层为对象
            raise ValueError(f"--eef-json must contain a JSON object, got {type(eef_payload).__name__}.")  # 非对象时报错
        if args.joints_json is not None:  # 若提供了离线关节快照则启用 URDF FK 核对
            if not args.urdf.exists():  # 校验 FK 核对所需的 URDF 存在
                raise FileNotFoundError(f"URDF file required for FK verification not found: {args.urdf}")  # URDF 缺失报错
            joints_payload = json.loads(args.joints_json.read_text(encoding="utf-8"))  # 读取并解析离线关节 JSON
            if not isinstance(joints_payload, dict):  # 校验关节 JSON 顶层为对象
                # 非对象时抛出类型错误
                raise ValueError(f"--joints-json must contain a JSON object, got {type(joints_payload).__name__}.")
            urdf_arg = args.urdf  # 启用 URDF 正运动学对比
        else:  # 未提供关节快照时跳过 FK 对比
            joints_payload = None  # 无关节载荷
            urdf_arg = None  # 不加载 URDF

    result = verify_autolife_eef_feedback(  # 调用核心核对函数计算平伸朝向、同步与 FK 指标
        eef_payload,  # 末端位姿反馈字典
        urdf_path=urdf_arg,  # 可选 URDF 路径
        joints_payload=joints_payload,  # 可选全身关节字典
        fk_pos_tol_mm=args.fk_pos_tol_mm,  # FK 位置误差容差（毫米）
        max_sync_skew_sec=args.max_sync_skew,  # EEF/关节源时间差上限（秒）
    )
    if live_skew_ms is not None:  # 实时模式附加本机接收时间差字段
        result["live_eef_joints_sync_skew_ms"] = live_skew_ms  # 写入接收时间差（毫秒）

    if args.out_json is not None:  # 若指定输出路径则持久化 JSON 报告
        args.out_json.parent.mkdir(parents=True, exist_ok=True)  # 自动创建父目录
        # 以 UTF-8 格式化写入并禁止 NaN/Infinity 非标 JSON 数值
        args.out_json.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")

    print(f"=== AutoLife 310 平伸数值核对 [总状态: {result['overall_status']}] ===")  # 打印总状态标题行
    print(f"实物三轴 [{result['physical_axes_status']}] 需独立观察两指朝向与开合轴。")  # 提醒实物轴向须独立目视核验
    if result["source_skew_ms"] is not None:  # 有源时间差数据时打印同步状态
        print(f"源时间差 [{result['sync_status']}] {result['source_skew_ms']:.3f} ms")  # 输出源时间差（毫秒）
    if live_skew_ms is not None:  # 实时模式同时打印接收时间差
        print(f"接收时间差 {live_skew_ms:.2f} ms")  # 输出本机接收时间差（毫秒）
    for side in ("left", "right"):  # 逐臂打印规范端欧拉角、平伸偏差与 FK 结果
        a = result["arms"][side]  # 读取当前臂的核对子字典
        r, p, y = a["canonical_rpy_deg"]  # 解包规范端 E* 的 RPY 欧拉角（度）
        fk_status = a["fk_status"]  # 读取手腕 FK 核对状态
        fk_info = (  # 根据是否完成 FK 核对拼装提示后缀
            # 已校验 FK 时展示旋转差、位置差与夹爪模型轴误差
            f" | 手腕 FK [{fk_status}] 旋转差={a['urdf_fk_rot_err_deg']:.4f}° 位置差={a['urdf_fk_pos_err_mm']:.3f} mm"
            f" | 夹爪模型轴 [{a['geometry_status']}] {a['geometry_err_deg']:.4f}°"  # 夹爪几何轴偏差摘要
            if fk_status != "UNVERIFIED"  # 判断 FK 是否已执行校验
            else " | URDF FK [UNVERIFIED: 未提供关节快照]"  # 缺少关节快照时标明未核验
        )
        print(  # 打印当前臂一行核对摘要
            f"[{side:5s}] E* 欧拉角(r,p,y)=({r:+.2f}°, {p:+.2f}°, {y:+.2f}°) | "  # 左/右臂规范端姿态角
            f"距平伸基准 I_3={a['flat_reach_vs_I_deg']:.3f}° ({a['flat_reach_status']}){fk_info}"  # 距单位阵夹角及 FK 信息
        )

    if result["overall_status"] == "FAIL":  # 存在数值冲突时以退出码 1 返回
        sys.exit(1)  # 退出码 1 表示核对失败
    if result["overall_status"] != "PASS":  # 非 PASS 且非 FAIL（如证据/姿态不足）时以退出码 3 返回
        sys.exit(3)  # 退出码 3 表示证据不足或未达通过条件


if __name__ == "__main__":  # 作为独立脚本直接执行时进入主入口
    main()  # 调用 CLI 主函数
