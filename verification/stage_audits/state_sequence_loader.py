"""Stage 3/4 原始录制对齐序列加载与离线合成双臂序列构造。"""

from __future__ import annotations  # 延迟解析类型注解以支持前向引用与联合类型

import math  # 计算合成序列中的正余弦轨迹
from pathlib import Path  # 跨平台路径解析与目录遍历
from typing import Any  # 通用类型标注

import numpy as np  # 数值数组与时间戳对齐运算

from data_pipeline.raw_sync import NS_PER_MS, NS_PER_SEC, load_gripper_json_distance_m, nearest_indices, parse_timestamp_ns
from embodiment_specs import (
    HEAD_POSE_CHANNEL,
    HEAD_RAW_CHANNEL,
    LEFT_GRIPPER_CHANNEL,
    LEFT_POSE_CHANNEL,
    LEFT_RAW_CHANNEL,
    RIGHT_GRIPPER_CHANNEL,
    RIGHT_POSE_CHANNEL,
    pika_pose_to_canonical,
)
from gripper_mapping import DEFAULT_PIKA_MAX_OPEN_M, clamp_gripper_m
from se3_math import make_validated_se3 as make_se3, rpy_to_rotmat, validate_se3
from spatial_calibration import load_pose_json_se3
from verification.stage_audits.se3_arc_audit import get_pika_canonical_transform
from virtual_camera import load_camera_intrinsics


def load_aligned_poses(  # 按头摄 30Hz 纳秒时间轴对齐加载单条原始录制 episode
    episode_dir: Path,  # 原始录制 episode 根目录
    *,  # 强制后续参数使用关键字传参
    include_head: bool = False,
    T_pika_l_E: np.ndarray | None = None,  # 可选的左手 Pika->E* 标定外参覆盖
    T_pika_r_E: np.ndarray | None = None,  # 可选的右手 Pika->E* 标定外参覆盖
    max_open_m: float = DEFAULT_PIKA_MAX_OPEN_M,  # 夹爪满开物理距离（m）
) -> dict[str, Any]:  # 返回对齐后的位姿、夹爪、图像路径与同步诊断字典
    """动作验收可回退左摄时间轴；头摄重投影还要求头部位姿和相机内参。"""
    ep_dir = Path(episode_dir).resolve()  # 解析为规范绝对路径
    if not ep_dir.is_dir():  # 确认原始录制目录存在
        raise FileNotFoundError(f"Raw episode directory not found: {ep_dir}")  # 目录不存在时立即抛出异常

    def _load_ts_files(rel: str, ext: str) -> list[tuple[int, Path]]:  # 扫描子目录并按文件名解析纳秒时间戳排序
        items: list[tuple[int, Path]] = []  # 收集 (时间戳 ns, 文件路径) 元组
        for p in sorted((ep_dir / rel).glob(f"*{ext}")):  # 遍历指定扩展名文件
            try:  # 容错解析文件名时间戳
                items.append((parse_timestamp_ns(p.stem), p))  # 解析成功则加入列表
            except ValueError:  # 忽略非时间戳命名的辅助文件（如 config.json）
                continue  # 跳过当前文件
        items.sort(key=lambda item: item[0])  # 按整数纳秒时间戳升序排列
        return items  # 返回有序时间戳文件清单

    ref = _load_ts_files(HEAD_RAW_CHANNEL, ".jpg")
    if not include_head and len(ref) < 10:
        ref = _load_ts_files(LEFT_RAW_CHANNEL, ".jpg")
    if len(ref) < 10:
        raise ValueError(f"Incomplete raw episode channels in {ep_dir}.")
    ref_ns = np.array([ts for ts, _ in ref], dtype=np.int64)

    def aligned(channel: str) -> tuple[list[Path], np.ndarray]:
        stream = _load_ts_files(channel, ".json")
        if len(stream) < 10:
            raise ValueError(f"Incomplete raw episode channels in {ep_dir}.")
        st_ns = np.array([ts for ts, _ in stream], dtype=np.int64)
        pick = nearest_indices(ref_ns, st_ns)
        dt_ms = np.abs(st_ns[pick] - ref_ns).astype(np.float64) / NS_PER_MS
        return [stream[i][1] for i in pick], dt_ms

    data: dict[str, Any] = {"episode_dir": str(ep_dir), "n_frames": len(ref)}
    offsets = []
    for side, pose_ch, grip_ch, transform in (
        ("left", LEFT_POSE_CHANNEL, LEFT_GRIPPER_CHANNEL, T_pika_l_E),
        ("right", RIGHT_POSE_CHANNEL, RIGHT_GRIPPER_CHANNEL, T_pika_r_E),
    ):
        poses, pose_dt = aligned(pose_ch)
        grips, grip_dt = aligned(grip_ch)
        T_pe = get_pika_canonical_transform(side) if transform is None else validate_se3(transform)
        data[f"T_W_E{side[0]}"] = [pika_pose_to_canonical(load_pose_json_se3(p), side, T_pika_E=T_pe) for p in poses]
        data[f"g_{side[0]}_01"] = [clamp_gripper_m(load_gripper_json_distance_m(p), max_open_m=max_open_m) for p in grips]
        offsets.append((pose_dt, grip_dt))
    if not include_head:
        return data

    ph_paths, ph_dt_ms = aligned(HEAD_POSE_CHANNEL)
    (pl_dt_ms, gl_dt_ms), (pr_dt_ms, gr_dt_ms) = offsets
    hand_dt_ms = np.maximum(pl_dt_ms, pr_dt_ms)  # 取双手中更差的一侧作为每帧手部位姿同步误差
    sync_diagnostics = {  # 统计各流相对头摄主轴的同步抖动指标
        "max_head_sync_dt_ms": round(float(np.max(ph_dt_ms)), 3),  # 头部追踪最大同步误差（ms）
        "p95_head_sync_dt_ms": round(float(np.quantile(ph_dt_ms, 0.95)), 3),  # 头部追踪 95 分位同步误差（ms）
        "head_stale_frames_over_10ms": int(np.sum(ph_dt_ms > 10.0)),  # 头部同步误差超过 10 ms 的帧数
        "max_hand_sync_dt_ms": round(float(np.max(hand_dt_ms)), 3),  # 双手追踪最大同步误差（ms）
        "p95_hand_sync_dt_ms": round(float(np.quantile(hand_dt_ms, 0.95)), 3),  # 双手追踪 95 分位同步误差（ms）
        "hand_stale_frames_over_10ms": int(np.sum(hand_dt_ms > 10.0)),  # 双手同步误差超过 10 ms 的帧数
        "max_gripper_sync_dt_ms": round(float(np.max(np.maximum(gl_dt_ms, gr_dt_ms))), 3),  # 左右夹爪最大同步误差（ms）
        "note": (  # 说明原始时间轴含边界帧而导出脚本会做裁剪
            # 原始头摄时间轴包含双击停止和 Stage 1 10ms 同步门禁前后的边界帧
            "Raw head-camera timeline includes boundary/tail frames that pika_to_lerobot_pi05.py trims "
            "(double-click stop trim + Stage 1 10 ms high-rate sync/cadence gate, yielding 728/749 frames on episode3)."
        ),  # 结束备注字段
    }  # 结束同步诊断字典

    return {
        **data,
        "timestamps_s": ref_ns.astype(np.float64) / NS_PER_SEC,
        "head_image_paths": [path for _, path in ref],
        "intrinsics": load_camera_intrinsics(ep_dir / HEAD_RAW_CHANNEL / "config.json"),
        "head_sync_dt_ms": ph_dt_ms,
        "sync_diagnostics": sync_diagnostics,
        "T_W_head": [load_pose_json_se3(p) for p in ph_paths],
    }


def _load_raw_episode_with_head(
    episode_dir: Path,
    *,
    T_pika_l_E: np.ndarray | None = None,
    T_pika_r_E: np.ndarray | None = None,
    max_open_m: float = DEFAULT_PIKA_MAX_OPEN_M,
) -> dict[str, Any]:
    return load_aligned_poses(
        episode_dir, include_head=True, T_pika_l_E=T_pika_l_E, T_pika_r_E=T_pika_r_E, max_open_m=max_open_m
    )


def _build_synthetic_pika_sequence(n_frames: int = 120) -> dict[str, Any]:  # 构造离线合成双臂与头摄位姿序列用于自检
    """构造离线纯合成的双臂 + 头盔相机序列（仅用于显式 ``--offline-synthetic`` 模式）。"""
    ts = np.linspace(0.0, 4.0, n_frames)  # 在 [0, 4] s 内均匀采样 n_frames 个时刻（约 30 Hz）
    R_head_C = np.array(  # 定义头部追踪系到相机光学系的固定旋转矩阵（含 45° 俯仰）
        [  # 旋转矩阵行列表
            [0.0, 0.7071067811865476, 0.7071067811865476],  # 相机 X 在头系下的方向（含 cos45/sin45）
            [-1.0, 0.0, 0.0],  # 相机 Y 指向头系 -X
            [0.0, -0.7071067811865476, 0.7071067811865476],  # 相机光轴 Z 向前下方倾斜 45°
        ],  # 结束矩阵行
        dtype=np.float64,  # 双精度浮点以保证正交精度
    )  # 结束旋转矩阵构造
    T_head_C = make_se3(R_head_C, [0.08, 0.0, -0.02])  # 组合头部到相机外参（平移单位 m）

    T_W_head: list[np.ndarray] = []  # 存储合成世界系到头部位姿
    T_W_El: list[np.ndarray] = []  # 存储合成世界系到左手 E* 位姿
    T_W_Er: list[np.ndarray] = []  # 存储合成世界系到右手 E* 位姿
    g_l: list[float] = []  # 存储合成左手夹爪开度 [0, 1]
    g_r: list[float] = []  # 存储合成右手夹爪开度 [0, 1]
    for t in ts:  # 逐时刻生成平滑连续的头手协同运动
        R_h = rpy_to_rotmat(0.05 * math.sin(t), 0.08 * math.cos(t), 0.12 * math.sin(0.5 * t))  # 构造小幅周期性头部姿态（rad）
        T_Wh = make_se3(R_h, [0.05 * math.sin(t), 0.03 * math.cos(t), 1.50])  # 构造头部世界位姿（基准高度 1.50 m）
        T_WC = T_Wh @ T_head_C  # 计算当前帧相机光学系在世界系下的位姿
        p_c_l = np.array([-0.14 + 0.06 * math.sin(t), 0.06 + 0.04 * math.cos(t), 0.52 + 0.06 * math.sin(1.5 * t)])  # 左手相机系位置（位于前方约 0.52 m）
        p_c_r = np.array([0.14 - 0.06 * math.cos(t), 0.09 + 0.04 * math.sin(t), 0.49 + 0.05 * math.cos(1.5 * t)])  # 右手相机系位置（位于前方约 0.49 m）
        R_c_l = rpy_to_rotmat(0.2 * math.sin(t), 0.3 * math.cos(t), 0.4 * math.sin(0.7 * t))  # 左手相机系平滑旋转（rad）
        R_c_r = rpy_to_rotmat(-0.2 * math.cos(t), 0.25 * math.sin(t), -0.35 * math.cos(0.7 * t))  # 右手相机系平滑旋转（rad）
        T_W_head.append(T_Wh)  # 追加头部世界位姿
        T_W_El.append(validate_se3(T_WC @ make_se3(R_c_l, p_c_l)))  # 左手位姿变换回世界系并校验 SE(3)
        T_W_Er.append(validate_se3(T_WC @ make_se3(R_c_r, p_c_r)))  # 右手位姿变换回世界系并校验 SE(3)
        g_l.append(0.045 + 0.035 * math.sin(t))  # 生成 [0.010, 0.080] m 范围的左手夹爪物理开度波形
        g_r.append(0.045 - 0.035 * math.cos(t))  # 生成 [0.010, 0.080] m 范围的右手夹爪物理开度波形

    K = np.array([[393.5, 0.0, 320.0], [0.0, 392.5, 240.0], [0.0, 0.0, 1.0]], dtype=np.float64)  # 构造 640x480 合成针孔内参矩阵（px）
    D = np.zeros(5, dtype=np.float64)  # 使用 5 参数零畸变模型
    return {  # 返回与真实加载器同构的合成序列字典
        "n_frames": n_frames,  # 合成帧数
        "T_head_C": T_head_C,  # 合成头摄固定外参
        "T_W_head": T_W_head,  # 头部世界位姿序列
        "T_W_El": T_W_El,  # 左手 E* 世界位姿序列
        "T_W_Er": T_W_Er,  # 右手 E* 世界位姿序列
        "g_l_01": g_l,  # 左手夹爪归一化开度序列
        "g_r_01": g_r,  # 右手夹爪归一化开度序列
        "intrinsics": {"K": K, "D": D, "width": 640, "height": 480, "distortion_model": "plumb_bob"},  # 合成相机内参与分辨率元信息
    }  # 结束返回字典


__all__ = [  # 显式导出本模块的序列加载与合成函数
    "load_aligned_poses",
    "_build_synthetic_pika_sequence",  # 离线合成序列构造函数
    "_load_raw_episode_with_head",  # 原始头摄对齐序列加载函数
]  # 结束 __all__ 导出列表
