"""Stage 3 动作核验的原始双臂序列对齐。"""

from __future__ import annotations  # 延迟解析类型注解以支持前向引用与联合类型

from pathlib import Path  # 跨平台路径解析与目录遍历
from typing import Any  # 通用类型标注

import numpy as np  # 数值数组与时间戳对齐运算

from data_pipeline.raw_sync import load_gripper_json_distance_m, nearest_indices, parse_timestamp_ns
from embodiment_specs import (
    HEAD_RAW_CHANNEL,
    LEFT_GRIPPER_CHANNEL,
    LEFT_POSE_CHANNEL,
    LEFT_RAW_CHANNEL,
    RIGHT_GRIPPER_CHANNEL,
    RIGHT_POSE_CHANNEL,
    pika_pose_to_canonical,
)
from gripper_mapping import DEFAULT_PIKA_MAX_OPEN_M, clamp_gripper_m
from se3_math import validate_se3
from spatial_calibration import load_pose_json_se3
from verification.stage_audits.se3_arc_audit import get_pika_canonical_transform


def load_aligned_poses(  # 按头摄 30Hz 纳秒时间轴对齐加载单条原始录制 episode
    episode_dir: Path,  # 原始录制 episode 根目录
    *,  # 强制后续参数使用关键字传参
    T_pika_l_E: np.ndarray | None = None,  # 可选的左手 Pika->E* 标定外参覆盖
    T_pika_r_E: np.ndarray | None = None,  # 可选的右手 Pika->E* 标定外参覆盖
    max_open_m: float = DEFAULT_PIKA_MAX_OPEN_M,  # 夹爪满开物理距离（m）
) -> dict[str, Any]:  # 返回对齐后的位姿、夹爪、图像路径与同步诊断字典
    """按头摄或左腕 RGB 时间轴对齐双腕和夹爪。"""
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
    if len(ref) < 10:
        ref = _load_ts_files(LEFT_RAW_CHANNEL, ".jpg")
    if len(ref) < 10:
        raise ValueError(f"Incomplete raw episode channels in {ep_dir}.")
    ref_ns = np.array([ts for ts, _ in ref], dtype=np.int64)

    def aligned(channel: str) -> list[Path]:
        stream = _load_ts_files(channel, ".json")
        if len(stream) < 10:
            raise ValueError(f"Incomplete raw episode channels in {ep_dir}.")
        st_ns = np.array([ts for ts, _ in stream], dtype=np.int64)
        pick = nearest_indices(ref_ns, st_ns)
        return [stream[i][1] for i in pick]

    data: dict[str, Any] = {"episode_dir": str(ep_dir), "n_frames": len(ref)}
    for side, pose_ch, grip_ch, transform in (
        ("left", LEFT_POSE_CHANNEL, LEFT_GRIPPER_CHANNEL, T_pika_l_E),
        ("right", RIGHT_POSE_CHANNEL, RIGHT_GRIPPER_CHANNEL, T_pika_r_E),
    ):
        poses = aligned(pose_ch)
        grips = aligned(grip_ch)
        T_pe = get_pika_canonical_transform(side) if transform is None else validate_se3(transform)
        data[f"T_W_E{side[0]}"] = [pika_pose_to_canonical(load_pose_json_se3(p), side, T_pika_E=T_pe) for p in poses]
        data[f"g_{side[0]}_01"] = [clamp_gripper_m(load_gripper_json_distance_m(p), max_open_m=max_open_m) for p in grips]
    return data


__all__ = ["load_aligned_poses"]
