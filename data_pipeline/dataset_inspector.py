"""Pika 原始采集目录与 LeRobot v3 数据集自动识别、快速扫描与终端摘要格式化。"""

from __future__ import annotations

from dataclasses import dataclass
import json
import os
from pathlib import Path
import statistics
import struct
from typing import Any, Literal

from data_pipeline.raw_sync.channel_loader import (
    IGNORED_FILENAMES,
    discover_episode_dirs,
    read_episode_instruction,
)
from data_pipeline.raw_sync.models import (
    GRIPPER_CHANNELS,
    UMI_CAMERA_CHANNELS,
    UMI_EGO_CAMERA_CHANNELS,
    UMI_POSE_CHANNELS,
)
from data_pipeline.raw_sync.timestamp_cadence import NS_PER_SEC, parse_timestamp_ns
from data_pipeline.umi_strip.source_discovery import STRIPPABLE_EGO_STATE_FORMATS
from embodiment_specs import (
    HEAD_POSE_CHANNEL,
    HEAD_RAW_CHANNEL,
    LEFT_RAW_CHANNEL,
    RIGHT_RAW_CHANNEL,
)
from policy_contract import EXPECTED_GRIPPER_UNIT

PathKind = Literal[
    "raw_single_episode",
    "raw_dataset",
    "lerobot_v3",
    "collection_root",
    "unknown",
]

_CAMERA_ROLE_LABELS: dict[str, str] = {
    HEAD_RAW_CHANNEL: "头部彩色 [核心]",
    LEFT_RAW_CHANNEL: "左腕彩色 [核心]",
    RIGHT_RAW_CHANNEL: "右腕彩色 [核心]",
    "camera/color/pikaFisheyeCamera_h": "头部鱼眼 [附加]",
    "camera/color/pikaFisheyeCamera_l": "左腕鱼眼 [附加]",
    "camera/color/pikaFisheyeCamera_r": "右腕鱼眼 [附加]",
    "camera/depth/pikaDepthCamera_h": "头部深度 [附加]",
    "camera/depth/pikaDepthCamera_l": "左腕深度 [附加]",
    "camera/depth/pikaDepthCamera_r": "右腕深度 [附加]",
}

_PI05_CORE_CAMERAS = frozenset(UMI_EGO_CAMERA_CHANNELS)


@dataclass(frozen=True)
class CameraChannelSummary:
    channel: str
    stream_kind: str  # "color" | "depth" | "other"
    role: str
    is_pi05_core: bool
    episodes_present: int
    total_frames: int
    min_frames: int
    max_frames: int
    approx_fps: float | None
    resolution: tuple[int, int] | None


@dataclass(frozen=True)
class SensorChannelSummary:
    channel: str
    episodes_present: int
    total_samples: int
    approx_hz: float | None


@dataclass(frozen=True)
class RawEpisodeSummary:
    name: str
    path: str
    ref_frames: int
    duration_s: float | None
    color_cameras: tuple[str, ...]
    task_prompt: str | None


@dataclass(frozen=True)
class RawDatasetSummary:
    root: str
    name: str
    is_single_episode: bool
    inferred_mode: str  # "umi_ego" | "umi" | "incomplete"
    total_episodes: int
    total_frames: int
    min_episode_frames: int
    median_episode_frames: int
    max_episode_frames: int
    total_duration_s: float
    reference_channel: str | None
    camera_channels: tuple[CameraChannelSummary, ...]
    sensor_channels: tuple[SensorChannelSummary, ...]
    task_prompts: tuple[str, ...]
    episodes: tuple[RawEpisodeSummary, ...]
    conversion_ready: bool
    missing_for_conversion: tuple[str, ...]
    warnings: tuple[str, ...]


@dataclass(frozen=True)
class LeRobotDatasetSummary:
    root: str
    name: str
    codebase_version: str
    mode: str
    state_format: str | None
    virtual_camera_enabled: bool
    virtual_camera_mode: str | None
    total_episodes: int
    total_frames: int
    fps: float | None
    chunk_size: int | None
    cameras: tuple[dict[str, Any], ...]
    has_chunk_stats: bool
    calibration_fingerprint: str | None
    can_umi_strip: bool
    strip_block_reason: str | None


@dataclass(frozen=True)
class WorkspaceScanEntry:
    kind: Literal["raw_pika", "lerobot_v3"]
    name: str
    path: str
    episodes: int
    frames: int | None
    cameras_brief: str
    mode: str
    detail_tag: str


def _find_direct_episode_dirs(root: Path) -> list[Path]:
    if not root.is_dir() or (root / "camera").is_dir():
        return []
    try:
        return discover_episode_dirs(root)
    except FileNotFoundError:
        return []


def _is_lerobot_v3_dir(path: Path) -> bool:
    return (path / "meta" / "info.json").is_file()


def classify_path(path: Path | str) -> PathKind:
    """自动识别输入路径类型：单条 raw episode、raw 数据集、LeRobot v3 数据集或多数据集根目录。"""
    p = Path(path).expanduser().resolve()
    if not p.is_dir():
        return "unknown"
    if _is_lerobot_v3_dir(p):
        return "lerobot_v3"
    if (p / "camera").is_dir():
        return "raw_single_episode"
    if _find_direct_episode_dirs(p):
        return "raw_dataset"
    try:
        for child in p.iterdir():
            if not child.is_dir() or child.name.startswith("."):
                continue
            if _is_lerobot_v3_dir(child) or (child / "camera").is_dir() or _find_direct_episode_dirs(child):
                return "collection_root"
    except OSError:
        return "unknown"
    return "unknown"


def _probe_image_size(img_path: Path) -> tuple[int, int] | None:
    """无重依赖读取 PNG/JPEG 图像分辨率 (width, height)。"""
    try:
        with img_path.open("rb") as fh:
            head = fh.read(32)
            # PNG: 8-byte sig + IHDR chunk (width, height at offset 16..24)
            if len(head) >= 24 and head[:8] == b"\x89PNG\r\n\x1a\n" and head[12:16] == b"IHDR":
                w, h = struct.unpack(">II", head[16:24])
                return (int(w), int(h))
            # JPEG: scan SOF0..SOF15 markers (excluding DHT/DAC/JPG)
            if len(head) >= 2 and head[:2] == b"\xff\xd8":
                fh.seek(2)
                while True:
                    marker_prefix = fh.read(1)
                    if not marker_prefix:
                        break
                    if marker_prefix != b"\xff":
                        continue
                    marker = fh.read(1)
                    while marker == b"\xff":
                        marker = fh.read(1)
                    if not marker:
                        break
                    m = marker[0]
                    if m in (0xD8, 0xD9, 0x01) or (0xD0 <= m <= 0xD7):
                        continue
                    seg_len_raw = fh.read(2)
                    if len(seg_len_raw) < 2:
                        break
                    seg_len = struct.unpack(">H", seg_len_raw)[0]
                    if seg_len < 2:
                        break
                    if m in (0xC0, 0xC1, 0xC2, 0xC3, 0xC5, 0xC6, 0xC7, 0xC9, 0xCA, 0xCB, 0xCD, 0xCE, 0xCF):
                        sof = fh.read(5)
                        if len(sof) == 5:
                            h, w = struct.unpack(">HH", sof[1:5])
                            return (int(w), int(h))
                        break
                    fh.seek(seg_len - 2, os.SEEK_CUR)
    except OSError:
        return None
    return None


def _scan_timestamp_dir(ch_dir: Path) -> tuple[int, int | None, int | None, Path | None]:
    """快速扫描单个通道目录，返回 (有效文件数, 最早纳秒, 最晚纳秒, 首个样本路径)。"""
    count = 0
    min_ts: int | None = None
    max_ts: int | None = None
    first_file: Path | None = None
    try:
        with os.scandir(ch_dir) as it:
            for entry in it:
                if not entry.is_file() or entry.name in IGNORED_FILENAMES:
                    continue
                stem = os.path.splitext(entry.name)[0]
                try:
                    ts = parse_timestamp_ns(stem)
                except ValueError:
                    continue
                count += 1
                if first_file is None:
                    first_file = Path(entry.path)
                if min_ts is None or ts < min_ts:
                    min_ts = ts
                if max_ts is None or ts > max_ts:
                    max_ts = ts
    except OSError:
        return 0, None, None, None
    return count, min_ts, max_ts, first_file


def _discover_episode_channel_dirs(ep_dir: Path) -> tuple[list[tuple[str, Path]], list[str]]:
    """发现 episode 目录下的相机、定位、夹爪与 IMU 等通道目录（限定 3 层深度避免扫描百万文件）。"""
    found: list[tuple[str, Path]] = []
    warnings: list[str] = []
    scan_groups = (
        ("camera/color", 1),
        ("camera/depth", 1),
        ("localization/pose", 1),
        ("gripper/encoder", 1),
        ("imu/9axis", 1),
    )
    for rel_parent, _ in scan_groups:
        parent = ep_dir / rel_parent
        if not parent.is_dir():
            continue
        try:
            children = sorted(p for p in parent.iterdir() if p.is_dir())
        except OSError as exc:
            warnings.append(f"跳过不可读目录 {parent}: {exc.strerror or exc}")
            continue
        for child in children:
            found.append((f"{rel_parent}/{child.name}", child))
    return found, warnings


def inspect_raw_dataset(path: Path | str) -> RawDatasetSummary:
    """读取并汇总 Pika 原生采集数据信息（episodes、frames、各路相机与高频传感器）。"""
    root = Path(path).expanduser().resolve()
    kind = classify_path(root)
    if kind == "raw_single_episode":
        ep_dirs = [root]
        is_single = True
    elif kind == "raw_dataset":
        ep_dirs = _find_direct_episode_dirs(root)
        is_single = False
    else:
        raise ValueError(f"路径不是有效的 Pika 原始数据目录: {root}")

    cam_counts: dict[str, list[int]] = {}
    cam_durations: dict[str, list[float]] = {}
    cam_resolutions: dict[str, tuple[int, int] | None] = {}
    sensor_counts: dict[str, list[int]] = {}
    sensor_durations: dict[str, list[float]] = {}

    ep_summaries: list[RawEpisodeSummary] = []
    prompts_seen: list[str] = []
    warnings: list[str] = []

    for ep_dir in ep_dirs:
        ch_dirs, ep_warns = _discover_episode_channel_dirs(ep_dir)
        warnings.extend(ep_warns)

        ep_cam_counts: dict[str, int] = {}
        ep_cam_durs: dict[str, float] = {}
        ep_color_cams: list[str] = []

        for ch_name, ch_path in ch_dirs:
            cnt, min_ts, max_ts, sample_file = _scan_timestamp_dir(ch_path)
            if cnt == 0:
                continue
            dur_s = (max_ts - min_ts) / NS_PER_SEC if (min_ts is not None and max_ts is not None and max_ts > min_ts) else None
            if ch_name.startswith("camera/"):
                cam_counts.setdefault(ch_name, []).append(cnt)
                if dur_s is not None:
                    cam_durations.setdefault(ch_name, []).append(dur_s)
                    ep_cam_durs[ch_name] = dur_s
                if ch_name not in cam_resolutions and sample_file is not None:
                    cam_resolutions[ch_name] = _probe_image_size(sample_file)
                ep_cam_counts[ch_name] = cnt
                if ch_name.startswith("camera/color/"):
                    ep_color_cams.append(ch_name)
            else:
                sensor_counts.setdefault(ch_name, []).append(cnt)
                if dur_s is not None:
                    sensor_durations.setdefault(ch_name, []).append(dur_s)

        # Pick reference frame count for this episode (prefer left wrist depth color camera)
        ref_ch_ep = None
        for cand in (LEFT_RAW_CHANNEL, RIGHT_RAW_CHANNEL, HEAD_RAW_CHANNEL):
            if cand in ep_cam_counts:
                ref_ch_ep = cand
                break
        if ref_ch_ep is None and ep_color_cams:
            ref_ch_ep = ep_color_cams[0]
        ref_frames_ep = ep_cam_counts.get(ref_ch_ep, 0) if ref_ch_ep else 0
        dur_ep = ep_cam_durs.get(ref_ch_ep) if ref_ch_ep else None

        prompt = read_episode_instruction(ep_dir)
        if prompt and prompt not in prompts_seen:
            prompts_seen.append(prompt)

        ep_summaries.append(
            RawEpisodeSummary(
                name=ep_dir.name,
                path=str(ep_dir),
                ref_frames=ref_frames_ep,
                duration_s=round(dur_ep, 2) if dur_ep is not None else None,
                color_cameras=tuple(ep_color_cams),
                task_prompt=prompt,
            )
        )

    # Summarize cameras
    camera_summaries: list[CameraChannelSummary] = []
    for ch_name in sorted(cam_counts.keys()):
        counts = cam_counts[ch_name]
        durs = cam_durations.get(ch_name, [])
        total_f = sum(counts)
        total_d = sum(durs)
        approx_fps = round((total_f - len(durs)) / total_d, 2) if total_d > 0 and total_f > len(durs) else None
        stream_kind = "color" if ch_name.startswith("camera/color/") else ("depth" if ch_name.startswith("camera/depth/") else "other")
        camera_summaries.append(
            CameraChannelSummary(
                channel=ch_name,
                stream_kind=stream_kind,
                role=_CAMERA_ROLE_LABELS.get(ch_name, "其他相机"),
                is_pi05_core=ch_name in _PI05_CORE_CAMERAS,
                episodes_present=len(counts),
                total_frames=total_f,
                min_frames=min(counts),
                max_frames=max(counts),
                approx_fps=approx_fps,
                resolution=cam_resolutions.get(ch_name),
            )
        )

    # Summarize high-rate sensors
    sensor_summaries: list[SensorChannelSummary] = []
    for ch_name in sorted(sensor_counts.keys()):
        counts = sensor_counts[ch_name]
        durs = sensor_durations.get(ch_name, [])
        total_s = sum(counts)
        total_d = sum(durs)
        approx_hz = round((total_s - len(durs)) / total_d, 1) if total_d > 0 and total_s > len(durs) else None
        sensor_summaries.append(
            SensorChannelSummary(
                channel=ch_name,
                episodes_present=len(counts),
                total_samples=total_s,
                approx_hz=approx_hz,
            )
        )

    n_eps = len(ep_summaries)
    present_all_eps = {
        ch for ch, counts in {**cam_counts, **sensor_counts}.items() if len(counts) == n_eps
    }
    has_head_cam = HEAD_RAW_CHANNEL in cam_counts
    has_wrist_cams = all(ch in cam_counts for ch in UMI_CAMERA_CHANNELS)

    if has_head_cam and has_wrist_cams:
        inferred_mode = "umi_ego"
        required_for_conv = UMI_EGO_CAMERA_CHANNELS + UMI_POSE_CHANNELS + (HEAD_POSE_CHANNEL,) + GRIPPER_CHANNELS
    elif has_wrist_cams:
        inferred_mode = "umi"
        required_for_conv = UMI_CAMERA_CHANNELS + UMI_POSE_CHANNELS + GRIPPER_CHANNELS
    else:
        inferred_mode = "incomplete"
        required_for_conv = UMI_EGO_CAMERA_CHANNELS + UMI_POSE_CHANNELS + GRIPPER_CHANNELS

    missing = tuple(ch for ch in required_for_conv if ch not in present_all_eps)
    conversion_ready = (inferred_mode in ("umi_ego", "umi")) and len(missing) == 0

    ref_channel = None
    for cand in (LEFT_RAW_CHANNEL, RIGHT_RAW_CHANNEL, HEAD_RAW_CHANNEL):
        if cand in cam_counts:
            ref_channel = cand
            break

    ep_frame_list = [e.ref_frames for e in ep_summaries]
    total_frames = sum(ep_frame_list)
    total_dur = round(sum(e.duration_s or 0.0 for e in ep_summaries), 2)

    return RawDatasetSummary(
        root=str(root),
        name=root.name,
        is_single_episode=is_single,
        inferred_mode=inferred_mode,
        total_episodes=n_eps,
        total_frames=total_frames,
        min_episode_frames=min(ep_frame_list) if ep_frame_list else 0,
        median_episode_frames=int(round(statistics.median(ep_frame_list))) if ep_frame_list else 0,
        max_episode_frames=max(ep_frame_list) if ep_frame_list else 0,
        total_duration_s=total_dur,
        reference_channel=ref_channel,
        camera_channels=tuple(camera_summaries),
        sensor_channels=tuple(sensor_summaries),
        task_prompts=tuple(prompts_seen),
        episodes=tuple(ep_summaries),
        conversion_ready=conversion_ready,
        missing_for_conversion=missing,
        warnings=tuple(warnings),
    )


def inspect_lerobot_v3_dataset(path: Path | str) -> LeRobotDatasetSummary:
    """读取 LeRobot v3 数据集元数据与相机结构摘要。"""
    root = Path(path).expanduser().resolve()
    meta_dir = root / "meta"
    info_path = meta_dir / "info.json"
    if not info_path.is_file():
        raise FileNotFoundError(f"Missing meta/info.json under {root}")
    info = json.loads(info_path.read_text(encoding="utf-8"))
    deploy_path = meta_dir / "autolife_deploy_meta.json"
    deploy = json.loads(deploy_path.read_text(encoding="utf-8")) if deploy_path.is_file() else {}

    features = info.get("features", {}) if isinstance(info.get("features"), dict) else {}
    cameras: list[dict[str, Any]] = []
    for k, feat in features.items():
        if "images" in k and isinstance(feat, dict):
            f_info = feat.get("info", {}) if isinstance(feat.get("info"), dict) else {}
            cameras.append(
                {
                    "key": k,
                    "shape": feat.get("shape"),
                    "codec": f_info.get("video.codec"),
                    "fps": f_info.get("video.fps"),
                }
            )

    mode = str(deploy.get("mode") or ("umi" if len(cameras) == 2 else ("umi_ego" if len(cameras) >= 3 else "unknown")))
    state_format = deploy.get("expected_state_format")
    has_chunk_stats = (meta_dir / "pi05_chunk_anchored_stats.json").is_file()

    can_strip = False
    block_reason: str | None = None
    if info.get("codebase_version") != "v3.0":
        block_reason = f"codebase_version={info.get('codebase_version')!r}，仅支持 v3.0"
    elif mode != "umi_ego":
        block_reason = "当前已是 2 路纯 UMI 数据集，无需再次剥离" if mode == "umi" else f"mode={mode!r} 不支持 umi_strip"
    elif state_format not in STRIPPABLE_EGO_STATE_FORMATS:
        block_reason = f"expected_state_format={state_format!r} 不支持无损剥离"
    elif deploy.get("gripper_unit") != EXPECTED_GRIPPER_UNIT:
        block_reason = f"gripper_unit={deploy.get('gripper_unit')!r}（期望 {EXPECTED_GRIPPER_UNIT!r}，请重新导出 1:1 物理米数据集）"
    elif not has_chunk_stats:
        block_reason = "缺少 meta/pi05_chunk_anchored_stats.json"
    else:
        can_strip = True

    return LeRobotDatasetSummary(
        root=str(root),
        name=root.name,
        codebase_version=str(info.get("codebase_version", "unknown")),
        mode=mode,
        state_format=str(state_format) if state_format else None,
        virtual_camera_enabled=bool(deploy.get("virtual_camera_enabled", False)),
        virtual_camera_mode=str(deploy.get("virtual_camera_mode")) if deploy.get("virtual_camera_mode") else None,
        total_episodes=int(info.get("total_episodes", 0)),
        total_frames=int(info.get("total_frames", 0)),
        fps=float(info["fps"]) if "fps" in info and info["fps"] is not None else None,
        chunk_size=int(deploy["chunk_size"]) if "chunk_size" in deploy else None,
        cameras=tuple(cameras),
        has_chunk_stats=has_chunk_stats,
        calibration_fingerprint=deploy.get("calibration_fingerprint"),
        can_umi_strip=can_strip,
        strip_block_reason=block_reason,
    )


def scan_collection_root(root: Path | str) -> list[WorkspaceScanEntry]:
    """扫描包含多个子数据集的根目录，返回可选择的原始数据集与 LeRobot v3 清单。"""
    base = Path(root).expanduser().resolve()
    entries: list[WorkspaceScanEntry] = []
    for child in sorted(base.iterdir(), key=lambda p: p.name):
        if not child.is_dir() or child.name.startswith("."):
            continue
        ck = classify_path(child)
        if ck == "lerobot_v3":
            try:
                ds = inspect_lerobot_v3_dataset(child)
            except (OSError, ValueError, KeyError):
                continue
            cam_names = [c["key"].split(".")[-1] for c in ds.cameras]
            vc_tag = f"vc={ds.virtual_camera_mode}" if ds.virtual_camera_enabled else "no-vc"
            tag = f"{ds.state_format or '-'} | {vc_tag}"
            entries.append(
                WorkspaceScanEntry(
                    kind="lerobot_v3",
                    name=ds.name,
                    path=ds.root,
                    episodes=ds.total_episodes,
                    frames=ds.total_frames,
                    cameras_brief=f"{len(cam_names)}路 ({', '.join(cam_names)})",
                    mode=ds.mode,
                    detail_tag=tag,
                )
            )
        elif ck in ("raw_dataset", "raw_single_episode"):
            eps = [child] if ck == "raw_single_episode" else _find_direct_episode_dirs(child)
            sample_ep = eps[0]
            color_dir = sample_ep / "camera" / "color"
            color_names = sorted(p.name for p in color_dir.iterdir() if p.is_dir()) if color_dir.is_dir() else []
            core_cams = [c for c in color_names if f"camera/color/{c}" in _PI05_CORE_CAMERAS]
            mode = "umi_ego" if Path(HEAD_RAW_CHANNEL).name in core_cams else ("umi" if len(core_cams) == 2 else "raw")
            ref_ch = LEFT_RAW_CHANNEL
            total_frames = 0
            for ep in eps:
                cnt, _, _, _ = _scan_timestamp_dir(ep / ref_ch)
                total_frames += cnt
            entries.append(
                WorkspaceScanEntry(
                    kind="raw_pika",
                    name=child.name,
                    path=str(child),
                    episodes=len(eps),
                    frames=total_frames,
                    cameras_brief=f"{len(core_cams)}核心/{len(color_names)}彩色",
                    mode=mode,
                    detail_tag="Pika Raw 原始采集",
                )
            )
    return entries


def format_collection_table(root: Path | str, entries: list[WorkspaceScanEntry]) -> str:
    """将多数据集目录扫描结果格式化为终端编号清单。"""
    lines = [
        f"\n=== 扫描目录: {Path(root).expanduser().resolve()} (共发现 {len(entries)} 个数据集) ===",
        f"  {'#':>2s}  {'类型':11s}  {'名称':44s}  {'Episodes':>8s}  {'Frames':>8s}  {'相机':22s}  说明",
        "  " + "-" * 124,
    ]
    for idx, e in enumerate(entries, start=1):
        kind_tag = "[Pika Raw]" if e.kind == "raw_pika" else "[LeRobotV3]"
        f_str = str(e.frames) if e.frames is not None else "-"
        lines.append(
            f"  {idx:2d}  {kind_tag:11s}  {e.name[:44]:44s}  {e.episodes:8d}  {f_str:>8s}  {e.cameras_brief[:22]:22s}  {e.detail_tag}"
        )
    return "\n".join(lines)


def format_raw_summary(summary: RawDatasetSummary) -> str:
    """将 Pika 原始数据信息渲染为清晰易读的终端报告。"""
    mode_label = {
        "umi_ego": "3 路 UMI + Ego (头摄 + 左腕 + 右腕)",
        "umi": "2 路纯 UMI (左腕 + 右腕)",
        "incomplete": "通道不完整",
    }.get(summary.inferred_mode, summary.inferred_mode)

    lines = [
        "",
        "=" * 78,
        f"Pika 原始数据集信息摘要: {summary.name}",
        "=" * 78,
        f"  路径       : {summary.root}",
        f"  采集形态   : {mode_label}",
        f"  Episodes   : {summary.total_episodes} 条 ({summary.episodes[0].name} .. {summary.episodes[-1].name})"
        if summary.episodes
        else "  Episodes   : 0 条",
        (
            f"  Frames     : 共 {summary.total_frames:,} 帧 "
            f"(参考通道: {summary.reference_channel or 'N/A'} | "
            f"单集 min/med/max = {summary.min_episode_frames}/{summary.median_episode_frames}/{summary.max_episode_frames} | "
            f"估算总时长 {summary.total_duration_s:.1f} s)"
        ),
        f"  指令文本   : {', '.join(summary.task_prompts) if summary.task_prompts else '无（instructions.json 为空或 null，转换时可手动输入）'}",
        "",
        "  [相机通道信息]",
    ]
    if summary.camera_channels:
        for cam in summary.camera_channels:
            res_str = f"{cam.resolution[0]}x{cam.resolution[1]}" if cam.resolution else "N/A"
            fps_str = f"{cam.approx_fps:5.2f} Hz" if cam.approx_fps is not None else "  N/A  "
            lines.append(
                f"    - {cam.channel:34s} | {cam.role:14s} | "
                f"ep={cam.episodes_present:2d}/{summary.total_episodes:<2d} | "
                f"frames={cam.total_frames:6d} | {fps_str} | {res_str}"
            )
    else:
        lines.append("    (未发现任何相机通道)")

    lines.append("")
    lines.append("  [定位与夹爪高频通道]")
    if summary.sensor_channels:
        for sc in summary.sensor_channels:
            hz_str = f"{sc.approx_hz:6.1f} Hz" if sc.approx_hz is not None else "   N/A  "
            lines.append(
                f"    - {sc.channel:34s} | ep={sc.episodes_present:2d}/{summary.total_episodes:<2d} | "
                f"samples={sc.total_samples:7d} | {hz_str}"
            )
    else:
        lines.append("    (未发现高频定位/夹爪通道)")

    lines.append("")
    if summary.conversion_ready:
        lines.append("  [转换就绪] ✓ 通道齐全，可直接执行 pika raw -> lerobot V3 (inter_hand + 虚拟相机)")
    else:
        lines.append(f"  [转换就绪] ✗ 缺失必需通道: {', '.join(summary.missing_for_conversion)}")

    if summary.warnings:
        lines.append("  [告警]")
        for w in summary.warnings[:5]:
            lines.append(f"    ! {w}")
    lines.append("=" * 78)
    return "\n".join(lines)


def format_lerobot_summary(summary: LeRobotDatasetSummary) -> str:
    """将 LeRobot v3 数据集信息渲染为终端报告。"""
    vc_desc = (
        f"已启用 ({summary.virtual_camera_mode})"
        if summary.virtual_camera_enabled
        else "未启用"
    )
    lines = [
        "",
        "=" * 78,
        f"LeRobot v3 数据集信息摘要: {summary.name}",
        "=" * 78,
        f"  路径           : {summary.root}",
        f"  版本 / 模式    : {summary.codebase_version} / {summary.mode}",
        f"  状态契约       : {summary.state_format or 'N/A'}",
        f"  虚拟相机       : {vc_desc}",
        f"  Episodes       : {summary.total_episodes} 条",
        f"  Frames         : {summary.total_frames:,} 帧 (fps={summary.fps or 'N/A'}, chunk_size={summary.chunk_size or 'N/A'})",
        f"  块锚定统计     : {'✓ 存在' if summary.has_chunk_stats else '✗ 缺失'}",
        f"  标定指纹       : {summary.calibration_fingerprint or 'N/A'}",
        "",
        "  [相机通道]",
    ]
    for cam in summary.cameras:
        lines.append(
            f"    - {cam['key']:38s} | shape={cam.get('shape')} | codec={cam.get('codec') or 'N/A'} | fps={cam.get('fps') or 'N/A'}"
        )
    lines.append("")
    if summary.can_umi_strip:
        lines.append("  [umi_strip 状态] ✓ 可无损剥离为 2 路纯 UMI 数据集")
    else:
        lines.append(f"  [umi_strip 状态] - {summary.strip_block_reason}")
    lines.append("=" * 78)
    return "\n".join(lines)


__all__ = [
    "CameraChannelSummary",
    "LeRobotDatasetSummary",
    "PathKind",
    "RawDatasetSummary",
    "RawEpisodeSummary",
    "SensorChannelSummary",
    "WorkspaceScanEntry",
    "classify_path",
    "format_collection_table",
    "format_lerobot_summary",
    "format_raw_summary",
    "inspect_lerobot_v3_dataset",
    "inspect_raw_dataset",
    "scan_collection_root",
]
