"""双臂桌面状态、原始数据重算和双腕视频剥离契约核验。"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from policy_contract import (
    CANONICAL_TABLE_STATE_FORMAT,
    EXPECTED_CAMERA_FEATURE_MAP_BY_MODE,
    EXPECTED_EMPTY_CAMERAS_BY_MODE,
    EXPECTED_STATE_FORMAT_BY_MODE,
    HEAD_CAM_KEY,
    LEFT_WRIST_CAM_KEY,
    RIGHT_WRIST_CAM_KEY,
    VALID_STATE_MODES,
)
from verification.dataset_checks import (
    check_dataset_counts, dataset_gripper_limit, load_lerobot_parquet_episodes_strict, load_verified_capture_table, read_audit_metadata,
)
from verification.e2e_sim.dataset_episode_loader import build_synthetic_e2e_episode, load_raw_episode_aligned_to_exporter
from verification.external_isolation import load_pika_exporter_module
from verification.paths import PIKA_EXPORTER
from verification.stage_audits.state_parquet_checks import (
    check_state_manifest_metadata, evaluate_table_episodes, verify_state_stats_recompute,
)


def verify_exporter_parity(
    pika_exporter_path: Path,
    *,
    raw_episode_dir: Path | None = None,
    deploy_meta: dict[str, Any] | None = None,
    T_world_from_table: np.ndarray | None = None,
    first_episode: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """同一组双手轨迹在两种图像配置下须生成相同的状态和动作。"""
    mod = load_pika_exporter_module(pika_exporter_path)
    syn = build_synthetic_e2e_episode(n_frames=40)
    raw = syn["raw_aligned"]
    max_diff = 0.0
    for mode in VALID_STATE_MODES:
        states, actions, _ = mod.compute_pi05_segment_state_action(
            raw["T_W_pika_left"], raw["T_W_pika_right"], syn["states"][:, 9], syn["states"][:, 19],
            mode=mode, T_world_from_table=syn["T_world_from_table"],
        )
        for actual, expected in ((states, syn["states"]), (actions, syn["actions"])):
            max_diff = max(max_diff, float(np.max(np.abs(actual - expected))))
        meta = mod.build_autolife_deploy_meta(
            mode=mode, fps=30, chunk_size=50, camera_feature_map=EXPECTED_CAMERA_FEATURE_MAP_BY_MODE[mode],
            table_fingerprint="0" * 64,
        )
        if meta["expected_state_format"] != CANONICAL_TABLE_STATE_FORMAT:
            raise ValueError(f"Unexpected exporter state format for {mode!r}")
    report: dict[str, Any] = {
        "status": "PASS" if max_diff < 1e-6 else "FAIL",
        "exporter_path": str(pika_exporter_path),
        "synthetic_max_abs_diff": max_diff,
    }
    if raw_episode_dir is not None:
        if deploy_meta is None or first_episode is None or T_world_from_table is None:
            raise ValueError("Raw source comparison requires a dataset and its deployment metadata.")
        source = load_raw_episode_aligned_to_exporter(
            raw_episode_dir, deploy_meta=deploy_meta, exporter_path=pika_exporter_path,
            T_world_from_table=T_world_from_table,
        )
        report["raw_frames_checked"] = source["n_frames"]
        for key in ("states", "actions"):
            expected = source[f"recomputed_{key}_f32"]
            observed = first_episode[key]
            diff = float(np.max(np.abs(observed - expected))) if expected.shape == observed.shape else None
            report[f"parquet_ep0_{key}_max_abs_diff"] = diff
            if diff is None or not diff < 1e-6:
                report["status"] = "FAIL"
    return report


def verify_lerobot_state_and_umi_ablation(  # 门禁 4 主入口：验收 Parquet 状态、统计量、纯 UMI 消融与导出器对齐
    dataset_dir: Path,  # 待验收 LeRobot 数据集根目录
    *,  # 强制后续选项以关键字参数传递
    raw_episode_dir: Path | None = None,  # 可选真实原始 episode 目录
    pika_exporter_path: Path | None = PIKA_EXPORTER,  # 可选外部 Pika 导出器脚本（None 时跳过对拍）
) -> dict[str, Any]:  # 返回门禁 4 完整验收报告字典
    """门禁 4：核验 20D LeRobot Parquet ``observation.state``、dtype/列宽、统计量重算、纯 UMI 消融与导出器对齐。"""
    if raw_episode_dir is not None and pika_exporter_path is None:
        raise ValueError("Raw source comparison requires pika_exporter_path.")
    ds = Path(dataset_dir).resolve()  # 解析数据集目录的规范绝对路径
    if not ds.is_dir():  # 检查数据集目录存在性（fail-fast）
        raise FileNotFoundError(f"LeRobot dataset directory not found: {ds}")  # 数据集目录不存在时直接报错
    if raw_episode_dir is not None and not Path(raw_episode_dir).resolve().is_dir():  # 检查已传入原始目录是否存在
        raise FileNotFoundError(f"Raw episode directory not found: {Path(raw_episode_dir).resolve()}")  # 缺失时抛 FileNotFoundError
    if pika_exporter_path is not None and not Path(pika_exporter_path).resolve().is_file():  # 检查已传入导出器脚本是否存在
        raise FileNotFoundError(f"Pika exporter script not found: {Path(pika_exporter_path).resolve()}")  # 缺失时抛 FileNotFoundError

    # 解析并校验 meta 目录下三份清单文件（info、deploy_meta、chunk_stats）的契约完整性
    info, deploy_meta, chunk_stats, features, mode, state_schema_ok, state_dtype, action_dtype, manifest_mismatches = (
        check_state_manifest_metadata(*read_audit_metadata(ds))
    )
    stats_meta = chunk_stats.get("_meta") if isinstance(chunk_stats.get("_meta"), dict) else {}  # 安全提取统计文件 _meta 字典

    pq_loaded = load_lerobot_parquet_episodes_strict(ds)  # 严格读取所有 Parquet 分片并校验列宽与索引
    manifest_mismatches.extend(pq_loaded["schema_mismatches"])  # 合并 Parquet schema 错误到清单失配列表
    arrow_to_info = {"float": "float32", "halffloat": "float16", "double": "float64"}  # PyArrow 浮点类型名到 info.json 名称映射
    actual_state_dtypes = [arrow_to_info.get(dt, dt) for dt in pq_loaded["state_arrow_dtypes"]]  # 规范化实际 state 元素 dtype 列表
    actual_action_dtypes = [arrow_to_info.get(dt, dt) for dt in pq_loaded["action_arrow_dtypes"]]  # 规范化实际 action 元素 dtype 列表
    for col_name, decl_dt, actual_dts in (  # 逐列核对 Parquet 实际元素 dtype 与 info.json 声明一致
        ("observation.state", state_dtype, actual_state_dtypes),  # 状态列 dtype 对齐项
        ("action", action_dtype, actual_action_dtypes),  # 动作列 dtype 对齐项
    ):
        if decl_dt in ("float32", "float64") and actual_dts and actual_dts != [decl_dt]:  # 仅在声明合法且存在分片时判异
            # 记录实际 Parquet 列 dtype 与 info.json 声明值不匹配详情
            manifest_mismatches.append(f"Parquet {col_name} dtype {actual_dts} != info.json declared dtype {decl_dt!r}")

    episodes = pq_loaded["episodes"]  # 提取切分后的连续 episode 数据列表
    if not episodes:  # 未加载到有效 20D episode 时提前返回失败报告
        return {  # 构造空数据集失败摘要（跳过统计与导出器校验）
            "status": "FAIL",  # 门禁 4 整体失败
            "dataset_dir": str(ds),  # 被检数据集规范路径
            "mode": mode,  # 元数据推断或默认的模式
            "expected_state_format": deploy_meta.get("expected_state_format"),  # 声明的预期状态格式
            "state_schema_matches_20d": False,  # schema 校验未通过
            "manifest_contract_passed": False,
            "table_poses_match": False,  # 清单契约失败
            "manifest_mismatches": manifest_mismatches or ["No valid 20D episodes in Parquet dataset"],  # 汇总失败原因
            "num_episodes": 0,  # 有效段数为 0
            "total_frames": 0,  # 有效总帧数为 0
            "state_stats_recompute_passed": False,  # 统计量重算未执行视作未通过
            "state_stats_max_abs_diffs": {},  # 置空统计量误差字典
            "state_stats_mismatches": ["Parquet schema invalid; stats check skipped"],  # 记录跳过统计校验的原因
            "episodes": [],  # 返回空 episode 摘要列表
            "pure_umi_ablation_slice": {"status": "FAIL"},  # 纯 UMI 消融切片直接判失败
            "pika_exporter_parity": {"status": "SKIPPED"},  # 无有效 Parquet 数据时跳过导出器对拍
        }

    total_frames = check_dataset_counts(info, stats_meta, episodes, manifest_mismatches)
    max_open_m = dataset_gripper_limit(deploy_meta, manifest_mismatches)
    table = None
    try:
        table = load_verified_capture_table(ds)
    except (OSError, ValueError, KeyError, TypeError, AttributeError, IndexError) as exc:
        manifest_mismatches.append(f"Table export: {exc}")
    manifest_ok = not manifest_mismatches
    stats_ok, stat_diffs, stats_mismatches = verify_state_stats_recompute(episodes, total_frames, chunk_stats)  # 全量重算并核验状态统计量
    parquet_ok, ep_summaries = evaluate_table_episodes(episodes, max_open_m=max_open_m)

    cam_keys_present = sorted(k for k in features if k.startswith("observation.images."))  # 提取 info.json 中声明的全部相机键
    cam_keys_after_strip = [k for k in cam_keys_present if k != HEAD_CAM_KEY]  # 模拟纯 UMI 消融剥离头戴相机键
    umi_empty_cameras = 3 - len(cam_keys_after_strip)  # 基于三相机槽位计算剥离后空相机占位数量
    umi_slice_ok = (  # 校验纯 UMI 消融切片相机集合、空位与近机器精度几何误差
        cam_keys_after_strip == [LEFT_WRIST_CAM_KEY, RIGHT_WRIST_CAM_KEY]  # 剥离后必须仅剩左右腕两路相机
        and umi_empty_cameras == EXPECTED_EMPTY_CAMERAS_BY_MODE["umi"]  # 空相机数量须符合纯 UMI 契约
        and table is not None and parquet_ok
    )

    exporter_check: dict[str, Any] = {"status": "SKIPPED"}
    if pika_exporter_path is not None and manifest_ok:
        exporter_check = verify_exporter_parity(
            pika_exporter_path, raw_episode_dir=raw_episode_dir, deploy_meta=deploy_meta, first_episode=episodes[0],
            T_world_from_table=table,
        )
        parquet_ok = parquet_ok and exporter_check["status"] == "PASS"

    return {  # 返回门禁 4 完整验收报告
        "status": "PASS" if (manifest_ok and stats_ok and parquet_ok and umi_slice_ok) else "FAIL",  # 四大子项全通过方为 PASS
        "dataset_dir": str(ds),  # 被检数据集规范路径
        "mode": mode,  # 数据集状态模式
        "expected_state_format": deploy_meta.get("expected_state_format"),  # 声明的状态格式标识
        "state_schema_matches_20d": state_schema_ok,  # info.json 状态 schema 是否符合 20D 规范
        "parquet_state_dtypes": actual_state_dtypes,  # Parquet state 列实际元素 dtype
        "parquet_action_dtypes": actual_action_dtypes,  # Parquet action 列实际元素 dtype
        "manifest_contract_passed": manifest_ok,
        "table_poses_match": table is not None,  # 清单与索引契约是否全部通过
        "manifest_mismatches": manifest_mismatches,  # 清单与 schema 失配明细列表
        "num_episodes": len(episodes),  # 实际检验的 episode 数量
        "total_frames": total_frames,  # 实际检验的总帧数
        "state_stats_recompute_passed": stats_ok,  # 统计量重算对比是否通过
        "state_stats_max_abs_diffs": stat_diffs,  # 各统计量（min/max/mean/std/q01/q99）最大绝对差
        "state_stats_mismatches": stats_mismatches,  # 统计量校验失配明细列表
        "episodes": ep_summaries,  # 逐 episode 几何与夹爪验收摘要
        "pure_umi_ablation_slice": {  # 纯 UMI 消融切片验收子报告
            "status": "PASS" if umi_slice_ok else "FAIL",  # 消融切片总判定
            "expected_state_format": EXPECTED_STATE_FORMAT_BY_MODE["umi"],  # 纯 UMI 预期状态格式
            "camera_keys_before_strip": cam_keys_present,  # 剥离头戴相机前的相机键列表
            "camera_keys_after_strip": cam_keys_after_strip,  # 剥离头戴相机后的相机键列表
            "empty_cameras": umi_empty_cameras,  # 剥离后空相机占位槽位数
        },
        "pika_exporter_parity": exporter_check,  # 外部 Pika 导出器对拍子报告
    }
