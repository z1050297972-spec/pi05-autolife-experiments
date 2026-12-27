"""Stage 4 Gate 4 与全流程门禁总编排：导出器双模式对齐与四大门禁总汇总。"""

from __future__ import annotations  # 延迟解析类型注解以支持前向引用与新式联合类型

import math  # 提供有限值判定等基础数学函数
from pathlib import Path  # 统一处理跨平台文件路径与解析
from typing import Any  # 通用类型注解占位符

import numpy as np  # 数值数组拼接、差分与误差统计

from embodiment_specs import HEAD_RAW_CHANNEL, validate_gripper_ref
from gripper_mapping import DEFAULT_PIKA_MAX_OPEN_M, clamp_gripper_m
from policy_contract import (
    CANONICAL_INTER_HAND_STATE_FORMAT,
    EXPECTED_CAMERA_FEATURE_MAP_BY_MODE,
    EXPECTED_EMPTY_CAMERAS_BY_MODE,
    EXPECTED_GRIPPER_UNIT,
    EXPECTED_STATE_FORMAT_BY_MODE,
    HEAD_CAM_KEY,
    LEFT_WRIST_CAM_KEY,
    RIGHT_WRIST_CAM_KEY,
    STATE_20D_NAMES,
    StateMode,
    encode_pika_state_20d,
    unpack_state_20d,
)
from se3_math import invert_se3, se3_error
from verification.dataset_checks import check_dataset_counts, dataset_gripper_limit, first_export_segment, read_audit_metadata
from verification.external_isolation import DEFAULT_ROBOT_SAFETY_PATH, load_pika_exporter_module
from virtual_camera import load_ego_extrinsics_se3
from verification.paths import (  # 导入验证流程依赖的默认资产与脚本路径
    DEFAULT_LEROBOT_DATASET,
    DEFAULT_RAW_EPISODE,
    HANDEYE_YAML,  # 默认手眼标定外参 YAML 路径
    LIVE_SNAPSHOT_EEF_JSON,  # 默认真机实时末端位姿快照 JSON 路径
    LIVE_SNAPSHOT_JOINTS_JSON,  # 默认真机实时关节角快照 JSON 路径
    PIKA_EXPORTER,  # 默认外部 Pika 数据导出器脚本路径
    URDF_PATH,  # 默认 AutoLife 机器人 URDF 模型路径
)
from verification.stage_audits.state_gate1_invariance import (  # 导入门禁 1 验收函数
    verify_frame_invariance_and_roundtrip,  # 检验坐标系不变性与 20D 编码往返精度
)
from verification.stage_audits.state_gate2_head_fk import (  # 导入门禁 2 验收函数
    verify_autolife_head_camera_and_live_snapshot,  # 检验头部相机正运动学与真机实时快照
)
from verification.stage_audits.state_gate3_reprojection import (  # 导入门禁 3 验收函数
    _verify_synthetic_episode_reprojection_and_chest_mapping,  # 离线合成序列的重投影与胸部映射校验
    verify_real_episode_reprojection_and_chest_mapping,  # 真实 episode 的重投影与胸部映射校验
)
from verification.stage_audits.state_parquet_checks import (  # 导入门禁 4 Parquet 与统计校验辅助
    check_state_manifest_metadata,  # 校验 info/deploy_meta/stats 三份清单契约
    evaluate_episodes_and_umi_slice,  # 逐 episode 检验几何闭合与纯 UMI 消融误差
    load_lerobot_parquet_episodes_strict as _load_lerobot_parquet_episodes_strict,  # 严格读取 Parquet 并检查 schema/段序
    verify_state_stats_recompute,  # 重算全量状态统计量并与落盘 JSON 比对
)
from verification.stage_audits.state_sequence_loader import (  # 导入序列构造与加载函数
    _build_synthetic_pika_sequence,  # 构造离线验证用合成 Pika 双臂与头部序列
    _load_raw_episode_with_head,  # 加载含头部相机位姿的真实原始 episode
)


def _verify_pika_exporter_parity(  # 核验外部 Pika 导出器与本地 20D 状态编解码及 Parquet 的一致性
    *,  # 强制后续参数以关键字形式传入
    pika_exporter_path: Path,  # 外部导出器脚本路径
    episodes: list[dict[str, Any]],  # 已严格读取的 Parquet episode 列表
    mode: StateMode,  # 当前数据集的状态模式（umi 或 umi_ego）
    inter_hand: bool,
    raw_episode_dir: Path | None,  # 真实原始 episode 目录（None 时走合成序列）
    handeye_yaml: Path | None,  # 手眼标定外参 YAML（umi_ego 真实模式必需）
) -> tuple[bool, dict[str, Any]]:  # 返回总体通过标志与详细比对结果字典
    exp_path = Path(pika_exporter_path).resolve()  # 解析导出器脚本的规范绝对路径
    mod = load_pika_exporter_module(exp_path)
    parquet_ep0_diff: float | None = None
    parquet_ep0_mismatch_reason: str | None = None
    ep0_ok = True
    world_vs_cam_umi_max_pos_m = 0.0
    world_vs_cam_umi_max_rot_deg = 0.0

    if raw_episode_dir is not None:
        ep_dir = Path(raw_episode_dir).resolve()

        plan_mode = "umi_ego" if (mode == "umi_ego" or handeye_yaml is not None) else "umi"
        include_head = handeye_yaml is not None and (mode == "umi" or not inter_hand)
        T_pl, T_pr, gl_m, gr_m, T_ph = first_export_segment(mod, ep_dir, plan_mode, include_head=include_head)
        T_hC_use = load_ego_extrinsics_se3(handeye_yaml) if include_head else None
    else:
        syn = _build_synthetic_pika_sequence(n_frames=40)
        T_hC_use, T_pl, T_pr, T_ph = syn["T_head_C"], syn["T_W_El"], syn["T_W_Er"], syn["T_W_head"]
        gl_m = [float(g) for g in syn["g_l_01"]]
        gr_m = [float(g) for g in syn["g_r_01"]]

    exp_st_umi, _, _ = mod.compute_pi05_segment_state_action(T_pl, T_pr, gl_m, gr_m, mode="umi")
    ours_umi = np.vstack([
        encode_pika_state_20d(T_pl[t], clamp_gripper_m(gl_m[t]), T_pr[t], clamp_gripper_m(gr_m[t]), mode="umi")
        for t in range(len(T_pl))
    ]).astype(np.float32)

    if T_ph is not None and T_hC_use is not None:
        exp_st_ego: np.ndarray | None = mod.compute_pi05_segment_state_action(
            T_pl, T_pr, gl_m, gr_m, mode="umi_ego", T_W_head=T_ph, T_head_from_C=T_hC_use
        )[0]
        ours_ego = np.vstack([
            encode_pika_state_20d(
                T_pl[t], clamp_gripper_m(gl_m[t]), T_pr[t], clamp_gripper_m(gr_m[t]),
                mode="umi_ego", T_W_head=T_ph[t], T_head_C=T_hC_use,
            )
            for t in range(len(T_pl))
        ]).astype(np.float32)

        ego_max_diff: float | None = float(np.max(np.abs(ours_ego.astype(np.float64) - exp_st_ego.astype(np.float64))))
        for t in range(len(T_pl)):
            u_ego_t, u_umi_t = unpack_state_20d(exp_st_ego[t]), unpack_state_20d(exp_st_umi[t])

            eh = se3_error(u_umi_t["right"][0], invert_se3(u_ego_t["left"][0]) @ u_ego_t["right"][0])
            world_vs_cam_umi_max_pos_m = max(world_vs_cam_umi_max_pos_m, eh["pos_err_m"])
            world_vs_cam_umi_max_rot_deg = max(world_vs_cam_umi_max_rot_deg, eh["rot_err_deg"])
    else:
        exp_st_ego, ego_max_diff = None, None

    if raw_episode_dir is not None:
        exp_target = exp_st_umi if inter_hand or mode == "umi" else exp_st_ego
        assert exp_target is not None
        ep0_matches = [ep for ep in episodes if ep["episode_index"] == 0]
        if not ep0_matches:
            ep0_ok, parquet_ep0_mismatch_reason = False, "Missing episode_index == 0 in Parquet dataset"
        elif ep0_matches[0]["n_frames"] != len(exp_target):
            ep0_ok = False
            parquet_ep0_mismatch_reason = (
                f"Frame count mismatch: Parquet ep0 has {ep0_matches[0]['n_frames']} frames "
                f"vs exporter {len(exp_target)} frames (mode={mode})"
            )
        else:
            raw_diff = float(np.max(np.abs(ep0_matches[0]["states"] - exp_target.astype(np.float64))))
            if not math.isfinite(raw_diff):
                ep0_ok, parquet_ep0_mismatch_reason = False, "Parquet ep0 contains non-finite values (NaN/Inf)"
            else:
                parquet_ep0_diff = raw_diff
                ep0_ok = raw_diff < 1e-6
                if not ep0_ok:

                    parquet_ep0_mismatch_reason = f"Parquet ep0 vs exporter ({mode}) max abs diff {raw_diff:.3e} >= 1e-6"

    umi_deploy_meta = mod.build_autolife_deploy_meta(
        mode="umi", fps=30, chunk_size=50, handeye_yaml=None,
        pika_left_offset_m=(0.0, 0.0, 0.0), pika_right_offset_m=(0.0, 0.0, 0.0),
        pika_offset_calibrated=False, max_open_m=DEFAULT_PIKA_MAX_OPEN_M,
        camera_feature_map=EXPECTED_CAMERA_FEATURE_MAP_BY_MODE["umi"],
    )
    umi_meta_ok = (
        umi_deploy_meta.get("expected_state_format") == EXPECTED_STATE_FORMAT_BY_MODE["umi"]
        and umi_deploy_meta.get("mode") == "umi"
        and umi_deploy_meta.get("gripper_unit") == EXPECTED_GRIPPER_UNIT
        and HEAD_RAW_CHANNEL not in umi_deploy_meta.get("camera_feature_map", {})
    )

    umi_max_diff = float(np.max(np.abs(ours_umi.astype(np.float64) - exp_st_umi.astype(np.float64))))  # 计算纯 umi 本地与导出器最大绝对差
    exp_ok = (  # 汇总导出器一致性全部子判据
        (ego_max_diff is None or ego_max_diff < 1e-6)  # 若执行了 umi_ego 对拍则要求最大误差 < 1e-6
        and umi_max_diff < 1e-6  # 纯 umi 对拍最大绝对误差须 < 1e-6
        and world_vs_cam_umi_max_pos_m < 1e-6  # 双臂相对位姿平移一致性误差须 < 1e-6 米
        and world_vs_cam_umi_max_rot_deg < 1e-4  # 双臂相对位姿旋转一致性误差须 < 1e-4 度
        and ep0_ok  # 真实数据第 0 段 Parquet 对拍须通过
        and umi_meta_ok  # 纯 umi 部署元数据契约须通过
    )
    return exp_ok, {  # 返回总判定标志及结构化导出器对拍报告
        "status": "PASS" if exp_ok else "FAIL",  # 导出器一致性状态标签
        "exporter_path": str(exp_path),  # 实际加载的导出器规范路径
        "frames_checked": len(T_pl),  # 参与比对的总帧数
        "umi_ego_max_abs_diff_f32": ego_max_diff,  # umi_ego 模式 float32 状态最大绝对差
        "umi_max_abs_diff_f32": umi_max_diff,  # 纯 umi 模式 float32 状态最大绝对差
        "world_vs_camera_umi_inter_hand_max_pos_err_m": world_vs_cam_umi_max_pos_m,  # 跨系双臂相对平移最大误差（米）
        "world_vs_camera_umi_inter_hand_max_rot_err_deg": world_vs_cam_umi_max_rot_deg,  # 跨系双臂相对旋转最大误差（度）
        "parquet_ep0_vs_recomputed_max_abs_diff": parquet_ep0_diff,  # Parquet 第 0 段与导出器重算值最大绝对差
        "parquet_ep0_mismatch_reason": parquet_ep0_mismatch_reason,  # 第 0 段失配原因（通过时为 None）
        "umi_deploy_meta_expected_state_format": umi_deploy_meta.get("expected_state_format"),  # 导出器生成的纯 umi 状态格式字段
        "umi_deploy_meta_contract_ok": umi_meta_ok,  # 纯 umi 部署元数据契约检查是否通过
    }


def verify_lerobot_state_and_umi_ablation(  # 门禁 4 主入口：验收 Parquet 状态、统计量、纯 UMI 消融与导出器对齐
    dataset_dir: Path,  # 待验收 LeRobot 数据集根目录
    *,  # 强制后续选项以关键字参数传递
    raw_episode_dir: Path | None = None,  # 可选真实原始 episode 目录
    handeye_yaml: Path | None = None,  # 可选手眼标定外参 YAML
    pika_exporter_path: Path | None = PIKA_EXPORTER,  # 可选外部 Pika 导出器脚本（None 时跳过对拍）
) -> dict[str, Any]:  # 返回门禁 4 完整验收报告字典
    """门禁 4：核验 20D LeRobot Parquet ``observation.state``、dtype/列宽、统计量重算、纯 UMI 消融与导出器对齐。"""
    ds = Path(dataset_dir).resolve()  # 解析数据集目录的规范绝对路径
    if not ds.is_dir():  # 检查数据集目录存在性（fail-fast）
        raise FileNotFoundError(f"LeRobot dataset directory not found: {ds}")  # 数据集目录不存在时直接报错
    if raw_episode_dir is not None and not Path(raw_episode_dir).resolve().is_dir():  # 检查已传入原始目录是否存在
        raise FileNotFoundError(f"Raw episode directory not found: {Path(raw_episode_dir).resolve()}")  # 缺失时抛 FileNotFoundError
    if handeye_yaml is not None and not Path(handeye_yaml).resolve().is_file():  # 检查已传入外参 YAML 是否为文件
        raise FileNotFoundError(f"Hand-eye extrinsics YAML not found: {Path(handeye_yaml).resolve()}")  # 缺失时抛 FileNotFoundError
    if pika_exporter_path is not None and not Path(pika_exporter_path).resolve().is_file():  # 检查已传入导出器脚本是否存在
        raise FileNotFoundError(f"Pika exporter script not found: {Path(pika_exporter_path).resolve()}")  # 缺失时抛 FileNotFoundError

    # 解析并校验 meta 目录下三份清单文件（info、deploy_meta、chunk_stats）的契约完整性
    info, deploy_meta, chunk_stats, features, mode, state_schema_ok, state_dtype, action_dtype, manifest_mismatches = (
        check_state_manifest_metadata(  # 执行三份 JSON 元数据交叉校验
            *read_audit_metadata(ds),
            raw_episode_dir=raw_episode_dir,  # 传入原始目录供 umi_ego 外参必要性校验
            handeye_yaml=handeye_yaml,  # 传入外参路径供契约检查
        )
    )
    stats_meta = chunk_stats.get("_meta") if isinstance(chunk_stats.get("_meta"), dict) else {}  # 安全提取统计文件 _meta 字典

    pq_loaded = _load_lerobot_parquet_episodes_strict(ds)  # 严格读取所有 Parquet 分片并校验列宽与索引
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
            "manifest_contract_passed": False,  # 清单契约失败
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
    manifest_ok = not manifest_mismatches
    # 三路相机也可以使用双手相对状态，几何判据由坐标系决定。
    inter_hand = deploy_meta.get("expected_state_format") == CANONICAL_INTER_HAND_STATE_FORMAT
    geometry_mode = "umi" if inter_hand else mode
    stats_ok, stat_diffs, stats_mismatches = verify_state_stats_recompute(episodes, total_frames, chunk_stats)  # 全量重算并核验状态统计量
    parquet_ok, ep_summaries, umi_errs = evaluate_episodes_and_umi_slice(episodes, geometry_mode, max_open_m=max_open_m)

    cam_keys_present = sorted(k for k in features if k.startswith("observation.images."))  # 提取 info.json 中声明的全部相机键
    cam_keys_after_strip = [k for k in cam_keys_present if k != HEAD_CAM_KEY]  # 模拟纯 UMI 消融剥离头戴相机键
    umi_empty_cameras = 3 - len(cam_keys_after_strip)  # 基于三相机槽位计算剥离后空相机占位数量
    umi_slice_ok = (  # 校验纯 UMI 消融切片相机集合、空位与近机器精度几何误差
        cam_keys_after_strip == [LEFT_WRIST_CAM_KEY, RIGHT_WRIST_CAM_KEY]  # 剥离后必须仅剩左右腕两路相机
        and umi_empty_cameras == EXPECTED_EMPTY_CAMERAS_BY_MODE["umi"]  # 空相机数量须符合纯 UMI 契约
        and umi_errs["left_identity_max_pos_err_m"] < 1e-14  # 左腕恒等阵平移误差须小于 1e-14 米
        and umi_errs["left_identity_max_rot_err_deg"] < 1e-12  # 左腕恒等阵旋转误差须小于 1e-12 度
        and umi_errs["inter_hand_max_pos_err_m"] < 1e-14  # 双臂相对平移误差须小于 1e-14 米
        and umi_errs["inter_hand_max_rot_err_deg"] < 1e-12  # 双臂相对旋转误差须小于 1e-12 度
        and umi_errs["gripper_max_diff"] == 0.0  # 夹爪开度转换必须逐值零误差
    )

    exporter_check: dict[str, Any] = {"status": "SKIPPED"}  # 默认将导出器对拍标记为跳过
    if pika_exporter_path is not None:  # 提供导出器路径时执行双模式一致性对拍
        exp_ok, exporter_check = _verify_pika_exporter_parity(  # 调用外部导出器对拍函数
            pika_exporter_path=pika_exporter_path,  # 导出器脚本路径
            episodes=episodes,  # 已读取的 Parquet episode 列表
            mode=mode,  # 当前数据集状态模式
            inter_hand=inter_hand,
            raw_episode_dir=raw_episode_dir,  # 原始 episode 目录（可选）
            handeye_yaml=handeye_yaml,  # 手眼标定外参 YAML（可选）
        )
        parquet_ok = parquet_ok and exp_ok  # 将导出器对拍结果并入 Parquet 总体状态

    return {  # 返回门禁 4 完整验收报告
        "status": "PASS" if (manifest_ok and stats_ok and parquet_ok and umi_slice_ok) else "FAIL",  # 四大子项全通过方为 PASS
        "dataset_dir": str(ds),  # 被检数据集规范路径
        "mode": mode,  # 数据集状态模式
        "expected_state_format": deploy_meta.get("expected_state_format"),  # 声明的状态格式标识
        "state_schema_matches_20d": state_schema_ok,  # info.json 状态 schema 是否符合 20D 规范
        "parquet_state_dtypes": actual_state_dtypes,  # Parquet state 列实际元素 dtype
        "parquet_action_dtypes": actual_action_dtypes,  # Parquet action 列实际元素 dtype
        "manifest_contract_passed": manifest_ok,  # 清单与索引契约是否全部通过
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
            **umi_errs,  # 展开左腕恒等/双臂相对/夹爪各项误差上界
        },
        "pika_exporter_parity": exporter_check,  # 外部 Pika 导出器对拍子报告
    }


def verify_stage_4_state_alignment(  # Stage 4 总编排入口：串联四大门禁验收
    *,  # 强制所有参数通过关键字传入
    urdf_path: Path = URDF_PATH,  # AutoLife 机器人 URDF 路径
    reference: str = "pad_bbox_center",  # 夹爪末端几何参考点标识
    handeye_yaml: Path | None = HANDEYE_YAML,  # 手眼标定外参 YAML 路径
    raw_episode_dir: Path | None = DEFAULT_RAW_EPISODE,  # 真实原始采集 episode 目录
    lerobot_dataset_dir: Path | None = DEFAULT_LEROBOT_DATASET,  # 待验 LeRobot 数据集目录
    live_joints_json: Path | None = LIVE_SNAPSHOT_JOINTS_JSON,  # 真机实时关节角快照路径
    live_eef_json: Path | None = LIVE_SNAPSHOT_EEF_JSON,  # 真机实时末端位姿快照路径
    pika_exporter_path: Path | None = PIKA_EXPORTER,  # 外部 Pika 导出器脚本路径
    robot_safety_path: Path | None = DEFAULT_ROBOT_SAFETY_PATH,  # 真机安全配置文件路径
    out_contact_sheet: Path | None = None,  # 可选重投影拼图输出路径
    allow_offline_synthetic: bool = False,  # 是否显式允许缺失真实数据时回退到合成模式
    raw_data: dict[str, Any] | None = None,  # 可选预加载的原始 episode 字典以复用读取
    visual_signoff_status_override: str | None = None,  # 可选人工视觉签核状态覆写值
    visual_signoff_note: str | None = None,  # 可选人工视觉签核备注文本
) -> dict[str, Any]:  # 返回包含四大门禁及总状态的汇总报告字典
    """执行 Stage 4 全部四大门禁验收（严格路径 fail-fast；离线合成仅在显式启用时触发）。"""
    up = Path(urdf_path).resolve()  # 解析 URDF 规范绝对路径
    if not up.is_file():  # 校验 URDF 文件存在
        raise FileNotFoundError(f"AutoLife URDF not found: {up}")  # URDF 缺失立即抛错
    valid_ref = validate_gripper_ref(reference)  # 校验并获取规范化夹爪参考点标识

    for label, path_val, is_dir in (  # 对所有非空可选路径统一执行存在性与类型检查
        ("handeye_yaml", handeye_yaml, False),  # 手眼标定 YAML 文件
        ("raw_episode_dir", raw_episode_dir, True),  # 原始 episode 目录
        ("lerobot_dataset_dir", lerobot_dataset_dir, True),  # LeRobot 数据集目录
        ("live_joints_json", live_joints_json, False),  # 真机实时关节 JSON 文件
        ("live_eef_json", live_eef_json, False),  # 真机实时末端 JSON 文件
        ("pika_exporter_path", pika_exporter_path, False),  # 外部导出器脚本文件
        ("robot_safety_path", robot_safety_path, False),  # 真机安全配置 YAML 文件
    ):
        if path_val is not None:  # 仅校验显式传入的非 None 路径
            p = Path(path_val).resolve()  # 解析规范绝对路径
            if (is_dir and not p.is_dir()) or (not is_dir and not p.is_file()):  # 区分目录与常规文件校验
                raise FileNotFoundError(f"{label} not found: {p}")  # 路径无效时立即 fail-fast

    offline_any = any(x is None for x in (handeye_yaml, raw_episode_dir, lerobot_dataset_dir))  # 判断三大真实数据输入是否任一缺失
    if offline_any and not allow_offline_synthetic:  # 未显式启用离线模式时禁止缺参静默回退
        raise ValueError(  # 抛出参数错误提示显式传入路径或开启合成标志
            "handeye_yaml, raw_episode_dir, and lerobot_dataset_dir must be provided unless allow_offline_synthetic=True."
        )
    if (raw_episode_dir is None) != (handeye_yaml is None):  # 约束原始段目录与手眼外参必须成对提供或同为空
        raise ValueError("raw_episode_dir and handeye_yaml must both be set or both be None.")  # 不成对时拒绝执行

    gate2 = verify_autolife_head_camera_and_live_snapshot(  # 先执行门禁 2：头部相机正运动学与真机实时快照校验
        urdf_path=up,  # 规范 URDF 文件路径
        reference=valid_ref,  # 已校验的夹爪参考点
        live_joints_json=live_joints_json,  # 实时关节角快照（可选）
        live_eef_json=live_eef_json,  # 实时末端位姿快照（可选）
        robot_safety_path=robot_safety_path,  # 真机安全配置文件（可选）
    )

    if raw_episode_dir is not None and handeye_yaml is not None:  # 具备真实原始段与外参时执行真实门禁 1 与门禁 3
        raw_loaded = raw_data if raw_data is not None else _load_raw_episode_with_head(raw_episode_dir)  # 优先复用外部传入的原始数据
        T_hC = load_ego_extrinsics_se3(handeye_yaml)  # 加载头戴到相机的 SE(3) 外参 T_head_C
        mid = raw_loaded["n_frames"] // 2  # 选取序列中间帧用于门禁 1 坐标系不变性检验
        gate1 = verify_frame_invariance_and_roundtrip(  # 执行门禁 1：不变性与 20D 编解码往返精度
            raw_loaded["T_W_head"][mid], T_hC,  # 中间帧头部世界位姿与手眼外参
            raw_loaded["T_W_El"][mid], raw_loaded["g_l_01"][mid],  # 中间帧左腕位姿与归一化夹爪开度
            raw_loaded["T_W_Er"][mid], raw_loaded["g_r_01"][mid],  # 中间帧右腕位姿与归一化夹爪开度
            urdf_path=up, reference=valid_ref,  # URDF 路径与夹爪参考点
        )
        gate3 = verify_real_episode_reprojection_and_chest_mapping(  # 执行门禁 3：真实视频帧重投影与胸部映射校验
            raw_episode_dir, handeye_yaml,  # 真实原始 episode 目录与手眼外参
            urdf_path=up, reference=valid_ref, live_joints_json=live_joints_json,  # URDF、参考点及实时关节快照
            out_contact_sheet=out_contact_sheet, raw_data=raw_loaded,  # 可选拼图输出与复用原始数据
            visual_signoff_status_override=visual_signoff_status_override,  # 透传视觉签核状态覆写
            visual_signoff_note=visual_signoff_note,  # 透传视觉签核备注
        )
    else:  # 离线合成模式：构造 120 帧合成序列执行门禁 1 与门禁 3
        syn = _build_synthetic_pika_sequence(n_frames=120)  # 生成 120 帧合成双臂与头部轨迹
        mid = syn["n_frames"] // 2  # 取中间帧用于门禁 1 检验
        gate1 = verify_frame_invariance_and_roundtrip(  # 执行门禁 1：合成序列不变性与往返检验
            syn["T_W_head"][mid], syn["T_head_C"],  # 合成中间帧头部世界位姿与外参
            syn["T_W_El"][mid], syn["g_l_01"][mid],  # 合成中间帧左腕位姿与夹爪开度
            syn["T_W_Er"][mid], syn["g_r_01"][mid],  # 合成中间帧右腕位姿与夹爪开度
            urdf_path=up, reference=valid_ref,  # URDF 路径与夹爪参考点
        )
        # 执行门禁 3 的离线合成重投影与胸部映射校验
        gate3 = _verify_synthetic_episode_reprojection_and_chest_mapping(syn, urdf_path=up, valid_ref=valid_ref)

    gate4 = (  # 存在 LeRobot 数据集目录时执行门禁 4，否则在离线模式下标记 SKIPPED
        verify_lerobot_state_and_umi_ablation(  # 调用门禁 4 主校验函数
            lerobot_dataset_dir,  # 待检数据集目录
            raw_episode_dir=raw_episode_dir,  # 原始目录（可选）
            handeye_yaml=handeye_yaml,  # 手眼外参（可选）
            pika_exporter_path=pika_exporter_path,  # 外部导出器脚本（可选）
        )
        if lerobot_dataset_dir is not None  # 条件：提供了 LeRobot 数据集目录
        else {"status": "SKIPPED", "reason": "offline_synthetic_opt_in"}  # 离线显式豁免时返回跳过状态
    )

    all_ok = (  # 汇总四大门禁总判定状态
        gate1["status"] == "PASS"  # 门禁 1 必须通过
        and gate2["status"] == "PASS"  # 门禁 2 必须通过
        and gate3["status"] == "PASS"  # 门禁 3 必须通过
        # 门禁 4 必须通过，或仅在显式开启离线合成模式时允许为 SKIPPED
        and (gate4["status"] == "PASS" or (allow_offline_synthetic and gate4["status"] == "SKIPPED"))
    )
    return {  # 返回 Stage 4 全流程验收总报告
        "stage": "4",  # 阶段编号标识
        "overall_status": "PASS" if all_ok else "FAIL",  # 全流程总状态
        "visual_reprojection_signoff_status": gate3.get("visual_reprojection_signoff_status"),  # 透出门禁 3 视觉重投影签核状态
        "offline_synthetic_mode": bool(allow_offline_synthetic and offline_any),  # 本次验收是否实际走了离线合成模式
        "reference": valid_ref,  # 实际采用的夹爪几何参考点
        "urdf_path": str(up),  # 实际使用的 URDF 规范路径
        "state_schema": list(STATE_20D_NAMES),  # 20 维状态各分量标准名称列表
        "gate_1_frame_invariance_and_roundtrip": gate1,  # 门禁 1 子报告
        "gate_2_autolife_head_camera_and_live_snapshot": gate2,  # 门禁 2 子报告
        "gate_3_reprojection_and_chest_mapping": gate3,  # 门禁 3 子报告
        "gate_4_lerobot_state_and_umi_ablation": gate4,  # 门禁 4 子报告
    }


__all__ = [  # 声明本模块对外导出的公共接口列表
    "_load_lerobot_parquet_episodes_strict",  # 复导出 Parquet 严格加载辅助函数
    "verify_lerobot_state_and_umi_ablation",  # 门禁 4 主验收函数
    "verify_stage_4_state_alignment",  # Stage 4 全门禁总编排入口
]
