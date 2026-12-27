"""Stage 4 Parquet 严格读取、清单契约、统计量重算与逐 episode 几何闭合辅助。"""

from __future__ import annotations  # 延迟解析类型注解以支持前向引用与联合类型语法

from typing import Any  # 通用类型注解占位符

import numpy as np  # 数值数组堆叠、统计量重算与索引校验

from data_pipeline.umi_strip.table_invariants import table_transition_errors
from gripper_mapping import DEFAULT_PIKA_MAX_OPEN_M
from policy_contract import (
    CANONICAL_TABLE_STATE_FORMAT,
    EXPECTED_CAMERA_FEATURE_MAP_BY_MODE,
    EXPECTED_GRIPPER_UNIT,
    EXPECTED_ROTATION_6D_ORDER,
    validate_table_state_metadata,
    HEAD_CAM_KEY,
    StateMode,
    VALID_STATE_MODES,
)
from se3_math import (
    invert_se3,
    pose9d_col_major_to_se3,
    so3_orthogonality_metrics,
)
from verification.dataset_checks import (
    AuditManifest,
    inter_hand_closure_errors,
    is_exact_int,
    load_lerobot_parquet_episodes_strict,
    verify_vector_stats,
)


def check_state_manifest_metadata(  # 校验 info.json、部署元数据与统计 JSON 三份清单契约
    info_raw: Any,  # 从 meta/info.json 反序列化的原始对象
    deploy_meta_raw: Any,  # 从 meta/autolife_deploy_meta.json 反序列化的原始对象
    chunk_stats_raw: Any,  # 从 meta/pi05_chunk_anchored_stats.json 反序列化的原始对象
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any], StateMode, bool, Any, Any, list[str]]:  # 返回规范化字典、模式、dtype 及失配列表
    manifest = AuditManifest(info_raw, deploy_meta_raw, chunk_stats_raw)
    deploy_meta, features, mismatches = manifest.deploy, manifest.features, manifest.mismatches
    raw_mode = deploy_meta.get("mode")  # 读取部署元数据声明的状态模式
    if raw_mode in VALID_STATE_MODES:  # 若在合法模式集合内则直接采用
        mode: StateMode = raw_mode  # 绑定当前校验模式
    else:  # 模式非法时记录失配并默认按 umi_ego 继续检查后续契约
        mismatches.append(f"autolife_deploy_meta.mode={raw_mode!r} not in {VALID_STATE_MODES}")  # 记录非法模式值
        mode = "umi_ego"  # 回退至默认模式用于查表检查

    manifest.check_fields(
        {
            "expected_state_format": CANONICAL_TABLE_STATE_FORMAT,
            "rotation_6d_order": EXPECTED_ROTATION_6D_ORDER,
            "gripper_unit": EXPECTED_GRIPPER_UNIT,
        },
        {
            "expected_state_format": CANONICAL_TABLE_STATE_FORMAT,
            "table_fingerprint": deploy_meta.get("table_fingerprint"),
        },
    )
    try:
        validate_table_state_metadata(deploy_meta)
    except ValueError as exc:
        mismatches.append(str(exc))

    expected_cam_map = EXPECTED_CAMERA_FEATURE_MAP_BY_MODE[mode]  # 查询当前模式预期的相机通道到特征键映射
    actual_cam_map = deploy_meta.get("camera_feature_map")  # 读取部署元数据中实际的相机特征映射
    if not isinstance(actual_cam_map, dict) or actual_cam_map != expected_cam_map:  # 映射类型或内容不符直接判错
        mismatches.append(f"autolife_deploy_meta.camera_feature_map={actual_cam_map!r} != {expected_cam_map!r}")
    else:  # 映射本身匹配时进一步校验 info.json 中各相机特征描述符
        for feat_key in expected_cam_map.values():  # 遍历该模式应存在的全部相机图像特征键
            cam_desc = features.get(feat_key)  # 获取 info.json 中对应相机特征定义
            if not isinstance(cam_desc, dict):  # 特征定义必须是非空 dict
                mismatches.append(  # 记录缺失或非 dict 相机描述符
                    f"info.json camera feature {feat_key!r} must be a non-null dict descriptor, got {type(cam_desc).__name__}"
                )
            elif cam_desc.get("dtype") not in ("video", "image") or not isinstance(cam_desc.get("shape"), list):  # 校验 dtype 与 shape
                mismatches.append(f"info.json camera feature {feat_key!r} has invalid dtype/shape: {cam_desc!r}")
        if mode == "umi" and HEAD_CAM_KEY in features:  # 纯 umi 数据集严禁残留头戴相机特征键
            mismatches.append(f"Pure umi dataset info.json must not include {HEAD_CAM_KEY}")  # 记录违例残留头戴键

    return (
        manifest.info, deploy_meta, manifest.stats, features, mode, manifest.schema_ok["observation.state"],
        manifest.dtypes["observation.state"], manifest.dtypes["action"], mismatches,
    )


def verify_state_stats_recompute(  # 基于全量 Parquet 状态重算并核验落盘统计量 JSON
    episodes: list[dict[str, Any]],  # 已严格读取的全部 episode 数据列表
    total_frames: int,  # 全数据集总帧数
    chunk_stats: dict[str, Any],  # 已加载的锚定统计量 JSON 字典
) -> tuple[bool, dict[str, float | None], list[str]]:  # 返回通过标志、各统计量误差与失配列表
    all_states = np.vstack([ep["states"] for ep in episodes]).astype(np.float64)  # 合并全部 episode 状态为 float64 二维矩阵
    diffs, mismatches = verify_vector_stats(all_states, "observation.state", total_frames, chunk_stats)
    return not mismatches, diffs, mismatches


def evaluate_table_episodes(  # 逐 episode 检验数值、夹爪、旋转正交、相对位姿闭合与纯 UMI 消融
    episodes: list[dict[str, Any]],  # 已切分的连续 episode 数据列表
    *,
    max_open_m: float = DEFAULT_PIKA_MAX_OPEN_M,  # 夹爪最大物理开口宽度（米）
) -> tuple[bool, list[dict[str, Any]]]:
    ep_summaries: list[dict[str, Any]] = []  # 存储每个 episode 的验收摘要
    parquet_ok = True  # 初始化全集几何与数值通过标志
    grip_hi = max_open_m + 1e-6

    for ep in episodes:  # 遍历数据集中的每一个 episode
        states, acts = ep["states"], ep["actions"]  # 取出本段 (L, 20) 状态与动作矩阵
        L = states.shape[0]  # 本段总帧数
        len_ok = bool(L >= 2 and states.shape == (L, 20) and acts.shape == (L, 20))  # 至少 2 帧且状态/动作均为 20 列
        finite_ok = bool(np.all(np.isfinite(states)) and np.all(np.isfinite(acts)))  # 校验全段无 NaN 或 Inf
        sg_l, sg_r, ag_l, ag_r = states[:, 9], states[:, 19], acts[:, 9], acts[:, 19]  # 提取左右夹爪状态与动作列（索引 9 与 19，单位 m）
        grip_ok = bool(  # 核验所有帧状态与动作中的左右夹爪物理开度均落在 [0, max_open_m]
            np.all((sg_l >= 0.0) & (sg_l <= grip_hi) & (sg_r >= 0.0) & (sg_r <= grip_hi))  # 状态夹爪范围约束
            and np.all((ag_l >= 0.0) & (ag_l <= grip_hi) & (ag_r >= 0.0) & (ag_r <= grip_hi))  # 动作夹爪范围约束
        )
        next_idx = np.minimum(np.arange(L, dtype=np.int64) + 1, L - 1)  # 构造 t->t+1 索引（末帧钳位保持自身）
        if finite_ok and L >= 1:  # 全段数值有限时检查动作夹爪与下一帧状态夹爪对齐
            max_grip_action_err: float | None = float(  # 计算左右夹爪动作相对下一帧状态的最大绝对差
                max(np.max(np.abs(ag_l - sg_l[next_idx])), np.max(np.abs(ag_r - sg_r[next_idx])))
            )
            grip_action_aligned_ok = max_grip_action_err < 1e-5  # 夹爪一步对齐误差阈值 1e-5
        else:  # 存在非有限值或空段时跳过差值计算并判失败
            max_grip_action_err, grip_action_aligned_ok = None, False  # 置空误差并标记未对齐

        max_orth = max_det = max_col_norm = max_col_dot = 0.0  # 初始化 SO(3) 与 6D 旋转列向量各项误差上界
        table_pos = table_rot = closure_pos = closure_rot = 0.0  # 初始化左腕恒等误差与跨帧闭合误差上界
        H_series: list[np.ndarray] = []  # 缓存每帧双臂相对位姿 H_t = T_l^-1 @ T_r

        for t in range(L):  # 逐帧检查 6D 旋转列与 SE(3) 正交性
            row = states[t]  # 取第 t 帧 20D 状态向量
            if not np.all(np.isfinite(row)):  # 单帧含非有限值时置失败并跳过几何重建
                finite_ok = False  # 记录非有限故障
                continue  # 跳过当前损坏帧
            for off in (0, 10):  # 依次检查左腕（偏移 0）与右腕（偏移 10）的 6D 旋转前两列
                c0, c1 = row[off + 3 : off + 6], row[off + 6 : off + 9]  # 提取列主序前两列基向量
                # 更新列向量单位模长误差上界
                max_col_norm = max(max_col_norm, abs(float(np.linalg.norm(c0)) - 1.0), abs(float(np.linalg.norm(c1)) - 1.0))
                max_col_dot = max(max_col_dot, abs(float(np.dot(c0, c1))))  # 更新两列正交点积误差上界
            try:  # 将左右腕列主序 9D 位姿重建为 4x4 SE(3) 矩阵
                T_l, T_r = pose9d_col_major_to_se3(row[0:9]), pose9d_col_major_to_se3(row[10:19])
            except ValueError:  # 退化或奇异旋转导致重建失败时标记非有限异常
                finite_ok = False  # 记录数值退化失败
                continue  # 跳过当前帧
            for Tm in (T_l, T_r):  # 检验重建后左右腕旋转块的 SO(3) 几何质量
                m = so3_orthogonality_metrics(Tm[:3, :3])  # 计算正交 Frobenius 误差与 det-1 偏差
                max_orth, max_det = max(max_orth, m["orthogonality_fro_err"]), max(max_det, m["det_err"])  # 刷新上界

            H_t = invert_se3(T_l) @ T_r  # 计算左腕系下的右腕相对位姿 H_t = T_l^-1 @ T_r
            H_series.append(H_t)  # 保存至序列供后续动作闭合校验
        if finite_ok and len_ok and len(H_series) == L:
            try:
                table_pos, table_rot = table_transition_errors(states, acts)
                closure_pos, closure_rot = inter_hand_closure_errors(H_series, acts)
            except ValueError:
                finite_ok = False

        rot_ok = max_col_norm < 1e-4 and max_col_dot < 1e-4 and max_orth < 1e-10 and max_det < 1e-10  # 6D 列与 SO(3) 误差阈值
        closure_ok = closure_pos < 1e-4 and closure_rot < 1e-2  # 跨帧双臂相对位姿闭合阈值（0.1mm / 0.01deg）
        table_ok = table_pos < 1e-4 and table_rot < 1e-2
        ep_ok = len_ok and finite_ok and grip_ok and grip_action_aligned_ok and rot_ok and table_ok and closure_ok  # 本段总判定
        parquet_ok = parquet_ok and ep_ok  # 归并至全数据集总判定
        ep_summaries.append(  # 记录当前 episode 的完整诊断摘要字典
            {
                "episode_index": ep["episode_index"],  # 段索引编号
                "n_frames": L,  # 本段帧数
                "status": "PASS" if ep_ok else "FAIL",  # 本段总验收状态
                "all_finite": finite_ok,  # 是否全帧有限且矩阵重建未退化
                "gripper_in_01_all_frames": grip_ok,  # 夹爪开度是否全程在 [0, 1]
                "action_vs_next_state_gripper_max_err": max_grip_action_err,  # 动作与下一帧夹爪状态最大差
                "gripper_action_aligned_ok": grip_action_aligned_ok,  # 夹爪一步对齐是否达标
                "table_closure_max_pos_err_m": table_pos,
                "table_closure_max_rot_err_deg": table_rot,
                "inter_hand_closure_max_pos_err_m": closure_pos,  # 跨帧相对位姿闭合平移最大误差（米）
                "inter_hand_closure_max_rot_err_deg": closure_rot,  # 跨帧相对位姿闭合旋转最大误差（度）
                "max_rot6d_col_norm_err": max_col_norm,  # 6D 旋转列模长最大偏差
                "max_rot6d_col_dot_err": max_col_dot,  # 6D 旋转两列最大点积绝对值
                "max_so3_orth_err": max_orth,  # SO(3) 最大正交 Frobenius 误差
                "max_so3_det_err": max_det,  # SO(3) 最大行列式偏差 |det-1|
            }
        )

    return parquet_ok, ep_summaries


__all__ = [  # 声明本模块对外导出的公共函数列表
    "check_state_manifest_metadata",  # 三份元数据清单契约校验
    "evaluate_table_episodes",  # 双臂桌面状态与相对几何闭合
    "is_exact_int",  # 排除 bool 的严格整数相等判定
    "load_lerobot_parquet_episodes_strict",  # Parquet 严格读取与连续段序校验
    "verify_state_stats_recompute",  # 状态统计量全量重算比对
]
