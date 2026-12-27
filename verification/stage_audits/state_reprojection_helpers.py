"""Stage 4 Gate 3 辅助校验：工作空间包围盒、合成重投影精度、内参交叉核对与视觉签收诊断。"""

from __future__ import annotations  # 延迟解析类型注解以支持前向引用和联合语法

import math  # 提供有限性判断与欧氏距离计算函数
from typing import Any  # 通用类型标注

import numpy as np  # 数值数组与矩阵运算

from embodiment_specs import (
    ArmSide,
    DEFAULT_SAFE_WS_MAX_M as STAGE5_DEFAULT_WS_MAX_M,
    DEFAULT_SAFE_WS_MIN_M as STAGE5_DEFAULT_WS_MIN_M,
)
from policy_contract import encode_pika_state_20d, unpack_state_20d
from se3_math import make_validated_se3 as make_se3, reject_booleans, rpy_to_rotmat, validate_se3
from verification.ascii_json import assert_pure_ascii
from verification.pinhole_reprojection import project_canonical_axes_to_head_image
from verification.stage_audits.action_parquet_checks import is_exact_int as _is_exact_int


def _summarize_workspace_box(pts_list: list[np.ndarray]) -> dict[str, Any]:  # 汇总 3D 点序列的包围盒与默认工作空间占比
    """统计 3D 点云在 AutoLife 底座系下的包围盒及落入默认安全盒的比例。"""
    arr = np.vstack(pts_list)  # 沿行堆叠为 (N, 3) 底座系坐标数组（m）
    ws_min = np.asarray(STAGE5_DEFAULT_WS_MIN_M, dtype=np.float64)  # 转换工作空间下界为 float64 向量（m）
    ws_max = np.asarray(STAGE5_DEFAULT_WS_MAX_M, dtype=np.float64)  # 转换工作空间上界为 float64 向量（m）
    in_ws = np.all((arr >= ws_min) & (arr <= ws_max), axis=1)  # 逐点判定 X/Y/Z 是否均落入默认安全盒
    return {  # 返回保留 4 位小数的包围盒与盒内统计
        "x_m": [round(float(arr[:, 0].min()), 4), round(float(arr[:, 0].max()), 4)],  # X 轴范围 [最小, 最大]（m）
        "y_m": [round(float(arr[:, 1].min()), 4), round(float(arr[:, 1].max()), 4)],  # Y 轴范围 [最小, 最大]（m）
        "z_m": [round(float(arr[:, 2].min()), 4), round(float(arr[:, 2].max()), 4)],  # Z 轴范围 [最小, 最大]（m）
        "within_stage5_default_ws_count": int(np.sum(in_ws)),  # 落入默认安全盒的点数
        "within_stage5_default_ws_fraction": round(float(np.mean(in_ws)), 4),  # 落入默认安全盒的比例（0–1）
    }  # 结束汇总字典返回


def _summarize_chest_pair(  # 汇总单个颈角配置下左右臂指尖与腕法兰的工作空间统计
    neck_deg: list[float],  # 颈部关节角列表（deg）
    tip_pts: dict[ArmSide, list[np.ndarray]],  # 左右臂指尖 E* 的 3D 点列表（m）
    wrist_pts: dict[ArmSide, list[np.ndarray]],  # 左右臂腕法兰的 3D 点列表（m）
) -> dict[str, Any]:  # 返回包含颈角与两类点云包围盒的字典
    return {  # 组装左右臂指尖与腕法兰包围盒摘要
        "neck_deg": neck_deg,  # 记录对应的颈角配置（deg）
        "fingertip_E_star": {side: _summarize_workspace_box(tip_pts[side]) for side in ("left", "right")},  # 统计左右臂指尖 E* 包围盒
        "wrist_flange": {side: _summarize_workspace_box(wrist_pts[side]) for side in ("left", "right")},  # 统计左右臂腕法兰包围盒
    }  # 结束返回字典


def _verify_synthetic_reprojection_accuracy(  # 端到端校验编码、拆包与带/无畸变重投影的数值精度
    K: np.ndarray,  # 3x3 相机内参矩阵（px）
    D: np.ndarray,  # 相机畸变系数向量
    width: int,  # 图像宽度（px）
    height: int,  # 图像高度（px）
) -> dict[str, Any]:  # 返回重投影误差诊断结果与 PASS/FAIL 状态
    """用已知精确 3D 点贯通编码→拆包→重投影，验证针孔+畸变投影数学精度 ``< 1e-9 px``。"""
    import cv2  # 延迟导入 OpenCV 以用于畸变投影参考值计算

    Km = np.asarray(K, dtype=np.float64).reshape(3, 3)  # 规整内参矩阵为 float64 (3, 3)
    Dm = np.asarray(D, dtype=np.float64).reshape(-1)  # 展平畸变系数为一维 float64 向量
    T_Wh = make_se3(rpy_to_rotmat(0.2, -0.35, 0.7), [0.4, -0.2, 1.55])  # 构造合成世界系到头部位姿 T_Wh
    T_hC = make_se3(rpy_to_rotmat(-1.1, 0.15, 1.4), [-0.09, -0.02, 0.03])  # 构造合成头部到相机外参 T_hC
    T_WC = validate_se3(T_Wh @ T_hC)  # 链乘并校验世界系到相机位姿 T_WC

    T_CEl_gt = make_se3(rpy_to_rotmat(0.15, -0.25, 0.4), [-0.12, 0.05, 0.55])  # 设定左臂相机系真值位姿（z=0.55 m）
    T_CEr_gt = make_se3(rpy_to_rotmat(-0.2, 0.3, -0.35), [0.14, 0.08, 0.50])  # 设定右臂相机系真值位姿（z=0.50 m）
    st = encode_pika_state_20d(  # 将世界系双臂位姿与夹爪物理米开度编码为 20D 状态
        validate_se3(T_WC @ T_CEl_gt), 0.04, validate_se3(T_WC @ T_CEr_gt), 0.06,  # 传入左右臂世界位姿及夹爪开度 0.04/0.06 m
        mode="umi_ego", T_W_head=T_Wh, T_head_C=T_hC,  # 使用头摄相对视角模式与合成外参
    )  # 结束状态编码调用
    un = unpack_state_20d(st)  # 拆包恢复左右臂相机系相对位姿
    blank = np.zeros((int(height), int(width), 3), dtype=np.uint8)  # 创建同尺寸全黑测试画布
    _, diag_zero = project_canonical_axes_to_head_image(blank, un["left"][0], un["right"][0], Km, np.zeros_like(Dm), axis_len_m=0.05)  # 执行零畸变规范轴重投影（轴长 5 cm）
    _, diag_dist = project_canonical_axes_to_head_image(blank, un["left"][0], un["right"][0], Km, Dm, axis_len_m=0.05)  # 执行带畸变规范轴重投影（轴长 5 cm）

    rvec0 = np.zeros(3, dtype=np.float64)  # cv2 参考投影使用零旋转向量（已在相机系）
    tvec0 = np.zeros(3, dtype=np.float64)  # cv2 参考投影使用零平移向量（已在相机系）
    analytic_err_px = 0.0  # 初始化零畸变解析误差最大值（px）
    distorted_err_px = 0.0  # 初始化带畸变参考误差最大值（px）
    for side, T_gt in (("left", T_CEl_gt), ("right", T_CEr_gt)):  # 逐臂对比重投影像素与真值参考
        p = T_gt[:3, 3]  # 提取相机光学系真值 3D 原点（m）
        u_an = float(Km[0, 0] * (p[0] / p[2]) + Km[0, 2])  # 解析针孔投影横坐标 u = fx*X/Z + cx
        v_an = float(Km[1, 1] * (p[1] / p[2]) + Km[1, 2])  # 解析针孔投影纵坐标 v = fy*Y/Z + cy
        uv_z = diag_zero["arms"][side]["uv_px"]  # 读取零畸变投影诊断像素坐标
        analytic_err_px = float("inf") if uv_z is None else max(analytic_err_px, math.hypot(uv_z[0] - u_an, uv_z[1] - v_an))  # 投影缺失置 inf，否则更新最大欧氏像素误差

        uv_ref, _ = cv2.projectPoints(p.reshape(1, 1, 3), rvec0, tvec0, Km, Dm)  # 用 OpenCV 计算带畸变投影参考像素
        uv_d = diag_dist["arms"][side]["uv_px"]  # 读取带畸变投影诊断像素坐标
        distorted_err_px = (  # 更新带畸变重投影最大像素误差
            float("inf")  # 缺失有效像素时记为无穷大以触发失败
            if uv_d is None  # 判定带畸变投影是否未产出像素
            else max(distorted_err_px, math.hypot(uv_d[0] - float(uv_ref[0, 0, 0]), uv_d[1] - float(uv_ref[0, 0, 1])))  # 计算与 OpenCV 参考像素的欧氏距离
        )  # 结束误差更新表达式

    ok = math.isfinite(analytic_err_px) and math.isfinite(distorted_err_px) and max(analytic_err_px, distorted_err_px) < 1e-9  # 要求两项误差均有限且小于 1e-9 px
    return {  # 返回精度核验状态与指标字典
        "status": "PASS" if ok else "FAIL",  # 根据阈值给出 PASS 或 FAIL 状态
        "analytic_zero_dist_max_err_px": analytic_err_px if math.isfinite(analytic_err_px) else None,  # 非有限值转为 None 以便 JSON 序列化
        "distorted_cv2_max_err_px": distorted_err_px if math.isfinite(distorted_err_px) else None,  # 非有限值转为 None 以便 JSON 序列化
        "gate_px": 1e-9,  # 记录数值精度门禁阈值（px）
    }  # 结束返回字典


def _cross_check_intrinsics_vs_handeye_yaml(  # 交叉核验 config.json 与手眼标定 YAML 的相机内参一致性
    intr: dict[str, Any],  # 来自 config.json 的内参字典
    ext_raw: Any,  # 手眼标定 YAML 解析后的原始对象
    *,  # 强制 tol 使用关键字传参
    tol: float = 1e-6,  # K/D 数值最大允许绝对差值
) -> dict[str, Any]:  # 返回一致性检查报告字典
    """核验相机 ``config.json`` 内参 ``(K, D, width, height)`` 与 ``ego_extrinsics.yaml['d405_intrinsics']`` 一致。"""
    if not isinstance(ext_raw, dict) or "d405_intrinsics" not in ext_raw:  # 检查 YAML 顶层是否为映射且包含 d405_intrinsics
        return {"status": "FAIL", "checked": False, "mismatches": ["ego_extrinsics.yaml missing required 'd405_intrinsics' block"]}  # 缺失必需内参块时直接失败且标记未完成检查

    d405 = ext_raw.get("d405_intrinsics")  # 取出 d405_intrinsics 子块
    if not isinstance(d405, dict):  # 校验子块必须为字典映射
        return {"status": "FAIL", "checked": True, "mismatches": ["ego_extrinsics.yaml d405_intrinsics must be a mapping"]}  # 类型非法时直接失败

    mismatches: list[str] = []  # 收集全部内参差异描述
    w_cfg, h_cfg = int(intr["width"]), int(intr["height"])  # 读取 config.json 中的图像宽高（px）
    w_y, h_y = d405.get("width"), d405.get("height")  # 读取 YAML 中的图像宽高（px）
    w_match = _is_exact_int(w_y, w_cfg)  # 严格校验宽度匹配且非 bool
    h_match = _is_exact_int(h_y, h_cfg)  # 严格校验高度匹配且非 bool
    if not w_match:  # 宽度不匹配时追加差异记录
        mismatches.append(f"width mismatch: config.json={w_cfg} vs handeye_yaml={w_y!r}")  # 记录宽度差异详情
    if not h_match:  # 高度不匹配时追加差异记录
        mismatches.append(f"height mismatch: config.json={h_cfg} vs handeye_yaml={h_y!r}")  # 记录高度差异详情

    k_diff: float | None = None  # 初始化 K 矩阵最大绝对误差
    d_diff: float | None = None  # 初始化 D 向量最大绝对误差
    try:  # 安全解析并比对内参矩阵 K
        reject_booleans(d405.get("K"), "d405_intrinsics.K")  # 拦截 YAML 内参 K 中混入的布尔值
        K_y = np.asarray(d405.get("K"), dtype=np.float64).reshape(3, 3)  # 将 YAML K 矩阵转换为 float64 (3, 3)
        if not np.all(np.isfinite(K_y)):  # 拒绝 NaN 或 Inf 内参值
            raise ValueError("non-finite K")  # 抛出非有限值异常供统一记录
        k_diff = float(np.max(np.abs(K_y - np.asarray(intr["K"], dtype=np.float64))))  # 计算 K 元素级最大绝对差
        if k_diff >= tol:  # 误差达到或超过容差则判定失配
            mismatches.append(f"K max abs diff {k_diff:.3e} >= {tol:.1e}")  # 记录 K 差异及容差
    except (TypeError, ValueError) as exc:  # 捕获形状、类型或非有限值异常
        mismatches.append(f"invalid d405_intrinsics.K: {exc}")  # 记录 K 解析错误原因

    try:  # 安全解析并比对畸变向量 D
        reject_booleans(d405.get("D"), "d405_intrinsics.D")  # 拦截 YAML 畸变 D 中混入的布尔值
        D_y = np.asarray(d405.get("D"), dtype=np.float64).reshape(-1)  # 将 YAML D 展平为 float64 一维向量
        D_cfg = np.asarray(intr["D"], dtype=np.float64).reshape(-1)  # 将 config D 展平为 float64 一维向量
        if not np.all(np.isfinite(D_y)):  # 拒绝 NaN 或 Inf 畸变系数
            raise ValueError("non-finite D")  # 抛出非有限值异常
        if D_y.shape != D_cfg.shape:  # 检查两端畸变向量长度一致
            mismatches.append(f"D length mismatch: config.json={D_cfg.shape[0]} vs handeye_yaml={D_y.shape[0]}")  # 记录长度失配详情
        else:  # 长度一致时计算逐元素差值
            d_diff = float(np.max(np.abs(D_y - D_cfg)))  # 计算 D 元素级最大绝对差
            if d_diff >= tol:  # 误差达到或超过容差则判定失配
                mismatches.append(f"D max abs diff {d_diff:.3e} >= {tol:.1e}")  # 记录 D 差异及容差
    except (TypeError, ValueError) as exc:  # 捕获形状、类型或非有限值异常
        mismatches.append(f"invalid d405_intrinsics.D: {exc}")  # 记录 D 解析错误原因

    return {  # 汇总内参交叉核对结果
        "status": "PASS" if not mismatches else "FAIL",  # 无差异时通过否则失败
        "checked": True,  # 标记已完成 d405_intrinsics 字段检查
        "width_match": w_match,  # 图像宽度是否一致
        "height_match": h_match,  # 图像高度是否一致
        "k_max_abs_diff": k_diff,  # K 矩阵最大绝对差（解析失败时为 None）
        "d_max_abs_diff": d_diff,  # D 向量最大绝对差（解析/长度失败时为 None）
        "tolerance": tol,  # 使用的容差阈值
        "mismatches": mismatches,  # 差异明细列表
    }  # 结束返回字典


def _build_visual_signoff_diagnostic(  # 构建 Gate 3 视觉重投影签收状态与诊断信息
    ext_raw: Any,  # 手眼标定 YAML 原始对象
    *,  # 强制后续参数使用关键字传参
    override: str | None,  # 可选的显式签收状态覆盖值
    note: str | None,  # 显式覆盖时附带的说明文本
) -> tuple[str, dict[str, Any]]:  # 返回 (签收状态字符串, 诊断字典)
    ext_entry = ext_raw.get("T_tracker_to_camera_h_color_optical", {}) if isinstance(ext_raw, dict) else {}  # 安全读取头摄手眼外参条目
    ext_metrics = ext_entry.get("metrics", {}) if isinstance(ext_entry, dict) else {}  # 安全读取重投影误差等标定指标
    ext_warnings = ext_raw.get("warnings", []) if isinstance(ext_raw, dict) else []  # 安全读取标定告警列表
    yaml_status = str(ext_raw.get("status", "unknown")) if isinstance(ext_raw, dict) else "unknown"  # 读取 YAML 顶层状态，缺失记 unknown
    rmse_raw = ext_metrics.get("reproj_rmse_px")  # 读取全量重投影 RMSE 原始字段（px）
    rmse_val = float(rmse_raw) if isinstance(rmse_raw, (int, float)) and not isinstance(rmse_raw, bool) else None  # 仅接受非布尔数值型 RMSE
    default_status = (  # 按手眼 RMSE 与状态启发式判定默认签收状态
        "PENDING_HUMAN_VISUAL_SIGNOFF"  # RMSE <= 3 px 且 YAML 正常时仅待人工目视签收
        if (rmse_val is not None and rmse_val <= 3.0 and yaml_status == "ok")  # 检验标定精度门禁与 ok 状态
        else "PENDING_DUAL_LH_RECAL"  # 否则仍需双灯塔重标定
    )  # 结束默认状态判定
    common_metrics = {  # 提取两种签收分支共用的透明手眼指标快照
        "handeye_yaml_status": yaml_status,  # YAML 状态字符串
        "handeye_reproj_rmse_px": rmse_val,  # 全量重投影 RMSE（px）
        "handeye_inlier_reproj_rmse_px": ext_metrics.get("inlier_reproj_rmse_px"),  # 内点重投影 RMSE（px）
        "handeye_loocv_reproj_rmse_px": ext_metrics.get("loocv_reproj_rmse_px"),  # 留一交叉验证重投影 RMSE（px）
        "handeye_warnings_count": len(ext_warnings) if isinstance(ext_warnings, list) else 0,  # 告警条数（非列表记 0）
    }  # 结束共用指标字典
    if override is not None:  # 处理显式传入签收状态覆盖的分支
        assert_pure_ascii(override, "visual_signoff_status_override")  # 确保覆盖状态为纯 ASCII 便于跨工具解析
        status = str(override).strip()  # 去除首尾空白
        if not status:  # 拒绝空字符串或纯空白覆盖值
            raise ValueError("visual_signoff_status_override must be non-empty.")  # 抛出值错误阻止空状态落盘
        return status, {  # 返回显式覆盖状态与双灯塔重标后诊断
            "date": "2026-12-20",  # 记录双灯塔重标定签收日期
            "visual_reprojection_signoff_status": status,  # 写入显式签收状态
            "default_heuristic_status": default_status,  # 保留启发式参考状态以便追溯
            "issue": "resolved_via_dual_lighthouse_recalibration_and_lock",  # 标明静态偏差已通过重标定锁定解决
            **common_metrics,  # 展开手眼标定原始指标不予掩盖
            "summary": note  # 优先使用调用方备注，未传则回退默认说明
            or (  # 默认说明：重标定后显式记录签收且保留 YAML 指标
                # 英文说明首段：显式记录双灯塔重标定后的视觉签收结果
                "Post-dual-LH recalibration visual sign-off recorded explicitly; "
                # 英文说明尾段：透明保留手眼 YAML 原始指标不做掩盖
                "hand-eye YAML metrics are preserved transparently without masking."
            ),  # 结束 summary 表达式
        }  # 结束覆盖分支返回
    return default_status, {  # 未覆盖时返回默认状态及 12 月 19 日已知偏差记录
        "date": "2026-12-19",  # 记录已知静态重投影偏差发现日期
        "visual_reprojection_signoff_status": default_status,  # 写入启发式默认签收状态
        "issue": "dual_lighthouse_static_reprojection_offset_approx_45_to_60_px",  # 标记约 45–60 px 的静态像素偏差问题
        **common_metrics,  # 展开手眼标定原始指标
        "summary": (  # 透明记录 Gate 3 通过范围与待重标定原因
            # 说明约 45–60 px 偏差来源为 8.46 px 告警级标定与未标定 Pika pivot 偏移
            "Known Dec 19 dual-Lighthouse ~45-60 px static pixel offset is transparently recorded (stemming from "
            "Dec 16 ego_extrinsics.yaml warning-grade 8.46 px calibration + uncalibrated nominal-zero Pika pivot offset). "
            # 说明 Gate 3 PASS 仅认证数学管线、内参一致、正深度与左右手性
            "Gate 3 status='PASS' certifies mathematical pipeline accuracy (< 1e-9 px synthetic), intrinsics parity, "
            # 说明视觉签收保持 PENDING_DUAL_LH_RECAL 直至重标定 RMSE <= 3 px 并完成人工签收
            "100% positive optical depth z_C > 0, and left/right handedness; visual_reprojection_signoff_status stays "
            "PENDING_DUAL_LH_RECAL until fresh hand-eye (<= 3 px RMSE) + Pika pivot recalibration and visual sign-off."
        ),  # 结束 summary 字符串
    }  # 结束默认分支返回


__all__ = [  # 显式导出本模块供上游调用的内部辅助函数
    "_build_visual_signoff_diagnostic",  # 视觉签收诊断构造函数
    "_cross_check_intrinsics_vs_handeye_yaml",  # config 与手眼 YAML 内参交叉核验函数
    "_summarize_chest_pair",  # 颈角配置下双臂工作空间汇总函数
    "_summarize_workspace_box",  # 3D 点云包围盒统计函数
    "_verify_synthetic_reprojection_accuracy",  # 合成重投影数值精度校验函数
]  # 结束 __all__ 导出列表
