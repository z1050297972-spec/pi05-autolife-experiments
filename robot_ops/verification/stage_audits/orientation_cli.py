#!/usr/bin/env python3
"""Stage 2.1 CLI 入口：末端三轴朝向统一与 Pika 非循环手眼独立验收。"""

from __future__ import annotations  # 启用注解延迟求值，支持前向引用与内置泛型语法

import argparse  # 解析命令行参数
import json  # 序列化严格 JSON 验收报告（禁止 NaN/Inf）
from pathlib import Path  # 统一处理输入/输出文件路径
import sys  # 在直接脚本运行时调整模块搜索路径
from typing import Any  # 标注汇总报告异构字典

if __package__ in (None, ""):  # 兼容直接执行脚本文件（非 python -m 调用）的导入场景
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

from verification.paths import HANDEYE_YAML, STAGE_1_FILTER_PLAN_JSON, URDF_PATH  # 导入默认外参、筛选计划与 URDF 路径常量
from verification.stage_audits.handeye_pika_audit import (  # 导入 Pika 手眼验收与不确定性汇总接口
    R_CANONICAL_FROM_WRIST_OPTICAL,  # 腕部光学系到规范系旋转常量（对外重导出）
    collect_upstream_uncertainty_warnings,  # 汇总 Stage 1 跳变与头盔手眼标定误差
    slerp_rotmat,  # SO(3) 旋转矩阵 SLERP 插值函数（对外重导出）
    solve_axxb_rotation_pairs,  # Park-Martin AX=XB 旋转对求解器（对外重导出）
    verify_pika_static_axes,  # 单轴主导纯平移窗口补充诊断
    verify_pika_wrist_handeye_axxb,  # 腕部 D405 非循环 AX=XB 独立朝向验收
)  # 结束 handeye_pika_audit 导入
from verification.stage_audits.orientation_audit import (  # 导入 AutoLife 朝向核验与旋转原语（兼作门面重导出）
    AUTOLIFE_JOINT_GROUPS,  # AutoLife 关节组字段到 URDF 关节名映射
    ArmSide,  # 左右臂标识类型别名
    R_AUTOLIFE_FROM_CANONICAL,  # AutoLife 腕部系到规范系固定旋转 Rx(+90°)
    R_PIKA_FROM_CANONICAL,  # Pika 壳体系到规范系固定旋转常量
    THREE_LOCATOR_BAKED_RPY_DEG,  # 三定位器预烘焙欧拉角常量（度）
    THREE_LOCATOR_BAKED_TRANS_M,  # 三定位器预烘焙平移常量（米）
    UrdfJointSpec,  # URDF 关节规格类型
    UrdfKinematics,  # URDF 运动学求解器类
    _rotmat_to_rotvec,  # Stage 2 兼容旋转矩阵转旋转向量函数
    apply_canonical_delta_rotation,  # 规范系增量旋转函数
    autolife_rot_to_canonical,  # AutoLife 旋转转规范系函数
    autolife_sync_skew_sec,  # EEF 与关节状态源时间差计算函数
    axis_angle_to_rotmat,  # 轴角转旋转矩阵函数
    canonical_rot_to_autolife,  # 规范系转 AutoLife 旋转函数
    canonical_rot_to_pika,  # 规范系转 Pika 旋转函数
    compute_urdf_fk,  # URDF 正运动学计算函数
    geodesic_angle_deg,  # SO(3) 测地角（度）计算函数
    get_autolife_canonical_rotation,  # 查询 AutoLife 规范系固定旋转函数
    get_pika_canonical_rotation,  # 查询 Pika 规范系固定旋转函数
    load_urdf_kinematics,  # 加载 URDF 运动学模型函数
    parse_autolife_joints_status,  # 解析 AutoLife 关节状态 JSON 函数
    pika_rot_to_canonical,  # Pika 旋转转规范系函数
    quat_xyzw_to_rotmat,  # 严格欧氏范数四元数转旋转矩阵函数
    read_binary_stl_vertices,  # 读取二进制 STL 网格顶点函数
    rotmat_to_quat_xyzw,  # 严格 SO(3) 旋转矩阵转四元数函数
    rotmat_to_rotvec,  # 旋转矩阵转旋转向量函数
    rotmat_to_rpy_deg,  # 旋转矩阵转欧拉角（度）函数
    rpy_to_rotmat,  # 欧拉角转旋转矩阵函数
    validate_rotation_matrix,  # SO(3) 旋转矩阵校验函数
    validate_side,  # 左右臂标识校验函数
    verify_autolife_eef_feedback,  # AutoLife 真机 EEF 反馈数值核验函数
    verify_autolife_urdf_orientation,  # AutoLife URDF 与 STL 朝向核验函数
)  # 结束 orientation_audit 导入
from verification.stage_audits.orientation_viz import (  # 导入 Stage 2.1 可视化生成接口
    draw_pika_canonical_axes_on_head_rgb,  # 在头部 RGB 画面绘制规范系三轴（对外重导出）
    generate_stage_2_1_rerun,  # 生成 Stage 2.1 Rerun 3D 可视化 rrd 文件
)  # 结束 orientation_viz 导入


def main(argv: list[str] | None = None) -> None:  # CLI 主入口：串联模型核验、Pika 验收、告警汇总与报告导出
    parser = argparse.ArgumentParser(description="Stage 2.1: 末端三轴朝向统一与独立验证工具")  # 创建命令行参数解析器
    parser.add_argument("--urdf", type=Path, default=URDF_PATH)  # AutoLife S2 URDF 模型路径
    parser.add_argument("--episode", type=Path, default=Path("/home/shawn/pika_datasets/test/episode0"))  # 待验收 Pika episode 目录
    parser.add_argument("--filter-plan", type=Path, default=STAGE_1_FILTER_PLAN_JSON)  # Stage 1 筛选计划 JSON 路径
    parser.add_argument("--extrinsics", type=Path, default=HANDEYE_YAML)  # 头盔手眼外参 YAML 路径
    parser.add_argument("--out-rrd", type=Path, default=None, help="若提供路径，则生成 Rerun 3D 可视化文件")  # 可选 Rerun 输出路径
    parser.add_argument("--out-json", type=Path, default=None, help="若提供路径，则导出严格 JSON 报告")  # 可选 JSON 报告输出路径
    args = parser.parse_args(argv)  # 解析命令行参数（支持测试直接传入 argv）

    urdf_res = verify_autolife_urdf_orientation(args.urdf)  # 核验 AutoLife URDF 与 STL 夹爪朝向
    axxb_res = verify_pika_wrist_handeye_axxb(args.episode, args.filter_plan)  # 执行 Pika 腕摄非循环 AX=XB 独立验证
    pika_static_res = verify_pika_static_axes(args.episode, args.filter_plan)  # 执行单轴主导纯平移窗口补充诊断
    uncertainty = collect_upstream_uncertainty_warnings(args.episode, args.filter_plan, args.extrinsics)  # 汇总上游跳变与标定误差

    summary: dict[str, Any] = {  # 组装完整 Stage 2.1 验证报告字典
        "autolife_urdf_verification": urdf_res,  # AutoLife 模型朝向核验结果
        "pika_independent_axxb_verification": axxb_res,  # Pika 腕摄 AX=XB 独立验收结果
        "pika_static_axis_diagnostic": pika_static_res,  # Pika 单轴运动学诊断结果
        "upstream_uncertainty_warnings": uncertainty,  # 上游不确定性告警信息
    }  # 结束汇总字典构造
    if args.out_rrd is not None:  # 仅在显式指定输出路径时生成 Rerun 3D 可视化文件
        summary["rerun_visualization"] = generate_stage_2_1_rerun(  # 生成 rrd 并将元信息写入报告
            args.urdf, args.episode, args.filter_plan, args.extrinsics, args.out_rrd  # 传递模型、数据与输出路径
        )  # 结束 Rerun 生成调用

    if args.out_json is not None:  # 若指定报告路径则导出严格 JSON
        args.out_json.parent.mkdir(parents=True, exist_ok=True)  # 自动创建缺失的父目录
        # allow_nan=False 强制禁止非标准 JSON 的 NaN/Inf，确保下游可严格解析
        args.out_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")

    print("=== Stage 2.1 末端三轴朝向独立验证摘要 ===")  # 打印摘要标题
    for side in ("left", "right"):  # 逐臂输出 AutoLife 模型核验指标
        a = urdf_res["arms"][side]  # 读取当前臂 URDF 报告
        # 输出平伸 90° 规范系对 I_3 偏差与 STL 几何轴对 Rx(+90°) 偏差（度）
        print(
            # 打印当前臂平伸 90° 姿态相对单位阵 I_3 的偏差（度）
            f"[AutoLife {side:5s}] 平伸 90° E* vs I_3={a['q_reach_canonical_vs_base_I_deg']:.4f}° | "
            # 打印双指 STL 几何推导矩阵相对 Rx(+90°) 常量的偏差（度）
            f"STL 几何推导 vs Rx(+90°)={a['geom_derived_vs_Rx90_deg']:.4f}°"
        )  # 结束 AutoLife 单臂摘要打印
    for side in ("left", "right"):
        ax = axxb_res["arms"][side]
        r_e, p_e, y_e = ax["nominal_error_rpy_deg"]
        print(
            f"[Pika AX=XB {side:5s}] {ax['status']} | 实测 vs 标称={ax['nominal_error_deg']:.2f}° "
            f"(r={r_e:+.2f}°, p={p_e:+.2f}°, y={y_e:+.2f}°) | 中位残差={ax['pair_residual_median_deg']:.2f}° "
            f"拆半(奇偶/时序)={ax['split_half_even_odd_deg']}°/{ax['split_half_chronological_deg']}° | "
            f"最优轴={ax['best_signed_axis_perm']} (裕度 +{ax['margin_to_second_perm_deg']:.1f}°, "
            f"内点 {ax['inlier_pairs']}/{ax['total_pairs']})"
        )
    # 读取头盔定位器 pika_h 在保留片段内的残留跳变数（无该通道时记 0）
    pika_h_retained = uncertainty["stage1_retained_residual_jump_counts"].get("localization/pose/pika_h", 0)
    # 读取头盔定位器 pika_h 原始检测到的跳变总数（无该通道时记 0）
    pika_h_raw = uncertainty["stage1_raw_pose_jump_counts"].get("localization/pose/pika_h", 0)
    # 输出上游 Stage 1 结论、头部残留跳变比与头盔手眼标定 RMSE（px）
    print(
        # 打印 Stage 1 门禁总体判定结果
        f"[上游提示] Stage 1 结论={uncertainty['stage1_verdict']} "
        # 打印头盔定位器保留片段内残留跳变与原始跳变比
        f"(pika_h 保留片段内残留跳变={pika_h_retained}/{pika_h_raw} 处) | "
        # 打印头盔手眼标定全帧重投影 RMSE（像素）
        f"手眼标定全帧 RMSE={uncertainty.get('handeye_reproj_rmse_px')} px "
        # 打印头盔手眼标定留一交叉验证重投影 RMSE（像素）
        f"(LOOCV={uncertainty.get('handeye_loocv_reproj_rmse_px')} px)"
    )  # 结束上游提示打印
    if "rerun_visualization" in summary:  # 若已生成 Rerun 文件则打印其体积与帧段统计
        rv = summary["rerun_visualization"]  # 提取 Rerun 输出摘要信息
        # 输出 rrd 文件路径、大小（MB）、写入帧数及覆盖分段数
        print(
            # 打印生成的 rrd 路径、文件体积（MB）及记录总帧数
            f"[Rerun] 已生成 {rv['rrd_path']} ({rv['rrd_size_mb']} MB, {rv['frames_logged']} 帧, "
            # 打印包含的保留分段数量
            f"含全 {rv['segments_included']} 段)"
        )  # 结束 Rerun 摘要打印


__all__ = [  # 显式声明本 CLI 模块对外公开与重导出的全部符号
    "AUTOLIFE_JOINT_GROUPS",  # AutoLife 关节组映射表
    "ArmSide",  # 左右臂标识类型别名
    "HANDEYE_YAML",  # 默认头盔手眼外参 YAML 路径
    "R_AUTOLIFE_FROM_CANONICAL",  # AutoLife 腕部系到规范系旋转常量
    "R_CANONICAL_FROM_WRIST_OPTICAL",  # 腕部光学系到规范系旋转常量
    "R_PIKA_FROM_CANONICAL",  # Pika 壳体系到规范系旋转常量
    "STAGE_1_FILTER_PLAN_JSON",  # 默认 Stage 1 筛选计划 JSON 路径
    "THREE_LOCATOR_BAKED_RPY_DEG",  # 三定位器预烘焙欧拉角常量（度）
    "THREE_LOCATOR_BAKED_TRANS_M",  # 三定位器预烘焙平移常量（米）
    "URDF_PATH",  # 默认 AutoLife URDF 路径
    "UrdfJointSpec",  # URDF 关节规格类型
    "UrdfKinematics",  # URDF 运动学求解器类
    "_rotmat_to_rotvec",  # Stage 2 兼容旋转矩阵转旋转向量函数
    "apply_canonical_delta_rotation",  # 规范系增量旋转函数
    "autolife_rot_to_canonical",  # AutoLife 旋转转规范系函数
    "autolife_sync_skew_sec",  # EEF 与关节源时间差函数
    "axis_angle_to_rotmat",  # 轴角转旋转矩阵函数
    "canonical_rot_to_autolife",  # 规范系转 AutoLife 旋转函数
    "canonical_rot_to_pika",  # 规范系转 Pika 旋转函数
    "collect_upstream_uncertainty_warnings",  # 上游不确定性汇总函数
    "compute_urdf_fk",  # URDF 正运动学计算函数
    "draw_pika_canonical_axes_on_head_rgb",  # 头部 RGB 绘制规范系三轴函数
    "generate_stage_2_1_rerun",  # 生成 Stage 2.1 Rerun 文件函数
    "geodesic_angle_deg",  # SO(3) 测地角（度）函数
    "get_autolife_canonical_rotation",  # 查询 AutoLife 规范系旋转函数
    "get_pika_canonical_rotation",  # 查询 Pika 规范系旋转函数
    "load_urdf_kinematics",  # 加载 URDF 运动学模型函数
    "main",  # CLI 主入口函数
    "parse_autolife_joints_status",  # 解析 AutoLife 关节状态 JSON 函数
    "pika_rot_to_canonical",  # Pika 旋转转规范系函数
    "quat_xyzw_to_rotmat",  # 严格欧氏范数四元数转旋转矩阵函数
    "read_binary_stl_vertices",  # 读取二进制 STL 顶点函数
    "rotmat_to_quat_xyzw",  # 严格 SO(3) 旋转矩阵转四元数函数
    "rotmat_to_rotvec",  # 旋转矩阵转旋转向量函数
    "rotmat_to_rpy_deg",  # 旋转矩阵转欧拉角（度）函数
    "rpy_to_rotmat",  # 欧拉角转旋转矩阵函数
    "slerp_rotmat",  # SO(3) 旋转矩阵 SLERP 插值函数
    "solve_axxb_rotation_pairs",  # Park-Martin AX=XB 求解函数
    "validate_rotation_matrix",  # SO(3) 旋转矩阵校验函数
    "validate_side",  # 左右臂参数校验函数
    "verify_autolife_eef_feedback",  # AutoLife EEF 反馈数值验收函数
    "verify_autolife_urdf_orientation",  # AutoLife URDF 朝向核验函数
    "verify_pika_static_axes",  # Pika 单轴主导运动窗口诊断函数
    "verify_pika_wrist_handeye_axxb",  # Pika 腕部 D405 非循环 AX=XB 验收函数
]  # 结束公开符号列表

if __name__ == "__main__":  # 作为独立脚本直接运行时启动 CLI
    main()  # 调用主入口函数
