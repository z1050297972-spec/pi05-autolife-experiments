#!/usr/bin/env python3
"""Stage 2.3 CLI 入口：指尖原地圆弧 ``SE(3)`` 闭环验收与可视化导出。"""

from __future__ import annotations  # 启用延迟求值类型注解

import argparse  # 解析命令行参数
import json  # 将验收报告序列化为 JSON 文件
from pathlib import Path  # 统一管理文件与目录路径
import sys  # 用于脚本直跑时调整模块搜索路径

if __package__ in (None, ""):  # 兼容直接以脚本方式执行该文件时的包路径解析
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

from verification.paths import artifacts_dir
from verification.stage_audits.se3_arc_audit import (
    AUTOLIFE_CANONICAL_TRANSLATION_M,
    ArmSide,
    DEFAULT_SAMPLE_EPISODE,
    DEFAULT_URDF,
    GripperRef,
    VALID_GRIPPER_REFS,
    apply_canonical_delta_se3,
    apply_canonical_delta_to_autolife_wrist,
    autolife_wrist_to_canonical,
    canonical_pose_to_pika,
    canonical_to_autolife_wrist,
    delta_se3_from_axis_angle,
    get_autolife_canonical_transform,
    get_pika_canonical_transform,
    invert_se3,
    load_calibrated_pivot_translation,
    load_pose_json_se3,
    make_se3,
    pika_pose_to_canonical,
    reject_booleans,
    se3_error,
    validate_gripper_ref,
    validate_se3,
    verify_in_place_fingertip_rotation,
    verify_stage_2_3_alignment,
)
from verification.stage_audits.se3_arc_viz import (  # 导入并透传 Stage 2.3 可视化导出函数
    _build_closed_gripper_mesh_in_wrist,  # 在腕部系下构建闭合夹爪网格
    generate_stage_2_3_arc_svg,  # 生成 90° 圆弧几何证明 SVG 图
    generate_stage_2_3_rerun,  # 生成 Stage 2.3 Rerun .rrd 可视化文件
)

ARTIFACTS_DIR = artifacts_dir("stage_2")  # 默认 Stage 2 产物输出目录


def main(argv: list[str] | None = None) -> int:  # CLI 主入口，返回进程退出码
    # 创建命令行参数解析器并设置阶段描述
    parser = argparse.ArgumentParser(description="Stage 2.3: SE(3) canonical TCP alignment & 90-deg arc verification")
    parser.add_argument("--urdf", type=Path, default=DEFAULT_URDF)  # 指定 AutoLife URDF 模型文件路径
    parser.add_argument("--reference", choices=VALID_GRIPPER_REFS, default="pad_bbox_center")  # 选择夹爪规范参考点定义
    parser.add_argument("--pika-pivot-left", type=Path, default=None)  # 可选左手 Pika Pivot 标定 JSON
    parser.add_argument("--pika-pivot-right", type=Path, default=None)  # 可选右手 Pika Pivot 标定 JSON
    parser.add_argument("--sample-episode", type=Path, default=DEFAULT_SAMPLE_EPISODE)  # 跨本体真实轨迹验证用 episode 目录
    parser.add_argument("--out-report", type=Path, default=ARTIFACTS_DIR / "stage_2_3_report.json")  # 验收 JSON 报告输出路径
    parser.add_argument("--out-rrd", type=Path, default=ARTIFACTS_DIR / "stage_2_3_verify.rrd")  # Rerun 可视化文件输出路径
    # SVG 圆弧证明图输出路径
    parser.add_argument("--out-svg", type=Path, default=ARTIFACTS_DIR / "images" / "stage_2_3_se3_arc_proof.svg")
    parser.add_argument("--skip-rerun", action="store_true")  # 开启后跳过 .rrd 生成以加快纯数值验收
    args = parser.parse_args(argv)  # 解析参数（支持测试注入 argv 列表）

    ep_dir = args.sample_episode if (args.sample_episode and args.sample_episode.is_dir()) else None  # 仅当目录存在时启用真实轨迹验证
    report = verify_stage_2_3_alignment(  # 执行 Stage 2.3 全套数值闭环核验
        urdf_path=args.urdf,  # 传入 URDF 路径
        reference=args.reference,  # 传入夹爪参考点名称
        pika_pivot_left_json=args.pika_pivot_left,  # 传入可选左手 Pivot 标定文件
        pika_pivot_right_json=args.pika_pivot_right,  # 传入可选右手 Pivot 标定文件
        sample_episode_dir=ep_dir,  # 传入存在性校验后的采样 episode 目录
    )

    if not args.skip_rerun:  # 未指定跳过时生成 Rerun 3D 圆弧验证文件
        rrd_info = generate_stage_2_3_rerun(args.out_rrd, urdf_path=args.urdf, reference=args.reference)  # 导出 .rrd 并获取元数据
        report["rerun_artifact"] = rrd_info  # 将 .rrd 路径与大小写入报告字典

    svg_path = generate_stage_2_3_arc_svg(args.out_svg, report, urdf_path=args.urdf, reference=args.reference)  # 渲染并保存 2D 圆弧证明 SVG
    report["arc_diagram_svg"] = str(svg_path)  # 在报告中记录 SVG 产物路径字符串

    args.out_report.parent.mkdir(parents=True, exist_ok=True)  # 递归创建报告输出父目录
    args.out_report.write_text(  # 严格禁止 NaN/Inf 并保留中文字符写出 JSON 报告
        json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n",  # 缩进 2 空格并补齐末尾换行
        encoding="utf-8",  # 显式使用 UTF-8 编码
    )

    print(f"[Stage 2.3] overall_status={report['overall_status']} | ref={report['reference']}")  # 打印总体通过状态与参考点
    print(f"  const_vs_live_urdf_max_diff = {report['constant_vs_live_urdf_max_diff_m']:.3e} m")  # 打印内置常量与实时 URDF 最大偏差（m）
    for side in ("left", "right"):  # 分左右臂输出 90° 偏航圆弧误差与消融对照摘要
        yr = report["arms"][side]["in_place_90deg_yaw_reach"]  # 取出伸展姿态 90° 偏航圆弧指标
        ab = yr["ablations_at_end_angle"]  # 取出终点角度下的四组消融误差字典
        print(  # 打印单臂圆弧半径、弦长、指尖误差及三组反例误差
            f"  [{side:5s}] 90deg yaw tip_err={yr['max_fingertip_pos_err_m']:.3e} m "  # 最大指尖位置漂移（m）
            f"| wrist_arc_R={yr['wrist_arc_radius_mm']:.2f} mm, chord={yr['wrist_end_chord_mm']:.2f} mm "  # 腕部圆弧半径与弦长（mm）
            f"| ablations: naive={ab['naive_unaligned_I4']['fingertip_pos_err_mm']:.1f}mm/"  # 未对齐单位阵消融位置误差（mm）
            f"{ab['naive_unaligned_I4']['fingertip_rot_err_deg']:.1f}deg, "  # 未对齐单位阵消融旋转误差（deg）
            f"rot_only={ab['rotation_only_no_translation']['fingertip_pos_err_mm']:.1f}mm, "  # 仅旋转无平移消融误差（mm）
            f"no_ecc={ab['forward_x_only_no_lateral_eccentricity']['fingertip_pos_err_mm']:.1f}mm"  # 忽略横向偏心消融误差（mm）
        )
    if "rerun_artifact" in report:  # 若生成了 Rerun 文件则打印其路径与体积
        print(f"  RRD saved: {report['rerun_artifact']['rrd_path']} ({report['rerun_artifact']['size_mb']} MB)")  # 汇报 .rrd 保存位置与 MB 大小
    print(f"  Report saved: {args.out_report}")  # 汇报 JSON 报告保存路径
    return 0 if report["overall_status"] == "PASS" else 1  # PASS 返回 0，其余返回非零失败码


__all__ = [
    "ARTIFACTS_DIR",
    "AUTOLIFE_CANONICAL_TRANSLATION_M",
    "ArmSide",
    "DEFAULT_SAMPLE_EPISODE",
    "DEFAULT_URDF",
    "GripperRef",
    "VALID_GRIPPER_REFS",
    "_build_closed_gripper_mesh_in_wrist",
    "apply_canonical_delta_se3",
    "apply_canonical_delta_to_autolife_wrist",
    "artifacts_dir",
    "autolife_wrist_to_canonical",
    "canonical_pose_to_pika",
    "canonical_to_autolife_wrist",
    "delta_se3_from_axis_angle",
    "generate_stage_2_3_arc_svg",
    "generate_stage_2_3_rerun",
    "get_autolife_canonical_transform",
    "get_pika_canonical_transform",
    "invert_se3",
    "load_calibrated_pivot_translation",
    "load_pose_json_se3",
    "main",
    "make_se3",
    "pika_pose_to_canonical",
    "reject_booleans",
    "se3_error",
    "validate_gripper_ref",
    "validate_se3",
    "verify_in_place_fingertip_rotation",
    "verify_stage_2_3_alignment",
]

if __name__ == "__main__":  # 直接运行脚本时触发 CLI 主流程
    raise SystemExit(main())  # 以 main 返回码退出进程
