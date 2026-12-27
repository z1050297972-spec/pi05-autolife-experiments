#!/usr/bin/env python3
"""Stage 2.2 CLI 入口：末端刚体杠杆臂平移标定与验证。"""

from __future__ import annotations  # 延迟解析类型注解以支持前向引用与联合类型

import argparse  # 解析命令行参数
import json  # 序列化 Stage 2.2 汇总报告为 JSON
from pathlib import Path  # 跨平台路径类型
import sys  # 在直接运行脚本时修正模块搜索路径
from typing import Any  # 通用类型标注

import numpy as np  # 将平移向量换算为毫米并四舍五入打印

if __package__ in (None, ""):  # 直接作为脚本执行而非模块导入时补全仓库根目录及分类目录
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

from verification.paths import URDF_PATH, artifacts_dir
from verification.stage_audits.translation_audit import (
    DEFAULT_PAD_CENTER_SETBACK_M,
    DEFAULT_THREE_LOCATOR_BIN,
    ONBOARD_310_SDK_SHA256,
    REFERENCE_SETBACK_M,
    THREE_LOCATOR_BAKED_RPY_DEG,
    THREE_LOCATOR_BAKED_TRANS_M,
    _verify_publish_pose_mul_order,
    compute_autolife_translation_offsets,
    eval_autolife_gripper_at_angle,
    inspect_pika_driver_offset,
    load_pivot_capture_json,
    load_pivot_capture_with_metadata,
    load_pose_dir,
    read_binary_stl_triangles,
    run_synthetic_pivot_benchmark,
    solve_pivot_calibration,
)
from verification.stage_audits.translation_viz import generate_stage_2_2_rerun

ARTIFACTS_DIR = artifacts_dir("stage_2")  # 默认 Stage 2 产物输出目录
DEFAULT_URDF = URDF_PATH  # 默认 AutoLife S2 URDF 文件路径


def main(argv: list[str] | None = None) -> None:  # Stage 2.2 命令行主流程
    parser = argparse.ArgumentParser(description="Stage 2.2 末端刚体平移偏移高精度标定与验证")  # 创建参数解析器
    parser.add_argument("--urdf", type=Path, default=DEFAULT_URDF, help="AutoLife S2 URDF 路径")  # 指定 URDF 模型路径
    parser.add_argument(  # 注册默认 E* 参考点选择参数
        "--reference",  # 命令行选项名
        choices=("pad_bbox_center", "pad_area_centroid", "distal_tip"),  # 限定三种受支持的末端参考点定义
        default="pad_bbox_center",  # 默认采用闭合指垫包围盒中心
        help="AutoLife 默认 E* 参考点定义（推荐 pad_bbox_center）",  # 选项说明
    )  # 结束 --reference 参数定义
    parser.add_argument("--pika-pivot-left", type=Path, default=None, help="可选：左 Pika 实测定点旋转位姿目录或 JSON")  # 可选左臂实测 Pivot 输入
    parser.add_argument("--pika-pivot-right", type=Path, default=None, help="可选：右 Pika 实测定点旋转位姿目录或 JSON")  # 可选右臂实测 Pivot 输入
    parser.add_argument("--out-json", type=Path, default=ARTIFACTS_DIR / "stage_2_2_report.json")  # 指定汇总 JSON 输出路径
    parser.add_argument("--out-rrd", type=Path, default=ARTIFACTS_DIR / "stage_2_2_verify.rrd")  # 指定 Rerun RRD 输出路径
    args = parser.parse_args(argv)  # 解析命令行参数（支持测试注入 argv）

    autolife = compute_autolife_translation_offsets(args.urdf, default_reference=args.reference)  # 精算 AutoLife 四连杆双臂平移偏移
    pika_driver = inspect_pika_driver_offset()  # 核查 Pika 驱动二进制内置平移与乘序
    synth_res, synth_pos, synth_rot = run_synthetic_pivot_benchmark()  # 运行合成 Pivot 标定自检基准

    pika_live: dict[str, Any] = {}
    for side, src_path in (("left", args.pika_pivot_left), ("right", args.pika_pivot_right)):
        if src_path is None:
            pika_live[side] = {
                "status": "PENDING_PIVOT_CAPTURE",
                "nominal_t_pika_from_canonical_m": [0.0, 0.0, 0.0],
                "note": "three_locator_node 内部已内置 (+172, 0, -76) mm 标称指尖平移；运行 core/spatial_calibration/pivot_cli.py 完成 15 秒定点旋转即可获得 <1 mm 实机残差。",
            }
        else:
            if src_path.is_dir():
                ts, pos, rot = load_pose_dir(src_path)
                pivot_point = "distal_tip"
            else:
                ts, pos, rot, meta = load_pivot_capture_with_metadata(src_path, expected_side=side)
                pivot_point = meta["pivot_point"] or "distal_tip"
            setback = REFERENCE_SETBACK_M[args.reference] - REFERENCE_SETBACK_M[pivot_point]
            cal_res = solve_pivot_calibration(
                pos,
                rot,
                timestamps=ts,
                setback_m=setback,
                reference_name=args.reference,
            )
            cal_res["side"] = side
            cal_res["pivot_point_name"] = pivot_point
            pika_live[side] = cal_res

    rv = generate_stage_2_2_rerun(
        args.out_rrd,
        autolife,
        urdf_path=args.urdf,
        pivot_positions=synth_pos,
        pivot_rotations=synth_rot,
        pivot_result=synth_res,
    )

    report = {
        "stage": "2.2",
        "autolife_translation": autolife,
        "pika_driver_dissection": pika_driver,
        "pivot_calibration": pika_live,
        "pika_pivot_calibration": pika_live,
        "pika_pivot_synthetic_benchmark": synth_res,
        "rerun_visualization": rv,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    print("=== Stage 2.2 刚体平移标定汇总 ===")
    for side in ("left", "right"):
        a = autolife["arms"][side]
        tw = np.asarray(a["t_wrist_from_tool_m"]) * 1000.0
        tc = np.asarray(a["t_in_tool_dirs_m"]) * 1000.0
        print(
            f"[AutoLife {side:5s}] {args.reference}: wrist={np.round(tw, 3).tolist()} mm | "
            f"canon(前,左,上)={np.round(tc, 3).tolist()} mm | "
            f"满开回缩={a['open_max_state']['x_retraction_vs_closed_mm']:.2f} mm"
        )
    print(
        f"[AutoLife 对称性] 左右臂差={autolife['left_right_diff_mm']:.4f} mm | "
        f"机载 SHA-256 一致={autolife['sha256_all_matched']}"
    )
    print(
        f"[Pika 驱动内置] constants_verified={pika_driver['constants_verified_in_binary']} | "
        f"trans={pika_driver['expected_trans_m']} m"
    )
    print(
        f"[Pivot 仿真检验] status={synth_res['status']} | 恢复误差={synth_res['estimation_error_mm']:.4f} mm | "
        f"残差 RMS={synth_res['residuals_mm']['rms']:.4f} mm"
    )
    print(f"[Rerun 3D] {rv['rrd_path']} ({rv['rrd_size_mb']} MB, {rv['frames_logged']} 帧)")


__all__ = [
    "ARTIFACTS_DIR",
    "DEFAULT_PAD_CENTER_SETBACK_M",
    "DEFAULT_THREE_LOCATOR_BIN",
    "DEFAULT_URDF",
    "ONBOARD_310_SDK_SHA256",
    "REFERENCE_SETBACK_M",
    "THREE_LOCATOR_BAKED_RPY_DEG",
    "THREE_LOCATOR_BAKED_TRANS_M",
    "URDF_PATH",
    "_verify_publish_pose_mul_order",
    "artifacts_dir",
    "compute_autolife_translation_offsets",
    "eval_autolife_gripper_at_angle",
    "generate_stage_2_2_rerun",
    "inspect_pika_driver_offset",
    "load_pivot_capture_json",
    "load_pivot_capture_with_metadata",
    "load_pose_dir",
    "main",
    "read_binary_stl_triangles",
    "run_synthetic_pivot_benchmark",
    "solve_pivot_calibration",
]

if __name__ == "__main__":  # 直接运行本文件时启动 CLI
    main()  # 调用主入口函数
