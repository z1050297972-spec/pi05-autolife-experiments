#!/usr/bin/env python3
"""``spatial_calibration`` 可交互终端：3D 球窝 Pivot 定点旋转标定、Park-Martin ``AX = XB`` 手眼旋转标定与合成基准自检。"""

from __future__ import annotations

import argparse
import builtins
from dataclasses import dataclass
import math
from pathlib import Path
import sys
from typing import Any, Callable, Literal, Sequence

import numpy as np

if __package__ in (None, ""):
    _root = next(
        (
            p
            for p in Path(__file__).resolve().parents
            if (p / "pyproject.toml").is_file() or (p / "config" / "virtual_camera.yaml").is_file()
        ),
        Path(__file__).resolve().parents[2],
    )
    for _sub in ("robot_ops", "policy", "embodiment", "core", ""):
        _cand = _root / _sub if _sub else _root
        if _cand.is_dir() and str(_cand) not in sys.path:
            sys.path.insert(0, str(_cand))

from embodiment_specs import validate_gripper_ref, validate_side
from embodiment_specs.pika import (
    PIKA_LIVE_POSE_TOPICS,
    REFERENCE_SETBACK_M,
    THREE_LOCATOR_BAKED_RPY_DEG,
    THREE_LOCATOR_BAKED_TRANS_M,
)
from se3_math import (
    R_FLU_FROM_OPTICAL_ZERO,
    as_finite_float,
    as_finite_int,
    geodesic_angle_deg,
    rpy_to_rotmat,
)
from spatial_calibration import (
    load_pose_dir,
    run_synthetic_pivot_benchmark,
    select_axxb_rotation_pairs,
    solve_axxb_rotation_pairs,
)
from spatial_calibration.pivot_cli import PIVOT_POINTS, load_pivot_samples, save_pivot_report, solve_pika_pivot

InputFn = Callable[[str], str]
OutputFn = Callable[[str], None]


@dataclass(frozen=True)
class SelfCheckItem:
    name: str
    status: Literal["PASS", "FAIL", "SKIP"]
    detail: str


def _clean_path(raw: str) -> str:
    s = raw.strip()
    if len(s) >= 2 and s[0] == s[-1] and s[0] in ("'", '"'):
        return s[1:-1].strip()
    return s


def format_banner() -> str:
    refs_desc = ", ".join(f"{k}={v * 1000.0:.2f}mm" for k, v in REFERENCE_SETBACK_M.items())
    return "\n".join(
        [
            "=" * 84,
            "  Spatial Calibration 三维球窝 Pivot 与 Park-Martin AX=XB 交互标定终端",
            f"  Pika 实时位姿话题 : {dict(PIKA_LIVE_POSE_TOPICS)}",
            f"  E* 参考点回退表   : {refs_desc}",
            "=" * 84,
        ]
    )


def format_nominal_pika_table() -> str:
    lines = [
        "\n[Pika 标称固件烘焙外参与 E* 参考点回退表]",
        f"  三定位器烘焙平移 (m)   : {list(THREE_LOCATOR_BAKED_TRANS_M)}",
        f"  三定位器烘焙 RPY (deg) : {list(THREE_LOCATOR_BAKED_RPY_DEG)}",
    ]
    for name, sb_m in REFERENCE_SETBACK_M.items():
        lines.append(f"  参考点 {name:18s}: 沿 -X_E* 回退 {sb_m * 1000.0:6.2f} mm ({sb_m:.5f} m)")
    return "\n".join(lines)


def format_pivot_summary(result: dict[str, Any]) -> str:
    t_piv = np.asarray(result["t_body_from_pivot_m"], dtype=np.float64) * 1000.0
    t_ref = np.asarray(result["t_body_from_reference_m"], dtype=np.float64) * 1000.0
    res_mm = result["residuals_mm"]
    stab_mm = result["stability_mm"]
    lines = [
        f"\n=== 3D Pivot 标定结果 [{result['status']}] (参考点: {result['reference_name']}) ===",
        f"  总帧数 / 内点数 : {result['frames_inlier']} / {result['frames_total']} ({result['inlier_ratio'] * 100.0:.1f}%)",
        f"  接触尖端偏移    : [{t_piv[0]:+.3f}, {t_piv[1]:+.3f}, {t_piv[2]:+.3f}] mm",
        f"  目标参考点偏移  : [{t_ref[0]:+.3f}, {t_ref[1]:+.3f}, {t_ref[2]:+.3f}] mm (回退 {result['setback_m'] * 1000.0:.2f} mm)",
        f"  残差 RMS / P90  : {res_mm['rms']:.4f} mm / {res_mm['p90']:.4f} mm | 时序滑移: {stab_mm['chronological_pivot_slip']:.4f} mm",
        f"  3 轴激励特征值  : {result['excitation_eigvals']} (最大转角跨度 {result['max_rot_span_deg']:.1f}°)",
    ]
    if result["reasons"]:
        lines.append("  门禁提示        : " + "；".join(result["reasons"]))
    return "\n".join(lines)


def run_synthetic_axxb_benchmark(
    *,
    num_samples: int = 36,
    noise_deg: float = 0.25,
    seed: int = 7,
) -> tuple[dict[str, Any], float]:
    n = as_finite_int(num_samples, "num_samples", min_val=10)
    sigma_rad = math.radians(as_finite_float(noise_deg, "noise_deg", min_val=0.0))
    rng = np.random.default_rng(seed)
    X_true = R_FLU_FROM_OPTICAL_ZERO.copy()

    rot_a: list[np.ndarray] = []
    rot_b: list[np.ndarray] = []
    for i in range(n):
        r = math.radians(28.0 * math.sin(0.37 * i))
        p = math.radians(24.0 * math.cos(0.29 * i))
        y = math.radians(32.0 * math.sin(0.23 * i + 0.4))
        Ra_abs = rpy_to_rotmat(r, p, y)
        jitter = rpy_to_rotmat(
            float(rng.normal(0.0, sigma_rad)),
            float(rng.normal(0.0, sigma_rad)),
            float(rng.normal(0.0, sigma_rad)),
        )
        Rb_abs = Ra_abs @ X_true @ jitter
        rot_a.append(Ra_abs)
        rot_b.append(Rb_abs)

    pairs = select_axxb_rotation_pairs(rot_a, rot_b, max_pair_gap=12, min_rot_deg=8.0, max_rot_deg=55.0)
    report = solve_axxb_rotation_pairs(pairs, nominal_R_mount_from_optical=X_true)
    X_est = np.asarray(report["measured_R_mount_from_optical"], dtype=np.float64)
    err_deg = geodesic_angle_deg(X_est, X_true)
    return report, float(err_deg)


def format_axxb_summary(report: dict[str, Any], true_err_deg: float | None = None) -> str:
    rpy = report["nominal_error_rpy_deg"]
    lines = [
        f"\n=== Park-Martin AX=XB 手眼旋转标定结果 [{report['status']}] ===",
        f"  有效旋转配对    : {report['inlier_pairs']} / {report['total_pairs']} | 双轴可观测: {report['observable_2axis']}",
        f"  奇异值激励 A/B  : A={report['rotation_excitation_singular_values_A']}, B={report['rotation_excitation_singular_values_B']}",
        f"  配对残差中位/P90: {report['pair_residual_median_deg']:.2f}° / {report['pair_residual_p90_deg']:.2f}° | 拆半差: {report['split_half_diff_deg']}°",
        f"  最优有符号轴置换: {report['best_signed_axis_perm']} (次优 {report['second_best_axis_perm']}, 裕度 {report['margin_to_second_perm_deg']:.1f}°)",
        f"  相对标称偏差    : {report['nominal_error_deg']:.2f}° (RPY=[{rpy[0]:+.2f}°, {rpy[1]:+.2f}°, {rpy[2]:+.2f}°])",
    ]
    if true_err_deg is not None:
        lines.append(f"  合成真值恢复误差: {true_err_deg:.4f}°")
    lines.append(f"  诊断说明        : {report['note']}")
    return "\n".join(lines)


def run_offline_self_checks() -> tuple[bool, list[SelfCheckItem]]:
    items: list[SelfCheckItem] = []

    default_sb_m = REFERENCE_SETBACK_M["pad_bbox_center"] - REFERENCE_SETBACK_M["distal_tip"]
    piv_res, _, _ = run_synthetic_pivot_benchmark(setback_m=default_sb_m, reference_name="pad_bbox_center")
    piv_err = float(piv_res["estimation_error_mm"])
    piv_ok = piv_res["status"] == "PASS" and piv_err < 1.0
    items.append(
        SelfCheckItem(
            "3D 球窝 Pivot 抗跳变合成基准 (< 1.0 mm)",
            "PASS" if piv_ok else "FAIL",
            f"status={piv_res['status']}, RMS={piv_res['residuals_mm']['rms']:.4f}mm, 真值误差={piv_err:.4f}mm",
        )
    )

    axxb_rep, axxb_err = run_synthetic_axxb_benchmark()
    axxb_ok = (
        axxb_rep["status"] == "PASS"
        and axxb_rep["observable_2axis"]
        and axxb_rep["best_signed_axis_perm"] == "+X,+Y,+Z"
        and axxb_err < 0.5
    )
    items.append(
        SelfCheckItem(
            "Park-Martin AX=XB 双轴旋转手眼基准 (< 0.5°)",
            "PASS" if axxb_ok else "FAIL",
            f"status={axxb_rep['status']}, pairs={axxb_rep['inlier_pairs']}/{axxb_rep['total_pairs']}, 真值误差={axxb_err:.4f}°",
        )
    )

    all_ok = all(it.status != "FAIL" for it in items)
    return all_ok, items


def format_self_check_report(all_ok: bool, items: Sequence[SelfCheckItem]) -> str:
    verdict = "PASS" if all_ok else "FAIL"
    lines = [f"\n=== Spatial Calibration 离线自检报告 [{verdict}] ==="]
    for it in items:
        lines.append(f"  [{it.status:4s}] {it.name}: {it.detail}")
    return "\n".join(lines)


def _solve_offline_pivot_flow(input_fn: InputFn, output_fn: OutputFn) -> None:
    side_raw = input_fn("请输入标定手臂 (left / right) [默认 left]: ").strip().lower() or "left"
    side = validate_side(side_raw)
    src_raw = _clean_path(input_fn("请输入离线位姿目录或 Pivot 捕捉 JSON 文件路径: "))
    if not src_raw:
        output_fn("未输入路径，已取消。")
        return
    src_path = Path(src_raw).expanduser()
    piv_pt_raw = input_fn(f"物理碰触点 ({'/'.join(PIVOT_POINTS)}) [回车自动读 JSON 元数据或取 distal_tip]: ").strip()
    if piv_pt_raw:
        validate_gripper_ref(piv_pt_raw)
    tgt_ref_in = input_fn(f"目标 E* 参考点 ({'/'.join(PIVOT_POINTS)}) [默认 pad_bbox_center]: ").strip() or "pad_bbox_center"
    tgt_ref = validate_gripper_ref(tgt_ref_in)

    ts, pos, rot, pivot = load_pivot_samples(
        src_path, directory=src_path.is_dir(), side=side, pivot_point=piv_pt_raw or None
    )
    result = solve_pika_pivot(ts, pos, rot, side=side, pivot_point=pivot, target_reference=tgt_ref)
    output_fn(format_pivot_summary(result))

    out_raw = _clean_path(input_fn("可选：保存标定报告 JSON 路径 [直接回车跳过]: "))
    if out_raw:
        out_p = Path(out_raw).expanduser()
        save_pivot_report(out_p, result)
        output_fn(f"  已保存标定报告至: {out_p}")


def _solve_axxb_flow(input_fn: InputFn, output_fn: OutputFn) -> None:
    mode = input_fn("数据源: 1=两组同步位姿目录 (mount / optical), 2=带噪双轴合成基准 [默认 2]: ").strip() or "2"
    if mode == "2":
        rep, err = run_synthetic_axxb_benchmark()
        output_fn(format_axxb_summary(rep, err))
        return
    dir_a = _clean_path(input_fn("请输入安装座系 A 位姿目录路径: "))
    dir_b = _clean_path(input_fn("请输入光学相机系 B 位姿目录路径: "))
    if not dir_a or not dir_b:
        output_fn("目录路径不完整，已取消。")
        return
    _, _, rot_a = load_pose_dir(Path(dir_a).expanduser())
    _, _, rot_b = load_pose_dir(Path(dir_b).expanduser())
    pairs = select_axxb_rotation_pairs(rot_a, rot_b)
    rep = solve_axxb_rotation_pairs(pairs)
    output_fn(format_axxb_summary(rep))


def run_interactive_session(
    *,
    input_fn: InputFn = builtins.input,
    output_fn: OutputFn = builtins.print,
) -> int:
    output_fn(format_banner())
    while True:
        output_fn(
            "\n请选择标定操作:\n"
            "  1) 查看 Pika 标称固件外参与 E* 三参考点回退参数表\n"
            "  2) 离线 3D 球窝 Pivot 定点旋转标定 (支持时间戳位姿目录 / 捕捉 JSON)\n"
            "  3) 实时 ROS 2 订阅 Pika 位姿流并执行 Pivot 标定\n"
            "  4) Park-Martin AX=XB 手眼旋转标定与 24 轴置换唯一性审计\n"
            "  5) 运行 Pivot + AX=XB 离线合成抗噪自检\n"
            "  0) 退出 (0 / q)"
        )
        try:
            choice = input_fn("请输入选项 [0-5]: ").strip().lower()
        except (EOFError, KeyboardInterrupt):
            output_fn("\n已退出 Spatial Calibration 交互终端。")
            return 0

        if choice in ("0", "q", "quit", "exit"):
            output_fn("已退出 Spatial Calibration 交互终端。")
            return 0
        try:
            if choice == "1":
                output_fn(format_nominal_pika_table())
            elif choice == "2":
                _solve_offline_pivot_flow(input_fn, output_fn)
            elif choice == "3":
                from device_connect import capture_live_pika_poses

                side = validate_side(input_fn("标定手臂 (left / right) [默认 left]: ").strip().lower() or "left")
                dur = as_finite_float(float(input_fn("采集时长 (秒) [默认 15.0]: ").strip() or "15.0"), "duration")
                cd = as_finite_int(int(input_fn("准备倒计时 (秒) [默认 3]: ").strip() or "3"), "countdown", min_val=0)
                ts, pos, rot, _ = capture_live_pika_poses(duration_sec=dur, side=side, countdown_sec=cd)
                res = solve_pika_pivot(ts, pos, rot, side=side, pivot_point="distal_tip", target_reference="pad_bbox_center")
                output_fn(format_pivot_summary(res))
            elif choice == "4":
                _solve_axxb_flow(input_fn, output_fn)
            elif choice == "5":
                ok, items = run_offline_self_checks()
                output_fn(format_self_check_report(ok, items))
            else:
                output_fn("无效选项，请输入 0-5。")
        except (EOFError, KeyboardInterrupt):
            output_fn("\n已退出 Spatial Calibration 交互终端。")
            return 0
        except Exception as exc:
            output_fn(f"  执行出错: {type(exc).__name__}: {exc}")


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Interactive terminal for spatial_calibration (3D Pivot & Park-Martin AX=XB)."
    )
    parser.add_argument(
        "--self-check",
        action="store_true",
        help="Run synthetic Pivot (<1mm) and AX=XB (<0.5 deg) calibration self-checks and exit.",
    )
    parser.add_argument(
        "--show-nominal",
        action="store_true",
        help="Display Pika nominal baked extrinsics and E* reference setback table, then exit.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    try:
        if args.self_check or args.show_nominal:
            print(format_banner())
            rc = 0
            if args.show_nominal:
                print(format_nominal_pika_table())
            if args.self_check:
                ok, items = run_offline_self_checks()
                print(format_self_check_report(ok, items))
                if not ok:
                    rc = 1
            return rc
        return run_interactive_session()
    except (KeyboardInterrupt, EOFError):
        print("\n已中断并退出。")
        return 130


__all__ = [
    "SelfCheckItem",
    "build_arg_parser",
    "format_axxb_summary",
    "format_banner",
    "format_nominal_pika_table",
    "format_pivot_summary",
    "format_self_check_report",
    "main",
    "run_interactive_session",
    "run_offline_self_checks",
    "run_synthetic_axxb_benchmark",
]


if __name__ == "__main__":
    raise SystemExit(main())
