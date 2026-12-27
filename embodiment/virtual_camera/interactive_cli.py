#!/usr/bin/env python3
"""``virtual_camera`` 可交互终端：三路相机内外参总览、三端虚拟相机有效覆盖率对比、像素/3D 重投影验算与重力横滚调平模拟。"""

from __future__ import annotations

import argparse
import builtins
from dataclasses import dataclass
import math
from pathlib import Path
import sys
from typing import Callable, Literal, Sequence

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

from se3_math import as_finite_float, make_validated_se3, rpy_to_rotmat
from virtual_camera import (
    CAMERA_SLOTS,
    DEFAULT_VIRTUAL_CAMERA_CONFIG_PATH,
    EMBODIMENT_PROFILES,
    CameraSlot,
    EmbodimentProfile,
    PikaGravityLeveledHeadRemapper,
    VirtualCameraConfig,
    build_virtual_camera_rig,
    build_virtual_camera_view,
    load_virtual_camera_config,
    optical_angles_to_rotmat,
    rotmat_to_optical_angles_deg,
)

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


def _parse_floats(raw: str, expected_len: int) -> list[float]:
    toks = [t for t in raw.replace(",", " ").split() if t]
    if len(toks) != expected_len:
        raise ValueError(f"需要输入 {expected_len} 个浮点数，实际收到 {len(toks)} 个。")
    return [as_finite_float(float(t), f"arg[{i}]") for i, t in enumerate(toks)]


def format_banner(cfg: VirtualCameraConfig) -> str:
    vc = cfg.virtual_camera_layer
    return "\n".join(
        [
            "=" * 86,
            "  Virtual Camera 三路统一虚拟相机层交互式验算与重投影工具",
            f"  当前配置文件   : {cfg.source_path}",
            f"  激活外参预设   : pika={cfg.pika_extrinsic_preset} | autolife_real={cfg.autolife_real_extrinsic_preset} | model={cfg.autolife_model_extrinsic_preset}",
            f"  指尖参考点 E*  : {cfg.gripper_reference} | 虚拟画幅: {vc.width}x{vc.height} | 头摄模式: {vc.head_rectify_mode}",
            f"  腕摄工作平面   : depth={vc.wrist_working_depth_m:.3f} m | C* 掌心偏移={vc.canonical_palm_camera_in_e_star_m.tolist()} m",
            "=" * 86,
        ]
    )


def format_rig_coverage_table(cfg: VirtualCameraConfig) -> str:
    lines = [
        "\n[三端三路统一虚拟相机 K* 与有效采样覆盖率 (in_bounds_ratio)]",
        f"  {'Profile':15s}  {'Slot':12s}  {'源画幅':11s}  {'虚拟画幅':11s}  {'fx* / fy*':17s}  {'有效视野覆盖率':>14s}",
        "  " + "-" * 86,
    ]
    for prof in EMBODIMENT_PROFILES:
        rig = build_virtual_camera_rig(cfg, profile=prof)
        for slot in CAMERA_SLOTS:
            v = rig.views[slot]
            src_wh = f"{v.src_intrinsics.width}x{v.src_intrinsics.height}"
            dst_wh = f"{v.width}x{v.height}"
            fx_fy = f"{v.K_star[0, 0]:.1f} / {v.K_star[1, 1]:.1f}"
            lines.append(
                f"  {prof:15s}  {slot:12s}  {src_wh:11s}  {dst_wh:11s}  {fx_fy:17s}  {v.in_bounds_ratio * 100.0:13.2f}%"
            )
    return "\n".join(lines)


def run_offline_self_checks(cfg: VirtualCameraConfig) -> tuple[bool, list[SelfCheckItem]]:
    items: list[SelfCheckItem] = []

    # 1. 三套 Profile 全部三路虚拟相机 LUT 构建与覆盖率核验
    min_ib = 1.0
    lut_ok = True
    for prof in EMBODIMENT_PROFILES:
        rig = build_virtual_camera_rig(cfg, profile=prof)
        for slot in CAMERA_SLOTS:
            v = rig.views[slot]
            min_ib = min(min_ib, v.in_bounds_ratio)
            if v.map_x.shape != (v.height, v.width) or not (0.20 < v.in_bounds_ratio <= 1.0):
                lut_ok = False
    items.append(
        SelfCheckItem(
            "三端 9 路 VirtualCameraView 重映射 LUT 构建",
            "PASS" if lut_ok else "FAIL",
            f"全部 9 路 LUT 形状一致且最低有效视野覆盖率={min_ib * 100.0:.2f}%",
        )
    )

    # 2. 光学系 (elevation, yaw, roll) <-> FLU 旋转矩阵往返精度
    test_angles = (18.5, -12.0, 7.25)
    R_opt = optical_angles_to_rotmat(*test_angles)
    rec_angles = rotmat_to_optical_angles_deg(R_opt)
    ang_err = max(abs(a - b) for a, b in zip(test_angles, rec_angles))
    items.append(
        SelfCheckItem(
            "光学系姿态角 <-> FLU 旋转矩阵往返精度",
            "PASS" if ang_err < 1e-9 else "FAIL",
            f"输入={test_angles} deg, 还原误差={ang_err:.2e} deg",
        )
    )

    # 3. C* 光轴正前方点投影主点一致性 + 腕摄 E* 投影有限性
    v_wrist = build_virtual_camera_view(cfg, "autolife_real", "right_wrist")
    uv_center = v_wrist.project_from_c_star(np.array([[0.0, 0.0, 0.25]], dtype=np.float64))[0]
    cx_star, cy_star = float(v_wrist.K_star[0, 2]), float(v_wrist.K_star[1, 2])
    center_err = float(np.hypot(uv_center[0] - cx_star, uv_center[1] - cy_star))
    uv_estar = v_wrist.project_from_e_star(np.array([[0.02, 0.0, 0.0]], dtype=np.float64))[0]
    raw_uv = v_wrist.virtual_uv_to_raw_uv(np.array([[cx_star, cy_star]], dtype=np.float64))[0]
    proj_ok = center_err < 1e-9 and bool(np.all(np.isfinite(uv_estar))) and bool(np.all(np.isfinite(raw_uv)))
    items.append(
        SelfCheckItem(
            "C* / E* 3D 重投影与虚拟->物理畸变逆映射",
            "PASS" if proj_ok else "FAIL",
            f"光轴主点偏差={center_err:.2e} px, 中心对应原始像素=({raw_uv[0]:.2f}, {raw_uv[1]:.2f})",
        )
    )

    # 4. Pika 头摄重力横滚提取与量化 LUT 缓存
    remapper = PikaGravityLeveledHeadRemapper(cfg)
    T_level = make_validated_se3(np.eye(3, dtype=np.float64), [0.0, 0.0, 1.2])
    T_tilted = make_validated_se3(rpy_to_rotmat(math.radians(10.0), 0.0, 0.0), [0.0, 0.0, 1.2])
    roll_0 = remapper.extract_head_optical_roll_deg(T_level)
    roll_tilt = remapper.extract_head_optical_roll_deg(T_tilted)
    grav_ok = math.isfinite(roll_0) and math.isfinite(roll_tilt) and abs(roll_tilt - roll_0) > 5.0
    items.append(
        SelfCheckItem(
            "Pika 头摄重力系光轴横滚角提取",
            "PASS" if grav_ok else "FAIL",
            f"水平姿态 roll={roll_0:+.2f}°, +10°侧倾姿态 roll={roll_tilt:+.2f}°",
        )
    )

    all_ok = all(it.status != "FAIL" for it in items)
    return all_ok, items


def format_self_check_report(all_ok: bool, items: Sequence[SelfCheckItem]) -> str:
    verdict = "PASS" if all_ok else "FAIL"
    lines = [f"\n=== Virtual Camera 离线自检报告 [{verdict}] ==="]
    for it in items:
        lines.append(f"  [{it.status:4s}] {it.name}: {it.detail}")
    return "\n".join(lines)


def _select_profile_and_slot(input_fn: InputFn) -> tuple[EmbodimentProfile, CameraSlot]:
    p_in = input_fn("选择 Profile (1=pika, 2=autolife_real, 3=autolife_model) [默认 2]: ").strip() or "2"
    p_map: dict[str, EmbodimentProfile] = {
        "1": "pika",
        "pika": "pika",
        "2": "autolife_real",
        "autolife_real": "autolife_real",
        "3": "autolife_model",
        "autolife_model": "autolife_model",
    }
    if p_in not in p_map:
        raise ValueError(f"不支持的 Profile: {p_in!r}")
    s_in = input_fn("选择相机槽位 (1=head, 2=left_wrist, 3=right_wrist) [默认 1]: ").strip() or "1"
    s_map: dict[str, CameraSlot] = {
        "1": "head",
        "head": "head",
        "2": "left_wrist",
        "left_wrist": "left_wrist",
        "3": "right_wrist",
        "right_wrist": "right_wrist",
    }
    if s_in not in s_map:
        raise ValueError(f"不支持的相机槽位: {s_in!r}")
    return p_map[p_in], s_map[s_in]


def run_interactive_session(
    *,
    config_path: Path = DEFAULT_VIRTUAL_CAMERA_CONFIG_PATH,
    input_fn: InputFn = builtins.input,
    output_fn: OutputFn = builtins.print,
) -> int:
    cfg = load_virtual_camera_config(config_path)
    output_fn(format_banner(cfg))

    while True:
        output_fn(
            "\n请选择虚拟相机操作:\n"
            "  1) 查看三端 (pika / autolife_real / autolife_model) 9 路 K* 与有效视野覆盖率表\n"
            "  2) 虚拟像素 (u*, v*) -> 原始物理畸变图像坐标 (u_raw, v_raw) 逆映射验算\n"
            "  3) 3D 点 (C* 或腕摄 E* 坐标系) -> 虚拟针孔像素重投影验算\n"
            "  4) 光学系 (elevation, yaw, roll) <-> FLU 旋转换算 & Pika 头摄重力横滚模拟\n"
            "  5) 切换 / 热重载 virtual_camera 配置文件\n"
            "  6) 运行离线确定性自检\n"
            "  0) 退出 (0 / q)"
        )
        try:
            choice = input_fn("请输入选项 [0-6]: ").strip().lower()
        except (EOFError, KeyboardInterrupt):
            output_fn("\n已退出 Virtual Camera 交互终端。")
            return 0

        if choice in ("0", "q", "quit", "exit"):
            output_fn("已退出 Virtual Camera 交互终端。")
            return 0
        try:
            if choice == "1":
                output_fn(format_rig_coverage_table(cfg))
            elif choice == "2":
                prof, slot = _select_profile_and_slot(input_fn)
                view = build_virtual_camera_view(cfg, prof, slot)
                default_uv = f"{view.width / 2.0:.1f} {view.height / 2.0:.1f}"
                raw_uv_in = input_fn(f"输入虚拟像素 u* v* [默认中心 {default_uv}]: ").strip() or default_uv
                u_v, v_v = _parse_floats(raw_uv_in, 2)
                mapped = view.virtual_uv_to_raw_uv(np.array([[u_v, v_v]], dtype=np.float64))[0]
                in_b = (
                    np.all(np.isfinite(mapped))
                    and 0.0 <= mapped[0] <= view.src_intrinsics.width - 1
                    and 0.0 <= mapped[1] <= view.src_intrinsics.height - 1
                )
                output_fn(
                    f"  [{prof}/{slot}] 虚拟 ({u_v:.2f}, {v_v:.2f}) -> "
                    f"原始采样坐标 ({mapped[0]:.3f}, {mapped[1]:.3f}) | 传感器画幅内={bool(in_b)}"
                )
            elif choice == "3":
                prof, slot = _select_profile_and_slot(input_fn)
                view = build_virtual_camera_view(cfg, prof, slot)
                frame_sel = "c"
                if slot != "head":
                    frame_sel = (
                        input_fn("输入点所属坐标系 (c=C*虚拟光心系, e=E*规范指尖系) [默认 c]: ").strip().lower() or "c"
                    )
                    if frame_sel not in ("c", "e"):
                        raise ValueError(f"不支持的坐标系 {frame_sel!r}，请输入 'c' 或 'e'。")
                default_xyz = "0.0 0.0 0.25" if frame_sel == "c" else "0.0 0.0 0.0"
                xyz = _parse_floats(input_fn(f"输入 3D 坐标 x y z (m) [默认 {default_xyz}]: ").strip() or default_xyz, 3)
                pt = np.asarray([xyz], dtype=np.float64)
                uv = (
                    view.project_from_e_star(pt)[0]
                    if (slot != "head" and frame_sel == "e")
                    else view.project_from_c_star(pt)[0]
                )
                if not np.all(np.isfinite(uv)):
                    output_fn(f"  [{prof}/{slot}] 该 3D 点位于虚拟相机光心平面或后方 (Z_C* <= 0)，无法投影成像。")
                    continue
                raw = view.virtual_uv_to_raw_uv(np.asarray([uv], dtype=np.float64))[0]
                output_fn(
                    f"  [{prof}/{slot}] 虚拟像素=({uv[0]:.2f}, {uv[1]:.2f}) | 对应原始畸变像素=({raw[0]:.2f}, {raw[1]:.2f})"
                )
            elif choice == "4":
                ang_in = input_fn("输入光学角 elevation yaw roll (deg) [默认 20.0 0.0 -8.0]: ").strip() or "20.0 0.0 -8.0"
                el, yw, rl = _parse_floats(ang_in, 3)
                R = optical_angles_to_rotmat(el, yw, rl)
                rec = rotmat_to_optical_angles_deg(R)
                remapper = PikaGravityLeveledHeadRemapper(cfg)
                T_h = make_validated_se3(rpy_to_rotmat(math.radians(rl), math.radians(el), math.radians(yw)), [0.0, 0.0, 1.0])
                pika_roll = remapper.extract_head_optical_roll_deg(T_h)
                output_fn(
                    f"  光学角往返还原: ({rec[0]:+.4f}°, {rec[1]:+.4f}°, {rec[2]:+.4f}°)\n"
                    f"  同等 RPY 下 Pika 头摄重力提取光轴横滚角: {pika_roll:+.3f}°"
                )
            elif choice == "5":
                new_p = _clean_path(input_fn("请输入新 YAML/JSON 配置路径: "))
                if new_p:
                    cfg = load_virtual_camera_config(Path(new_p).expanduser())
                    output_fn(format_banner(cfg))
            elif choice == "6":
                ok, items = run_offline_self_checks(cfg)
                output_fn(format_self_check_report(ok, items))
            else:
                output_fn("无效选项，请输入 0-6。")
        except (EOFError, KeyboardInterrupt):
            output_fn("\n已退出 Virtual Camera 交互终端。")
            return 0
        except Exception as exc:
            output_fn(f"  执行出错: {type(exc).__name__}: {exc}")


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Interactive verifier and reprojection probe for virtual_camera."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_VIRTUAL_CAMERA_CONFIG_PATH,
        help="Path to config/virtual_camera.yaml (or custom override).",
    )
    parser.add_argument(
        "--self-check",
        action="store_true",
        help="Run deterministic offline virtual camera LUT and reprojection self-checks and exit.",
    )
    parser.add_argument(
        "--show-table",
        action="store_true",
        help="Print the 3-profile x 3-slot virtual camera intrinsics and in-bounds coverage table, then exit.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    try:
        if args.self_check or args.show_table:
            cfg = load_virtual_camera_config(args.config)
            print(format_banner(cfg))
            rc = 0
            if args.show_table:
                print(format_rig_coverage_table(cfg))
            if args.self_check:
                ok, items = run_offline_self_checks(cfg)
                print(format_self_check_report(ok, items))
                if not ok:
                    rc = 1
            return rc
        return run_interactive_session(config_path=args.config)
    except (KeyboardInterrupt, EOFError):
        print("\n已中断并退出。")
        return 130


__all__ = [
    "SelfCheckItem",
    "build_arg_parser",
    "format_banner",
    "format_rig_coverage_table",
    "format_self_check_report",
    "main",
    "run_interactive_session",
    "run_offline_self_checks",
]


if __name__ == "__main__":
    raise SystemExit(main())
