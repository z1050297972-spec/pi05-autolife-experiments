#!/usr/bin/env python3
"""Stage 2.2：末端刚体参考点平移差距高精度标定（t_{robot <- E*} 与 t_{pika <- E*}）。

核心范围（严格承接 Stage 2.1 旋转结论，仅求解刚体平移向量 t，完整 SE(3) 相似变换留给 Stage 2.3）：
1. AutoLife 310 端（t_{robot <- E*}）：
   - 直接从机载同源（SHA-256 已验）的 robot_v2_2.urdf + 左右手指二进制 STL 网格精算；
   - 通过完整 <mimic> 四连杆正运动学二分求得严格闭合角 q_closed（gap = 0.000 mm）与满开角 q_open（90 mm）；
   - 提取两指内侧平面接触面三角形（463.29 mm²/指），同步输出 pad_bbox_center / pad_area_centroid / distal_tip；
   - 精确量化 AutoLife 四连杆张开 0 -> 45 -> 90 mm 的前向回缩曲线，以及 -30.350 mm 侧向偏心。
2. 松灵 Pika 端（t_{pika <- E*}）：
   - 二进制实证 three_locator_node 已内置 M_rot(0, +70°, 180°) @ M_trans(+0.172, 0, -0.076) m；
   - 经由 `stage_2.pivot_solver` 提供 < 1 mm 物理精度 3D 定点旋转标定（Pivot Calibration）求解器。
3. 3D 可视化验收：
   - 经由 `stage_2.translation_viz` 输出 stage_2_2_verify.rrd。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import re
import struct
import subprocess
import sys
from typing import Any

import numpy as np

if __package__ in (None, ""):  # 以脚本直接运行时，将实验根目录加入导入路径
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from common.paths import URDF_PATH, artifacts_dir
from stage_2 import orientation as s21
from stage_2.gripper_geometry import (
    ONBOARD_310_SDK_SHA256,
    compute_autolife_translation_offsets,
)
from stage_2.pivot_solver import (
    DEFAULT_PAD_CENTER_SETBACK_M,
    PIKA_DRIVER_ROT_RPY_DEG,
    PIKA_DRIVER_TRANS_M,
    REFERENCE_SETBACK_M,
    load_pika_pose_dir,
    load_pivot_capture_json,
    load_pivot_capture_with_metadata,
    run_synthetic_pivot_benchmark,
    solve_pivot_calibration,
)
from stage_2.translation_viz import generate_stage_2_2_rerun
from stage_2.urdf_kinematics import read_binary_stl_triangles

ARTIFACTS_DIR = artifacts_dir("stage_2")
STAGE_2_DIR = Path(__file__).resolve().parent

DEFAULT_URDF = URDF_PATH
DEFAULT_THREE_LOCATOR_BIN = Path("/home/shawn/pika_ros/install/pika_locator/lib/pika_locator/three_locator_node")


# ---------------------------------------------------------------------------
# Part B: 松灵 Pika 驱动二进制偏移核验
# ---------------------------------------------------------------------------


def _verify_publish_pose_mul_order(disasm: str) -> bool:
    """校验 publish_pose 反汇编确实先以 0x400(M_rot) 为右操作数执行首乘，再以 0x480(M_trans) 执行次乘。"""
    m_rot = re.search(r"lea\s+0x400\(%r\w+\),(%r\w+)", disasm)
    m_tr = re.search(r"lea\s+0x480\(%r\w+\),(%r\w+)", disasm)
    mul_calls = [m.start() for m in re.finditer(r"::operator\*<", disasm)]
    if m_rot is None or m_tr is None or len(mul_calls) < 2:
        return False
    reg_rot, reg_tr = m_rot.group(1), m_tr.group(1)
    if reg_rot == reg_tr:
        return False
    first_slice = disasm[m_rot.end() : mul_calls[0]]
    second_slice = disasm[mul_calls[0] : mul_calls[1]]
    rot_used_first = bool(re.search(rf"mov\s+{re.escape(reg_rot)},%(?:rsi|rdx)\b", first_slice))
    tr_used_first = bool(re.search(rf"mov\s+{re.escape(reg_tr)},%(?:rsi|rdx)\b", first_slice))
    tr_used_second = bool(re.search(rf"mov\s+{re.escape(reg_tr)},%(?:rsi|rdx)\b", second_slice))
    rot_used_second = bool(re.search(rf"mov\s+{re.escape(reg_rot)},%(?:rsi|rdx)\b", second_slice))
    return rot_used_first and not tr_used_first and tr_used_second and not rot_used_second


def inspect_pika_driver_offset(binary_path: Path = DEFAULT_THREE_LOCATOR_BIN) -> dict[str, Any]:
    """检查 three_locator_node 二进制 .rodata 常量，验证驱动已内置 (+0.172, 0, -0.076) m 与 (0, +70°, 180°)。"""
    binary_path = Path(binary_path)
    out: dict[str, Any] = {
        "binary_path": str(binary_path),
        "binary_exists": binary_path.is_file(),
        "expected_rot_rpy_deg": list(PIKA_DRIVER_ROT_RPY_DEG),
        "expected_trans_m": PIKA_DRIVER_TRANS_M.tolist(),
        "multiplication_order": "T_pub = T_tracker_optical @ M_rot(0, +70deg, 180deg) @ M_trans(+0.172, 0, -0.076)",
        "constants_verified_in_binary": False,
        "pika_linear_rail_x_retraction_mm": 0.0,
    }
    if not binary_path.is_file():
        return out

    raw = binary_path.read_bytes()
    targets = {
        "pitch_70deg_rad": math.radians(70.0),
        "yaw_180deg_rad": math.pi,
        "trans_x_m": 0.172,
        "trans_z_m": -0.076,
    }
    found: dict[str, bool] = {}
    for name, val in targets.items():
        packed = struct.pack("<d", val)
        found[name] = packed in raw
    out["binary_sha256"] = hashlib.sha256(raw).hexdigest()
    out["constant_presence"] = found
    out["constants_verified_in_binary"] = all(found.values())

    # 用 objdump 验证构造函数写入 0x400(M_rot) 与 0x480(M_trans)，且 publish_pose 依次右乘 M_rot、M_trans
    try:
        res_ctor = subprocess.run(
            ["objdump", "-d", "-C", "--start-address=0x13c30", "--stop-address=0x13d00", str(binary_path)],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        res_pub = subprocess.run(
            ["objdump", "-d", "-C", "--start-address=0x16e50", "--stop-address=0x16ec0", str(binary_path)],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        out["constructor_xyzrpy2mat_calls"] = res_ctor.stdout.count("ThreeLocator::xyzrpy2Mat")
        out["multiplication_order_verified_in_binary"] = _verify_publish_pose_mul_order(res_pub.stdout)
    except OSError:
        out["constructor_xyzrpy2mat_calls"] = None
        out["multiplication_order_verified_in_binary"] = False
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 2.2 末端刚体平移偏移高精度标定与验证")
    parser.add_argument("--urdf", type=Path, default=DEFAULT_URDF, help="AutoLife S2 URDF 路径")
    parser.add_argument(
        "--reference",
        choices=("pad_bbox_center", "pad_area_centroid", "distal_tip"),
        default="pad_bbox_center",
        help="AutoLife 默认 E* 参考点定义（推荐 pad_bbox_center）",
    )
    parser.add_argument("--pika-pivot-left", type=Path, default=None, help="可选：左 Pika 实测定点旋转位姿目录或 JSON")
    parser.add_argument("--pika-pivot-right", type=Path, default=None, help="可选：右 Pika 实测定点旋转位姿目录或 JSON")
    parser.add_argument("--out-json", type=Path, default=ARTIFACTS_DIR / "stage_2_2_report.json")
    parser.add_argument("--out-rrd", type=Path, default=ARTIFACTS_DIR / "stage_2_2_verify.rrd")
    args = parser.parse_args()

    autolife = compute_autolife_translation_offsets(args.urdf, default_reference=args.reference)
    pika_driver = inspect_pika_driver_offset()
    synth_res, synth_pos, synth_rot = run_synthetic_pivot_benchmark()

    pika_live: dict[str, Any] = {}
    for side, src_path in (("left", args.pika_pivot_left), ("right", args.pika_pivot_right)):
        if src_path is None:
            pika_live[side] = {
                "status": "PENDING_PIVOT_CAPTURE",
                "nominal_t_pika_from_canonical_m": [0.0, 0.0, 0.0],
                "note": "three_locator_node 内部已内置 (+172, 0, -76) mm 标称指尖平移；运行 stage_2/pivot_calibration.py 完成 15 秒定点旋转即可获得 <1 mm 实机残差。",
            }
        else:
            if src_path.is_dir():
                ts, pos, rot = load_pika_pose_dir(src_path)
                pivot_point = "distal_tip"
            else:
                ts, pos, rot, meta = load_pivot_capture_with_metadata(src_path, expected_side=side)
                pivot_point = meta["pivot_point"] or "distal_tip"
            setback = REFERENCE_SETBACK_M[args.reference] - REFERENCE_SETBACK_M[pivot_point]
            pika_live[side] = solve_pivot_calibration(
                pos,
                rot,
                timestamps=ts,
                pivot_point_name=pivot_point,
                tip_to_canonical_setback_m=setback,
            )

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
        "pika_pivot_calibration": pika_live,
        "pika_pivot_synthetic_benchmark": synth_res,
        "rerun_visualization": rv,
    }
    args.out_json.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    print("=== Stage 2.2 刚体平移标定汇总 ===")
    for side in ("left", "right"):
        a = autolife["arms"][side]
        tw = np.asarray(a["t_robot_from_canonical_m"]) * 1000.0
        tc = np.asarray(a["t_in_canonical_dirs_m"]) * 1000.0
        print(
            f"[AutoLife {side:5s}] {args.reference}: wrist={np.round(tw, 3).tolist()} mm | "
            f"canon(前,左,上)={np.round(tc, 3).tolist()} mm | 满开回缩={a['open_90mm_state']['x_retraction_vs_closed_mm']:.2f} mm"
        )
    print(f"[AutoLife 对称性] 左右臂差={autolife['left_right_diff_mm']:.4f} mm | 机载 SHA-256 一致={autolife['onboard_sha256_all_matched']}")
    print(f"[Pika 驱动内置] constants_verified={pika_driver['constants_verified_in_binary']} | trans={pika_driver['expected_trans_m']} m")
    print(f"[Pivot 仿真检验] status={synth_res['status']} | 恢复误差={synth_res['estimation_error_mm']:.4f} mm | 残差 RMS={synth_res['residuals_mm']['rms']:.4f} mm")
    print(f"[Rerun 3D] {rv['rrd_path']} ({rv['rrd_size_mb']} MB, {rv['frames_logged']} 帧)")


__all__ = [
    "ARTIFACTS_DIR",
    "DEFAULT_PAD_CENTER_SETBACK_M",
    "DEFAULT_THREE_LOCATOR_BIN",
    "DEFAULT_URDF",
    "ONBOARD_310_SDK_SHA256",
    "PIKA_DRIVER_ROT_RPY_DEG",
    "PIKA_DRIVER_TRANS_M",
    "REFERENCE_SETBACK_M",
    "STAGE_2_DIR",
    "URDF_PATH",
    "artifacts_dir",
    "compute_autolife_translation_offsets",
    "generate_stage_2_2_rerun",
    "inspect_pika_driver_offset",
    "load_pika_pose_dir",
    "load_pivot_capture_json",
    "load_pivot_capture_with_metadata",
    "main",
    "read_binary_stl_triangles",
    "run_synthetic_pivot_benchmark",
    "s21",
    "solve_pivot_calibration",
]

if __name__ == "__main__":
    main()
