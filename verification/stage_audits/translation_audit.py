"""Stage 2.2 杠杆臂平移验收核心：AutoLife 四连杆偏移精算复用与 Pika 驱动二进制内置偏移核查。"""

from __future__ import annotations

import hashlib
import math
from pathlib import Path
import re
import struct
import subprocess
from typing import Any

from rigid_body.gripper_four_bar import (
    ONBOARD_310_SDK_SHA256,
    _eval_autolife_gripper_at_angle,
    compute_autolife_translation_offsets,
)
from rigid_body.pivot_io import (
    load_pika_pose_dir,
    load_pivot_capture_json,
    load_pivot_capture_with_metadata,
    run_synthetic_pivot_benchmark,
)
from rigid_body.pivot_solver import (
    DEFAULT_PAD_CENTER_SETBACK_M,
    PIKA_DRIVER_ROT_RPY_DEG,
    PIKA_DRIVER_TRANS_M,
    REFERENCE_SETBACK_M,
    solve_pivot_calibration,
)
from rigid_body.stl_mesh import read_binary_stl_triangles

DEFAULT_THREE_LOCATOR_BIN = Path("/home/shawn/pika_ros/install/pika_locator/lib/pika_locator/three_locator_node")


def _verify_publish_pose_mul_order(disasm: str) -> bool:
    """校验 ``publish_pose`` 反汇编确实先以 ``0x400(M_rot)`` 执行首乘，再以 ``0x480(M_trans)`` 执行次乘。"""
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
    """检查 ``three_locator_node`` 二进制 ``.rodata`` 常量与乘序，核验内置 ``(+0.172, 0, -0.076)`` m。"""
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
    found = {name: (struct.pack("<d", val) in raw) for name, val in targets.items()}
    out["binary_sha256"] = hashlib.sha256(raw).hexdigest()
    out["constant_presence"] = found
    out["constants_verified_in_binary"] = all(found.values())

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


__all__ = [
    "DEFAULT_PAD_CENTER_SETBACK_M",
    "DEFAULT_THREE_LOCATOR_BIN",
    "ONBOARD_310_SDK_SHA256",
    "PIKA_DRIVER_ROT_RPY_DEG",
    "PIKA_DRIVER_TRANS_M",
    "REFERENCE_SETBACK_M",
    "_eval_autolife_gripper_at_angle",
    "_verify_publish_pose_mul_order",
    "compute_autolife_translation_offsets",
    "inspect_pika_driver_offset",
    "load_pika_pose_dir",
    "load_pivot_capture_json",
    "load_pivot_capture_with_metadata",
    "read_binary_stl_triangles",
    "run_synthetic_pivot_benchmark",
    "solve_pivot_calibration",
]
