"""Stage 2.2 杠杆臂平移验收核心：AutoLife 四连杆偏移精算复用与 Pika 驱动二进制内置偏移核查。"""

from __future__ import annotations

import hashlib
import math
from pathlib import Path
import re
import struct
import subprocess
from typing import Any

import numpy as np

from embodiment_specs import (
    DEFAULT_PAD_CENTER_SETBACK_M,
    ONBOARD_310_SDK_SHA256,
    REFERENCE_SETBACK_M,
    THREE_LOCATOR_BAKED_RPY_DEG,
    THREE_LOCATOR_BAKED_TRANS_M,
    ArmSide,
    make_autolife_gripper_geom_spec_kwargs,
)
from robot_kinematics import (
    ParallelGripperSpec,
    extract_parallel_gripper_translation_offsets,
    read_binary_stl_triangles,
)
from robot_kinematics.four_bar_contact import _eval_parallel_gripper_at_angle
from spatial_calibration import (
    load_pivot_capture_json,
    load_pivot_capture_with_metadata,
    load_pose_dir,
    run_synthetic_pivot_benchmark,
    solve_pivot_calibration,
)
from verification.paths import EXP_ROOT, URDF_PATH

DEFAULT_THREE_LOCATOR_BIN = Path("/home/shawn/pika_ros/install/pika_locator/lib/pika_locator/three_locator_node")


def _make_autolife_gripper_spec(urdf_path: Path = URDF_PATH) -> ParallelGripperSpec:
    kwargs = make_autolife_gripper_geom_spec_kwargs(EXP_ROOT)
    kwargs["urdf_path"] = Path(urdf_path)
    return ParallelGripperSpec(**kwargs)


def compute_autolife_translation_offsets(
    urdf_path: Path = URDF_PATH,
    *,
    default_reference: str = "pad_bbox_center",
) -> dict[str, Any]:
    """用 AutoLife 规格组装 ``ParallelGripperSpec`` 并调用 ``robot_kinematics`` 平行夹爪接触面提取。"""
    spec = _make_autolife_gripper_spec(urdf_path)
    return extract_parallel_gripper_translation_offsets(
        spec, urdf_path=urdf_path, default_reference=default_reference
    )


def eval_autolife_gripper_at_angle(
    kin: Any,
    side: ArmSide,
    q_deg: float,
    left_tris: np.ndarray,
    right_tris: np.ndarray,
) -> dict[str, Any]:
    """在指定主关节角（度）下计算 AutoLife 四连杆双指接触面几何。"""
    return _eval_parallel_gripper_at_angle(
        kin, _make_autolife_gripper_spec(), side, q_deg, left_tris, right_tris
    )


def _verify_publish_pose_mul_order(disasm: str) -> bool:  # 从反汇编文本校验先乘旋转矩阵再乘平移矩阵的顺序
    """校验 ``publish_pose`` 反汇编确实先以 ``0x400(M_rot)`` 执行首乘，再以 ``0x480(M_trans)`` 执行次乘。"""
    m_rot = re.search(r"lea\s+0x400\(%r\w+\),(%r\w+)", disasm)  # 匹配加载成员偏移 0x400（M_rot）的目标寄存器
    m_tr = re.search(r"lea\s+0x480\(%r\w+\),(%r\w+)", disasm)  # 匹配加载成员偏移 0x480（M_trans）的目标寄存器
    mul_calls = [m.start() for m in re.finditer(r"::operator\*<", disasm)]  # 定位所有矩阵乘法 operator* 调用位置
    if m_rot is None or m_tr is None or len(mul_calls) < 2:  # 缺少任一矩阵地址加载或两次乘法调用时判为未验证
        return False  # 返回验证失败
    reg_rot, reg_tr = m_rot.group(1), m_tr.group(1)  # 提取保存 M_rot 与 M_trans 地址的寄存器名
    if reg_rot == reg_tr:  # 若两寄存器名相同则无法区分乘法次序
        return False  # 保守返回失败避免误判
    first_slice = disasm[m_rot.end() : mul_calls[0]]  # 截取加载 M_rot 到第一次乘法调用之间的指令片段
    second_slice = disasm[mul_calls[0] : mul_calls[1]]  # 截取第一次到第二次乘法调用之间的指令片段
    rot_used_first = bool(re.search(rf"mov\s+{re.escape(reg_rot)},%(?:rsi|rdx)\b", first_slice))  # 判断首乘是否传入 M_rot 作为右/左操作数
    tr_used_first = bool(re.search(rf"mov\s+{re.escape(reg_tr)},%(?:rsi|rdx)\b", first_slice))  # 判断首乘是否误传入 M_trans
    tr_used_second = bool(re.search(rf"mov\s+{re.escape(reg_tr)},%(?:rsi|rdx)\b", second_slice))  # 判断次乘是否传入 M_trans
    rot_used_second = bool(re.search(rf"mov\s+{re.escape(reg_rot)},%(?:rsi|rdx)\b", second_slice))  # 判断次乘是否误重复传入 M_rot
    return rot_used_first and not tr_used_first and tr_used_second and not rot_used_second  # 严格要求首乘仅用 M_rot 且次乘仅用 M_trans


def inspect_pika_driver_offset(binary_path: Path = DEFAULT_THREE_LOCATOR_BIN) -> dict[str, Any]:
    """检查 ``three_locator_node`` 二进制 ``.rodata`` 常量与乘序，核验内置 ``(+0.172, 0, -0.076)`` m。"""
    binary_path = Path(binary_path)
    out: dict[str, Any] = {
        "binary_path": str(binary_path),
        "binary_exists": binary_path.is_file(),
        "expected_rot_rpy_deg": list(THREE_LOCATOR_BAKED_RPY_DEG),
        "expected_trans_m": THREE_LOCATOR_BAKED_TRANS_M.tolist(),
        "multiplication_order": "T_pub = T_tracker_optical @ M_rot(0, +70deg, 180deg) @ M_trans(+0.172, 0, -0.076)",
        "constants_verified_in_binary": False,
        "pika_linear_rail_x_retraction_mm": 0.0,
    }
    if not binary_path.is_file():
        return out

    raw = binary_path.read_bytes()
    targets = {
        "pitch_70deg_rad": math.radians(float(THREE_LOCATOR_BAKED_RPY_DEG[1])),
        "yaw_180deg_rad": math.radians(float(THREE_LOCATOR_BAKED_RPY_DEG[2])),
        "trans_x_m": float(THREE_LOCATOR_BAKED_TRANS_M[0]),
        "trans_z_m": float(THREE_LOCATOR_BAKED_TRANS_M[2]),
    }
    found = {name: (struct.pack("<d", val) in raw) for name, val in targets.items()}  # 按 IEEE-754 小端 double 编码检索各常量是否存在
    out["binary_sha256"] = hashlib.sha256(raw).hexdigest()  # 写入二进制 SHA-256 指纹
    out["constant_presence"] = found  # 记录各项常量的命中布尔值
    out["constants_verified_in_binary"] = all(found.values())  # 全部 4 个常量命中才算常量核验通过

    try:  # 调用 objdump 反汇编构造函数与 publish_pose 段
        res_ctor = subprocess.run(  # 反汇编构造函数地址段统计 xyzrpy2Mat 调用次数
            ["objdump", "-d", "-C", "--start-address=0x13c30", "--stop-address=0x13d00", str(binary_path)],  # 启用 C++ 符号解码并限定构造段范围
            capture_output=True,  # 捕获标准输出与标准错误
            text=True,  # 按文本模式解码输出
            timeout=5,  # 限制最长执行 5 秒防止卡死
            check=False,  # 允许非零退出码而不直接抛异常
        )  # 结束构造函数反汇编调用
        res_pub = subprocess.run(  # 反汇编 publish_pose 地址段校验矩阵乘序
            ["objdump", "-d", "-C", "--start-address=0x16e50", "--stop-address=0x16ec0", str(binary_path)],  # 启用 C++ 符号解码并限定 publish_pose 范围
            capture_output=True,  # 捕获标准输出与标准错误
            text=True,  # 按文本模式解码输出
            timeout=5,  # 限制最长执行 5 秒
            check=False,  # 允许非零退出码
        )  # 结束 publish_pose 反汇编调用
        out["constructor_xyzrpy2mat_calls"] = res_ctor.stdout.count("ThreeLocator::xyzrpy2Mat")  # 统计构造段中矩阵构造方法调用次数
        out["multiplication_order_verified_in_binary"] = _verify_publish_pose_mul_order(res_pub.stdout)  # 解析指令确认先旋转后平移乘序
    except OSError:  # 系统缺失 objdump 或无法执行时降级记录
        out["constructor_xyzrpy2mat_calls"] = None  # 无法统计时记为 None
        out["multiplication_order_verified_in_binary"] = False  # 无法反汇编时标记乘序未验证
    return out  # 返回完整的驱动核查报告


__all__ = [
    "DEFAULT_PAD_CENTER_SETBACK_M",
    "DEFAULT_THREE_LOCATOR_BIN",
    "ONBOARD_310_SDK_SHA256",
    "REFERENCE_SETBACK_M",
    "THREE_LOCATOR_BAKED_RPY_DEG",
    "THREE_LOCATOR_BAKED_TRANS_M",
    "_verify_publish_pose_mul_order",
    "compute_autolife_translation_offsets",
    "eval_autolife_gripper_at_angle",
    "inspect_pika_driver_offset",
    "load_pivot_capture_json",
    "load_pivot_capture_with_metadata",
    "load_pose_dir",
    "read_binary_stl_triangles",
    "run_synthetic_pivot_benchmark",
    "solve_pivot_calibration",
]
