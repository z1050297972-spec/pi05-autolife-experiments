#!/usr/bin/env python3
"""Stage 1 -> Stage 5 端到端闭环连贯验证、四组曲线对比与 AutoLife 310 Rerun 3D 全臂操作回放台。

本模块严格不触碰冻结的 Stage 5 契约 C1 源文件，在真实采集数据 ``bottle_transfer_3camera_1``
（``episode3`` / LeRobot v3.0 ``ep0``，728 帧）上连贯打通 Stage 1-5，并在 Rerun 中通过
AutoLife 310 完整 3D URDF 模型（双臂 7-DOF IK + 双手 4 连杆夹爪）直观验证 Stage 2-4 有效：
  1. Stage 1：调用 ``tool_stage_1_data_filter`` 核验原始 ``episode3`` 多模态同步，并通过导出器
     同源对齐核验原始 ``episode3`` 与 LeRobot ``ep0`` 的逐帧 1:1 身份一致性（杜绝跨 episode 错配）；
  2. Stage 2：加载 ``robot_v2_2.urdf`` 精确 ``T_{robot <- E*}``（``pad_bbox_center``）与 4 连杆夹爪
     361 点全量单调开合曲线，并按 URDF 全部 26 个臂/爪关节位置与速度限位严格门禁；
  3. Stage 3：严格校验 LeRobot v3.0 manifest/Parquet 整数连续无交错索引、action 夹爪与
     下一帧 state 严格一致、单臂世界增量一致性（防共模平移绕过）及 50 步 ``chunk_anchored`` 合成；
  4. Stage 4：独立由 URDF XML 重建前额相机光学系 ``T_{B <- C_robot}`` 交叉核验，在每个 chunk 边界
     不传缓存外参独立调用 ``encode_robot_observation_state_20d`` 闭环核验相机系与双臂相对位姿 ``H_t``；
  5. Stage 5：通过真实 ``SafeMotionExecutor(CLOSED_LOOP_SAFE)`` + ``CanonicalEStar20DAdapter`` +
     ``SafetyGuard``（全部三道实测物理熔断）+ ``GripperMapper`` 驱动原子发布的 7-DOF URDF IK 仿真后端；
  6. 四组曲线对比（Rerun 4-Tab + 4-Panel SVG + JSON 量化证据）：
     - Group 1（未处理 UMI+Ego）：原始 Pika 世界系 ``W`` 位姿、原始 tracker 局部增量、原始夹爪 ``mm``；
     - Group 2（未处理 AutoLife）：原始 AutoLife 基座系 ``B`` 手腕法兰位姿、原始手腕局部增量（含 ``Rx(+90°)``
       与 ``229.08 mm`` 杠杆臂）、原始 ROS 2 夹爪电机 ``[0..360 deg]``（反向）；
     - Group 3（经 Stage 2-4 处理后的 UMI+Ego）：规范 ``E*`` 局部增量、相机系 ``C`` / 双臂相对 ``H_t`` 与 ``g in [0,1]``；
     - Group 4（经 Stage 2-4 处理后的 AutoLife）：由 AutoLife 7-DOF URDF FK 还原回规范 ``E*`` 局部增量、
       ``encode_robot_observation_state_20d`` 与 ``g in [0,1]``（与 Group 3 完全重合）。

零 torch / 零 lerobot / 零顶层 rclpy / 零 scipy 依赖（PyArrow/PyAV/OpenCV/Rerun 按需延迟导入）。
"""

from __future__ import annotations

import argparse
import html
import importlib.util
import json
import math
import sys
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

STAGE_5_DIR = Path(__file__).resolve().parent
EXP_ROOT = STAGE_5_DIR.parent
for _p in (
    EXP_ROOT,
    EXP_ROOT / "stage_1",
    EXP_ROOT / "stage_2",
    EXP_ROOT / "stage_3",
    EXP_ROOT / "stage_4",
):
    _ps = str(_p)
    if _ps not in sys.path:
        sys.path.insert(0, _ps)

import stage_2_1_orientation as s21  # noqa: E402
import stage_2_2_translation as s22  # noqa: E402
import stage_2_3_se3_alignment as s23  # noqa: E402
import stage_3_action_delta as s3  # noqa: E402
import stage_4_state_camera as s4  # noqa: E402
import tool_stage_1_data_filter as s1  # noqa: E402

from stage_5 import (  # noqa: E402
    ActionChunkInput,
    ArmSide,
    CanonicalEStar20DAdapter,
    DEFAULT_GRIPPER_MAPPER,
    ExecutionMode,
    GripperMapper,
    ObservationReadError,
    REQUIRED_EEF_COMMAND_KEYS,
    RobotObservation,
    SafeMotionExecutor,
    SafetyConfig,
    VALID_ARM_SIDES,
    align_quat_hemisphere,
    quat_xyzw_to_rotmat,
    rotmat_to_quat_xyzw,
    validate_eef_command_payload,
    validate_gripper_command_payload,
)

# 默认真实路径（显式传入时均 fail-fast 校验存在性）
DEFAULT_URDF = EXP_ROOT / "autolife_s2_urdf/descriptions/urdfs/robot_v2_2.urdf"
DEFAULT_INIT_POSE_JSON = STAGE_5_DIR / "rollout_init_pose.json"
_UNSET_INIT_POSE: object = object()
DEFAULT_RAW_EPISODE = Path("/home/shawn/pika_datasets/bottle_transfer_3camera_1/episode3")
DEFAULT_LEROBOT_DATASET = Path("/home/shawn/pika_datasets/bottle_transfer_3camera_1_lerobot_pi05")
DEFAULT_PIKA_EXPORTER = Path("/home/shawn/pika_studio/assets/pika_ros_scripts/data_tools/pika_to_lerobot_pi05.py")
DEFAULT_OUT_JSON = STAGE_5_DIR / "stage_1_to_5_e2e_report.json"
DEFAULT_OUT_RRD = STAGE_5_DIR / "stage_1_to_5_e2e_autolife.rrd"
DEFAULT_OUT_SVG = STAGE_5_DIR / "images/stage_1_to_5_e2e_proof.svg"

AUTOLIFE_LEG_WAIST_JOINTS: tuple[str, ...] = (
    "Joint_Ankle",
    "Joint_Knee",
    "Joint_Waist_Pitch",
    "Joint_Waist_Yaw",
)
DEFAULT_NECK_DEG: tuple[float, float, float] = (0.0, -25.0, 0.0)
# 配合实机 rollout_init_pose.json 下肢微屈与颈部低头位姿，沿 +X_B 前移 12 cm，
# 使双臂在桌面高度（Z≈1.07-1.17 m）保持充裕 7-DOF 关节限位裕度且追踪精度达 0.007 mm。
DEFAULT_READY_OFFSET_M: tuple[float, float, float] = (0.12, 0.0, 0.0)
DEFAULT_CHUNK_SIZE: int = 50
DEFAULT_K_EXEC: int = 10
# 8.0 Hz 安全联调回放频率（<= recommended_bringup_hz=10.0 Hz），保证 728 帧全序列满足
# robot_v2_2.urdf 夹爪 1.0 rad/s 速度硬限（实测峰值 0.958 rad/s < 1.0 rad/s）且零夹爪限幅。
DEFAULT_CONTROL_HZ: float = 8.0
DEFAULT_PREROLL_STEPS: int = 24
DATASET_NATIVE_FPS: float = 30.0
DEFAULT_PIKA_MAX_OPEN_MM: float = 96.7

AUTOLIFE_ARM_JOINT_SUFFIXES: tuple[str, ...] = (
    "Shoulder_Inner",
    "Shoulder_Outer",
    "UpperArm",
    "Elbow",
    "Forearm",
    "Wrist_Upper",
    "Wrist_Lower",
)
AUTOLIFE_GRIPPER_MIMICS: tuple[tuple[str, float], ...] = (
    ("", 1.0),
    ("_Left_Inner_Knuckle", 1.0),
    ("_Left_Finger", -1.0),
    ("_Right_Outer_Knuckle", -1.0),
    ("_Right_Inner_Knuckle", -1.0),
    ("_Right_Finger", 1.0),
)


# ---------------------------------------------------------------------------
# 严格校验与纯 NumPy SO(3) 原语
# ---------------------------------------------------------------------------


def _assert_pure_ascii(text: str, field_name: str = "label") -> str:
    """强制所有 Rerun UI 文本为纯 ASCII（32..126），杜绝 egui 中文字形乱码。"""
    if not isinstance(text, str):
        raise TypeError(f"{field_name} must be str, got {type(text).__name__}.")
    bad = [ch for ch in text if ord(ch) < 32 or ord(ch) > 126]
    if bad:
        raise ValueError(f"{field_name} contains non-ASCII characters {bad!r}: {text!r}")
    return text


def _is_bool_like(v: Any) -> bool:
    return isinstance(v, (bool, np.bool_))


def _req_strict_int(value: Any, name: str, *, min_val: int | None = None, max_val: int | None = None) -> int:
    if isinstance(value, np.ndarray) or _is_bool_like(value) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be a strict int, got {type(value).__name__}: {value!r}")
    iv = int(value)
    if min_val is not None and iv < min_val:
        raise ValueError(f"{name}={iv} must be >= {min_val}.")
    if max_val is not None and iv > max_val:
        raise ValueError(f"{name}={iv} must be <= {max_val}.")
    return iv


def _req_finite_float(value: Any, name: str, *, min_val: float | None = None, max_val: float | None = None) -> float:
    if isinstance(value, np.ndarray) or _is_bool_like(value) or isinstance(
        value, (str, bytes, complex, np.complexfloating, np.timedelta64, np.datetime64)
    ):
        raise ValueError(f"{name} must be finite real, got {type(value).__name__}: {value!r}")
    try:
        fv = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must be finite real, got {type(value).__name__}: {value!r}") from exc
    if not math.isfinite(fv):
        raise ValueError(f"{name} must be finite, got {value!r}")
    if min_val is not None and fv < min_val:
        raise ValueError(f"{name}={fv} must be >= {min_val}.")
    if max_val is not None and fv > max_val:
        raise ValueError(f"{name}={fv} must be <= {max_val}.")
    return fv


def _parse_finite_vec(value: Any, length: int, name: str) -> np.ndarray:
    if isinstance(value, np.ma.MaskedArray):
        raise ValueError(f"{name} must not be a MaskedArray.")
    if isinstance(value, np.ndarray):
        if value.dtype == np.bool_ or value.dtype.kind not in ("i", "u", "f") or value.ndim != 1 or value.shape[0] != length:
            raise ValueError(f"{name} must be 1D numeric len {length}, got shape={value.shape}, dtype={value.dtype}")
        out = value.astype(np.float64, copy=True)
        if not np.all(np.isfinite(out)):
            raise ValueError(f"{name} contains non-finite values.")
        return out
    if not isinstance(value, (list, tuple)) or len(value) != length:
        raise ValueError(f"{name} must be a length-{length} numeric sequence.")
    return np.array([_req_finite_float(item, f"{name}[{i}]") for i, item in enumerate(value)], dtype=np.float64)


def _rpy_to_rotmat(rpy: Sequence[float]) -> np.ndarray:
    r, p, y = float(rpy[0]), float(rpy[1]), float(rpy[2])
    cr, sr = math.cos(r), math.sin(r)
    cp, sp = math.cos(p), math.sin(p)
    cy, sy = math.cos(y), math.sin(y)
    return np.array(
        [
            [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
            [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
            [-sp, cp * sr, cp * cr],
        ],
        dtype=np.float64,
    )


def _axis_angle_to_rotmat(axis: np.ndarray, angle_rad: float) -> np.ndarray:
    if abs(angle_rad) < 1e-15:
        return np.eye(3, dtype=np.float64)
    ax = np.asarray(axis, dtype=np.float64)
    c, s = math.cos(angle_rad), math.sin(angle_rad)
    t = 1.0 - c
    x, y, z = float(ax[0]), float(ax[1]), float(ax[2])
    return np.array(
        [
            [t * x * x + c, t * x * y - s * z, t * x * z + s * y],
            [t * x * y + s * z, t * y * y + c, t * y * z - s * x],
            [t * x * z - s * y, t * y * z + s * x, t * z * z + c],
        ],
        dtype=np.float64,
    )


def _rotmat_to_rotvec(R: np.ndarray) -> np.ndarray:
    sv = 0.5 * np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]], dtype=np.float64)
    st = float(np.linalg.norm(sv))
    ct = max(-1.0, min(1.0, 0.5 * (float(np.trace(R)) - 1.0)))
    theta = math.atan2(st, ct)
    if theta < 1e-12:
        return sv.copy()
    if ct >= 0.0 or st > 1e-6:
        return np.zeros(3, dtype=np.float64) if st == 0.0 else (theta / st) * sv
    B = R + np.eye(3, dtype=np.float64)
    axis = B[:, int(np.argmax(np.linalg.norm(B, axis=0)))]
    n = float(np.linalg.norm(axis))
    axis = axis / n if n > 1e-12 else np.array([1.0, 0.0, 0.0], dtype=np.float64)
    proj = float(np.dot(axis, sv))
    if abs(proj) > 1e-12:
        if proj < 0.0:
            axis = -axis
    else:
        for c in axis:
            if abs(float(c)) > 1e-12:
                if c < 0.0:
                    axis = -axis
                break
    return theta * axis


def _validate_se3_matrix(T: Any, name: str) -> np.ndarray:
    """严格校验 4x4 有限刚体变换矩阵 SE(3)（拦截混杂 bool/NaN/Inf/非正交旋转矩阵）。"""
    if isinstance(T, np.ma.MaskedArray):
        raise ValueError(f"{name} must not be a MaskedArray.")
    if isinstance(T, np.ndarray):
        if T.shape != (4, 4):
            raise ValueError(f"{name} must have shape (4, 4), got {T.shape}")
        if T.dtype == np.bool_:
            raise ValueError(f"{name} must be numeric, not bool.")
        if T.dtype == object:
            out = np.array(
                [[_req_finite_float(T[r, c], f"{name}[{r},{c}]") for c in range(4)] for r in range(4)],
                dtype=np.float64,
            )
        elif T.dtype.kind not in ("i", "u", "f"):
            raise ValueError(f"{name} must be numeric, got dtype={T.dtype}")
        else:
            out = T.astype(np.float64, copy=True)
    elif isinstance(T, (list, tuple)) and len(T) == 4 and all(isinstance(row, (list, tuple)) and len(row) == 4 for row in T):
        out = np.array(
            [[_req_finite_float(T[r][c], f"{name}[{r}][{c}]") for c in range(4)] for r in range(4)],
            dtype=np.float64,
        )
    else:
        raise ValueError(f"{name} must be a (4, 4) numeric array or nested sequence.")
    if not np.all(np.isfinite(out)):
        raise ValueError(f"{name} contains non-finite values.")
    if float(np.max(np.abs(out[3] - np.array([0.0, 0.0, 0.0, 1.0])))) > 1e-6:
        raise ValueError(f"{name} bottom row must be [0, 0, 0, 1].")
    R = out[:3, :3]
    if float(np.max(np.abs(R.T @ R - np.eye(3)))) > 1e-4 or abs(float(np.linalg.det(R)) - 1.0) > 1e-4:
        raise ValueError(f"{name} upper-left 3x3 is not a valid SO(3) rotation matrix.")
    return out


def _se3_error(T_target: np.ndarray, T_actual: np.ndarray) -> tuple[float, float]:
    pos_mm = float(np.linalg.norm(T_target[:3, 3] - T_actual[:3, 3]) * 1000.0)
    rot_rad = float(np.linalg.norm(_rotmat_to_rotvec(T_target[:3, :3] @ T_actual[:3, :3].T)))
    return pos_mm, math.degrees(rot_rad)


def _pose_to_se3(pos: Sequence[float] | np.ndarray, quat_xyzw: Sequence[float] | np.ndarray) -> np.ndarray:
    q = _parse_finite_vec(quat_xyzw, 4, "quat_xyzw")
    qn = float(np.linalg.norm(q))
    if not (abs(qn - 1.0) <= 1e-4):
        raise ValueError(f"quat_xyzw must be unit-length (|norm-1|<=1e-4), got norm={qn:.6g}")
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = quat_xyzw_to_rotmat(q)
    T[:3, 3] = _parse_finite_vec(pos, 3, "pos")
    return T


def _local_step_deltas(T_seq: Sequence[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """计算相邻 SE(3) 序列的局部坐标系增量 (dp_mm: (N,3), drpy_deg: (N,3))，首帧为 0。"""
    n = len(T_seq)
    dp_mm = np.zeros((n, 3), dtype=np.float64)
    drpy_deg = np.zeros((n, 3), dtype=np.float64)
    for k in range(1, n):
        dT = s3.compute_local_delta_se3(T_seq[k - 1], T_seq[k])
        dp_mm[k] = dT[:3, 3] * 1000.0
        drpy_deg[k] = np.degrees(_rotmat_to_rotvec(dT[:3, :3]))
    return dp_mm, drpy_deg


def _pearson_corr(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) < 2 or len(b) < 2:
        return 0.0
    sa, sb = float(np.std(a)), float(np.std(b))
    if sa < 1e-12 or sb < 1e-12:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


def _sanitize_json_strict(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _sanitize_json_strict(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json_strict(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return _sanitize_json_strict(obj.tolist())
    if isinstance(obj, (np.floating, float)):
        val = float(obj)
        if not math.isfinite(val):
            raise ValueError(f"Non-finite float encountered in JSON report: {val!r}")
        return val
    if isinstance(obj, (np.integer, int)) and not isinstance(obj, (bool, np.bool_)):
        return int(obj)
    if isinstance(obj, (bool, np.bool_)):
        return bool(obj)
    return obj


# ---------------------------------------------------------------------------
# AutoLife 310 7-DOF 数值雅可比阻尼最小二乘 IK + 4 连杆夹爪运动学
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _UrdfJointSpec:
    name: str
    joint_type: str
    parent: str
    child: str
    T0: np.ndarray
    axis: np.ndarray
    lower: float
    upper: float
    velocity_limit: float


def load_rollout_init_pose_json(pose_json_path: Path | str) -> dict[str, Any]:
    """严格解析实机采集的 rollout_init_pose.json（下肢/腰部 4 轴 + 颈部 3 轴 + 双臂 7 轴 + 通信健康 + 实测腕/头 EEF）。"""
    p = Path(pose_json_path).resolve()
    if not p.is_file():
        raise FileNotFoundError(f"rollout_init_pose.json not found: {p}")
    try:
        raw = json.loads(p.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON in rollout_init_pose.json {p}: {exc}") from exc
    if not isinstance(raw, dict):
        raise ValueError(f"rollout_init_pose.json must be a JSON object: {p}")
    jmsg = raw.get("raw_joints_msg")
    obs = raw.get("stage5_observation")
    eef = raw.get("raw_eef_msg")
    if not isinstance(jmsg, dict) or not isinstance(obs, dict) or not isinstance(eef, dict):
        raise ValueError("rollout_init_pose.json missing 'raw_joints_msg', 'stage5_observation', or 'raw_eef_msg'.")

    def _validate_comm_flags(sec: Mapping[str, Any], section_key: str, length: int) -> None:
        flags = sec.get("communication_lost")
        if not isinstance(flags, list) or len(flags) != length:
            raise ValueError(
                f"rollout_init_pose.json missing or invalid raw_joints_msg.{section_key}.communication_lost (expected len {length})."
            )
        for idx, flag in enumerate(flags):
            if not isinstance(flag, bool):
                raise ValueError(
                    f"rollout_init_pose.json raw_joints_msg.{section_key}.communication_lost[{idx}] must be bool, got {flag!r}."
                )
            if flag:
                raise ValueError(
                    f"rollout_init_pose.json reports communication_lost=True at raw_joints_msg.{section_key}[{idx}]."
                )

    def _extract_pos(section_key: str, length: int) -> np.ndarray:
        sec = jmsg.get(section_key)
        if not isinstance(sec, dict) or "position" not in sec:
            raise ValueError(f"rollout_init_pose.json missing raw_joints_msg.{section_key}.position")
        _validate_comm_flags(sec, section_key, length)
        return _parse_finite_vec(sec["position"], length, f"{section_key}.position")

    lw_pos = _extract_pos("leg_waist_joint_state", 4)
    nk_pos = _extract_pos("neck_joint_state", 3)
    la_pos = _extract_pos("left_arm_joint_state", 7)
    ra_pos = _extract_pos("right_arm_joint_state", 7)
    g_motor_deg: dict[ArmSide, float] = {}
    for g_side, g_key in (("left", "left_gripper_state"), ("right", "right_gripper_state")):
        g_sec = jmsg.get(g_key)
        if not isinstance(g_sec, dict) or "position" not in g_sec:
            raise ValueError(f"rollout_init_pose.json missing or invalid raw_joints_msg.{g_key}.position")
        _validate_comm_flags(g_sec, g_key, 1)
        g_motor_deg[g_side] = _req_finite_float(
            _parse_finite_vec(g_sec["position"], 1, f"{g_key}.position")[0],
            f"{g_key}.position[0]",
            min_val=0.0,
            max_val=360.0,
        )

    extra_joints_deg = {name: float(val) for name, val in zip(AUTOLIFE_LEG_WAIST_JOINTS, lw_pos)}

    # 若 stage5_observation 同时携带镜像关节角字段，强制校验二者一致，防止半编辑错配
    for obs_k, raw_v, n_len in (
        ("neck_deg", nk_pos, 3),
        ("left_arm_deg", la_pos, 7),
        ("right_arm_deg", ra_pos, 7),
    ):
        if obs_k in obs and obs[obs_k] is not None:
            obs_v = _parse_finite_vec(obs[obs_k], n_len, f"stage5_observation.{obs_k}")
            if float(np.max(np.abs(obs_v - raw_v))) > 1e-4:
                raise ValueError(
                    f"rollout_init_pose.json mismatch between stage5_observation.{obs_k} and raw_joints_msg."
                )

    for req_k in ("left_pos", "left_quat_xyzw", "right_pos", "right_quat_xyzw", "left_gripper_01", "right_gripper_01"):
        if req_k not in obs:
            raise ValueError(f"rollout_init_pose.json missing stage5_observation.{req_k}")

    init_grip_01: dict[ArmSide, float] = {}
    for side in VALID_ARM_SIDES:
        g01 = _req_finite_float(obs[f"{side}_gripper_01"], f"stage5_observation.{side}_gripper_01", min_val=0.0, max_val=1.0)
        if side in g_motor_deg:
            g_from_m = DEFAULT_GRIPPER_MAPPER.motor_deg_to_gripper_01(g_motor_deg[side])
            if abs(g01 - g_from_m) > 1e-4:
                raise ValueError(
                    f"rollout_init_pose.json mismatch between stage5_observation.{side}_gripper_01={g01:.6f} "
                    f"and raw_joints_msg.{side}_gripper_state={g_from_m:.6f}."
                )
        init_grip_01[side] = g01

    def _extract_raw_eef(pose_key: str) -> np.ndarray:
        sub = eef.get(pose_key)
        if not isinstance(sub, dict) or "position" not in sub or "rotation" not in sub:
            raise ValueError(f"rollout_init_pose.json missing raw_eef_msg.{pose_key}.position/rotation")
        return _pose_to_se3(sub["position"], sub["rotation"])

    T_meas: dict[ArmSide, np.ndarray] = {
        "left": _pose_to_se3(obs["left_pos"], obs["left_quat_xyzw"]),
        "right": _pose_to_se3(obs["right_pos"], obs["right_quat_xyzw"]),
    }
    T_raw_wrist: dict[ArmSide, np.ndarray] = {
        "left": _extract_raw_eef("left_eef_pose"),
        "right": _extract_raw_eef("right_eef_pose"),
    }
    T_meas_head = _extract_raw_eef("head_pose")
    return {
        "path": str(p),
        "node_id": str(raw.get("node_id", "")),
        "leg_waist_deg": extra_joints_deg,
        "neck_deg": nk_pos,
        "arm_rest_deg": {"left": la_pos, "right": ra_pos},
        "initial_gripper_01": init_grip_01,
        "measured_T_wrist": T_meas,
        "raw_T_wrist": T_raw_wrist,
        "measured_T_head": T_meas_head,
    }


class Autolife7DofArmIK:
    """AutoLife 310 双臂 7-DOF 精确正向运动学、解析几何雅可比、URDF 限位解析与阻尼最小二乘 IK。"""

    def __init__(
        self,
        urdf_path: Path | str = DEFAULT_URDF,
        *,
        neck_deg: Sequence[float] = DEFAULT_NECK_DEG,
        extra_joints_deg: Mapping[str, float] | None = None,
        arm_rest_deg: Mapping[ArmSide, Sequence[float]] | None = None,
    ) -> None:
        self._urdf_path = Path(urdf_path).resolve()
        if not self._urdf_path.is_file():
            raise FileNotFoundError(f"AutoLife URDF not found: {self._urdf_path}")
        self._neck_deg = _parse_finite_vec(neck_deg, 3, "neck_deg")
        self._extra_joints_deg: dict[str, float] = {}
        if extra_joints_deg is not None:
            for k, v in extra_joints_deg.items():
                self._extra_joints_deg[str(k)] = _req_finite_float(v, f"extra_joints_deg[{k!r}]")
        self._base_q_rad: dict[str, float] = {
            jname: math.radians(float(ang))
            for jname, ang in zip(s4.AUTOLIFE_NECK_JOINTS, self._neck_deg)
        }
        for jname, ang in self._extra_joints_deg.items():
            self._base_q_rad[jname] = math.radians(float(ang))

        tree = ET.parse(self._urdf_path)
        root = tree.getroot()
        self._joints: dict[str, _UrdfJointSpec] = {}
        self._parent_joint: dict[str, str] = {}
        for j in root.findall("joint"):
            name = j.attrib["name"]
            jtype = j.attrib["type"]
            parent = j.find("parent").attrib["link"]  # type: ignore[union-attr]
            child = j.find("child").attrib["link"]  # type: ignore[union-attr]
            orig = j.find("origin")
            xyz = (
                np.array([float(x) for x in orig.attrib.get("xyz", "0 0 0").split()], dtype=np.float64)
                if orig is not None
                else np.zeros(3, dtype=np.float64)
            )
            rpy = (
                np.array([float(x) for x in orig.attrib.get("rpy", "0 0 0").split()], dtype=np.float64)
                if orig is not None
                else np.zeros(3, dtype=np.float64)
            )
            ax = j.find("axis")
            axis = (
                np.array([float(x) for x in ax.attrib.get("xyz", "1 0 0").split()], dtype=np.float64)
                if ax is not None
                else np.array([1.0, 0.0, 0.0], dtype=np.float64)
            )
            ax_norm = float(np.linalg.norm(axis))
            if ax_norm > 1e-12:
                axis = axis / ax_norm
            lim = j.find("limit")
            lo = float(lim.attrib.get("lower", str(-math.pi))) if lim is not None else -math.pi
            hi = float(lim.attrib.get("upper", str(math.pi))) if lim is not None else math.pi
            vel = float(lim.attrib.get("velocity", "10.0")) if lim is not None else 10.0
            T0 = np.eye(4, dtype=np.float64)
            T0[:3, :3] = _rpy_to_rotmat(rpy)
            T0[:3, 3] = xyz
            self._joints[name] = _UrdfJointSpec(name, jtype, parent, child, T0, axis, lo, hi, vel)
            self._parent_joint[child] = name

        self._chains: dict[ArmSide, list[_UrdfJointSpec]] = {}
        self._arm_joint_names: dict[ArmSide, tuple[str, ...]] = {}
        self._arm_lower: dict[ArmSide, np.ndarray] = {}
        self._arm_upper: dict[ArmSide, np.ndarray] = {}
        self._arm_vel_limits: dict[ArmSide, np.ndarray] = {}
        self._q_rest: dict[ArmSide, np.ndarray] = {
            "left": np.radians(
                _parse_finite_vec(arm_rest_deg["left"], 7, "arm_rest_deg['left']")
                if (arm_rest_deg is not None and "left" in arm_rest_deg)
                else np.array([-25.0, -15.0, 15.0, 90.0, 0.0, 0.0, 0.0], dtype=np.float64)
            ),
            "right": np.radians(
                _parse_finite_vec(arm_rest_deg["right"], 7, "arm_rest_deg['right']")
                if (arm_rest_deg is not None and "right" in arm_rest_deg)
                else np.array([25.0, 15.0, -15.0, -90.0, 0.0, 0.0, 0.0], dtype=np.float64)
            ),
        }
        for side in VALID_ARM_SIDES:
            cap = side.capitalize()
            tip_link = f"Link_{cap}_Wrist_Lower_to_Gripper"
            chain = self._chain_to(tip_link)
            names = tuple(f"Joint_{cap}_{sfx}" for sfx in AUTOLIFE_ARM_JOINT_SUFFIXES)
            for n in names:
                if n not in self._joints:
                    raise ValueError(f"Expected 7-DOF joint {n!r} missing from URDF {self._urdf_path}")
            self._chains[side] = chain
            self._arm_joint_names[side] = names
            self._arm_lower[side] = np.array([self._joints[n].lower for n in names], dtype=np.float64)
            self._arm_upper[side] = np.array([self._joints[n].upper for n in names], dtype=np.float64)
            self._arm_vel_limits[side] = np.array([self._joints[n].velocity_limit for n in names], dtype=np.float64)
            q_r = self._q_rest[side]
            if np.any(q_r < self._arm_lower[side] - 1e-6) or np.any(q_r > self._arm_upper[side] + 1e-6):
                raise ValueError(f"arm_rest_deg[{side!r}] exceeds URDF joint limits.")

        # 严格校验颈部关节与附加躯干/下肢关节均合法、仅限 Link_Zero_Point 之下 revolute 关节、不冲突且不超 URDF 限位
        forbidden_extra: set[str] = set(s4.AUTOLIFE_NECK_JOINTS)
        for side in VALID_ARM_SIDES:
            forbidden_extra.update(self._arm_joint_names[side])
            cap = side.capitalize()
            for sfx, _ in AUTOLIFE_GRIPPER_MIMICS:
                forbidden_extra.add(f"Joint_{cap}_Gripper{sfx}")

        self._head_cam_chain = self._chain_to("Link_Camera_Head_Forehead")
        self._head_link_chain = self._chain_to("Link_Neck_Yaw_to_Head")

        # 仅允许 Link_Zero_Point 之下且非颈/臂/爪的 revolute 机身关节（彻底拒绝底盘移动关节及 prismatic 关节）
        allowed_extra: set[str] = set()
        for jname, sp in self._joints.items():
            if sp.joint_type != "revolute" or jname in forbidden_extra:
                continue
            cur = sp.parent
            while cur != "Link_Zero_Point" and cur in self._parent_joint:
                cur = self._joints[self._parent_joint[cur]].parent
            if cur == "Link_Zero_Point":
                allowed_extra.add(jname)

        for jname, ang_deg in zip(s4.AUTOLIFE_NECK_JOINTS, self._neck_deg):
            if jname not in self._joints:
                raise ValueError(f"Neck joint {jname!r} missing from URDF {self._urdf_path}")
            sp = self._joints[jname]
            q_rad = math.radians(float(ang_deg))
            if q_rad < sp.lower - 1e-6 or q_rad > sp.upper + 1e-6:
                raise ValueError(
                    f"neck_deg {jname}={float(ang_deg):.3f} deg outside URDF limits "
                    f"[{math.degrees(sp.lower):.1f}, {math.degrees(sp.upper):.1f}] deg."
                )
        for jname, ang_deg in self._extra_joints_deg.items():
            if jname in forbidden_extra:
                raise ValueError(f"extra_joints_deg must not override neck/arm/gripper joint {jname!r}.")
            if jname not in allowed_extra:
                raise ValueError(
                    f"extra_joints_deg[{jname!r}] must be a revolute body joint strictly below Link_Zero_Point."
                )
            sp = self._joints[jname]
            q_rad = math.radians(float(ang_deg))
            if q_rad < sp.lower - 1e-6 or q_rad > sp.upper + 1e-6:
                raise ValueError(
                    f"extra_joints_deg[{jname!r}]={float(ang_deg):.3f} deg outside URDF limits "
                    f"[{math.degrees(sp.lower):.1f}, {math.degrees(sp.upper):.1f}] deg."
                )

    def _chain_to(self, link_name: str) -> list[_UrdfJointSpec]:
        chain: list[_UrdfJointSpec] = []
        cur = link_name
        while cur != "Link_Zero_Point" and cur in self._parent_joint:
            jn = self._parent_joint[cur]
            spec = self._joints[jn]
            chain.append(spec)
            cur = spec.parent
        if cur != "Link_Zero_Point":
            raise ValueError(f"Link {link_name!r} does not descend from 'Link_Zero_Point' in {self._urdf_path}")
        chain.reverse()
        return chain

    def arm_joint_names(self, side: ArmSide) -> tuple[str, ...]:
        return self._arm_joint_names[side]

    def joint_limits_rad(self, side: ArmSide) -> tuple[np.ndarray, np.ndarray]:
        return self._arm_lower[side].copy(), self._arm_upper[side].copy()

    def arm_velocity_limits_rad_s(self, side: ArmSide) -> np.ndarray:
        return self._arm_vel_limits[side].copy()

    def gripper_velocity_limit_rad_s(self, side: ArmSide) -> float:
        cap = side.capitalize()
        lims = [
            self._joints[f"Joint_{cap}_Gripper{sfx}"].velocity_limit
            for sfx, _ in AUTOLIFE_GRIPPER_MIMICS
            if f"Joint_{cap}_Gripper{sfx}" in self._joints
        ]
        return float(min(lims)) if lims else 1.0

    def compute_independent_head_link_pose(self) -> np.ndarray:
        """独立由 URDF XML 链计算 Link_Zero_Point -> Link_Neck_Yaw_to_Head 位姿（用于校核实机 raw_eef_msg.head_pose）。"""
        T = np.eye(4, dtype=np.float64)
        for spec in self._head_link_chain:
            T = T @ spec.T0
            if spec.joint_type == "revolute":
                ang = float(self._base_q_rad.get(spec.name, 0.0))
                if abs(ang) > 1e-15:
                    T_rot = np.eye(4, dtype=np.float64)
                    T_rot[:3, :3] = _axis_angle_to_rotmat(spec.axis, ang)
                    T = T @ T_rot
        return T

    def compute_independent_head_camera_optical_pose(self) -> np.ndarray:
        """独立由 URDF XML 链计算 Link_Zero_Point -> Link_Camera_Head_Forehead 光学系位姿（防自引用绕过）。"""
        T = np.eye(4, dtype=np.float64)
        for spec in self._head_cam_chain:
            T = T @ spec.T0
            if spec.joint_type == "revolute":
                ang = float(self._base_q_rad.get(spec.name, 0.0))
                if abs(ang) > 1e-15:
                    T_rot = np.eye(4, dtype=np.float64)
                    T_rot[:3, :3] = _axis_angle_to_rotmat(spec.axis, ang)
                    T = T @ T_rot
        T_opt = T.copy()
        T_opt[:3, :3] = T[:3, :3] @ s4.R_LINK_FROM_OPTICAL
        return T_opt

    def fk_and_jacobian(self, side: ArmSide, q_rad: Sequence[float] | np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if side not in VALID_ARM_SIDES:
            raise ValueError(f"Invalid arm side: {side!r}")
        q = _parse_finite_vec(q_rad, 7, "q_rad")
        names = self._arm_joint_names[side]
        idx_map = {n: k for k, n in enumerate(names)}
        T = np.eye(4, dtype=np.float64)
        origins = np.empty((7, 3), dtype=np.float64)
        axes = np.empty((7, 3), dtype=np.float64)
        for spec in self._chains[side]:
            T = T @ spec.T0
            if spec.name in idx_map:
                k = idx_map[spec.name]
                origins[k] = T[:3, 3]
                axes[k] = T[:3, :3] @ spec.axis
                ang = float(q[k])
            elif spec.joint_type == "revolute":
                ang = float(self._base_q_rad.get(spec.name, 0.0))
            else:
                ang = 0.0
            if spec.joint_type == "revolute" and abs(ang) > 1e-15:
                T_rot = np.eye(4, dtype=np.float64)
                T_rot[:3, :3] = _axis_angle_to_rotmat(spec.axis, ang)
                T = T @ T_rot
        p_end = T[:3, 3]
        J = np.empty((6, 7), dtype=np.float64)
        for k in range(7):
            J[:3, k] = np.cross(axes[k], p_end - origins[k])
            J[3:, k] = axes[k]
        return T, J

    def fk(self, side: ArmSide, q_rad: Sequence[float] | np.ndarray) -> np.ndarray:
        return self.fk_and_jacobian(side, q_rad)[0]

    def solve_ik(
        self,
        side: ArmSide,
        T_target: np.ndarray,
        q_init: Sequence[float] | np.ndarray,
        *,
        max_iter: int = 60,
        damping: float = 0.005,
        w_posture: float = 0.015,
        w_limit: float = 0.01,
        tol_pos_m: float = 1e-7,
        tol_rot_rad: float = 1e-6,
    ) -> tuple[np.ndarray, np.ndarray, float, float]:
        if side not in VALID_ARM_SIDES:
            raise ValueError(f"Invalid arm side: {side!r}")
        T_tgt = s23.validate_se3(T_target)
        q_seed = _parse_finite_vec(q_init, 7, "q_init")
        n_iters = _req_strict_int(max_iter, "max_iter", min_val=1)
        damp = _req_finite_float(damping, "damping", min_val=1e-6, max_val=10.0)
        wp = _req_finite_float(w_posture, "w_posture", min_val=0.0, max_val=10.0)
        wl = _req_finite_float(w_limit, "w_limit", min_val=0.0, max_val=10.0)
        tp_tol = _req_finite_float(tol_pos_m, "tol_pos_m", min_val=1e-12, max_val=1e-3)
        tr_tol = _req_finite_float(tol_rot_rad, "tol_rot_rad", min_val=1e-12, max_val=1e-2)
        lo, hi = self._arm_lower[side], self._arm_upper[side]
        eps_lim = 1e-4
        q = np.clip(q_seed.copy(), lo + eps_lim, hi - eps_lim)
        q_rest = self._q_rest[side]
        mid = 0.5 * (lo + hi)
        span = 0.5 * (hi - lo)
        R_t, p_t = T_tgt[:3, :3], T_tgt[:3, 3]
        W = np.array([1.0, 1.0, 1.0, 0.35, 0.35, 0.35], dtype=np.float64)
        lam2_I = (damp * damp) * np.eye(6, dtype=np.float64)
        I7 = np.eye(7, dtype=np.float64)

        for _ in range(n_iters):
            T_cur, J = self.fk_and_jacobian(side, q)
            e_p = p_t - T_cur[:3, 3]
            e_r = _rotmat_to_rotvec(R_t @ T_cur[:3, :3].T)
            if float(np.linalg.norm(e_p)) < tp_tol and float(np.linalg.norm(e_r)) < tr_tol:
                break
            Jw = J * W[:, None]
            ew = np.concatenate([e_p, e_r]) * W
            J_pinv = Jw.T @ np.linalg.inv(Jw @ Jw.T + lam2_I)
            dq = J_pinv @ ew
            if wp > 0.0 or wl > 0.0:
                N = I7 - J_pinv @ Jw
                dq_null = np.zeros(7, dtype=np.float64)
                if wp > 0.0:
                    dq_null += wp * (q_rest - q)
                if wl > 0.0:
                    dq_null += wl * (-((q - mid) / (span * span)))
                dq = dq + N @ dq_null
            step_norm = float(np.linalg.norm(dq))
            if step_norm > 0.25:
                dq = dq * (0.25 / step_norm)
            q = np.clip(q + dq, lo + eps_lim, hi - eps_lim)

        T_ach = self.fk(side, q)
        pos_err_mm, rot_err_deg = _se3_error(T_tgt, T_ach)
        return q, T_ach, pos_err_mm, rot_err_deg

    def solve_initial(self, side: ArmSide, T_target: np.ndarray) -> tuple[np.ndarray, np.ndarray, float, float]:
        lo, hi = self._arm_lower[side], self._arm_upper[side]
        q_rest = self._q_rest[side]
        seeds = [q_rest, q_rest * 0.6, np.zeros(7, dtype=np.float64), 0.5 * (lo + hi)]
        rng = np.random.default_rng(20261220 if side == "left" else 20261221)
        for _ in range(6):
            seeds.append(rng.uniform(lo * 0.65, hi * 0.65))
        best: tuple[float, np.ndarray, np.ndarray, float, float] | None = None
        for sd in seeds:
            q, T_ach, pe, re = self.solve_ik(side, T_target, sd, max_iter=140, damping=0.008)
            margin_rad = float(np.min(np.minimum(q - lo, hi - q)))
            score = pe + 10.0 * re - 0.15 * margin_rad
            if best is None or score < best[0]:
                best = (score, q, T_ach, pe, re)
        assert best is not None
        return best[1], best[2], best[3], best[4]


class AutolifeGripperKinematics:
    """AutoLife 310 4 连杆夹爪：Stage 5 电机指令 [0..360 deg] <-> 物理间距 [90..0 mm] <-> URDF 主关节角。"""

    def __init__(
        self,
        s22_offsets: Mapping[str, Any],
        *,
        gripper_mapper: GripperMapper = DEFAULT_GRIPPER_MAPPER,
    ) -> None:
        self._gripper_mapper = gripper_mapper
        self._curves: dict[ArmSide, tuple[np.ndarray, np.ndarray]] = {}
        for side in VALID_ARM_SIDES:
            curve = s22_offsets["arms"][side]["opening_curve"]
            gaps_mm = np.array([_req_finite_float(pt["gap_mm"], "gap_mm") for pt in curve], dtype=np.float64)
            q_deg = np.array([_req_finite_float(pt["q_deg"], "q_deg") for pt in curve], dtype=np.float64)
            if len(gaps_mm) < 2 or not np.all(np.diff(gaps_mm) > 0.0) or not np.all(np.diff(q_deg) > 0.0):
                raise ValueError(f"AutoLife {side} opening_curve must be strictly increasing in gap_mm and q_deg.")
            self._curves[side] = (gaps_mm, q_deg)

    def motor_deg_to_urdf_master_deg(self, side: ArmSide, motor_deg: float) -> tuple[float, float]:
        if side not in VALID_ARM_SIDES:
            raise ValueError(f"Invalid arm side: {side!r}")
        m_val = _req_finite_float(motor_deg, "motor_deg")
        gap_cm = self._gripper_mapper.motor_deg_to_gap_cm(m_val, clamp=False)
        gaps_mm, q_deg = self._curves[side]
        gap_mm = max(float(gaps_mm[0]), min(float(gaps_mm[-1]), gap_cm * 10.0))
        urdf_q_deg = float(np.interp(gap_mm, gaps_mm, q_deg))
        return urdf_q_deg, gap_cm

    def gripper_01_to_urdf_master_deg(self, side: ArmSide, gripper_01: float) -> tuple[float, float, float]:
        g_val = _req_finite_float(gripper_01, "gripper_01", min_val=0.0, max_val=1.0)
        motor_deg = self._gripper_mapper.gripper_01_to_motor_deg(g_val, clamp=False)
        urdf_q_deg, gap_cm = self.motor_deg_to_urdf_master_deg(side, motor_deg)
        return urdf_q_deg, motor_deg, gap_cm

    def verify_full_361_monotonicity(self, side: ArmSide) -> dict[str, Any]:
        """全量校验 0..360 deg 全部 361 个电机档位的物理间距与 URDF 主关节角严格单调递减。"""
        gaps: list[float] = []
        qs: list[float] = []
        for m_deg in range(361):
            u_q, gap_cm = self.motor_deg_to_urdf_master_deg(side, float(m_deg))
            gaps.append(gap_cm)
            qs.append(u_q)
        g_arr = np.asarray(gaps, dtype=np.float64)
        q_arr = np.asarray(qs, dtype=np.float64)
        strict_gap = bool(np.all(np.diff(g_arr) < 0.0))
        strict_q = bool(np.all(np.diff(q_arr) < 0.0))
        ok = strict_gap and strict_q and abs(gaps[0] - 9.0) < 1e-6 and abs(gaps[-1] - 0.0) < 1e-6
        return {
            "status": "PASS" if ok else "FAIL",
            "points_checked": 361,
            "strict_gap_decreasing": strict_gap,
            "strict_urdf_q_decreasing": strict_q,
            "open_motor_0deg": {"gap_cm": round(gaps[0], 3), "urdf_q_deg": round(qs[0], 4)},
            "closed_motor_360deg": {"gap_cm": round(gaps[-1], 3), "urdf_q_deg": round(qs[-1], 4)},
        }

    @staticmethod
    def expand_mimic_joints_rad(side: ArmSide, master_q_deg: float) -> dict[str, float]:
        if side not in VALID_ARM_SIDES:
            raise ValueError(f"Invalid arm side: {side!r}")
        q_val = _req_finite_float(master_q_deg, "master_q_deg")
        cap = side.capitalize()
        master_rad = math.radians(q_val)
        return {f"Joint_{cap}_Gripper{sfx}": master_rad * mult for sfx, mult in AUTOLIFE_GRIPPER_MIMICS}


# ---------------------------------------------------------------------------
# 确定性虚拟时钟 + 原子提交 7-DOF URDF IK 仿真后端
# ---------------------------------------------------------------------------


class VirtualClock:
    def __init__(self, *, start_mono_ns: int = 100_000_000_000, start_wall_ns: int = 1_797_702_252_000_000_000) -> None:
        self.mono_ns = _req_strict_int(start_mono_ns, "start_mono_ns", min_val=0)
        self.wall_ns = _req_strict_int(start_wall_ns, "start_wall_ns", min_val=0)

    def monotonic_ns(self) -> int:
        return self.mono_ns

    def wall_ns_now(self) -> int:
        return self.wall_ns

    def sleep(self, dt_s: float) -> None:
        dt = _req_finite_float(dt_s, "dt_s", min_val=0.0)
        if dt > 0.0:
            dn = int(round(dt * 1e9))
            self.mono_ns += dn
            self.wall_ns += dn


class AutolifeUrdfSimBackend:
    """实现 Stage 5 RobotBackend 协议的原子发布 AutoLife 310 全臂 7-DOF IK + 4 连杆夹爪仿真后端。"""

    def __init__(
        self,
        ik_solver: Autolife7DofArmIK,
        gripper_kin: AutolifeGripperKinematics,
        *,
        initial_T_wrist: Mapping[ArmSide, np.ndarray],
        initial_gripper_01: Mapping[ArmSide, float],
        initial_q_rad: Mapping[ArmSide, Sequence[float]] | None = None,
        neck_deg: Sequence[float] = DEFAULT_NECK_DEG,
        clock: VirtualClock | None = None,
        gripper_mapper: GripperMapper = DEFAULT_GRIPPER_MAPPER,
        read_only: bool = False,
        inject_feedback_quat_flip: bool = False,
    ) -> None:
        if not isinstance(read_only, bool) or not isinstance(inject_feedback_quat_flip, bool):
            raise TypeError("read_only and inject_feedback_quat_flip must be strict bool.")
        self._ik = ik_solver
        self._gkin = gripper_kin
        self._neck_deg = _parse_finite_vec(neck_deg, 3, "neck_deg")
        self._clock = clock or VirtualClock()
        self._gripper_mapper = gripper_mapper
        self._read_only = read_only
        self._inject_flip = inject_feedback_quat_flip
        self._closed = False
        self._read_count = 0

        self._q_rad: dict[ArmSide, np.ndarray] = {}
        self._T_ach: dict[ArmSide, np.ndarray] = {}
        self._quat: dict[ArmSide, np.ndarray] = {}
        self._grip_01: dict[ArmSide, float] = {}
        self._grip_motor_deg: dict[ArmSide, float] = {}
        self._grip_urdf_deg: dict[ArmSide, float] = {}
        self._grip_gap_cm: dict[ArmSide, float] = {}

        if not isinstance(initial_T_wrist, Mapping) or set(initial_T_wrist.keys()) != set(VALID_ARM_SIDES):
            raise ValueError("initial_T_wrist must be a mapping with keys {'left', 'right'}.")
        if not isinstance(initial_gripper_01, Mapping) or set(initial_gripper_01.keys()) != set(VALID_ARM_SIDES):
            raise ValueError("initial_gripper_01 must be a mapping with keys {'left', 'right'}.")
        if initial_q_rad is not None:
            if not isinstance(initial_q_rad, Mapping) or set(initial_q_rad.keys()) != set(VALID_ARM_SIDES):
                raise ValueError("initial_q_rad must be None or a mapping with exact keys {'left', 'right'}.")

        init_ik_rec: dict[str, Any] = {}
        for side in VALID_ARM_SIDES:
            T_init_w = _validate_se3_matrix(initial_T_wrist[side], f"initial_T_wrist[{side}]")
            g0 = _req_finite_float(initial_gripper_01[side], f"initial_gripper_01[{side}]", min_val=0.0, max_val=1.0)
            lo, hi = self._ik.joint_limits_rad(side)
            if initial_q_rad is not None:
                q0 = _parse_finite_vec(initial_q_rad[side], 7, f"initial_q_rad[{side}]")
                if np.any(q0 < lo - 1e-6) or np.any(q0 > hi + 1e-6):
                    raise ValueError(f"initial_q_rad[{side}] exceeds URDF joint limits.")
                T_ach = self._ik.fk(side, q0)
                pe, re = _se3_error(T_init_w, T_ach)
                if not (math.isfinite(pe) and math.isfinite(re) and pe < 0.1 and re < 0.05):
                    raise ValueError(
                        f"initial_q_rad[{side}] FK diverges from initial_T_wrist[{side}] "
                        f"(pos_err={pe:.4f} mm, rot_err={re:.4f} deg)."
                    )
            else:
                q0, T_ach, pe, re = self._ik.solve_initial(side, T_init_w)
            self._q_rad[side] = q0
            self._T_ach[side] = T_ach
            self._quat[side] = rotmat_to_quat_xyzw(T_ach[:3, :3])
            u_deg, m_deg, gap_cm = self._gkin.gripper_01_to_urdf_master_deg(side, g0)
            self._grip_01[side] = g0
            self._grip_motor_deg[side] = m_deg
            self._grip_urdf_deg[side] = u_deg
            self._grip_gap_cm[side] = gap_cm
            init_ik_rec[side] = {
                "pos_err_mm": pe,
                "rot_err_deg": re,
                "max_joint_step_deg": 0.0,
                "joint_step_rad": np.zeros(7, dtype=np.float64),
                "min_limit_margin_deg": float(np.degrees(np.min(np.minimum(q0 - lo, hi - q0)))),
            }

        self._pub_eef: list[dict[str, list[float]]] = []
        self._pub_grip: list[dict[str, list[float]]] = []
        self._frame_states: list[dict[str, Any]] = [self._capture_snapshot(init_ik_rec, step_idx=0)]
        self._pending_ik: dict[str, Any] | None = None
        self._pending_mono_ns: int | None = None

    @property
    def is_read_only(self) -> bool:
        return self._read_only

    @property
    def gripper_mapper(self) -> GripperMapper:
        return self._gripper_mapper

    @property
    def published_eef_commands(self) -> list[dict[str, list[float]]]:
        return [dict(c) for c in self._pub_eef]

    @property
    def published_gripper_commands(self) -> list[dict[str, list[float]]]:
        return [dict(c) for c in self._pub_grip]

    @property
    def frame_states(self) -> list[dict[str, Any]]:
        return self._frame_states

    def _capture_snapshot(
        self, ik_rec: Mapping[str, Any], *, step_idx: int, mono_ns_override: int | None = None
    ) -> dict[str, Any]:
        return {
            "step_idx": int(step_idx),
            "mono_ns": int(self._clock.monotonic_ns() if mono_ns_override is None else mono_ns_override),
            "neck_deg": self._neck_deg.copy(),
            "left": {
                "q_rad": self._q_rad["left"].copy(),
                "T_wrist": self._T_ach["left"].copy(),
                "quat_xyzw": self._quat["left"].copy(),
                "gripper_01": float(self._grip_01["left"]),
                "motor_deg": float(self._grip_motor_deg["left"]),
                "urdf_gripper_deg": float(self._grip_urdf_deg["left"]),
                "gap_cm": float(self._grip_gap_cm["left"]),
                "pos_err_mm": float(ik_rec["left"]["pos_err_mm"]),
                "rot_err_deg": float(ik_rec["left"]["rot_err_deg"]),
                "max_joint_step_deg": float(ik_rec["left"]["max_joint_step_deg"]),
                "joint_step_rad": np.asarray(ik_rec["left"]["joint_step_rad"], dtype=np.float64).copy(),
                "min_limit_margin_deg": float(ik_rec["left"]["min_limit_margin_deg"]),
            },
            "right": {
                "q_rad": self._q_rad["right"].copy(),
                "T_wrist": self._T_ach["right"].copy(),
                "quat_xyzw": self._quat["right"].copy(),
                "gripper_01": float(self._grip_01["right"]),
                "motor_deg": float(self._grip_motor_deg["right"]),
                "urdf_gripper_deg": float(self._grip_urdf_deg["right"]),
                "gap_cm": float(self._grip_gap_cm["right"]),
                "pos_err_mm": float(ik_rec["right"]["pos_err_mm"]),
                "rot_err_deg": float(ik_rec["right"]["rot_err_deg"]),
                "max_joint_step_deg": float(ik_rec["right"]["max_joint_step_deg"]),
                "joint_step_rad": np.asarray(ik_rec["right"]["joint_step_rad"], dtype=np.float64).copy(),
                "min_limit_margin_deg": float(ik_rec["right"]["min_limit_margin_deg"]),
            },
        }

    def read_observation(self, timeout_s: float = 1.0) -> RobotObservation:
        _ = timeout_s
        if self._closed:
            raise ObservationReadError("AutolifeUrdfSimBackend is closed.", kind="closed")
        self._read_count += 1
        lq, rq = self._quat["left"].copy(), self._quat["right"].copy()
        if self._inject_flip and (self._read_count % 2 == 0):
            lq, rq = -lq, -rq
        return RobotObservation(
            ts_ns=self._clock.wall_ns_now(),
            left_pos=self._T_ach["left"][:3, 3].copy(),
            left_quat_xyzw=lq,
            right_pos=self._T_ach["right"][:3, 3].copy(),
            right_quat_xyzw=rq,
            left_gripper_01=float(self._grip_01["left"]),
            right_gripper_01=float(self._grip_01["right"]),
            neck_deg=self._neck_deg.copy(),
            left_arm_deg=np.degrees(self._q_rad["left"]).copy(),
            right_arm_deg=np.degrees(self._q_rad["right"]).copy(),
            recv_monotonic_ns=self._clock.monotonic_ns(),
        )

    def publish_eef_pose(self, payload: Mapping[str, Any]) -> None:
        if self._read_only:
            raise PermissionError("AutolifeUrdfSimBackend is read_only; publish_eef_pose forbidden.")
        if self._closed:
            raise RuntimeError("AutolifeUrdfSimBackend is closed.")
        valid = validate_eef_command_payload(payload)

        # 原子预计算双臂 IK：任一臂异常时绝不部分修改状态或残留已发布记录
        staged_q: dict[ArmSide, np.ndarray] = {}
        staged_T: dict[ArmSide, np.ndarray] = {}
        staged_quat: dict[ArmSide, np.ndarray] = {}
        ik_rec: dict[str, Any] = {}
        for side in VALID_ARM_SIDES:
            T_tgt = _pose_to_se3(valid[f"pos_{side}_in_robot"], valid[f"quat_{side}_in_robot"])
            q_prev = self._q_rad[side]
            q_new, T_ach, pe, re = self._ik.solve_ik(
                side, T_tgt, q_prev, max_iter=50, damping=0.005, w_posture=0.0, w_limit=0.0
            )
            lo, hi = self._ik.joint_limits_rad(side)
            dq_abs_rad = np.abs(q_new - q_prev)
            q_raw = rotmat_to_quat_xyzw(T_ach[:3, :3])
            q_al, _ = align_quat_hemisphere(self._quat[side], q_raw)
            staged_q[side] = q_new
            staged_T[side] = T_ach
            staged_quat[side] = q_al
            ik_rec[side] = {
                "pos_err_mm": pe,
                "rot_err_deg": re,
                "max_joint_step_deg": float(np.degrees(np.max(dq_abs_rad))),
                "joint_step_rad": dq_abs_rad,
                "min_limit_margin_deg": float(np.degrees(np.min(np.minimum(q_new - lo, hi - q_new)))),
            }

        # 双臂全部成功后再原子提交
        for side in VALID_ARM_SIDES:
            self._q_rad[side] = staged_q[side]
            self._T_ach[side] = staged_T[side]
            self._quat[side] = staged_quat[side]
        self._pub_eef.append(valid)
        now_mono = int(self._clock.monotonic_ns())
        self._pending_ik = ik_rec
        self._pending_mono_ns = now_mono
        self._frame_states.append(self._capture_snapshot(ik_rec, step_idx=len(self._pub_eef), mono_ns_override=now_mono))

    def publish_gripper(self, payload: Mapping[str, Any]) -> None:
        if self._read_only:
            raise PermissionError("AutolifeUrdfSimBackend is read_only; publish_gripper forbidden.")
        if self._closed:
            raise RuntimeError("AutolifeUrdfSimBackend is closed.")
        valid = validate_gripper_command_payload(payload, gripper_mapper=self._gripper_mapper)

        staged: dict[ArmSide, tuple[float, float, float, float]] = {}
        for side in VALID_ARM_SIDES:
            key = f"{side}_gripper_target_joints_position"
            if key in valid:
                m_deg = float(valid[key][0])
                g_01 = self._gripper_mapper.motor_deg_to_gripper_01(m_deg)
                u_deg, gap_cm = self._gkin.motor_deg_to_urdf_master_deg(side, m_deg)
                staged[side] = (m_deg, g_01, u_deg, gap_cm)

        self._pub_grip.append(valid)
        for side, (m_deg, g_01, u_deg, gap_cm) in staged.items():
            self._grip_motor_deg[side] = m_deg
            self._grip_01[side] = g_01
            self._grip_urdf_deg[side] = u_deg
            self._grip_gap_cm[side] = gap_cm

        # 仅在紧随 publish_eef_pose 后回填当前步，并清空 _pending_ik 防后续独立调用污染旧快照时间戳；
        # 若在首次 publish_eef_pose 之前调用，则仅同步更新 frame_states[0] 夹爪字段。
        if self._pending_ik is not None and len(self._frame_states) > 1:
            self._frame_states[-1] = self._capture_snapshot(
                self._pending_ik, step_idx=len(self._pub_eef), mono_ns_override=self._pending_mono_ns
            )
            self._pending_ik = None
            self._pending_mono_ns = None
        elif len(self._pub_eef) == 0:
            for side in staged:
                self._frame_states[0][side]["gripper_01"] = float(self._grip_01[side])
                self._frame_states[0][side]["motor_deg"] = float(self._grip_motor_deg[side])
                self._frame_states[0][side]["urdf_gripper_deg"] = float(self._grip_urdf_deg[side])
                self._frame_states[0][side]["gap_cm"] = float(self._grip_gap_cm[side])

    def close(self) -> None:
        self._closed = True


# ---------------------------------------------------------------------------
# 数据加载、同源核验与 4 组曲线构造（真实数据 + 显式离线合成）
# ---------------------------------------------------------------------------


def _load_pika_exporter_module(exporter_path: Path) -> Any:
    ep = Path(exporter_path).resolve()
    if not ep.is_file():
        raise FileNotFoundError(f"pika_to_lerobot_pi05 exporter not found: {ep}")
    mod_name = "_stage5_e2e_pika_exporter"
    spec = importlib.util.spec_from_file_location(mod_name, ep)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to load exporter module from {ep}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    try:
        spec.loader.exec_module(mod)
    finally:
        sys.modules.pop(mod_name, None)
    return mod


def _load_raw_episode_aligned_to_exporter(
    raw_episode_dir: Path,
    *,
    handeye_yaml: Path,
    exporter_path: Path = DEFAULT_PIKA_EXPORTER,
) -> dict[str, Any]:
    """按导出器完全一致的同步/裁切逻辑读取原始 episode，用于跨源身份核验与未处理 UMI+Ego 曲线。"""
    ep_dir = Path(raw_episode_dir).resolve()
    he_path = Path(handeye_yaml).resolve()
    if not ep_dir.is_dir():
        raise FileNotFoundError(f"raw_episode_dir not found: {ep_dir}")
    if not he_path.is_file():
        raise FileNotFoundError(f"handeye_yaml not found: {he_path}")

    mod = _load_pika_exporter_module(exporter_path)
    plan = mod.align_trim_and_segment_episode(ep_dir, mod.Stage1Config(mode="umi_ego"), mod.DoubleClickTrimConfig())
    kept = plan.get("kept_segments") or []
    if not kept:
        raise ValueError(f"No kept segments produced from raw episode {ep_dir}")
    seg = kept[0]

    T_W_pika_l = [mod.load_pose_json_se3(ep_dir / "localization/pose/pika_l" / fn) for fn in seg.matched_files["localization/pose/pika_l"]]
    T_W_pika_r = [mod.load_pose_json_se3(ep_dir / "localization/pose/pika_r" / fn) for fn in seg.matched_files["localization/pose/pika_r"]]
    T_W_head = [mod.load_pose_json_se3(ep_dir / "localization/pose/pika_h" / fn) for fn in seg.matched_files["localization/pose/pika_h"]]
    gl_m = [float(mod.load_gripper_json_distance_m(ep_dir / "gripper/encoder/pika_l" / fn)) for fn in seg.matched_files["gripper/encoder/pika_l"]]
    gr_m = [float(mod.load_gripper_json_distance_m(ep_dir / "gripper/encoder/pika_r" / fn)) for fn in seg.matched_files["gripper/encoder/pika_r"]]
    T_head_C = s4.load_ego_extrinsics_se3(he_path)

    recomp_states, recomp_actions, _ = mod.compute_pi05_segment_state_action(
        T_W_pika_l, T_W_pika_r, gl_m, gr_m, mode="umi_ego", T_W_head=T_W_head, T_head_from_C=T_head_C
    )
    return {
        "n_frames": len(T_W_pika_l),
        "T_W_pika_left": T_W_pika_l,
        "T_W_pika_right": T_W_pika_r,
        "T_W_head": T_W_head,
        "T_head_C": T_head_C,
        "raw_gripper_mm_left": np.asarray(gl_m, dtype=np.float64) * 1000.0,
        "raw_gripper_mm_right": np.asarray(gr_m, dtype=np.float64) * 1000.0,
        "recomputed_states_f32": np.asarray(recomp_states, dtype=np.float64),
        "recomputed_actions_f32": np.asarray(recomp_actions, dtype=np.float64),
    }


def _load_lerobot_episode_strict(
    dataset_dir: Path,
    *,
    episode_index: int = 0,
) -> dict[str, Any]:
    """严格校验 meta/info.json、meta/autolife_deploy_meta.json 与 Parquet 整数连续索引并加载指定 episode。"""
    import pyarrow as pa
    import pyarrow.parquet as pq

    ep_idx = _req_strict_int(episode_index, "episode_index", min_val=0)
    ds = Path(dataset_dir).resolve()
    info_path = ds / "meta/info.json"
    deploy_path = ds / "meta/autolife_deploy_meta.json"
    data_dir = ds / "data"
    for lbl, p in (("info.json", info_path), ("autolife_deploy_meta.json", deploy_path)):
        if not p.is_file():
            raise FileNotFoundError(f"LeRobot {lbl} not found: {p}")
    parquet_files = sorted(data_dir.rglob("*.parquet")) if data_dir.is_dir() else []
    if not parquet_files:
        raise FileNotFoundError(f"No Parquet files found under {data_dir}")

    info = json.loads(info_path.read_text(encoding="utf-8"))
    deploy = json.loads(deploy_path.read_text(encoding="utf-8"))
    if not isinstance(info, dict) or not isinstance(deploy, dict):
        raise ValueError("LeRobot manifest files must be JSON objects.")

    mismatches: list[str] = []
    expected_deploy = {
        "action_semantics": "canonical_e_star_20d",
        "action_chunk_representation": "chunk_anchored_se3",
        "parquet_action_storage": "step_delta_e_star_20d_composable_to_chunk_anchored",
        "expected_state_format": "canonical_c_e_star_20d",
        "rotation_6d_order": "column_major_r00_r10_r20_r01_r11_r21",
        "state_dim": 20,
        "action_dim": 20,
    }
    for k, exp in expected_deploy.items():
        actual = deploy.get(k)
        if _is_bool_like(actual) or actual != exp:
            mismatches.append(f"deploy.{k}={actual!r} != {exp!r}")

    feats = info.get("features")
    if not isinstance(feats, dict):
        mismatches.append("info.features missing or not dict")
    else:
        for fk in ("observation.state", "action"):
            fobj = feats.get(fk)
            if not isinstance(fobj, dict):
                mismatches.append(f"info.features[{fk!r}] missing")
                continue
            if fobj.get("dtype") != "float32" or fobj.get("shape") != [20]:
                mismatches.append(f"info.features[{fk!r}] dtype/shape={fobj.get('dtype')}/{fobj.get('shape')}")

    tables = [pq.read_table(pf) for pf in parquet_files]
    tbl = tables[0] if len(tables) == 1 else pa.concat_tables(tables)
    for req_col in ("episode_index", "frame_index", "index", "observation.state", "action"):
        if req_col not in tbl.column_names:
            raise ValueError(f"Parquet missing required column {req_col!r}")

    for col_name in ("episode_index", "frame_index", "index"):
        col = tbl[col_name]
        if not pa.types.is_integer(col.type):
            raise ValueError(f"Parquet column {col_name!r} must be integer, got {col.type}")
        if col.null_count > 0:
            raise ValueError(f"Parquet column {col_name!r} contains {col.null_count} nulls.")

    # 强制提升至 int64 再比较，彻底杜绝 uint8 255->0 回绕漏检
    ep_ids = tbl["episode_index"].to_numpy(zero_copy_only=False).astype(np.int64)
    fr_ids = tbl["frame_index"].to_numpy(zero_copy_only=False).astype(np.int64)
    gl_ids = tbl["index"].to_numpy(zero_copy_only=False).astype(np.int64)
    n_total = len(ep_ids)
    if n_total < 2:
        raise ValueError(f"Parquet has too few rows: {n_total}")
    if not np.array_equal(gl_ids, np.arange(n_total, dtype=np.int64)):
        mismatches.append("Parquet global index column is not contiguous 0..N-1")

    seen_eps: list[int] = []
    idx_cursor = 0
    while idx_cursor < n_total:
        cur_ep = int(ep_ids[idx_cursor])
        end_cursor = idx_cursor + 1
        while end_cursor < n_total and int(ep_ids[end_cursor]) == cur_ep:
            end_cursor += 1
        ep_len = end_cursor - idx_cursor
        if cur_ep in seen_eps:
            mismatches.append(f"Interleaved episode_index={cur_ep} detected")
        elif not seen_eps and cur_ep != 0:
            mismatches.append(f"First episode_index={cur_ep} != 0")
        elif seen_eps and cur_ep != seen_eps[-1] + 1:
            mismatches.append(f"Out-of-order episode_index sequence: {seen_eps[-1]} -> {cur_ep}")
        if ep_len < 2:
            mismatches.append(f"Episode {cur_ep} has fewer than 2 frames ({ep_len})")
        seen_eps.append(cur_ep)
        exp_fr = np.arange(ep_len, dtype=np.int64)
        if not np.array_equal(fr_ids[idx_cursor:end_cursor], exp_fr):
            mismatches.append(f"Non-contiguous frame_index in episode {cur_ep}")
        idx_cursor = end_cursor

    # 强制核对 info.json 中 total_frames / total_episodes 与 Parquet 实际完全一致
    for mk, actual_v in (("total_frames", n_total), ("total_episodes", len(seen_eps))):
        if mk in info:
            mv = info[mk]
            if _is_bool_like(mv) or not isinstance(mv, int) or mv != actual_v:
                mismatches.append(f"info.{mk}={mv!r} != actual {actual_v}")
        else:
            mismatches.append(f"info.{mk} missing")

    if ep_idx not in seen_eps:
        raise ValueError(f"Requested episode_index={ep_idx} not present in dataset (found {seen_eps}).")

    mask = ep_ids == ep_idx
    global_indices = gl_ids[mask].copy()
    states = np.asarray(tbl["observation.state"].to_pylist(), dtype=np.float64)[mask]
    actions = np.asarray(tbl["action"].to_pylist(), dtype=np.float64)[mask]
    if states.shape[0] < 2:
        raise ValueError(f"Selected episode {ep_idx} has fewer than 2 frames ({states.shape[0]}).")
    if not (np.all(np.isfinite(states)) and np.all(np.isfinite(actions))):
        raise ValueError("Parquet states or actions contain NaN/Inf.")
    if states.shape[1] != 20 or actions.shape[1] != 20:
        raise ValueError(f"Unexpected state/action shapes: {states.shape}, {actions.shape}")

    return {
        "dataset_dir": str(ds),
        "episode_index": ep_idx,
        "n_frames": int(states.shape[0]),
        "global_indices": global_indices,
        "states": states,
        "actions": actions,
        "fps": float(info.get("fps", deploy.get("control_hz", DATASET_NATIVE_FPS))),
        "chunk_size": int(deploy.get("chunk_size", DEFAULT_CHUNK_SIZE)),
        "recommended_k_exec": int(deploy.get("recommended_bringup_k_exec", DEFAULT_K_EXEC)),
        "manifest_mismatches": mismatches,
        "info": info,
        "deploy_meta": deploy,
    }


def _build_synthetic_e2e_episode(
    *,
    urdf_path: Path,
    neck_deg: Sequence[float] = DEFAULT_NECK_DEG,
    extra_joints_deg: Mapping[str, float] | None = None,
    reference: str = "pad_bbox_center",
    n_frames: int = 80,
) -> dict[str, Any]:
    """构造物理可达、零外部数据依赖的离线合成 20D 双臂轨迹（含合成未处理世界系 W 位姿）。"""
    nf = _req_strict_int(n_frames, "synthetic_frames", min_val=2)
    T_BC = s4.compute_autolife_head_camera_pose(
        urdf_path, neck_deg=neck_deg, extra_joints_deg=extra_joints_deg or None
    )
    T_CB = np.linalg.inv(T_BC)

    # 构造一个独立任意偏航/偏移的合成 SteamVR 世界系 W_syn，用于模拟真实未处理 Pika 世界坐标差异
    T_Wsyn_B = np.eye(4, dtype=np.float64)
    T_Wsyn_B[:3, :3] = _axis_angle_to_rotmat(np.array([0.0, 0.0, 1.0]), math.radians(38.0))
    T_Wsyn_B[:3, 3] = np.array([-0.15, 0.25, -1.10], dtype=np.float64)

    T_B_El_list: list[np.ndarray] = []
    T_B_Er_list: list[np.ndarray] = []
    T_W_pika_l: list[np.ndarray] = []
    T_W_pika_r: list[np.ndarray] = []
    g_l_list: list[float] = []
    g_r_list: list[float] = []
    for k in range(nf):
        t_s = float(k) / DATASET_NATIVE_FPS
        ph = 1.2 * t_s
        u = float(k) / max(1, nf - 1)
        p_l = np.array([0.52 + 0.04 * math.sin(ph), 0.22 - 0.04 * math.sin(0.5 * ph), 1.18 + 0.025 * math.sin(ph)])
        p_r = np.array([0.48 + 0.04 * math.cos(ph), -0.22 + 0.04 * math.sin(0.5 * ph), 1.16 + 0.025 * math.sin(ph)])
        R_el = _axis_angle_to_rotmat(np.array([0.0, 0.0, 1.0]), math.radians(-10.0 + 8.0 * math.sin(ph)))
        R_er = _axis_angle_to_rotmat(np.array([0.0, 0.0, 1.0]), math.radians(10.0 - 8.0 * math.sin(ph)))
        T_l = s23.make_se3(R_el, p_l)
        T_r = s23.make_se3(R_er, p_r)
        T_B_El_list.append(T_l)
        T_B_Er_list.append(T_r)
        T_W_pika_l.append(T_Wsyn_B @ T_l)
        T_W_pika_r.append(T_Wsyn_B @ T_r)
        g_l_list.append(float(0.85 - 0.25 * math.sin(math.pi * u)))
        g_r_list.append(float(0.55 + 0.35 * math.sin(math.pi * u)))

    states = np.empty((nf, 20), dtype=np.float64)
    actions = np.empty((nf, 20), dtype=np.float64)
    for k in range(nf):
        states[k] = s4._pack_state_20d_from_se3(T_CB @ T_B_El_list[k], g_l_list[k], T_CB @ T_B_Er_list[k], g_r_list[k])
    for k in range(nf - 1):
        dT_l = s3.compute_local_delta_se3(T_B_El_list[k], T_B_El_list[k + 1])
        dT_r = s3.compute_local_delta_se3(T_B_Er_list[k], T_B_Er_list[k + 1])
        actions[k] = s3.pack_bimanual_action_20d(dT_l, g_l_list[k + 1], dT_r, g_r_list[k + 1])
    actions[-1] = s3.pack_bimanual_action_20d(np.eye(4), g_l_list[-1], np.eye(4), g_r_list[-1])

    return {
        "dataset_dir": "offline_synthetic",
        "episode_index": 0,
        "n_frames": nf,
        "global_indices": np.arange(nf, dtype=np.int64),
        "states": states,
        "actions": actions,
        "fps": DATASET_NATIVE_FPS,
        "chunk_size": DEFAULT_CHUNK_SIZE,
        "recommended_k_exec": DEFAULT_K_EXEC,
        "manifest_mismatches": [],
        "reference": reference,
        "raw_aligned": {
            "n_frames": nf,
            "T_W_pika_left": T_W_pika_l,
            "T_W_pika_right": T_W_pika_r,
            "raw_gripper_mm_left": np.asarray(g_l_list, dtype=np.float64) * DEFAULT_PIKA_MAX_OPEN_MM,
            "raw_gripper_mm_right": np.asarray(g_r_list, dtype=np.float64) * DEFAULT_PIKA_MAX_OPEN_MM,
        },
    }


# ---------------------------------------------------------------------------
# Stage 1 -> Stage 5 端到端全链路闭环验收与四组曲线量化对比
# ---------------------------------------------------------------------------


def _build_preroll_step_deltas(
    T_E_start: Mapping[ArmSide, np.ndarray],
    g_start: Mapping[ArmSide, float],
    T_E_target: Mapping[ArmSide, np.ndarray],
    g_target: Mapping[ArmSide, float],
    n_steps: int,
) -> tuple[np.ndarray, dict[ArmSide, list[np.ndarray]], dict[ArmSide, list[float]]]:
    """构造从真机初始双臂位姿平滑过渡到任务起手位姿的余弦缓动 20D canonical E* 局部步进增量。"""
    ns = _req_strict_int(n_steps, "preroll_steps", min_val=0, max_val=200)
    T_seq: dict[ArmSide, list[np.ndarray]] = {s: [T_E_start[s].copy()] for s in VALID_ARM_SIDES}
    g_seq: dict[ArmSide, list[float]] = {s: [float(g_start[s])] for s in VALID_ARM_SIDES}
    if ns == 0:
        return np.zeros((0, 20), dtype=np.float64), T_seq, g_seq

    prep_steps = np.zeros((ns, 20), dtype=np.float64)
    rel_rv: dict[ArmSide, np.ndarray] = {}
    rel_ang: dict[ArmSide, float] = {}
    for s in VALID_ARM_SIDES:
        rv = _rotmat_to_rotvec(T_E_start[s][:3, :3].T @ T_E_target[s][:3, :3])
        rel_rv[s] = rv
        rel_ang[s] = float(np.linalg.norm(rv))

    for k in range(1, ns + 1):
        u = float(k) / float(ns)
        alpha = 0.5 * (1.0 - math.cos(math.pi * u))
        dT: dict[ArmSide, np.ndarray] = {}
        g_cur: dict[ArmSide, float] = {}
        for s in VALID_ARM_SIDES:
            p_k = (1.0 - alpha) * T_E_start[s][:3, 3] + alpha * T_E_target[s][:3, 3]
            ang = rel_ang[s]
            if ang > 1e-12:
                R_k = T_E_start[s][:3, :3] @ _axis_angle_to_rotmat(rel_rv[s] / ang, alpha * ang)
            else:
                R_k = T_E_start[s][:3, :3].copy()
            T_k = s23.make_se3(R_k, p_k)
            dT[s] = s3.compute_local_delta_se3(T_seq[s][-1], T_k)
            T_seq[s].append(T_k)
            gv = (1.0 - alpha) * float(g_start[s]) + alpha * float(g_target[s])
            g_cur[s] = gv
            g_seq[s].append(gv)
        prep_steps[k - 1] = s3.pack_bimanual_action_20d(dT["left"], g_cur["left"], dT["right"], g_cur["right"])
    return prep_steps, T_seq, g_seq


def _build_chunk_anchored_window(actions: np.ndarray, t0: int, chunk_size: int) -> tuple[np.ndarray, int]:
    n_trans = actions.shape[0] - 1
    rem = max(0, n_trans - t0)
    if rem == 0:
        raise ValueError(f"No transitions remaining at t0={t0} for N={actions.shape[0]}.")
    take = min(chunk_size, rem)
    step_win = actions[t0 : t0 + take].copy()
    if take < chunk_size:
        hold_row = s3.pack_bimanual_action_20d(np.eye(4), float(step_win[-1, 9]), np.eye(4), float(step_win[-1, 19]))
        step_win = np.vstack([step_win, np.repeat(hold_row[None, :], chunk_size - take, axis=0)])
    return s3.compose_step_deltas_to_chunk_anchored(step_win, clip_gripper=False), rem


def _verify_quat_stream_continuity(
    eef_cmds: Sequence[Mapping[str, Any]],
    *,
    expected_commands: int | None = None,
) -> dict[str, Any]:
    """验证 Stage 5 ROS 2 EEF 下发四元数序列非空、命令数完整且零符号翻转。"""
    n_cmds = len(eef_cmds)
    count_ok = n_cmds > 0 and (expected_commands is None or n_cmds == expected_commands)
    out: dict[str, Any] = {"command_count": n_cmds}
    all_ok = count_ok
    for side in VALID_ARM_SIDES:
        key = f"quat_{side}_in_robot"
        dots: list[float] = []
        flips = 0
        prev_q: np.ndarray | None = None
        for cmd in eef_cmds:
            q = np.asarray(cmd[key], dtype=np.float64)
            if prev_q is not None:
                d = float(np.dot(prev_q, q))
                dots.append(d)
                if d < 0.0:
                    flips += 1
            prev_q = q
        min_dot = min(dots) if dots else (1.0 if count_ok else 0.0)
        ok = count_ok and flips == 0 and min_dot >= 0.0
        all_ok = all_ok and ok
        out[side] = {
            "status": "PASS" if ok else "FAIL",
            "transitions": len(dots),
            "sign_flips": flips,
            "min_adjacent_dot": round(min_dot, 8),
        }
    out["status"] = "PASS" if all_ok else "FAIL"
    return out


def _build_four_curve_series(
    *,
    raw_aligned: Mapping[str, Any],
    actions: np.ndarray,
    states: np.ndarray,
    frame_states: Sequence[Mapping[str, Any]],
    T_B_E_ref: Mapping[ArmSide, Sequence[np.ndarray]],
    T_B_C_robot: np.ndarray,
    reference: str,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """构造四组曲线（未处理 UMI+Ego / 未处理 AutoLife / 处理后 UMI+Ego / 处理后 AutoLife）并量化 Stage 2-4 收益。"""
    n_avail = min(len(frame_states), len(states), int(raw_aligned["n_frames"]))
    T_CB = np.linalg.inv(T_B_C_robot)

    curves: dict[str, Any] = {"n_frames": n_avail}
    metrics: dict[str, Any] = {"n_frames": n_avail}

    # 1) 双臂未处理世界/基座位置、局部增量与夹爪
    for side in VALID_ARM_SIDES:
        raw_pika_Ts = raw_aligned[f"T_W_pika_{side}"][:n_avail]
        raw_auto_Ts = [np.asarray(frame_states[i][side]["T_wrist"], dtype=np.float64) for i in range(n_avail)]
        proc_auto_E_Ts = [s23.autolife_wrist_to_canonical(Tw, side, reference=reference) for Tw in raw_auto_Ts]
        proc_pika_E_Ts = list(T_B_E_ref[side][:n_avail])

        raw_pika_xyz = np.array([T[:3, 3] for T in raw_pika_Ts], dtype=np.float64).reshape(n_avail, 3)
        raw_auto_xyz = np.array([T[:3, 3] for T in raw_auto_Ts], dtype=np.float64).reshape(n_avail, 3)
        raw_pika_dp_mm, raw_pika_dr_deg = _local_step_deltas(raw_pika_Ts)
        raw_auto_dp_mm, raw_auto_dr_deg = _local_step_deltas(raw_auto_Ts)

        # Stage 2+3 处理后：规范指尖系 E* 局部增量（Pika Parquet action vs AutoLife 7-DOF FK 还原）
        proc_pika_dp_mm = np.zeros((n_avail, 3), dtype=np.float64)
        proc_pika_dr_deg = np.zeros((n_avail, 3), dtype=np.float64)
        for k in range(1, n_avail):
            ua = s3.unpack_bimanual_action_20d(actions[k - 1])[side][0]
            proc_pika_dp_mm[k] = ua[:3, 3] * 1000.0
            proc_pika_dr_deg[k] = np.degrees(_rotmat_to_rotvec(ua[:3, :3]))
        proc_auto_dp_mm, proc_auto_dr_deg = _local_step_deltas(proc_auto_E_Ts)

        # Stage 4 处理后：头部相机光学系 C_robot 下指尖坐标
        proc_pika_c_xyz = np.array([(T_CB @ T)[:3, 3] for T in proc_pika_E_Ts], dtype=np.float64).reshape(n_avail, 3)
        proc_auto_c_xyz = np.array([(T_CB @ T)[:3, 3] for T in proc_auto_E_Ts], dtype=np.float64).reshape(n_avail, 3)
        proc_pika_c_rpy_deg = np.array([s21.rotmat_to_rpy_deg((T_CB @ T)[:3, :3]) for T in proc_pika_E_Ts], dtype=np.float64).reshape(n_avail, 3)
        proc_auto_c_rpy_deg = np.array([s21.rotmat_to_rpy_deg((T_CB @ T)[:3, :3]) for T in proc_auto_E_Ts], dtype=np.float64).reshape(n_avail, 3)

        raw_pika_grip_mm = np.asarray(raw_aligned[f"raw_gripper_mm_{side}"][:n_avail], dtype=np.float64)
        raw_auto_grip_deg = np.array([float(frame_states[i][side]["motor_deg"]) for i in range(n_avail)], dtype=np.float64)
        g_col = 9 if side == "left" else 19
        proc_pika_grip_01 = np.asarray(states[:n_avail, g_col], dtype=np.float64)
        proc_auto_grip_01 = np.array([float(frame_states[i][side]["gripper_01"]) for i in range(n_avail)], dtype=np.float64)

        curves[side] = {
            "raw_pika_world_xyz_m": raw_pika_xyz,
            "raw_autolife_base_xyz_m": raw_auto_xyz,
            "raw_pika_local_dp_mm": raw_pika_dp_mm,
            "raw_autolife_wrist_dp_mm": raw_auto_dp_mm,
            "raw_pika_local_dr_deg": raw_pika_dr_deg,
            "raw_autolife_wrist_dr_deg": raw_auto_dr_deg,
            "proc_pika_estar_dp_mm": proc_pika_dp_mm,
            "proc_autolife_estar_dp_mm": proc_auto_dp_mm,
            "proc_pika_estar_dr_deg": proc_pika_dr_deg,
            "proc_autolife_estar_dr_deg": proc_auto_dr_deg,
            "proc_pika_cam_xyz_m": proc_pika_c_xyz,
            "proc_autolife_cam_xyz_m": proc_auto_c_xyz,
            "proc_pika_cam_rpy_deg": proc_pika_c_rpy_deg,
            "proc_autolife_cam_rpy_deg": proc_auto_c_rpy_deg,
            "raw_pika_gripper_mm": raw_pika_grip_mm,
            "raw_autolife_motor_deg": raw_auto_grip_deg,
            "proc_pika_gripper_01": proc_pika_grip_01,
            "proc_autolife_gripper_01": proc_auto_grip_01,
        }

        raw_pos_gap_m = float(np.max(np.linalg.norm(raw_pika_xyz - raw_auto_xyz, axis=1))) if n_avail > 0 else 0.0
        raw_dp_diff_mm = float(np.max(np.linalg.norm(raw_pika_dp_mm - raw_auto_dp_mm, axis=1))) if n_avail > 1 else 0.0
        raw_dy_diff_mm = float(np.max(np.abs(raw_pika_dp_mm[:, 1] - raw_auto_dp_mm[:, 1]))) if n_avail > 1 else 0.0
        raw_dr_diff_deg = float(np.max(np.linalg.norm(raw_pika_dr_deg - raw_auto_dr_deg, axis=1))) if n_avail > 1 else 0.0
        proc_dp_diff_mm = float(np.max(np.linalg.norm(proc_pika_dp_mm - proc_auto_dp_mm, axis=1))) if n_avail > 1 else 0.0
        proc_dy_diff_mm = float(np.max(np.abs(proc_pika_dp_mm[:, 1] - proc_auto_dp_mm[:, 1]))) if n_avail > 1 else 0.0
        proc_dr_diff_deg = float(np.max(np.linalg.norm(proc_pika_dr_deg - proc_auto_dr_deg, axis=1))) if n_avail > 1 else 0.0
        proc_cam_diff_mm = float(np.max(np.linalg.norm(proc_pika_c_xyz - proc_auto_c_xyz, axis=1)) * 1000.0) if n_avail > 0 else 0.0
        proc_grip_diff = float(np.max(np.abs(proc_pika_grip_01 - proc_auto_grip_01))) if n_avail > 0 else 0.0

        metrics[side] = {
            "raw_world_vs_base_max_pos_gap_m": round(raw_pos_gap_m, 4),
            "raw_local_step_max_pos_diff_mm": round(raw_dp_diff_mm, 4),
            "raw_local_step_dy_max_diff_mm": round(raw_dy_diff_mm, 4),
            "raw_local_step_max_rot_diff_deg": round(raw_dr_diff_deg, 4),
            "raw_gripper_pearson_corr": round(_pearson_corr(raw_pika_grip_mm, raw_auto_grip_deg), 6),
            "proc_estar_step_max_pos_diff_mm": round(proc_dp_diff_mm, 6),
            "proc_estar_step_dy_max_diff_mm": round(proc_dy_diff_mm, 6),
            "proc_estar_step_max_rot_diff_deg": round(proc_dr_diff_deg, 6),
            "proc_cam_c_max_pos_diff_mm": round(proc_cam_diff_mm, 6),
            "proc_gripper_01_max_abs_diff": round(proc_grip_diff, 6),
            "proc_gripper_pearson_corr": round(_pearson_corr(proc_pika_grip_01, proc_auto_grip_01), 6),
        }

    # 2) Stage 4 双臂相对位姿 H_t = inv(T_C_El) @ T_C_Er
    inter_pika_xyz = np.zeros((n_avail, 3), dtype=np.float64)
    inter_auto_xyz = np.zeros((n_avail, 3), dtype=np.float64)
    for i in range(n_avail):
        us = s4.unpack_state_20d(states[i])
        H_pika = np.linalg.inv(us["left"][0]) @ us["right"][0]
        T_el_a = s23.autolife_wrist_to_canonical(frame_states[i]["left"]["T_wrist"], "left", reference=reference)
        T_er_a = s23.autolife_wrist_to_canonical(frame_states[i]["right"]["T_wrist"], "right", reference=reference)
        H_auto = np.linalg.inv(T_el_a) @ T_er_a
        inter_pika_xyz[i] = H_pika[:3, 3]
        inter_auto_xyz[i] = H_auto[:3, 3]
    curves["inter_hand_pika_xyz_m"] = inter_pika_xyz
    curves["inter_hand_autolife_xyz_m"] = inter_auto_xyz
    inter_max_diff_mm = float(np.max(np.linalg.norm(inter_pika_xyz - inter_auto_xyz, axis=1)) * 1000.0) if n_avail > 0 else 0.0
    metrics["inter_hand_H_t_max_pos_diff_mm"] = round(inter_max_diff_mm, 6)

    # 显式 4 组曲线结构化元数据摘要
    def _rng(arr: np.ndarray) -> list[float]:
        return [round(float(arr.min()), 4), round(float(arr.max()), 4)] if len(arr) > 0 else [0.0, 0.0]

    metrics["groups"] = {
        "1_raw_umi_ego": {
            "frame": "pika_steamvr_world_W_and_tracker",
            "gripper_unit": "mm_open_high",
            "right_gripper_range": _rng(curves["right"]["raw_pika_gripper_mm"]),
        },
        "2_raw_autolife": {
            "frame": "autolife_base_B_and_wrist_flange",
            "gripper_unit": "motor_deg_open_low",
            "right_gripper_range": _rng(curves["right"]["raw_autolife_motor_deg"]),
        },
        "3_processed_umi_ego": {
            "frame": "canonical_E_star_and_camera_C",
            "gripper_unit": "normalized_01_open_high",
            "right_gripper_range": _rng(curves["right"]["proc_pika_gripper_01"]),
        },
        "4_processed_autolife": {
            "frame": "canonical_E_star_and_camera_C_from_7dof_fk",
            "gripper_unit": "normalized_01_open_high",
            "right_gripper_range": _rng(curves["right"]["proc_autolife_gripper_01"]),
        },
    }
    return curves, metrics


def run_stage_1_to_5_e2e(
    *,
    urdf_path: Path | str = DEFAULT_URDF,
    raw_episode_dir: Path | str | None = DEFAULT_RAW_EPISODE,
    lerobot_dataset_dir: Path | str | None = DEFAULT_LEROBOT_DATASET,
    pika_exporter_path: Path | str = DEFAULT_PIKA_EXPORTER,
    init_pose_json: Path | str | None | object = _UNSET_INIT_POSE,
    episode_index: int = 0,
    reference: str = "pad_bbox_center",
    neck_deg: Sequence[float] | None = None,
    extra_joints_deg: Mapping[str, float] | None = None,
    start_offset_m: Sequence[float] = DEFAULT_READY_OFFSET_M,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    k_exec: int = DEFAULT_K_EXEC,
    control_hz: float = DEFAULT_CONTROL_HZ,
    preroll_steps: int | None = None,
    allow_offline_synthetic: bool = False,
    synthetic_frames: int = 80,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """运行 Stage 1 -> Stage 5 全链路闭环验证与四组曲线生成，返回 (report_dict, playback_trace_dict)。"""
    up = Path(urdf_path).resolve()
    if not up.is_file():
        raise FileNotFoundError(f"AutoLife URDF not found: {up}")
    valid_ref = s23.validate_gripper_ref(reference)

    offline_any = raw_episode_dir is None or lerobot_dataset_dir is None
    if offline_any and not allow_offline_synthetic:
        raise ValueError("raw_episode_dir and lerobot_dataset_dir are required unless allow_offline_synthetic=True.")

    # 若显式指定（或真实模式默认存在）rollout_init_pose.json，则同步其真实下肢/腰部/颈部与双臂休止姿态
    init_pose_data: dict[str, Any] | None = None
    if init_pose_json is _UNSET_INIT_POSE:
        use_init_json: Path | str | None = None if offline_any else DEFAULT_INIT_POSE_JSON
    else:
        use_init_json = init_pose_json  # type: ignore[assignment]
    if use_init_json is not None:
        init_pose_data = load_rollout_init_pose_json(use_init_json)

    nk_src = neck_deg if neck_deg is not None else (init_pose_data["neck_deg"] if init_pose_data is not None else DEFAULT_NECK_DEG)
    nk = _parse_finite_vec(nk_src, 3, "neck_deg")
    merged_extra_deg: dict[str, float] = {}
    if init_pose_data is not None:
        merged_extra_deg.update(init_pose_data["leg_waist_deg"])
    if extra_joints_deg is not None:
        for k, v in extra_joints_deg.items():
            merged_extra_deg[str(k)] = _req_finite_float(v, f"extra_joints_deg[{k!r}]")
    arm_rest_deg = init_pose_data["arm_rest_deg"] if init_pose_data is not None else None

    shift_m = _parse_finite_vec(start_offset_m, 3, "start_offset_m")
    ep_idx = _req_strict_int(episode_index, "episode_index", min_val=0)
    cs = _req_strict_int(chunk_size, "chunk_size", min_val=1)
    ke = _req_strict_int(k_exec, "k_exec", min_val=1, max_val=cs)
    hz_val = _req_finite_float(control_hz, "control_hz", min_val=0.5, max_val=100.0)
    syn_nf = _req_strict_int(synthetic_frames, "synthetic_frames", min_val=2)
    if preroll_steps is None:
        n_prep = DEFAULT_PREROLL_STEPS if init_pose_data is not None else 0
    else:
        n_prep = _req_strict_int(preroll_steps, "preroll_steps", min_val=0, max_val=200)
        if n_prep > 0 and init_pose_data is None:
            raise ValueError("preroll_steps > 0 requires init_pose_json.")

    for lbl, pval in (("raw_episode_dir", raw_episode_dir), ("lerobot_dataset_dir", lerobot_dataset_dir)):
        if pval is not None:
            p = Path(pval).resolve()
            if not p.is_dir():
                raise FileNotFoundError(f"{lbl} not found: {p}")

    # ------------------------------------------------------------------
    # Stage 1：原始数据多模态同步与连续分段核验
    # ------------------------------------------------------------------
    if raw_episode_dir is not None:
        raw_p = Path(raw_episode_dir).resolve()
        s1_plan = s1.align_and_filter_episode(raw_p, s1.FilterConfig(mode="umi_ego"))
        s1_ok = s1_plan.verdict in ("PASS", "KEEP", "WARN") and s1_plan.kept_frames > 0 and s1_plan.kept_ratio >= 0.80
        stage_1_report: dict[str, Any] = {
            "status": "PASS" if s1_ok else "FAIL",
            "mode": "umi_ego",
            "episode_dir": str(raw_p),
            "verdict": s1_plan.verdict,
            "total_ref_frames": int(s1_plan.total_ref_frames),
            "kept_frames": int(s1_plan.kept_frames),
            "kept_ratio": round(float(s1_plan.kept_ratio), 4),
            "n_kept_segments": len(s1_plan.kept_segments),
            "verdict_reasons": list(s1_plan.verdict_reasons),
        }
    else:
        stage_1_report = {
            "status": "PASS",
            "mode": "offline_synthetic",
            "episode_dir": "offline_synthetic",
            "verdict": "SYNTHETIC_PASS",
            "total_ref_frames": syn_nf,
            "kept_frames": syn_nf,
            "kept_ratio": 1.0,
            "n_kept_segments": 1,
            "verdict_reasons": ["Explicit offline synthetic opt-in"],
        }

    # ------------------------------------------------------------------
    # Stage 2：AutoLife 310 URDF 精确 SE(3) 偏置与 4 连杆夹爪 361 点单调标定
    # ------------------------------------------------------------------
    s22_offsets = s22.compute_autolife_translation_offsets(up, default_reference=valid_ref)
    T_re: dict[ArmSide, np.ndarray] = {}
    s2_max_t_diff_m = 0.0
    for side in VALID_ARM_SIDES:
        T_s23 = s23.get_autolife_canonical_transform(side, reference=valid_ref)
        t_s22 = np.asarray(s22_offsets["arms"][side]["references"][valid_ref]["t_robot_from_canonical_m"], dtype=np.float64)
        s2_max_t_diff_m = max(s2_max_t_diff_m, float(np.linalg.norm(T_s23[:3, 3] - t_s22)))
        T_re[side] = T_s23

    gripper_kin = AutolifeGripperKinematics(s22_offsets, gripper_mapper=DEFAULT_GRIPPER_MAPPER)
    grip_mono: dict[str, Any] = {s: gripper_kin.verify_full_361_monotonicity(s) for s in VALID_ARM_SIDES}
    grip_dir_ok = all(grip_mono[s]["status"] == "PASS" for s in VALID_ARM_SIDES)

    R_re = s21.R_AUTOLIFE_FROM_CANONICAL
    r_ortho_err = float(np.max(np.abs(R_re.T @ R_re - np.eye(3))))
    r_det = float(np.linalg.det(R_re))
    s2_ok = s2_max_t_diff_m < 1e-6 and r_ortho_err < 1e-12 and abs(r_det - 1.0) < 1e-12 and grip_dir_ok
    stage_2_report: dict[str, Any] = {
        "status": "PASS" if s2_ok else "FAIL",
        "reference": valid_ref,
        "urdf_path": str(up),
        "T_robot_from_e_star_t_mm": {
            s: [round(float(x * 1000.0), 3) for x in T_re[s][:3, 3]] for s in VALID_ARM_SIDES
        },
        "s22_vs_s23_max_t_diff_m": s2_max_t_diff_m,
        "R_robot_from_e_star_ortho_err": r_ortho_err,
        "R_robot_from_e_star_det": r_det,
        "gripper_4bar_direction_ok": grip_dir_ok,
        "gripper_4bar_361pt_check": grip_mono,
    }

    # ------------------------------------------------------------------
    # Stage 3：加载 LeRobot v3.0 20D episode + 跨源身份核验 + 夹爪/动作/共模平移门禁
    # ------------------------------------------------------------------
    if lerobot_dataset_dir is not None:
        ep_data = _load_lerobot_episode_strict(Path(lerobot_dataset_dir), episode_index=ep_idx)
    else:
        ep_data = _build_synthetic_e2e_episode(
            urdf_path=up,
            neck_deg=nk,
            extra_joints_deg=merged_extra_deg or None,
            reference=valid_ref,
            n_frames=syn_nf,
        )

    states: np.ndarray = ep_data["states"]
    actions: np.ndarray = ep_data["actions"]
    n_frames = int(ep_data["n_frames"])
    n_trans = n_frames - 1

    # 跨源身份绑定核验（解决 6.3 Ultra P1-1 & P1-3：杜绝 episode5 配 episode3 及共模平移绕过）
    source_identity_ok = True
    source_identity_info: dict[str, Any]
    if raw_episode_dir is not None and lerobot_dataset_dir is not None:
        he_raw = ep_data["deploy_meta"].get("handeye_yaml")
        if not isinstance(he_raw, str) or not Path(he_raw).is_file():
            raise FileNotFoundError(f"handeye_yaml from deploy_meta not found: {he_raw!r}")
        raw_aligned = _load_raw_episode_aligned_to_exporter(
            Path(raw_episode_dir), handeye_yaml=Path(he_raw), exporter_path=Path(pika_exporter_path)
        )
        n_raw_seg = int(raw_aligned["n_frames"])
        if n_raw_seg != n_frames:
            source_identity_ok = False
            source_identity_info = {
                "status": "FAIL",
                "reason": f"Frame count mismatch: raw_episode={n_raw_seg} vs lerobot ep{ep_idx}={n_frames}",
                "raw_frames": n_raw_seg,
                "lerobot_frames": n_frames,
            }
        else:
            st_diff = float(np.max(np.abs(raw_aligned["recomputed_states_f32"] - states)))
            act_diff = float(np.max(np.abs(raw_aligned["recomputed_actions_f32"] - actions)))
            source_identity_ok = st_diff < 1e-6 and act_diff < 1e-6
            source_identity_info = {
                "status": "PASS" if source_identity_ok else "FAIL",
                "raw_frames": n_raw_seg,
                "lerobot_frames": n_frames,
                "state_vs_raw_max_abs_diff": round(st_diff, 8),
                "action_vs_raw_max_abs_diff": round(act_diff, 8),
            }
    elif "raw_aligned" in ep_data:
        raw_aligned = ep_data["raw_aligned"]
        source_identity_info = {"status": "PASS", "mode": "offline_synthetic", "raw_frames": n_frames, "lerobot_frames": n_frames}
    else:
        # 仅当显式允许离线混合时构造退化 raw 占位（真实单边缺路径已在上游被拒）
        raw_aligned = {
            "n_frames": n_frames,
            "T_W_pika_left": [s4.unpack_state_20d(st)["left"][0] for st in states],
            "T_W_pika_right": [s4.unpack_state_20d(st)["right"][0] for st in states],
            "raw_gripper_mm_left": states[:, 9] * DEFAULT_PIKA_MAX_OPEN_MM,
            "raw_gripper_mm_right": states[:, 19] * DEFAULT_PIKA_MAX_OPEN_MM,
        }
        source_identity_info = {"status": "PASS", "mode": "synthetic_fallback", "raw_frames": n_frames, "lerobot_frames": n_frames}

    # 独立重建 T_B_C_robot 并与 Stage 4 交叉核验（始终以当前生效 ik_solver 核验实机腕/头 FK，绝不隐藏关节覆盖偏差）
    ik_solver = Autolife7DofArmIK(up, neck_deg=nk, extra_joints_deg=merged_extra_deg, arm_rest_deg=arm_rest_deg)
    init_pose_fk_err_mm: float | None = None
    init_pose_fk_rot_err_deg: float | None = None
    init_pose_head_fk_err_mm: float | None = None
    init_pose_head_fk_rot_err_deg: float | None = None
    if init_pose_data is not None:
        pos_errs_init: list[float] = []
        rot_errs_init: list[float] = []
        for side in VALID_ARM_SIDES:
            T_fk_i = ik_solver.fk(side, np.radians(init_pose_data["arm_rest_deg"][side]))
            for meas_key in ("measured_T_wrist", "raw_T_wrist"):
                pe_i, re_i = _se3_error(init_pose_data[meas_key][side], T_fk_i)
                pos_errs_init.append(pe_i)
                rot_errs_init.append(re_i)
        init_pose_fk_err_mm = max(pos_errs_init)
        init_pose_fk_rot_err_deg = max(rot_errs_init)
        T_head_fk = ik_solver.compute_independent_head_link_pose()
        init_pose_head_fk_err_mm, init_pose_head_fk_rot_err_deg = _se3_error(
            init_pose_data["measured_T_head"], T_head_fk
        )

    kin_s21 = s21.load_urdf_kinematics(up)
    T_B_C_robot = s4.compute_autolife_head_camera_pose(
        up, neck_deg=nk, extra_joints_deg=merged_extra_deg or None, kin=kin_s21
    )
    T_B_C_indep = ik_solver.compute_independent_head_camera_optical_pose()
    t_bc_parity_max = float(np.max(np.abs(T_B_C_robot - T_B_C_indep)))
    T_C_B_indep = np.linalg.inv(T_B_C_indep)

    mapped_0 = s4.map_camera_state_to_autolife_chest(states[0], T_B_C_robot=T_B_C_robot, reference=valid_ref)
    obs0_unshifted = RobotObservation(
        ts_ns=1_797_702_252_000_000_000,
        left_pos=mapped_0["left"]["T_B_robot_mapped"][:3, 3].copy(),
        left_quat_xyzw=rotmat_to_quat_xyzw(mapped_0["left"]["T_B_robot_mapped"][:3, :3]),
        right_pos=mapped_0["right"]["T_B_robot_mapped"][:3, 3].copy(),
        right_quat_xyzw=rotmat_to_quat_xyzw(mapped_0["right"]["T_B_robot_mapped"][:3, :3]),
        left_gripper_01=float(mapped_0["left"]["gripper_01"]),
        right_gripper_01=float(mapped_0["right"]["gripper_01"]),
        neck_deg=nk.copy(),
    )
    # 独立通过 urdf_path + obs0_unshifted.neck_deg + extra_joints_deg 重编码，严禁复用可能被篡改的 T_B_C_robot
    st0_reencoded = s4.encode_robot_observation_state_20d(
        obs0_unshifted,
        mode="umi_ego",
        urdf_path=up,
        neck_deg_fallback=nk,
        extra_joints_deg=merged_extra_deg or None,
        reference=valid_ref,
    )
    st0_unshifted_max_diff = float(np.max(np.abs(st0_reencoded - states[0])))

    # 构造初始就位位姿（加显式 ready_offset_m）与解析参考动作推演序列
    T_B_E_ref: dict[ArmSide, list[np.ndarray]] = {"left": [], "right": []}
    T_B_W_ref: dict[ArmSide, list[np.ndarray]] = {"left": [], "right": []}
    g_ref: dict[ArmSide, list[float]] = {"left": [], "right": []}
    for side in VALID_ARM_SIDES:
        T_e = mapped_0[side]["T_B_E_mapped"].copy()
        T_e[:3, 3] = T_e[:3, 3] + shift_m
        T_B_E_ref[side].append(T_e.copy())
        T_B_W_ref[side].append(s23.canonical_to_autolife_wrist(T_e, side, reference=valid_ref))
        g_ref[side].append(float(mapped_0[side]["gripper_01"]))

    # Stage 3 夹爪一致性（解决 6.3 Ultra P1-3 & Neon P1-1）与单臂世界增量一致性（防共模平移绕过）
    action_vs_state_grip_max_diff = 0.0
    per_arm_raw_action_max_pos_mm = 0.0
    per_arm_raw_action_max_rot_deg = 0.0
    for t in range(n_trans):
        ua = s3.unpack_bimanual_action_20d(actions[t])
        us_next = s4.unpack_state_20d(states[t + 1])
        for side in VALID_ARM_SIDES:
            T_e_next = T_B_E_ref[side][-1] @ ua[side][0]
            T_B_E_ref[side].append(T_e_next)
            T_B_W_ref[side].append(s23.canonical_to_autolife_wrist(T_e_next, side, reference=valid_ref))
            g_act = float(ua[side][1])
            g_ref[side].append(g_act)
            action_vs_state_grip_max_diff = max(action_vs_state_grip_max_diff, abs(g_act - float(us_next[side][1])))
            if t + 1 < int(raw_aligned["n_frames"]):
                T_raw_cur = raw_aligned[f"T_W_pika_{side}"][t]
                T_raw_nxt = raw_aligned[f"T_W_pika_{side}"][t + 1]
                dT_raw_true = s3.compute_local_delta_se3(T_raw_cur, T_raw_nxt)
                pe_a, re_a = _se3_error(dT_raw_true, ua[side][0])
                per_arm_raw_action_max_pos_mm = max(per_arm_raw_action_max_pos_mm, pe_a)
                per_arm_raw_action_max_rot_deg = max(per_arm_raw_action_max_rot_deg, re_a)

    # 校验终端静止保持行 actions[-1]（必须为单位变换且夹爪匹配 states[-1]）
    ua_end = s3.unpack_bimanual_action_20d(actions[-1])
    us_end = s4.unpack_state_20d(states[-1])
    term_pos_mm = 0.0
    term_rot_deg = 0.0
    for side in VALID_ARM_SIDES:
        pe_e, re_e = _se3_error(np.eye(4, dtype=np.float64), ua_end[side][0])
        term_pos_mm = max(term_pos_mm, pe_e)
        term_rot_deg = max(term_rot_deg, re_e)
        action_vs_state_grip_max_diff = max(action_vs_state_grip_max_diff, abs(float(ua_end[side][1]) - float(us_end[side][1])))

    # 合成 chunk_anchored 窗口并验证连乘闭合
    chunk_starts = list(range(0, n_trans, ke))
    chunks_composed: list[tuple[int, int, np.ndarray]] = []
    s3_max_comp_pos_mm = 0.0
    s3_max_comp_rot_deg = 0.0
    for t0 in chunk_starts:
        raw_chunk, rem = _build_chunk_anchored_window(actions, t0, cs)
        k_req = min(ke, rem)
        chunks_composed.append((t0, k_req, raw_chunk))
        for k in range(k_req):
            uc = s3.unpack_bimanual_action_20d(raw_chunk[k])
            for side in VALID_ARM_SIDES:
                T_pred = T_B_E_ref[side][t0] @ uc[side][0]
                pe, re = _se3_error(T_B_E_ref[side][t0 + k + 1], T_pred)
                s3_max_comp_pos_mm = max(s3_max_comp_pos_mm, pe)
                s3_max_comp_rot_deg = max(s3_max_comp_rot_deg, re)

    s3_inter_pos_mm = 0.0
    s3_inter_rot_deg = 0.0
    for t in range(n_frames):
        us = s4.unpack_state_20d(states[t])
        H_state = np.linalg.inv(us["left"][0]) @ us["right"][0]
        H_roll = np.linalg.inv(T_B_E_ref["left"][t]) @ T_B_E_ref["right"][t]
        pe, re = _se3_error(H_state, H_roll)
        s3_inter_pos_mm = max(s3_inter_pos_mm, pe)
        s3_inter_rot_deg = max(s3_inter_rot_deg, re)

    s3_ok = (
        source_identity_ok
        and len(ep_data["manifest_mismatches"]) == 0
        and action_vs_state_grip_max_diff < 1e-6
        and term_pos_mm < 1e-2
        and term_rot_deg < 1e-2
        and per_arm_raw_action_max_pos_mm < 0.05
        and per_arm_raw_action_max_rot_deg < 0.01
        and s3_max_comp_pos_mm < 1e-3
        and s3_max_comp_rot_deg < 1e-3
        and s3_inter_pos_mm < 0.05
        and s3_inter_rot_deg < 0.01
    )
    stage_3_report: dict[str, Any] = {
        "status": "PASS" if s3_ok else "FAIL",
        "dataset_dir": ep_data["dataset_dir"],
        "episode_index": ep_idx,
        "n_frames": n_frames,
        "n_transitions": n_trans,
        "chunk_size": cs,
        "k_exec": ke,
        "n_chunks": len(chunks_composed),
        "manifest_mismatches": list(ep_data["manifest_mismatches"]),
        "source_identity_verification": source_identity_info,
        "action_vs_state_gripper_max_abs_diff": round(action_vs_state_grip_max_diff, 6),
        "terminal_hold_pos_err_mm": round(term_pos_mm, 6),
        "terminal_hold_rot_err_deg": round(term_rot_deg, 6),
        "per_arm_raw_action_max_pos_err_mm": round(per_arm_raw_action_max_pos_mm, 6),
        "per_arm_raw_action_max_rot_err_deg": round(per_arm_raw_action_max_rot_deg, 6),
        "chunk_composition_max_pos_err_mm": round(s3_max_comp_pos_mm, 6),
        "chunk_composition_max_rot_err_deg": round(s3_max_comp_rot_deg, 6),
        "inter_arm_closure_vs_parquet_max_pos_mm": round(s3_inter_pos_mm, 6),
        "inter_arm_closure_vs_parquet_max_rot_deg": round(s3_inter_rot_deg, 6),
    }

    # ------------------------------------------------------------------
    # Stage 5 + Stage 4 闭环执行：真实 SafeMotionExecutor (CLOSED_LOOP_SAFE) + 7-DOF URDF IK
    # ------------------------------------------------------------------
    fk_parity_max_m = 0.0
    for side in VALID_ARM_SIDES:
        cap = side.capitalize()
        q_probe = np.radians(np.array([-15.0, -10.0, 20.0, 60.0 if side == "left" else -60.0, 10.0, -5.0, 12.0]))
        T_ours = ik_solver.fk(side, q_probe)
        jmap = dict(merged_extra_deg)
        for jname, ang in zip(s4.AUTOLIFE_NECK_JOINTS, nk):
            jmap[jname] = float(ang)
        for jname, qv in zip(ik_solver.arm_joint_names(side), q_probe):
            jmap[jname] = math.degrees(float(qv))
        T_s21 = kin_s21.fk(f"Link_{cap}_Wrist_Lower_to_Gripper", jmap, base_link="Link_Zero_Point")
        fk_parity_max_m = max(fk_parity_max_m, float(np.max(np.abs(T_ours - T_s21))))

    clock = VirtualClock()
    prep_steps_20d: np.ndarray | None = None
    prep_T_E_ref: dict[ArmSide, list[np.ndarray]] = {"left": [], "right": []}
    prep_g_ref: dict[ArmSide, list[float]] = {"left": [], "right": []}
    if n_prep > 0:
        assert init_pose_data is not None
        init_q_rad: dict[ArmSide, np.ndarray] = {
            s: np.radians(init_pose_data["arm_rest_deg"][s]) for s in VALID_ARM_SIDES
        }
        init_T_wrist_start: dict[ArmSide, np.ndarray] = {
            s: ik_solver.fk(s, init_q_rad[s]) for s in VALID_ARM_SIDES
        }
        init_T_E_start: dict[ArmSide, np.ndarray] = {
            s: s23.autolife_wrist_to_canonical(init_T_wrist_start[s], s, reference=valid_ref) for s in VALID_ARM_SIDES
        }
        init_g_start: dict[ArmSide, float] = dict(init_pose_data["initial_gripper_01"])
        prep_steps_20d, prep_T_E_ref, prep_g_ref = _build_preroll_step_deltas(
            init_T_E_start,
            init_g_start,
            {s: T_B_E_ref[s][0] for s in VALID_ARM_SIDES},
            {s: g_ref[s][0] for s in VALID_ARM_SIDES},
            n_prep,
        )
        backend = AutolifeUrdfSimBackend(
            ik_solver,
            gripper_kin,
            initial_T_wrist=init_T_wrist_start,
            initial_gripper_01=init_g_start,
            initial_q_rad=init_q_rad,
            neck_deg=nk,
            clock=clock,
            gripper_mapper=DEFAULT_GRIPPER_MAPPER,
            read_only=False,
            inject_feedback_quat_flip=False,
        )
        full_T_E_ref: dict[ArmSide, list[np.ndarray]] = {
            s: prep_T_E_ref[s][:-1] + T_B_E_ref[s] for s in VALID_ARM_SIDES
        }
        full_g_ref: dict[ArmSide, list[float]] = {
            s: prep_g_ref[s][:-1] + g_ref[s] for s in VALID_ARM_SIDES
        }
    else:
        backend = AutolifeUrdfSimBackend(
            ik_solver,
            gripper_kin,
            initial_T_wrist={"left": T_B_W_ref["left"][0], "right": T_B_W_ref["right"][0]},
            initial_gripper_01={"left": g_ref["left"][0], "right": g_ref["right"][0]},
            neck_deg=nk,
            clock=clock,
            gripper_mapper=DEFAULT_GRIPPER_MAPPER,
            read_only=False,
            inject_feedback_quat_flip=False,
        )
        full_T_E_ref = T_B_E_ref
        full_g_ref = g_ref

    adapter = CanonicalEStar20DAdapter(
        T_left_robot_from_e_star=T_re["left"],
        T_right_robot_from_e_star=T_re["right"],
        couple_step_limits=True,
    )
    cfg_s5 = SafetyConfig(
        mode=ExecutionMode.CLOSED_LOOP_SAFE,
        active_arms=("left", "right"),
        install_signal_handlers=False,
        enable_runtime_kinematic_fuses=True,
        command_timeout_s=1.0,
        obs_max_age_s=1.0,
        anchor_max_age_s=3.0,
    )

    chunk_boundary_inter_pos_mm: list[float] = []
    chunk_boundary_inter_rot_deg: list[float] = []
    chunk_boundary_cam_pos_mm: list[float] = []
    chunk_boundary_cam_rot_deg: list[float] = []
    chunk_boundary_grip_errs: list[float] = []
    total_executed = 0
    total_published = 0
    total_clamped = 0
    total_rejected = 0
    total_partial = 0
    aborted_chunks = 0
    estop_seen = False
    estop_reason: str | None = None
    preroll_published = 0
    preroll_clamped = 0
    preroll_aborted = False

    with SafeMotionExecutor(
        cfg_s5,
        backend=backend,
        adapters={"canonical_e_star_20d": adapter},
        gripper_mapper=DEFAULT_GRIPPER_MAPPER,
        monotonic_ns_fn=clock.monotonic_ns,
        wall_ns_fn=clock.wall_ns_now,
        sleep_fn=clock.sleep,
    ) as executor:
        next_frame_seq = 0
        # Phase 1：逐拍（k_exec=1）闭环执行前置过渡，彻底杜绝单锚点 3s 过期与限幅后继续下发后续步
        if n_prep > 0 and prep_steps_20d is not None:
            for p_idx in range(n_prep):
                if p_idx > 0:
                    clock.sleep(1.0 / hz_val)
                try:
                    prep_obs = executor.read_observation(timeout_s=1.0)
                    prep_anchored = s3.compose_step_deltas_to_chunk_anchored(
                        prep_steps_20d[p_idx : p_idx + 1], clip_gripper=False
                    )
                    prep_rep = executor.execute_chunk(
                        ActionChunkInput(
                            frame_seq=next_frame_seq,
                            anchor_obs=prep_obs,
                            raw_chunk=prep_anchored,
                            action_semantics="canonical_e_star_20d",
                        ),
                        k_exec=1,
                        hz=hz_val,
                    )
                    next_frame_seq += 1
                    total_executed += prep_rep.executed_steps
                    total_published += prep_rep.published_steps
                    total_clamped += prep_rep.clamped_steps
                    total_rejected += prep_rep.rejected_steps
                    total_partial += prep_rep.partial_publish_steps
                    preroll_published += prep_rep.published_steps
                    preroll_clamped += prep_rep.clamped_steps
                    if (
                        prep_rep.aborted
                        or prep_rep.estop_active
                        or prep_rep.clamped_steps > 0
                        or prep_rep.rejected_steps > 0
                        or prep_rep.partial_publish_steps > 0
                    ):
                        preroll_aborted = True
                        if prep_rep.aborted:
                            aborted_chunks += 1
                        if prep_rep.estop_active:
                            estop_seen = True
                            estop_reason = prep_rep.estop_reason
                        break
                except (RuntimeError, ObservationReadError) as exc:
                    preroll_aborted = True
                    aborted_chunks += 1
                    estop_seen = bool(executor.is_estopped)
                    estop_reason = executor.estop_reason or str(exc)
                    break

        # Phase 2：执行完整任务 episode chunks（若前置过渡发生限幅或中止，严禁进入任务段）
        for chunk_idx, (t0, k_req, raw_chunk) in enumerate(chunks_composed):
            if preroll_aborted:
                break
            # 解决 Neon P1-2：chunk 切换前（含 Phase 1 -> Phase 2 衔接）先推进 1/control_hz 步进周期，避免假 2x 超速
            if chunk_idx > 0 or n_prep > 0:
                clock.sleep(1.0 / hz_val)
            try:
                live_obs = executor.read_observation(timeout_s=1.0)
            except (RuntimeError, ObservationReadError) as exc:
                aborted_chunks += 1
                estop_seen = bool(executor.is_estopped)
                estop_reason = executor.estop_reason or str(exc)
                break

            # 独立调用 encode_robot_observation_state_20d（不传缓存 T_B_C_robot），并直接与 Parquet states[t0] 核对夹爪
            reencoded_st = s4.encode_robot_observation_state_20d(
                live_obs,
                mode="umi_ego",
                urdf_path=up,
                neck_deg_fallback=nk,
                extra_joints_deg=merged_extra_deg or None,
                reference=valid_ref,
            )
            unp_re = s4.unpack_state_20d(reencoded_st)
            H_live = np.linalg.inv(unp_re["left"][0]) @ unp_re["right"][0]
            unp_pq = s4.unpack_state_20d(states[t0])
            H_pq = np.linalg.inv(unp_pq["left"][0]) @ unp_pq["right"][0]
            pe_h, re_h = _se3_error(H_pq, H_live)
            chunk_boundary_inter_pos_mm.append(pe_h)
            chunk_boundary_inter_rot_deg.append(re_h)
            for side in VALID_ARM_SIDES:
                T_C_E_exp = T_C_B_indep @ T_B_E_ref[side][t0]
                pe_c, re_c = _se3_error(T_C_E_exp, unp_re[side][0])
                chunk_boundary_cam_pos_mm.append(pe_c)
                chunk_boundary_cam_rot_deg.append(re_c)
            chunk_boundary_grip_errs.append(
                max(abs(unp_re["left"][1] - unp_pq["left"][1]), abs(unp_re["right"][1] - unp_pq["right"][1]))
            )

            rep = executor.execute_chunk(
                ActionChunkInput(
                    frame_seq=next_frame_seq,
                    anchor_obs=live_obs,
                    raw_chunk=raw_chunk,
                    action_semantics="canonical_e_star_20d",
                ),
                k_exec=k_req,
                hz=hz_val,
            )
            next_frame_seq += 1
            total_executed += rep.executed_steps
            total_published += rep.published_steps
            total_clamped += rep.clamped_steps
            total_rejected += rep.rejected_steps
            total_partial += rep.partial_publish_steps
            if rep.aborted:
                aborted_chunks += 1
            if rep.estop_active:
                estop_seen = True
                estop_reason = rep.estop_reason
            if rep.aborted or rep.estop_active:
                break

    # 核对全序列（含前置过渡段 + 任务段）闭环追踪误差、后端真实命令数与 URDF 全关节速度限位
    n_total_frames = n_prep + n_frames
    n_total_trans = n_prep + n_trans
    frame_states = backend.frame_states
    pub_eef = backend.published_eef_commands
    pub_grip = backend.published_gripper_commands
    e2e_tip_pos_err_mm: dict[ArmSide, list[float]] = {"left": [], "right": []}
    e2e_tip_rot_err_deg: dict[ArmSide, list[float]] = {"left": [], "right": []}
    e2e_grip_err: dict[ArmSide, list[float]] = {"left": [], "right": []}
    ik_pos_err_mm: dict[ArmSide, list[float]] = {"left": [], "right": []}
    ik_rot_err_deg: dict[ArmSide, list[float]] = {"left": [], "right": []}
    ik_max_dq_deg: dict[ArmSide, list[float]] = {"left": [], "right": []}
    ik_min_margin_deg: dict[ArmSide, list[float]] = {"left": [], "right": []}
    wrist_xyz_all: dict[ArmSide, list[np.ndarray]] = {"left": [], "right": []}
    motor_deg_all: dict[ArmSide, list[float]] = {"left": [], "right": []}
    urdf_grip_deg_all: dict[ArmSide, list[float]] = {"left": [], "right": []}
    arm_vel_ratio_max: dict[ArmSide, float] = {"left": 0.0, "right": 0.0}
    arm_vel_exceed_count: dict[ArmSide, int] = {"left": 0, "right": 0}
    grip_vel_max_rad_s: dict[ArmSide, float] = {"left": 0.0, "right": 0.0}
    grip_vel_exceed_count: dict[ArmSide, int] = {"left": 0, "right": 0}
    ws_min = np.asarray(cfg_s5.ws_min_m, dtype=np.float64)
    ws_max = np.asarray(cfg_s5.ws_max_m, dtype=np.float64)

    for idx_f, fs in enumerate(frame_states):
        if idx_f >= n_total_frames:
            break
        for side in VALID_ARM_SIDES:
            sd = fs[side]
            T_w = sd["T_wrist"]
            T_e_ach = s23.autolife_wrist_to_canonical(T_w, side, reference=valid_ref)
            pe, re = _se3_error(full_T_E_ref[side][idx_f], T_e_ach)
            e2e_tip_pos_err_mm[side].append(pe)
            e2e_tip_rot_err_deg[side].append(re)
            e2e_grip_err[side].append(abs(float(sd["gripper_01"]) - full_g_ref[side][idx_f]))
            ik_pos_err_mm[side].append(float(sd["pos_err_mm"]))
            ik_rot_err_deg[side].append(float(sd["rot_err_deg"]))
            ik_max_dq_deg[side].append(float(sd["max_joint_step_deg"]))
            ik_min_margin_deg[side].append(float(sd["min_limit_margin_deg"]))
            wrist_xyz_all[side].append(T_w[:3, 3].copy())
            motor_deg_all[side].append(float(sd["motor_deg"]))
            urdf_grip_deg_all[side].append(float(sd["urdf_gripper_deg"]))

            if idx_f > 0:
                arm_vels = np.asarray(sd["joint_step_rad"], dtype=np.float64) * hz_val
                arm_lims = ik_solver.arm_velocity_limits_rad_s(side)
                ratios = arm_vels / arm_lims
                arm_vel_ratio_max[side] = max(arm_vel_ratio_max[side], float(np.max(ratios)))
                if np.any(arm_vels > arm_lims + 1e-9):
                    arm_vel_exceed_count[side] += 1

                prev_g_deg = float(frame_states[idx_f - 1][side]["urdf_gripper_deg"])
                g_vel_rad_s = abs(math.radians(float(sd["urdf_gripper_deg"]) - prev_g_deg)) * hz_val
                grip_vel_max_rad_s[side] = max(grip_vel_max_rad_s[side], g_vel_rad_s)
                if g_vel_rad_s > ik_solver.gripper_velocity_limit_rad_s(side) + 1e-9:
                    grip_vel_exceed_count[side] += 1

    # 校验前置过渡段起点（100% 实机关节一致）与终点（精确到达 ep0 起手位）
    preroll_ok = True
    preroll_report: dict[str, Any]
    if n_prep > 0 and init_pose_data is not None:
        f0_arm_err_deg = max(
            float(np.max(np.abs(np.degrees(frame_states[0][s]["q_rad"]) - init_pose_data["arm_rest_deg"][s])))
            for s in VALID_ARM_SIDES
        )
        f0_grip_err = max(
            abs(float(frame_states[0][s]["gripper_01"]) - float(init_pose_data["initial_gripper_01"][s]))
            for s in VALID_ARM_SIDES
        )
        if len(frame_states) > n_prep:
            arr_fs = frame_states[n_prep]
            arr_pos_errs, arr_rot_errs, arr_g_errs = [], [], []
            for s in VALID_ARM_SIDES:
                T_e_arr = s23.autolife_wrist_to_canonical(arr_fs[s]["T_wrist"], s, reference=valid_ref)
                pe_a, re_a = _se3_error(T_B_E_ref[s][0], T_e_arr)
                arr_pos_errs.append(pe_a)
                arr_rot_errs.append(re_a)
                arr_g_errs.append(abs(float(arr_fs[s]["gripper_01"]) - g_ref[s][0]))
            arr_pos_mm = max(arr_pos_errs)
            arr_rot_deg = max(arr_rot_errs)
            arr_grip_err = max(arr_g_errs)
        else:
            arr_pos_mm = float("inf")
            arr_rot_deg = float("inf")
            arr_grip_err = float("inf")
        preroll_ok = (
            not preroll_aborted
            and preroll_published == n_prep
            and preroll_clamped == 0
            and f0_arm_err_deg < 1e-5
            and f0_grip_err < 1e-6
            and arr_pos_mm < 0.1
            and arr_rot_deg < 0.05
            and arr_grip_err < 1e-4
        )
        preroll_report = {
            "enabled": True,
            "status": "PASS" if preroll_ok else "FAIL",
            "preroll_steps": n_prep,
            "published_steps": preroll_published,
            "clamped_steps": preroll_clamped,
            "frame0_arm_joint_max_err_deg": round(f0_arm_err_deg, 6),
            "frame0_gripper_max_err": round(f0_grip_err, 6),
            "arrival_at_ep0_max_pos_err_mm": round(arr_pos_mm, 6) if math.isfinite(arr_pos_mm) else None,
            "arrival_at_ep0_max_rot_err_deg": round(arr_rot_deg, 6) if math.isfinite(arr_rot_deg) else None,
            "arrival_at_ep0_max_grip_err": round(arr_grip_err, 6) if math.isfinite(arr_grip_err) else None,
        }
    else:
        preroll_report = {
            "enabled": False,
            "status": "SKIPPED",
            "preroll_steps": 0,
        }

    # 校验后端实际落袋 EEF / 夹爪指令总数及每步物理载荷一致性（解决 6.3 Ultra P1-5）
    backend_cmd_counts_ok = (
        len(pub_eef) == n_total_trans and len(pub_grip) == n_total_trans and len(frame_states) == n_total_frames
    )
    backend_grip_cmd_max_err = 0.0
    if backend_cmd_counts_ok:
        for k in range(n_total_trans):
            for side in VALID_ARM_SIDES:
                gk = f"{side}_gripper_target_joints_position"
                if gk not in pub_grip[k]:
                    backend_cmd_counts_ok = False
                    break
                g_cmd_01 = DEFAULT_GRIPPER_MAPPER.motor_deg_to_gripper_01(float(pub_grip[k][gk][0]))
                backend_grip_cmd_max_err = max(backend_grip_cmd_max_err, abs(g_cmd_01 - full_g_ref[side][k + 1]))

    # 独立压力测试：注入反馈四元数隔帧反号，核验 Stage 5 依然输出零符号翻转
    flip_clock = VirtualClock()
    flip_backend = AutolifeUrdfSimBackend(
        ik_solver,
        gripper_kin,
        initial_T_wrist={"left": T_B_W_ref["left"][0], "right": T_B_W_ref["right"][0]},
        initial_gripper_01={"left": g_ref["left"][0], "right": g_ref["right"][0]},
        neck_deg=nk,
        clock=flip_clock,
        gripper_mapper=DEFAULT_GRIPPER_MAPPER,
        read_only=False,
        inject_feedback_quat_flip=True,
    )
    flip_k = min(ke, n_trans)
    flip_chunk, _ = _build_chunk_anchored_window(actions, 0, cs)
    with SafeMotionExecutor(
        cfg_s5,
        backend=flip_backend,
        adapters={"canonical_e_star_20d": adapter},
        gripper_mapper=DEFAULT_GRIPPER_MAPPER,
        monotonic_ns_fn=flip_clock.monotonic_ns,
        wall_ns_fn=flip_clock.wall_ns_now,
        sleep_fn=flip_clock.sleep,
    ) as flip_ex:
        try:
            flip_obs0 = flip_ex.read_observation()
            flip_rep = flip_ex.execute_chunk(
                ActionChunkInput(0, flip_obs0, flip_chunk, "canonical_e_star_20d"),
                k_exec=flip_k,
                hz=hz_val,
            )
            flip_aborted = flip_rep.aborted or flip_rep.estop_active
            flip_pub_steps = flip_rep.published_steps
        except (RuntimeError, ObservationReadError):
            flip_aborted = True
            flip_pub_steps = 0
    flip_cont = _verify_quat_stream_continuity(flip_backend.published_eef_commands, expected_commands=flip_k)
    flip_stress_ok = (
        not flip_aborted
        and flip_pub_steps == flip_k
        and len(flip_backend.published_eef_commands) == flip_k
        and flip_cont["status"] == "PASS"
    )

    quat_cont = _verify_quat_stream_continuity(pub_eef, expected_commands=n_total_trans)
    payload_keys_ok = (len(pub_eef) == n_total_trans) and all(set(c.keys()) == set(REQUIRED_EEF_COMMAND_KEYS) for c in pub_eef)

    ws_stats: dict[str, Any] = {}
    ws_all_ok = len(frame_states) == n_total_frames
    for side in VALID_ARM_SIDES:
        arr = np.vstack(wrist_xyz_all[side]) if wrist_xyz_all[side] else np.zeros((0, 3), dtype=np.float64)
        in_box = np.all((arr >= ws_min - 1e-9) & (arr <= ws_max + 1e-9), axis=1) if len(arr) > 0 else np.array([], dtype=bool)
        in_cnt = int(np.sum(in_box))
        frac = float(in_cnt / len(arr)) if len(arr) > 0 else 0.0
        ws_all_ok = ws_all_ok and (len(arr) == n_total_frames and in_cnt == len(arr))
        ws_stats[side] = {
            "x_m": [round(float(arr[:, 0].min()), 4), round(float(arr[:, 0].max()), 4)] if len(arr) else [0.0, 0.0],
            "y_m": [round(float(arr[:, 1].min()), 4), round(float(arr[:, 1].max()), 4)] if len(arr) else [0.0, 0.0],
            "z_m": [round(float(arr[:, 2].min()), 4), round(float(arr[:, 2].max()), 4)] if len(arr) else [0.0, 0.0],
            "within_stage5_default_ws_count": in_cnt,
            "total_frames": int(len(arr)),
            "within_stage5_default_ws_fraction": round(frac, 6),
        }

    full_frames_ok = len(frame_states) == n_total_frames
    # 独立校验终态帧 n_frames - 1 的 Stage 4 闭环重编码，彻底杜绝单 chunk 或末 chunk 中途退出的漏检
    final_frame_verified = False
    if full_frames_ok and aborted_chunks == 0 and not estop_seen:
        fs_end = frame_states[-1]
        obs_end = RobotObservation(
            ts_ns=clock.wall_ns_now(),
            left_pos=fs_end["left"]["T_wrist"][:3, 3].copy(),
            left_quat_xyzw=fs_end["left"]["quat_xyzw"].copy(),
            right_pos=fs_end["right"]["T_wrist"][:3, 3].copy(),
            right_quat_xyzw=fs_end["right"]["quat_xyzw"].copy(),
            left_gripper_01=float(fs_end["left"]["gripper_01"]),
            right_gripper_01=float(fs_end["right"]["gripper_01"]),
            neck_deg=nk.copy(),
        )
        re_end = s4.encode_robot_observation_state_20d(
            obs_end,
            mode="umi_ego",
            urdf_path=up,
            neck_deg_fallback=nk,
            extra_joints_deg=merged_extra_deg or None,
            reference=valid_ref,
        )
        unp_end = s4.unpack_state_20d(re_end)
        unp_pq_end = s4.unpack_state_20d(states[-1])
        pe_he, re_he = _se3_error(np.linalg.inv(unp_pq_end["left"][0]) @ unp_pq_end["right"][0], np.linalg.inv(unp_end["left"][0]) @ unp_end["right"][0])
        chunk_boundary_inter_pos_mm.append(pe_he)
        chunk_boundary_inter_rot_deg.append(re_he)
        for side in VALID_ARM_SIDES:
            pe_ce, re_ce = _se3_error(T_C_B_indep @ T_B_E_ref[side][-1], unp_end[side][0])
            chunk_boundary_cam_pos_mm.append(pe_ce)
            chunk_boundary_cam_rot_deg.append(re_ce)
        chunk_boundary_grip_errs.append(
            max(abs(unp_end["left"][1] - unp_pq_end["left"][1]), abs(unp_end["right"][1] - unp_pq_end["right"][1]))
        )
        final_frame_verified = True

    all_boundaries_checked = (
        len(chunk_boundary_inter_pos_mm) == len(chunks_composed) + 1
        and final_frame_verified
        and full_frames_ok
        and ws_all_ok
    )
    s4_cam_pos = max(chunk_boundary_cam_pos_mm) if chunk_boundary_cam_pos_mm else float("inf")
    s4_cam_rot = max(chunk_boundary_cam_rot_deg) if chunk_boundary_cam_rot_deg else float("inf")
    s4_inter_pos = max(chunk_boundary_inter_pos_mm) if chunk_boundary_inter_pos_mm else float("inf")
    s4_inter_rot = max(chunk_boundary_inter_rot_deg) if chunk_boundary_inter_rot_deg else float("inf")
    s4_grip_err = max(chunk_boundary_grip_errs) if chunk_boundary_grip_errs else float("inf")
    init_pose_ok = init_pose_fk_err_mm is None or (
        init_pose_fk_err_mm < 0.1
        and init_pose_fk_rot_err_deg is not None
        and init_pose_fk_rot_err_deg < 0.05
        and init_pose_head_fk_err_mm is not None
        and init_pose_head_fk_err_mm < 0.1
        and init_pose_head_fk_rot_err_deg is not None
        and init_pose_head_fk_rot_err_deg < 0.05
    )
    s4_ok = (
        init_pose_ok
        and preroll_ok
        and t_bc_parity_max < 1e-12
        and st0_unshifted_max_diff < 1e-5
        and all_boundaries_checked
        and s4_inter_pos < 0.5
        and s4_inter_rot < 0.05
        and s4_cam_pos < 0.5
        and s4_cam_rot < 0.05
        and s4_grip_err < 1e-4
    )
    stage_4_report: dict[str, Any] = {
        "status": "PASS" if s4_ok else "FAIL",
        "init_pose_json": None if init_pose_data is None else init_pose_data["path"],
        "init_pose_live_fk_max_err_mm": None if init_pose_fk_err_mm is None else round(init_pose_fk_err_mm, 6),
        "init_pose_live_fk_max_rot_err_deg": None if init_pose_fk_rot_err_deg is None else round(init_pose_fk_rot_err_deg, 6),
        "init_pose_live_head_fk_max_err_mm": None if init_pose_head_fk_err_mm is None else round(init_pose_head_fk_err_mm, 6),
        "init_pose_live_head_fk_max_rot_err_deg": (
            None if init_pose_head_fk_rot_err_deg is None else round(init_pose_head_fk_rot_err_deg, 6)
        ),
        "preroll_from_init_pose": preroll_report,
        "extra_body_joints_deg": {k: round(float(v), 3) for k, v in merged_extra_deg.items()},
        "neck_deg": [round(float(x), 3) for x in nk],
        "start_ready_offset_m": [round(float(x), 4) for x in shift_m],
        "independent_head_cam_fk_parity_max_abs": t_bc_parity_max,
        "unshifted_frame0_roundtrip_max_abs_diff": st0_unshifted_max_diff,
        "chunk_boundaries_expected": len(chunks_composed) + 1,
        "chunk_boundaries_verified": len(chunk_boundary_inter_pos_mm),
        "final_frame_verified": final_frame_verified,
        "closed_loop_camera_frame_max_pos_err_mm": round(s4_cam_pos, 6) if math.isfinite(s4_cam_pos) else None,
        "closed_loop_camera_frame_max_rot_err_deg": round(s4_cam_rot, 6) if math.isfinite(s4_cam_rot) else None,
        "closed_loop_inter_arm_max_pos_err_mm": round(s4_inter_pos, 6) if math.isfinite(s4_inter_pos) else None,
        "closed_loop_inter_arm_max_rot_err_deg": round(s4_inter_rot, 6) if math.isfinite(s4_inter_rot) else None,
        "closed_loop_gripper_max_abs_diff": round(s4_grip_err, 6) if math.isfinite(s4_grip_err) else None,
        "wrist_workspace_bounds": ws_stats,
    }

    urdf_vel_ok = (
        arm_vel_exceed_count["left"] == 0
        and arm_vel_exceed_count["right"] == 0
        and grip_vel_exceed_count["left"] == 0
        and grip_vel_exceed_count["right"] == 0
    )
    ik_ok = (
        full_frames_ok
        and fk_parity_max_m < 1e-12
        and urdf_vel_ok
        and max(max(ik_pos_err_mm["left"]), max(ik_pos_err_mm["right"])) < 0.5
        and max(max(ik_rot_err_deg["left"]), max(ik_rot_err_deg["right"])) < 0.1
        and max(max(ik_max_dq_deg["left"]), max(ik_max_dq_deg["right"])) < cfg_s5.max_measured_joint_step_deg
        and min(min(ik_min_margin_deg["left"]), min(ik_min_margin_deg["right"])) > 0.5
    )
    e2e_track_ok = (
        full_frames_ok
        and max(max(e2e_tip_pos_err_mm["left"]), max(e2e_tip_pos_err_mm["right"])) < 0.5
        and max(max(e2e_tip_rot_err_deg["left"]), max(e2e_tip_rot_err_deg["right"])) < 0.1
        and max(max(e2e_grip_err["left"]), max(e2e_grip_err["right"])) < 1e-4
    )
    s5_ok = (
        preroll_ok
        and total_executed == n_total_trans
        and total_published == n_total_trans
        and backend_cmd_counts_ok
        and backend_grip_cmd_max_err < 1e-4
        and total_rejected == 0
        and total_clamped == 0
        and total_partial == 0
        and aborted_chunks == 0
        and not estop_seen
        and payload_keys_ok
        and quat_cont["status"] == "PASS"
        and flip_stress_ok
        and ws_all_ok
        and ik_ok
        and e2e_track_ok
    )
    stage_5_report: dict[str, Any] = {
        "status": "PASS" if s5_ok else "FAIL",
        "execution_mode": cfg_s5.mode.value,
        "active_arms": list(cfg_s5.active_arms),
        "control_hz": hz_val,
        "safety_config_default_ws_min_m": list(cfg_s5.ws_min_m),
        "safety_config_default_ws_max_m": list(cfg_s5.ws_max_m),
        "runtime_kinematic_fuses_enabled": bool(cfg_s5.enable_runtime_kinematic_fuses),
        "preroll_steps": n_prep,
        "task_transitions": n_trans,
        "requested_transitions": n_total_trans,
        "executed_steps": total_executed,
        "published_steps": total_published,
        "backend_eef_commands_recorded": len(pub_eef),
        "backend_gripper_commands_recorded": len(pub_grip),
        "backend_gripper_cmd_max_err_01": round(backend_grip_cmd_max_err, 6),
        "clamped_steps": total_clamped,
        "rejected_steps": total_rejected,
        "partial_publish_steps": total_partial,
        "aborted_chunks": aborted_chunks,
        "estop_triggered": estop_seen,
        "estop_reason": estop_reason,
        "eef_payload_4keys_all_valid": payload_keys_ok,
        "quaternion_continuity": quat_cont,
        "quat_feedback_flip_stress_test": {
            "status": "PASS" if flip_stress_ok else "FAIL",
            "steps_tested": flip_k,
            "published_steps": flip_pub_steps,
            "continuity": flip_cont,
        },
        "ik_7dof_kinematics": {
            "status": "PASS" if ik_ok else "FAIL",
            "fk_parity_vs_stage21_max_abs_m": fk_parity_max_m,
            "urdf_velocity_limits_ok": urdf_vel_ok,
            "left": {
                "max_pos_err_mm": round(max(ik_pos_err_mm["left"]), 6),
                "max_rot_err_deg": round(max(ik_rot_err_deg["left"]), 6),
                "max_joint_step_deg": round(max(ik_max_dq_deg["left"]), 4),
                "min_limit_margin_deg": round(min(ik_min_margin_deg["left"]), 3),
                "arm_vel_max_limit_ratio": round(arm_vel_ratio_max["left"], 4),
                "arm_vel_exceed_count": arm_vel_exceed_count["left"],
                "gripper_vel_max_rad_s": round(grip_vel_max_rad_s["left"], 4),
                "gripper_vel_limit_rad_s": round(ik_solver.gripper_velocity_limit_rad_s("left"), 4),
                "gripper_vel_exceed_count": grip_vel_exceed_count["left"],
            },
            "right": {
                "max_pos_err_mm": round(max(ik_pos_err_mm["right"]), 6),
                "max_rot_err_deg": round(max(ik_rot_err_deg["right"]), 6),
                "max_joint_step_deg": round(max(ik_max_dq_deg["right"]), 4),
                "min_limit_margin_deg": round(min(ik_min_margin_deg["right"]), 3),
                "arm_vel_max_limit_ratio": round(arm_vel_ratio_max["right"], 4),
                "arm_vel_exceed_count": arm_vel_exceed_count["right"],
                "gripper_vel_max_rad_s": round(grip_vel_max_rad_s["right"], 4),
                "gripper_vel_limit_rad_s": round(ik_solver.gripper_velocity_limit_rad_s("right"), 4),
                "gripper_vel_exceed_count": grip_vel_exceed_count["right"],
            },
        },
        "closed_loop_e_star_tracking": {
            "status": "PASS" if e2e_track_ok else "FAIL",
            "left_max_pos_err_mm": round(max(e2e_tip_pos_err_mm["left"]), 6),
            "left_max_rot_err_deg": round(max(e2e_tip_rot_err_deg["left"]), 6),
            "right_max_pos_err_mm": round(max(e2e_tip_pos_err_mm["right"]), 6),
            "right_max_rot_err_deg": round(max(e2e_tip_rot_err_deg["right"]), 6),
            "max_gripper_abs_diff": round(max(max(e2e_grip_err["left"]), max(e2e_grip_err["right"])), 6),
        },
        "gripper_motor_range_deg": {
            "left": [round(min(motor_deg_all["left"]), 2), round(max(motor_deg_all["left"]), 2)],
            "right": [round(min(motor_deg_all["right"]), 2), round(max(motor_deg_all["right"]), 2)],
        },
        "gripper_urdf_master_range_deg": {
            "left": [round(min(urdf_grip_deg_all["left"]), 2), round(max(urdf_grip_deg_all["left"]), 2)],
            "right": [round(min(urdf_grip_deg_all["right"]), 2), round(max(urdf_grip_deg_all["right"]), 2)],
        },
    }

    task_frame_states = [] if preroll_aborted else (frame_states[n_prep:] if len(frame_states) > n_prep else [])
    four_curves, four_curve_metrics = _build_four_curve_series(
        raw_aligned=raw_aligned,
        actions=actions,
        states=states,
        frame_states=task_frame_states,
        T_B_E_ref=T_B_E_ref,
        T_B_C_robot=T_B_C_indep,
        reference=valid_ref,
    )

    overall_ok = (
        stage_1_report["status"] == "PASS"
        and stage_2_report["status"] == "PASS"
        and stage_3_report["status"] == "PASS"
        and stage_4_report["status"] == "PASS"
        and stage_5_report["status"] == "PASS"
    )
    report = _sanitize_json_strict(
        {
            "pipeline": "stage_1_to_5_e2e_autolife",
            "overall_status": "PASS" if overall_ok else "FAIL",
            "offline_synthetic_mode": bool(offline_any),
            "stage_1_data_filter": stage_1_report,
            "stage_2_se3_and_gripper": stage_2_report,
            "stage_3_action_chunks": stage_3_report,
            "stage_4_head_camera_and_state_loop": stage_4_report,
            "stage_5_safe_motion_and_7dof_ik": stage_5_report,
            "four_curve_stage2_to_4_proof": four_curve_metrics,
        }
    )

    trace = {
        "urdf_path": up,
        "dataset_dir": None if lerobot_dataset_dir is None else Path(lerobot_dataset_dir).resolve(),
        "episode_index": ep_idx,
        "global_indices": ep_data["global_indices"],
        "reference": valid_ref,
        "neck_deg": nk,
        "extra_joints_deg": dict(merged_extra_deg),
        "T_B_C_robot": T_B_C_indep,
        "T_re": T_re,
        "ws_min_m": ws_min,
        "ws_max_m": ws_max,
        "control_hz": hz_val,
        "k_exec": ke,
        "preroll_steps": n_prep,
        "preroll_aborted": bool(preroll_aborted),
        "frame_states": frame_states,
        "published_eef_commands": pub_eef,
        "published_gripper_commands": pub_grip,
        "arm_joint_names": {s: ik_solver.arm_joint_names(s) for s in VALID_ARM_SIDES},
        "ik_pos_err_mm": ik_pos_err_mm,
        "ik_max_dq_deg": ik_max_dq_deg,
        "motor_deg_all": motor_deg_all,
        "urdf_grip_deg_all": urdf_grip_deg_all,
        "four_curves": four_curves,
        "quat_continuity": quat_cont,
    }
    return report, trace


# ---------------------------------------------------------------------------
# 视频解码（LeRobot v3.0 AV1 -> 同步帧字典）
# ---------------------------------------------------------------------------


def _decode_lerobot_camera_frames(
    dataset_dir: Path,
    cam_key: str,
    target_global_indices: Sequence[int],
    *,
    resize_wh: tuple[int, int] | None = None,
) -> dict[int, np.ndarray]:
    import av
    import cv2

    video_path = Path(dataset_dir) / f"videos/observation.images.{cam_key}/chunk-000/file-000.mp4"
    if not video_path.is_file():
        return {}
    wanted = set(int(i) for i in target_global_indices)
    if not wanted:
        return {}
    max_idx = max(wanted)
    out: dict[int, np.ndarray] = {}
    with av.open(str(video_path)) as container:
        for idx, frame in enumerate(container.decode(video=0)):
            if idx in wanted:
                img_bgr = frame.to_ndarray(format="bgr24")
                if resize_wh is not None and (img_bgr.shape[1], img_bgr.shape[0]) != resize_wh:
                    img_bgr = cv2.resize(img_bgr, resize_wh, interpolation=cv2.INTER_AREA)
                out[idx] = img_bgr
                if len(out) == len(wanted):
                    break
            if idx >= max_idx:
                break
    return out


# ---------------------------------------------------------------------------
# Rerun 3D AutoLife 310 全臂+4连杆夹爪交互回放台 + 四组曲线对比（100% 纯 ASCII）
# ---------------------------------------------------------------------------


def generate_stage_1_to_5_rerun(
    out_rrd: Path | str,
    trace: Mapping[str, Any],
    *,
    stride: int = 2,
    include_video: bool = True,
    jpeg_quality: int = 78,
) -> dict[str, Any]:
    """生成 AutoLife 310 全臂+夹爪 3D 验证台与 4 组曲线多标签页对比（100% 纯 ASCII，零告警）。"""
    import cv2
    import rerun as rr
    import rerun.blueprint as rrb

    st_val = _req_strict_int(stride, "stride", min_val=1)
    jq_val = _req_strict_int(jpeg_quality, "jpeg_quality", min_val=1, max_val=100)
    if not isinstance(include_video, bool):
        raise TypeError(f"include_video must be bool, got {type(include_video).__name__}")

    up = Path(trace["urdf_path"]).resolve()
    if not up.is_file():
        raise FileNotFoundError(f"AutoLife URDF not found: {up}")
    nk = _parse_finite_vec(trace["neck_deg"], 3, "neck_deg")
    raw_extra = trace.get("extra_joints_deg")
    extra_joints_deg: dict[str, float] = {}
    if raw_extra is not None:
        if not isinstance(raw_extra, Mapping):
            raise ValueError("extra_joints_deg in trace must be a mapping.")
        allowed_body = set(AUTOLIFE_LEG_WAIST_JOINTS)
        for jname, jval in raw_extra.items():
            jn = str(jname)
            if jn not in allowed_body:
                raise ValueError(
                    f"extra_joints_deg in trace only permits revolute leg/waist joints {AUTOLIFE_LEG_WAIST_JOINTS}, got {jn!r}."
                )
            extra_joints_deg[jn] = _req_finite_float(jval, f"extra_joints_deg[{jn!r}]")
    T_B_C = np.asarray(trace["T_B_C_robot"], dtype=np.float64)
    ws_min = np.asarray(trace["ws_min_m"], dtype=np.float64)
    ws_max = np.asarray(trace["ws_max_m"], dtype=np.float64)
    frame_states: list[dict[str, Any]] = trace["frame_states"]
    pub_eef: list[dict[str, list[float]]] = trace["published_eef_commands"]
    arm_joint_names: dict[ArmSide, tuple[str, ...]] = trace["arm_joint_names"]
    ref_name = str(trace["reference"])
    control_hz = float(trace["control_hz"])
    k_exec = int(trace["k_exec"])
    n_prep = _req_strict_int(trace.get("preroll_steps", 0), "preroll_steps", min_val=0)
    raw_preroll_aborted = trace.get("preroll_aborted", False)
    if not isinstance(raw_preroll_aborted, bool):
        raise TypeError(
            f"trace['preroll_aborted'] must be strict bool, got {type(raw_preroll_aborted).__name__}: {raw_preroll_aborted!r}"
        )
    preroll_aborted_flag = raw_preroll_aborted
    if len(frame_states) < 1:
        raise ValueError("frame_states must contain at least 1 frame.")
    if not preroll_aborted_flag and n_prep >= len(frame_states):
        raise ValueError(f"preroll_steps={n_prep} must be < len(frame_states)={len(frame_states)}.")
    global_indices = np.asarray(trace["global_indices"], dtype=np.int64)
    dataset_dir: Path | None = trace.get("dataset_dir")
    four_curves: Mapping[str, Any] = trace["four_curves"]
    q_cont = trace.get("quat_continuity") or _verify_quat_stream_continuity(pub_eef)

    out_path = Path(out_rrd).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)

    n_states = len(frame_states)
    preroll_only_mode = preroll_aborted_flag or n_prep >= n_states
    if preroll_only_mode:
        # 前置过渡中断/限幅导致未进入任务段：忠实回放已执行前置帧，绝不误标为任务第 0 帧或零时间戳
        prep_sample_idx = list(range(0, n_states, st_val))
        if prep_sample_idx[-1] != n_states - 1:
            prep_sample_idx.append(n_states - 1)
        task_local_idx: list[int] = []
        sample_idx = prep_sample_idx
    else:
        n_task_states = n_states - n_prep
        prep_sample_idx = list(range(0, n_prep, st_val)) if n_prep > 0 else []
        task_local_idx = list(range(0, n_task_states, st_val))
        if task_local_idx[-1] != n_task_states - 1:
            task_local_idx.append(n_task_states - 1)
        sample_idx = prep_sample_idx + [n_prep + k for k in task_local_idx]

    has_video = bool(include_video and dataset_dir is not None and (dataset_dir / "videos").is_dir())
    head_imgs: dict[int, np.ndarray] = {}
    lw_imgs: dict[int, np.ndarray] = {}
    rw_imgs: dict[int, np.ndarray] = {}
    if has_video and dataset_dir is not None:
        g_list = sorted({int(global_indices[max(0, i - n_prep)]) for i in sample_idx if max(0, i - n_prep) < len(global_indices)})
        head_imgs = _decode_lerobot_camera_frames(dataset_dir, "base_0_rgb", g_list, resize_wh=(640, 480))
        lw_imgs = _decode_lerobot_camera_frames(dataset_dir, "left_wrist_0_rgb", g_list, resize_wh=(320, 240))
        rw_imgs = _decode_lerobot_camera_frames(dataset_dir, "right_wrist_0_rgb", g_list, resize_wh=(320, 240))
        has_video = len(head_imgs) > 0

    flips_l = int(q_cont["left"]["sign_flips"])
    flips_r = int(q_cont["right"]["sign_flips"])

    # 100% 纯 ASCII Blueprint 标题与动态计数
    t_3d = _assert_pure_ascii(f"AutoLife 310 3D URDF (Stage 2-5 Closed-Loop, {ref_name})", "t_3d")
    t_head = _assert_pure_ascii("Head RGB (base_0_rgb)", "t_head")
    t_lw = _assert_pure_ascii("Left Wrist RGB", "t_lw")
    t_rw = _assert_pure_ascii("Right Wrist RGB", "t_rw")

    # Tab 1: 4-Curve Overview (Raw vs Processed)
    tab1 = rrb.Vertical(
        rrb.Horizontal(
            rrb.TimeSeriesView(
                origin="curves/tab1_raw_xyz",
                name=_assert_pure_ascii("1A. RAW XYZ [Unprocessed: Pika W vs AutoLife B] (m)"),
            ),
            rrb.TimeSeriesView(
                origin="curves/tab1_proc_estar_dp",
                name=_assert_pure_ascii("1B. PROCESSED Stage 2-3 E* Step [Pika vs AutoLife] (mm)"),
            ),
        ),
        rrb.Horizontal(
            rrb.TimeSeriesView(
                origin="curves/tab1_raw_gripper",
                name=_assert_pure_ascii("1C. RAW Gripper [Pika mm vs AutoLife Motor deg]"),
            ),
            rrb.TimeSeriesView(
                origin="curves/tab1_proc_gripper",
                name=_assert_pure_ascii("1D. PROCESSED Gripper [Pika g01 vs AutoLife g01]"),
            ),
        ),
        name=_assert_pure_ascii("1. 4-Curve Overview (Raw vs Processed)"),
    )
    # Tab 2: Stage 2 Orientation & Lever-Arm Proof (Raw Local Frame vs Canonical E*)
    tab2 = rrb.Vertical(
        rrb.Horizontal(
            rrb.TimeSeriesView(
                origin="curves/tab2_raw_local_dp",
                name=_assert_pure_ascii("2A. RAW Local Trans Step [Pika vs AutoLife Wrist] (mm)"),
            ),
            rrb.TimeSeriesView(
                origin="curves/tab1_proc_estar_dp",
                name=_assert_pure_ascii("2B. PROCESSED E* Trans Step [Pika vs AutoLife] (mm)"),
            ),
        ),
        rrb.Horizontal(
            rrb.TimeSeriesView(
                origin="curves/tab2_raw_local_dr",
                name=_assert_pure_ascii("2C. RAW Local Rot Step [Rx(+90) Swapped] (deg)"),
            ),
            rrb.TimeSeriesView(
                origin="curves/tab2_proc_estar_dr",
                name=_assert_pure_ascii("2D. PROCESSED E* Rot Step [Aligned] (deg)"),
            ),
        ),
        name=_assert_pure_ascii("2. Stage 2 Proof (Raw Wrist vs E*)"),
    )
    # Tab 3: Stage 4 Head-Camera C & Inter-Hand H_t Proof
    tab3 = rrb.Vertical(
        rrb.Horizontal(
            rrb.TimeSeriesView(
                origin="curves/tab3_proc_cam_xyz",
                name=_assert_pure_ascii("3A. PROCESSED Stage 4 Cam C XYZ [Pika vs AutoLife] (m)"),
            ),
            rrb.TimeSeriesView(
                origin="curves/tab3_proc_inter_hand",
                name=_assert_pure_ascii("3B. PROCESSED Stage 4 Inter-Hand H_t [Pika vs AutoLife] (m)"),
            ),
        ),
        rrb.Horizontal(
            rrb.TimeSeriesView(
                origin="curves/tab3_proc_cam_rpy_l",
                name=_assert_pure_ascii("3C. PROCESSED Stage 4 Left RPY in C [Pika vs AutoLife] (deg)"),
            ),
            rrb.TimeSeriesView(
                origin="curves/tab3_proc_cam_rpy_r",
                name=_assert_pure_ascii("3D. PROCESSED Stage 4 Right RPY in C [Pika vs AutoLife] (deg)"),
            ),
        ),
        name=_assert_pure_ascii("3. Stage 4 Proof (Cam C & Inter-Hand)"),
    )
    # Tab 4: Stage 5 ROS2 Quaternions & 7-DOF IK Proof
    tab4 = rrb.Vertical(
        rrb.Horizontal(
            rrb.TimeSeriesView(
                origin="metrics/quat_left",
                name=_assert_pure_ascii(f"4A. Stage 5 ROS2 Quat Left (flips={flips_l})"),
            ),
            rrb.TimeSeriesView(
                origin="metrics/quat_right",
                name=_assert_pure_ascii(f"4B. Stage 5 ROS2 Quat Right (flips={flips_r})"),
            ),
        ),
        rrb.Horizontal(
            rrb.TimeSeriesView(
                origin="metrics/gripper_motor_deg",
                name=_assert_pure_ascii("4C. Stage 5 Gripper Motor [0=Open, 360=Closed deg]"),
            ),
            rrb.TimeSeriesView(
                origin="metrics/ik_err_mm",
                name=_assert_pure_ascii("4D. 7-DOF URDF IK Tracking Error (mm)"),
            ),
        ),
        name=_assert_pure_ascii("4. Stage 5 Proof (ROS2 Quats & IK)"),
    )

    tabs_pane = rrb.Tabs(tab1, tab2, tab3, tab4)

    right_rows: list[Any] = []
    if has_video:
        cam_row = rrb.Horizontal(
            rrb.Spatial2DView(origin="video/head_rgb", name=t_head),
            rrb.Vertical(
                rrb.Spatial2DView(origin="video/left_wrist_rgb", name=t_lw),
                rrb.Spatial2DView(origin="video/right_wrist_rgb", name=t_rw),
            ),
            column_shares=[3, 2],
        )
        right_rows.append(cam_row)
    right_rows.append(tabs_pane)

    bp = rrb.Blueprint(
        rrb.Horizontal(
            rrb.Spatial3DView(origin="autolife", name=t_3d),
            rrb.Vertical(*right_rows, row_shares=[3, 5] if has_video else [1]),
            column_shares=[5, 6],
        ),
        collapse_panels=True,
    )

    rec = rr.RecordingStream("stage_1_to_5_e2e_autolife")
    rec.save(out_path, default_blueprint=bp)

    # 静态 URDF
    urdf_tree = rr.urdf.UrdfTree.from_file_path(
        up,
        entity_path_prefix="autolife",
        frame_prefix="autolife/",
    )
    urdf_tree.log_urdf_to_recording(rec)
    rec.log("autolife", rr.ViewCoordinates.RIGHT_HAND_Z_UP, static=True)

    # 静态时间序列样式（100% 纯 ASCII，四组曲线配色清晰区分 Raw vs Processed）
    series_defs: list[tuple[str, str, list[int], float]] = [
        # Tab 1A: Raw World/Base XYZ (Right arm X/Y/Z as representative + Left Z)
        ("curves/tab1_raw_xyz/1_raw_pika_R_x", "1_raw_pika_R_X_W", [255, 110, 110], 1.8),
        ("curves/tab1_raw_xyz/1_raw_pika_R_y", "1_raw_pika_R_Y_W", [255, 175, 90], 1.8),
        ("curves/tab1_raw_xyz/1_raw_pika_R_z", "1_raw_pika_R_Z_W", [255, 225, 100], 1.8),
        ("curves/tab1_raw_xyz/2_raw_auto_R_x", "2_raw_auto_R_X_B", [85, 175, 255], 1.8),
        ("curves/tab1_raw_xyz/2_raw_auto_R_y", "2_raw_auto_R_Y_B", [120, 230, 255], 1.8),
        ("curves/tab1_raw_xyz/2_raw_auto_R_z", "2_raw_auto_R_Z_B", [185, 140, 255], 1.8),
        # Tab 1B / 2B: Processed Stage 2-3 E* Translation Step (mm)
        ("curves/tab1_proc_estar_dp/3_proc_pika_R_dx", "3_proc_pika_R_dX", [255, 100, 100], 2.6),
        ("curves/tab1_proc_estar_dp/3_proc_pika_R_dy", "3_proc_pika_R_dY", [70, 230, 110], 2.6),
        ("curves/tab1_proc_estar_dp/3_proc_pika_R_dz", "3_proc_pika_R_dZ", [80, 160, 255], 2.6),
        ("curves/tab1_proc_estar_dp/4_proc_auto_R_dx", "4_proc_auto_R_dX", [255, 220, 70], 1.4),
        ("curves/tab1_proc_estar_dp/4_proc_auto_R_dy", "4_proc_auto_R_dY", [235, 115, 255], 1.4),
        ("curves/tab1_proc_estar_dp/4_proc_auto_R_dz", "4_proc_auto_R_dZ", [90, 245, 245], 1.4),
        # Tab 1C: Raw Gripper (Pika mm vs AutoLife Motor deg)
        ("curves/tab1_raw_gripper/1_raw_pika_L_mm", "1_raw_pika_L_mm", [255, 150, 80], 2.0),
        ("curves/tab1_raw_gripper/1_raw_pika_R_mm", "1_raw_pika_R_mm", [255, 95, 95], 2.0),
        ("curves/tab1_raw_gripper/2_raw_auto_L_deg", "2_raw_auto_L_deg", [80, 200, 255], 2.0),
        ("curves/tab1_raw_gripper/2_raw_auto_R_deg", "2_raw_auto_R_deg", [190, 120, 255], 2.0),
        # Tab 1D: Processed Gripper [0..1]
        ("curves/tab1_proc_gripper/3_proc_pika_L_g01", "3_proc_pika_L_g01", [55, 235, 110], 2.8),
        ("curves/tab1_proc_gripper/4_proc_auto_L_g01", "4_proc_auto_L_g01", [255, 225, 70], 1.4),
        ("curves/tab1_proc_gripper/3_proc_pika_R_g01", "3_proc_pika_R_g01", [235, 85, 235], 2.8),
        ("curves/tab1_proc_gripper/4_proc_auto_R_g01", "4_proc_auto_R_g01", [80, 240, 250], 1.4),
        # Tab 2A: Raw Local Trans Step (mm)
        ("curves/tab2_raw_local_dp/1_raw_pika_R_dy", "1_raw_pika_R_dY", [70, 230, 110], 2.0),
        ("curves/tab2_raw_local_dp/1_raw_pika_R_dz", "1_raw_pika_R_dZ", [80, 160, 255], 2.0),
        ("curves/tab2_raw_local_dp/2_raw_auto_R_dy", "2_raw_auto_R_dY", [255, 140, 60], 2.0),
        ("curves/tab2_raw_local_dp/2_raw_auto_R_dz", "2_raw_auto_R_dZ", [245, 90, 210], 2.0),
        # Tab 2C: Raw Local Rot Step (deg)
        ("curves/tab2_raw_local_dr/1_raw_pika_R_dp", "1_raw_pika_R_dPitch", [70, 230, 110], 2.0),
        ("curves/tab2_raw_local_dr/1_raw_pika_R_dy", "1_raw_pika_R_dYaw", [80, 160, 255], 2.0),
        ("curves/tab2_raw_local_dr/2_raw_auto_R_dp", "2_raw_auto_R_dPitch", [255, 140, 60], 2.0),
        ("curves/tab2_raw_local_dr/2_raw_auto_R_dy", "2_raw_auto_R_dYaw", [245, 90, 210], 2.0),
        # Tab 2D: Processed E* Rot Step (deg)
        ("curves/tab2_proc_estar_dr/3_proc_pika_R_dp", "3_proc_pika_R_dPitch", [70, 230, 110], 2.6),
        ("curves/tab2_proc_estar_dr/3_proc_pika_R_dy", "3_proc_pika_R_dYaw", [80, 160, 255], 2.6),
        ("curves/tab2_proc_estar_dr/4_proc_auto_R_dp", "4_proc_auto_R_dPitch", [255, 220, 70], 1.4),
        ("curves/tab2_proc_estar_dr/4_proc_auto_R_dy", "4_proc_auto_R_dYaw", [90, 245, 245], 1.4),
        # Tab 3A: Stage 4 Cam C XYZ (m) — 完整记录 X, Y, Z 三轴
        ("curves/tab3_proc_cam_xyz/3_proc_pika_R_x", "3_proc_pika_R_xC", [255, 95, 95], 2.6),
        ("curves/tab3_proc_cam_xyz/3_proc_pika_R_y", "3_proc_pika_R_yC", [70, 230, 110], 2.6),
        ("curves/tab3_proc_cam_xyz/3_proc_pika_R_z", "3_proc_pika_R_zC", [80, 160, 255], 2.6),
        ("curves/tab3_proc_cam_xyz/4_proc_auto_R_x", "4_proc_auto_R_xC", [255, 220, 70], 1.4),
        ("curves/tab3_proc_cam_xyz/4_proc_auto_R_y", "4_proc_auto_R_yC", [235, 115, 255], 1.4),
        ("curves/tab3_proc_cam_xyz/4_proc_auto_R_z", "4_proc_auto_R_zC", [90, 245, 245], 1.4),
        # Tab 3B: Stage 4 Inter-Hand H_t XYZ (m)
        ("curves/tab3_proc_inter_hand/3_proc_pika_H_x", "3_proc_pika_Hx", [255, 95, 95], 2.6),
        ("curves/tab3_proc_inter_hand/3_proc_pika_H_y", "3_proc_pika_Hy", [70, 230, 110], 2.6),
        ("curves/tab3_proc_inter_hand/3_proc_pika_H_z", "3_proc_pika_Hz", [80, 160, 255], 2.6),
        ("curves/tab3_proc_inter_hand/4_proc_auto_H_x", "4_proc_auto_Hx", [255, 220, 70], 1.4),
        ("curves/tab3_proc_inter_hand/4_proc_auto_H_y", "4_proc_auto_Hy", [235, 115, 255], 1.4),
        ("curves/tab3_proc_inter_hand/4_proc_auto_H_z", "4_proc_auto_Hz", [90, 245, 245], 1.4),
        # Tab 3C & 3D: Stage 4 Cam C RPY (deg)
        ("curves/tab3_proc_cam_rpy_l/3_pika_r", "3_pika_L_Roll", [255, 95, 95], 2.6),
        ("curves/tab3_proc_cam_rpy_l/3_pika_p", "3_pika_L_Pitch", [70, 230, 110], 2.6),
        ("curves/tab3_proc_cam_rpy_l/3_pika_y", "3_pika_L_Yaw", [80, 160, 255], 2.6),
        ("curves/tab3_proc_cam_rpy_l/4_auto_r", "4_auto_L_Roll", [255, 220, 70], 1.4),
        ("curves/tab3_proc_cam_rpy_l/4_auto_p", "4_auto_L_Pitch", [235, 115, 255], 1.4),
        ("curves/tab3_proc_cam_rpy_l/4_auto_y", "4_auto_L_Yaw", [90, 245, 245], 1.4),
        ("curves/tab3_proc_cam_rpy_r/3_pika_r", "3_pika_R_Roll", [255, 95, 95], 2.6),
        ("curves/tab3_proc_cam_rpy_r/3_pika_p", "3_pika_R_Pitch", [70, 230, 110], 2.6),
        ("curves/tab3_proc_cam_rpy_r/3_pika_y", "3_pika_R_Yaw", [80, 160, 255], 2.6),
        ("curves/tab3_proc_cam_rpy_r/4_auto_r", "4_auto_R_Roll", [255, 220, 70], 1.4),
        ("curves/tab3_proc_cam_rpy_r/4_auto_p", "4_auto_R_Pitch", [235, 115, 255], 1.4),
        ("curves/tab3_proc_cam_rpy_r/4_auto_y", "4_auto_R_Yaw", [90, 245, 245], 1.4),
        # Tab 4: Stage 5 ROS2 Quaternions, Gripper Motor & IK Err
        ("metrics/quat_left/qx", "L_qx", [245, 85, 85], 2.0),
        ("metrics/quat_left/qy", "L_qy", [70, 225, 110], 2.0),
        ("metrics/quat_left/qz", "L_qz", [75, 155, 255], 2.0),
        ("metrics/quat_left/qw", "L_qw", [245, 210, 70], 2.0),
        ("metrics/quat_right/qx", "R_qx", [245, 85, 85], 2.0),
        ("metrics/quat_right/qy", "R_qy", [70, 225, 110], 2.0),
        ("metrics/quat_right/qz", "R_qz", [75, 155, 255], 2.0),
        ("metrics/quat_right/qw", "R_qw", [245, 210, 70], 2.0),
        ("metrics/gripper_motor_deg/left", "L_motor_deg", [55, 235, 110], 2.0),
        ("metrics/gripper_motor_deg/right", "R_motor_deg", [235, 85, 235], 2.0),
        ("metrics/ik_err_mm/left", "L_ik_pos_err_mm", [55, 235, 110], 2.0),
        ("metrics/ik_err_mm/right", "R_ik_pos_err_mm", [235, 85, 235], 2.0),
    ]
    for path_s, name_s, rgb, width in series_defs:
        rec.log(
            path_s,
            rr.SeriesLines(colors=[rgb], names=[_assert_pure_ascii(name_s, path_s)], widths=[width]),
            static=True,
        )

    # 静态：前额相机光学系 C_robot 与 Stage 5 安全工作空间线框
    p_cam, R_cam = T_B_C[:3, 3], T_B_C[:3, :3]
    rec.log(
        "autolife/head_camera/C_robot_axes",
        rr.CoordinateFrame("autolife/Link_Zero_Point"),
        rr.Arrows3D(
            origins=[p_cam.tolist()] * 3,
            vectors=[(R_cam[:, 0] * 0.12).tolist(), (R_cam[:, 1] * 0.12).tolist(), (R_cam[:, 2] * 0.12).tolist()],
            colors=[[255, 60, 60], [50, 230, 90], [60, 150, 255]],
            labels=[_assert_pure_ascii("C_+X_Right"), _assert_pure_ascii("C_+Y_Down"), _assert_pure_ascii("C_+Z_Fwd")],
            radii=0.0035,
        ),
        static=True,
    )
    x0, y0, z0 = [float(v) for v in ws_min]
    x1, y1, z1 = [float(v) for v in ws_max]
    bc = [
        [x0, y0, z0], [x1, y0, z0], [x1, y1, z0], [x0, y1, z0],
        [x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1],
    ]
    box_strips = [
        [bc[0], bc[1], bc[2], bc[3], bc[0]],
        [bc[4], bc[5], bc[6], bc[7], bc[4]],
        [bc[0], bc[4]], [bc[1], bc[5]], [bc[2], bc[6]], [bc[3], bc[7]],
    ]
    rec.log(
        "autolife/stage5_safety_box",
        rr.CoordinateFrame("autolife/Link_Zero_Point"),
        rr.LineStrips3D(strips=box_strips, colors=[[230, 200, 70]] * len(box_strips), radii=[0.0018] * len(box_strips)),
        static=True,
    )

    for side in VALID_ARM_SIDES:
        rec.log(f"autolife/e_star/{side}_axes", rr.CoordinateFrame("autolife/Link_Zero_Point"), static=True)
        for tname in ("fingertip_trail", "wrist_trail"):
            rec.log(f"autolife/trails/{side}_{tname}", rr.CoordinateFrame("autolife/Link_Zero_Point"), static=True)

    tip_trails: dict[ArmSide, list[list[float]]] = {"left": [], "right": []}
    wrist_trails: dict[ArmSide, list[list[float]]] = {"left": [], "right": []}
    video_counts = {"head": 0, "left_wrist": 0, "right_wrist": 0}
    urdf_joints_logged: set[str] = set()

    fc_l = four_curves["left"]
    fc_r = four_curves["right"]
    fc_hl = four_curves["inter_hand_pika_xyz_m"]
    fc_ha = four_curves["inter_hand_autolife_xyz_m"]
    fc_n = int(four_curves["n_frames"])

    for seq_i, idx_f in enumerate(sample_idx):
        rec.set_time("frame", sequence=seq_i)
        if preroll_only_mode:
            ds_time_s = -float(max(n_prep, n_states) - idx_f) / control_hz
        elif idx_f < n_prep:
            ds_time_s = -float(n_prep - idx_f) / control_hz
        else:
            ds_time_s = float(idx_f - n_prep) / DATASET_NATIVE_FPS
        rec.set_time("dataset_time_s", duration=ds_time_s)
        rec.set_time("sim_time_s", duration=float(idx_f) / control_hz)
        fs = frame_states[idx_f]

        if seq_i == 0:
            # 同步实机下肢/腰部与颈部姿态关节（时间序列 frame=0 覆盖，杜绝静态重复 child_frame 告警）
            for jname in sorted(extra_joints_deg):
                ang_deg = extra_joints_deg[jname]
                if abs(ang_deg) > 1e-12:
                    rec.log(
                        f"autolife/anim_joints/{jname}",
                        urdf_tree.get_joint_by_name(jname).compute_transform(math.radians(ang_deg), clamp=False),
                    )
                    urdf_joints_logged.add(jname)
            for jname, ang_deg in zip(s4.AUTOLIFE_NECK_JOINTS, nk):
                if abs(float(ang_deg)) > 1e-12:
                    rec.log(
                        f"autolife/anim_joints/{jname}",
                        urdf_tree.get_joint_by_name(jname).compute_transform(math.radians(float(ang_deg)), clamp=False),
                    )
                    urdf_joints_logged.add(jname)

        for side in VALID_ARM_SIDES:
            sd = fs[side]
            for jname, qv in zip(arm_joint_names[side], np.asarray(sd["q_rad"], dtype=np.float64)):
                rec.log(
                    f"autolife/anim_joints/{jname}",
                    urdf_tree.get_joint_by_name(jname).compute_transform(float(qv), clamp=False),
                )
                urdf_joints_logged.add(jname)

            for jname, qv in AutolifeGripperKinematics.expand_mimic_joints_rad(side, float(sd["urdf_gripper_deg"])).items():
                rec.log(
                    f"autolife/anim_joints/{jname}",
                    urdf_tree.get_joint_by_name(jname).compute_transform(float(qv), clamp=False),
                )
                urdf_joints_logged.add(jname)

            T_w = np.asarray(sd["T_wrist"], dtype=np.float64)
            T_e = s23.autolife_wrist_to_canonical(T_w, side, reference=ref_name)
            p_e, R_e = T_e[:3, 3], T_e[:3, :3]
            cap_ch = side[0].upper()
            rec.log(
                f"autolife/e_star/{side}_axes",
                rr.Arrows3D(
                    origins=[p_e.tolist()] * 3,
                    vectors=[(R_e[:, 0] * 0.075).tolist(), (R_e[:, 1] * 0.075).tolist(), (R_e[:, 2] * 0.075).tolist()],
                    colors=[[255, 50, 50], [45, 235, 80], [50, 140, 255]],
                    labels=[_assert_pure_ascii(f"{cap_ch}_E*+X"), _assert_pure_ascii(f"{cap_ch}_E*+Y"), _assert_pure_ascii(f"{cap_ch}_E*+Z")],
                    radii=0.003,
                ),
            )
            tip_trails[side].append(p_e.tolist())
            wrist_trails[side].append(T_w[:3, 3].tolist())
            if len(tip_trails[side]) >= 2:
                rec.log(
                    f"autolife/trails/{side}_fingertip_trail",
                    rr.LineStrips3D(
                        strips=[tip_trails[side]],
                        colors=[[55, 235, 110] if side == "left" else [235, 85, 235]],
                        radii=[0.0032],
                    ),
                )
                rec.log(
                    f"autolife/trails/{side}_wrist_trail",
                    rr.LineStrips3D(
                        strips=[wrist_trails[side]],
                        colors=[[40, 210, 245] if side == "left" else [255, 155, 50]],
                        radii=[0.0020],
                    ),
                )

            if idx_f == 0 or not pub_eef:
                q_cmd = np.asarray(sd["quat_xyzw"], dtype=np.float64)
            else:
                q_cmd = np.asarray(pub_eef[min(idx_f - 1, len(pub_eef) - 1)][f"quat_{side}_in_robot"], dtype=np.float64)
            rec.log(f"metrics/quat_{side}/qx", rr.Scalars(float(q_cmd[0])))
            rec.log(f"metrics/quat_{side}/qy", rr.Scalars(float(q_cmd[1])))
            rec.log(f"metrics/quat_{side}/qz", rr.Scalars(float(q_cmd[2])))
            rec.log(f"metrics/quat_{side}/qw", rr.Scalars(float(q_cmd[3])))
            rec.log(f"metrics/gripper_motor_deg/{side}", rr.Scalars(float(sd["motor_deg"])))
            rec.log(f"metrics/ik_err_mm/{side}", rr.Scalars(float(sd["pos_err_mm"])))

        # 记录 4 组对比曲线（仅非中止任务段 idx_f >= n_prep 记录，与 episode3 帧 1:1 对齐）
        if (not preroll_only_mode) and idx_f >= n_prep:
            task_f = idx_f - n_prep
            if task_f < fc_n:
                rec.log("curves/tab1_raw_xyz/1_raw_pika_R_x", rr.Scalars(float(fc_r["raw_pika_world_xyz_m"][task_f, 0])))
                rec.log("curves/tab1_raw_xyz/1_raw_pika_R_y", rr.Scalars(float(fc_r["raw_pika_world_xyz_m"][task_f, 1])))
                rec.log("curves/tab1_raw_xyz/1_raw_pika_R_z", rr.Scalars(float(fc_r["raw_pika_world_xyz_m"][task_f, 2])))
                rec.log("curves/tab1_raw_xyz/2_raw_auto_R_x", rr.Scalars(float(fc_r["raw_autolife_base_xyz_m"][task_f, 0])))
                rec.log("curves/tab1_raw_xyz/2_raw_auto_R_y", rr.Scalars(float(fc_r["raw_autolife_base_xyz_m"][task_f, 1])))
                rec.log("curves/tab1_raw_xyz/2_raw_auto_R_z", rr.Scalars(float(fc_r["raw_autolife_base_xyz_m"][task_f, 2])))

                rec.log("curves/tab1_proc_estar_dp/3_proc_pika_R_dx", rr.Scalars(float(fc_r["proc_pika_estar_dp_mm"][task_f, 0])))
                rec.log("curves/tab1_proc_estar_dp/3_proc_pika_R_dy", rr.Scalars(float(fc_r["proc_pika_estar_dp_mm"][task_f, 1])))
                rec.log("curves/tab1_proc_estar_dp/3_proc_pika_R_dz", rr.Scalars(float(fc_r["proc_pika_estar_dp_mm"][task_f, 2])))
                rec.log("curves/tab1_proc_estar_dp/4_proc_auto_R_dx", rr.Scalars(float(fc_r["proc_autolife_estar_dp_mm"][task_f, 0])))
                rec.log("curves/tab1_proc_estar_dp/4_proc_auto_R_dy", rr.Scalars(float(fc_r["proc_autolife_estar_dp_mm"][task_f, 1])))
                rec.log("curves/tab1_proc_estar_dp/4_proc_auto_R_dz", rr.Scalars(float(fc_r["proc_autolife_estar_dp_mm"][task_f, 2])))

                rec.log("curves/tab1_raw_gripper/1_raw_pika_L_mm", rr.Scalars(float(fc_l["raw_pika_gripper_mm"][task_f])))
                rec.log("curves/tab1_raw_gripper/1_raw_pika_R_mm", rr.Scalars(float(fc_r["raw_pika_gripper_mm"][task_f])))
                rec.log("curves/tab1_raw_gripper/2_raw_auto_L_deg", rr.Scalars(float(fc_l["raw_autolife_motor_deg"][task_f])))
                rec.log("curves/tab1_raw_gripper/2_raw_auto_R_deg", rr.Scalars(float(fc_r["raw_autolife_motor_deg"][task_f])))

                rec.log("curves/tab1_proc_gripper/3_proc_pika_L_g01", rr.Scalars(float(fc_l["proc_pika_gripper_01"][task_f])))
                rec.log("curves/tab1_proc_gripper/4_proc_auto_L_g01", rr.Scalars(float(fc_l["proc_autolife_gripper_01"][task_f])))
                rec.log("curves/tab1_proc_gripper/3_proc_pika_R_g01", rr.Scalars(float(fc_r["proc_pika_gripper_01"][task_f])))
                rec.log("curves/tab1_proc_gripper/4_proc_auto_R_g01", rr.Scalars(float(fc_r["proc_autolife_gripper_01"][task_f])))

                rec.log("curves/tab2_raw_local_dp/1_raw_pika_R_dy", rr.Scalars(float(fc_r["raw_pika_local_dp_mm"][task_f, 1])))
                rec.log("curves/tab2_raw_local_dp/1_raw_pika_R_dz", rr.Scalars(float(fc_r["raw_pika_local_dp_mm"][task_f, 2])))
                rec.log("curves/tab2_raw_local_dp/2_raw_auto_R_dy", rr.Scalars(float(fc_r["raw_autolife_wrist_dp_mm"][task_f, 1])))
                rec.log("curves/tab2_raw_local_dp/2_raw_auto_R_dz", rr.Scalars(float(fc_r["raw_autolife_wrist_dp_mm"][task_f, 2])))

                rec.log("curves/tab2_raw_local_dr/1_raw_pika_R_dp", rr.Scalars(float(fc_r["raw_pika_local_dr_deg"][task_f, 1])))
                rec.log("curves/tab2_raw_local_dr/1_raw_pika_R_dy", rr.Scalars(float(fc_r["raw_pika_local_dr_deg"][task_f, 2])))
                rec.log("curves/tab2_raw_local_dr/2_raw_auto_R_dp", rr.Scalars(float(fc_r["raw_autolife_wrist_dr_deg"][task_f, 1])))
                rec.log("curves/tab2_raw_local_dr/2_raw_auto_R_dy", rr.Scalars(float(fc_r["raw_autolife_wrist_dr_deg"][task_f, 2])))

                rec.log("curves/tab2_proc_estar_dr/3_proc_pika_R_dp", rr.Scalars(float(fc_r["proc_pika_estar_dr_deg"][task_f, 1])))
                rec.log("curves/tab2_proc_estar_dr/3_proc_pika_R_dy", rr.Scalars(float(fc_r["proc_pika_estar_dr_deg"][task_f, 2])))
                rec.log("curves/tab2_proc_estar_dr/4_proc_auto_R_dp", rr.Scalars(float(fc_r["proc_autolife_estar_dr_deg"][task_f, 1])))
                rec.log("curves/tab2_proc_estar_dr/4_proc_auto_R_dy", rr.Scalars(float(fc_r["proc_autolife_estar_dr_deg"][task_f, 2])))

                rec.log("curves/tab3_proc_cam_xyz/3_proc_pika_R_x", rr.Scalars(float(fc_r["proc_pika_cam_xyz_m"][task_f, 0])))
                rec.log("curves/tab3_proc_cam_xyz/3_proc_pika_R_y", rr.Scalars(float(fc_r["proc_pika_cam_xyz_m"][task_f, 1])))
                rec.log("curves/tab3_proc_cam_xyz/3_proc_pika_R_z", rr.Scalars(float(fc_r["proc_pika_cam_xyz_m"][task_f, 2])))
                rec.log("curves/tab3_proc_cam_xyz/4_proc_auto_R_x", rr.Scalars(float(fc_r["proc_autolife_cam_xyz_m"][task_f, 0])))
                rec.log("curves/tab3_proc_cam_xyz/4_proc_auto_R_y", rr.Scalars(float(fc_r["proc_autolife_cam_xyz_m"][task_f, 1])))
                rec.log("curves/tab3_proc_cam_xyz/4_proc_auto_R_z", rr.Scalars(float(fc_r["proc_autolife_cam_xyz_m"][task_f, 2])))

                rec.log("curves/tab3_proc_inter_hand/3_proc_pika_H_x", rr.Scalars(float(fc_hl[task_f, 0])))
                rec.log("curves/tab3_proc_inter_hand/3_proc_pika_H_y", rr.Scalars(float(fc_hl[task_f, 1])))
                rec.log("curves/tab3_proc_inter_hand/3_proc_pika_H_z", rr.Scalars(float(fc_hl[task_f, 2])))
                rec.log("curves/tab3_proc_inter_hand/4_proc_auto_H_x", rr.Scalars(float(fc_ha[task_f, 0])))
                rec.log("curves/tab3_proc_inter_hand/4_proc_auto_H_y", rr.Scalars(float(fc_ha[task_f, 1])))
                rec.log("curves/tab3_proc_inter_hand/4_proc_auto_H_z", rr.Scalars(float(fc_ha[task_f, 2])))

                for ax_i, ax_c in enumerate(("r", "p", "y")):
                    rec.log(f"curves/tab3_proc_cam_rpy_l/3_pika_{ax_c}", rr.Scalars(float(fc_l["proc_pika_cam_rpy_deg"][task_f, ax_i])))
                    rec.log(f"curves/tab3_proc_cam_rpy_l/4_auto_{ax_c}", rr.Scalars(float(fc_l["proc_autolife_cam_rpy_deg"][task_f, ax_i])))
                    rec.log(f"curves/tab3_proc_cam_rpy_r/3_pika_{ax_c}", rr.Scalars(float(fc_r["proc_pika_cam_rpy_deg"][task_f, ax_i])))
                    rec.log(f"curves/tab3_proc_cam_rpy_r/4_auto_{ax_c}", rr.Scalars(float(fc_r["proc_autolife_cam_rpy_deg"][task_f, ax_i])))

        vid_task_idx = 0 if preroll_only_mode else max(0, idx_f - n_prep)
        if has_video and vid_task_idx < len(global_indices):
            g_id = int(global_indices[vid_task_idx])
            if g_id in head_imgs:
                canvas = head_imgs[g_id].copy()
                if preroll_only_mode or idx_f < n_prep:
                    hud = _assert_pure_ascii(
                        f"PRE-ROLL {idx_f:02d}/{n_prep:02d} ({ds_time_s:+4.1f}s) -> EP0 | "
                        f"L:{fs['left']['motor_deg']:5.1f}deg ({fs['left']['gap_cm']:.1f}cm) "
                        f"R:{fs['right']['motor_deg']:5.1f}deg ({fs['right']['gap_cm']:.1f}cm)",
                        "video_hud",
                    )
                else:
                    chunk_no = max(0, (vid_task_idx - 1) // k_exec) if vid_task_idx > 0 else 0
                    hud = _assert_pure_ascii(
                        f"TASK F{vid_task_idx:03d} ({vid_task_idx / DATASET_NATIVE_FPS:4.1f}s) C{chunk_no:02d} | "
                        f"L:{fs['left']['motor_deg']:5.1f}deg ({fs['left']['gap_cm']:.1f}cm) "
                        f"R:{fs['right']['motor_deg']:5.1f}deg ({fs['right']['gap_cm']:.1f}cm)",
                        "video_hud",
                    )
                cv2.rectangle(canvas, (0, 0), (canvas.shape[1], 28), (18, 22, 30), -1)
                cv2.putText(canvas, hud, (8, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (240, 246, 252), 1, cv2.LINE_AA)
                ok, buf = cv2.imencode(".jpg", canvas, [cv2.IMWRITE_JPEG_QUALITY, jq_val])
                if ok:
                    rec.log("video/head_rgb", rr.EncodedImage(contents=buf.tobytes(), media_type="image/jpeg"))
                    video_counts["head"] += 1
            wrist_q = max(1, min(jq_val, jq_val - 6)) if jq_val > 6 else jq_val
            for cam_tag, imgs_dict, ent in (
                ("left_wrist", lw_imgs, "video/left_wrist_rgb"),
                ("right_wrist", rw_imgs, "video/right_wrist_rgb"),
            ):
                if g_id in imgs_dict:
                    ok, buf = cv2.imencode(".jpg", imgs_dict[g_id], [cv2.IMWRITE_JPEG_QUALITY, wrist_q])
                    if ok:
                        rec.log(ent, rr.EncodedImage(contents=buf.tobytes(), media_type="image/jpeg"))
                        video_counts[cam_tag] += 1

    rec.flush()
    rec.disconnect()
    size_mb = out_path.stat().st_size / (1024.0 * 1024.0)
    return {
        "rrd_path": str(out_path),
        "stride": st_val,
        "preroll_frames_logged": len(prep_sample_idx),
        "task_frames_logged": len(task_local_idx),
        "frames_logged": len(sample_idx),
        "animated_urdf_joints_count": len(urdf_joints_logged),
        "animated_urdf_joints": sorted(urdf_joints_logged),
        "video_frames_logged": video_counts,
        "size_mb": round(size_mb, 3),
    }


# ---------------------------------------------------------------------------
# 4 面板工程证明 SVG（四组曲线对比 + 精确坐标轴缩放 + 0 步安全 + 无硬编码）
# ---------------------------------------------------------------------------


def _fmt_pct(frac: float) -> str:
    """保留小数精度并保证任何严格小于 1.0 的比例（含 nextafter(1,0)）绝不误显为 100%。"""
    f = float(frac)
    if f >= 1.0:
        return "100%"
    if f <= 0.0:
        return "0%"
    pct = 100.0 * f
    if round(pct, 1) >= 100.0:
        return f"{min(99.99, math.floor(pct * 100.0) / 100.0):.2f}%"
    return f"{pct:.1f}%"


def generate_stage_1_to_5_svg(
    out_svg: Path | str,
    report: Mapping[str, Any],
    trace: Mapping[str, Any],
) -> dict[str, Any]:
    """生成 6 面板 Stage 1->5 闭环与四组曲线对比 SVG（覆盖 Stage 2/3/4/5，零硬编码、零碰撞）。"""
    out_path = Path(out_svg).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)

    W, H = 1440, 1280
    pub_eef = trace.get("published_eef_commands") or []
    n_cmd = len(pub_eef)
    q_l = np.array([c["quat_left_in_robot"] for c in pub_eef], dtype=np.float64).reshape(-1, 4)
    q_r = np.array([c["quat_right_in_robot"] for c in pub_eef], dtype=np.float64).reshape(-1, 4)

    fc = trace["four_curves"]
    fc_l = fc["left"]
    fc_r = fc["right"]
    n_fc = int(fc["n_frames"])
    xs_fc = np.arange(n_fc, dtype=np.float64)
    xs_cmd = np.arange(n_cmd, dtype=np.float64)

    s1r = report["stage_1_data_filter"]
    s3r = report["stage_3_action_chunks"]
    s4r = report["stage_4_head_camera_and_state_loop"]
    s5r = report["stage_5_safe_motion_and_7dof_ik"]
    fc_m = report["four_curve_stage2_to_4_proof"]

    ws_l_pct = _fmt_pct(s4r["wrist_workspace_bounds"]["left"]["within_stage5_default_ws_fraction"])
    ws_r_pct = _fmt_pct(s4r["wrist_workspace_bounds"]["right"]["within_stage5_default_ws_fraction"])
    estop_cnt = 1 if s5r.get("estop_triggered") else 0
    total_flips = int(s5r["quaternion_continuity"]["left"]["sign_flips"]) + int(s5r["quaternion_continuity"]["right"]["sign_flips"])

    def _poly(xs: np.ndarray, ys: np.ndarray, x0: float, y0: float, pw: float, ph: float, y_min: float, y_max: float) -> str:
        n = len(ys)
        if n == 0:
            return ""
        step = max(1, n // 360)
        idxs = list(range(0, n, step))
        if idxs[-1] != n - 1:
            idxs.append(n - 1)
        pts = []
        span = max(1e-9, y_max - y_min)
        x_span = max(1.0, float(xs[-1] - xs[0])) if n > 1 else 1.0
        for i in idxs:
            px = x0 + (((float(xs[i]) - float(xs[0])) / x_span) * pw if n > 1 else 0.5 * pw)
            py = y0 + ph - ((float(ys[i]) - y_min) / span) * ph
            py = max(y0, min(y0 + ph, py))
            pts.append(f"{px:.1f},{py:.1f}")
        return " ".join(pts)

    sub_text = (
        f"S1:{s1r['verdict']} ({s1r['kept_frames']}/{s1r['total_ref_frames']}) | "
        f"S3:{s3r['n_chunks']} chunks (k={s3r['k_exec']}) | "
        f"S4 WS:({ws_l_pct}/{ws_r_pct}) | "
        f"S5:{s5r['published_steps']}/{s5r['requested_transitions']} steps, "
        f"{estop_cnt} E-Stops, {total_flips} Flips"
    )
    badge_color = "#3fb950" if report["overall_status"] == "PASS" else "#f85149"
    lines: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
        '<defs><style>',
        'text { font-family: "DejaVu Sans", Arial, sans-serif; }',
        '.title { font-size: 20px; font-weight: 700; fill: #f0f6fc; }',
        '.sub { font-size: 13px; fill: #9fb3c8; }',
        '.ptitle { font-size: 14px; font-weight: 700; fill: #e6edf3; }',
        '.tick { font-size: 11px; fill: #8b949e; }',
        '.leg { font-size: 11px; fill: #d0d7de; }',
        '.badge { font-size: 12px; font-weight: 700; fill: #0d1117; }',
        '</style></defs>',
        f'<rect width="{W}" height="{H}" fill="#0d1117"/>',
        f'<rect x="20" y="16" width="{W - 40}" height="74" rx="10" fill="#161b22" stroke="#30363d"/>',
        f'<text x="38" y="45" class="title">{html.escape("Stage 1 -> Stage 5 AutoLife 310 Verification & 4-Curve Proof")}</text>',
        f'<text x="38" y="72" class="sub">{html.escape(sub_text)}</text>',
        f'<rect x="{W - 166}" y="32" width="128" height="38" rx="8" fill="{badge_color}"/>',
        f'<text x="{W - 102}" y="56" text-anchor="middle" class="badge">{html.escape(str(report["overall_status"]))}</text>',
    ]

    # Row 1 Panel 1 (top-left): RAW vs PROCESSED Stage 2-3 Right dY Step (mm) — exact dY diff matching plotted dY curves!
    px0, py0, pw_card, ph_card = 20, 108, 690, 360
    gx, gy, gw, gh = px0 + 62, py0 + 68, pw_card - 90, 240
    r_pika_dy = fc_r["raw_pika_local_dp_mm"][:, 1]
    r_auto_dy = fc_r["raw_autolife_wrist_dp_mm"][:, 1]
    p_pika_dy = fc_r["proc_pika_estar_dp_mm"][:, 1]
    p_auto_dy = fc_r["proc_autolife_estar_dp_mm"][:, 1]
    raw_dy_exact = float(np.max(np.abs(r_pika_dy - r_auto_dy))) if n_fc > 1 else 0.0
    proc_dy_exact = float(np.max(np.abs(p_pika_dy - p_auto_dy))) if n_fc > 1 else 0.0
    y_abs = max(2.0, float(np.max(np.abs(np.concatenate([r_pika_dy, r_auto_dy, p_pika_dy, p_auto_dy])))) * 1.15) if n_fc > 0 else 5.0
    p1_title = f"1. Stage 2-3 4-Curve Right dY (mm): Raw {raw_dy_exact:.2f}mm -> Proc {proc_dy_exact:.4f}mm"
    lines.append(f'<rect x="{px0}" y="{py0}" width="{pw_card}" height="{ph_card}" rx="10" fill="#161b22" stroke="#30363d"/>')
    lines.append(f'<text x="{px0 + 18}" y="{py0 + 28}" class="ptitle">{html.escape(p1_title)}</text>')
    for ci, (lbl, col) in enumerate((
        ("1_raw_pika", "#ff8787"), ("2_raw_auto", "#74c0fc"), ("3_proc_pika", "#51cf66"), ("4_proc_auto", "#ffd43b"),
    )):
        lx = px0 + 18 + ci * 155
        lines.append(f'<line x1="{lx}" y1="{py0 + 48}" x2="{lx + 18}" y2="{py0 + 48}" stroke="{col}" stroke-width="2.4"/>')
        lines.append(f'<text x="{lx + 24}" y="{py0 + 52}" class="leg">{lbl}</text>')
    lines.append(f'<rect x="{gx}" y="{gy}" width="{gw}" height="{gh}" fill="#0d1117" stroke="#21262d"/>')
    for frac_t in (-1.0, -0.5, 0.0, 0.5, 1.0):
        yv = frac_t * y_abs
        yy = gy + gh - ((yv + y_abs) / (2.0 * y_abs)) * gh
        lines.append(f'<line x1="{gx}" y1="{yy:.1f}" x2="{gx + gw}" y2="{yy:.1f}" stroke="#21262d" stroke-dasharray="3,3"/>')
        lines.append(f'<text x="{gx - 8}" y="{yy + 4:.1f}" text-anchor="end" class="tick">{yv:+.1f}</text>')
    if n_fc > 0:
        lines.append(f'<polyline fill="none" stroke="#ff8787" stroke-width="1.5" stroke-opacity="0.7" points="{_poly(xs_fc, r_pika_dy, gx, gy, gw, gh, -y_abs, y_abs)}"/>')
        lines.append(f'<polyline fill="none" stroke="#74c0fc" stroke-width="1.5" stroke-opacity="0.7" points="{_poly(xs_fc, r_auto_dy, gx, gy, gw, gh, -y_abs, y_abs)}"/>')
        lines.append(f'<polyline fill="none" stroke="#51cf66" stroke-width="2.6" points="{_poly(xs_fc, p_pika_dy, gx, gy, gw, gh, -y_abs, y_abs)}"/>')
        lines.append(f'<polyline fill="none" stroke="#ffd43b" stroke-width="1.3" points="{_poly(xs_fc, p_auto_dy, gx, gy, gw, gh, -y_abs, y_abs)}"/>')
    lines.append(f'<text x="{gx + gw / 2:.1f}" y="{py0 + ph_card - 14}" text-anchor="middle" class="tick">Episode Frame Index (0 .. {max(0, n_fc - 1)})</text>')

    # Row 1 Panel 2 (top-right): 4-Curve Right Gripper
    px0, py0, pw_card, ph_card = 730, 108, 690, 360
    gx, gy, gw, gh = px0 + 62, py0 + 68, pw_card - 90, 240
    p2_title = (
        f"2. 4-Curve Gripper Right: Raw r={fc_m['right']['raw_gripper_pearson_corr']:+.3f}"
        f" -> Proc r={fc_m['right']['proc_gripper_pearson_corr']:+.4f} (diff={fc_m['right']['proc_gripper_01_max_abs_diff']:.4f})"
    )
    lines.append(f'<rect x="{px0}" y="{py0}" width="{pw_card}" height="{ph_card}" rx="10" fill="#161b22" stroke="#30363d"/>')
    lines.append(f'<text x="{px0 + 18}" y="{py0 + 28}" class="ptitle">{html.escape(p2_title)}</text>')
    for ci, (lbl, col) in enumerate((
        ("1_raw_pika(mm/100)", "#ff8787"), ("2_raw_auto(deg/360)", "#74c0fc"), ("3_proc_pika(g01)", "#51cf66"), ("4_proc_auto(g01)", "#ffd43b"),
    )):
        lx = px0 + 18 + ci * 165
        lines.append(f'<line x1="{lx}" y1="{py0 + 48}" x2="{lx + 16}" y2="{py0 + 48}" stroke="{col}" stroke-width="2.4"/>')
        lines.append(f'<text x="{lx + 21}" y="{py0 + 52}" class="leg">{lbl}</text>')
    lines.append(f'<rect x="{gx}" y="{gy}" width="{gw}" height="{gh}" fill="#0d1117" stroke="#21262d"/>')
    for yv in (0.0, 0.25, 0.5, 0.75, 1.0):
        yy = gy + gh - yv * gh
        lines.append(f'<line x1="{gx}" y1="{yy:.1f}" x2="{gx + gw}" y2="{yy:.1f}" stroke="#21262d" stroke-dasharray="3,3"/>')
        lines.append(f'<text x="{gx - 8}" y="{yy + 4:.1f}" text-anchor="end" class="tick">{yv:.2f}</text>')
    if n_fc > 0:
        lines.append(f'<polyline fill="none" stroke="#ff8787" stroke-width="1.6" stroke-dasharray="5,3" points="{_poly(xs_fc, fc_r["raw_pika_gripper_mm"] / 100.0, gx, gy, gw, gh, 0.0, 1.0)}"/>')
        lines.append(f'<polyline fill="none" stroke="#74c0fc" stroke-width="1.8" stroke-dasharray="4,3" points="{_poly(xs_fc, fc_r["raw_autolife_motor_deg"] / 360.0, gx, gy, gw, gh, 0.0, 1.0)}"/>')
        lines.append(f'<polyline fill="none" stroke="#51cf66" stroke-width="2.8" points="{_poly(xs_fc, fc_r["proc_pika_gripper_01"], gx, gy, gw, gh, 0.0, 1.0)}"/>')
        lines.append(f'<polyline fill="none" stroke="#ffd43b" stroke-width="1.3" points="{_poly(xs_fc, fc_r["proc_autolife_gripper_01"], gx, gy, gw, gh, 0.0, 1.0)}"/>')
    lines.append(f'<text x="{gx + gw / 2:.1f}" y="{py0 + ph_card - 14}" text-anchor="middle" class="tick">Episode Frame Index (0 .. {max(0, n_fc - 1)})</text>')

    # Row 2 Panel 3 (middle-left): Stage 4 Head Camera Frame C Depth z_C (m) — Processed Pika vs AutoLife
    px0, py0, pw_card, ph_card = 20, 488, 690, 360
    gx, gy, gw, gh = px0 + 62, py0 + 68, pw_card - 90, 240
    if n_fc > 0:
        z_pl = np.asarray(fc_l["proc_pika_cam_xyz_m"], dtype=np.float64).reshape(n_fc, 3)[:, 2]
        z_al = np.asarray(fc_l["proc_autolife_cam_xyz_m"], dtype=np.float64).reshape(n_fc, 3)[:, 2]
        z_pr = np.asarray(fc_r["proc_pika_cam_xyz_m"], dtype=np.float64).reshape(n_fc, 3)[:, 2]
        z_ar = np.asarray(fc_r["proc_autolife_cam_xyz_m"], dtype=np.float64).reshape(n_fc, 3)[:, 2]
        z_all = np.concatenate([z_pl, z_al, z_pr, z_ar])
        z_lo = math.floor((float(z_all.min()) - 0.05) * 10.0) / 10.0
        z_hi = math.ceil((float(z_all.max()) + 0.05) * 10.0) / 10.0
        if z_hi - z_lo < 0.2:
            z_lo, z_hi = z_lo - 0.1, z_hi + 0.1
    else:
        z_pl = z_al = z_pr = z_ar = np.zeros(0, dtype=np.float64)
        z_lo, z_hi = 0.0, 1.0
    p3_title = f"3. Stage 4 Cam C Depth z_C (m): L err={fc_m['left']['proc_cam_c_max_pos_diff_mm']:.4f}mm, R err={fc_m['right']['proc_cam_c_max_pos_diff_mm']:.4f}mm"
    lines.append(f'<rect x="{px0}" y="{py0}" width="{pw_card}" height="{ph_card}" rx="10" fill="#161b22" stroke="#30363d"/>')
    lines.append(f'<text x="{px0 + 18}" y="{py0 + 28}" class="ptitle">{html.escape(p3_title)}</text>')
    for ci, (lbl, col) in enumerate((
        ("3_pika_L_zC", "#51cf66"), ("4_auto_L_zC", "#ffd43b"), ("3_pika_R_zC", "#e879f9"), ("4_auto_R_zC", "#4dabf7"),
    )):
        lx = px0 + 18 + ci * 155
        lines.append(f'<line x1="{lx}" y1="{py0 + 48}" x2="{lx + 18}" y2="{py0 + 48}" stroke="{col}" stroke-width="2.4"/>')
        lines.append(f'<text x="{lx + 24}" y="{py0 + 52}" class="leg">{lbl}</text>')
    lines.append(f'<rect x="{gx}" y="{gy}" width="{gw}" height="{gh}" fill="#0d1117" stroke="#21262d"/>')
    for ti in range(5):
        yv = z_lo + (z_hi - z_lo) * (ti / 4.0)
        yy = gy + gh - (ti / 4.0) * gh
        lines.append(f'<line x1="{gx}" y1="{yy:.1f}" x2="{gx + gw}" y2="{yy:.1f}" stroke="#21262d" stroke-dasharray="3,3"/>')
        lines.append(f'<text x="{gx - 8}" y="{yy + 4:.1f}" text-anchor="end" class="tick">{yv:.2f}</text>')
    if n_fc > 0:
        lines.append(f'<polyline fill="none" stroke="#51cf66" stroke-width="2.6" points="{_poly(xs_fc, z_pl, gx, gy, gw, gh, z_lo, z_hi)}"/>')
        lines.append(f'<polyline fill="none" stroke="#ffd43b" stroke-width="1.3" points="{_poly(xs_fc, z_al, gx, gy, gw, gh, z_lo, z_hi)}"/>')
        lines.append(f'<polyline fill="none" stroke="#e879f9" stroke-width="2.6" points="{_poly(xs_fc, z_pr, gx, gy, gw, gh, z_lo, z_hi)}"/>')
        lines.append(f'<polyline fill="none" stroke="#4dabf7" stroke-width="1.3" points="{_poly(xs_fc, z_ar, gx, gy, gw, gh, z_lo, z_hi)}"/>')
    lines.append(f'<text x="{gx + gw / 2:.1f}" y="{py0 + ph_card - 14}" text-anchor="middle" class="tick">Episode Frame Index (0 .. {max(0, n_fc - 1)})</text>')

    # Row 2 Panel 4 (middle-right): Stage 4 Inter-Hand Relative H_t = inv(T_EL)@T_ER (m)
    px0, py0, pw_card, ph_card = 730, 488, 690, 360
    gx, gy, gw, gh = px0 + 62, py0 + 68, pw_card - 90, 240
    h_p, h_a = fc["inter_hand_pika_xyz_m"], fc["inter_hand_autolife_xyz_m"]
    if n_fc > 0:
        h_all = np.concatenate([h_p.ravel(), h_a.ravel()])
        h_lo = math.floor((float(h_all.min()) - 0.05) * 10.0) / 10.0
        h_hi = math.ceil((float(h_all.max()) + 0.05) * 10.0) / 10.0
        if h_hi - h_lo < 0.2:
            h_lo, h_hi = h_lo - 0.1, h_hi + 0.1
    else:
        h_lo, h_hi = -0.5, 0.5
    p4_title = f"4. Stage 4 Inter-Hand H_t=inv(T_EL)@T_ER (m): Max Err={fc_m['inter_hand_H_t_max_pos_diff_mm']:.4f}mm"
    lines.append(f'<rect x="{px0}" y="{py0}" width="{pw_card}" height="{ph_card}" rx="10" fill="#161b22" stroke="#30363d"/>')
    lines.append(f'<text x="{px0 + 18}" y="{py0 + 28}" class="ptitle">{html.escape(p4_title)}</text>')
    for ci, (lbl, col) in enumerate((
        ("3_pika_Hx", "#ff6b6b"), ("3_pika_Hy", "#51cf66"), ("3_pika_Hz", "#4dabf7"),
        ("4_auto_Hx", "#ffd43b"), ("4_auto_Hy", "#e879f9"), ("4_auto_Hz", "#66d9e8"),
    )):
        lx = px0 + 18 + ci * 108
        lines.append(f'<line x1="{lx}" y1="{py0 + 48}" x2="{lx + 14}" y2="{py0 + 48}" stroke="{col}" stroke-width="2.2"/>')
        lines.append(f'<text x="{lx + 18}" y="{py0 + 52}" class="leg">{lbl}</text>')
    lines.append(f'<rect x="{gx}" y="{gy}" width="{gw}" height="{gh}" fill="#0d1117" stroke="#21262d"/>')
    for ti in range(5):
        yv = h_lo + (h_hi - h_lo) * (ti / 4.0)
        yy = gy + gh - (ti / 4.0) * gh
        lines.append(f'<line x1="{gx}" y1="{yy:.1f}" x2="{gx + gw}" y2="{yy:.1f}" stroke="#21262d" stroke-dasharray="3,3"/>')
        lines.append(f'<text x="{gx - 8}" y="{yy + 4:.1f}" text-anchor="end" class="tick">{yv:+.2f}</text>')
    if n_fc > 0:
        for ci, (cp, ca) in enumerate((("#ff6b6b", "#ffd43b"), ("#51cf66", "#e879f9"), ("#4dabf7", "#66d9e8"))):
            lines.append(f'<polyline fill="none" stroke="{cp}" stroke-width="2.6" points="{_poly(xs_fc, h_p[:, ci], gx, gy, gw, gh, h_lo, h_hi)}"/>')
            lines.append(f'<polyline fill="none" stroke="{ca}" stroke-width="1.3" points="{_poly(xs_fc, h_a[:, ci], gx, gy, gw, gh, h_lo, h_hi)}"/>')
    lines.append(f'<text x="{gx + gw / 2:.1f}" y="{py0 + ph_card - 14}" text-anchor="middle" class="tick">Episode Frame Index (0 .. {max(0, n_fc - 1)})</text>')

    # Row 3 Panel 5 & 6 (bottom row): Stage 5 ROS 2 Quaternions Left & Right (strict [-1.05, +1.05] parity)
    q_colors = ("#ff6b6b", "#51cf66", "#4dabf7", "#ffd43b")
    q_names = ("qx", "qy", "qz", "qw")
    q_ymin, q_ymax = -1.05, 1.05
    for p_idx, (side_lbl, q_arr, px0) in enumerate((("Left", q_l, 20), ("Right", q_r, 730))):
        pw_card, ph_card = 690, 392
        py0 = 868
        gx, gy, gw, gh = px0 + 62, py0 + 70, pw_card - 90, 270
        cont = s5r["quaternion_continuity"][side_lbl.lower()]
        ik_arm = s5r["ik_7dof_kinematics"][side_lbl.lower()]
        q_title = (
            f"{p_idx + 5}. Stage 5 ROS2 Quat {side_lbl} "
            f"(flips={cont['sign_flips']}, min_dot={cont['min_adjacent_dot']:.5f}, IK={ik_arm['max_pos_err_mm']:.4f}mm)"
        )
        lines.append(f'<rect x="{px0}" y="{py0}" width="{pw_card}" height="{ph_card}" rx="10" fill="#161b22" stroke="#30363d"/>')
        lines.append(f'<text x="{px0 + 18}" y="{py0 + 28}" class="ptitle">{html.escape(q_title)}</text>')
        for ci, (qn, qc) in enumerate(zip(q_names, q_colors)):
            lx = px0 + 18 + ci * 86
            lines.append(f'<line x1="{lx}" y1="{py0 + 49}" x2="{lx + 20}" y2="{py0 + 49}" stroke="{qc}" stroke-width="2.5"/>')
            lines.append(f'<text x="{lx + 26}" y="{py0 + 53}" class="leg">{qn}</text>')
        lines.append(f'<rect x="{gx}" y="{gy}" width="{gw}" height="{gh}" fill="#0d1117" stroke="#21262d"/>')
        for yv in (-1.0, -0.5, 0.0, 0.5, 1.0):
            yy = gy + gh - ((yv - q_ymin) / (q_ymax - q_ymin)) * gh
            lines.append(f'<line x1="{gx}" y1="{yy:.1f}" x2="{gx + gw}" y2="{yy:.1f}" stroke="#21262d" stroke-dasharray="3,3"/>')
            lines.append(f'<text x="{gx - 8}" y="{yy + 4:.1f}" text-anchor="end" class="tick">{yv:+.1f}</text>')
        if n_cmd > 0:
            for ci, qc in enumerate(q_colors):
                pts = _poly(xs_cmd, q_arr[:, ci], gx, gy, gw, gh, q_ymin, q_ymax)
                lines.append(f'<polyline fill="none" stroke="{qc}" stroke-width="2.0" points="{pts}"/>')
        else:
            lines.append(f'<text x="{gx + gw / 2:.1f}" y="{gy + gh / 2:.1f}" text-anchor="middle" class="sub">No published ROS2 EEF commands (0 steps)</text>')
        lines.append(f'<text x="{gx + gw / 2:.1f}" y="{py0 + ph_card - 14}" text-anchor="middle" class="tick">Published ROS2 Step Index (0 .. {max(0, n_cmd - 1)})</text>')

    lines.append("</svg>")
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {"svg_path": str(out_path), "width": W, "height": H, "size_bytes": out_path.stat().st_size}


# ---------------------------------------------------------------------------
# CLI 入口
# ---------------------------------------------------------------------------


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Stage 1 -> Stage 5 AutoLife 310 端到端闭环验证、四组曲线与 Rerun 3D 回放生成")
    p.add_argument("--urdf", type=Path, default=DEFAULT_URDF)
    p.add_argument("--init-pose-json", type=Path, default=None, help="显式指定实机 rollout_init_pose.json（缺省时真实模式自动读取默认路径）")
    p.add_argument("--no-init-pose", action="store_true", help="忽略 rollout_init_pose.json，退回直立零位 + --neck-pitch-deg")
    p.add_argument("--raw-episode", type=Path, default=DEFAULT_RAW_EPISODE)
    p.add_argument("--lerobot-dataset", type=Path, default=DEFAULT_LEROBOT_DATASET)
    p.add_argument("--episode-index", type=int, default=0)
    p.add_argument("--reference", choices=["pad_bbox_center", "pad_area_centroid", "distal_tip"], default="pad_bbox_center")
    p.add_argument("--neck-pitch-deg", type=float, default=None)
    p.add_argument("--ready-offset-x-m", type=float, default=DEFAULT_READY_OFFSET_M[0])
    p.add_argument("--chunk-size", type=int, default=DEFAULT_CHUNK_SIZE)
    p.add_argument("--k-exec", type=int, default=DEFAULT_K_EXEC)
    p.add_argument("--control-hz", type=float, default=DEFAULT_CONTROL_HZ)
    p.add_argument("--preroll-steps", type=int, default=None, help="从 rollout_init_pose.json 实机双臂平滑过渡到起手位的步数（默认 24，传 0 跳过）")
    p.add_argument("--stride", type=int, default=2)
    p.add_argument("--no-video", action="store_true")
    p.add_argument("--offline-synthetic", action="store_true", help="显式启用离线合成轨迹（零外部数据集依赖）")
    p.add_argument("--out-json", type=Path, default=DEFAULT_OUT_JSON)
    p.add_argument("--out-rrd", type=Path, default=DEFAULT_OUT_RRD)
    p.add_argument("--out-svg", type=Path, default=DEFAULT_OUT_SVG)
    p.add_argument("--skip-rrd", action="store_true")
    p.add_argument("--skip-svg", action="store_true")
    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    if args.no_init_pose and args.init_pose_json is not None:
        parser.error("Cannot specify both --no-init-pose and --init-pose-json.")
    raw_ep = None if args.offline_synthetic else args.raw_episode
    lr_ds = None if args.offline_synthetic else args.lerobot_dataset
    if args.init_pose_json is not None:
        init_json: Path | None = args.init_pose_json
    elif args.no_init_pose or args.offline_synthetic:
        init_json = None
    else:
        init_json = DEFAULT_INIT_POSE_JSON if DEFAULT_INIT_POSE_JSON.is_file() else None
    if args.neck_pitch_deg is None:
        neck_override = None
    else:
        base_nk = load_rollout_init_pose_json(init_json)["neck_deg"] if init_json is not None else DEFAULT_NECK_DEG
        neck_override = (float(base_nk[0]), float(args.neck_pitch_deg), float(base_nk[2]))
    report, trace = run_stage_1_to_5_e2e(
        urdf_path=args.urdf,
        raw_episode_dir=raw_ep,
        lerobot_dataset_dir=lr_ds,
        init_pose_json=init_json,
        episode_index=args.episode_index,
        reference=args.reference,
        neck_deg=neck_override,
        start_offset_m=(float(args.ready_offset_x_m), 0.0, 0.0),
        chunk_size=args.chunk_size,
        k_exec=args.k_exec,
        control_hz=args.control_hz,
        preroll_steps=args.preroll_steps,
        allow_offline_synthetic=bool(args.offline_synthetic),
    )

    if not args.skip_rrd and args.out_rrd is not None:
        report["rerun_artifact"] = generate_stage_1_to_5_rerun(
            args.out_rrd, trace, stride=args.stride, include_video=not args.no_video
        )
    if not args.skip_svg and args.out_svg is not None:
        report["svg_artifact"] = generate_stage_1_to_5_svg(args.out_svg, report, trace)

    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(
            json.dumps(_sanitize_json_strict(report), ensure_ascii=False, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )

    print(f"=== Stage 1 -> Stage 5 End-to-End AutoLife 310 Playback => {report['overall_status']} ===")
    for k in (
        "stage_1_data_filter",
        "stage_2_se3_and_gripper",
        "stage_3_action_chunks",
        "stage_4_head_camera_and_state_loop",
        "stage_5_safe_motion_and_7dof_ik",
    ):
        print(f"  [{report[k]['status']}] {k}")
    fc_m = report["four_curve_stage2_to_4_proof"]
    print(
        f"  [4-CURVE] Right Raw->Proc: step_pos {fc_m['right']['raw_local_step_max_pos_diff_mm']:.2f}mm -> "
        f"{fc_m['right']['proc_estar_step_max_pos_diff_mm']:.4f}mm | "
        f"gripper r: {fc_m['right']['raw_gripper_pearson_corr']:+.3f} -> {fc_m['right']['proc_gripper_pearson_corr']:+.4f} | "
        f"inter-hand H_t: {fc_m['inter_hand_H_t_max_pos_diff_mm']:.4f}mm"
    )
    if "rerun_artifact" in report:
        ra = report["rerun_artifact"]
        print(
            f"  [RRD] {ra['rrd_path']} ({ra['size_mb']:.3f} MB, {ra['frames_logged']} frames, "
            f"{ra['animated_urdf_joints_count']} animated URDF joints, video={ra['video_frames_logged']})"
        )
    return 0 if report["overall_status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
