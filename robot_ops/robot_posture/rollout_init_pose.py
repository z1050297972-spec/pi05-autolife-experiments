"""AutoLife 310 工作站离线 ``rollout_init_pose.json`` 严格解析与关节/通信健康/镜像一致性核验。

本模块属于工作站离线子模块（不随 310 机载同步，亦不在 ``robot_posture.__init__`` 顶层导入）。
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from embodiment_specs import (
    AUTOLIFE_ARM_JOINT_NAMES,
    AUTOLIFE_ARM_JOINT_SUFFIXES,
    AUTOLIFE_INIT_POSE_JSON_REL_PATH,
    AUTOLIFE_LEG_WAIST_JOINTS,
    AUTOLIFE_NECK_JOINTS,
    ArmSide,
)
from gripper_mapping import (
    DEFAULT_AUTOLIFE_GRIPPER_MAPPER,
    AutolifeGripperConfig,
    AutolifeGripperRangeMapper,
    UnifiedGripperMapper,
)
from robot_safety import RobotObservation
from se3_math import (
    as_finite_float,
    as_finite_vec,
    as_strict_bool,
    pose_to_se3_strict,
    rotmat_to_quat_xyzw,
)

if TYPE_CHECKING:
    from robot_posture.config_loader import RobotPostureConfig
    from robot_posture.urdf_posture import UrdfModelPostureSolution

DEFAULT_INIT_POSE_JSON: Path = (
    next(
        (
            p
            for p in Path(__file__).resolve().parents
            if (p / "pyproject.toml").is_file() or (p / "config" / "virtual_camera.yaml").is_file()
        ),
        Path(__file__).resolve().parents[2],
    )
    / AUTOLIFE_INIT_POSE_JSON_REL_PATH
)


def _resolve_gripper_converter(
    gripper_mapper: Any | None,
) -> tuple[float, float, Callable[[float], float]]:
    if gripper_mapper is None:
        gm: Any = DEFAULT_AUTOLIFE_GRIPPER_MAPPER
    elif isinstance(gripper_mapper, UnifiedGripperMapper):
        gm = gripper_mapper.autolife
    else:
        gm = gripper_mapper

    if isinstance(gm, AutolifeGripperRangeMapper):
        return (
            gm.min_motor_deg,
            gm.max_motor_deg,
            lambda deg: gm.motor_deg_to_01(deg, encoder_overshoot_tol_deg=0.0),
        )
    min_deg = float(getattr(gm, "min_motor_deg", 0.0))
    max_deg = float(getattr(gm, "max_motor_deg", 360.0))
    if callable(getattr(gm, "motor_deg_to_01", None)):
        return (min_deg, max_deg, lambda deg: float(gm.motor_deg_to_01(deg, encoder_overshoot_tol_deg=0.0)))
    if callable(getattr(gm, "motor_deg_to_gripper_01", None)):
        return (min_deg, max_deg, lambda deg: float(gm.motor_deg_to_gripper_01(deg)))
    raise ValueError(
        f"Unsupported gripper_mapper {type(gripper_mapper).__name__}; "
        "expected AutolifeGripperRangeMapper or UnifiedGripperMapper."
    )


def load_rollout_init_pose_json(
    pose_json_path: Path | str = DEFAULT_INIT_POSE_JSON,
    *,
    gripper_mapper: AutolifeGripperRangeMapper | UnifiedGripperMapper | Any | None = None,
) -> dict[str, Any]:
    """严格解析实机 ``rollout_init_pose.json``（腿腰 4 轴 + 颈部 3 轴 + 双臂 7 轴 + 通信健康 + 腕/头 EEF）。"""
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

    min_motor_deg, max_motor_deg, motor_deg_to_01_fn = _resolve_gripper_converter(gripper_mapper)

    def _validate_comm_flags(sec: Mapping[str, Any], section_key: str, length: int) -> None:
        flags = sec.get("communication_lost")
        if not isinstance(flags, list) or len(flags) != length:
            raise ValueError(
                f"rollout_init_pose.json missing or invalid raw_joints_msg.{section_key}.communication_lost "
                f"(expected len {length})."
            )
        for idx, flag in enumerate(flags):
            is_lost = as_strict_bool(
                flag,
                f"rollout_init_pose.json raw_joints_msg.{section_key}.communication_lost[{idx}]",
            )
            if is_lost:
                raise ValueError(
                    f"rollout_init_pose.json reports communication_lost=True at raw_joints_msg.{section_key}[{idx}]."
                )

    def _extract_pos(section_key: str, length: int) -> np.ndarray:
        sec = jmsg.get(section_key)
        if not isinstance(sec, dict) or "position" not in sec:
            raise ValueError(f"rollout_init_pose.json missing raw_joints_msg.{section_key}.position")
        _validate_comm_flags(sec, section_key, length)
        return as_finite_vec(sec["position"], length, f"{section_key}.position")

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
        g_vec = as_finite_vec(g_sec["position"], 1, f"{g_key}.position")
        g_motor_deg[g_side] = as_finite_float(
            float(g_vec[0]),
            f"{g_key}.position[0]",
            min_val=min_motor_deg,
            max_val=max_motor_deg,
        )

    extra_joints_deg = {name: float(val) for name, val in zip(AUTOLIFE_LEG_WAIST_JOINTS, lw_pos)}

    # 若 stage5_observation 同时携带镜像关节角字段，强制核对与 raw_joints_msg 一致，阻断半编辑脏快照
    for obs_k, raw_v, n_len in (
        ("neck_deg", nk_pos, 3),
        ("left_arm_deg", la_pos, 7),
        ("right_arm_deg", ra_pos, 7),
    ):
        if obs_k in obs and obs[obs_k] is not None:
            obs_v = as_finite_vec(obs[obs_k], n_len, f"stage5_observation.{obs_k}")
            if float(np.max(np.abs(obs_v - raw_v))) > 1e-4:
                raise ValueError(
                    f"rollout_init_pose.json mismatch between stage5_observation.{obs_k} and raw_joints_msg."
                )

    for req_k in ("left_pos", "left_quat_xyzw", "right_pos", "right_quat_xyzw", "left_gripper_01", "right_gripper_01"):
        if req_k not in obs:
            raise ValueError(f"rollout_init_pose.json missing stage5_observation.{req_k}")

    init_grip_01: dict[ArmSide, float] = {}
    for side in ("left", "right"):
        raw_g01 = obs[f"{side}_gripper_01"]
        if isinstance(raw_g01, np.ndarray):
            raise ValueError(f"stage5_observation.{side}_gripper_01 must be a scalar float, got ndarray.")
        g01 = as_finite_float(
            raw_g01,
            f"stage5_observation.{side}_gripper_01",
            min_val=0.0,
            max_val=1.0,
        )
        g_from_m = motor_deg_to_01_fn(g_motor_deg[side])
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
        return pose_to_se3_strict(sub["position"], sub["rotation"])

    return {
        "path": str(p),
        "node_id": str(raw.get("node_id", "")),
        "leg_waist_deg": extra_joints_deg,
        "neck_deg": nk_pos,
        "arm_rest_deg": {"left": la_pos, "right": ra_pos},
        "initial_gripper_01": init_grip_01,
        "measured_T_wrist": {
            "left": pose_to_se3_strict(obs["left_pos"], obs["left_quat_xyzw"]),
            "right": pose_to_se3_strict(obs["right_pos"], obs["right_quat_xyzw"]),
        },
        "raw_T_wrist": {
            "left": _extract_raw_eef("left_eef_pose"),
            "right": _extract_raw_eef("right_eef_pose"),
        },
        "measured_T_head": _extract_raw_eef("head_pose"),
    }


def load_rollout_observation(path: Path | str, *, gripper_mapper=None) -> RobotObservation:
    """从已核验的 AutoLife 快照读取离线参考。时间戳 0 防止被误用为实时反馈。"""
    snap = load_rollout_init_pose_json(path, gripper_mapper=gripper_mapper)
    wrists = snap["measured_T_wrist"]
    head = snap["measured_T_head"]
    return RobotObservation(
        ts_ns=0,
        left_pos=wrists["left"][:3, 3],
        left_quat_xyzw=rotmat_to_quat_xyzw(wrists["left"][:3, :3]),
        right_pos=wrists["right"][:3, 3],
        right_quat_xyzw=rotmat_to_quat_xyzw(wrists["right"][:3, :3]),
        left_gripper_01=snap["initial_gripper_01"]["left"],
        right_gripper_01=snap["initial_gripper_01"]["right"],
        leg_waist_deg=np.array([snap["leg_waist_deg"][name] for name in AUTOLIFE_LEG_WAIST_JOINTS]),
        neck_deg=snap["neck_deg"],
        left_arm_deg=snap["arm_rest_deg"]["left"],
        right_arm_deg=snap["arm_rest_deg"]["right"],
        head_pos=head[:3, 3],
        head_quat_xyzw=rotmat_to_quat_xyzw(head[:3, :3]),
    )


def export_urdf_model_rollout_init_pose_dict(
    model_result: UrdfModelPostureSolution,
    cfg: RobotPostureConfig,
    *,
    captured_at_wall_s: float | None = None,
) -> dict[str, Any]:
    """导出严格兼容 ``robot_posture.rollout_init_pose.load_rollout_init_pose_json`` 的模型初姿 JSON 字典。

    同时在顶层写入 ``gripper_calibration_knots_deg_cm`` 元数据；当 YAML 自定义夹爪标定表时，请使用
    ``load_exported_urdf_model_init_pose_json`` 或向 ``load_rollout_init_pose_json`` 传入
    ``gripper_mapper=build_gripper_mapper(cfg).autolife``。
    """
    wall_s = float(time.time() if captured_at_wall_s is None else captured_at_wall_s)
    ts_ns = round(wall_s * 1e9)
    mono_ns = time.monotonic_ns()

    def _joint_state(pos: Sequence[float]) -> dict[str, Any]:
        n = len(pos)
        return {
            "position": [float(v) for v in pos],
            "speed": [0.0] * n,
            "torque": [0.0] * n,
            "temperature": [0.0] * n,
            "communication_lost": [False] * n,
        }

    lw_list = [float(v) for v in model_result.leg_waist_vec_deg]
    nk_list = [float(v) for v in model_result.neck_deg]
    la_list = [float(v) for v in model_result.arm_joints_deg["left"]]
    ra_list = [float(v) for v in model_result.arm_joints_deg["right"]]

    l_pos = model_result.T_B_wrist_achieved["left"][:3, 3].tolist()
    l_quat = rotmat_to_quat_xyzw(model_result.T_B_wrist_achieved["left"][:3, :3]).tolist()
    r_pos = model_result.T_B_wrist_achieved["right"][:3, 3].tolist()
    r_quat = rotmat_to_quat_xyzw(model_result.T_B_wrist_achieved["right"][:3, :3]).tolist()
    h_pos = model_result.T_B_head_link[:3, 3].tolist()
    h_quat = rotmat_to_quat_xyzw(model_result.T_B_head_link[:3, :3]).tolist()

    return {
        "captured_at_wall_s": wall_s,
        "node_id": cfg.initial_posture_solver.ros2.node_id,
        "gripper_calibration_knots_deg_cm": [
            [float(deg), float(open_m) * 100.0]
            for deg, open_m in cfg.autolife_gripper.calibration_knots_deg_m
        ],
        "stage5_observation": {
            "ts_ns": ts_ns,
            "left_pos": l_pos,
            "left_quat_xyzw": l_quat,
            "right_pos": r_pos,
            "right_quat_xyzw": r_quat,
            "left_gripper_01": float(model_result.gripper_01["left"]),
            "right_gripper_01": float(model_result.gripper_01["right"]),
            "neck_deg": nk_list,
            "left_arm_deg": la_list,
            "right_arm_deg": ra_list,
            "leg_waist_deg": lw_list,
            "head_pos": h_pos,
            "head_quat_xyzw": h_quat,
            "recv_monotonic_ns": mono_ns,
            "source_eef_ts_s": wall_s,
            "source_joints_ts_s": wall_s,
        },
        "raw_eef_msg": {
            "timestamp": wall_s,
            "left_eef_pose": {"position": l_pos, "rotation": l_quat},
            "right_eef_pose": {"position": r_pos, "rotation": r_quat},
            "head_pose": {"position": h_pos, "rotation": h_quat},
        },
        "raw_joints_msg": {
            "timestamp": wall_s,
            "leg_waist_joint_state": _joint_state(lw_list),
            "left_arm_joint_state": _joint_state(la_list),
            "right_arm_joint_state": _joint_state(ra_list),
            "left_gripper_state": _joint_state([float(model_result.gripper_motor_deg["left"])]),
            "right_gripper_state": _joint_state([float(model_result.gripper_motor_deg["right"])]),
            "neck_joint_state": _joint_state(nk_list),
            "leg_waist_target_joint_state": list(lw_list),
            "left_arm_target_joint_state": list(la_list),
            "right_arm_target_joint_state": list(ra_list),
            "neck_target_joint_state": list(nk_list),
        },
    }


def load_exported_urdf_model_init_pose_json(pose_json_path: Path | str) -> dict[str, Any]:
    """加载导出的 URDF 模型初姿 JSON，若含 ``gripper_calibration_knots_deg_cm`` 则自动构造 ``AutolifeGripperRangeMapper``。"""
    path = Path(pose_json_path).expanduser().resolve()
    raw = json.loads(path.read_text(encoding="utf-8"))
    gm: AutolifeGripperRangeMapper | None = None
    if isinstance(raw, dict) and raw.get("gripper_calibration_knots_deg_cm") is not None:
        raw_knots = raw["gripper_calibration_knots_deg_cm"]
        if not isinstance(raw_knots, list) or len(raw_knots) < 2:
            raise ValueError("Invalid gripper_calibration_knots_deg_cm in exported init pose JSON.")
        knots_deg_m = tuple(
            (as_finite_float(p[0], f"knots[{i}][0]"), as_finite_float(p[1], f"knots[{i}][1]") / 100.0)
            for i, p in enumerate(raw_knots)
        )
        gm = AutolifeGripperRangeMapper(
            AutolifeGripperConfig(
                motor_min_deg=knots_deg_m[0][0],
                motor_max_deg=knots_deg_m[-1][0],
                encoder_overshoot_tol_deg=0.0,
                calibration_knots_deg_m=knots_deg_m,
            )
        )
    return load_rollout_init_pose_json(path, gripper_mapper=gm)


__all__ = [
    "AUTOLIFE_ARM_JOINT_NAMES",
    "AUTOLIFE_ARM_JOINT_SUFFIXES",
    "AUTOLIFE_LEG_WAIST_JOINTS",
    "AUTOLIFE_NECK_JOINTS",
    "DEFAULT_INIT_POSE_JSON",
    "export_urdf_model_rollout_init_pose_dict",
    "load_exported_urdf_model_init_pose_json",
    "load_rollout_init_pose_json",
    "load_rollout_observation",
]
