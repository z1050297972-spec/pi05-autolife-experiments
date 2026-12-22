"""确定性虚拟时钟与原子提交 AutoLife 310 7-DOF URDF IK 仿真后端（Stage 5 RobotBackend 协议）。"""

from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

import numpy as np

from common.geometry import align_quat_hemisphere, rotmat_to_quat_xyzw
from e2e.kinematics import Autolife7DofArmIK, AutolifeGripperKinematics, DEFAULT_NECK_DEG
from e2e.validation import parse_finite_vec, pose_to_se3, req_finite_float, req_strict_int, se3_error, validate_se3_matrix
from stage_5 import (
    ArmSide,
    DEFAULT_GRIPPER_MAPPER,
    GripperMapper,
    ObservationReadError,
    RobotObservation,
    VALID_ARM_SIDES,
    validate_eef_command_payload,
    validate_gripper_command_payload,
)

__all__ = [
    "AutolifeUrdfSimBackend",
    "VirtualClock",
]


class VirtualClock:
    """确定性离线虚拟单调/挂钟时钟，支持 Stage 5 执行器节拍推进。"""

    def __init__(
        self,
        *,
        start_mono_ns: int = 100_000_000_000,
        start_wall_ns: int = 1_797_702_252_000_000_000,
    ) -> None:
        self.mono_ns = req_strict_int(start_mono_ns, "start_mono_ns", min_val=0)
        self.wall_ns = req_strict_int(start_wall_ns, "start_wall_ns", min_val=0)

    def monotonic_ns(self) -> int:
        return self.mono_ns

    def wall_ns_now(self) -> int:
        return self.wall_ns

    def sleep(self, dt_s: float) -> None:
        dt = req_finite_float(dt_s, "dt_s", min_val=0.0)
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
        self._neck_deg = parse_finite_vec(neck_deg, 3, "neck_deg")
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
            T_init_w = validate_se3_matrix(initial_T_wrist[side], f"initial_T_wrist[{side}]")
            g0 = req_finite_float(initial_gripper_01[side], f"initial_gripper_01[{side}]", min_val=0.0, max_val=1.0)
            lo, hi = self._ik.joint_limits_rad(side)
            if initial_q_rad is not None:
                q0 = parse_finite_vec(initial_q_rad[side], 7, f"initial_q_rad[{side}]")
                if np.any(q0 < lo - 1e-6) or np.any(q0 > hi + 1e-6):
                    raise ValueError(f"initial_q_rad[{side}] exceeds URDF joint limits.")
                T_ach = self._ik.fk(side, q0)
                pe, re = se3_error(T_init_w, T_ach)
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
        self,
        ik_rec: Mapping[str, Any],
        *,
        step_idx: int,
        mono_ns_override: int | None = None,
    ) -> dict[str, Any]:
        snap: dict[str, Any] = {
            "step_idx": int(step_idx),
            "mono_ns": int(self._clock.monotonic_ns() if mono_ns_override is None else mono_ns_override),
            "neck_deg": self._neck_deg.copy(),
        }
        for side in VALID_ARM_SIDES:
            snap[side] = {
                "q_rad": self._q_rad[side].copy(),
                "T_wrist": self._T_ach[side].copy(),
                "quat_xyzw": self._quat[side].copy(),
                "gripper_01": float(self._grip_01[side]),
                "motor_deg": float(self._grip_motor_deg[side]),
                "urdf_gripper_deg": float(self._grip_urdf_deg[side]),
                "gap_cm": float(self._grip_gap_cm[side]),
                "pos_err_mm": float(ik_rec[side]["pos_err_mm"]),
                "rot_err_deg": float(ik_rec[side]["rot_err_deg"]),
                "max_joint_step_deg": float(ik_rec[side]["max_joint_step_deg"]),
                "joint_step_rad": np.asarray(ik_rec[side]["joint_step_rad"], dtype=np.float64).copy(),
                "min_limit_margin_deg": float(ik_rec[side]["min_limit_margin_deg"]),
            }
        return snap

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
            T_tgt = pose_to_se3(valid[f"pos_{side}_in_robot"], valid[f"quat_{side}_in_robot"])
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
        self._frame_states.append(
            self._capture_snapshot(ik_rec, step_idx=len(self._pub_eef), mono_ns_override=now_mono)
        )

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
