"""Stage 5 共享契约 C1 统一接口：ActionAdapter 插槽与 SafeMotionExecutor。

内置三种动作适配器：
- ``base_uncalibrated_test``：未微调 ``pi05_base`` 安全联调（tanh 单位球 + 会话安全气泡 + 默认冻结夹爪）；
- ``delta_eef_7d``：7 维单臂末端增量适配器（支持 base/eef 坐标系与 01/neg1_1 夹爪）；
- ``canonical_e_star_20d``：20 维双臂规范指尖系 ``E*`` 适配器（列优先 rot6d Gram-Schmidt + 耦合指尖缩步）。
零 torch / 零 lerobot / 零顶层 rclpy 依赖。
"""

from __future__ import annotations

import math
import threading
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, replace
from typing import Any, Callable, Literal, Mapping

import numpy as np

from .gripper_mapper import DEFAULT_GRIPPER_MAPPER, GripperMapper
from .ros2_bridge import MockRobotBackend, ReadOnlyBackendView, RobotBackend, Ros2RobotBackend
from .safety_guard import (
    ActionChunkInput, ActionSemantics, ArmBubbleConstraint, ArmCommandTarget, ArmSide,
    ChunkExecutionReport, DEFAULT_NODE_ID, ESTOP_MANUAL_RESET_ACK, ExecutionMode,
    FACTORY_EEF_MAX_STEP_M, FACTORY_EEF_WS_MAX_M, FACTORY_EEF_WS_MIN_M,
    HARD_MAX_HZ, HARD_MAX_ROT_DEG, HARD_MAX_TEST_SCALE_M, HARD_MIN_HZ, MAX_FUTURE_SKEW_S,
    ObservationReadError, PublishAbortedError, REQUIRED_EEF_COMMAND_KEYS, ReadOnlyGuardView,
    RobotObservation, SafeStepResult, SafetyConfig, SafetyGuard, VALID_ACTION_SEMANTICS, VALID_ARM_SIDES,
    _as_finite_float, _as_finite_vec, _as_strict_bool, _as_strict_float_array, _as_strict_int,
    align_quat_hemisphere, install_process_signal_handlers, normalize_quat_xyzw,
    quat_geodesic_angle_deg, quat_geodesic_angle_rad, quat_mul_xyzw, quat_slerp_xyzw,
    quat_xyzw_to_rotmat, restore_process_signal_handlers, rot6d_col_major_to_rotmat,
    rotmat_to_quat_xyzw, rotvec_to_quat_xyzw, validate_eef_command_payload, validate_gripper_command_payload,
)
DesiredArmTargets = dict[ArmSide, tuple[np.ndarray, np.ndarray, float]]
_MIN_HARD_PERIOD_NS: int = int(round((1.0 / HARD_MAX_HZ) * 1e9))

def _validate_se3_matrix(T: np.ndarray, name: str) -> np.ndarray:
    arr = _as_strict_float_array(T, expected_ndim=2, name=name)
    if arr.shape != (4, 4) or not np.allclose(arr[3, :], [0.0, 0.0, 0.0, 1.0], atol=1e-6):
        raise ValueError(f"{name} must be (4, 4) SE(3).")
    R = arr[:3, :3]
    if float(np.max(np.abs(R.T @ R - np.eye(3)))) > 1e-4 or abs(float(np.linalg.det(R)) - 1.0) > 1e-4:
        raise ValueError(f"{name} upper-left 3x3 is not valid SO(3).")
    return arr.copy()

def _pose_to_se3(pos: np.ndarray, quat_xyzw: np.ndarray) -> np.ndarray:
    T = np.eye(4, dtype=np.float64)
    T[:3, :3], T[:3, 3] = quat_xyzw_to_rotmat(quat_xyzw), _as_finite_vec(pos, 3, "pos")
    return T

def _invert_se3(T: np.ndarray) -> np.ndarray:
    inv = np.eye(4, dtype=np.float64)
    inv[:3, :3], inv[:3, 3] = T[:3, :3].T, -(T[:3, :3].T @ T[:3, 3])
    return inv

def _rotmat_to_rotvec(R: np.ndarray) -> np.ndarray:
    sv = 0.5 * np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]], dtype=np.float64)
    st, ct = float(np.linalg.norm(sv)), 0.5 * (float(np.trace(R)) - 1.0)
    theta = math.atan2(st, ct)
    if theta < 1e-12:
        return sv.copy()
    if ct >= 0.0 or st > 1e-6:
        return np.zeros(3) if st == 0.0 else (theta / st) * sv
    B = R + np.eye(3)
    axis = B[:, int(np.argmax(np.linalg.norm(B, axis=0)))]
    n = float(np.linalg.norm(axis))
    axis = axis / n if n > 1e-12 else np.array([1.0, 0.0, 0.0])
    proj = float(np.dot(axis, sv))
    if abs(proj) > 1e-12:
        axis = -axis if proj < 0.0 else axis
    else:
        for c in axis:
            if abs(float(c)) > 1e-12:
                axis = -axis if c < 0.0 else axis; break
    return theta * axis

def _resolve_test_rot_scale_deg(rot_deg: float | None, cfg: SafetyConfig) -> float:
    hi = float(cfg.max_test_rot_deg if cfg.max_test_rot_deg is not None else cfg.max_rot_deg)
    if rot_deg is None:
        return min(1.0, hi)
    r = _as_finite_float(rot_deg, "test_rot_scale_deg")
    if r < 0.0 or r > hi + 1e-12:
        raise ValueError(f"test_rot_scale_deg={r} outside [0, {hi}].")
    return r

@dataclass(frozen=True)
class _CoupledStepDiagnostic:
    raw_target_pos: np.ndarray
    raw_target_quat_xyzw: np.ndarray
    coupled_scale: float
    coupled_clamped: bool

class ActionAdapter(ABC):
    semantics: ActionSemantics
    def validate_action_schema(self, action_dim: int, *, active_arms: tuple[ArmSide, ...], config: SafetyConfig, test_scale_m: float = 0.01, test_rot_scale_deg: float | None = None) -> None:
        _ = (action_dim, active_arms, config, test_scale_m, test_rot_scale_deg)
    @abstractmethod
    def decode_step(self, raw_action: np.ndarray, *, anchor_obs: RobotObservation, current_obs: RobotObservation, active_arms: tuple[ArmSide, ...], config: SafetyConfig, test_scale_m: float = 0.01, test_rot_scale_deg: float | None = None, step_index: int = 0) -> DesiredArmTargets: ...

class BaseUncalibratedTestAdapter(ActionAdapter):
    semantics: ActionSemantics = "base_uncalibrated_test"
    def validate_action_schema(self, action_dim: int, *, active_arms: tuple[ArmSide, ...], config: SafetyConfig, test_scale_m: float = 0.01, test_rot_scale_deg: float | None = None) -> None:
        dim, sm = _as_strict_int(action_dim, "action_dim"), _as_finite_float(test_scale_m, "test_scale_m")
        if sm < 0.0 or sm > config.max_test_scale_m + 1e-12:
            raise ValueError(f"test_scale_m={sm} outside [0, {config.max_test_scale_m}].")
        _resolve_test_rot_scale_deg(test_rot_scale_deg, config)
        req = 3 if len(active_arms) == 1 else 14
        if dim < req:
            raise ValueError(f"base_uncalibrated_test requires D >= {req} for {active_arms}, got D={dim}.")
    def decode_step(self, raw_action: np.ndarray, *, anchor_obs: RobotObservation, current_obs: RobotObservation, active_arms: tuple[ArmSide, ...], config: SafetyConfig, test_scale_m: float = 0.01, test_rot_scale_deg: float | None = None, step_index: int = 0) -> DesiredArmTargets:
        _ = (current_obs, step_index)
        arr = _as_strict_float_array(raw_action, expected_ndim=1, name="raw_action")
        self.validate_action_schema(arr.shape[0], active_arms=active_arms, config=config, test_scale_m=test_scale_m, test_rot_scale_deg=test_rot_scale_deg)
        rdeg = _resolve_test_rot_scale_deg(test_rot_scale_deg, config)
        slices: dict[ArmSide, np.ndarray] = {active_arms[0]: arr} if len(active_arms) == 1 else {"left": arr[0:7], "right": arr[7:14]}
        out: DesiredArmTargets = {}
        for side in active_arms:
            v, (ap, aq), ag = slices[side], anchor_obs.get_arm_pose(side), anchor_obs.get_gripper_01(side)
            sp = np.tanh(v[0:3]); npn = float(np.linalg.norm(sp))
            tp = ap + (sp / npn if npn > 1.0 else sp) * float(test_scale_m)
            if v.shape[0] >= 6 and rdeg > 0.0:
                sr = np.tanh(v[3:6]); nr = float(np.linalg.norm(sr))
                tq = quat_mul_xyzw(rotvec_to_quat_xyzw((sr / nr if nr > 1.0 else sr) * math.radians(rdeg)), aq)
            else:
                tq = normalize_quat_xyzw(aq, name=f"anchor.{side}_quat")
            tg = max(0.0, min(1.0, ag + math.tanh(float(v[6])) * config.base_test_gripper_max_delta_01)) if (config.base_test_allow_gripper_motion and v.shape[0] >= 7) else float(ag)
            out[side] = (tp, tq, tg)
        return out

class DeltaEef7DAdapter(ActionAdapter):
    semantics: ActionSemantics = "delta_eef_7d"
    def __init__(self, *, frame: Literal["base", "eef"] = "base", gripper_range: Literal["01", "neg1_1"] = "01", invert_gripper: bool = False) -> None:
        if frame not in ("base", "eef") or gripper_range not in ("01", "neg1_1"):
            raise ValueError(f"Invalid DeltaEef7DAdapter params: frame={frame!r}, gripper_range={gripper_range!r}")
        self._frame, self._grange, self._invert = frame, gripper_range, _as_strict_bool(invert_gripper, "invert_gripper")
    def validate_action_schema(self, action_dim: int, *, active_arms: tuple[ArmSide, ...], config: SafetyConfig, **_: Any) -> None:
        if len(active_arms) != 1 or _as_strict_int(action_dim, "action_dim") != 7:
            raise ValueError(f"delta_eef_7d requires 1 active arm and D=7, got arms={active_arms}, D={action_dim}.")
    def decode_step(self, raw_action: np.ndarray, *, anchor_obs: RobotObservation, current_obs: RobotObservation, active_arms: tuple[ArmSide, ...], config: SafetyConfig, **_: Any) -> DesiredArmTargets:
        _ = anchor_obs
        arr = _as_strict_float_array(raw_action, expected_ndim=1, name="raw_action")
        self.validate_action_schema(arr.shape[0], active_arms=active_arms, config=config)
        side = active_arms[0]
        cp, cq = current_obs.get_arm_pose(side)
        dq = rotvec_to_quat_xyzw(arr[3:6])
        tp, tq = (cp + arr[0:3], quat_mul_xyzw(dq, cq)) if self._frame == "base" else (cp + (quat_xyzw_to_rotmat(cq) @ arr[0:3]), quat_mul_xyzw(cq, dq))
        g = float(arr[6]) if self._grange == "01" else 0.5 * (float(arr[6]) + 1.0)
        return {side: (tp, tq, 1.0 - g if self._invert else g)}

class CanonicalEStar20DAdapter(ActionAdapter):
    """20 维双臂规范指尖系 ``E*`` 适配器（chunk-anchored ``ΔT(t0 -> t0+k+1)`` + 耦合指尖缩步）。"""
    semantics: ActionSemantics = "canonical_e_star_20d"
    def __init__(self, *, T_left_robot_from_e_star: np.ndarray | None = None, T_right_robot_from_e_star: np.ndarray | None = None, couple_step_limits: bool = True) -> None:
        self._couple = _as_strict_bool(couple_step_limits, "couple_step_limits")
        self._T_re: dict[ArmSide, np.ndarray] = {}
        self._T_er: dict[ArmSide, np.ndarray] = {}
        for side, mat in (("left", T_left_robot_from_e_star), ("right", T_right_robot_from_e_star)):
            if mat is not None:
                T = _validate_se3_matrix(mat, f"T_{side}_robot_from_e_star")
                self._T_re[side], self._T_er[side] = T, _invert_se3(T)  # type: ignore[index]
    def get_T_robot_from_e_star(self, side: ArmSide) -> np.ndarray:
        if side not in self._T_re:
            raise NotImplementedError(f"canonical_e_star_20d has no calibrated T_robot_from_e_star for {side!r} arm.")
        return self._T_re[side].copy()
    def compute_fingertip_pos(self, side: ArmSide, wrist_pos: np.ndarray, wrist_quat_xyzw: np.ndarray) -> np.ndarray:
        return (_pose_to_se3(wrist_pos, wrist_quat_xyzw) @ self.get_T_robot_from_e_star(side))[:3, 3].copy()
    def validate_action_schema(self, action_dim: int, *, active_arms: tuple[ArmSide, ...], config: SafetyConfig, **_: Any) -> None:
        if _as_strict_int(action_dim, "action_dim") != 20:
            raise ValueError(f"canonical_e_star_20d requires D=20, got D={action_dim}.")
        for side in active_arms:
            self.get_T_robot_from_e_star(side)
    def decode_step_with_diagnostics(
        self, raw_action: np.ndarray, *, anchor_obs: RobotObservation, current_obs: RobotObservation,
        active_arms: tuple[ArmSide, ...], config: SafetyConfig,
        prev_cmd_poses: Mapping[ArmSide, tuple[np.ndarray, np.ndarray]] | None = None, **_: Any,
    ) -> tuple[DesiredArmTargets, dict[ArmSide, _CoupledStepDiagnostic]]:
        arr = _as_strict_float_array(raw_action, expected_ndim=1, name="raw_action")
        self.validate_action_schema(arr.shape[0], active_arms=active_arms, config=config)
        ws_min, ws_max = np.asarray(config.ws_min_m), np.asarray(config.ws_max_m)
        eff_step, eff_rot = min(config.max_step_m, FACTORY_EEF_MAX_STEP_M - 1e-9) * (1.0 - 1e-6), config.max_rot_deg * (1.0 - 1e-6)
        out: DesiredArmTargets = {}
        diags: dict[ArmSide, _CoupledStepDiagnostic] = {}
        for side in active_arms:
            T_re, T_er, i0 = self.get_T_robot_from_e_star(side), self._T_er[side], (0 if side == "left" else 10)
            dT = np.eye(4); dT[:3, :3], dT[:3, 3] = rot6d_col_major_to_rotmat(arr[i0 + 3 : i0 + 9]), arr[i0 : i0 + 3]
            ap, aq = anchor_obs.get_arm_pose(side)
            T_goal = _pose_to_se3(ap, aq) @ T_re @ dT
            Tw_raw = T_goal @ T_er
            raw_wp, raw_wq = Tw_raw[:3, 3].copy(), rotmat_to_quat_xyzw(Tw_raw[:3, :3])
            cp, cq = current_obs.get_arm_pose(side)
            pe = None if prev_cmd_poses is None else prev_cmd_poses.get(side)
            pp, pq = (None, None) if pe is None else (_as_finite_vec(pe[0], 3, "prev_p"), normalize_quat_xyzw(pe[1], name="prev_q"))
            def _solve(T_base: np.ndarray) -> tuple[np.ndarray, np.ndarray, float] | None:
                Trem = _invert_se3(T_base) @ T_goal
                rdp, rrv = Trem[:3, 3], _rotmat_to_rotvec(Trem[:3, :3])
                def _eval(s: float) -> tuple[np.ndarray, np.ndarray]:
                    dTs = np.eye(4); dTs[:3, :3], dTs[:3, 3] = quat_xyzw_to_rotmat(rotvec_to_quat_xyzw(rrv * s)), rdp * s
                    Tw = T_base @ dTs @ T_er
                    return Tw[:3, 3].copy(), rotmat_to_quat_xyzw(Tw[:3, :3])
                if not self._couple:
                    return (*_eval(1.0), 1.0)
                rdeg = math.degrees(float(np.linalg.norm(rrv)))
                s_hi = 1.0 if rdeg <= eff_rot else min(1.0, (eff_rot * 2.0) / rdeg)
                def _ok(s: float) -> bool:
                    ps, qs = _eval(s)
                    return (
                        float(np.linalg.norm(ps - cp)) <= eff_step and quat_geodesic_angle_deg(cq, qs) <= eff_rot
                        and (pp is None or float(np.linalg.norm(ps - pp)) <= eff_step)
                        and (pq is None or quat_geodesic_angle_deg(pq, qs) <= eff_rot)
                        and not (np.any(ps < ws_min) or np.any(ps > ws_max))
                    )
                def _bisect(lo: float, hi: float) -> tuple[np.ndarray, np.ndarray, float]:
                    for _ in range(44):
                        m = 0.5 * (lo + hi)
                        lo, hi = (m, hi) if _ok(m) else (lo, m)
                    return (*_eval(lo), lo)
                if _ok(s_hi):
                    return (*_eval(s_hi), s_hi)
                if _ok(0.0):
                    return _bisect(0.0, s_hi)
                grid = np.linspace(0.0, s_hi, 65)
                feas = [k for k, sv in enumerate(grid) if _ok(float(sv))]
                return None if not feas else _bisect(float(grid[feas[-1]]), float(grid[min(feas[-1] + 1, len(grid) - 1)]))
            solved = (None if (pp is None or pq is None) else _solve(_pose_to_se3(pp, pq) @ T_re)) or _solve(_pose_to_se3(cp, cq) @ T_re)
            if solved is None:
                raise ValueError(f"canonical_e_star_20d could not find feasible coupled step for {side!r} arm.")
            tp, tq, su = solved
            out[side] = (tp, tq, float(arr[i0 + 9]))
            diags[side] = _CoupledStepDiagnostic(raw_wp, raw_wq, float(su), bool(self._couple and su < 1.0 - 1e-9))
        return out, diags
    def decode_step(self, raw_action: np.ndarray, **kwargs: Any) -> DesiredArmTargets:
        return self.decode_step_with_diagnostics(raw_action, **kwargs)[0]

def create_default_adapters() -> dict[ActionSemantics, ActionAdapter]:
    return {"base_uncalibrated_test": BaseUncalibratedTestAdapter(), "delta_eef_7d": DeltaEef7DAdapter(), "canonical_e_star_20d": CanonicalEStar20DAdapter()}

def format_step_confirm_prompt(step_result: SafeStepResult, active_arms: tuple[ArmSide, ...]) -> str:
    lines = [f"=== [STEP_CONFIRM] step={step_result.step_index} | clamped={step_result.clamped} ==="]
    for side in VALID_ARM_SIDES:
        arm = step_result.left if side == "left" else step_result.right
        if arm is None:
            continue
        tag = f"{side:5s}" if side in active_arms else f"{side:5s} LOCKED"
        lines.append(
            f"  [{tag}] raw={float(np.linalg.norm(arm.raw_delta_pos))*1000:.1f}mm/{arm.raw_rot_deg:.2f}deg -> "
            f"clamped={float(np.linalg.norm(arm.clamped_delta_pos))*1000:.1f}mm/{arm.clamped_rot_deg:.2f}deg | "
            f"pos={np.round(arm.target_pos, 4).tolist()} grip={arm.target_gripper_01:.3f} ({arm.target_gripper_deg:.1f}deg)"
        )
    return "\n".join(lines)

def _apply_coupled_diagnostics(res: SafeStepResult, obs: RobotObservation, diags: Mapping[ArmSide, _CoupledStepDiagnostic] | None, cfg: SafetyConfig) -> SafeStepResult:
    if not diags or not res.accepted or res.left is None or res.right is None:
        return res
    ws_min, ws_max = np.asarray(cfg.ws_min_m), np.asarray(cfg.ws_max_m)
    def _enr(arm: ArmCommandTarget) -> ArmCommandTarget:
        d = diags.get(arm.side)
        if d is None or not d.coupled_clamped:
            return arm
        op, oq = obs.get_arm_pose(arm.side)
        rdp, rdr = d.raw_target_pos - op, quat_geodesic_angle_deg(oq, d.raw_target_quat_xyzw)
        pc = arm.pos_step_clamped or float(np.linalg.norm(rdp)) > float(np.linalg.norm(arm.clamped_delta_pos)) + 1e-12
        rc = arm.rot_step_clamped or rdr > arm.clamped_rot_deg + 1e-9
        wc = arm.ws_clamped or bool(np.any(d.raw_target_pos < ws_min - 1e-12) or np.any(d.raw_target_pos > ws_max + 1e-12))
        return replace(arm, raw_delta_pos=rdp, raw_rot_deg=rdr, pos_step_clamped=pc or not (rc or wc), rot_step_clamped=rc, ws_clamped=wc)
    le, re_ = _enr(res.left), _enr(res.right)
    return replace(res, left=le, right=re_, clamped=le.clamped or re_.clamped)

# ---------------------------------------------------------------------------
# 共享契约 C1 主执行器：SafeMotionExecutor
# ---------------------------------------------------------------------------

class SafeMotionExecutor:
    """AutoLife 310 三级门禁安全执行器（共享契约 C1 主类）。"""
    def __init__(
        self, config: SafetyConfig, backend: RobotBackend | None = None, *,
        adapters: Mapping[ActionSemantics, ActionAdapter] | None = None,
        gripper_mapper: GripperMapper | None = None, confirm_fn: Callable[[str], bool] | None = None,
        monotonic_ns_fn: Callable[[], int] | None = None, wall_ns_fn: Callable[[], int] | None = None,
        sleep_fn: Callable[[float], None] | None = None,
    ) -> None:
        if not isinstance(config, SafetyConfig):
            raise TypeError(f"config must be SafetyConfig, got {type(config).__name__}")
        if isinstance(backend, Ros2RobotBackend):
            if config.mode == ExecutionMode.DRY_RUN and not backend.is_read_only:
                raise ValueError("DRY_RUN forbids writable Ros2RobotBackend.")
            if monotonic_ns_fn or wall_ns_fn or sleep_fn:
                raise ValueError("Custom clock/sleep overrides forbidden with Ros2RobotBackend.")
        bgm = None if backend is None else getattr(backend, "gripper_mapper", None)
        if bgm is not None and gripper_mapper is not None and gripper_mapper.knots != bgm.knots:
            raise ValueError("GripperMapper knots mismatch between executor and backend.")
        gm = bgm if bgm is not None else (gripper_mapper or DEFAULT_GRIPPER_MAPPER)
        adps = create_default_adapters()
        for sem, adp in (adapters or {}).items():
            self._validate_adapter(sem, adp); adps[sem] = adp
        self._config, self._confirm_fn, self._gripper_mapper, self._adapters = config, confirm_fn, gm, adps
        self._mono_fn, self._wall_fn, self._sleep_fn = monotonic_ns_fn or time.monotonic_ns, wall_ns_fn or time.time_ns, sleep_fn or time.sleep
        self._txn_lock, self._next_step_ns, self._last_pub_ns, self._closed = threading.RLock(), None, None, False
        if backend is None:
            self._backend: RobotBackend = MockRobotBackend(read_only=(config.mode == ExecutionMode.DRY_RUN), gripper_mapper=gm, wall_ns_fn=self._wall_fn, monotonic_ns_fn=self._mono_fn)
            self._owns_backend = True
        else:
            self._backend, self._owns_backend = backend, False
        self._guard = SafetyGuard(config, gripper_mapper=gm, monotonic_ns_fn=self._mono_fn, wall_ns_fn=self._wall_fn)
        self._guard_view, self._backend_view = ReadOnlyGuardView(self._guard), ReadOnlyBackendView(self._backend)
    @staticmethod
    def _validate_adapter(sem: Any, adp: Any) -> None:
        if sem not in VALID_ACTION_SEMANTICS or not isinstance(adp, ActionAdapter) or getattr(adp, "semantics", None) != sem:
            raise ValueError(f"Invalid adapter {adp!r} for semantics {sem!r}.")
    @classmethod
    def from_mock(cls, config: SafetyConfig | None = None, *, initial_obs: RobotObservation | None = None, tracking_alpha: float = 1.0, gripper_mapper: GripperMapper | None = None, confirm_fn: Callable[[str], bool] | None = None, adapters: Mapping[ActionSemantics, ActionAdapter] | None = None) -> SafeMotionExecutor:
        cfg, gm = config or SafetyConfig(), gripper_mapper or DEFAULT_GRIPPER_MAPPER
        b = MockRobotBackend(initial_obs=initial_obs, read_only=(cfg.mode == ExecutionMode.DRY_RUN), tracking_alpha=tracking_alpha, gripper_mapper=gm)
        ex = cls(cfg, backend=b, adapters=adapters, gripper_mapper=gm, confirm_fn=confirm_fn)
        ex._owns_backend = True
        return ex
    @classmethod
    def from_ros2(cls, config: SafetyConfig, *, node_id: str | None = None, gripper_mapper: GripperMapper | None = None, confirm_fn: Callable[[str], bool] | None = None, adapters: Mapping[ActionSemantics, ActionAdapter] | None = None) -> SafeMotionExecutor:
        allow_pub, gm = config.mode != ExecutionMode.DRY_RUN, gripper_mapper or DEFAULT_GRIPPER_MAPPER
        b = Ros2RobotBackend(node_id=node_id, allow_publish=allow_pub, gripper_mapper=gm, max_sync_skew_s=config.max_sync_skew_s, obs_max_age_s=config.obs_max_age_s, require_source_timestamps=allow_pub)
        try:
            b.connect()
            ex = cls(config, backend=b, adapters=adapters, gripper_mapper=gm, confirm_fn=confirm_fn)
            ex._owns_backend = True
            return ex
        except BaseException:
            b.close(); raise
    config = property(lambda self: self._config)
    guard = property(lambda self: self._guard_view)
    backend = property(lambda self: self._backend_view)
    is_estopped = property(lambda self: self._guard.is_estopped)
    estop_reason = property(lambda self: self._guard.estop_reason)
    def trigger_estop(self, reason: str) -> None:
        self._guard.trigger_estop(reason)
    def request_estop_from_signal(self, reason: str) -> None:
        self._guard.request_estop_from_signal(reason)
    def reset_estop(self, *, operator_ack: str, reason: str = "") -> None:
        self._guard.reset_estop(operator_ack=operator_ack, reason=reason)
        self._next_step_ns = None
        if isinstance(self._backend, Ros2RobotBackend):
            self._backend.reset_buffers()
    def register_adapter(self, semantics: ActionSemantics, adapter: ActionAdapter) -> None:
        self._validate_adapter(semantics, adapter); self._adapters[semantics] = adapter
    def close(self) -> None:
        if self._closed:
            return
        self._closed = True; self._guard.close()
        if self._owns_backend:
            self._backend.close()
    def __enter__(self) -> SafeMotionExecutor:
        return self
    def __exit__(self, *_: Any) -> None:
        self.close()
    def _read_live_obs(self, timeout_s: float = 1.0, *, min_recv_mono_ns: int | None = None, min_source_ts_s: float | None = None, check_stall: bool = False) -> RobotObservation:
        try:
            raw = self._backend.read_observation(timeout_s=timeout_s, min_recv_mono_ns=min_recv_mono_ns, min_source_ts_s=min_source_ts_s) if isinstance(self._backend, Ros2RobotBackend) else self._backend.read_observation(timeout_s=timeout_s)
        except Exception as exc:
            self._guard.record_live_read_failure(str(exc))
            raise ObservationReadError(f"Failed to read observation: {exc}", kind="read_error") from exc
        obs = self._guard.validate_observation(raw, check_freshness=True, track_live_staleness=True)
        if self._config.mode != ExecutionMode.DRY_RUN and not self._guard.is_estopped:
            if self._config.enable_runtime_kinematic_fuses:
                for side in self._config.active_arms:
                    if obs.get_arm_joints_deg(side) is None:
                        self._guard.record_live_read_failure(f"Missing 7-DOF joints for {side!r}")
                        raise ObservationReadError(f"Missing 7-DOF joints for active {side!r} arm.", kind="missing_joints")
            self._guard.lock_inactive_anchors(obs, force=False)
            for err in (self._guard.check_inactive_drift(obs), self._guard.check_runtime_kinematic_fuses(obs, check_tracking_stall=check_stall)):
                if err is not None:
                    raise RuntimeError(f"E-Stop latched: {err}")
        return obs
    def read_observation(self, timeout_s: float = 1.0) -> RobotObservation:
        return self._read_live_obs(timeout_s=timeout_s, check_stall=False).copy()
    def _default_cli_confirm(self, prompt: str) -> bool:
        print(prompt, flush=True)
        try:
            ans = input("Execute step? [Enter/y=yes, n=abort, q/e=E-STOP]: ").strip().lower()
        except (KeyboardInterrupt, EOFError):
            self._guard.trigger_estop("Operator interrupted STEP_CONFIRM"); return False
        if ans in ("q", "quit", "e", "estop"):
            self._guard.trigger_estop(f"Operator E-Stop ({ans!r})"); return False
        return ans in ("", "y", "yes")
    def _sleep_until(self, duration_s: float, epoch: int) -> bool:
        if duration_s <= 0.0:
            return not self._guard.is_estopped and self._guard.epoch == epoch
        tgt = int(self._mono_fn()) + int(round(duration_s * 1e9))
        while True:
            if self._guard.is_estopped or self._guard.epoch != epoch or self._closed:
                return False
            if self._config.mode == ExecutionMode.CLOSED_LOOP_SAFE and not self._guard.check_watchdog():
                return False
            rem = (tgt - int(self._mono_fn())) / 1e9
            if rem <= 0.0:
                return True
            self._sleep_fn(min(rem, 0.02))
    def _build_targets(
        self, obs: RobotObservation, *, target_poses: Any, delta_poses: Any, target_grippers_01: Any,
        raw_action: Any, action_semantics: Any, anchor_obs: Any, test_scale_m: float, test_rot_scale_deg: float | None, step_index: int
    ) -> tuple[dict[ArmSide, tuple[np.ndarray, np.ndarray, float | None]], Any, Any, Any]:
        if sum(x is not None for x in (target_poses, delta_poses, raw_action)) != 1:
            raise ValueError("Specify exactly one of target_poses, delta_poses, or raw_action.")
        if target_poses is not None or delta_poses is not None:
            src = target_poses if target_poses is not None else delta_poses
            desired: dict[ArmSide, tuple[np.ndarray, np.ndarray, float | None]] = {}
            for s in self._config.active_arms:
                if s not in src:
                    raise ValueError(f"Missing pose for active {s!r} arm.")
                v0, v1, g = src[s][0], src[s][1], (None if target_grippers_01 is None else target_grippers_01.get(s))
                if target_poses is not None:
                    desired[s] = (np.asarray(v0, dtype=np.float64), np.asarray(v1, dtype=np.float64), g)
                else:
                    cp, cq = obs.get_arm_pose(s)
                    desired[s] = (cp + _as_finite_vec(v0, 3, "delta_pos"), quat_mul_xyzw(v1, cq), g)
            return desired, None, None, None
        if action_semantics not in self._adapters:
            raise ValueError(f"Unsupported action_semantics: {action_semantics!r}")
        adp = self._adapters[action_semantics]
        anc_ro, cur_ro = (obs if anchor_obs is None else anchor_obs).copy(read_only=True), obs.copy(read_only=True)
        diags = bubbles = sess_anc = None
        if isinstance(adp, CanonicalEStar20DAdapter):
            raw_des, diags = adp.decode_step_with_diagnostics(raw_action, anchor_obs=anc_ro, current_obs=cur_ro, active_arms=self._config.active_arms, config=self._config, prev_cmd_poses=self._guard.get_last_cmd_poses())
        else:
            raw_des = adp.decode_step(raw_action, anchor_obs=anc_ro, current_obs=cur_ro, active_arms=self._config.active_arms, config=self._config, test_scale_m=test_scale_m, test_rot_scale_deg=test_rot_scale_deg, step_index=step_index)
        if action_semantics == "base_uncalibrated_test":
            sess_anc = self._guard.get_session_base_anchors(obs if self._config.mode != ExecutionMode.DRY_RUN else anc_ro)
            dg = self._config.base_test_gripper_max_delta_01
            bubbles = {
                s: ArmBubbleConstraint(sp, sq, min(self._config.base_test_session_max_drift_m, max(test_scale_m, 1e-6)), float(self._config.base_test_session_max_rot_deg), (max(0.0, sg - dg), min(1.0, sg + dg)) if self._config.base_test_allow_gripper_motion else (sg, sg))
                for s, (sp, sq, sg) in sess_anc.items()
            }
        return {s: (p, q, g) for s, (p, q, g) in raw_des.items()}, diags, bubbles, sess_anc
    def validate_and_step(
        self, current_obs: RobotObservation, *, target_poses: Mapping[ArmSide, tuple[np.ndarray, np.ndarray]] | None = None,
        delta_poses: Mapping[ArmSide, tuple[np.ndarray, np.ndarray]] | None = None, target_grippers_01: Mapping[ArmSide, float] | None = None,
        raw_action: np.ndarray | None = None, action_semantics: ActionSemantics | None = None, anchor_obs: RobotObservation | None = None,
        test_scale_m: float = 0.01, test_rot_scale_deg: float | None = None, step_index: int = 0,
        confirm_fn: Callable[[str], bool] | None = None, obs_timeout_s: float = 1.0,
    ) -> SafeStepResult:
        entry_epoch = self._guard.epoch
        with self._txn_lock:
            return self._step_locked(current_obs, entry_epoch, target_poses, delta_poses, target_grippers_01, raw_action, action_semantics, anchor_obs, test_scale_m, test_rot_scale_deg, step_index, confirm_fn, obs_timeout_s, True)
    def _step_locked(
        self, current_obs: RobotObservation, entry_epoch: int, target_poses: Any, delta_poses: Any, target_grippers_01: Any,
        raw_action: Any, action_semantics: Any, anchor_obs: Any, test_scale_m: float, test_rot_scale_deg: float | None,
        step_index: int, confirm_fn: Any, obs_timeout_s: float, arm_wd: bool,
    ) -> SafeStepResult:
        cfg = self._config
        rej = lambda msg, estop=False, retry=False: SafeStepResult(
            False, False, cfg.mode, int(step_index), False, estop or self._guard.is_estopped, msg, None, None, None, None, int(self._mono_fn()), retryable=retry
        )
        if self._closed or self._guard.is_estopped or self._guard.epoch != entry_epoch:
            return rej(f"E-Stop latched: {self._guard.estop_reason}" if self._guard.is_estopped else "Executor closed or epoch changed.", self._guard.is_estopped)
        if cfg.mode == ExecutionMode.DRY_RUN:
            try:
                obs = self._guard.validate_observation(current_obs, check_freshness=True)
            except Exception as exc:
                return rej(f"Invalid observation: {exc}")
        else:
            if cfg.mode == ExecutionMode.CLOSED_LOOP_SAFE and arm_wd:
                if not self._guard.check_watchdog():
                    return rej(f"Watchdog E-Stop active: {self._guard.estop_reason}", True)
                if not self._guard.arm_watchdog(start_thread=True):
                    return rej(f"Watchdog E-Stop active: {self._guard.estop_reason}", True)
            try:
                obs = self._read_live_obs(timeout_s=obs_timeout_s, check_stall=(cfg.mode == ExecutionMode.CLOSED_LOOP_SAFE))
            except Exception as exc:
                return rej(str(exc), self._guard.is_estopped, not self._guard.is_estopped)
        if anchor_obs is not None:
            try:
                self._guard.validate_observation(anchor_obs, check_freshness=True, max_age_s_override=cfg.anchor_max_age_s)
            except Exception as exc:
                return rej(f"Invalid/expired anchor_obs: {exc}")
            # Enforce active-arm step-0 drift check against the EXACT observation used for command evaluation
            if step_index == 0 and cfg.mode != ExecutionMode.DRY_RUN:
                max_pos_drift = max(float(cfg.confirm_max_drift_m), float(cfg.max_step_m))
                max_rot_drift = max(float(cfg.confirm_max_rot_drift_deg), float(cfg.max_rot_deg))
                for s_arm in cfg.active_arms:
                    ap0, aq0 = anchor_obs.get_arm_pose(s_arm)
                    lp0, lq0 = obs.get_arm_pose(s_arm)
                    dp0 = float(np.linalg.norm(lp0 - ap0))
                    dr0 = quat_geodesic_angle_deg(aq0, lq0)
                    if dp0 > max_pos_drift + 1e-12 or dr0 > max_rot_drift + 1e-9:
                        return rej(
                            f"Active {s_arm!r} arm drifted from anchor_obs before step 0 "
                            f"(dp={dp0*1000:.1f}mm>{max_pos_drift*1000:.1f}mm or dr={dr0:.2f}deg>{max_rot_drift:.2f}deg)",
                            False,
                            True,
                        )
        tip_transforms: dict[ArmSide, np.ndarray] | None = None
        canon_adp = self._adapters.get("canonical_e_star_20d")
        if isinstance(canon_adp, CanonicalEStar20DAdapter):
            tmp_tips: dict[ArmSide, np.ndarray] = {}
            for s_side in VALID_ARM_SIDES:
                try:
                    tmp_tips[s_side] = canon_adp.get_T_robot_from_e_star(s_side)
                except NotImplementedError:
                    pass
            if tmp_tips:
                tip_transforms = tmp_tips
        def _eval(ref_obs: RobotObservation) -> tuple[SafeStepResult, Any]:
            des, diags, bub, sanc = self._build_targets(
                ref_obs, target_poses=target_poses, delta_poses=delta_poses, target_grippers_01=target_grippers_01,
                raw_action=raw_action, action_semantics=action_semantics, anchor_obs=anchor_obs,
                test_scale_m=test_scale_m, test_rot_scale_deg=test_rot_scale_deg, step_index=step_index,
            )
            r = self._guard.evaluate_step(ref_obs, des, step_index=step_index, check_freshness=False, check_watchdog=(cfg.mode == ExecutionMode.CLOSED_LOOP_SAFE), expected_epoch=entry_epoch, bubble_constraints=bub, tip_transforms=tip_transforms)
            return _apply_coupled_diagnostics(r, ref_obs, diags, cfg), sanc
        try:
            eval_res, sess_anc = _eval(obs)
        except Exception as exc:
            return rej(str(exc))
        if cfg.mode == ExecutionMode.DRY_RUN:
            if eval_res.accepted:
                self._guard.commit_step(eval_res, expected_epoch=entry_epoch, session_anchors=sess_anc)
            return eval_res
        if not eval_res.accepted:
            return eval_res
        if cfg.mode == ExecutionMode.STEP_CONFIRM:
            prompt, cb = format_step_confirm_prompt(eval_res, cfg.active_arms), confirm_fn or self._confirm_fn
            if cb is not None:
                try:
                    approved = cb(prompt)
                except BaseException as exc:
                    self._guard.trigger_estop(f"confirm_fn failed: {exc}"); return rej(f"confirm_fn failed: {exc}", True)
                if type(approved) is not bool:
                    self._guard.trigger_estop("confirm_fn must return bool"); return rej("confirm_fn returned non-bool.", True)
            else:
                approved = self._default_cli_confirm(prompt)
            if not approved:
                return rej(f"E-Stop latched: {self._guard.estop_reason}" if self._guard.is_estopped else "Operator declined step.", self._guard.is_estopped)
            c_mono = int(self._mono_fn())
            min_src_ts: float | None = None
            if isinstance(self._backend, Ros2RobotBackend):
                src_cands = [v for v in (obs.source_eef_ts_s, obs.source_joints_ts_s) if v is not None]
                src_at_c = self._backend.source_time_for_mono_ns(c_mono)
                if src_at_c is not None:
                    src_cands.append(src_at_c)
                if src_cands:
                    min_src_ts = max(src_cands)
            try:
                obs_after = self._read_live_obs(timeout_s=obs_timeout_s, min_recv_mono_ns=c_mono, min_source_ts_s=min_src_ts)
            except Exception as exc:
                return rej(f"Post-confirm read failed: {exc}", self._guard.is_estopped, True)
            for s in VALID_ARM_SIDES:
                p0, q0 = obs.get_arm_pose(s); p1, q1 = obs_after.get_arm_pose(s)
                if float(np.linalg.norm(p1 - p0)) > float(cfg.confirm_max_drift_m) + 1e-12 or quat_geodesic_angle_deg(q0, q1) > float(cfg.confirm_max_rot_drift_deg) + 1e-9 or abs(obs_after.get_gripper_01(s) - obs.get_gripper_01(s)) > 0.05 + 1e-9:
                    return rej(f"Robot {s} arm/gripper drifted during STEP_CONFIRM.", False, True)
            obs = obs_after
            if anchor_obs is not None:
                try:
                    self._guard.validate_observation(anchor_obs, check_freshness=True, max_age_s_override=cfg.anchor_max_age_s)
                except Exception as exc:
                    return rej(f"Anchor expired during STEP_CONFIRM: {exc}", False, True)
            try:
                eval_res, sess_anc = _eval(obs)
            except Exception as exc:
                return rej(f"Post-confirm re-evaluation failed: {exc}")
            if not eval_res.accepted:
                return eval_res
        if self._last_pub_ns is not None:
            rem_s = (self._last_pub_ns + _MIN_HARD_PERIOD_NS - int(self._mono_fn())) / 1e9
            if rem_s > 0.0 and not self._sleep_until(rem_s, entry_epoch):
                return rej("Aborted enforcing 100Hz minimum interval.", self._guard.is_estopped)
        obs_dl = None if obs.recv_monotonic_ns is None else int(obs.recv_monotonic_ns) + int(round(cfg.obs_max_age_s * 1e9))
        if anchor_obs is not None and anchor_obs.recv_monotonic_ns is not None:
            anc_dl = int(anchor_obs.recv_monotonic_ns) + int(round(float(cfg.anchor_max_age_s) * 1e9))
            obs_dl = anc_dl if obs_dl is None else min(obs_dl, anc_dl)
        eef_pub = grip_pub = False
        try:
            with self._guard.publish_slot(entry_epoch, check_watchdog=(cfg.mode == ExecutionMode.CLOSED_LOOP_SAFE), obs_deadline_mono_ns=obs_dl):
                assert eval_res.eef_payload is not None
                self._backend.publish_eef_pose(eval_res.eef_payload); eef_pub = True
                self._last_pub_ns = int(self._mono_fn())
                if eval_res.gripper_payload is not None:
                    self._guard.assert_publish_allowed(entry_epoch, check_watchdog=(cfg.mode == ExecutionMode.CLOSED_LOOP_SAFE), obs_deadline_mono_ns=obs_dl)
                    self._backend.publish_gripper(eval_res.gripper_payload); grip_pub = True
                    self._last_pub_ns = int(self._mono_fn())
        except PublishAbortedError as exc:
            if eef_pub:
                self._guard.commit_step(eval_res, eef_only=True, session_anchors=sess_anc)
                if eval_res.gripper_payload is not None and not self._guard.is_estopped:
                    self._guard.trigger_estop(f"Partial publish aborted before gripper: {exc}")
                return replace(
                    eval_res, accepted=False, published=False, eef_published=True, gripper_published=False,
                    partial_publish=(eval_res.gripper_payload is not None), estop_triggered=self._guard.is_estopped,
                    rejection_reason=str(exc), ts_ns=int(self._mono_fn()),
                )
            return rej(str(exc), self._guard.is_estopped)
        except BaseException as exc:
            if eef_pub:
                self._guard.commit_step(eval_res, eef_only=True, session_anchors=sess_anc)
            self._guard.trigger_estop(f"Backend publish failure (eef={eef_pub}, grip={grip_pub}): {exc}")
            return replace(eval_res, accepted=False, published=False, eef_published=eef_pub, gripper_published=grip_pub, partial_publish=(eef_pub and not grip_pub and eval_res.gripper_payload is not None), estop_triggered=True, rejection_reason=f"Backend publish failure: {exc}", ts_ns=int(self._mono_fn()))
        self._guard.commit_step(eval_res, expected_epoch=entry_epoch, session_anchors=sess_anc)
        if cfg.mode == ExecutionMode.CLOSED_LOOP_SAFE:
            self._guard.pet_watchdog(expected_epoch=entry_epoch)
        return replace(eval_res, accepted=True, published=True, eef_published=eef_pub, gripper_published=grip_pub, ts_ns=int(self._mono_fn()))
    def execute_chunk(
        self, chunk_input: ActionChunkInput, k_exec: int = 10, hz: float = 10.0, *,
        confirm_fn: Callable[[str], bool] | None = None, pace_in_dry_run: bool = False, obs_timeout_s: float | None = None,
    ) -> ChunkExecutionReport:
        t0_ns, entry_epoch, cfg = int(self._mono_fn()), self._guard.epoch, self._config
        with self._txn_lock:
            def _rep(rl: list[SafeStepResult], req: int, ab: bool, reason: str | None, crej: bool = False, retry: bool = False) -> ChunkExecutionReport:
                return ChunkExecutionReport(
                    int(getattr(chunk_input, "frame_seq", 0)), cfg.mode, getattr(chunk_input, "action_semantics", "base_uncalibrated_test"),
                    req, sum(r.accepted for r in rl), sum(r.published for r in rl), sum(r.clamped and (r.accepted or r.eef_published) for r in rl),
                    sum(not r.accepted for r in rl) + (1 if crej and not rl else 0), ab, reason, self._guard.is_estopped, self._guard.estop_reason,
                    tuple(rl), max(0.0, (int(self._mono_fn()) - t0_ns) / 1e9), sum(r.eef_published for r in rl), sum(r.gripper_published for r in rl),
                    sum(r.partial_publish for r in rl), crej, retry,
                )
            if not isinstance(chunk_input, ActionChunkInput):
                raise TypeError(f"chunk_input must be ActionChunkInput, got {type(chunk_input).__name__}")
            k_req, hz_val = _as_strict_int(k_exec, "k_exec"), _as_finite_float(hz, "hz")
            if k_req < 1 or not (HARD_MIN_HZ <= hz_val <= HARD_MAX_HZ):
                raise ValueError(f"Invalid k_exec={k_req} or hz={hz_val} (allowed [{HARD_MIN_HZ}, {HARD_MAX_HZ}]).")
            read_to = min(1.0, cfg.obs_max_age_s) if obs_timeout_s is None else _as_finite_float(obs_timeout_s, "obs_timeout_s")
            if read_to <= 0.0:
                raise ValueError(f"obs_timeout_s must be > 0, got {read_to}")
            if self._guard.is_estopped or self._guard.epoch != entry_epoch:
                return _rep([], k_req, True, f"E-Stop latched: {self._guard.estop_reason}" if self._guard.is_estopped else "Epoch changed.", True)
            try:
                raw_chunk = _as_strict_float_array(chunk_input.raw_chunk, expected_ndim=2, name="raw_chunk")
                if raw_chunk.shape[0] < 1 or chunk_input.action_semantics not in self._adapters:
                    raise ValueError("Empty raw_chunk or unsupported action_semantics.")
                self._adapters[chunk_input.action_semantics].validate_action_schema(raw_chunk.shape[1], active_arms=cfg.active_arms, config=cfg, test_scale_m=chunk_input.test_scale_m, test_rot_scale_deg=chunk_input.test_rot_scale_deg)
            except Exception as exc:
                return _rep([], k_req, True, str(exc), True, False)
            req_steps = min(k_req, int(raw_chunk.shape[0]))
            try:
                anchor = self._guard.validate_observation(chunk_input.anchor_obs, check_freshness=True, max_age_s_override=cfg.anchor_max_age_s)
            except Exception as exc:
                return _rep([], req_steps, True, f"Invalid/stale anchor_obs: {exc}", True, True)
            period_s, period_ns = 1.0 / hz_val, int(round((1.0 / hz_val) * 1e9))
            if cfg.mode == ExecutionMode.CLOSED_LOOP_SAFE:
                if period_s >= cfg.command_timeout_s:
                    return _rep([], req_steps, True, f"Step period {period_s:.3f}s >= command_timeout_s={cfg.command_timeout_s:.3f}s", True)
                if not self._guard.arm_watchdog(start_thread=True):
                    return _rep([], req_steps, True, f"Watchdog E-Stop latched: {self._guard.estop_reason}", True)
            results, v_obs, aborted, reason = [], anchor.copy(), False, None
            for idx in range(req_steps):
                if self._guard.is_estopped or self._guard.epoch != entry_epoch:
                    aborted, reason = True, f"E-Stop latched: {self._guard.estop_reason}" if self._guard.is_estopped else "Epoch changed."; break
                if (cfg.mode == ExecutionMode.CLOSED_LOOP_SAFE or pace_in_dry_run) and self._next_step_ns is not None:
                    if not self._sleep_until((self._next_step_ns - int(self._mono_fn())) / 1e9, entry_epoch):
                        aborted, reason = True, self._guard.estop_reason or "Interrupted during pacing sleep."; break
                res = self._step_locked(v_obs, entry_epoch, None, None, None, raw_chunk[idx], chunk_input.action_semantics, anchor, chunk_input.test_scale_m, chunk_input.test_rot_scale_deg, idx, confirm_fn, read_to, False)
                results.append(res)
                if not res.accepted:
                    aborted, reason = True, res.rejection_reason; break
                if cfg.mode == ExecutionMode.DRY_RUN and res.left is not None and res.right is not None:
                    v_obs.left_pos, v_obs.left_quat_xyzw, v_obs.left_gripper_01 = res.left.target_pos.copy(), res.left.target_quat_xyzw.copy(), res.left.target_gripper_01
                    v_obs.right_pos, v_obs.right_quat_xyzw, v_obs.right_gripper_01 = res.right.target_pos.copy(), res.right.target_quat_xyzw.copy(), res.right.target_gripper_01
                    v_obs.ts_ns, v_obs.recv_monotonic_ns = int(self._wall_fn()), int(self._mono_fn())
                if cfg.mode == ExecutionMode.CLOSED_LOOP_SAFE or pace_in_dry_run:
                    self._next_step_ns = int(self._mono_fn()) + period_ns
                elif cfg.mode == ExecutionMode.STEP_CONFIRM and idx + 1 < req_steps and period_s > 0.0:
                    if not self._sleep_until(period_s, entry_epoch):
                        aborted, reason = True, self._guard.estop_reason or "Interrupted during STEP_CONFIRM settle sleep."; break
            return _rep(results, req_steps, aborted, reason)

__all__ = [
    "ActionAdapter", "ActionChunkInput", "ActionSemantics", "ArmBubbleConstraint", "ArmCommandTarget",
    "ArmSide", "BaseUncalibratedTestAdapter", "CanonicalEStar20DAdapter", "ChunkExecutionReport",
    "DEFAULT_NODE_ID", "DeltaEef7DAdapter", "DesiredArmTargets", "ESTOP_MANUAL_RESET_ACK", "ExecutionMode",
    "FACTORY_EEF_MAX_STEP_M", "FACTORY_EEF_WS_MAX_M", "FACTORY_EEF_WS_MIN_M", "HARD_MAX_HZ",
    "HARD_MAX_ROT_DEG", "HARD_MAX_TEST_SCALE_M", "HARD_MIN_HZ", "ObservationReadError",
    "PublishAbortedError", "REQUIRED_EEF_COMMAND_KEYS", "ReadOnlyGuardView", "RobotObservation",
    "SafeMotionExecutor", "SafeStepResult", "SafetyConfig", "SafetyGuard", "VALID_ACTION_SEMANTICS",
    "VALID_ARM_SIDES", "align_quat_hemisphere", "create_default_adapters", "format_step_confirm_prompt",
    "install_process_signal_handlers", "normalize_quat_xyzw", "quat_geodesic_angle_deg",
    "quat_geodesic_angle_rad", "quat_mul_xyzw", "quat_slerp_xyzw", "quat_xyzw_to_rotmat",
    "restore_process_signal_handlers", "rot6d_col_major_to_rotmat", "rotmat_to_quat_xyzw",
    "rotvec_to_quat_xyzw", "validate_eef_command_payload", "validate_gripper_command_payload",
]
