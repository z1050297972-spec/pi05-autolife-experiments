"""机载动作语义适配器（未标定微动 / 7D 末端增量 / 20D 规范指尖 ``E*`` 耦合二分缩步）与人工确认提示。"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, replace
import math
from typing import Any, Literal, Mapping, cast

import numpy as np

from embodiment_specs import (
    ArmSide, FACTORY_EEF_MAX_STEP_M, VALID_ARM_SIDES, autolife_dynamic_e_transform,
    get_autolife_T_robot_from_e_star, validate_gripper_ref,
)
from gripper_mapping import AutolifeGripperRangeMapper, UnifiedGripperMapper
from policy_contract import ARM_OFFSETS, EXPECTED_ACTION_SEMANTICS
from rigid_body import attach_distal_frame, detach_distal_frame
from se3_math import (
    as_finite_float,
    as_finite_int,
    as_finite_vec,
    as_real_numeric_array,
    as_strict_bool,
    invert_se3,
    make_se3,
    make_validated_se3,
    normalize_quat_xyzw,
    pose_to_se3,
    project_to_so3,
    quat_geodesic_angle_deg,
    quat_mul_xyzw,
    quat_xyzw_to_rotmat,
    rotmat_to_quat_xyzw,
    rotmat_to_rotvec,
    rotvec_to_quat_xyzw,
    validate_se3,
)

from robot_safety.payload_validators import resolve_autolife_gripper_mapper
from robot_safety.safety_types import (
    ActionSemantics,
    ArmCommandTarget,
    RobotObservation,
    SafeStepResult,
    SafetyConfig,
    rot6d_col_major_to_rotmat,
)

DesiredArmTargets = dict[ArmSide, tuple[np.ndarray, np.ndarray, float | None]]
_ARM_OFFSET_BY_SIDE: dict[ArmSide, int] = dict(zip(VALID_ARM_SIDES, ARM_OFFSETS))


def _resolve_test_rot_scale_deg(rot_deg: float | None, cfg: SafetyConfig) -> float:
    hi = float(cfg.max_test_rot_deg if cfg.max_test_rot_deg is not None else cfg.max_rot_deg)
    if rot_deg is None:
        return min(1.0, hi)
    r = as_finite_float(rot_deg, "test_rot_scale_deg")
    if r < 0.0 or r > hi + 1e-12:
        raise ValueError(f"test_rot_scale_deg={r} outside [0, {hi}].")
    return r


@dataclass(frozen=True)
class _CoupledStepDiagnostic:
    raw_target_pos: np.ndarray
    raw_target_quat_xyzw: np.ndarray
    coupled_scale: float
    coupled_clamped: bool
    gripper_step_clamped: bool = False


class ActionAdapter(ABC):
    semantics: ActionSemantics

    def validate_action_schema(
        self,
        action_dim: int,
        *,
        active_arms: tuple[ArmSide, ...],
        config: SafetyConfig,
        test_scale_m: float = 0.01,
        test_rot_scale_deg: float | None = None,
    ) -> None:
        _ = (action_dim, active_arms, config, test_scale_m, test_rot_scale_deg)

    @abstractmethod
    def decode_step(
        self,
        raw_action: np.ndarray,
        *,
        anchor_obs: RobotObservation,
        current_obs: RobotObservation,
        active_arms: tuple[ArmSide, ...],
        config: SafetyConfig,
        test_scale_m: float = 0.01,
        test_rot_scale_deg: float | None = None,
        step_index: int = 0,
    ) -> DesiredArmTargets: ...


class BaseUncalibratedTestAdapter(ActionAdapter):
    semantics: ActionSemantics = "base_uncalibrated_test"

    def validate_action_schema(
        self,
        action_dim: int,
        *,
        active_arms: tuple[ArmSide, ...],
        config: SafetyConfig,
        test_scale_m: float = 0.01,
        test_rot_scale_deg: float | None = None,
    ) -> None:
        dim = as_finite_int(action_dim, "action_dim")
        sm = as_finite_float(test_scale_m, "test_scale_m")
        if sm < 0.0 or sm > config.max_test_scale_m + 1e-12:
            raise ValueError(f"test_scale_m={sm} outside [0, {config.max_test_scale_m}].")
        _resolve_test_rot_scale_deg(test_rot_scale_deg, config)
        req = 3 if len(active_arms) == 1 else 14
        if dim < req:
            raise ValueError(
                f"base_uncalibrated_test requires D >= {req} for {active_arms}, got D={dim}."
            )

    def decode_step(
        self,
        raw_action: np.ndarray,
        *,
        anchor_obs: RobotObservation,
        current_obs: RobotObservation,
        active_arms: tuple[ArmSide, ...],
        config: SafetyConfig,
        test_scale_m: float = 0.01,
        test_rot_scale_deg: float | None = None,
        step_index: int = 0,
    ) -> DesiredArmTargets:
        _ = (current_obs, step_index)
        arr = as_real_numeric_array(raw_action, "raw_action", ndim=1, dtype=np.float64, copy=True)
        self.validate_action_schema(
            arr.shape[0],
            active_arms=active_arms,
            config=config,
            test_scale_m=test_scale_m,
            test_rot_scale_deg=test_rot_scale_deg,
        )
        rdeg = _resolve_test_rot_scale_deg(test_rot_scale_deg, config)
        slices: dict[ArmSide, np.ndarray] = (
            {active_arms[0]: arr}
            if len(active_arms) == 1
            else {"left": arr[0:7], "right": arr[7:14]}
        )
        out: DesiredArmTargets = {}
        for side in active_arms:
            v = slices[side]
            ap, aq = anchor_obs.get_arm_pose(side)
            ag = anchor_obs.get_gripper_01(side)
            sp = np.tanh(v[0:3])
            npn = float(np.linalg.norm(sp))
            tp = ap + (sp / npn if npn > 1.0 else sp) * float(test_scale_m)
            if v.shape[0] >= 6 and rdeg > 0.0:
                sr = np.tanh(v[3:6])
                nr = float(np.linalg.norm(sr))
                tq = quat_mul_xyzw(
                    rotvec_to_quat_xyzw((sr / nr if nr > 1.0 else sr) * math.radians(rdeg)),
                    aq,
                )
            else:
                tq = normalize_quat_xyzw(aq, name=f"anchor.{side}_quat")
            if config.base_test_allow_gripper_motion and v.shape[0] >= 7:
                tg = max(
                    0.0,
                    min(1.0, ag + math.tanh(float(v[6])) * config.base_test_gripper_max_delta_01),
                )
            else:
                tg = None
            out[side] = (tp, tq, tg)
        return out


class DeltaEef7DAdapter(ActionAdapter):
    semantics: ActionSemantics = "delta_eef_7d"

    def __init__(
        self,
        *,
        frame: Literal["base", "eef"] = "base",
        gripper_range: Literal["01", "neg1_1"] = "01",
        invert_gripper: bool = False,
    ) -> None:
        if frame not in ("base", "eef") or gripper_range not in ("01", "neg1_1"):
            raise ValueError(
                f"Invalid DeltaEef7DAdapter params: frame={frame!r}, gripper_range={gripper_range!r}"
            )
        self._frame = frame
        self._grange = gripper_range
        self._invert = as_strict_bool(invert_gripper, "invert_gripper")

    def validate_action_schema(
        self,
        action_dim: int,
        *,
        active_arms: tuple[ArmSide, ...],
        config: SafetyConfig,
        **_: Any,
    ) -> None:
        _ = config
        if len(active_arms) != 1 or as_finite_int(action_dim, "action_dim") != 7:
            raise ValueError(
                f"delta_eef_7d requires 1 active arm and D=7, got arms={active_arms}, D={action_dim}."
            )

    def decode_step(
        self,
        raw_action: np.ndarray,
        *,
        anchor_obs: RobotObservation,
        current_obs: RobotObservation,
        active_arms: tuple[ArmSide, ...],
        config: SafetyConfig,
        **_: Any,
    ) -> DesiredArmTargets:
        _ = anchor_obs
        arr = as_real_numeric_array(raw_action, "raw_action", ndim=1, dtype=np.float64, copy=True)
        self.validate_action_schema(arr.shape[0], active_arms=active_arms, config=config)
        side = active_arms[0]
        cp, cq = current_obs.get_arm_pose(side)
        dq = rotvec_to_quat_xyzw(arr[3:6])
        if self._frame == "base":
            tp, tq = cp + arr[0:3], quat_mul_xyzw(dq, cq)
        else:
            tp, tq = cp + (quat_xyzw_to_rotmat(cq) @ arr[0:3]), quat_mul_xyzw(cq, dq)
        g = float(arr[6]) if self._grange == "01" else 0.5 * (float(arr[6]) + 1.0)
        return {side: (tp, tq, 1.0 - g if self._invert else g)}


class CanonicalEStar20DAdapter(ActionAdapter):
    """20 维双臂规范指尖系 ``E*`` 适配器（chunk-anchored ``ΔT`` + 1:1 物理米制夹爪 + 耦合指尖二分缩步）。"""

    semantics: ActionSemantics = cast(ActionSemantics, EXPECTED_ACTION_SEMANTICS)

    def __init__(
        self,
        *,
        T_left_robot_from_e_star: np.ndarray | None = None,
        T_right_robot_from_e_star: np.ndarray | None = None,
        reference: str = "pad_bbox_center",
        couple_step_limits: bool = True,
        gripper_mapper: AutolifeGripperRangeMapper | UnifiedGripperMapper | None = None,
    ) -> None:
        self._couple = as_strict_bool(couple_step_limits, "couple_step_limits")
        self._reference = validate_gripper_ref(reference)
        self._gripper_mapper: AutolifeGripperRangeMapper = resolve_autolife_gripper_mapper(gripper_mapper)
        self._T_re: dict[ArmSide, np.ndarray] = {}
        for side, mat in (("left", T_left_robot_from_e_star), ("right", T_right_robot_from_e_star)):
            if mat is not None:
                T_valid = validate_se3(mat, atol=1e-4)
                try:
                    T_clean = validate_se3(T_valid)
                except ValueError:
                    T_clean = make_validated_se3(project_to_so3(T_valid[:3, :3]), T_valid[:3, 3])
                self._T_re[cast(ArmSide, side)] = T_clean

    @property
    def gripper_mapper(self) -> AutolifeGripperRangeMapper:
        return self._gripper_mapper

    def get_T_robot_from_e_star(self, side: ArmSide) -> np.ndarray:
        if side not in self._T_re:
            raise NotImplementedError(
                f"{EXPECTED_ACTION_SEMANTICS} has no calibrated T_robot_from_e_star for {side!r} arm."
            )
        return self._T_re[side].copy()

    def get_T_robot_from_pad_center(self, side: ArmSide) -> np.ndarray:
        """保留注册时的标定修正，消除策略参考点相对指垫中心的名义偏移。"""
        calibrated = self.get_T_robot_from_e_star(side)
        if self._reference == "pad_bbox_center":
            return calibrated
        nominal = get_autolife_T_robot_from_e_star(side, reference=self._reference)
        return attach_distal_frame(
            detach_distal_frame(calibrated, nominal), get_autolife_T_robot_from_e_star(side),
        )

    def compute_fingertip_pos(
        self,
        side: ArmSide,
        wrist_pos: np.ndarray,
        wrist_quat_xyzw: np.ndarray,
        *,
        opening_m: float | None = None,
    ) -> np.ndarray:
        tool = self.get_T_robot_from_e_star(side)
        return attach_distal_frame(
            pose_to_se3(wrist_pos, wrist_quat_xyzw),
            tool if opening_m is None else autolife_dynamic_e_transform(tool, opening_m),
        )[:3, 3].copy()

    def validate_action_schema(
        self,
        action_dim: int,
        *,
        active_arms: tuple[ArmSide, ...],
        config: SafetyConfig,
        **_: Any,
    ) -> None:
        _ = config
        if as_finite_int(action_dim, "action_dim") != 20:
            raise ValueError(f"{EXPECTED_ACTION_SEMANTICS} requires D=20, got D={action_dim}.")
        for side in active_arms:
            self.get_T_robot_from_e_star(side)

    def decode_step_with_diagnostics(
        self,
        raw_action: np.ndarray,
        *,
        anchor_obs: RobotObservation,
        current_obs: RobotObservation,
        active_arms: tuple[ArmSide, ...],
        config: SafetyConfig,
        prev_cmd_poses: Mapping[ArmSide, tuple[np.ndarray, np.ndarray]] | None = None,
        prev_cmd_grippers: Mapping[ArmSide, float] | None = None,
        adaptive_substeps: bool = False,
        hz: float | None = None,
        **_: Any,
    ) -> tuple[DesiredArmTargets, dict[ArmSide, _CoupledStepDiagnostic]]:
        arr = as_real_numeric_array(raw_action, "raw_action", ndim=1, dtype=np.float64, copy=True)
        self.validate_action_schema(arr.shape[0], active_arms=active_arms, config=config)
        ws_min, ws_max = np.asarray(config.ws_min_m), np.asarray(config.ws_max_m)
        # 留出 1e-6 边界余量，避免二分收敛点因浮点舍入在下层 SafetyGuard 被临界截断
        eff_step = min(config.max_step_m, FACTORY_EEF_MAX_STEP_M - 1e-9) * (1.0 - 1e-6)
        eff_rot = config.rotation_step_deg(hz) * (1.0 - 1e-6)
        out: DesiredArmTargets = {}
        diags: dict[ArmSide, _CoupledStepDiagnostic] = {}

        for side in active_arms:
            T_re = self.get_T_robot_from_e_star(side)
            i0 = _ARM_OFFSET_BY_SIDE[side]
            mapper = self._gripper_mapper
            target_g01 = mapper.opening_m_to_01(float(arr[i0 + 9]), clip=True)
            anchor_tool = current_tool = prev_tool = target_tool = T_re
            grip_clamped = False
            if config.dynamic_e:
                cg = current_obs.get_gripper_01(side)
                pg = None if prev_cmd_grippers is None else prev_cmd_grippers.get(side)
                gr = config.clamp_gripper_step(
                    mapper, cg, mapper.command_target_01(target_g01), prev_cmd_01=pg,
                    hz=hz, adaptive_substeps=adaptive_substeps,
                )
                target_g01, grip_clamped = gr.clamped_target_01, gr.step_clamped
                anchor_gap = mapper.gripper_01_to_opening_m(anchor_obs.get_gripper_01(side))
                anchor_tool = autolife_dynamic_e_transform(T_re, anchor_gap)
                current_tool = autolife_dynamic_e_transform(T_re, mapper.gripper_01_to_opening_m(cg))
                prev_tool = (current_tool if pg is None else
                             autolife_dynamic_e_transform(T_re, mapper.gripper_01_to_opening_m(pg)))
                target_tool = autolife_dynamic_e_transform(T_re, gr.target_opening_m)
            dT = make_validated_se3(
                rot6d_col_major_to_rotmat(arr[i0 + 3 : i0 + 9]),
                arr[i0 : i0 + 3],
            )
            ap, aq = anchor_obs.get_arm_pose(side)
            T_anchor_e = attach_distal_frame(pose_to_se3(ap, aq), anchor_tool)
            T_goal = T_anchor_e @ dT
            Tw_raw = detach_distal_frame(T_goal, target_tool)
            raw_wp = Tw_raw[:3, 3].copy()
            raw_wq = rotmat_to_quat_xyzw(Tw_raw[:3, :3])
            cp, cq = current_obs.get_arm_pose(side)
            pe = None if prev_cmd_poses is None else prev_cmd_poses.get(side)
            pp, pq = (
                (None, None)
                if pe is None
                else (as_finite_vec(pe[0], 3, "prev_p"), normalize_quat_xyzw(pe[1], name="prev_q"))
            )

            def _solve(T_base_e: np.ndarray) -> tuple[np.ndarray, np.ndarray, float] | None:
                Trem = invert_se3(T_base_e) @ T_goal
                rdp, rrv = Trem[:3, 3], rotmat_to_rotvec(Trem[:3, :3])

                def _eval(s: float) -> tuple[np.ndarray, np.ndarray]:
                    dTs = make_se3(quat_xyzw_to_rotmat(rotvec_to_quat_xyzw(rrv * s)), rdp * s)
                    Tw = detach_distal_frame(T_base_e @ dTs, target_tool)
                    return Tw[:3, 3].copy(), rotmat_to_quat_xyzw(Tw[:3, :3])

                if not self._couple:
                    return (*_eval(1.0), 1.0)
                rdeg = math.degrees(float(np.linalg.norm(rrv)))
                s_hi = 1.0 if rdeg <= eff_rot else min(1.0, (eff_rot * 2.0) / rdeg)

                def _ok(s: float) -> bool:
                    ps, qs = _eval(s)
                    return (
                        float(np.linalg.norm(ps - cp)) <= eff_step
                        and quat_geodesic_angle_deg(cq, qs) <= eff_rot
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
                if not feas:
                    return None
                return _bisect(
                    float(grid[feas[-1]]),
                    float(grid[min(feas[-1] + 1, len(grid) - 1)]),
                )

            solved = (
                None
                if (pp is None or pq is None)
                else _solve(attach_distal_frame(pose_to_se3(pp, pq), prev_tool))
            ) or _solve(attach_distal_frame(pose_to_se3(cp, cq), current_tool))
            if solved is None:
                raise ValueError(
                    f"{EXPECTED_ACTION_SEMANTICS} could not find feasible coupled step for {side!r} arm."
                )
            tp, tq, su = solved
            out[side] = (tp, tq, float(target_g01))
            diags[side] = _CoupledStepDiagnostic(
                raw_wp, raw_wq, float(su), bool(self._couple and su < 1.0 - 1e-9), grip_clamped,
            )
        return out, diags

    def decode_step(self, raw_action: np.ndarray, **kwargs: Any) -> DesiredArmTargets:
        return self.decode_step_with_diagnostics(raw_action, **kwargs)[0]


def create_default_adapters() -> dict[ActionSemantics, ActionAdapter]:
    return {
        "base_uncalibrated_test": BaseUncalibratedTestAdapter(),
        "delta_eef_7d": DeltaEef7DAdapter(),
        cast(ActionSemantics, EXPECTED_ACTION_SEMANTICS): CanonicalEStar20DAdapter(),
    }


def format_step_confirm_prompt(
    step_result: SafeStepResult,
    active_arms: tuple[ArmSide, ...],
) -> str:
    lines = [
        f"=== [STEP_CONFIRM] step={step_result.step_index} | clamped={step_result.clamped} ==="
    ]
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


def _apply_coupled_diagnostics(
    res: SafeStepResult,
    obs: RobotObservation,
    diags: Mapping[ArmSide, _CoupledStepDiagnostic] | None,
    cfg: SafetyConfig,
) -> SafeStepResult:
    if not diags or not res.accepted or res.left is None or res.right is None:
        return res
    ws_min, ws_max = np.asarray(cfg.ws_min_m), np.asarray(cfg.ws_max_m)

    def _enrich(arm: ArmCommandTarget) -> ArmCommandTarget:
        d = diags.get(arm.side)
        if d is None:
            return arm
        if d.gripper_step_clamped:
            arm = replace(arm, gripper_step_clamped=True)
        if not d.coupled_clamped:
            return arm
        op, oq = obs.get_arm_pose(arm.side)
        rdp = d.raw_target_pos - op
        rdr = quat_geodesic_angle_deg(oq, d.raw_target_quat_xyzw)
        pc = arm.pos_step_clamped or float(np.linalg.norm(rdp)) > float(np.linalg.norm(arm.clamped_delta_pos)) + 1e-12
        rc = arm.rot_step_clamped or rdr > arm.clamped_rot_deg + 1e-9
        wc = arm.ws_clamped or bool(
            np.any(d.raw_target_pos < ws_min - 1e-12) or np.any(d.raw_target_pos > ws_max + 1e-12)
        )
        return replace(
            arm,
            raw_delta_pos=rdp,
            raw_rot_deg=rdr,
            pos_step_clamped=pc or not (rc or wc),
            rot_step_clamped=rc,
            ws_clamped=wc,
        )

    le, re_ = _enrich(res.left), _enrich(res.right)
    return replace(res, left=le, right=re_, clamped=le.clamped or re_.clamped)


__all__ = [
    "ActionAdapter",
    "BaseUncalibratedTestAdapter",
    "CanonicalEStar20DAdapter",
    "DeltaEef7DAdapter",
    "DesiredArmTargets",
    "_CoupledStepDiagnostic",
    "_apply_coupled_diagnostics",
    "create_default_adapters",
    "format_step_confirm_prompt",
]
