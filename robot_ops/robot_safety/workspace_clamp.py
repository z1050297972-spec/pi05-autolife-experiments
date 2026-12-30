"""安全工作空间盒截断、单步球面交替凸投影、双重 SLERP 旋转限幅与指尖防碰净空检查。"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from typing import Mapping

import numpy as np

from embodiment_specs import (
    AUTOLIFE_GRIPPER_PEAK_REACH_GAP_M,
    AUTOLIFE_PAD_HALF_HEIGHT_M,
    AUTOLIFE_PAD_HALF_LENGTH_M,
    ArmSide, FACTORY_EEF_MAX_STEP_M, VALID_ARM_SIDES,
    autolife_dynamic_e_transform,
)
from gripper_mapping import AutolifeGripperRangeMapper, DEFAULT_AUTOLIFE_GRIPPER_MAPPER
from se3_math.quaternion import (
    normalize_quat_xyzw,
    quat_geodesic_angle_deg,
    quat_geodesic_angle_rad,
    quat_slerp_xyzw,
    quat_xyzw_to_rotmat,
)

from robot_safety.safety_types import (
    ArmBubbleConstraint,
    ArmCommandTarget,
    RobotObservation,
    SafetyConfig,
)


def project_ball(pt: np.ndarray, center: np.ndarray, radius: float) -> np.ndarray:
    """将三维点等比例投影至以 ``center`` 为球心、半径 ``radius`` 的闭球内。"""
    d = pt - center
    n = float(np.linalg.norm(d))
    return pt if (n <= radius or n == 0.0) else center + d * (radius / n)


def clamp_pos_constraints(
    des: np.ndarray,
    cur: np.ndarray,
    max_step: float,
    ws_min: np.ndarray,
    ws_max: np.ndarray,
    *,
    prev: np.ndarray | None = None,
    bubble: ArmBubbleConstraint | None = None,
) -> tuple[np.ndarray, bool, bool]:
    """在工作空间盒、当前/上一拍步长球与会话安全气泡交集内执行交替凸投影（POCS）。"""
    r = min(max_step, FACTORY_EEF_MAX_STEP_M - 1e-9)
    p = project_ball(des.copy(), cur, r)
    step_c = float(np.linalg.norm(p - des)) > 1e-12
    p_box = np.clip(p, ws_min, ws_max)
    ws_c = float(np.linalg.norm(p_box - p)) > 1e-12

    def _ok(pt: np.ndarray) -> bool:
        return (
            not (np.any(pt < ws_min - 1e-11) or np.any(pt > ws_max + 1e-11))
            and float(np.linalg.norm(pt - cur)) <= r + 1e-11
            and (prev is None or float(np.linalg.norm(pt - prev)) <= r + 1e-11)
            and (
                bubble is None
                or float(np.linalg.norm(pt - bubble.anchor_pos)) <= bubble.max_pos_radius_m + 1e-11
            )
        )

    if _ok(p_box):
        return p_box, step_c, ws_c
    proj = des.copy()
    for _ in range(64):
        proj = project_ball(proj, cur, r)
        if prev is not None:
            proj = project_ball(proj, prev, r)
        if bubble is not None:
            proj = project_ball(proj, bubble.anchor_pos, bubble.max_pos_radius_m)
        proj = np.clip(proj, ws_min, ws_max)
        if _ok(proj):
            return (
                proj,
                step_c or float(np.linalg.norm(proj - des)) > 1e-12,
                ws_c or bool(np.any(des < ws_min) or np.any(des > ws_max)),
            )
    raise ValueError("No feasible position inside workspace/step/prev_cmd/session-bubble intersection.")


def clamp_rot_constraints(
    des: np.ndarray,
    cur: np.ndarray,
    max_rot: float,
    *,
    prev: np.ndarray | None = None,
    bubble: ArmBubbleConstraint | None = None,
) -> tuple[np.ndarray, bool, float, float]:
    """在当前反馈、上一拍指令与会话气泡旋转上限交集内执行无奇异 SLERP 二分限幅。"""
    qc = normalize_quat_xyzw(cur, name="cur_quat")
    qd = normalize_quat_xyzw(des, name="des_quat")
    raw_deg = quat_geodesic_angle_deg(qc, qd)

    def _ok(q: np.ndarray) -> bool:
        return (
            quat_geodesic_angle_deg(qc, q) <= max_rot + 1e-9
            and (prev is None or quat_geodesic_angle_deg(prev, q) <= max_rot + 1e-9)
            and (
                bubble is None
                or quat_geodesic_angle_deg(bubble.anchor_quat_xyzw, q) <= bubble.max_rot_deg + 1e-9
            )
        )

    if _ok(qd):
        return qd, False, raw_deg, raw_deg
    q_cand = (
        quat_slerp_xyzw(qc, qd, max_rot / raw_deg)
        if (raw_deg > max_rot and raw_deg > 1e-12)
        else qd
    )
    if _ok(q_cand):
        return q_cand, True, raw_deg, quat_geodesic_angle_deg(qc, q_cand)
    base_q = next(
        (
            a
            for a in (prev, qc, None if bubble is None else bubble.anchor_quat_xyzw)
            if a is not None and _ok(a)
        ),
        None,
    )
    if base_q is None and prev is not None:
        mid = quat_slerp_xyzw(qc, prev, 0.5)
        base_q = mid if _ok(mid) else None
    if base_q is None:
        raise ValueError("No feasible orientation inside current/prev_cmd/session rotation limits.")
    lo, hi = 0.0, 1.0
    for _ in range(40):
        m = 0.5 * (lo + hi)
        if _ok(quat_slerp_xyzw(base_q, qd, m)):
            lo = m
        else:
            hi = m
    q_out = quat_slerp_xyzw(base_q, qd, lo)
    return q_out, True, raw_deg, quat_geodesic_angle_deg(qc, q_out)


def lowest_fingertip_z(tip_xyz: np.ndarray, wrist_rotation: np.ndarray) -> float:
    """指垫中心到远端外沿沿腕部 +X 约 12.5 mm，检查时取 13 mm 包络。"""
    return float(tip_xyz[2]) + min(0.0, AUTOLIFE_PAD_HALF_LENGTH_M * float(wrist_rotation[2, 0]))


@dataclass(frozen=True)
class _PadSweep:
    centers: np.ndarray
    axes: np.ndarray
    half_ranges: np.ndarray
    arc_margin: float

    def minimum(self, direction: np.ndarray) -> float:
        support = np.abs(direction @ self.axes) @ self.half_ranges
        return float(np.min(self.centers @ direction - support)) - self.arc_margin


def _pad_bounds(
    obs: RobotObservation, target: ArmCommandTarget, closed: np.ndarray, mapper: AutolifeGripperRangeMapper,
    previous: float | None, previous_pose: tuple[np.ndarray, np.ndarray] | None,
) -> _PadSweep:
    """两路伺服可先后到达，覆盖反馈、尚在跟踪的上拍指令和本拍目标。"""
    side = target.side
    grips = [obs.get_gripper_01(side)]
    if target.active:
        grips.append(target.target_gripper_01)
    if previous is not None:
        grips.append(previous)
    lo, hi = mapper.gripper_01_to_opening_m(min(grips)), mapper.gripper_01_to_opening_m(max(grips))
    gaps = [lo, hi]
    if lo < AUTOLIFE_GRIPPER_PEAK_REACH_GAP_M < hi:
        gaps.append(AUTOLIFE_GRIPPER_PEAK_REACH_GAP_M)
    offsets = np.stack([autolife_dynamic_e_transform(closed, g)[:3, 3] for g in gaps])
    xs = offsets @ closed[:3, 0]
    middle = .5 * (offsets[xs.argmin()] + offsets[xs.argmax()])
    half_ranges = np.array([np.ptp(xs) / 2 + AUTOLIFE_PAD_HALF_LENGTH_M, hi / 2, AUTOLIFE_PAD_HALF_HEIGHT_M])
    poses = [obs.get_arm_pose(side), (target.target_pos, target.target_quat_xyzw)]
    if previous_pose is not None:
        poses.append(previous_pose)
    positions, quats = zip(*poses)
    rotations = np.stack([quat_xyzw_to_rotmat(q) for q in quats])
    centers = np.stack(positions) + rotations @ middle
    # 直线平移与 SLERP 下，半径 r 的点相对端点连线的偏差上界为 r θ²/8。
    angle = max(quat_geodesic_angle_rad(a, b) for a, b in combinations(quats, 2))
    radius = np.linalg.norm(middle) + np.linalg.norm(half_ranges)
    return _PadSweep(centers, rotations @ closed[:3, :3], half_ranges, float(radius * angle**2 / 8))


def check_fingertip_and_bimanual_clearance(
    obs: RobotObservation,
    arm_res: Mapping[ArmSide, ArmCommandTarget],
    cfg: SafetyConfig,
    tip_transforms: Mapping[ArmSide, np.ndarray] | None = None,
    *,
    mapper: AutolifeGripperRangeMapper = DEFAULT_AUTOLIFE_GRIPPER_MAPPER,
    prev_grippers: Mapping[ArmSide, float] | None = None,
    prev_poses: Mapping[ArmSide, tuple[np.ndarray, np.ndarray]] | None = None,
) -> str | None:
    """校验活动臂指尖/远端外沿桌面净空及双臂手腕与指尖防碰最小间距。"""
    tip_pos: dict[ArmSide, np.ndarray] = {}
    bounds = {}
    for side in VALID_ARM_SIDES:
        arm_t = arm_res[side]
        T_re = None if tip_transforms is None else tip_transforms.get(side)
        if cfg.dynamic_e:
            if T_re is None:
                return f"Dynamic E requires calibrated {side} fingertip geometry."
            bounds[side] = _pad_bounds(
                obs, arm_t, T_re, mapper, (prev_grippers or {}).get(side), (prev_poses or {}).get(side),
            )
            min_z = bounds[side].minimum(np.array([0., 0., 1.]))
            table = cfg.T_base_from_table
            if arm_t.active and table is not None:
                normal = table[:3, 2]
                distance = bounds[side].minimum(normal) - normal @ table[:3, 3]
                if distance < -cfg.fingertip_table_margin_m - 1e-9:
                    return f"Active {side!r} fingertip violates calibrated table plane ({distance:.4f}m)."
        elif T_re is not None:
            R_arm = quat_xyzw_to_rotmat(arm_t.target_quat_xyzw)
            t_re = np.asarray(T_re, dtype=np.float64)[:3, 3]
            tip_pos[side] = arm_t.target_pos + (R_arm @ t_re)
            min_z = lowest_fingertip_z(tip_pos[side], R_arm)
        else:
            tip_pos[side] = arm_t.target_pos
            continue
        if side in cfg.active_arms and cfg.table_height_m is not None:
            tip_floor = float(cfg.table_height_m) - float(cfg.fingertip_table_margin_m)
            if min_z < tip_floor - 1e-9:
                return (
                    f"Active {side!r} fingertip Z={min_z:.4f}m violates "
                    f"table_height_m={cfg.table_height_m:.4f}m"
                )

    if cfg.min_bimanual_tip_sep_m > 0.0:
        lp0, _ = obs.get_arm_pose("left")
        rp0, _ = obs.get_arm_pose("right")
        lp1, rp1 = arm_res["left"].target_pos, arm_res["right"].target_pos
        wrist_sep = min(
            float(np.linalg.norm(lp1 - rp1)),
            float(np.linalg.norm(0.5 * (lp0 + lp1) - 0.5 * (rp0 + rp1))),
        )
        if wrist_sep < cfg.min_bimanual_tip_sep_m - 1e-9:
            return (
                f"Bimanual wrist collision risk: separation {wrist_sep:.4f}m < "
                f"min_bimanual_tip_sep_m={cfg.min_bimanual_tip_sep_m:.4f}m"
            )
        if cfg.dynamic_e:
            # 沿两中心连线投影两侧开合范围，取双臂异步到达时的间距下界。
            left, right = bounds["left"], bounds["right"]
            delta = left.centers.mean(axis=0) - right.centers.mean(axis=0)
            dist = float(np.linalg.norm(delta))
            axis = delta / dist if dist else delta
            tip_sep = max(0., left.minimum(axis) + right.minimum(-axis))
        else:
            tip_sep = float(np.linalg.norm(tip_pos["left"] - tip_pos["right"]))
        if tip_sep < cfg.min_bimanual_tip_sep_m - 1e-9:
            return (
                f"Bimanual fingertip collision risk: separation {tip_sep:.4f}m < "
                f"min_bimanual_tip_sep_m={cfg.min_bimanual_tip_sep_m:.4f}m"
            )
    return None


__all__ = [
    "check_fingertip_and_bimanual_clearance",
    "clamp_pos_constraints",
    "clamp_rot_constraints",
    "lowest_fingertip_z",
    "project_ball",
]
