"""三道实测物理运动熔断判定器：

1. 末端实测线速度 / 角速度超速、姿态测地跳变与冻结时间戳位移突变熔断；
2. 活动臂 7 轴关节零空间甩肘熔断（度制单拍跳变与角速度）；
3. 闭环连续追踪误差 / 顶撞堵转熔断。
"""

from __future__ import annotations

from collections import deque
from typing import Mapping

import numpy as np

from embodiment_specs import ArmSide, VALID_ARM_SIDES
from se3_math.quaternion import quat_geodesic_angle_deg, quat_xyzw_to_rotmat
from se3_math.rotation_matrix import geodesic_angle_deg_batch

from robot_safety.safety_types import RobotObservation, SafetyConfig


class KinematicFuseMonitor:
    """维护三道实测物理熔断历史并执行原子化熔断判定（由 ``SafetyGuard`` 持锁调用）。"""

    def __init__(self) -> None:
        self._eef_hist: dict[ArmSide, deque[tuple[float, np.ndarray, np.ndarray, np.ndarray]]] = {
            "left": deque(maxlen=256),
            "right": deque(maxlen=256),
        }
        self._jnt_hist: dict[ArmSide, deque[tuple[float, np.ndarray]]] = {
            "left": deque(maxlen=256),
            "right": deque(maxlen=256),
        }
        self._stall_cnt: dict[ArmSide, int] = {"left": 0, "right": 0}
        self._stall_orig_p: dict[ArmSide, np.ndarray | None] = {"left": None, "right": None}
        self._stall_orig_q: dict[ArmSide, np.ndarray | None] = {"left": None, "right": None}

    @property
    def stall_counts(self) -> dict[ArmSide, int]:
        return dict(self._stall_cnt)

    def reset(self) -> None:
        self._eef_hist = {"left": deque(maxlen=256), "right": deque(maxlen=256)}
        self._jnt_hist = {"left": deque(maxlen=256), "right": deque(maxlen=256)}
        self._stall_cnt = {"left": 0, "right": 0}
        self._stall_orig_p = {"left": None, "right": None}
        self._stall_orig_q = {"left": None, "right": None}

    def check(
        self,
        obs: RobotObservation,
        cfg: SafetyConfig,
        *,
        last_pos: Mapping[ArmSide, np.ndarray],
        last_quat: Mapping[ArmSide, np.ndarray],
        last_step_p: Mapping[ArmSide, float],
        last_step_r: Mapping[ArmSide, float],
        check_tracking_stall: bool = False,
    ) -> str | None:
        t_s = (
            float(obs.source_eef_ts_s)
            if obs.source_eef_ts_s is not None
            else (obs.recv_monotonic_ns / 1e9 if obs.recv_monotonic_ns is not None else obs.ts_ns / 1e9)
        )
        tj_s = float(obs.source_joints_ts_s) if obs.source_joints_ts_s is not None else t_s

        trip = self._check_eef_overspeed(obs, cfg, t_s)
        if trip is None:
            trip = self._check_joint_whip(obs, cfg, tj_s)
        if trip is None and check_tracking_stall:
            trip = self._check_tracking_stall(obs, cfg, last_pos, last_quat, last_step_p, last_step_r)
        return trip

    def _check_eef_overspeed(self, obs: RobotObservation, cfg: SafetyConfig, t_s: float) -> str | None:
        for side in VALID_ARM_SIDES:
            pos, quat = obs.get_arm_pose(side)
            rotation = quat_xyzw_to_rotmat(quat)
            hist = self._eef_hist[side]
            if hist:
                last_t, last_p, last_q, _ = hist[-1]
                step_dp = float(np.linalg.norm(pos - last_p))
                step_dr = quat_geodesic_angle_deg(last_q, quat)
                if step_dr > cfg.max_feedback_rot_jump_deg + 1e-9:
                    return (
                        f"Feedback Rotation Jump E-Stop ({side}): "
                        f"{step_dr:.1f}deg > {cfg.max_feedback_rot_jump_deg:.1f}deg"
                    )
                if t_s <= last_t and step_dp > max(cfg.vel_pos_deadzone_m, 3.0 * cfg.feedback_step_m):
                    return f"Feedback Position Jump E-Stop ({side} at frozen ts): {step_dp:.4f}m"
                # 全窗口批量筛选。临界值保留舍入余量，按原顺序用标量公式复核。
                times, positions, _, rotations = zip(*hist)
                elapsed = np.maximum(t_s - np.asarray(times), cfg.min_vel_dt_s)
                travel = np.linalg.norm(pos - np.asarray(positions), axis=1)
                turn = geodesic_angle_deg_batch(np.asarray(rotations), rotation)
                candidates = np.flatnonzero(
                    (travel + 1e-10 >= cfg.vel_pos_deadzone_m + elapsed * cfg.max_measured_eef_vel_mps)
                    | (turn + 1e-8 >= cfg.vel_rot_deadzone_deg + elapsed * cfg.max_measured_eef_rot_vel_dps)
                )
            else:
                candidates = ()
            for index in candidates:
                pt, pp, pq, _ = hist[int(index)]
                if t_s <= pt:
                    continue
                dt = max(t_s - pt, cfg.min_vel_dt_s)
                lv = max(0.0, float(np.linalg.norm(pos - pp)) - cfg.vel_pos_deadzone_m) / dt
                rv = max(0.0, quat_geodesic_angle_deg(pq, quat) - cfg.vel_rot_deadzone_deg) / dt
                if lv > cfg.max_measured_eef_vel_mps:
                    return f"Overspeed E-Stop ({side} linear): {lv:.3f}m/s > {cfg.max_measured_eef_vel_mps:.3f}m/s"
                if rv > cfg.max_measured_eef_rot_vel_dps:
                    return (
                        f"Overspeed E-Stop ({side} angular): "
                        f"{rv:.1f}deg/s > {cfg.max_measured_eef_rot_vel_dps:.1f}deg/s"
                    )
            if not hist or t_s > hist[-1][0]:
                hist.append((t_s, pos.copy(), quat.copy(), rotation))
        return None

    def _check_joint_whip(self, obs: RobotObservation, cfg: SafetyConfig, tj_s: float) -> str | None:
        for side in cfg.active_arms:
            jd = obs.get_arm_joints_deg(side)
            if jd is None:
                continue
            jh = self._jnt_hist[side]
            if jh:
                jump = float(np.max(np.abs(jd - jh[-1][1])))
                if jump > cfg.max_measured_joint_step_deg:
                    return f"Joint Whip E-Stop ({side}): jump {jump:.2f}deg > {cfg.max_measured_joint_step_deg:.2f}deg"
                times, joints = zip(*jh)
                dt = tj_s - np.asarray(times)
                delta = np.max(np.abs(jd - np.asarray(joints)), axis=1)
                speed = np.maximum(0., delta - cfg.joint_deadzone_deg) / np.maximum(dt, cfg.min_vel_dt_s)
                trips = np.flatnonzero((dt > 0.) & (speed > cfg.max_measured_joint_vel_dps))
                if trips.size:
                    return (
                        f"Joint Whip E-Stop ({side}): vel {speed[trips[0]]:.1f}deg/s > "
                        f"{cfg.max_measured_joint_vel_dps:.1f}deg/s"
                    )
            if not jh or tj_s > jh[-1][0]:
                jh.append((tj_s, jd.copy()))
        return None

    def _check_tracking_stall(
        self,
        obs: RobotObservation,
        cfg: SafetyConfig,
        last_pos: Mapping[ArmSide, np.ndarray],
        last_quat: Mapping[ArmSide, np.ndarray],
        last_step_p: Mapping[ArmSide, float],
        last_step_r: Mapping[ArmSide, float],
    ) -> str | None:
        assert cfg.tracking_stall_pos_err_m is not None
        assert cfg.tracking_stall_rot_err_deg is not None
        assert cfg.tracking_stall_min_progress_m is not None
        assert cfg.tracking_stall_min_progress_deg is not None
        csp, csr = float(cfg.tracking_stall_pos_err_m), float(cfg.tracking_stall_rot_err_deg)
        mp, mr = float(cfg.tracking_stall_min_progress_m), float(cfg.tracking_stall_min_progress_deg)
        for side in cfg.active_arms:
            if side not in last_pos or side not in last_quat:
                continue
            cp, cq = obs.get_arm_pose(side)
            ep = float(np.linalg.norm(last_pos[side] - cp))
            er = quat_geodesic_angle_deg(last_quat[side], cq)
            cdp = last_step_p.get(side, cfg.max_step_m)
            cdr = last_step_r.get(side, cfg.max_rot_deg)
            plim = min(csp, 0.8 * cdp) if (cdp >= 0.009 and csp <= 0.015) else csp
            rlim = min(csr, 0.8 * cdr) if (cdr >= 3.0 and csr <= 5.0) else csr
            if ep > plim or er > rlim:
                sp_prog, sr_prog = cdp - ep, cdr - er
                op, oq = self._stall_orig_p[side], self._stall_orig_q[side]
                if op is None or oq is None:
                    ok_p = ep <= plim or sp_prog >= mp
                    ok_r = er <= rlim or sr_prog >= mr
                else:
                    np_prog = float(np.linalg.norm(last_pos[side] - op)) - ep
                    nr_prog = quat_geodesic_angle_deg(last_quat[side], oq) - er
                    ok_p = ep <= plim or (sp_prog >= mp and np_prog >= mp)
                    ok_r = er <= rlim or (sr_prog >= mr and nr_prog >= mr)
                if ok_p and ok_r:
                    self._stall_cnt[side], self._stall_orig_p[side], self._stall_orig_q[side] = 0, None, None
                else:
                    if op is None:
                        self._stall_orig_p[side], self._stall_orig_q[side] = cp.copy(), cq.copy()
                    self._stall_cnt[side] += 1
                    if self._stall_cnt[side] >= cfg.max_consecutive_tracking_stall:
                        return (
                            f"Tracking Stall E-Stop ({side}): {self._stall_cnt[side]} "
                            f"non-converging steps (err={ep:.4f}m, {er:.2f}deg)"
                        )
            else:
                self._stall_cnt[side], self._stall_orig_p[side], self._stall_orig_q[side] = 0, None, None
        return None


__all__ = ["KinematicFuseMonitor"]
