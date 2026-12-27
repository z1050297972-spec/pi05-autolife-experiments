"""Pika -> AutoLife 310 实机夹爪 1:1 映射对账业务层（10s 快捷键锁存、C1 步长限幅、四栏面板与卡尺物理误差；连接层完全委托 ``device_connect``）。"""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
import select
import subprocess
import sys
import time
from typing import Callable, Iterable, Literal

from device_connect import (
    DEFAULT_ROBOT_DIR,
    DEFAULT_ROBOT_HOST,
    AutolifeDualSnapshot,
    AutolifeGripperClientProtocol,
    MockAutolifeGripperClient,
    MockPikaReader,
    PikaReaderProtocol,
    PikaSideSnapshot,
    SshAutolifeGripperClient,
    discover_pika_studio_binding,
    format_preflight_report,
    open_best_pika_reader,
    parse_and_validate_user_host,
    run_autolife_preflight,
)
from embodiment_specs import ArmSide
from gripper_mapping import GripperMappingConfig, UnifiedGripperMapper
from se3_math.validators import as_finite_float, reject_booleans

LiveMappingMode = Literal["left_only", "right_only", "mirror_left", "mirror_right", "bimanual"]

DEFAULT_COOLDOWN_S: float = 10.0
DEFAULT_MAX_STEP_01: float = 0.15


def resolve_mode_arm_routing(mode: LiveMappingMode) -> tuple[tuple[ArmSide, ...], dict[ArmSide, ArmSide]]:
    """返回 ``(需要读取的 Pika 侧元组, {AutoLife 受控侧: 对应的 Pika 源侧})``。"""
    if mode == "left_only":
        return ("left",), {"left": "left"}
    if mode == "right_only":
        return ("right",), {"right": "right"}
    if mode == "mirror_left":
        return ("left",), {"left": "left", "right": "left"}
    if mode == "mirror_right":
        return ("right",), {"left": "right", "right": "right"}
    if mode == "bimanual":
        return ("left", "right"), {"left": "left", "right": "right"}
    raise ValueError(f"未知映射模式: {mode!r}")


@dataclass
class TriggerAuditRecord:
    trigger_id: int
    arm: ArmSide
    source_pika_side: ArmSide
    trigger_mono_s: float
    latched_pika_mm: float
    policy_m: float
    expected_al_mm: float
    saturated_above_90mm: bool
    target_g01: float
    target_motor_deg: float
    last_cmd_deg: float | None = None
    ramp_done: bool = False
    ramp_done_mono_s: float | None = None
    settled_meas_deg: float | None = None
    settled_implied_mm: float | None = None
    servo_err_deg: float | None = None
    servo_err_mm: float | None = None
    caliper_mm: float | None = None
    physical_err_mm: float | None = None


class CooldownLatchController:
    """快捷键触发采样锁存 + 每只夹爪独立 10s 限频冷却 + C1 平滑步长限幅控制器。"""

    def __init__(
        self,
        cfg: GripperMappingConfig,
        gm: UnifiedGripperMapper,
        *,
        mode: LiveMappingMode,
        cooldown_s: float = DEFAULT_COOLDOWN_S,
        max_step_01: float = DEFAULT_MAX_STEP_01,
    ) -> None:
        reject_booleans(cooldown_s, "cooldown_s")
        reject_booleans(max_step_01, "max_step_01")
        cd, st = as_finite_float(cooldown_s, "cooldown_s"), as_finite_float(max_step_01, "max_step_01")
        if cd < 0.0 or not (0.0 < st <= 1.0):
            raise ValueError(f"Invalid cooldown_s={cd} or max_step_01={st}.")

        self._cfg = cfg
        self._gm = gm
        self._mode = mode
        _, self._routing = resolve_mode_arm_routing(mode)
        self._cooldown_s, self._max_step_01 = cd, st

        self._next_id = 1
        self._last_trigger_s: dict[ArmSide, float | None] = {"left": None, "right": None}
        self._cur_cmd_01: dict[ArmSide, float | None] = {"left": None, "right": None}
        self._active_record: dict[ArmSide, TriggerAuditRecord | None] = {"left": None, "right": None}
        self.history: list[TriggerAuditRecord] = []
        self.last_notice: str = "就绪：当前为实时预览态（不下发动作），按 [Space/t] 锁存当前 Pika 开度并执行一次"

    @property
    def mode(self) -> LiveMappingMode:
        return self._mode

    @property
    def routing(self) -> dict[ArmSide, ArmSide]:
        return dict(self._routing)

    def cooldown_remaining_s(self, arm: ArmSide, now_s: float) -> float:
        last_s = self._last_trigger_s[arm]
        return 0.0 if last_s is None else max(0.0, self._cooldown_s - (now_s - last_s))

    def active_record(self, arm: ArmSide) -> TriggerAuditRecord | None:
        return self._active_record[arm]

    def trigger_latch(
        self,
        now_s: float,
        pika_snap: dict[ArmSide, PikaSideSnapshot],
        al_snap: AutolifeDualSnapshot,
    ) -> bool:
        triggered: list[str] = []
        blocked: list[str] = []
        for al_side, pika_side in self._routing.items():
            rem = self.cooldown_remaining_s(al_side, now_s)
            if rem > 1e-9:
                blocked.append(f"{al_side} 冷却剩余 {rem:.1f}s")
                continue
            p_side = pika_snap[pika_side]
            if p_side.effective_open_m is None or not math.isfinite(p_side.effective_open_m):
                blocked.append(f"Pika({pika_side}) 无有效读数")
                continue
            al_s = al_snap.left if al_side == "left" else al_snap.right
            if not al_snap.connected or al_s.deg is None or al_s.comm_lost:
                blocked.append(f"AutoLife({al_side}) 离线或掉线")
                continue
            try:
                self._gm.autolife.motor_deg_to_01(al_s.deg)
            except ValueError as exc:
                blocked.append(f"AutoLife({al_side}) 编码器越界 ({exc})")
                continue

            raw_pika_m = float(p_side.effective_open_m)
            policy_m = self._gm.pika.clamp_opening_m(raw_pika_m, clip=True)
            exp_al_m = self._gm.pika_opening_m_to_autolife_opening_m(policy_m, clip=True)
            tgt_g01 = self._gm.opening_m_to_autolife_c1_01(exp_al_m, clip=True)
            tgt_deg = self._gm.autolife.gripper_01_to_motor_deg(tgt_g01, clip=True)

            rec = TriggerAuditRecord(
                trigger_id=self._next_id,
                arm=al_side,
                source_pika_side=pika_side,
                trigger_mono_s=now_s,
                latched_pika_mm=raw_pika_m * 1000.0,
                policy_m=policy_m,
                expected_al_mm=exp_al_m * 1000.0,
                saturated_above_90mm=policy_m > self._gm.autolife.max_open_m + 1e-9,
                target_g01=tgt_g01,
                target_motor_deg=tgt_deg,
            )
            self._next_id += 1
            self._last_trigger_s[al_side] = now_s
            self._active_record[al_side] = rec
            self.history.append(rec)
            triggered.append(f"{al_side}<-Pika({pika_side}) {raw_pika_m * 1000.0:.1f}mm => {tgt_deg:.1f}°")

        if triggered and not blocked:
            self.last_notice = f"✅ 已触发锁存 ({'; '.join(triggered)}) | 进入 {self._cooldown_s:.0f}s 单次锁定窗口"
            return True
        if triggered:
            self.last_notice = f"⚠️ 部分触发 ({'; '.join(triggered)}) | 跳过: {', '.join(blocked)}"
            return True
        self.last_notice = f"⏳ 未触发: {', '.join(blocked)}"
        return False

    def step_control(self, now_s: float, al_snap: AutolifeDualSnapshot) -> dict[ArmSide, float | None]:
        cmd_out: dict[ArmSide, float | None] = {"left": None, "right": None}
        for al_side in self._routing:
            rec = self._active_record[al_side]
            if rec is None:
                continue
            al_s = al_snap.left if al_side == "left" else al_snap.right

            # 统一 Fail-Closed 前置门禁：断连、communication_lost、无实时角度或角度超容差越界均立即中止斜坡并拒写稳态值
            feedback_bad_reason: str | None = None
            feedback_01: float | None = None
            if not al_snap.connected or al_s.comm_lost or al_s.deg is None:
                feedback_bad_reason = "失联或 communication_lost=True"
            else:
                try:
                    feedback_01 = self._gm.autolife.motor_deg_to_01(al_s.deg)
                except ValueError as exc:
                    feedback_bad_reason = f"编码器越界 ({exc})"

            if feedback_bad_reason is not None:
                if not rec.ramp_done:
                    rec.ramp_done = True
                    rec.ramp_done_mono_s = None
                    self.last_notice = f"🛑 AutoLife({al_side}) {feedback_bad_reason}，已中止步进下发！"
                continue

            assert feedback_01 is not None
            if not rec.ramp_done:
                try:
                    step = self._gm.autolife.clamp_step(
                        feedback_01, rec.target_g01, self._max_step_01,
                        prev_cmd_01=self._cur_cmd_01[al_side], for_command=True,
                    )
                except ValueError as exc:
                    rec.ramp_done = True
                    self.last_notice = f"AutoLife({al_side}) 夹爪无可行指令，已停止下发。{exc}"
                    continue
                self._cur_cmd_01[al_side] = step.clamped_target_01
                cmd_out[al_side] = step.target_motor_deg
                if not step.step_clamped:
                    rec.ramp_done, rec.ramp_done_mono_s = True, now_s
            elif (rec.settled_meas_deg is None and al_s.deg is not None
                  and rec.ramp_done_mono_s is not None and rec.last_cmd_deg is not None):
                dt = now_s - rec.ramp_done_mono_s
                if (dt >= 0.40 and abs(al_s.speed_dps) <= 2.5) or dt >= 1.50:
                    imp_mm_live = self._gm.autolife.gripper_01_to_opening_mm(feedback_01)
                    rec.settled_meas_deg = float(al_s.deg)
                    rec.settled_implied_mm = imp_mm_live
                    rec.servo_err_deg = rec.settled_meas_deg - rec.last_cmd_deg
                    rec.servo_err_mm = imp_mm_live - self._gm.autolife.motor_deg_to_opening_mm(rec.last_cmd_deg)
        return cmd_out

    def record_caliper_measurement(self, arm: ArmSide, caliper_mm: float) -> TriggerAuditRecord:
        reject_booleans(caliper_mm, "caliper_mm")
        c_mm = as_finite_float(caliper_mm, "caliper_mm")
        if not (0.0 <= c_mm <= 150.0):
            raise ValueError(f"卡尺读数 {c_mm} mm 超出合理范围 [0, 150] mm。")
        rec = self._active_record.get(arm)
        if rec is None:
            raise ValueError(f"{arm} 爪尚未触发过锁存，请先按 [Space/t] 触发一次动作。")
        rec.caliper_mm = c_mm
        rec.physical_err_mm = c_mm - rec.expected_al_mm
        self.last_notice = (
            f"📏 已记录 {arm} 卡尺指垫净距={c_mm:.2f} mm (期望={rec.expected_al_mm:.2f} mm -> 物理误差={rec.physical_err_mm:+.2f} mm)"
        )
        return rec


def render_live_dashboard(
    gm: UnifiedGripperMapper,
    ctrl: CooldownLatchController,
    pika_snap: dict[ArmSide, PikaSideSnapshot],
    al_snap: AutolifeDualSnapshot,
    *,
    now_s: float,
    user_host: str,
    pika_source_banner: str,
) -> str:
    mode_labels: dict[LiveMappingMode, str] = {
        "left_only": "左 Pika -> 左 AutoLife",
        "right_only": "右 Pika -> 右 AutoLife",
        "mirror_left": "左 Pika 镜像 -> AutoLife 左右双爪",
        "mirror_right": "右 Pika 镜像 -> AutoLife 左右双爪",
        "bimanual": "双爪独立 (左->左 & 右->右)",
    }
    lines = [
        "=" * 94,
        f"  Pika -> AutoLife 310 实机夹爪 1:1 物理距离联动对账台  |  目标机: {user_host}",
        f"  模式: {mode_labels[ctrl.mode]}  |  Pika源: {pika_source_banner}",
        "=" * 94,
    ]
    for al_side, pika_side in ctrl.routing.items():
        ps = pika_snap[pika_side]
        als = al_snap.left if al_side == "left" else al_snap.right
        rem = ctrl.cooldown_remaining_s(al_side, now_s)
        badge = f"🔒 冷却锁定 {rem:4.1f}s" if rem > 0.0 else "🟢 可触发 (按 Space/t)"

        ser_str = (
            f"{ps.serial_open_mm:6.2f} mm ({ps.serial_open_mm / 1000.0:.5f} m, rad={ps.serial_angle_rad:.4f})"
            if (ps.serial_open_mm is not None and ps.serial_angle_rad is not None)
            else (f"{ps.serial_open_mm:6.2f} mm" if ps.serial_open_mm is not None else "N/A")
        )
        ros_str = (
            f"{ps.ros_open_mm:6.2f} mm ({ps.ros_open_mm / 1000.0:.5f} m @ {ps.ros_topic})"
            if ps.ros_open_mm is not None
            else f"-- [{ps.ros_note}]"
        )

        if ps.effective_open_m is not None and math.isfinite(ps.effective_open_m):
            pol_m = gm.pika.clamp_opening_m(ps.effective_open_m, clip=True)
            exp_mm = gm.pika_opening_m_to_autolife_opening_m(pol_m, clip=True) * 1000.0
            c1_g = gm.opening_m_to_autolife_c1_01(pol_m, clip=True)
            calc_deg = gm.pika_opening_m_to_autolife_motor_deg(pol_m, clip=True)
            sat = " [>90mm 饱和]" if pol_m > gm.autolife.max_open_m + 1e-9 else " [1:1 等宽]"
            live_calc_str = f"契约={pol_m:.5f} m -> 期望内距={exp_mm:6.2f} mm{sat} | C1={c1_g:.4f} -> 标定角={calc_deg:6.2f}°"
        else:
            live_calc_str = "等待 Pika 有效读数..."

        imp_mm: float | None = None
        if als.deg is not None:
            try:
                imp_mm = gm.autolife.motor_deg_to_opening_m_with_tol(als.deg) * 1000.0
                imp_str = f"{imp_mm:6.2f} mm"
            except ValueError:
                imp_str = "越界!"
            al_sens_str = (
                f"实测电机角={als.deg:6.2f}° | 标定表折算={imp_str} | 速度={als.speed_dps:+6.2f}°/s | "
                f"力矩={als.torque:+.4f} | 掉线={als.comm_lost}"
            )
        else:
            al_sens_str = f"等待 AutoLife 反馈... (connected={al_snap.connected})"

        rec = ctrl.active_record(al_side)
        if rec is None:
            latch_str = "尚未按键触发（AutoLife 保持原位不动）"
            err_str = "伺服跟踪误差: 待触发  |  卡尺物理误差(指垫净距): 待触发后按 [c] 录入"
        else:
            sent = "未发送" if rec.last_cmd_deg is None else f"已发={rec.last_cmd_deg:6.2f}°"
            latch_str = (
                f"触发#{rec.trigger_id}: 锁存 Pika={rec.latched_pika_mm:6.2f} mm -> "
                f"期望内距={rec.expected_al_mm:6.2f} mm | 标定角={rec.target_motor_deg:6.2f}° ({sent})"
            )
            servo_part = (
                f"伺服误差({'已停稳' if rec.settled_meas_deg is not None else '收敛中'}): "
                f"Δdeg={als.deg - rec.last_cmd_deg:+6.2f}° (折算 Δmm={imp_mm - gm.autolife.motor_deg_to_opening_mm(rec.last_cmd_deg, clip=True):+6.2f} mm)"
                if (als.deg is not None and imp_mm is not None and rec.last_cmd_deg is not None)
                else "伺服误差: N/A"
            )
            cal_part = (
                f"卡尺实测={rec.caliper_mm:6.2f} mm -> 物理误差={rec.physical_err_mm:+6.2f} mm"
                if (rec.caliper_mm is not None and rec.physical_err_mm is not None)
                else "卡尺物理误差(指垫内平面净距): 按 [c] 录入实测值"
            )
            err_str = f"{servo_part}  |  {cal_part}"

        lines.extend(
            [
                f"\n  【受控臂: AutoLife {al_side.upper()}  <==  源: Pika {pika_side.upper()}】   状态: {badge}",
                f"    1. Pika 直读串口栏 : {ser_str} [{ps.serial_note}] (Hz={ps.hz:4.1f})",
                f"       Pika ROS订阅栏  : {ros_str}",
                f"    2. 脚本实时解算值  : {live_calc_str}",
                f"       已锁存下发指令  : {latch_str}",
                f"    3. AutoLife 传感器 : {al_sens_str}",
                f"    4. 实际误差对账栏  : {err_str}",
            ]
        )

    if al_snap.last_error:
        lines.append(f"\n  [机载代理告警] {al_snap.last_error}")
    lines.extend(
        [
            "\n" + "-" * 94,
            f"  提示: {ctrl.last_notice}",
            "  快捷键: [Space / t] 采样锁存执行一次(10s限频)  |  [c] 录入游标卡尺指垫内距(mm)  |  [q] 退出并打印报告",
            "=" * 94,
        ]
    )
    return "\n".join(lines)


def format_session_audit_summary(history: list[TriggerAuditRecord]) -> str:
    if not history:
        return "\n=== 本次实机联动测试结束（未触发任何夹爪下发指令，AutoLife 全程零动作） ==="
    lines = [
        "\n" + "=" * 98,
        f"本次实机夹爪 1:1 映射测试采样汇总表（共触发 {len(history)} 次）",
        "=" * 98,
        f"  {'#':>3s}  {'臂侧':6s}  {'Pika锁存(mm)':>12s}  {'期望内距(mm)':>12s}  {'末次发令(°)':>9s}  {'稳态实测角':>10s}  {'伺服Δdeg':>9s}  {'卡尺实测(mm)':>12s}  {'真实物理误差':>12s}",
        "  " + "-" * 94,
    ]
    for r in history:
        cmd_s = "   未发送" if r.last_cmd_deg is None else f"{r.last_cmd_deg:8.2f}°"
        meas_s = f"{r.settled_meas_deg:9.2f}°" if r.settled_meas_deg is not None else "   未停稳 "
        s_err = f"{r.servo_err_deg:+8.2f}°" if r.servo_err_deg is not None else "      N/A"
        cal_s = f"{r.caliper_mm:12.2f}" if r.caliper_mm is not None else "        未测"
        p_err = f"{r.physical_err_mm:+9.2f} mm" if r.physical_err_mm is not None else "         N/A"
        lines.append(
            f"  {r.trigger_id:3d}  {r.arm:6s}  {r.latched_pika_mm:12.2f}  {r.expected_al_mm:12.2f}  "
            f"{cmd_s}  {meas_s}  {s_err}  {cal_s}  {p_err}"
        )
    return "\n".join(lines)


def run_live_follow_loop(
    cfg: GripperMappingConfig,
    gm: UnifiedGripperMapper,
    *,
    mode: LiveMappingMode,
    user_host: str,
    pika_reader: PikaReaderProtocol,
    autolife_client: AutolifeGripperClientProtocol,
    pika_source_banner: str,
    cooldown_s: float = DEFAULT_COOLDOWN_S,
    max_step_01: float = DEFAULT_MAX_STEP_01,
    clock_fn: Callable[[], float] = time.monotonic,
    event_stream: Iterable[tuple[float, str, dict[ArmSide, float] | None]] | None = None,
    input_fn: Callable[[str], str] = input,
    output_fn: Callable[[str], None] = print,
) -> list[TriggerAuditRecord]:
    ctrl = CooldownLatchController(cfg, gm, mode=mode, cooldown_s=cooldown_s, max_step_01=max_step_01)

    def send_step(now_s: float, snap: AutolifeDualSnapshot) -> bool:
        cmds = ctrl.step_control(now_s, snap)
        if cmds["left"] is None and cmds["right"] is None:
            return True
        try:
            autolife_client.send_target_deg(left_deg=cmds["left"], right_deg=cmds["right"])
        except (RuntimeError, ValueError) as exc:
            for side, deg in cmds.items():
                rec = ctrl.active_record(side)
                if deg is not None and rec is not None:
                    rec.ramp_done, rec.ramp_done_mono_s = True, None
            output_fn(f"🛑 发送失败，已安全中止: {exc}")
            return False
        for side, deg in cmds.items():
            rec = ctrl.active_record(side)
            if deg is not None and rec is not None:
                rec.last_cmd_deg = deg
        return True

    if event_stream is not None:
        for sim_now_s, key, caliper_map in event_stream:
            p_snap, a_snap = pika_reader.read_snapshot(), autolife_client.read_snapshot()
            k_low = key.lower()
            if k_low in (" ", "t"):
                ctrl.trigger_latch(sim_now_s, p_snap, a_snap)
            elif k_low == "c" and caliper_map:
                for arm_s, cal_v in caliper_map.items():
                    ctrl.record_caliper_measurement(arm_s, cal_v)
            elif k_low == "q":
                output_fn(render_live_dashboard(gm, ctrl, p_snap, a_snap, now_s=sim_now_s, user_host=user_host, pika_source_banner=pika_source_banner))
                break
            if not send_step(sim_now_s, a_snap):
                break
        output_fn(format_session_audit_summary(ctrl.history))
        return ctrl.history

    if not (sys.stdin.isatty() and sys.stdout.isatty()):
        raise RuntimeError("实机实时面板需要在交互式终端 (TTY) 中运行。")

    import termios
    import tty

    fd = sys.stdin.fileno()
    old_settings = termios.tcgetattr(fd)
    next_ctrl_s = next_draw_s = clock_fn()
    try:
        tty.setcbreak(fd)
        while True:
            now_s = clock_fn()
            p_snap, a_snap = pika_reader.read_snapshot(), autolife_client.read_snapshot()
            rlist, _, _ = select.select([sys.stdin], [], [], 0.04)
            if rlist:
                ch = sys.stdin.read(1)
                if ch in ("q", "Q", "\x1b"):
                    break
                if ch in (" ", "t", "T"):
                    ctrl.trigger_latch(now_s, p_snap, a_snap)
                elif ch in ("c", "C"):
                    termios.tcsetattr(fd, termios.TCSADRAIN, old_settings)
                    try:
                        sys.stdout.write("\n")
                        for arm_side in ctrl.routing:
                            rec = ctrl.active_record(arm_side)
                            if rec is None:
                                output_fn(f"  [{arm_side}] 尚未触发过动作，跳过卡尺录入。")
                                continue
                            raw_cal = input_fn(
                                f"  请输入 AutoLife [{arm_side}] 两侧软胶指垫内平面卡尺实测净距 mm (期望 {rec.expected_al_mm:.2f} mm，回车跳过): "
                            ).strip()
                            if raw_cal:
                                try:
                                    ctrl.record_caliper_measurement(arm_side, float(raw_cal))
                                except ValueError as exc:
                                    output_fn(f"  [录入忽略] {exc}")
                    finally:
                        tty.setcbreak(fd)

            now_s = clock_fn()
            if now_s >= next_ctrl_s:
                next_ctrl_s = now_s + 0.10
                if not send_step(now_s, a_snap):
                    break

            if now_s >= next_draw_s:
                next_draw_s = now_s + 0.12
                frame_txt = render_live_dashboard(gm, ctrl, p_snap, a_snap, now_s=now_s, user_host=user_host, pika_source_banner=pika_source_banner)
                sys.stdout.write("\x1b[2J\x1b[H" + frame_txt + "\n")
                sys.stdout.flush()
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, old_settings)

    output_fn(format_session_audit_summary(ctrl.history))
    return ctrl.history


def run_interactive_live_test_wizard(
    cfg: GripperMappingConfig,
    gm: UnifiedGripperMapper,
    *,
    mock_hardware: bool = False,
    input_fn: Callable[[str], str] = input,
    output_fn: Callable[[str], None] = print,
) -> int:
    output_fn("\n" + "=" * 86)
    output_fn("  实机联动随动测试向导 (工作站 Pika 传感器 -> AutoLife 310 夹爪)")
    output_fn("  测量基准提醒: 游标卡尺测量 AutoLife 两指内距时【包含软胶指垫】（轻贴两侧指垫内平面不挤压）")
    output_fn("=" * 86)

    binding = discover_pika_studio_binding()
    output_fn(
        f"  [Pika Studio 绑定状态] profile={binding.profile_name!r} | "
        f"左爪 {binding.serial_symlinks['left']} -> {binding.resolved_devices['left'] or '未接入'} | "
        f"右爪 {binding.serial_symlinks['right']} -> {binding.resolved_devices['right'] or '未接入'}"
    )
    output_fn(
        "\n请选择夹爪映射模式:\n"
        "  [1] 左爪单路映射 (Left Pika  -> Left AutoLife)\n"
        "  [2] 右爪单路映射 (Right Pika -> Right AutoLife)\n"
        "  [3] 单只 Pika 镜像同步驱动 AutoLife 左右双爪\n"
        "  [4] 双爪独立同步映射 (Left->Left & Right->Right)\n"
        "  [b] 返回主菜单"
    )
    while True:
        m_ans = input_fn("请输入模式编号 [默认 1, 输入 b 返回]: ").strip().lower()
        if m_ans in ("b", "q", "0"):
            return 0
        if m_ans in ("", "1"):
            mode: LiveMappingMode = "left_only"
            break
        if m_ans == "2":
            mode = "right_only"
            break
        if m_ans == "3":
            side_ans = input_fn("请选择用于镜像主控的 Pika [l=左爪(默认) / r=右爪]: ").strip().lower()
            mode = "mirror_right" if side_ans == "r" else "mirror_left"
            break
        if m_ans == "4":
            mode = "bimanual"
            break
        output_fn("无效编号，请输入 1-4 或 b。")

    if mock_hardware:
        pika_mid_m = 0.5 * (gm.pika.min_open_m + gm.pika.max_open_m)
        al_mid_deg = 0.5 * (gm.autolife.min_motor_deg + gm.autolife.max_motor_deg)
        pika_r = MockPikaReader({"left": pika_mid_m, "right": pika_mid_m})
        al_c = MockAutolifeGripperClient({"left": al_mid_deg, "right": al_mid_deg})
        try:
            run_live_follow_loop(cfg, gm, mode=mode, user_host="mock@127.0.0.1", pika_reader=pika_r, autolife_client=al_c, pika_source_banner="Mock 离线演练源", input_fn=input_fn, output_fn=output_fn)
        except Exception as exc:
            output_fn(f"离线演练中止: {type(exc).__name__}: {exc}")
            return 1
        finally:
            pika_r.close()
            al_c.close()
        return 0

    al = gm.autolife
    if al.min_motor_deg < 0.0 or al.max_motor_deg > 360.0:
        output_fn(
            f"当前配置电机行程 [{al.min_motor_deg}°, {al.max_motor_deg}°] 超出 AutoLife 310 真机 C1 [0°, 360°] 安全包络，禁止连接真机。"
        )
        return 1

    while True:
        raw_host = input_fn(f"\n请输入 AutoLife 310 登录地址 username@ip [回车默认 {DEFAULT_ROBOT_HOST}，输入 b 返回]: ").strip()
        if raw_host.lower() in ("b", "q"):
            return 0
        try:
            user_host, _, _ = parse_and_validate_user_host(raw_host)
            break
        except ValueError as exc:
            output_fn(f"  [输入错误] {exc}")

    output_fn(f"\n正在对 {user_host} 执行三步连接预检 (Ping -> SSH/统一目录 -> 夹爪 ROS 2 传感器)...")
    try:
        ok, steps, _ = run_autolife_preflight(
            user_host,
            min_motor_deg=al.min_motor_deg,
            max_motor_deg=al.max_motor_deg,
            overshoot_tol_deg=al.encoder_overshoot_tol_deg,
        )
    except Exception as exc:
        output_fn(f"连接预检异常中止: {type(exc).__name__}: {exc}")
        return 1
    output_fn(format_preflight_report(user_host, ok, steps))

    if not ok and any(st.needs_sync for st in steps):
        _exp_root = next(
            (
                p
                for p in Path(__file__).resolve().parents
                if (p / "pyproject.toml").is_file() or (p / "config" / "virtual_camera.yaml").is_file()
            ),
            Path(__file__).resolve().parents[2],
        )
        sync_script = _exp_root / "scripts" / "sync_to_310.sh"
        ans = input_fn(f"\n是否立即运行 {sync_script.name} 将机载代理同步到 {user_host}:{DEFAULT_ROBOT_DIR}？[Y/n]: ").strip().lower()
        if ans in ("", "y", "yes"):
            if subprocess.run(["bash", str(sync_script), "--host", user_host, "--dir", DEFAULT_ROBOT_DIR], check=False).returncode == 0:
                ok, steps, _ = run_autolife_preflight(
                    user_host,
                    min_motor_deg=al.min_motor_deg,
                    max_motor_deg=al.max_motor_deg,
                    overshoot_tol_deg=al.encoder_overshoot_tol_deg,
                )
                output_fn(format_preflight_report(user_host, ok, steps))

    if not ok:
        output_fn("连接预检未通过，已安全中止实机测试（未发送任何指令）。")
        return 1

    req_pika, _ = resolve_mode_arm_routing(mode)
    pika_reader: PikaReaderProtocol | None = None
    al_client: SshAutolifeGripperClient | None = None
    try:
        pika_reader, _, source_banner = open_best_pika_reader(req_pika, binding=binding)
        output_fn(f"  [Pika 就绪] {source_banner}")
        al_client = SshAutolifeGripperClient(
            user_host,
            min_motor_deg=al.min_motor_deg,
            max_motor_deg=al.max_motor_deg,
            overshoot_tol_deg=al.encoder_overshoot_tol_deg,
        )
        al_client.start()
        output_fn("  [AutoLife 就绪] 机载夹爪专属流代理已连接（零 EEF 机械臂 Publisher）。即将进入实时面板...")
        time.sleep(0.4)
        run_live_follow_loop(cfg, gm, mode=mode, user_host=user_host, pika_reader=pika_reader, autolife_client=al_client, pika_source_banner=source_banner, input_fn=input_fn, output_fn=output_fn)
    except Exception as exc:
        output_fn(f"实机联动异常中止: {type(exc).__name__}: {exc}")
        return 1
    finally:
        if al_client is not None:
            al_client.close()
        if pika_reader is not None:
            pika_reader.close()
    return 0


__all__ = [
    "CooldownLatchController",
    "DEFAULT_COOLDOWN_S",
    "DEFAULT_MAX_STEP_01",
    "LiveMappingMode",
    "TriggerAuditRecord",
    "format_session_audit_summary",
    "render_live_dashboard",
    "resolve_mode_arm_routing",
    "run_interactive_live_test_wizard",
    "run_live_follow_loop",
]
