"""工作站遥操窗口。输入和界面都在主线程，窗口无响应时机载许可过期。"""

from __future__ import annotations

from embodiment_specs import VALID_ARM_SIDES
from se3_math import as_finite_int

from robot_posture.umi_teleop.session import MAX_INPUT_AGE_NS, STEADY_NS, sensor_stamps


class HoldToRun:
    def __init__(self):
        self.clutch = 0
        self._count = 0
        self.needs_release = False

    def press(self) -> None:
        if not self.clutch and not self.needs_release:
            self._count += 1
            self.clutch = self._count

    def release(self) -> None:
        self.clutch = 0
        self.needs_release = False

    def blur(self) -> None:
        self.clutch = 0
        self.needs_release = True


class FullCloseGesture(HoldToRun):
    HOLD_NS = 2_000_000_000

    def __init__(self, min_open_m: float):
        super().__init__()
        self.min_open_m = min_open_m
        self._last: dict[str, int] = {}
        self.blur()

    def blur(self) -> None:
        super().blur()
        self.start_pending = False
        self._open_since_ns = 0
        self._since_ns = 0
        self.elapsed_ns = 0

    def update(self, hands: dict, *, ready: bool) -> None:
        stamps = sensor_stamps(hands)
        if self._last and any(not 0 < t - self._last[k] <= MAX_INPUT_AGE_NS for k, t in stamps.items()):
            active = self.clutch
            self.blur()
            if active:
                raise ValueError("UMI sensor gap during gesture control")
        self._last = stamps
        gaps = [hands[s]["opening_m"] for s in VALID_ARM_SIDES]
        reopened = min(gaps) > self.min_open_m
        if self.needs_release:
            if not reopened:
                return
            self.release()
        # 编码器只记录全闭与非全闭之间的切换，保留两次界面采样之间的短暂松开或捏合。
        times = {s: stamps[f"{s}.grip_ns"] for s in VALID_ARM_SIDES}
        previous = self._open_since_ns if reopened else self._since_ns
        since = previous
        for side, stamp in times.items():
            edge = hands[side].get("grip_changed_ns")
            if edge is not None:
                since = max(since, as_finite_int(edge, "grip_changed_ns", min_val=1, max_val=stamp))
            elif not previous:
                since = max(since, stamp)
        elapsed = max(0, min(times.values()) - since)
        if self.start_pending and reopened:
            self._open_since_ns = since
            if ready and elapsed >= STEADY_NS:
                self.start_pending = False
                self.press()
        else:
            self._open_since_ns = 0
        if not all(g == self.min_open_m for g in gaps):
            self._since_ns = self.elapsed_ns = 0
            return
        self._since_ns = since
        self.elapsed_ns = elapsed
        if self.elapsed_ns >= self.HOLD_NS:
            start = not self.clutch and not self.start_pending
            self.blur()
            self.start_pending = start


class OperatorPanel:
    def __init__(self, mode: str, *, gesture: FullCloseGesture | None = None):
        import tkinter as tk

        self.hold = gesture or HoldToRun()
        self._pending = None
        self._closed = False
        self.live = mode == "live"
        try:
            root = self.root = tk.Tk()
        except tk.TclError as exc:
            raise RuntimeError("请在本机图形桌面启动遥操窗口，不能通过无显示终端使能") from exc
        root.title("AutoLife 310  ·  UMI 双手遥操")
        root.resizable(False, False)
        root.configure(bg="#111c2a", padx=24, pady=20)
        root.protocol("WM_DELETE_WINDOW", self.stop)
        root.bind("<Escape>", self.stop)
        root.bind("<FocusOut>", self.blur)
        if gesture is None:
            root.bind("<KeyPress-space>", self.press)
            root.bind("<KeyRelease-space>", self.release)
        else:
            root.bind("<KeyPress-space>", self.blur)
        root.report_callback_exception = self._callback_failed

        def label(parent, text="", size=12, color="#edf4fc", bold=False):
            return tk.Label(
                parent,
                text=text,
                bg=parent.cget("bg"),
                fg=color,
                anchor="w",
                font=("Noto Sans CJK SC", size, "bold" if bold else "normal"),
            )

        name = {"preview": "UMI 实时练习  /  模拟机器人", "dry-run": "310 只读预演", "live": "310 真机控制"}[
            mode
        ]
        label(root, name, 16, "#ffb586" if self.live else "#77ded0", True).pack(fill="x")
        self.phase = label(root, "等待传感器和反馈", 20, bold=True)
        self.phase.pack(fill="x", pady=(4, 12))
        arms = tk.Frame(root, bg=root.cget("bg"))
        arms.pack(fill="x")
        self.rows = {}
        for i, side in enumerate(VALID_ARM_SIDES):
            area = tk.Frame(arms, bg="#1d2d41", padx=14, pady=12)
            area.grid(row=0, column=i, padx=(0, 6) if not i else (6, 0))
            label(area, ("左手", "右手")[i], 13, "#9fc8ff", True).pack(fill="x")
            line = label(area, "等待首帧", 11)
            line.configure(width=35, height=5, justify="left")
            line.pack(fill="x")
            self.rows[side] = line
        self.timing = label(root, "", 10, "#afc3d7")
        self.timing.pack(fill="x", pady=(10, 4))
        if gesture is None:
            hint = "按住空格 / 脚踏跟随    松开停发并重新对齐    Esc 退出"
            warning = "夹爪开度接近后独立接管。松开不会撤销已下发的动作，紧急情况请用实体急停。"
        else:
            hint = "双爪全闭 2 秒启动 / 停发    空格立即停发    Esc 退出"
            warning = "停发倒计时内仍会跟随和夹紧。停发不撤回已下发的动作，紧急情况请用实体急停。"
        label(root, hint, 11, bold=True).pack(fill="x")
        label(root, warning, 10, "#afc3d7").pack(fill="x")
        root.update()
        root.focus_set()
        if self.live:
            self.hold.blur()

    def stop(self, *_):
        self.hold.blur()
        self._closed = True

    def _callback_failed(self, *_):
        self.stop()

    def blur(self, *_):
        self._cancel_pending()
        self.hold.blur()

    def _cancel_pending(self):
        if self._pending is not None:
            self.root.after_cancel(self._pending[0])
            self._pending = None

    def press(self, event):
        if self._pending is not None:
            repeat = self._pending[1] == event.time
            self._cancel_pending()
            if repeat:
                return
            self.hold.release()
        self.hold.press()

    def release(self, event):
        # X11 连发产生时间戳相同的释放/按下对，不应每次都重新锚定。
        self._cancel_pending()
        self._pending = (self.root.after_idle(self._released), event.time)

    def _released(self):
        self._pending = None
        self.hold.release()

    def poll(self) -> int:
        self.root.update()
        if self._closed:
            raise KeyboardInterrupt
        if self.root.focus_displayof() is None:
            self.hold.blur()
        return self.hold.clutch

    def show(self, report: dict, hands: dict) -> None:
        state = {"idle": "待机 · 已停发", "anchored": "已对齐", "tracking": "双手跟随"}[report["state"]]
        gesture = self.hold if isinstance(self.hold, FullCloseGesture) else None
        if gesture is not None:
            if gesture.elapsed_ns:
                action = "取消启动" if gesture.start_pending else "准备启动"
                if gesture.clutch:
                    action = "准备停发 · 仍在跟随"
                state = f"{action}   {gesture.elapsed_ns // 100_000_000 / 10:.1f} / 2.0 秒"
            elif gesture.start_pending:
                state = "已收到启动手势 · 张开双爪并放稳 0.5 秒"
            elif gesture.needs_release:
                state = "已停发 · 聚焦窗口并张开双爪"
            elif not gesture.clutch:
                state = "待机 · 双爪全闭 2 秒启动"
            elif report["state"] == "idle":
                state = "正在对齐"
            elif report["clamped"]:
                state += " · 已限幅"
        elif self.hold.needs_release:
            state = "聚焦窗口后，轻按并松开一次空格解锁"
        elif report["state"] == "idle":
            if self.hold.clutch:
                state = "请先松开空格，双手放稳后再按"
            elif not report["ready"]:
                state = "待机 · 双手保持稳定 0.5 秒"
            else:
                state = "就绪 · 按住空格跟随"
        elif report["clamped"]:
            state += " · 已限幅"
        self.phase.configure(text=state)
        for side, row in self.rows.items():
            data = report[side]
            xyz = "   ".join(f"{v:.1f}" for v in data["xyz_mm"])
            delta = "   ".join(f"{v:+.1f}" for v in data["step_mm"])
            grip = "已接管" if data["grip"] else "待匹配"
            if gesture is not None:
                grip += " · 手柄全闭" if hands[side]["opening_m"] == gesture.min_open_m else " · 手柄未全闭"
            row.configure(
                text=(
                    f"腕位 XYZ    {xyz} mm\n"
                    f"单步 Δ        {delta} mm\n"
                    f"转角           {data['turn_deg']:.1f}°\n"
                    f"UMI  {hands[side]['opening_m'] * 1000:.1f}   /   夹爪  {data['gap_mm']:.1f} mm\n"
                    f"夹爪{grip}"
                )
            )
        self.timing.configure(text=f"输入数据龄上界  {report['age_ms']:.1f} ms     ·     目标频率  20 Hz")

    def close(self):
        self.root.destroy()
