"""``gripper_mapping/live_tester.py`` 业务控制器（10s 冷却锁存、四模式映射、四栏面板、断连/越界中止与自定义量程兼容）单元测试。"""

from __future__ import annotations

from pathlib import Path
import pytest

from device_connect import AutolifeDualSnapshot, AutolifeSideSnapshot, MockAutolifeGripperClient, MockPikaReader
from gripper_mapping import (
    AutolifeGripperConfig,
    GripperMappingConfig,
    PikaGripperConfig,
    build_gripper_mapper,
    load_gripper_config,
)
from gripper_mapping.interactive_cli import run_interactive_session
from gripper_mapping.live_tester import CooldownLatchController, resolve_mode_arm_routing, run_live_follow_loop


def test_cooldown_10s_latch_mirror_modes_and_caliper_physical_error() -> None:
    cfg = load_gripper_config()
    gm = build_gripper_mapper(cfg)

    assert resolve_mode_arm_routing("left_only") == (("left",), {"left": "left"})
    assert resolve_mode_arm_routing("right_only") == (("right",), {"right": "right"})
    assert resolve_mode_arm_routing("mirror_left") == (("left",), {"left": "left", "right": "left"})
    assert resolve_mode_arm_routing("bimanual") == (("left", "right"), {"left": "left", "right": "right"})

    pika_r = MockPikaReader({"left": 0.0450, "right": 0.0100})
    al_c = MockAutolifeGripperClient({"left": 360.0, "right": 360.0}, steady_offset_deg=0.5)
    logs: list[str] = []

    def _events():
        yield (0.0, " ", None)  # 第 1 次触发: 45.0 mm -> 175.0°
        for k in range(1, 10):
            yield (k * 0.1, "", None)
        pika_r.set_opening_m("left", 0.0967)
        yield (3.0, " ", None)  # 10s 内被冷却锁屏蔽
        yield (9.9, "t", None)  # 9.9s 仍被屏蔽
        yield (9.95, "c", {"left": 44.6, "right": 45.3})
        yield (10.1, "t", None)  # >10s 允许第 2 次触发: 96.7 mm -> 饱和 90.0 mm / 0.0°
        for k in range(1, 12):
            yield (10.1 + k * 0.1, "", None)
        yield (12.0, "", None)  # 覆盖停稳等待时间
        yield (12.1, "q", None)

    history = run_live_follow_loop(
        cfg,
        gm,
        mode="mirror_left",
        user_host="ubuntu@10.1.244.50",
        pika_reader=pika_r,
        autolife_client=al_c,
        pika_source_banner="Mock 双源比对",
        cooldown_s=10.0,
        max_step_01=0.25,
        event_stream=_events(),
        output_fn=logs.append,
    )

    assert len(history) == 4
    rec_l1, rec_r1, rec_l2, rec_r2 = history
    assert rec_l1.latched_pika_mm == pytest.approx(45.0)
    assert rec_l1.expected_al_mm == pytest.approx(45.0)
    assert rec_l1.target_motor_deg == pytest.approx(175.0)
    assert rec_l1.settled_meas_deg == pytest.approx(175.5)
    assert rec_l1.servo_err_deg == pytest.approx(0.5)
    assert rec_l1.caliper_mm == pytest.approx(44.6)
    assert rec_l1.physical_err_mm == pytest.approx(-0.4)
    assert rec_r1.physical_err_mm == pytest.approx(+0.3)

    assert rec_l2.latched_pika_mm == pytest.approx(96.7)
    assert rec_l2.expected_al_mm == pytest.approx(90.0)
    assert rec_l2.saturated_above_90mm is True
    assert rec_l2.target_motor_deg == pytest.approx(0.0)
    assert rec_r2.target_motor_deg == pytest.approx(0.0)
    assert rec_l2.last_cmd_deg == rec_r2.last_cmd_deg == 10.0
    assert rec_l2.ramp_done and rec_r2.ramp_done
    assert rec_l2.servo_err_deg == pytest.approx(0.5)
    assert rec_l2.servo_err_mm == pytest.approx(-0.125)
    assert all(10 <= v <= 360 for entry in al_c.published_commands for v in entry.values() if v is not None)

    rendered = "\n".join(logs)
    for title in ("1. Pika 直读串口栏", "Pika ROS订阅栏", "2. 脚本实时解算值", "3. AutoLife 传感器", "4. 实际误差对账栏"):
        assert title in rendered


@pytest.mark.parametrize("max_step", [0.01, 0.15])
def test_unsent_gripper_command_is_not_reported_as_issued(max_step):
    class OfflineClient(MockAutolifeGripperClient):
        def send_target_deg(self, **kwargs):
            raise RuntimeError("disconnected")

    cfg = load_gripper_config()
    logs = []
    client = OfflineClient({"left": 0.0, "right": 0.0})
    history = run_live_follow_loop(
        cfg, build_gripper_mapper(cfg), mode="left_only", user_host="mock@localhost",
        pika_reader=MockPikaReader({"left": 0.045, "right": 0.045}),
        autolife_client=client, pika_source_banner="mock", max_step_01=max_step,
        event_stream=[(0.0, "t", None), (0.7, "", None), (0.8, "q", None)], output_fn=logs.append,
    )
    assert client.published_commands == []
    assert history[0].last_cmd_deg is None and history[0].servo_err_deg is None
    assert history[0].settled_meas_deg is None and history[0].ramp_done_mono_s is None
    assert "未发送" in logs[-1]
    if max_step == 0.01:
        assert "未发送" in logs[0] and "伺服误差: N/A" in logs[0] and "已发=" not in logs[0]
    else:
        assert "发送失败" in "\n".join(logs)


def test_live_ramp_limits_each_step_against_lagging_feedback_and_previous_command():
    cfg = load_gripper_config()
    gm = build_gripper_mapper(cfg)
    ctrl = CooldownLatchController(cfg, gm, mode="left_only", max_step_01=0.15)
    pika = MockPikaReader({"left": 0.045, "right": 0.045})
    start = MockAutolifeGripperClient({"left": 0., "right": 0.}).read_snapshot()
    assert ctrl.trigger_latch(0., pika.read_snapshot(), start)
    first = ctrl.step_control(0., start)["left"]
    delayed = ctrl.step_control(0.1, start)["left"]
    assert first == pytest.approx(54.)
    assert delayed == pytest.approx(first)
    ahead = MockAutolifeGripperClient({"left": 110., "right": 0.}).read_snapshot()
    third = ctrl.step_control(0.2, ahead)["left"]
    assert gm.autolife.motor_deg_to_01(third) == pytest.approx(0.70)


def test_mid_ramp_disconnect_or_overshoot_aborts_fail_closed_and_custom_720deg_works(tmp_path: Path) -> None:
    cfg = load_gripper_config()
    gm = build_gripper_mapper(cfg)
    ctrl = CooldownLatchController(cfg, gm, mode="left_only", max_step_01=0.15)
    pika_r = MockPikaReader({"left": 0.0450, "right": 0.0450})

    ok_snap = AutolifeDualSnapshot(
        left=AutolifeSideSnapshot(360.0, 0.0, 0.0, False),
        right=AutolifeSideSnapshot(360.0, 0.0, 0.0, False),
        age_ms=5.0,
        connected=True,
    )
    assert ctrl.trigger_latch(0.0, pika_r.read_snapshot(), ok_snap) is True
    cmd1 = ctrl.step_control(0.1, ok_snap)
    assert cmd1["left"] is not None

    # 第 2 拍编码器突然越过 ±5° 容差 (380.0°) -> 必须立即中止斜坡、不下发指令、不伪造稳态值
    over_snap = AutolifeDualSnapshot(
        left=AutolifeSideSnapshot(380.0, 0.0, 0.0, False),
        right=AutolifeSideSnapshot(360.0, 0.0, 0.0, False),
        age_ms=5.0,
        connected=True,
    )
    cmd2 = ctrl.step_control(0.2, over_snap)
    assert cmd2 == {"left": None, "right": None}
    rec = ctrl.active_record("left")
    assert rec is not None and rec.ramp_done is True and rec.settled_meas_deg is None

    # 自定义 720° 多圈配置直接复用 AutolifeGripperRangeMapper.clamp_step 步长限幅并精确收敛
    multi_cfg = GripperMappingConfig(
        source_path=tmp_path / "multi.yaml",
        pika_gripper=PikaGripperConfig(0.0, 0.090),
        autolife_gripper=AutolifeGripperConfig(10.0, 720.0, 2.0, ((10.0, 0.090), (720.0, 0.0))),
    )
    gm_multi = build_gripper_mapper(multi_cfg)
    al_multi = MockAutolifeGripperClient({"left": 720.0, "right": 720.0})
    hist_multi = run_live_follow_loop(
        multi_cfg,
        gm_multi,
        mode="left_only",
        user_host="mock@127.0.0.1",
        pika_reader=pika_r,
        autolife_client=al_multi,
        pika_source_banner="Mock",
        max_step_01=0.5,
        event_stream=[(0.0, " ", None), (0.1, "", None), (0.7, "", None), (0.8, "q", None)],
        output_fn=lambda _: None,
    )
    assert len(hist_multi) == 1 and hist_multi[0].target_motor_deg == pytest.approx(365.0)


def test_menu_option_7_wires_into_live_wizard() -> None:
    inputs = iter(["7", "b", "0"])
    outputs: list[str] = []
    assert run_interactive_session(input_fn=lambda _: next(inputs), output_fn=outputs.append) == 0
    assert "实机联动随动测试向导" in "\n".join(outputs)
