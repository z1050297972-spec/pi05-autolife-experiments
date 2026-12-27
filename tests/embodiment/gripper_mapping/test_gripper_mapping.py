"""``gripper_mapping`` 双端 1:1 物理开度、分段线性电机角标定、步长限幅与架构解耦门禁单元测试。"""

from __future__ import annotations

import ast
from dataclasses import asdict, replace
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
import yaml

import gripper_mapping as gm_pkg
from gripper_mapping import (
    DEFAULT_AUTOLIFE_CALIBRATION_KNOTS_DEG_M,
    DEFAULT_AUTOLIFE_GRIPPER_CONFIG,
    DEFAULT_AUTOLIFE_GRIPPER_MAPPER,
    DEFAULT_AUTOLIFE_MAX_OPEN_M,
    DEFAULT_AUTOLIFE_MOTOR_TO_OPENING_CURVE,
    DEFAULT_GRIPPER_CONFIG_PATH,
    DEFAULT_PIKA_GRIPPER_CONFIG,
    DEFAULT_PIKA_GRIPPER_MAPPER,
    DEFAULT_PIKA_MAX_OPEN_M,
    DEFAULT_UNIFIED_GRIPPER_MAPPER,
    GRIPPER_PROFILES,
    AutolifeGripperConfig,
    AutolifeGripperRangeMapper,
    GripperStepClampResult,
    PikaGripperConfig,
    PikaGripperMapper,
    autolife_gripper_01_to_m,
    build_gripper_mapper,
    clamp_gripper_m,
    load_gripper_config,
    opening_m_to_autolife_gripper_01,
    parse_gripper_01,
    parse_gripper_m,
)
from se3_math.piecewise_linear import MonotonicPiecewiseLinear1D

_EXP_ROOT = Path(__file__).resolve().parents[3]
_PKG_DIR = _EXP_ROOT / "embodiment" / "gripper_mapping"


def test_pika_physical_opening_1to1_bounds_0_to_96_7mm() -> None:
    gm = build_gripper_mapper()
    pika = gm.pika
    assert pika.min_open_m == pytest.approx(0.0)
    assert pika.max_open_m == pytest.approx(0.0967)
    assert pika.span_m == pytest.approx(0.0967)
    assert pika.min_open_mm == pytest.approx(0.0)
    assert pika.max_open_mm == pytest.approx(96.7)

    # Pika 侧与统一聚合器禁止暴露跨本体或 Pika [0, 1] 归一化接口
    for forbidden_attr in ("opening_m_to_01", "opening_mm_to_01", "gripper_01_to_opening_m", "gripper_01_to_opening_mm"):
        assert not hasattr(pika, forbidden_attr)
        assert not hasattr(gm, forbidden_attr)

    assert pika.clamp_opening_m(0.0) == pytest.approx(0.0)
    assert pika.clamp_opening_m(0.04835) == pytest.approx(0.04835, abs=1e-12)
    assert pika.clamp_opening_m(0.0967) == pytest.approx(0.0967)
    assert pika.clamp_opening_mm(0.0) == pytest.approx(0.0)
    assert pika.clamp_opening_mm(48.35) == pytest.approx(48.35, abs=1e-12)
    assert pika.clamp_opening_mm(96.7) == pytest.approx(96.7)
    assert pika.clamp_opening_mm(pika.max_open_mm) == pytest.approx(96.7)

    # 0.014 m * 1000 / 1000 存在二进制浮点 1-ULP 往返尾差，不误报越界，但仍严格拒绝负值与真越界
    edge_pika = PikaGripperMapper(PikaGripperConfig(min_open_m=0.0, max_open_m=0.014))
    assert edge_pika.clamp_opening_mm(14.0) == pytest.approx(14.0)
    assert edge_pika.clamp_opening_mm(edge_pika.max_open_mm) == pytest.approx(14.0)
    with pytest.raises(ValueError):
        edge_pika.clamp_opening_mm(-1e-12)
    with pytest.raises(ValueError):
        edge_pika.clamp_opening_mm(14.0001)

    for d_m in np.linspace(0.0, 0.0967, 41):
        d_m_f = float(d_m)
        d_mm_f = d_m_f * 1000.0
        assert pika.clamp_opening_m(d_m_f) == pytest.approx(d_m_f, abs=1e-12)
        assert pika.clamp_opening_mm(d_mm_f) == pytest.approx(d_mm_f, abs=1e-9)

    with pytest.raises(ValueError):
        pika.clamp_opening_m(-0.001)
    with pytest.raises(ValueError):
        pika.clamp_opening_m(0.097)
    with pytest.raises(ValueError):
        pika.clamp_opening_mm(97.0)

    assert pika.clamp_opening_m(-0.005, clip=True) == pytest.approx(0.0)
    assert pika.clamp_opening_m(0.12, clip=True) == pytest.approx(0.0967)
    assert pika.clamp_opening_mm(-2.0, clip=True) == pytest.approx(0.0)
    assert pika.clamp_opening_mm(100.0, clip=True) == pytest.approx(96.7)


def test_autolife_piecewise_linear_calibration_and_cm_convenience_methods() -> None:
    gm = build_gripper_mapper()
    al = gm.autolife
    assert isinstance(al.curve, MonotonicPiecewiseLinear1D)
    assert al.curve.decreasing is True
    assert al.min_open_m == pytest.approx(0.0)
    assert al.max_open_m == pytest.approx(0.090)
    assert al.min_gap_cm == pytest.approx(0.0)
    assert al.max_gap_cm == pytest.approx(9.0)
    assert al.min_open_mm == pytest.approx(0.0)
    assert al.max_open_mm == pytest.approx(90.0)
    assert al.min_motor_deg == pytest.approx(0.0)
    assert al.max_motor_deg == pytest.approx(360.0)
    assert al.encoder_overshoot_tol_deg == pytest.approx(5.0)

    expected_knots = (
        (0.0, 0.0900, 1.0),
        (150.0, 0.0525, 5.25 / 9.0),
        (250.0, 0.0225, 2.25 / 9.0),
        (360.0, 0.0000, 0.0),
    )
    for deg, open_m, g_exp in expected_knots:
        gap_cm = open_m * 100.0
        open_mm = open_m * 1000.0
        assert al.motor_deg_to_opening_m(deg) == pytest.approx(open_m, abs=1e-12)
        assert al.motor_deg_to_gap_cm(deg) == pytest.approx(gap_cm, abs=1e-12)
        assert al.motor_deg_to_opening_mm(deg) == pytest.approx(open_mm, abs=1e-12)
        assert al.motor_deg_to_01(deg) == pytest.approx(g_exp, abs=1e-12)
        assert al.motor_deg_to_01_saturated(deg) == pytest.approx(g_exp, abs=1e-12)
        assert al.opening_m_to_01(open_m) == pytest.approx(g_exp, abs=1e-12)
        assert al.gap_cm_to_gripper_01(gap_cm) == pytest.approx(g_exp, abs=1e-12)
        assert al.opening_mm_to_01(open_mm) == pytest.approx(g_exp, abs=1e-12)
        assert al.gripper_01_to_opening_m(g_exp) == pytest.approx(open_m, abs=1e-12)
        assert al.gripper_01_to_gap_cm(g_exp) == pytest.approx(gap_cm, abs=1e-12)
        assert al.gripper_01_to_opening_mm(g_exp) == pytest.approx(open_mm, abs=1e-12)
        assert al.gripper_01_to_motor_deg(g_exp) == pytest.approx(deg, abs=1e-12)
        assert al.opening_m_to_motor_deg(open_m) == pytest.approx(deg, abs=1e-12)
        assert al.gap_cm_to_motor_deg(gap_cm) == pytest.approx(deg, abs=1e-12)
        assert al.opening_mm_to_motor_deg(open_mm) == pytest.approx(deg, abs=1e-12)

    # 半开 g=0.5 <-> 45 mm <-> 4.5 cm <-> 175 deg
    assert al.gripper_01_to_opening_mm(0.5) == pytest.approx(45.0, abs=1e-12)
    assert al.gripper_01_to_gap_cm(0.5) == pytest.approx(4.5, abs=1e-12)
    assert al.gripper_01_to_motor_deg(0.5) == pytest.approx(175.0, abs=1e-12)
    assert al.gap_cm_to_motor_deg(4.5) == pytest.approx(175.0, abs=1e-12)
    assert al.motor_deg_to_gap_cm(175.0) == pytest.approx(4.5, abs=1e-12)
    assert al.gap_cm_to_gripper_01(4.5) == pytest.approx(0.5, abs=1e-12)
    assert al.motor_deg_to_01(175.0) == pytest.approx(0.5, abs=1e-12)

    # 361 个整数电机档位严格单调递减且双向无损往返
    openings = [al.motor_deg_to_opening_m(float(d)) for d in range(361)]
    gs = [al.motor_deg_to_01(float(d)) for d in range(361)]
    assert np.all(np.diff(openings) < 0.0)
    assert np.all(np.diff(gs) < 0.0)
    for d in range(361):
        assert al.gripper_01_to_motor_deg(gs[d]) == pytest.approx(float(d), abs=1e-12)
        assert al.opening_m_to_motor_deg(openings[d]) == pytest.approx(float(d), abs=1e-12)
        assert al.gap_cm_to_motor_deg(openings[d] * 100.0) == pytest.approx(float(d), abs=1e-12)

    # 编码器过冲容差与饱和接口
    assert al.motor_deg_to_01(-4.0) == pytest.approx(1.0)
    assert al.motor_deg_to_01(364.0) == pytest.approx(0.0)
    assert al.motor_deg_to_01_saturated(-50.0) == pytest.approx(1.0)
    assert al.motor_deg_to_01_saturated(500.0) == pytest.approx(0.0)
    with pytest.raises(ValueError):
        al.motor_deg_to_01(-5.5)
    with pytest.raises(ValueError):
        al.motor_deg_to_01(365.5)
    with pytest.raises(ValueError):
        al.motor_deg_to_01(361.0, encoder_overshoot_tol_deg=0.0)

    with pytest.raises(ValueError):
        al.motor_deg_to_opening_m(361.0)
    with pytest.raises(ValueError):
        al.gap_cm_to_gripper_01(9.5, clip=False)
    with pytest.raises(ValueError):
        al.gap_cm_to_motor_deg(-0.1, clip=False)
    assert al.motor_deg_to_opening_m(-5.0, clip=True) == pytest.approx(0.090)
    assert al.motor_deg_to_opening_m(370.0, clip=True) == pytest.approx(0.0)
    assert al.motor_deg_to_gap_cm(-5.0, clip=True) == pytest.approx(9.0)
    assert al.gap_cm_to_gripper_01(9.67, clip=True) == pytest.approx(1.0)
    assert al.gap_cm_to_motor_deg(9.67, clip=True) == pytest.approx(0.0)
    assert al.opening_mm_to_motor_deg(95.0, clip=True) == pytest.approx(0.0)
    assert al.opening_mm_to_motor_deg(-2.0, clip=True) == pytest.approx(360.0)


def test_zero_io_defaults_pure_functions_and_f32_ulp_tolerance() -> None:
    gm_yaml = build_gripper_mapper()
    assert DEFAULT_PIKA_MAX_OPEN_M == pytest.approx(0.0967)
    assert DEFAULT_AUTOLIFE_MAX_OPEN_M == pytest.approx(0.0900)
    assert DEFAULT_AUTOLIFE_CALIBRATION_KNOTS_DEG_M == (
        (0.0, 0.0900),
        (150.0, 0.0525),
        (250.0, 0.0225),
        (360.0, 0.0000),
    )
    assert isinstance(DEFAULT_AUTOLIFE_MOTOR_TO_OPENING_CURVE, MonotonicPiecewiseLinear1D)
    assert DEFAULT_AUTOLIFE_MOTOR_TO_OPENING_CURVE is DEFAULT_AUTOLIFE_GRIPPER_MAPPER.curve
    assert DEFAULT_AUTOLIFE_MOTOR_TO_OPENING_CURVE is DEFAULT_AUTOLIFE_GRIPPER_CONFIG.curve
    assert "curve" not in json.loads(json.dumps(asdict(DEFAULT_AUTOLIFE_GRIPPER_CONFIG)))
    assert DEFAULT_AUTOLIFE_MOTOR_TO_OPENING_CURVE.eval_x(0.045) == pytest.approx(175.0, abs=1e-12)
    assert DEFAULT_PIKA_GRIPPER_CONFIG.max_open_m == pytest.approx(0.0967)
    assert DEFAULT_AUTOLIFE_GRIPPER_CONFIG.max_open_m == pytest.approx(0.0900)
    assert DEFAULT_PIKA_GRIPPER_MAPPER.summary_dict() == gm_yaml.pika.summary_dict()
    assert DEFAULT_AUTOLIFE_GRIPPER_MAPPER.summary_dict() == gm_yaml.autolife.summary_dict()
    assert DEFAULT_UNIFIED_GRIPPER_MAPPER.summary_dict() == gm_yaml.summary_dict()

    # Parquet float32 单 ULP 边界容差（如 float32(0.0900) == 0.09000000358 > 0.0900）
    f32_al_hi = float(np.float32(DEFAULT_AUTOLIFE_MAX_OPEN_M))
    assert f32_al_hi > DEFAULT_AUTOLIFE_MAX_OPEN_M
    assert parse_gripper_m(f32_al_hi, "d", max_open_m=DEFAULT_AUTOLIFE_MAX_OPEN_M, clip=False) == (
        DEFAULT_AUTOLIFE_MAX_OPEN_M,
        False,
    )
    parsed_pika_f32, clipped_pika_f32 = parse_gripper_m(float(np.float32(DEFAULT_PIKA_MAX_OPEN_M)), "d", clip=False)
    assert clipped_pika_f32 is False
    assert parsed_pika_f32 == pytest.approx(DEFAULT_PIKA_MAX_OPEN_M, abs=1e-8)
    assert parse_gripper_m(-5e-8, "d", clip=False) == (0.0, False)
    assert parse_gripper_m(0.15, "d", clip=True) == (DEFAULT_PIKA_MAX_OPEN_M, True)
    assert parse_gripper_m(-0.02, "d", clip=True) == (0.0, True)
    with pytest.raises(ValueError):
        parse_gripper_m(0.0967 + 1e-5, "d", clip=False)
    with pytest.raises(ValueError):
        parse_gripper_m(-1e-5, "d", clip=False)
    with pytest.raises(ValueError):
        parse_gripper_m(0.0, "d", max_open_m=0.0, min_close_m=0.0)
    with pytest.raises(ValueError):
        parse_gripper_m(0.02, "d", min_close_m=-0.01)

    assert clamp_gripper_m(0.0) == pytest.approx(0.0)
    assert clamp_gripper_m(0.045) == pytest.approx(0.045)
    assert clamp_gripper_m(0.15) == pytest.approx(DEFAULT_PIKA_MAX_OPEN_M)
    assert clamp_gripper_m(-0.01) == pytest.approx(0.0)

    assert parse_gripper_01(0.25, "g") == (0.25, False)
    assert parse_gripper_01(1.2, "g", clip=True) == (1.0, True)
    assert parse_gripper_01(-0.1, "g", clip=True) == (0.0, True)
    with pytest.raises(ValueError):
        parse_gripper_01(1.001, "g", clip=False)

    for d_m in np.linspace(0.0, DEFAULT_PIKA_MAX_OPEN_M, 101):
        dm = float(d_m)
        assert gm_yaml.pika.clamp_opening_m(dm) == pytest.approx(clamp_gripper_m(dm, clip=False), abs=1e-12)
        c1_01 = gm_yaml.opening_m_to_autolife_c1_01(dm)
        assert c1_01 == pytest.approx(opening_m_to_autolife_gripper_01(dm), abs=1e-12)
        assert gm_yaml.autolife_c1_01_to_opening_m(c1_01) == pytest.approx(
            autolife_gripper_01_to_m(c1_01), abs=1e-12
        )


def test_clamp_step_dual_intersection_and_empty_interval_guard() -> None:
    al = DEFAULT_AUTOLIFE_GRIPPER_MAPPER

    # 1) 步长内正常到位
    r_ok = al.clamp_step(0.50, 0.60, 0.15)
    assert isinstance(r_ok, GripperStepClampResult)
    assert r_ok.clamped is False
    assert r_ok.range_clamped is False
    assert r_ok.step_clamped is False
    assert r_ok.clamped_target_01 == pytest.approx(0.60)
    assert r_ok.target_opening_m == pytest.approx(0.054)
    assert r_ok.target_gap_cm == pytest.approx(5.4)
    assert r_ok.target_motor_deg == pytest.approx(al.gripper_01_to_motor_deg(0.60))

    # 2) 单步变化率限幅 + 物理 [0, 1] 范围裁切
    r_hi = al.clamp_step(0.50, 1.25, 0.15)
    assert r_hi.range_clamped is True
    assert r_hi.step_clamped is True
    assert r_hi.clamped is True
    assert r_hi.clamped_target_01 == pytest.approx(0.65)

    r_range_only = al.clamp_step(0.95, 1.20, 0.15)
    assert r_range_only.range_clamped is True
    assert r_range_only.step_clamped is False
    assert r_range_only.clamped is True
    assert r_range_only.clamped_target_01 == pytest.approx(1.0)

    # 3) 当前反馈与上一拍指令双重步长区间交集：cur=0.20->[0.05,0.35], prev=0.30->[0.15,0.45] => [0.15,0.35]
    r_dual_hi = al.clamp_step(0.20, 0.80, 0.15, prev_cmd_01=0.30)
    assert r_dual_hi.clamped_target_01 == pytest.approx(0.35)
    assert r_dual_hi.step_clamped is True
    r_dual_lo = al.clamp_step(0.20, 0.05, 0.15, prev_cmd_01=0.30)
    assert r_dual_lo.clamped_target_01 == pytest.approx(0.15)
    assert r_dual_lo.step_clamped is True

    # 4) 外部 allowed_bounds_01 进一步收窄可行域
    r_bounds = al.clamp_step(0.50, 0.90, 0.20, prev_cmd_01=0.55, allowed_bounds_01=(0.40, 0.62))
    assert r_bounds.clamped_target_01 == pytest.approx(0.62)
    assert r_bounds.step_clamped is True

    # 5) 1e-12 内浮点切点塌缩为单点，不误判为空区间
    r_tangent = al.clamp_step(0.20, 0.80, 0.15, prev_cmd_01=0.50 + 4e-13)
    assert r_tangent.clamped_target_01 == pytest.approx(0.35, abs=1e-11)

    # 6) 空可行域与非法参数 Fail-Closed
    with pytest.raises(ValueError, match="Empty feasible gripper interval"):
        al.clamp_step(0.10, 0.30, 0.15, prev_cmd_01=0.50)
    with pytest.raises(ValueError, match="Empty feasible gripper interval"):
        al.clamp_step(0.50, 0.50, 0.10, allowed_bounds_01=(0.70, 0.90))
    with pytest.raises(ValueError):
        al.clamp_step(0.50, 0.50, 0.10, allowed_bounds_01=(0.80, 0.20))
    for bad_step in (0.0, -0.1, 1.01, True):
        with pytest.raises(ValueError):
            al.clamp_step(0.50, 0.50, bad_step)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        al.clamp_step(-0.01, 0.50, 0.15)
    with pytest.raises(ValueError):
        al.clamp_step(0.50, 0.50, 0.15, prev_cmd_01=1.05)


def test_reconciliation_with_real_hardware_snapshot() -> None:
    snap_path = _EXP_ROOT / "assets" / "autolife_310" / "rollout_init_pose.json"
    snap = json.loads(snap_path.read_text(encoding="utf-8"))
    raw_j = snap["raw_joints_msg"]
    st_obs = snap["stage5_observation"]
    l_deg = float(raw_j["left_gripper_state"]["position"][0])
    r_deg = float(raw_j["right_gripper_state"]["position"][0])
    for al in (DEFAULT_AUTOLIFE_GRIPPER_MAPPER, build_gripper_mapper().autolife):
        assert al.motor_deg_to_01(l_deg) == pytest.approx(float(st_obs["left_gripper_01"]), abs=1e-12)
        assert al.motor_deg_to_01(r_deg) == pytest.approx(float(st_obs["right_gripper_01"]), abs=1e-12)


def test_unified_cross_embodiment_mapping_and_summary() -> None:
    gm = build_gripper_mapper(DEFAULT_GRIPPER_CONFIG_PATH)

    assert gm.for_profile("pika") is gm.pika
    for prof in ("autolife", "autolife_real", "autolife_model"):
        assert gm.for_profile(prof) is gm.autolife  # type: ignore[arg-type]

    for prof in GRIPPER_PROFILES:
        inst = gm.for_profile(prof)
        assert gm.clamp_opening_m(prof, inst.min_open_m) == pytest.approx(inst.min_open_m)
        assert gm.clamp_opening_m(prof, inst.max_open_m) == pytest.approx(inst.max_open_m)
        assert gm.clamp_opening_mm(prof, inst.max_open_mm) == pytest.approx(inst.max_open_mm)
        assert gm.clamp_opening_mm(prof, inst.max_open_mm + 10.0, clip=True) == pytest.approx(inst.max_open_mm)

    assert gm.pika_opening_mm_to_autolife_opening_mm(0.0) == pytest.approx(0.0)
    assert gm.pika_opening_mm_to_autolife_opening_mm(45.0) == pytest.approx(45.0, abs=1e-12)
    assert gm.pika_opening_mm_to_autolife_opening_mm(60.0) == pytest.approx(60.0, abs=1e-12)
    assert gm.pika_opening_mm_to_autolife_opening_mm(90.0) == pytest.approx(90.0, abs=1e-12)
    assert gm.pika_opening_mm_to_autolife_opening_mm(96.7) == pytest.approx(90.0, abs=1e-12)

    assert gm.pika_opening_m_to_autolife_motor_deg(0.0) == pytest.approx(360.0)
    assert gm.pika_opening_m_to_autolife_motor_deg(0.045) == pytest.approx(175.0, abs=1e-12)
    assert gm.pika_opening_m_to_autolife_motor_deg(0.090) == pytest.approx(0.0)
    assert gm.pika_opening_m_to_autolife_motor_deg(0.0967) == pytest.approx(0.0)

    for d_m in np.linspace(0.0, 0.0967, 25):
        deg = gm.pika_opening_m_to_autolife_motor_deg(float(d_m))
        d_back = gm.autolife_motor_deg_to_pika_opening_m(deg)
        assert d_back == pytest.approx(min(float(d_m), 0.090), abs=1e-12)

    summary = gm.summary_dict()
    assert summary["span_ratio_autolife_over_pika"] == pytest.approx(90.0 / 96.7, abs=1e-12)
    assert summary["gripper_unit"] == "m"
    assert summary["autolife_saturation_above_m"] == pytest.approx(0.090, abs=1e-12)
    encoded = json.dumps(summary)
    assert '"mapping_policy": "physical_opening_1to1_m"' in encoded


def test_dynamic_yaml_override_zero_hardcoding(tmp_path: Path) -> None:
    raw_yaml = yaml.safe_load(DEFAULT_GRIPPER_CONFIG_PATH.read_text(encoding="utf-8"))
    raw_yaml["pika"]["gripper"] = {"min_open_m": 0.005, "max_open_m": 0.085}
    raw_yaml["autolife"]["gripper"] = {
        "motor_min_deg": 0.0,
        "motor_max_deg": 300.0,
        "encoder_overshoot_tol_deg": 2.0,
        "calibration_knots_deg_m": [
            [0.0, 0.100],
            [300.0, 0.010],
        ],
    }
    tmp_yaml = tmp_path / "custom_gripper.yaml"
    tmp_yaml.write_text(yaml.safe_dump(raw_yaml), encoding="utf-8")

    gm = build_gripper_mapper(config_path=tmp_yaml)
    assert gm.pika.min_open_mm == pytest.approx(5.0, abs=1e-12)
    assert gm.pika.max_open_mm == pytest.approx(85.0, abs=1e-12)
    assert gm.pika.clamp_opening_mm(45.0) == pytest.approx(45.0, abs=1e-12)
    with pytest.raises(ValueError):
        gm.pika.clamp_opening_mm(3.0)
    assert gm.pika.clamp_opening_mm(90.0, clip=True) == pytest.approx(85.0, abs=1e-12)
    assert gm.autolife.opening_mm_to_01(55.0) == pytest.approx(0.5, abs=1e-12)
    assert gm.autolife.gripper_01_to_motor_deg(0.5) == pytest.approx(150.0, abs=1e-12)
    assert gm.autolife.motor_deg_to_01(301.5) == pytest.approx(0.0)
    with pytest.raises(ValueError):
        gm.autolife.motor_deg_to_01(303.0)


def test_fail_closed_validation_and_replace_bypass_guards(tmp_path: Path) -> None:
    gm = build_gripper_mapper()

    for bad in (True, False, float("nan"), float("inf"), "0.5", np.array([0.5])):
        with pytest.raises(ValueError):
            gm.pika.clamp_opening_m(bad)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            gm.autolife.motor_deg_to_01(bad)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            parse_gripper_m(bad, "d")

    with pytest.raises(ValueError):
        gm.pika.clamp_opening_m(0.05, clip=1)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        parse_gripper_m(0.05, "d", clip=1)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        parse_gripper_01(0.5, "g", clip=1)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        gm.for_profile("unknown")  # type: ignore[arg-type]

    cfg = load_gripper_config()
    with pytest.raises(ValueError):
        PikaGripperMapper(replace(cfg.pika_gripper, min_open_m=-0.01))
    with pytest.raises(ValueError):
        PikaGripperMapper(replace(cfg.pika_gripper, max_open_m=0.0))
    with pytest.raises(ValueError):
        AutolifeGripperRangeMapper(replace(cfg.autolife_gripper, calibration_knots_deg_m=((0.0, 0.09),)))
    with pytest.raises(ValueError):
        AutolifeGripperRangeMapper(
            replace(cfg.autolife_gripper, calibration_knots_deg_m=((0.0, 0.05), (180.0, 0.06)))
        )
    with pytest.raises(ValueError):
        AutolifeGripperRangeMapper(
            replace(cfg.autolife_gripper, calibration_knots_deg_m=((0.0, 0.09), (400.0, 0.0)))
        )
    with pytest.raises(ValueError):
        AutolifeGripperRangeMapper(replace(cfg.autolife_gripper, encoder_overshoot_tol_deg=45.0))
    with pytest.raises(ValueError):
        _ = AutolifeGripperConfig(0.0, 360.0, 5.0, ((0.0, 0.09),)).min_open_m
    with pytest.raises(ValueError):
        build_gripper_mapper(replace(cfg, pika_gripper=PikaGripperConfig(0.05, 0.05)))

    raw_yaml = yaml.safe_load(DEFAULT_GRIPPER_CONFIG_PATH.read_text(encoding="utf-8"))
    raw_yaml["autolife"]["gripper"]["calibration_knots_deg_m"] = [[0.0, 0.09], [360.0, -0.01]]
    bad_yaml = tmp_path / "bad_gripper.yaml"
    bad_yaml.write_text(yaml.safe_dump(raw_yaml), encoding="utf-8")
    with pytest.raises(ValueError, match="minimum y"):
        load_gripper_config(bad_yaml)


def test_ast_and_runtime_decoupling_guardrails() -> None:
    assert not hasattr(gm_pkg, "build_safety_gripper_mapper")

    forbidden_packages = {
        "robot_safety",
        "virtual_camera",
        "robot_posture",
        "relative_pose",
        "policy_contract",
        "robot_kinematics",
        "spatial_calibration",
        "data_pipeline",
        "train",
        "inference",
        "verification",
        "studio",
    }
    core_files = {"__init__.py", "config_loader.py", "mapper.py"}
    forbidden_func_defs = {"_strict_bool", "_bound", "build_safety_gripper_mapper"}

    for py_file in sorted(_PKG_DIR.rglob("*.py")):
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        imported_pkgs: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    imported_pkgs.add(alias.name.split(".")[0])
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                imported_pkgs.add(node.module.split(".")[0])
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                assert node.name not in forbidden_func_defs, f"Forbidden private helper {node.name} in {py_file.name}"
            elif isinstance(node, ast.Call):
                if isinstance(node.func, ast.Attribute):
                    assert node.func.attr != "interp", f"Forbidden direct np.interp call in {py_file.name}"
                elif isinstance(node.func, ast.Name):
                    assert node.func.id != "interp", f"Forbidden direct interp call in {py_file.name}"

        leaked = imported_pkgs & forbidden_packages
        assert not leaked, f"{py_file.name} imports forbidden packages: {sorted(leaked)}"
        if py_file.name in core_files:
            assert "device_connect" not in imported_pkgs, f"Core file {py_file.name} must not import device_connect"
            top_imports = {
                alias.name.split(".")[0]
                for stmt in tree.body
                if isinstance(stmt, ast.Import)
                for alias in stmt.names
            } | {
                stmt.module.split(".")[0]
                for stmt in tree.body
                if isinstance(stmt, ast.ImportFrom) and stmt.level == 0 and stmt.module
            }
            assert "yaml" not in top_imports, f"Core file {py_file.name} must lazy-import yaml only on .yaml I/O"

    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(
        str(_EXP_ROOT / s) if s else str(_EXP_ROOT)
        for s in ("", "core", "embodiment", "policy", "robot_ops")
    )
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    probe = "\n".join(
        [
            "import sys, gripper_mapping as gm",
            "assert abs(gm.DEFAULT_AUTOLIFE_GRIPPER_MAPPER.gripper_01_to_motor_deg(0.5) - 175.0) < 1e-12",
            "assert 'yaml' not in sys.modules",
            "assert 'device_connect' not in sys.modules",
            "m = gm.build_gripper_mapper()",
            "assert abs(m.pika_opening_m_to_autolife_opening_m(0.045) - 0.045) < 1e-12",
            "for bad in ('device_connect', 'robot_safety', 'virtual_camera', 'robot_posture', 'relative_pose', 'policy_contract'):",
            "    assert bad not in sys.modules, bad",
        ]
    )
    proc = subprocess.run([sys.executable, "-c", probe], env=env, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr
