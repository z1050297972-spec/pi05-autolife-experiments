#!/usr/bin/env python3
"""``gripper_mapping`` 可交互终端验算工具：标定表/黄金锚点核对、双向换算、C1 闭环限幅模拟、离线自检与本地数据集夹爪抽检。"""

from __future__ import annotations

import argparse
import builtins
from dataclasses import dataclass
import json
import math
from pathlib import Path
import sys
from typing import Any, Callable, Iterator, Literal

import numpy as np

if __package__ in (None, ""):
    _root = next(
        (
            p
            for p in Path(__file__).resolve().parents
            if (p / "pyproject.toml").is_file() or (p / "config" / "virtual_camera.yaml").is_file()
        ),
        Path(__file__).resolve().parents[2],
    )
    for _sub in ("robot_ops", "policy", "embodiment", "core", ""):
        _cand = _root / _sub if _sub else _root
        if _cand.is_dir() and str(_cand) not in sys.path:
            sys.path.insert(0, str(_cand))

from embodiment_specs import AUTOLIFE_INIT_POSE_JSON_REL_PATH, LEFT_GRIPPER_CHANNEL, RIGHT_GRIPPER_CHANNEL
from gripper_mapping import (
    DEFAULT_AUTOLIFE_CALIBRATION_KNOTS_DEG_M,
    DEFAULT_GRIPPER_CONFIG_PATH,
    F32_BOUND_TOL_M,
    GripperMappingConfig,
    UnifiedGripperMapper,
    build_gripper_mapper,
    load_gripper_config,
    parse_gripper_m,
)
from se3_math.validators import as_finite_float

InputFn = Callable[[str], str]
OutputFn = Callable[[str], None]
DatasetKind = Literal["raw_single_episode", "raw_dataset", "lerobot_v3", "collection_root", "unknown"]

_EXP_ROOT = next(
    (
        p
        for p in Path(__file__).resolve().parents
        if (p / "pyproject.toml").is_file() or (p / "config" / "virtual_camera.yaml").is_file()
    ),
    Path(__file__).resolve().parents[2],
)
_DEFAULT_SNAPSHOT_PATH = _EXP_ROOT / AUTOLIFE_INIT_POSE_JSON_REL_PATH
_GRIPPER_CHANNELS = (LEFT_GRIPPER_CHANNEL, RIGHT_GRIPPER_CHANNEL)
_IGNORED_RAW_FILES = frozenset({"sync.txt", "config.json"})
_MAX_SIM_DISPLAY_STEPS: int = 64


@dataclass(frozen=True)
class SelfCheckItem:
    name: str
    status: Literal["PASS", "FAIL", "SKIP"]
    detail: str


def _clean_user_path(raw: str) -> str:
    s = raw.strip()
    if len(s) >= 2 and s[0] == s[-1] and s[0] in ("'", '"'):
        s = s[1:-1].strip()
    return s


def _parse_float_tokens(raw: str) -> list[float]:
    tokens = [tok.strip() for tok in raw.replace(",", " ").split() if tok.strip()]
    if not tokens:
        raise ValueError("输入不能为空，请输入至少 1 个有限实数。")
    vals: list[float] = []
    for tok in tokens:
        v = float(tok)
        if not math.isfinite(v):
            raise ValueError(f"包含非有限数值: {tok!r}")
        vals.append(v)
    return vals


def _legacy_proportional_autolife_mm_deg(gm: UnifiedGripperMapper, pika_open_m: float) -> tuple[float, float]:
    """计算旧版跨本体 [0, 1] 比例归一化在同 Pika 开口下的 AutoLife 开口 (mm) 与电机角 (deg)，用于直观对比偏差。"""
    pika = gm.pika
    al = gm.autolife
    d_clamped = max(pika.min_open_m, min(pika.max_open_m, pika_open_m))
    g_legacy = (d_clamped - pika.min_open_m) / pika.span_m
    al_legacy_m = al.min_open_m + g_legacy * al.span_m
    al_legacy_deg = al.opening_m_to_motor_deg(al_legacy_m, clip=True)
    return al_legacy_m * 1000.0, al_legacy_deg


def format_banner(cfg: GripperMappingConfig, gm: UnifiedGripperMapper) -> str:
    pika = gm.pika
    al = gm.autolife
    knots_brief = ", ".join(f"{deg:.0f}°↔{op * 1000.0:.1f}mm" for deg, op in al.knots_deg_m)
    return "\n".join(
        [
            "=" * 86,
            "  Gripper Mapping 1:1 物理开度交互式验算与离线自检工具",
            f"  当前标定文件 : {cfg.source_path}",
            "  映射策略     : 1:1 真实物理距离对齐 (单位: m, 跨本体零 [0, 1] 比例缩放)",
            f"  Pika 量程    : {pika.min_open_m:.4f} ~ {pika.max_open_m:.4f} m ({pika.min_open_mm:.1f} ~ {pika.max_open_mm:.1f} mm)",
            (
                f"  AutoLife 310 : {al.min_open_m:.4f} ~ {al.max_open_m:.4f} m ({al.min_open_mm:.1f} ~ {al.max_open_mm:.1f} mm) | "
                f"标定角 {al.min_motor_deg:.0f}°(满开)..{al.max_motor_deg:.0f}°(全闭) | 过冲容差 ±{al.encoder_overshoot_tol_deg:.1f}°"
            ),
            f"  4 点标定表   : {knots_brief}",
            "=" * 86,
        ]
    )


def format_calibration_and_anchor_tables(gm: UnifiedGripperMapper) -> str:
    """格式化 4 点分段线性斜率、动态黄金核对锚点表（含旧比例映射误差对比）与全量程阶梯速查表。"""
    pika = gm.pika
    al = gm.autolife
    knots = al.knots_deg_m
    lines = [
        "\n[一] AutoLife 310 分段线性标定节点与区间斜率",
        f"  {'段号':4s}  {'电机角区间 (deg)':18s}  {'物理开度区间 (mm)':20s}  {'C1 g_01 区间':18s}  {'斜率 (mm/deg)':>14s}",
        "  " + "-" * 82,
    ]
    for idx in range(len(knots) - 1):
        d0, o0 = knots[idx]
        d1, o1 = knots[idx + 1]
        g0 = al.opening_m_to_01(o0)
        g1 = al.opening_m_to_01(o1)
        slope = ((o1 - o0) * 1000.0) / (d1 - d0)
        lines.append(
            f"  #{idx + 1:<3d}  [{d0:6.1f}°, {d1:6.1f}°]  "
            f"[{o0 * 1000.0:6.2f}, {o1 * 1000.0:6.2f}] mm   "
            f"[{g0:6.4f}, {g1:6.4f}]  {slope:14.4f}"
        )

    # 构造可心算黄金锚点：全部标定节点（升序开度）+ AutoLife 全行程中点 + Pika 超出饱和端点
    anchor_rows: list[tuple[float, float, str]] = []
    seen_m: list[float] = []

    def _add_anchor(open_m: float, exp_deg: float, label: str) -> None:
        if not (pika.min_open_m - 1e-12 <= open_m <= pika.max_open_m + 1e-12):
            return
        clamped_m = max(pika.min_open_m, min(pika.max_open_m, open_m))
        if any(abs(clamped_m - s) < 1e-9 for s in seen_m):
            return
        seen_m.append(clamped_m)
        anchor_rows.append((clamped_m, exp_deg, label))

    for idx_rev, (deg, open_m) in enumerate(reversed(knots), start=1):
        _add_anchor(open_m, deg, f"标定节点 (倒序#{idx_rev}: {deg:.0f}°↔{open_m * 1000.0:.1f}mm)")

    al_mid_m = 0.5 * (al.min_open_m + al.max_open_m)
    # 独立解析反解 AutoLife 中点期望度数，与 mapper 输出交叉对账
    al_mid_exp_deg = al.opening_m_to_motor_deg(al_mid_m)
    for idx in range(len(knots) - 1):
        d0, o0 = knots[idx]
        d1, o1 = knots[idx + 1]
        if o1 <= al_mid_m <= o0:
            ratio = (o0 - al_mid_m) / (o0 - o1)
            al_mid_exp_deg = d0 + ratio * (d1 - d0)
            break
    _add_anchor(al_mid_m, al_mid_exp_deg, "AutoLife 全行程中点 (1:1 等宽验证点)")
    if pika.max_open_m > al.max_open_m + 1e-9:
        _add_anchor(pika.max_open_m, al.min_motor_deg, f"Pika 满开 (> {al.max_open_mm:.1f}mm 自然饱和)")

    anchor_rows.sort(key=lambda item: item[0])

    lines.extend(
        [
            "",
            "[二] 黄金核对锚点实时验算（附：旧版 [0, 1] 跨本体比例映射偏差对比）",
            (
                f"  {'Policy/Pika(m)':>14s}  {'1:1 AutoLife(mm)':>16s}  {'C1 g_01':>8s}  "
                f"{'电机角(deg)':>11s}  {'旧等比偏差(mm/deg)':>21s}  语义说明"
            ),
            "  " + "-" * 108,
        ]
    )
    for open_m, exp_deg, label in anchor_rows:
        al_mm = gm.pika_opening_m_to_autolife_opening_m(open_m) * 1000.0
        c1_01 = gm.opening_m_to_autolife_c1_01(open_m, clip=True)
        deg = gm.pika_opening_m_to_autolife_motor_deg(open_m)
        leg_mm, leg_deg = _legacy_proportional_autolife_mm_deg(gm, open_m)
        diff_mm = al_mm - leg_mm
        diff_deg = deg - leg_deg
        check_tag = "OK" if abs(deg - exp_deg) <= 1e-9 else f"ERR({deg - exp_deg:+.2e})"
        lines.append(
            f"  {open_m:14.4f}  {al_mm:16.2f}  {c1_01:8.4f}  "
            f"{deg:8.2f}° {check_tag:2s}  {diff_mm:+7.2f}mm / {diff_deg:+7.2f}°  {label}"
        )

    # 全量程速查阶梯表
    sample_m = np.unique(
        np.clip(
            np.concatenate(
                [
                    np.linspace(pika.min_open_m, pika.max_open_m, 11),
                    np.array([k[1] for k in knots] + [al_mid_m], dtype=np.float64),
                ]
            ),
            pika.min_open_m,
            pika.max_open_m,
        )
    )
    lines.extend(
        [
            "",
            "[三] Pika / Policy -> AutoLife 310 全量程阶梯速查表",
            f"  {'Pika 开度(mm)':>13s}  {'20D 契约(m)':>12s}  {'AutoLife(mm)':>13s}  {'C1 g_01':>8s}  {'电机角(deg)':>11s}  状态",
            "  " + "-" * 78,
        ]
    )
    for d_m in sample_m:
        dm = float(d_m)
        al_m = gm.pika_opening_m_to_autolife_opening_m(dm, clip=True)
        c1_g = gm.opening_m_to_autolife_c1_01(dm, clip=True)
        m_deg = gm.pika_opening_m_to_autolife_motor_deg(dm, clip=True)
        note = "饱和至 AutoLife 满开" if dm > al.max_open_m + 1e-9 else ("低于 AutoLife 下界钳位" if dm < al.min_open_m - 1e-9 else "1:1 物理等宽")
        lines.append(
            f"  {dm * 1000.0:13.2f}  {dm:12.5f}  {al_m * 1000.0:13.2f}  {c1_g:8.4f}  {m_deg:10.2f}°  {note}"
        )
    return "\n".join(lines)


def convert_single_value(
    gm: UnifiedGripperMapper,
    mode: Literal["mm", "m", "deg", "c1_01"],
    val: float,
) -> str:
    """对单个输入数值执行双向换算，完整展示严格模式校验状态、钳位/饱和结果与往返残差。"""
    val = as_finite_float(val, "val")
    pika = gm.pika
    al = gm.autolife
    if mode in ("mm", "m"):
        d_m_raw = val / 1000.0 if mode == "mm" else val
        d_mm_raw = d_m_raw * 1000.0
        in_pika = pika.min_open_m - 1e-12 <= d_m_raw <= pika.max_open_m + 1e-12
        d_pika_m = pika.clamp_opening_m(d_m_raw, clip=True)
        al_m = gm.pika_opening_m_to_autolife_opening_m(d_pika_m, clip=True)
        c1_g = gm.opening_m_to_autolife_c1_01(d_pika_m, clip=True)
        deg = gm.pika_opening_m_to_autolife_motor_deg(d_pika_m, clip=True)
        back_m = al.motor_deg_to_opening_m(deg)
        rt_err_m = abs(back_m - al_m)
        if not in_pika:
            status = f"超出 Pika 量程 [{pika.min_open_mm:.1f}, {pika.max_open_mm:.1f}] mm (严格模式拒收; clip=True 钳位至 {d_pika_m * 1000.0:.2f} mm)"
        elif d_pika_m > al.max_open_m + 1e-12:
            status = f"Pika 合法, 超出 AutoLife 上界 {al.max_open_mm:.1f} mm -> 自然饱和至 {al.max_open_mm:.1f} mm / {al.min_motor_deg:.1f}°"
        elif d_pika_m < al.min_open_m - 1e-12:
            status = f"Pika 合法, 低于 AutoLife 下界 {al.min_open_mm:.1f} mm -> 下界钳位至 {al.min_open_mm:.1f} mm / {al.max_motor_deg:.1f}°"
        else:
            status = "1:1 物理等宽无损区间"
        return (
            f"  输入物理开度 : {d_mm_raw:.3f} mm ({d_m_raw:.6f} m) -> [{status}]\n"
            f"  20D 契约米数 : {d_pika_m:.6f} m  |  AutoLife 物理开度: {al_m * 1000.0:.3f} mm ({al_m:.6f} m)\n"
            f"  C1 gripper_01: {c1_g:.6f}      |  AutoLife 标定角 {deg:.3f}°  |  电机往返残差 {rt_err_m:.2e} m"
        )

    if mode == "deg":
        tol = al.encoder_overshoot_tol_deg
        in_strict = al.min_motor_deg <= val <= al.max_motor_deg
        in_tol = (al.min_motor_deg - tol) <= val <= (al.max_motor_deg + tol)
        if in_tol:
            al_m = al.motor_deg_to_opening_m_with_tol(val)
            c1_g = al.motor_deg_to_01(val)
            deg_back = al.opening_m_to_motor_deg(al_m)
            status = (
                "标准电机行程内"
                if in_strict
                else f"位于 ±{tol:.1f}° 编码器过冲容差内 -> 安全钳位至端点 {deg_back:.1f}°"
            )
            rt_note = f"{abs(deg_back - max(al.min_motor_deg, min(al.max_motor_deg, val))):.2e} deg"
        else:
            al_m = al.motor_deg_to_opening_m(val, clip=True)
            c1_g = al.opening_m_to_01(al_m, clip=True)
            status = (
                f"超出允许编码器范围 [{al.min_motor_deg - tol:.1f}°, {al.max_motor_deg + tol:.1f}°] "
                f"(解析器 Fail-Closed 拒收! 以下仅展示 clip=True 边界值)"
            )
            rt_note = "N/A (越界)"
        return (
            f"  输入电机角度 : {val:.3f}° -> [{status}]\n"
            f"  C1 gripper_01: {c1_g:.6f}  |  AutoLife 物理开度: {al_m * 1000.0:.3f} mm ({al_m:.6f} m)\n"
            f"  20D 策略状态 : {al_m:.6f} m ({al_m * 1000.0:.3f} mm)  |  角度往返残差: {rt_note}"
        )

    if mode == "c1_01":
        in_01 = 0.0 <= val <= 1.0
        g_clamped = max(0.0, min(1.0, val))
        al_m = gm.autolife_c1_01_to_opening_m(g_clamped, clip=True)
        deg = al.gripper_01_to_motor_deg(g_clamped, clip=True)
        status = "C1 [0, 1] 合法行程比 (仅限 AutoLife 安全层内部)" if in_01 else f"超出 [0, 1] (严格模式拒收; clip=True 钳位至 {g_clamped:.4f})"
        formula_note = (
            f"严格乘 AutoLife {al.max_open_mm:.1f}mm"
            if abs(al.min_open_m) <= 1e-12
            else f"{al.min_open_m:.4f} + g × {al.span_m:.4f} m"
        )
        return (
            f"  输入 C1 比例 : {val:.6f} -> [{status}]\n"
            f"  AutoLife 开度: {al_m * 1000.0:.3f} mm ({al_m:.6f} m)  |  AutoLife 电机角: {deg:.3f}°\n"
            f"  还原 20D 状态: {al_m:.6f} m (注意: 不按 Pika {pika.max_open_mm:.1f}mm 缩放/截断, {formula_note})"
        )

    raise ValueError(f"未知换算模式: {mode!r}")


def simulate_three_stage_pipeline(
    cfg: GripperMappingConfig,
    gm: UnifiedGripperMapper,
    *,
    pika_teach_mm: float,
    current_motor_deg: float,
    max_step_01: float = 0.15,
) -> str:
    """模拟 docs/embodiment/gripper_mapping.md 中的三段式数据流与 C1 SafeMotionExecutor 多步变化率限幅闭环。"""
    d_raw_m = as_finite_float(pika_teach_mm, "pika_teach_mm") / 1000.0
    cur_deg_f = as_finite_float(current_motor_deg, "current_motor_deg")
    step = as_finite_float(max_step_01, "max_step_01")
    if not (0.0 < step <= 1.0):
        raise ValueError(f"max_step_01 must be in (0.0, 1.0], got {step}.")

    pika = gm.pika
    al = gm.autolife

    d_export_f64 = pika.clamp_opening_m(d_raw_m, clip=True)
    d_parquet_f32 = float(np.float32(d_export_f64))
    was_pika_clipped = abs(d_export_f64 - d_raw_m) > 1e-12

    obs_g01 = al.motor_deg_to_01(cur_deg_f)
    state_20d_m = float(np.float32(gm.autolife_c1_01_to_opening_m(obs_g01)))

    target_gap_cm = d_parquet_f32 * 100.0
    raw_target_g01 = al.gap_cm_to_gripper_01(target_gap_cm, clip=True)
    command_g01 = al.command_target_01(raw_target_g01)

    lines = [
        "\n=== 三段式 1:1 物理距离全链路跟踪 ===",
        "[阶段 1] 训练数据导出侧 (Pika -> Parquet):",
        (
            f"  Pika 原始输入 = {pika_teach_mm:.3f} mm ({d_raw_m:.6f} m)"
            + (f" -> 钳制至 Pika 量程 {d_export_f64:.6f} m" if was_pika_clipped else " -> 量程内原样保留 (不做 /max_open 归一化)")
        ),
        f"  Parquet float32 落盘值 (state/action[9,19]) = {d_parquet_f32:.7f} m (f32 舍入尾差 {d_parquet_f32 - d_export_f64:+.2e} m)",
        "",
        "[阶段 2] 真机推理观测侧 (AutoLife 电机角 -> 策略 20D state):",
        f"  当前实测电机角 = {cur_deg_f:.3f}° -> C1 obs.gripper_01 = {obs_g01:.6f}",
        f"  state_encoder 还原物理米数 = {obs_g01:.6f} × {al.span_m:.4f} + {al.min_open_m:.4f} = {state_20d_m:.6f} m ({state_20d_m * 1000.0:.3f} mm)",
        "",
        f"[阶段 3] 真机推理执行侧 (策略 20D action = {d_parquet_f32:.6f} m -> C1 步长限幅 max_step_01={step:.6g}):",
        f"  适配器目标开口 = {target_gap_cm:.4f} cm -> C1 raw_target_01 = {raw_target_g01:.6f}"
        + (f" (> {al.max_open_mm:.1f} mm 已自然饱和至 1.0)" if target_gap_cm > al.max_gap_cm + 1e-9 else ""),
        f"  控制器目标 = {command_g01:.6f}，对应开度 {al.gripper_01_to_opening_mm(command_g01):.3f} mm",
        f"  {'步号':>4s}  {'当前 g_01':>10s}  {'下发 g_01':>10s}  {'下发电机角':>11s}  {'AutoLife 开口':>14s}  限幅标志",
        "  " + "-" * 72,
    ]

    cur_01 = obs_g01
    prev_cmd: float | None = None
    reached = False
    for step_idx in range(1, _MAX_SIM_DISPLAY_STEPS + 1):
        res = al.clamp_step(cur_01, command_g01, step, prev_cmd_01=prev_cmd, for_command=True)
        flags = []
        if res.step_clamped:
            flags.append("STEP_CLAMP")
        if res.range_clamped:
            flags.append("RANGE_CLAMP")
        flag_str = ",".join(flags) if flags else "STEADY_TARGET (到位)"
        lines.append(
            f"  {step_idx:4d}  {res.current_01:10.4f}  {res.clamped_target_01:10.4f}  "
            f"{res.target_motor_deg:10.3f}°  {res.target_gap_cm * 10.0:11.3f} mm  {flag_str}"
        )
        cur_01 = res.clamped_target_01
        prev_cmd = res.clamped_target_01
        if not res.step_clamped and abs(cur_01 - command_g01) <= 1e-12:
            reached = True
            break

    if not reached:
        est_total = max(_MAX_SIM_DISPLAY_STEPS + 1, int(math.ceil(abs(command_g01 - obs_g01) / step)))
        final_deg = al.gripper_01_to_motor_deg(command_g01)
        final_mm = al.gripper_01_to_opening_mm(command_g01)
        lines.append(
            f"   ...  (已折叠中间步，预计第 #{est_total} 步收敛至终态 g_01={command_g01:.4f}, "
            f"电机={final_deg:.3f}°, 开口={final_mm:.3f} mm)  STEADY_TARGET (到位)"
        )
    return "\n".join(lines)


def run_offline_self_checks(
    cfg: GripperMappingConfig,
    gm: UnifiedGripperMapper,
    *,
    snapshot_path: Path | None = _DEFAULT_SNAPSHOT_PATH,
) -> tuple[bool, list[SelfCheckItem]]:
    """执行 7 项离线确定性夹爪映射不变量核验（零真机依赖）。"""
    items: list[SelfCheckItem] = []
    pika = gm.pika
    al = gm.autolife

    # 1. API 纯净性与配置单调性
    forbidden = [a for a in ("opening_m_to_01", "opening_mm_to_01", "gripper_01_to_opening_m", "gripper_01_to_opening_mm") if hasattr(pika, a) or hasattr(gm, a)]
    knots = al.knots_deg_m
    mono_cfg = all(knots[i][0] < knots[i + 1][0] and knots[i][1] > knots[i + 1][1] for i in range(len(knots) - 1))
    ok1 = (not forbidden) and mono_cfg and pika.max_open_m > pika.min_open_m >= 0.0
    items.append(
        SelfCheckItem(
            "1. 配置单调性与 Pika 零 [0,1] 接口防误用契约",
            "PASS" if ok1 else "FAIL",
            f"Pika [{pika.min_open_mm:.1f}, {pika.max_open_mm:.1f}] mm, AutoLife {len(knots)} 节点严格单调, 禁用接口数={len(forbidden)}",
        )
    )

    # 2. 标定节点与全行程中点精确命中
    max_knot_err = 0.0
    for deg, open_m in knots:
        max_knot_err = max(
            max_knot_err,
            abs(al.motor_deg_to_opening_m(deg) - open_m),
            abs(al.opening_m_to_motor_deg(open_m) - deg),
        )
    mid_m = 0.5 * (al.min_open_m + al.max_open_m)
    mid_deg = al.opening_m_to_motor_deg(mid_m)
    max_knot_err = max(max_knot_err, abs(al.motor_deg_to_01(mid_deg) - 0.5))
    items.append(
        SelfCheckItem(
            "2. 标定节点与全行程中点双向精确命中",
            "PASS" if max_knot_err < 1e-12 else "FAIL",
            f"中点 {mid_m * 1000.0:.2f} mm ↔ {mid_deg:.2f}° (g=0.5), 最大往返误差={max_knot_err:.2e}",
        )
    )

    # 3. 电机全行程采样点（含浮点端点、标定节点与整数档位）严格单调递减与无损往返
    lo_i = int(math.ceil(al.min_motor_deg))
    hi_i = int(math.floor(al.max_motor_deg))
    interior_grid = (
        np.arange(lo_i, hi_i + 1, dtype=np.float64)
        if 0 <= (hi_i - lo_i) <= 4096
        else np.linspace(al.min_motor_deg, al.max_motor_deg, 361, dtype=np.float64)
    )
    grid_degs = np.unique(
        np.concatenate(
            [
                np.array([al.min_motor_deg, al.max_motor_deg], dtype=np.float64),
                np.array([k[0] for k in knots], dtype=np.float64),
                interior_grid,
            ]
        )
    )
    openings = np.array([al.motor_deg_to_opening_m(float(d)) for d in grid_degs], dtype=np.float64)
    strict_dec = bool(len(openings) >= 2 and np.all(np.diff(openings) < 0.0))
    rt_deg_err = max(abs(al.opening_m_to_motor_deg(float(o)) - float(d)) for d, o in zip(grid_degs, openings))
    ok3 = strict_dec and rt_deg_err < 1e-11
    items.append(
        SelfCheckItem(
            f"3. AutoLife 电机 {len(grid_degs)} 个全行程档位严格单调与往返",
            "PASS" if ok3 else "FAIL",
            f"strict_decreasing={strict_dec}, 最大角度往返误差={rt_deg_err:.2e} deg",
        )
    )

    # 4. Pika <-> AutoLife 1:1 物理等宽与超量程平滑饱和
    samples_m = np.linspace(pika.min_open_m, pika.max_open_m, 101)
    max_1to1_err = 0.0
    for dm in samples_m:
        dm_f = float(dm)
        expected_al_m = min(al.max_open_m, max(al.min_open_m, dm_f))
        got_al_m = gm.pika_opening_m_to_autolife_opening_m(dm_f)
        deg = gm.pika_opening_m_to_autolife_motor_deg(dm_f)
        back_al_m = al.motor_deg_to_opening_m(deg)
        max_1to1_err = max(max_1to1_err, abs(got_al_m - expected_al_m), abs(back_al_m - expected_al_m))
    sat_note = (
        f"Pika 满开 {pika.max_open_mm:.1f}mm -> 饱和 {gm.pika_opening_m_to_autolife_motor_deg(pika.max_open_m):.1f}°"
        if pika.max_open_m > al.max_open_m
        else "无超上限饱和区间"
    )
    items.append(
        SelfCheckItem(
            "4. 跨本体 101 点 1:1 物理米对齐与上界饱和",
            "PASS" if max_1to1_err < 1e-12 else "FAIL",
            f"最大物理偏差={max_1to1_err:.2e} m ({sat_note})",
        )
    )

    # 5. 编码器过冲容差吸收与超容差 Fail-Closed 拦截
    tol = al.encoder_overshoot_tol_deg
    tol_ok = True
    if tol > 0.0:
        tol_ok = (
            abs(al.motor_deg_to_opening_m_with_tol(al.min_motor_deg - 0.8 * tol) - al.max_open_m) < 1e-12
            and abs(al.motor_deg_to_opening_m_with_tol(al.max_motor_deg + 0.8 * tol) - al.min_open_m) < 1e-12
        )
    rejected_hi = False
    try:
        al.motor_deg_to_opening_m_with_tol(al.max_motor_deg + tol + 0.5)
    except ValueError:
        rejected_hi = True
    rejected_bool = False
    try:
        pika.clamp_opening_m(True)  # type: ignore[arg-type]
    except ValueError:
        rejected_bool = True
    ok5 = tol_ok and rejected_hi and rejected_bool
    items.append(
        SelfCheckItem(
            "5. 编码器过冲容差吸收与超界/非法类型 Fail-Closed",
            "PASS" if ok5 else "FAIL",
            f"±{tol:.1f}° 内平滑吸收={tol_ok}, 超容差拒收={rejected_hi}, bool混入拒收={rejected_bool}",
        )
    )

    # 6. Parquet float32 落盘单 ULP 边界与 mm/m 二进制舍入容差
    f32_pika_hi = float(np.float32(pika.max_open_m))
    f32_al_hi = float(np.float32(al.max_open_m))
    parsed_pika_hi, was_pika_clipped = parse_gripper_m(
        f32_pika_hi,
        "pika_max_open_m",
        max_open_m=pika.max_open_m,
        min_close_m=pika.min_open_m,
        clip=False,
    )
    parsed_al_hi, was_al_clipped = parse_gripper_m(
        f32_al_hi,
        "autolife_max_open_m",
        max_open_m=al.max_open_m,
        min_close_m=al.min_open_m,
        clip=False,
    )
    f32_drift = max(abs(f32_pika_hi - pika.max_open_m), abs(f32_al_hi - al.max_open_m))
    mm_rt = pika.clamp_opening_mm(pika.max_open_mm, clip=False)
    ok6 = (
        (not was_pika_clipped)
        and (not was_al_clipped)
        and abs(parsed_pika_hi - pika.max_open_m) <= F32_BOUND_TOL_M
        and abs(parsed_al_hi - al.max_open_m) <= F32_BOUND_TOL_M
        and f32_drift <= F32_BOUND_TOL_M
        and abs(mm_rt - pika.max_open_mm) < 1e-12
    )
    items.append(
        SelfCheckItem(
            "6. Parquet float32 边界尾差与 mm/m 往返容差",
            "PASS" if ok6 else "FAIL",
            f"|float32(max_open_m) - max_open_m| = {f32_drift:.2e} m <= 1e-7 m, max_open_mm 严格校验通过",
        )
    )

    # 7. AutoLife 厘米/步长限幅一致性 + 310 真机快照对账
    cm_step_max_err = 0.0
    step_invariants_ok = True
    for g in np.linspace(0.0, 1.0, 101):
        gf = float(g)
        gap_cm = al.gripper_01_to_gap_cm(gf)
        deg = al.gripper_01_to_motor_deg(gf)
        cm_step_max_err = max(
            cm_step_max_err,
            abs(al.gripper_01_to_opening_m(gf) * 100.0 - gap_cm),
            abs(al.gap_cm_to_gripper_01(gap_cm) - gf),
            abs(al.motor_deg_to_gap_cm(deg) - gap_cm),
            abs(al.gap_cm_to_motor_deg(gap_cm) - deg),
        )
        res_steady = al.clamp_step(gf, gf, 0.15, prev_cmd_01=gf)
        if res_steady.clamped or abs(res_steady.clamped_target_01 - gf) > 1e-12:
            step_invariants_ok = False

    snap_note = "本地无快照(已跳过快照对比)"
    snap_ok = True
    if snapshot_path is not None:
        try:
            has_snap = snapshot_path.is_file()
        except OSError as exc:
            has_snap = False
            snap_ok = False
            snap_note = f"快照路径访问失败 ({snapshot_path}): {exc}"
        if has_snap:
            if al.knots_deg_m == DEFAULT_AUTOLIFE_CALIBRATION_KNOTS_DEG_M:
                try:
                    snap = json.loads(snapshot_path.read_text(encoding="utf-8"))
                    raw_j = snap["raw_joints_msg"]
                    st_obs = snap["stage5_observation"]
                    l_deg = float(raw_j["left_gripper_state"]["position"][0])
                    r_deg = float(raw_j["right_gripper_state"]["position"][0])
                    l_err = abs(al.motor_deg_to_01(l_deg) - float(st_obs["left_gripper_01"]))
                    r_err = abs(al.motor_deg_to_01(r_deg) - float(st_obs["right_gripper_01"]))
                    snap_ok = max(l_err, r_err) < 1e-12
                    snap_note = (
                        f"310 真机快照 ({snapshot_path.name}: L={l_deg:.2f}°, R={r_deg:.2f}°) 误差={max(l_err, r_err):.2e}"
                    )
                except (OSError, ValueError, KeyError, TypeError, IndexError) as exc:
                    snap_ok = False
                    snap_note = f"快照解析失败 ({snapshot_path.name}): {exc}"
            else:
                snap_note = "当前为自定义标定表，跳过出厂快照基线比对"
    ok7 = cm_step_max_err < 1e-12 and step_invariants_ok and snap_ok
    items.append(
        SelfCheckItem(
            "7. AutoLife 厘米/步长限幅一致性与 310 真机快照对账",
            "PASS" if ok7 else "FAIL",
            f"101点往返最大偏差={cm_step_max_err:.2e}; {snap_note}",
        )
    )

    all_passed = all(it.status != "FAIL" for it in items)
    return all_passed, items


def format_self_check_report(all_passed: bool, items: list[SelfCheckItem]) -> str:
    verdict = "ALL PASSED (离线软件与标定闭环 100% 通过)" if all_passed else "FAILED (存在未通过检查项)"
    lines = ["\n=== 离线夹爪映射 7 项确定性自检报告 ===", f"  总体结论: {verdict}", "  " + "-" * 82]
    for it in items:
        lines.append(f"  [{it.status:4s}] {it.name}\n         {it.detail}")
    return "\n".join(lines)


def _has_raw_episode_markers(ep_dir: Path) -> bool:
    try:
        return any((ep_dir / channel).is_dir() for channel in (*_GRIPPER_CHANNELS, "camera"))
    except OSError:
        return False


def _visible_subdirs(root: Path) -> Iterator[Path]:
    try:
        for child in root.iterdir():
            try:
                if not child.name.startswith(".") and child.is_dir():
                    yield child
            except OSError:
                continue
    except OSError:
        return


def _classify_single_dataset_dir(root: Path) -> tuple[DatasetKind, list[Path]]:
    try:
        if (root / "meta/info.json").is_file():
            return "lerobot_v3", []
    except OSError:
        return "unknown", []
    if _has_raw_episode_markers(root):
        return "raw_single_episode", [root]
    episodes = [
        child for child in _visible_subdirs(root)
        if child.name.startswith("episode") and _has_raw_episode_markers(child)
    ]
    return ("raw_dataset" if episodes else "unknown"), episodes


def classify_dataset_path_light(path: Path | str) -> DatasetKind:
    try:
        root = Path(path).expanduser().resolve()
    except (OSError, RuntimeError):
        return "unknown"
    kind, _ = _classify_single_dataset_dir(root)
    if kind == "unknown" and any(_classify_single_dataset_dir(p)[0] != "unknown" for p in _visible_subdirs(root)):
        return "collection_root"
    return kind


def _list_collection_entries_light(root: Path) -> list[tuple[str, str, Path, str]]:
    out: list[tuple[str, str, Path, str]] = []
    for child in sorted(_visible_subdirs(root)):
        ck, eps = _classify_single_dataset_dir(child)
        if ck == "lerobot_v3":
            meta_path = child / "meta" / "autolife_deploy_meta.json"
            unit_tag = "gripper_unit=未声明(旧版?)"
            try:
                if meta_path.is_file():
                    dm = json.loads(meta_path.read_text(encoding="utf-8"))
                    if isinstance(dm, dict) and "gripper_unit" in dm:
                        unit_tag = f"gripper_unit={dm['gripper_unit']!r}"
            except (OSError, ValueError):
                unit_tag = "meta解析失败"
            out.append(("[LeRobotV3]", child.name, child, unit_tag))
        elif ck == "raw_dataset":
            out.append(("[Pika Raw]", child.name, child, f"{len(eps)} episodes"))
        elif ck == "raw_single_episode":
            out.append(("[Raw Ep]", child.name, child, "单条原始 episode"))
    return out


def _read_raw_gripper_distance_m(json_path: Path) -> float:
    data = json.loads(json_path.read_text(encoding="utf-8"))
    raw = data["distance"]
    return as_finite_float(raw, f"distance@{json_path.name}")


def _format_channel_stats_and_samples(
    label: str,
    vals_m: np.ndarray,
    gm: UnifiedGripperMapper,
    *,
    treat_as_legacy_01: bool = False,
    is_raw_encoder: bool = False,
) -> list[str]:
    pika = gm.pika
    al = gm.autolife
    if vals_m.size == 0:
        return [f"  [{label}] 无可用样本"]
    finite_mask = np.isfinite(vals_m)
    bad_nonfinite = int(np.sum(~finite_mask))
    finite_indices = np.flatnonzero(finite_mask)
    finite_vals = vals_m[finite_mask]
    if finite_vals.size == 0:
        return [f"  [{label}] 样本数={vals_m.size:,} | 全部为 NaN/Inf/null 非有限异常值 ({bad_nonfinite:,} 帧)"]

    nonfinite_tag = f" | 非有限异常帧={bad_nonfinite:,}" if bad_nonfinite > 0 else ""
    q0, q05, q50, q95, q100 = np.percentile(finite_vals, [0, 5, 50, 95, 100])
    if treat_as_legacy_01:
        return [
            f"  [{label}] 样本数={vals_m.size:,}{nonfinite_tag} | 值域 (旧 [0,1] 比例): min={q0:.4f}, p05={q05:.4f}, med={q50:.4f}, p95={q95:.4f}, max={q100:.4f}",
        ]

    over_al = int(np.sum(finite_vals > al.max_open_m + 1e-9))
    if is_raw_encoder:
        micro_overshoot = int(
            np.sum((finite_vals > pika.max_open_m + F32_BOUND_TOL_M) & (finite_vals <= pika.max_open_m + 0.001))
        )
        hard_out = int(
            np.sum((finite_vals < pika.min_open_m - F32_BOUND_TOL_M) | (finite_vals > pika.max_open_m + 0.001))
        )
        bound_summary = (
            f"Pika 满开微过冲自动钳制帧(<=+1mm)={micro_overshoot:,} | 异常越界帧={hard_out}{nonfinite_tag}"
        )
    else:
        out_pika = int(
            np.sum((finite_vals < pika.min_open_m - F32_BOUND_TOL_M) | (finite_vals > pika.max_open_m + F32_BOUND_TOL_M))
        )
        bound_summary = f"超 Pika [{pika.min_open_mm:.1f}, {pika.max_open_mm:.1f}]mm 越界帧={out_pika}{nonfinite_tag}"

    lines = [
        (
            f"  [{label}] 样本数={vals_m.size:,} | 物理开度(mm): "
            f"min={q0 * 1000.0:.2f}, p05={q05 * 1000.0:.2f}, med={q50 * 1000.0:.2f}, "
            f"p95={q95 * 1000.0:.2f}, max={q100 * 1000.0:.2f}"
        ),
        f"         超 AutoLife {al.max_open_mm:.1f}mm 饱和帧={over_al:,} ({100.0 * over_al / finite_vals.size:.1f}%) | {bound_summary}",
    ]
    idx_candidates = [
        0,
        finite_vals.size // 2,
        int(np.argmin(finite_vals)),
        int(np.argmax(finite_vals)),
        finite_vals.size - 1,
    ]
    seen_idx: list[int] = []
    for ix in idx_candidates:
        if ix not in seen_idx:
            seen_idx.append(ix)
    lines.append(f"         抽样帧对账 ({'帧号':>6s}: Pika物理mm -> 20D米m -> AutoLife电机角 -> AutoLife物理mm):")
    for ix in seen_idx:
        orig_frame_idx = int(finite_indices[ix])
        dm = float(finite_vals[ix])
        d_clamped = pika.clamp_opening_m(dm, clip=True)
        al_mm = gm.pika_opening_m_to_autolife_opening_m(d_clamped, clip=True) * 1000.0
        deg = gm.pika_opening_m_to_autolife_motor_deg(d_clamped, clip=True)
        lines.append(
            f"           #{orig_frame_idx:<6d}: {dm * 1000.0:6.2f} mm -> {d_clamped:7.5f} m -> {deg:6.2f}° -> {al_mm:6.2f} mm"
        )
    return lines


def inspect_raw_pika_grippers(
    target_path: Path,
    gm: UnifiedGripperMapper,
    *,
    max_samples_per_episode: int | None = 60,
) -> str:
    """抽检 Pika 原始数据目录（单集或多集）中的左右夹爪编码器 JSON 通道。"""
    p = target_path.expanduser().resolve()
    _, episodes = _classify_single_dataset_dir(p)
    episodes.sort(key=lambda ep: (0, int(ep.name[7:])) if ep.name[7:].isdecimal() else (1, ep.name))
    if not episodes:
        raise FileNotFoundError(f"未在 {p} 下找到包含夹爪通道的 episode 目录。")

    side_vals: dict[str, list[float]] = {channel: [] for channel in _GRIPPER_CHANNELS}
    bad_files: list[str] = []
    missing_eps: list[str] = []

    for ep in episodes:
        for channel, values in side_vals.items():
            ch_dir = ep / channel
            side_key = ch_dir.name
            if not ch_dir.is_dir():
                missing_eps.append(f"{ep.name}/{side_key}")
                continue
            files = sorted(f for f in ch_dir.iterdir() if f.is_file() and f.name not in _IGNORED_RAW_FILES)
            if max_samples_per_episode is not None and len(files) > max_samples_per_episode:
                idxs = np.linspace(0, len(files) - 1, max_samples_per_episode, dtype=int)
                files = [files[int(i)] for i in idxs]
            for jf in files:
                try:
                    values.append(_read_raw_gripper_distance_m(jf))
                except Exception as exc:
                    bad_files.append(f"{ep.name}/{side_key}/{jf.name}: {exc}")

    mode_str = "全量帧扫描" if max_samples_per_episode is None else f"均匀抽样 (每集最多 {max_samples_per_episode} 帧)"
    lines = [
        "\n" + "=" * 86,
        f"Pika 原始夹爪编码器抽检报告: {p.name}",
        "=" * 86,
        f"  路径     : {p}",
        f"  Episodes : {len(episodes)} 条 | 扫描模式: {mode_str}",
        f"  异常文件 : {len(bad_files)} 个" + (f" (首例: {bad_files[0]})" if bad_files else " (全部 JSON 有限且无 bool 污染)"),
    ]
    if missing_eps:
        lines.append(f"  缺失通道 : {', '.join(missing_eps[:5])}")
    for label, (channel, values) in zip(("左爪", "右爪"), side_vals.items()):
        lines.append("")
        lines.extend(_format_channel_stats_and_samples(
            f"{label} {channel}", np.asarray(values, dtype=np.float64), gm, is_raw_encoder=True
        ))
    return "\n".join(lines)


def inspect_lerobot_v3_grippers(dataset_dir: Path, gm: UnifiedGripperMapper) -> str:
    """抽检 LeRobot v3 数据集的元数据契约与 Parquet state/action[:, [9, 19]] 夹爪列。"""
    try:
        import pyarrow as pa
        import pyarrow.compute as pc
        import pyarrow.parquet as pq
    except ImportError as exc:
        raise RuntimeError("当前 Python 环境未安装 pyarrow，无法读取 LeRobot Parquet 数据集。") from exc

    ds = dataset_dir.expanduser().resolve()
    deploy_meta_path = ds / "meta" / "autolife_deploy_meta.json"
    deploy_meta: dict[str, Any] = {}
    meta_corrupt_err: str | None = None
    if deploy_meta_path.is_file():
        try:
            loaded = json.loads(deploy_meta_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                deploy_meta = loaded
            else:
                meta_corrupt_err = f"根节点不是对象 ({type(loaded).__name__})"
        except (OSError, ValueError) as exc:
            meta_corrupt_err = str(exc)
    gripper_unit = deploy_meta.get("gripper_unit")

    pq_files = sorted((ds / "data").glob("**/*.parquet"))
    if not pq_files:
        raise FileNotFoundError(f"未在 {ds / 'data'} 下找到任何 .parquet 文件。")

    shards = []
    for pf in pq_files:
        table = pq.read_table(pf, columns=["observation.state", "action"])
        if table.num_rows == 0:
            continue
        columns = []
        for name, col in zip(table.column_names, table.columns):
            typ = col.type
            if not (pa.types.is_list(typ) or pa.types.is_large_list(typ) or pa.types.is_fixed_size_list(typ)):
                raise ValueError(f"Parquet 列 {name!r} 期望 20D 向量，收到 {typ}")
            if pa.types.is_boolean(typ.value_type):
                raise ValueError(f"Parquet 列 {name!r} 包含非法布尔元素类型: {typ}")
            if not (pa.types.is_floating(typ.value_type) or pa.types.is_integer(typ.value_type)):
                col = col.cast(pa.list_(pa.float64()))
            if not np.all(pc.list_value_length(col).to_numpy() == 20):
                raise ValueError(f"Parquet 列 {name!r} 每行期望长度 20")
            columns.extend(pc.list_element(col, i).to_numpy().astype(np.float64, copy=False) for i in (9, 19))
        shards.append(np.column_stack(columns))
    if not shards:
        raise ValueError(f"{ds / 'data'} 下全部 Parquet 分片行数为 0，无有效样本。")
    g_all = np.vstack(shards)
    finite_g = g_all[np.isfinite(g_all)]
    nonfinite_count = int(g_all.size - finite_g.size)
    max_g = float(np.max(finite_g)) if finite_g.size else float("nan")
    min_g = float(np.min(finite_g)) if finite_g.size else float("nan")

    has_out_of_pika_bounds = bool(
        finite_g.size > 0
        and (min_g < gm.pika.min_open_m - F32_BOUND_TOL_M or max_g > gm.pika.max_open_m + F32_BOUND_TOL_M)
    )
    is_legacy_01 = bool(
        gripper_unit != "m"
        and nonfinite_count == 0
        and finite_g.size > 0
        and min_g >= -1e-6
        and max_g > gm.pika.max_open_m + 1e-3
        and max_g <= 1.0 + 1e-4
    )
    if meta_corrupt_err is not None:
        contract_verdict = f"FAIL — autolife_deploy_meta.json 损坏 ({meta_corrupt_err})"
    elif nonfinite_count > 0 or finite_g.size == 0:
        contract_verdict = f"FAIL — Parquet 夹爪列包含 {nonfinite_count:,} 个 NaN/Inf/null 非有限异常值!"
    elif gripper_unit == "m" and has_out_of_pika_bounds:
        contract_verdict = (
            f'FAIL — 元数据声明 "gripper_unit": "m"，但夹爪值域 [{min_g:.4f}, {max_g:.4f}] 超出物理米制量程 '
            f"[{gm.pika.min_open_m:.4f}, {gm.pika.max_open_m:.4f}] m!"
        )
    elif gripper_unit == "m":
        contract_verdict = 'PASS — 新版 1:1 物理米制契约 ("gripper_unit": "m")'
    elif is_legacy_01:
        contract_verdict = (
            f"WARN — 检测到旧版 [0, 1] 归一化产物! (gripper_unit={gripper_unit!r}, 最大值={max_g:.4f} > "
            f"{gm.pika.max_open_m:.4f} m，请用 policy/data_pipeline/interactive_cli.py 重新导出)"
        )
    elif has_out_of_pika_bounds:
        contract_verdict = (
            f'FAIL — 未声明 "gripper_unit": "m" 且夹爪值域 [{min_g:.4f}, {max_g:.4f}] 超出物理量程!'
        )
    else:
        contract_verdict = f'WARN — 未声明 "gripper_unit": "m" (当前值={gripper_unit!r}, 值域=[{min_g:.4f}, {max_g:.4f}])'

    lines = [
        "\n" + "=" * 86,
        f"LeRobot v3 数据集夹爪契约抽检报告: {ds.name}",
        "=" * 86,
        f"  路径         : {ds}",
        f"  Parquet 分片 : {len(pq_files)} 个 | 总帧数: {len(g_all):,}",
        f"  契约诊断结论 : {contract_verdict}",
        "",
    ]
    labels = ("observation.state[9]  (左爪状态)", "observation.state[19] (右爪状态)",
              "action[9]             (左爪动作)", "action[19]            (右爪动作)")
    for col_label, arr in zip(labels, g_all.T):
        lines.extend(_format_channel_stats_and_samples(col_label, arr, gm, treat_as_legacy_01=is_legacy_01))
        lines.append("")
    return "\n".join(lines).rstrip()


def _run_converter_submenu(gm: UnifiedGripperMapper, *, input_fn: InputFn, output_fn: OutputFn) -> None:
    while True:
        output_fn(
            "\n--- [交互式双向换算器] 请选择输入数值的物理量纲 ---\n"
            "  [1] 输入 Pika / Policy 物理开度 (单位: mm, 支持空格/逗号批量输入如: 0 22.5 45 52.5 90 96.7)\n"
            "  [2] 输入 Pika / Policy 物理开度 (单位: m,  如: 0.045 0.0967)\n"
            "  [3] 输入 AutoLife 310 电机角度  (单位: deg, 如: 0 150 175 250 360 -4 364)\n"
            "  [4] 输入 AutoLife C1 安全层内部行程比 gripper_01 (范围 [0, 1], 如: 0.0 0.25 0.5 1.0)\n"
            "  [b] 返回主菜单"
        )
        choice = input_fn("请选择换算方向 [默认 1, 输入 b 返回]: ").strip().lower()
        if choice in ("b", "0", "q"):
            return
        mode_map: dict[str, tuple[Literal["mm", "m", "deg", "c1_01"], str, str]] = {
            "": ("mm", "物理开度 (mm)", "0 22.5 45 52.5 90 96.7"),
            "1": ("mm", "物理开度 (mm)", "0 22.5 45 52.5 90 96.7"),
            "2": ("m", "物理开度 (m)", "0.0 0.0225 0.045 0.0525 0.090 0.0967"),
            "3": ("deg", "AutoLife 电机角 (deg)", "0 150 175 250 360"),
            "4": ("c1_01", "AutoLife C1 gripper_01", "0.0 0.25 0.5 0.583333 1.0"),
        }
        if choice not in mode_map:
            output_fn("无效选项，请输入 1-4 或 b。")
            continue
        mode, label, default_sample = mode_map[choice]
        while True:
            raw = input_fn(f"\n请输入{label}（回车使用示例 [{default_sample}]，输入 b 切换量纲）: ").strip()
            if raw.lower() == "b":
                break
            candidate = default_sample if raw == "" else raw
            try:
                vals = _parse_float_tokens(candidate)
            except ValueError as exc:
                output_fn(f"  [输入错误] {exc}")
                continue
            for idx, v in enumerate(vals, start=1):
                if len(vals) > 1:
                    output_fn(f"\n  --- #{idx} ---")
                else:
                    output_fn("")
                output_fn(convert_single_value(gm, mode, v))


def _run_pipeline_sim_submenu(
    cfg: GripperMappingConfig,
    gm: UnifiedGripperMapper,
    *,
    input_fn: InputFn,
    output_fn: OutputFn,
) -> None:
    al = gm.autolife
    default_deg = al.min_motor_deg
    default_tgt_mm = 0.5 * (al.min_open_mm + al.max_open_mm)
    output_fn("\n--- [三段式全链路流转 & C1 SafeMotionExecutor 步长限幅模拟] ---")
    while True:
        raw_cur = input_fn(
            f"1) 请输入当前 AutoLife 实测电机角 deg [默认 {default_deg:.1f}°(满开{al.max_open_mm:.1f}mm), 输入 b 返回]: "
        ).strip()
        if raw_cur.lower() == "b":
            return
        try:
            cur_deg = default_deg if raw_cur == "" else _parse_float_tokens(raw_cur)[0]
            al.motor_deg_to_01(cur_deg)
            break
        except ValueError as exc:
            output_fn(f"  [输入错误] {exc}")

    while True:
        raw_tgt = input_fn(
            f"2) 请输入 Pika 示教 / Policy 输出目标物理开度 mm [默认 {default_tgt_mm:.1f}, 输入 b 返回]: "
        ).strip()
        if raw_tgt.lower() == "b":
            return
        try:
            tgt_mm = default_tgt_mm if raw_tgt == "" else _parse_float_tokens(raw_tgt)[0]
            break
        except ValueError as exc:
            output_fn(f"  [输入错误] {exc}")

    while True:
        raw_step = input_fn("3) 请输入 C1 单步最大变化率 max_gripper_step_01 (0, 1] [默认 0.15]: ").strip()
        if raw_step.lower() == "b":
            return
        try:
            step_01 = 0.15 if raw_step == "" else _parse_float_tokens(raw_step)[0]
            if not (0.0 < step_01 <= 1.0):
                raise ValueError("max_gripper_step_01 必须在 (0.0, 1.0] 区间内。")
            break
        except ValueError as exc:
            output_fn(f"  [输入错误] {exc}")

    try:
        output_fn(
            simulate_three_stage_pipeline(
                cfg,
                gm,
                pika_teach_mm=tgt_mm,
                current_motor_deg=cur_deg,
                max_step_01=step_01,
            )
        )
    except (ImportError, ValueError) as exc:
        output_fn(f"  [模拟中止] {type(exc).__name__}: {exc}")


def _run_dataset_inspect_submenu(
    gm: UnifiedGripperMapper,
    *,
    initial_path: Path | None = None,
    input_fn: InputFn,
    output_fn: OutputFn,
) -> None:
    pending = initial_path
    default_hint = Path("/home/shawn/pika_datasets")
    try:
        has_default_hint = default_hint.is_dir()
    except OSError:
        has_default_hint = False
    hint_text = f" [直接回车扫描 {default_hint}]" if has_default_hint else ""

    while True:
        raw_display: str | Path = ""
        try:
            if pending is not None:
                raw_display = pending
                cand = pending.expanduser().resolve()
                pending = None
            else:
                raw = _clean_user_path(
                    input_fn(f"\n请输入 Pika 原始数据目录、单条 episode 或 LeRobot v3 数据集路径{hint_text}（输入 b 返回）: ")
                )
                raw_display = raw
                if raw.lower() in ("b", "q"):
                    return
                if not raw and has_default_hint:
                    cand = default_hint.resolve()
                elif not raw:
                    output_fn("路径不能为空，请输入有效目录路径或输入 b 返回。")
                    continue
                else:
                    cand = Path(raw).expanduser().resolve()

            if not cand.exists() or not cand.is_dir():
                output_fn(f"目录不存在或不是文件夹: {cand}")
                continue
        except (OSError, RuntimeError) as exc:
            pending = None
            output_fn(f"无法访问路径 ({raw_display}): {type(exc).__name__}: {exc}")
            continue

        kind = classify_dataset_path_light(cand)
        if kind == "collection_root":
            entries = _list_collection_entries_light(cand)
            if not entries:
                output_fn(f"目录下未识别出可用的数据集: {cand}")
                continue
            output_fn(f"\n=== 扫描目录: {cand} (共发现 {len(entries)} 个数据集) ===")
            for idx, (ktag, name, _, desc) in enumerate(entries, start=1):
                output_fn(f"  [{idx:2d}] {ktag:11s}  {name:46s}  {desc}")
            sel = input_fn(f"\n请选择数据集编号 [1-{len(entries)}]（r 重输路径 / b 返回主菜单）: ").strip().lower()
            if sel in ("b", "q"):
                return
            if sel == "r":
                continue
            if sel.isdigit() and 1 <= int(sel) <= len(entries):
                pending = entries[int(sel) - 1][2]
                continue
            output_fn("无效编号，请重新选择。")
            pending = cand
            continue

        if kind in ("raw_single_episode", "raw_dataset"):
            max_samples: int | None = 60
            if kind == "raw_dataset":
                mode_ans = input_fn("检测到多集原始数据：回车快速均匀抽样 (每集<=60帧)，或输入 f 全量扫描所有帧: ").strip().lower()
                if mode_ans == "f":
                    max_samples = None
            try:
                output_fn(inspect_raw_pika_grippers(cand, gm, max_samples_per_episode=max_samples))
            except Exception as exc:
                output_fn(f"抽检原始数据失败: {type(exc).__name__}: {exc}")
            return

        if kind == "lerobot_v3":
            try:
                output_fn(inspect_lerobot_v3_grippers(cand, gm))
            except Exception as exc:
                output_fn(f"抽检 LeRobot v3 数据集失败: {type(exc).__name__}: {exc}")
            return

        output_fn(
            f"未能识别目录结构: {cand}\n"
            f"请确认目录包含 {LEFT_GRIPPER_CHANNEL}（单集）、episode*（原始数据集）或 meta/info.json（LeRobot v3）。"
        )


def run_interactive_session(
    *,
    config_path: Path | str = DEFAULT_GRIPPER_CONFIG_PATH,
    initial_dataset: Path | None = None,
    input_fn: InputFn | None = None,
    output_fn: OutputFn | None = None,
) -> int:
    """运行 ``gripper_mapping`` 交互式终端会话主循环。"""
    in_fn: InputFn = builtins.input if input_fn is None else input_fn
    out_fn: OutputFn = builtins.print if output_fn is None else output_fn
    cfg = load_gripper_config(config_path)
    gm = build_gripper_mapper(cfg)
    out_fn(format_banner(cfg, gm))

    if initial_dataset is not None:
        _run_dataset_inspect_submenu(gm, initial_path=initial_dataset, input_fn=in_fn, output_fn=out_fn)

    while True:
        out_fn(
            "\n请选择操作:\n"
            "  [1] 查看 4 点标定分段斜率、5 个可心算黄金锚点表（含旧比例映射偏差对比）& 全量程速查表\n"
            "  [2] 交互式双向换算器（Pika/Policy 开度 mm/m ↔ AutoLife 电机角 deg ↔ C1 gripper_01）\n"
            "  [3] 三段式全链路流转模拟（Pika 落盘 -> AutoLife 观测编码 -> C1 步长限幅多步下发）\n"
            "  [4] 一键运行离线 7 项确定性自检（单调性 / 黄金锚点 / float32 ULP / 过冲容差 / C1 & 310 真机快照）\n"
            "  [5] 本地数据集夹爪通道抽检（支持 Pika 原始数据 / LeRobot v3 Parquet / 自动识别旧 [0,1] 产物）\n"
            "  [6] 重新加载或切换夹爪标定配置文件（YAML / JSON）\n"
            "  [7] 实机联动随动对账测试（工作站 Pika 传感器 -> SSH -> AutoLife 310 + 10s 快捷键锁存 + 卡尺误差）\n"
            "  [0] 退出"
        )
        act = in_fn("请输入选项编号: ").strip().lower()
        if act == "1":
            out_fn(format_calibration_and_anchor_tables(gm))
        elif act == "2":
            _run_converter_submenu(gm, input_fn=in_fn, output_fn=out_fn)
        elif act == "3":
            _run_pipeline_sim_submenu(cfg, gm, input_fn=in_fn, output_fn=out_fn)
        elif act == "4":
            ok, items = run_offline_self_checks(cfg, gm)
            out_fn(format_self_check_report(ok, items))
        elif act == "5":
            _run_dataset_inspect_submenu(gm, input_fn=in_fn, output_fn=out_fn)
        elif act == "6":
            raw_cfg = _clean_user_path(
                in_fn(f"请输入标定 YAML/JSON 路径（直接回车重载当前 {cfg.source_path}，输入 b 取消）: ")
            )
            if raw_cfg.lower() == "b":
                continue
            try:
                target_cfg = cfg.source_path if not raw_cfg else Path(raw_cfg).expanduser().resolve()
                cfg = load_gripper_config(target_cfg)
                gm = build_gripper_mapper(cfg)
                out_fn("\n已成功加载标定配置:")
                out_fn(format_banner(cfg, gm))
            except Exception as exc:
                out_fn(f"加载配置失败（保持原配置不变）: {type(exc).__name__}: {exc}")
        elif act == "7":
            from gripper_mapping.live_tester import run_interactive_live_test_wizard

            run_interactive_live_test_wizard(cfg, gm, input_fn=in_fn, output_fn=out_fn)
        elif act in ("0", "q", "quit", "exit"):
            out_fn("已退出 Gripper Mapping 交互式验算工具。")
            return 0
        else:
            out_fn("无效选项，请输入 0-7。")


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Interactive terminal verifier and converter for gripper_mapping (1:1 physical opening in meters)."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_GRIPPER_CONFIG_PATH,
        help="Path to gripper_mapping.yaml (or custom YAML/JSON override).",
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=None,
        help="Optional dataset directory to inspect first before entering the interactive menu.",
    )
    parser.add_argument(
        "--self-check",
        action="store_true",
        help="Run the 7 deterministic offline self-checks non-interactively and exit (0=PASS, 1=FAIL).",
    )
    parser.add_argument(
        "--show-table",
        action="store_true",
        help="Print calibration slopes, golden anchors (with legacy error diff), and lookup table, then exit.",
    )
    parser.add_argument(
        "--inspect",
        type=Path,
        default=None,
        help="Non-interactively inspect gripper channels of a Pika raw episode/dataset or LeRobot v3 dataset and exit.",
    )
    parser.add_argument(
        "--live-test",
        action="store_true",
        help="Launch the interactive Pika -> AutoLife 310 live hardware test wizard directly.",
    )
    parser.add_argument(
        "--mock-live",
        action="store_true",
        help="Run the live test wizard with mock Pika & mock AutoLife servo backends (offline rehearsal).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    try:
        if args.live_test or args.mock_live:
            from gripper_mapping.live_tester import run_interactive_live_test_wizard

            cfg = load_gripper_config(args.config)
            gm = build_gripper_mapper(cfg)
            print(format_banner(cfg, gm))
            return run_interactive_live_test_wizard(cfg, gm, mock_hardware=bool(args.mock_live))

        if args.self_check or args.show_table or args.inspect is not None:
            cfg = load_gripper_config(args.config)
            gm = build_gripper_mapper(cfg)
            print(format_banner(cfg, gm))
            exit_code = 0
            if args.show_table:
                print(format_calibration_and_anchor_tables(gm))
            if args.self_check:
                ok, items = run_offline_self_checks(cfg, gm)
                print(format_self_check_report(ok, items))
                if not ok:
                    exit_code = 1
            if args.inspect is not None:
                p = args.inspect.expanduser()
                kind = classify_dataset_path_light(p)
                try:
                    if kind in ("raw_single_episode", "raw_dataset"):
                        print(inspect_raw_pika_grippers(p, gm))
                    elif kind == "lerobot_v3":
                        print(inspect_lerobot_v3_grippers(p, gm))
                    elif kind == "collection_root":
                        p_res = p.resolve()
                        entries = _list_collection_entries_light(p_res)
                        print(f"\n=== 扫描目录: {p_res} (共发现 {len(entries)} 个数据集) ===")
                        for idx, (ktag, name, _, desc) in enumerate(entries, start=1):
                            print(f"  [{idx:2d}] {ktag:11s}  {name:46s}  {desc}")
                    else:
                        print(f"未能识别的数据集目录: {p}", file=sys.stderr)
                        return 2
                except Exception as exc:
                    print(f"抽检数据集失败 ({p}): {type(exc).__name__}: {exc}", file=sys.stderr)
                    return 2
            return exit_code

        return run_interactive_session(
            config_path=args.config,
            initial_dataset=args.input,
        )
    except (KeyboardInterrupt, EOFError):
        print("\n已中断并退出。")
        return 130


__all__ = [
    "SelfCheckItem",
    "build_arg_parser",
    "classify_dataset_path_light",
    "convert_single_value",
    "format_banner",
    "format_calibration_and_anchor_tables",
    "format_self_check_report",
    "inspect_lerobot_v3_grippers",
    "inspect_raw_pika_grippers",
    "main",
    "run_interactive_session",
    "run_offline_self_checks",
    "simulate_three_stage_pipeline",
]


if __name__ == "__main__":
    raise SystemExit(main())
