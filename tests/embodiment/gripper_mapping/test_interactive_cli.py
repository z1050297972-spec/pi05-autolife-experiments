"""``gripper_mapping/interactive_cli.py`` 交互会话与非交互验算回归测试。"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterator

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import yaml

from gripper_mapping import (
    AutolifeGripperConfig,
    DEFAULT_GRIPPER_CONFIG_PATH,
    GripperMappingConfig,
    PikaGripperConfig,
    build_gripper_mapper,
    load_gripper_config,
)
from gripper_mapping.interactive_cli import (
    classify_dataset_path_light,
    convert_single_value,
    inspect_lerobot_v3_grippers,
    main,
    run_interactive_session,
    run_offline_self_checks,
    simulate_three_stage_pipeline,
)


def _make_scripted_io(inputs: list[str]) -> tuple[callable, callable, list[str]]:
    it: Iterator[str] = iter(inputs)
    outputs: list[str] = []

    def _in(prompt: str) -> str:
        outputs.append(prompt)
        return next(it)

    def _out(msg: str) -> None:
        outputs.append(str(msg))

    return _in, _out, outputs


def _write_synthetic_raw_dataset(root: Path) -> Path:
    ds_dir = root / "raw_demo"
    for ep_idx, vals in enumerate(((0.0, 0.045, 0.0967), (0.0225, 0.0525, 0.0900))):
        ep_dir = ds_dir / f"episode{ep_idx}"
        for side in ("pika_l", "pika_r"):
            ch = ep_dir / "gripper" / "encoder" / side
            ch.mkdir(parents=True, exist_ok=True)
            (ch / "sync.txt").write_text("ignored\n", encoding="utf-8")
            for f_idx, dist_m in enumerate(vals):
                ts = 1700000000000000000 + f_idx * 33333333
                (ch / f"{ts}.json").write_text(json.dumps({"distance": dist_m}), encoding="utf-8")
    return ds_dir


def _write_synthetic_lerobot_dataset(
    root: Path,
    name: str,
    *,
    gripper_vals: list[float],
    declare_meter_unit: bool,
) -> Path:
    ds_dir = root / name
    meta_dir = ds_dir / "meta"
    data_dir = ds_dir / "data" / "chunk-000"
    meta_dir.mkdir(parents=True, exist_ok=True)
    data_dir.mkdir(parents=True, exist_ok=True)

    (meta_dir / "info.json").write_text(json.dumps({"codebase_version": "v3.0", "total_episodes": 1}), encoding="utf-8")
    deploy_meta: dict[str, object] = {"action_semantics": "canonical_e_star_20d"}
    if declare_meter_unit:
        deploy_meta["gripper_unit"] = "m"
    (meta_dir / "autolife_deploy_meta.json").write_text(json.dumps(deploy_meta), encoding="utf-8")

    n = len(gripper_vals)
    states = np.zeros((n, 20), dtype=np.float32)
    actions = np.zeros((n, 20), dtype=np.float32)
    states[:, 9] = gripper_vals
    states[:, 19] = gripper_vals
    actions[:, 9] = gripper_vals
    actions[:, 19] = gripper_vals

    tbl = pa.table(
        {
            "observation.state": [row.tolist() for row in states],
            "action": [row.tolist() for row in actions],
            "episode_index": np.zeros(n, dtype=np.int64),
            "index": np.arange(n, dtype=np.int64),
        }
    )
    pq.write_table(tbl, data_dir / "file-000.parquet")
    return ds_dir


def test_full_interactive_menu_flow_and_custom_yaml_reload(tmp_path: Path) -> None:
    col_root = tmp_path / "collections"
    raw_ds = _write_synthetic_raw_dataset(col_root)
    v3_meter_ds = _write_synthetic_lerobot_dataset(
        col_root, "v3_new_meter", gripper_vals=[0.0, 0.045, 0.0967], declare_meter_unit=True
    )
    v3_legacy_ds = _write_synthetic_lerobot_dataset(
        col_root, "v3_old_01", gripper_vals=[0.0, 0.5, 1.0], declare_meter_unit=False
    )

    assert classify_dataset_path_light(col_root) == "collection_root"
    assert classify_dataset_path_light(raw_ds) == "raw_dataset"
    assert classify_dataset_path_light(raw_ds / "episode0") == "raw_single_episode"
    assert classify_dataset_path_light(v3_meter_ds) == "lerobot_v3"

    raw_yaml = yaml.safe_load(DEFAULT_GRIPPER_CONFIG_PATH.read_text(encoding="utf-8"))
    raw_yaml["pika"]["gripper"] = {"min_open_m": 0.0, "max_open_m": 0.080}
    raw_yaml["autolife"]["gripper"] = {
        "motor_min_deg": 0.0,
        "motor_max_deg": 300.0,
        "encoder_overshoot_tol_deg": 3.0,
        "calibration_knots_deg_m": [[0.0, 0.090], [300.0, 0.0]],
    }
    custom_yaml = tmp_path / "custom_gripper.yaml"
    custom_yaml.write_text(yaml.safe_dump(raw_yaml), encoding="utf-8")

    scripted_inputs = [
        "invalid_menu",  # 非法主菜单输入重试
        "1",  # [1] 标定斜率、黄金锚点表与速查表
        "2",  # [2] 进入双向换算器
        "1",  # 子模式 1: mm
        "bad_float",  # 非法数值重试
        "0 45 96.7 110",  # 含正常、饱和与超 Pika 量程
        "b",  # 返回量纲选择
        "3",  # 子模式 3: AutoLife 电机角 deg
        "175 -4 370",  # 标准角、容差内过冲角、超容差角
        "b",
        "4",  # 子模式 4: C1 gripper_01
        "0.5 1.2",
        "b",
        "b",  # 退出换算器回主菜单
        "3",  # [3] 三段式全链路与 C1 多步限幅模拟
        "0.0",  # 当前 0° (满开 90mm)
        "0.0",  # 目标全闭 0mm
        "0.30",  # 单步最大变化率 0.30 -> 分 4 步到位
        "4",  # [4] 7 项离线自检
        "5",  # [5] 数据集抽检 -> 选集合根目录下的 raw_demo
        str(col_root),
        "1",  # 按字典序: [1] raw_demo, [2] v3_new_meter, [3] v3_old_01
        "f",  # 全量帧扫描
        "5",  # 再次进入 [5] 抽检新版米制 LeRobot v3
        str(v3_meter_ds),
        "5",  # 再次进入 [5] 抽检旧版 [0,1] LeRobot v3 告警
        str(v3_legacy_ds),
        "6",  # [6] 切换配置 -> 先故意输错路径测试恢复，再加载 custom_yaml
        str(tmp_path / "missing.yaml"),
        "6",
        str(custom_yaml),
        "4",  # 自定义 2 点标定表下自检同样必须 PASS
        "0",  # [0] 退出
    ]
    in_fn, out_fn, logs = _make_scripted_io(scripted_inputs)
    rc = run_interactive_session(input_fn=in_fn, output_fn=out_fn)
    assert rc == 0

    joined = "\n".join(logs)
    assert "175.00° OK" in joined  # 45.0 mm -> 175.0° 黄金锚点命中
    assert "+3.12mm" in joined  # 45.0 mm 新旧映射偏差对比展示
    assert "自然饱和至 90.0 mm / 0.0°" in joined
    assert "Fail-Closed 拒收" in joined
    assert "STEADY_TARGET (到位)" in joined
    assert "ALL PASSED (离线软件与标定闭环 100% 通过)" in joined
    assert 'PASS — 新版 1:1 物理米制契约 ("gripper_unit": "m")' in joined
    assert "WARN — 检测到旧版 [0, 1] 归一化产物!" in joined
    assert "当前为自定义标定表，跳过出厂快照基线比对" in joined


def test_noninteractive_cli_flags_and_interrupt(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    raw_ds = _write_synthetic_raw_dataset(tmp_path)

    assert main(["--self-check", "--show-table"]) == 0
    out_check = capsys.readouterr().out
    assert "ALL PASSED" in out_check
    assert "黄金核对锚点实时验算" in out_check

    assert main(["--inspect", str(raw_ds)]) == 0
    out_insp = capsys.readouterr().out
    assert "Pika 原始夹爪编码器抽检报告" in out_insp
    assert "96.70 mm -> 0.09670 m ->   0.00° ->  90.00 mm" in out_insp

    bad_dir = tmp_path / "empty_unknown"
    bad_dir.mkdir()
    assert main(["--inspect", str(bad_dir)]) == 2

    cfg = load_gripper_config()
    gm = build_gripper_mapper(cfg)
    ok_no_snap, items_no_snap = run_offline_self_checks(cfg, gm, snapshot_path=tmp_path / "no_snap.json")
    assert ok_no_snap is True
    assert all(it.status == "PASS" for it in items_no_snap)

    monkeypatch.setattr("builtins.input", lambda _: (_ for _ in ()).throw(EOFError()))
    assert main([]) == 130


def test_gripper_inspection_validates_full_width_and_preserves_nulls(tmp_path: Path) -> None:
    data = tmp_path / "data"
    data.mkdir()
    mapper = build_gripper_mapper()
    for width in (19, 21):
        invalid = pa.table({"observation.state": [[0.0] * width], "action": [[0.0] * 20]})
        pq.write_table(invalid, data / "file.parquet")
        with pytest.raises(ValueError, match="20"):
            inspect_lerobot_v3_grippers(tmp_path, mapper)
    row = [0.0] * 19 + [None]
    pq.write_table(pa.table({"observation.state": [row], "action": [[0.0] * 20]}), data / "file.parquet")
    assert "FAIL — Parquet 夹爪列包含 1 个" in inspect_lerobot_v3_grippers(tmp_path, mapper)


def test_review_edge_cases_symlink_loops_nan_parquet_and_custom_ranges(tmp_path: Path) -> None:
    # 1. 软链环不触发 RecursionError，且仅含右爪 pika_r 的单集正常识别
    loop_dir = tmp_path / "loop_root"
    loop_dir.mkdir()
    (loop_dir / "self_link").symlink_to(loop_dir)
    assert classify_dataset_path_light(loop_dir) == "unknown"

    right_only_ep = tmp_path / "right_only_ep"
    (right_only_ep / "gripper" / "encoder" / "pika_r").mkdir(parents=True)
    assert classify_dataset_path_light(right_only_ep) == "raw_single_episode"

    # 2. convert_single_value 严格拒绝 bool/NaN/Inf，且在 pika.max < autolife.max 时不截断 20D 策略状态
    custom_cfg = GripperMappingConfig(
        source_path=tmp_path / "narrow.yaml",
        pika_gripper=PikaGripperConfig(min_open_m=0.005, max_open_m=0.080),
        autolife_gripper=AutolifeGripperConfig(
            motor_min_deg=10.0,
            motor_max_deg=720.0,
            encoder_overshoot_tol_deg=2.0,
            calibration_knots_deg_m=((10.0, 0.090), (720.0, 0.010)),
        ),
    )
    gm_custom = build_gripper_mapper(custom_cfg)
    for bad in (True, False, float("nan"), float("inf")):
        for m_kind in ("mm", "m", "deg", "c1_01"):
            with pytest.raises((ValueError, TypeError)):
                convert_single_value(gm_custom, m_kind, bad)  # type: ignore[arg-type]

    # 6.0 mm < autolife.min_open_mm=10.0 mm -> 标注下界钳位；c1_01=1.0 -> 还原 0.090000 m 而非被 Pika 0.080 m 截断
    low_txt = convert_single_value(gm_custom, "mm", 6.0)
    assert "低于 AutoLife 下界 10.0 mm" in low_txt
    c1_txt = convert_single_value(gm_custom, "c1_01", 1.0)
    assert "还原 20D 状态: 0.090000 m" in c1_txt

    # 3. 浮点窄区间 [0.2°, 0.8°] 与超 [0, 360]° 多圈舵机配置自检全部通过（自定义标定表跳过出厂快照基线）
    narrow_float_cfg = GripperMappingConfig(
        source_path=tmp_path / "float_deg.yaml",
        pika_gripper=PikaGripperConfig(min_open_m=0.0, max_open_m=0.090),
        autolife_gripper=AutolifeGripperConfig(
            motor_min_deg=0.0,
            motor_max_deg=1.0,
            encoder_overshoot_tol_deg=0.1,
            calibration_knots_deg_m=((0.2, 0.090), (0.8, 0.0)),
        ),
    )
    ok_nf, _ = run_offline_self_checks(narrow_float_cfg, build_gripper_mapper(narrow_float_cfg))
    assert ok_nf is True

    ok_mc, items_mc = run_offline_self_checks(custom_cfg, gm_custom)
    assert ok_mc is True
    assert items_mc[-1].status == "PASS"
    assert "跳过出厂快照基线比对" in items_mc[-1].detail

    # 4. simulate_three_stage_pipeline 拒绝 0/bool 步长，且极小步长 1e-9 折叠输出不挂死/OOM
    gm_default = build_gripper_mapper()
    cfg_default = load_gripper_config()
    with pytest.raises((ValueError, TypeError)):
        simulate_three_stage_pipeline(cfg_default, gm_default, pika_teach_mm=45.0, current_motor_deg=0.0, max_step_01=0.0)
    with pytest.raises((ValueError, TypeError)):
        simulate_three_stage_pipeline(cfg_default, gm_default, pika_teach_mm=45.0, current_motor_deg=0.0, max_step_01=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="Empty feasible gripper interval"):
        simulate_three_stage_pipeline(
            cfg_default, gm_default, pika_teach_mm=0.0, current_motor_deg=0.0, max_step_01=1e-9
        )
    folded = simulate_three_stage_pipeline(
        cfg_default, gm_default, pika_teach_mm=0.0, current_motor_deg=10.0, max_step_01=1e-9
    )
    assert "已折叠中间步" in folded
    full = simulate_three_stage_pipeline(cfg_default, gm_default, pika_teach_mm=96.7, current_motor_deg=175.0)
    assert "10.000°" in full.splitlines()[-1] and "87.500 mm" in full.splitlines()[-1]
    assert "STEADY_TARGET" in full.splitlines()[-1]

    # 5. LeRobot v3 伪造 "gripper_unit": "m" + [0,1] 数据、含 NaN/空分片、布尔列均被拦截或标为 FAIL
    mislabeled_ds = _write_synthetic_lerobot_dataset(
        tmp_path, "v3_mislabeled_m", gripper_vals=[0.0, 0.5, 1.0], declare_meter_unit=True
    )
    rep_mis = inspect_lerobot_v3_grippers(mislabeled_ds, gm_default)
    assert 'FAIL — 元数据声明 "gripper_unit": "m"，但夹爪值域' in rep_mis

    nan_ds = _write_synthetic_lerobot_dataset(
        tmp_path, "v3_with_nan", gripper_vals=[0.01, float("nan"), 0.05], declare_meter_unit=True
    )
    # 额外写入一个 0 行空分片验证跳过不崩溃
    empty_tbl = pa.table(
        {
            "observation.state": pa.array([], type=pa.list_(pa.float32(), 20)),
            "action": pa.array([], type=pa.list_(pa.float32(), 20)),
        }
    )
    pq.write_table(empty_tbl, nan_ds / "data" / "chunk-000" / "file-001-empty.parquet")
    rep_nan = inspect_lerobot_v3_grippers(nan_ds, gm_default)
    assert "FAIL — Parquet 夹爪列包含" in rep_nan

    bool_ds = tmp_path / "v3_bool_col"
    (bool_ds / "meta").mkdir(parents=True)
    (bool_ds / "data").mkdir(parents=True)
    (bool_ds / "meta" / "info.json").write_text("{}", encoding="utf-8")
    bool_tbl = pa.table(
        {
            "observation.state": [[True] * 20],
            "action": [[False] * 20],
        }
    )
    pq.write_table(bool_tbl, bool_ds / "data" / "file-000.parquet")
    assert main(["--inspect", str(bool_ds)]) == 2

    # 6. Python 3.12+ ENAMETOOLONG / OSError 路径输入在 [5]、[6] 与自检快照中均被安全拦截不击穿会话
    too_long_path = "/" + ("a" * 5000)
    ok_long_snap, items_long_snap = run_offline_self_checks(cfg_default, gm_default, snapshot_path=Path(too_long_path))
    assert ok_long_snap is False
    assert items_long_snap[-1].status == "FAIL"

    bad_snap = tmp_path / "corrupt_snap.json"
    bad_snap.write_text("{not_valid_json", encoding="utf-8")
    ok_bad_snap, items_bad_snap = run_offline_self_checks(cfg_default, gm_default, snapshot_path=bad_snap)
    assert ok_bad_snap is False
    assert items_bad_snap[-1].status == "FAIL"

    in_oserr, out_oserr, logs_oserr = _make_scripted_io(["5", too_long_path, "b", "6", too_long_path, "0"])
    assert run_interactive_session(input_fn=in_oserr, output_fn=out_oserr) == 0
    joined_oserr = "\n".join(logs_oserr)
    assert "无法访问路径" in joined_oserr
    assert "加载配置失败" in joined_oserr


