#!/usr/bin/env python3
"""Stage 2.2 自动化单元测试与回归测试：AutoLife 310 URDF+STL 平移提取、Pika 驱动核验与 3D 定点旋转标定。"""

from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

STAGE_2_DIR = Path(__file__).resolve().parent
if str(STAGE_2_DIR) not in sys.path:
    sys.path.insert(0, str(STAGE_2_DIR))

import stage_2_1_orientation as s21  # noqa: E402
import stage_2_2_translation as s22  # noqa: E402


def test_autolife_urdf_stl_translation_precision_and_symmetry() -> None:
    res = s22.compute_autolife_translation_offsets()
    assert res["onboard_sha256_all_matched"] is True
    assert res["left_right_symmetric_within_0_5mm"] is True
    assert res["left_right_diff_mm"] < 0.25

    for side in ("left", "right"):
        arm = res["arms"][side]
        tw = np.asarray(arm["t_robot_from_canonical_m"]) * 1000.0
        tc = np.asarray(arm["t_in_canonical_dirs_m"]) * 1000.0
        # 接触面中点精确位于 +229.08 mm 前，-30.35 mm 侧偏（腕系 -Z = 规范系 -Y），竖直近似 0
        assert abs(tw[0] - 229.08) < 0.05
        assert abs(tw[1]) < 0.25
        assert abs(tw[2] - (-30.35)) < 0.05
        # 验证 R_{robot<-E*}^T @ t_wrist == t_canon
        assert np.allclose(s21.R_AUTOLIFE_FROM_CANONICAL.T @ tw, tc, atol=1e-9)
        # 闭合残余间隙 < 0.001 mm，接触面面积约 463.29 mm²，前后长 25.00 mm
        assert abs(arm["closed_state"]["residual_gap_mm"]) < 1e-3
        assert abs(arm["contact_pad_geometry"]["length_x_mm"] - 25.0) < 0.05
        assert abs(arm["contact_pad_geometry"]["area_per_finger_mm2"] - 463.29) < 0.5
        # distal_tip 距 pad_bbox_center 精确差 12.500 mm
        assert abs(arm["references"]["pad_bbox_center"]["setback_from_distal_tip_mm"] - 12.5) < 0.02
        # 四连杆张开曲线：0 -> 10 mm 经过四连杆死点（约 +0.06 mm 极值），从 10 mm 到 90 mm 严格单调回缩至约 -18.08 mm
        xs = [pt["pad_bbox_x_mm"] for pt in arm["opening_curve"]]
        assert abs(xs[1] - xs[0]) < 0.15
        assert all(xs[i] > xs[i + 1] for i in range(1, len(xs) - 1))
        assert abs(arm["open_90mm_state"]["x_retraction_vs_closed_mm"] - (-18.089)) < 0.05
        # 忽略 -30.35 mm 侧偏时绕 Z 转 90° 甩偏误差 = sqrt(2) * 30.35 ≈ 42.92 mm
        assert abs(arm["lever_arm_90deg_yaw_error_if_ignored_mm"]["ignore_lateral_eccentricity_only"] - 42.92) < 0.05


def test_pika_driver_binary_constants_verified() -> None:
    info = s22.inspect_pika_driver_offset()
    assert info["binary_exists"] is True
    assert info["constants_verified_in_binary"] is True
    assert info["multiplication_order_verified_in_binary"] is True
    assert info["expected_trans_m"] == [0.172, 0.0, -0.076]
    assert info["pika_linear_rail_x_retraction_mm"] == 0.0
    # 校验反汇编顺序检查会拒绝 M_trans 与 M_rot 乘序颠倒的构造样例
    good_asm = (
        "lea 0x480(%rax),%rbx\nlea 0x400(%rax),%rdx\nmov %rdx,%rsi\ncall ::operator*<\n"
        "mov %rbx,%rdx\ncall ::operator*<\n"
    )
    reversed_asm = (
        "lea 0x480(%rax),%rbx\nlea 0x400(%rax),%rdx\nmov %rbx,%rsi\ncall ::operator*<\n"
        "mov %rdx,%rdx\ncall ::operator*<\n"
    )
    assert s22._verify_publish_pose_mul_order(good_asm) is True
    assert s22._verify_publish_pose_mul_order(reversed_asm) is False


def test_pivot_calibration_exact_noiseless_recovery_and_setback() -> None:
    t_true = np.array([0.0213, -0.0047, 0.0089], dtype=np.float64)
    p_pivot = np.array([-0.32, 0.61, 1.12], dtype=np.float64)
    n = 120
    ts = np.linspace(0.0, 6.0, n)
    rots = np.array(
        [
            s21.rpy_to_rotmat(
                math.radians(30.0 * math.sin(1.1 * t)),
                math.radians(25.0 * math.cos(0.8 * t)),
                math.radians(35.0 * math.sin(0.6 * t + 0.5)),
            )
            for t in ts
        ]
    )
    pos = np.array([p_pivot - R @ t_true for R in rots])

    res = s22.solve_pivot_calibration(
        pos, rots, timestamps=ts, pivot_point_name="distal_tip", tip_to_canonical_setback_m=0.0125
    )
    assert res["status"] == "PASS"
    assert res["observable_3axis"] is True
    assert np.allclose(res["t_pika_from_pivot_point_m"], t_true, atol=1e-12)
    assert np.allclose(res["t_pika_from_canonical_m"], t_true - np.array([0.0125, 0.0, 0.0]), atol=1e-12)
    assert np.allclose(res["p_pivot_world_m"], p_pivot, atol=1e-12)
    assert res["residuals_mm"]["rms"] < 1e-9
    assert res["stability_mm"]["chronological_pivot_slip"] < 1e-9


def test_pivot_calibration_robust_to_25_percent_gross_jumps() -> None:
    res, _, _ = s22.run_synthetic_pivot_benchmark(
        true_residual_m=(0.0185, -0.0024, -0.0072),
        n_frames=320,
        pos_noise_std_m=0.0004,
        rot_noise_std_deg=0.15,
        outlier_fraction=0.25,
        seed=7,
    )
    # 即使 25% 帧突发 60~120 mm 定位跳变，仍需恢复误差 < 0.5 mm 且给出合理内点比
    assert res["estimation_error_mm"] < 0.5
    assert res["residuals_mm"]["rms"] < 1.5
    assert 0.70 <= res["inlier_ratio"] <= 0.78
    assert res["raw_driver_origin_scatter_mm"]["reduction_factor"] > 5.0


def test_pivot_calibration_rejects_1axis_degeneracy_and_hand_slip() -> None:
    t_true = np.array([0.020, 0.005, -0.010], dtype=np.float64)
    p_pivot = np.array([0.4, 0.2, 0.8], dtype=np.float64)
    n = 100
    ts = np.linspace(0.0, 5.0, n)

    # 1) 纯单轴旋转（仅绕 Z 轴偏航）：t_z 数学不可观，必须判 FAIL
    rots_1d = np.array([s21.rpy_to_rotmat(0.0, 0.0, math.radians(40.0 * math.sin(t))) for t in ts])
    pos_1d = np.array([p_pivot - R @ t_true for R in rots_1d])
    res_1d = s22.solve_pivot_calibration(pos_1d, rots_1d, timestamps=ts)
    assert res_1d["observable_3axis"] is False
    assert res_1d["excitation_eigvals"][2] < 1e-9
    assert res_1d["status"] == "FAIL"

    # 2) 前后半程定点在桌面滑移 8 mm：必须被时序滑移门禁拦截并判 FAIL
    rots_3d = np.array(
        [
            s21.rpy_to_rotmat(
                math.radians(30.0 * math.sin(1.2 * t)),
                math.radians(25.0 * math.cos(0.9 * t)),
                math.radians(35.0 * math.sin(0.7 * t)),
            )
            for t in ts
        ]
    )
    pos_slip = np.empty((n, 3), dtype=np.float64)
    for i, R in enumerate(rots_3d):
        c = p_pivot if i < n // 2 else p_pivot + np.array([0.008, 0.0, 0.0])
        pos_slip[i] = c - R @ t_true
    res_slip = s22.solve_pivot_calibration(pos_slip, rots_3d, timestamps=ts)
    # 联合拟合吸收约 3 mm，前后半程残余定点滑移仍 > 4 mm（远超 2.5 mm FAIL 门槛）
    assert res_slip["stability_mm"]["chronological_pivot_slip"] > 4.0
    assert res_slip["status"] == "FAIL"


    # 3) 中途往返三角滑移（5 mm 世界 Y 漂移后回到起点）：360 帧必须判 FAIL，20 帧下限必须拒绝 PASS（且干净 20 帧正常 PASS）
    res_clean20, pos20, rot20 = s22.run_synthetic_pivot_benchmark(n_frames=20, outlier_fraction=0.0, seed=42)
    assert res_clean20["status"] == "PASS" and res_clean20["stability_mm"]["slip_window_count"] == 5
    pos20_tri = pos20.copy()
    pos20_tri[:, 1] += 0.005 * (1.0 - np.abs(np.linspace(-1.0, 1.0, 20)))
    res20_tri = s22.solve_pivot_calibration(pos20_tri, rot20)
    assert res20_tri["stability_mm"]["chronological_pivot_slip"] > 2.0
    assert res20_tri["status"] != "PASS"

    _, pos360, rot360 = s22.run_synthetic_pivot_benchmark(n_frames=360, outlier_fraction=0.0, seed=42)
    pos360_tri = pos360.copy()
    pos360_tri[:, 1] += 0.005 * (1.0 - np.abs(np.linspace(-1.0, 1.0, 360)))
    res360_tri = s22.solve_pivot_calibration(pos360_tri, rot360)
    assert res360_tri["stability_mm"]["slip_window_count"] == 6
    assert res360_tri["stability_mm"]["chronological_pivot_slip"] > 2.5
    assert res360_tri["status"] == "FAIL"


def test_pivot_calibration_invalid_inputs_fail_fast(tmp_path: Path) -> None:
    good_pos = np.zeros((25, 3), dtype=np.float64)
    good_rot = np.repeat(np.eye(3)[None, :, :], 25, axis=0)
    # 帧数不足
    with pytest.raises(ValueError):
        s22.solve_pivot_calibration(good_pos[:5], good_rot[:5])
    # 非 SO(3) 反射矩阵
    bad_rot = good_rot.copy()
    bad_rot[0] = np.diag([1.0, 1.0, -1.0])
    with pytest.raises(ValueError):
        s22.solve_pivot_calibration(good_pos, bad_rot)
    # NaN 坐标
    bad_pos = good_pos.copy()
    bad_pos[3, 1] = float("nan")
    with pytest.raises(ValueError):
        s22.solve_pivot_calibration(bad_pos, good_rot)
    # 倒退时间戳
    ts_bad = np.linspace(0.0, 1.0, 25)
    ts_bad[10] = ts_bad[9] - 0.1
    with pytest.raises(ValueError):
        s22.solve_pivot_calibration(good_pos, good_rot, timestamps=ts_bad)
    # 布尔坐标与布尔时间戳必须被捕捉加载器和目录加载器拒绝（禁止静默变成 0.0 / 1.0）
    bool_json = tmp_path / "bool_pos.json"
    bool_json.write_text(
        json.dumps({"poses": [{"t": 0.0, "position": [False, False, False], "quat_xyzw": [0.0, 0.0, 0.0, 1.0]}]}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError):
        s22.load_pivot_capture_with_metadata(bool_json)
    bool_ts_json = tmp_path / "bool_ts.json"
    bool_ts_json.write_text(
        json.dumps({"poses": [{"t": True, "position": [0.0, 0.0, 0.0], "quat_xyzw": [0.0, 0.0, 0.0, 1.0]}]}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError):
        s22.load_pivot_capture_with_metadata(bool_ts_json)
    bad_dir = tmp_path / "bad_pose_dir"
    bad_dir.mkdir()
    (bad_dir / "1797600000.0.json").write_text(
        json.dumps({"x": False, "y": 0.0, "z": 0.0, "roll": 0.0, "pitch": 0.0, "yaw": 0.0}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError):
        s22.load_pika_pose_dir(bad_dir)


def test_calibrate_pika_pivot_cli_pose_dir_and_json_roundtrip(tmp_path: Path) -> None:
    cli = STAGE_2_DIR / "calibrate_pika_pivot.py"
    t_true = np.array([0.015, -0.003, 0.006], dtype=np.float64)
    p_pivot = np.array([0.5, 0.1, 0.9], dtype=np.float64)
    pose_dir = tmp_path / "pika_l"
    pose_dir.mkdir()
    json_records = []
    for i in range(60):
        tau = i * 0.05
        r, p, y = 0.5 * math.sin(1.2 * tau), 0.45 * math.cos(0.9 * tau), 0.6 * math.sin(0.7 * tau + 0.4)
        R = s21.rpy_to_rotmat(r, p, y)
        pos = p_pivot - R @ t_true
        t_stamp = 1797600000.0 + tau
        (pose_dir / f"{t_stamp:.6f}.json").write_text(
            json.dumps({"x": pos[0], "y": pos[1], "z": pos[2], "roll": r, "pitch": p, "yaw": y}),
            encoding="utf-8",
        )
        json_records.append({"t": t_stamp, "position": pos.tolist(), "quat_xyzw": s21.rotmat_to_quat_xyzw(R).tolist()})

    out_dir_json = tmp_path / "out_dir.json"
    r1 = subprocess.run(
        [sys.executable, str(cli), "--side", "left", "--pose-dir", str(pose_dir), "--out-json", str(out_dir_json)],
        capture_output=True,
        text=True,
    )
    assert r1.returncode == 0, r1.stderr + r1.stdout
    d1 = json.loads(out_dir_json.read_text(encoding="utf-8"))
    assert d1["status"] == "PASS"
    assert np.allclose(d1["t_pika_from_pivot_point_m"], t_true, atol=1e-9)
    assert np.allclose(d1["t_pika_from_canonical_m"], t_true - np.array([0.0125, 0.0, 0.0]), atol=1e-9)

    # 1) 带 side + pivot_point 元数据的捕捉 JSON：回放时自动遵守 pad_bbox_center（不重复扣 -12.5 mm）
    cap_json = tmp_path / "capture_pad_right.json"
    cap_json.write_text(
        json.dumps({"side": "right", "pivot_point": "pad_bbox_center", "poses": json_records}),
        encoding="utf-8",
    )
    out_cap_json = tmp_path / "out_cap.json"
    r2 = subprocess.run(
        [sys.executable, str(cli), "--side", "right", "--pose-json", str(cap_json), "--out-json", str(out_cap_json)],
        capture_output=True,
        text=True,
    )
    assert r2.returncode == 0, r2.stderr + r2.stdout
    d2 = json.loads(out_cap_json.read_text(encoding="utf-8"))
    assert d2["pivot_point_name"] == "pad_bbox_center"
    assert d2["tip_to_canonical_setback_m"] == 0.0
    assert np.allclose(d2["t_pika_from_canonical_m"], t_true, atol=1e-9)

    # 2) 用左手回放右手捕捉文件，或 CLI --pivot-point 与文件元数据冲突，必须报错拒绝
    r_side_bad = subprocess.run(
        [sys.executable, str(cli), "--side", "left", "--pose-json", str(cap_json)],
        capture_output=True,
        text=True,
    )
    assert r_side_bad.returncode != 0
    r_pp_bad = subprocess.run(
        [sys.executable, str(cli), "--side", "right", "--pose-json", str(cap_json), "--pivot-point", "distal_tip"],
        capture_output=True,
        text=True,
    )
    assert r_pp_bad.returncode != 0

    # 3) --live 传入非法 duration（inf / <=0）或非有限 setback 必须在采集前直接拒绝
    for bad_args in (
        ["--side", "left", "--live", "--duration", "inf"],
        ["--side", "left", "--live", "--duration", "-2"],
        ["--side", "right", "--pose-json", str(cap_json), "--setback-mm", "nan"],
    ):
        rb = subprocess.run([sys.executable, str(cli), *bad_args], capture_output=True, text=True)
        assert rb.returncode != 0

    # 4) 单轴退化捕捉必须返回非零退出码 1
    bad_records = [
        {"t": i * 0.05, "position": [0.1, 0.2, 0.3], "rpy_rad": [0.0, 0.0, 0.5 * math.sin(i * 0.1)]}
        for i in range(40)
    ]
    bad_json = tmp_path / "bad.json"
    bad_json.write_text(json.dumps({"poses": bad_records}), encoding="utf-8")
    r3 = subprocess.run(
        [sys.executable, str(cli), "--side", "left", "--pose-json", str(bad_json)],
        capture_output=True,
        text=True,
    )
    assert r3.returncode == 1


def test_combined_report_replay_metadata_and_live_capture_contracts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import types
    import calibrate_pika_pivot as cap_cli

    # 1) 验证 stage_2_2_translation.py 联合报告回放保留 pad_bbox_center 元数据且拦截错手
    t_true = np.array([0.012, -0.002, 0.005], dtype=np.float64)
    p_pivot = np.array([0.3, 0.4, 0.9], dtype=np.float64)
    recs = []
    for i in range(60):
        tau = i * 0.05
        R = s21.rpy_to_rotmat(0.5 * math.sin(1.2 * tau), 0.45 * math.cos(0.9 * tau), 0.6 * math.sin(0.7 * tau))
        recs.append(
            {
                "t": 1797600000.0 + tau,
                "position": (p_pivot - R @ t_true).tolist(),
                "quat_xyzw": s21.rotmat_to_quat_xyzw(R).tolist(),
            }
        )
    pad_right = tmp_path / "pad_right.json"
    pad_right.write_text(
        json.dumps({"side": "right", "pivot_point": "pad_bbox_center", "poses": recs}), encoding="utf-8"
    )
    # 通过 stage_2_2_translation.py 联合 CLI 真正跑一遍 --pika-pivot-right 与冲突 --pika-pivot-left
    out_rep = tmp_path / "combined_report.json"
    out_rrd = tmp_path / "combined.rrd"
    monkeypatch.setattr(
        s22,
        "generate_stage_2_2_rerun",
        lambda *_a, **_k: {"rrd_path": str(out_rrd), "rrd_size_mb": 0.0, "frames_logged": 0},
    )
    monkeypatch.setattr(
        sys,
        "argv",
        ["stage_2_2_translation.py", "--pika-pivot-right", str(pad_right), "--out-json", str(out_rep), "--out-rrd", str(out_rrd)],
    )
    s22.main()
    rep = json.loads(out_rep.read_text(encoding="utf-8"))
    pr = rep["pika_pivot_calibration"]["right"]
    assert pr["pivot_point_name"] == "pad_bbox_center" and pr["tip_to_canonical_setback_m"] == 0.0
    assert np.allclose(pr["t_pika_from_canonical_m"], t_true, atol=1e-9)
    monkeypatch.setattr(
        sys,
        "argv",
        ["stage_2_2_translation.py", "--pika-pivot-left", str(pad_right), "--out-json", str(out_rep), "--out-rrd", str(out_rrd)],
    )
    with pytest.raises(ValueError):
        s22.main()

    # 检验 --live 采集前即拦截非正/无限 duration 与非有限 setback，且 --save-raw 正确写入 side + pivot_point
    with pytest.raises(ValueError):
        cap_cli._capture_live_pika_poses("/pika_pose_l", float("inf"))
    with pytest.raises(ValueError):
        cap_cli._capture_live_pika_poses("/pika_pose_l", -1.0)

    saved_raw = tmp_path / "saved_live_raw.json"
    with monkeypatch.context() as mp:
        mp.setattr(
            cap_cli,
            "_capture_live_pika_poses",
            lambda _topic, _dur: (
                np.array([r["t"] for r in recs]),
                np.array([r["position"] for r in recs]),
                np.array([s21.quat_xyzw_to_rotmat(r["quat_xyzw"]) for r in recs]),
                recs,
            ),
        )
        mp.setattr(
            sys,
            "argv",
            [
                "calibrate_pika_pivot.py",
                "--side",
                "right",
                "--live",
                "--duration",
                "5",
                "--pivot-point",
                "pad_bbox_center",
                "--save-raw",
                str(saved_raw),
            ],
        )
        with pytest.raises(SystemExit) as exc_info:
            cap_cli.main()
        assert exc_info.value.code == 0
    raw_obj = json.loads(saved_raw.read_text(encoding="utf-8"))
    assert raw_obj["side"] == "right" and raw_obj["pivot_point"] == "pad_bbox_center"

    # 2) 用内存 mock ROS 2 验证 _capture_live_pika_poses：倒计时后才建订阅、拒绝混用时间域
    events: list[str] = []

    def _make_msg(sec: int, nsec: int) -> Any:
        return types.SimpleNamespace(
            header=types.SimpleNamespace(stamp=types.SimpleNamespace(sec=sec, nanosec=nsec)),
            pose=types.SimpleNamespace(
                position=types.SimpleNamespace(x=0.1, y=0.2, z=0.3),
                orientation=types.SimpleNamespace(x=0.0, y=0.0, z=0.0, w=1.0),
            ),
        )

    def _run_mock(msgs: list[Any]) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[dict[str, Any]]]:
        events.clear()
        idx = {"i": 0}
        cb_holder: dict[str, Any] = {}

        class _Node:
            def __init__(self, *_a: Any, **_k: Any) -> None:
                events.append("node")

            def create_subscription(self, _t: Any, _topic: str, cb: Any, _qos: Any) -> None:
                events.append("subscribe")
                cb_holder["cb"] = cb

            def destroy_node(self) -> None:
                events.append("destroy")

        fake_rclpy = types.ModuleType("rclpy")
        fake_rclpy.init = lambda **_k: events.append("init")
        fake_rclpy.shutdown = lambda: events.append("shutdown")

        def _spin_once(_node: Any, timeout_sec: float = 0.02) -> None:
            if idx["i"] < len(msgs):
                cb_holder["cb"](msgs[idx["i"]])
                idx["i"] += 1

        fake_rclpy.spin_once = _spin_once
        fake_node_mod = types.ModuleType("rclpy.node")
        fake_node_mod.Node = _Node
        fake_qos_mod = types.ModuleType("rclpy.qos")
        fake_qos_mod.qos_profile_sensor_data = 10
        fake_geom = types.ModuleType("geometry_msgs")
        fake_geom_msg = types.ModuleType("geometry_msgs.msg")
        fake_geom_msg.PoseStamped = object

        monkeypatch.setitem(sys.modules, "rclpy", fake_rclpy)
        monkeypatch.setitem(sys.modules, "rclpy.node", fake_node_mod)
        monkeypatch.setitem(sys.modules, "rclpy.qos", fake_qos_mod)
        monkeypatch.setitem(sys.modules, "geometry_msgs", fake_geom)
        monkeypatch.setitem(sys.modules, "geometry_msgs.msg", fake_geom_msg)
        monkeypatch.setattr(cap_cli.time, "sleep", lambda _s: events.append("sleep"))
        t_seq = iter([100.0, 100.01, 100.02, 100.03, 100.5])
        monkeypatch.setattr(cap_cli.time, "monotonic", lambda: next(t_seq, 101.0))
        return cap_cli._capture_live_pika_poses("/pika_pose_l", 0.2, countdown_sec=2)

    # 倒计时 sleep 必须在 create_subscription 之前发生
    ts_m, _, _, recs_m = _run_mock([_make_msg(0, 0), _make_msg(0, 0)])
    assert events.index("sleep") < events.index("subscribe")
    assert len(recs_m) == 2 and np.all(np.diff(ts_m) >= 0.0)

    # 混合 header.stamp > 0 与 == 0 必须抛 ValueError
    with pytest.raises(ValueError):
        _run_mock([_make_msg(1700000000, 0), _make_msg(0, 0)])
