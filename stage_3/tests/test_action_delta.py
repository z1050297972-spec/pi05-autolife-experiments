#!/usr/bin/env python3
"""Stage 3 单元测试：列优先 rot6d、Gram-Schmidt、方案 A 双表示互转、加噪抗漂移、跨底座不变性与跨契约一致。"""

from __future__ import annotations

import json
import math
from pathlib import Path
import shutil
import sys
import xml.etree.ElementTree as ET

import numpy as np
import pytest
from common.action import compose_step_deltas_to_chunk_anchored
from common.contract import (
    ACTION_20D_NAMES,
    EXPECTED_ACTION_CHUNK_REPRESENTATION,
    EXPECTED_ACTION_SEMANTICS,
    EXPECTED_CHUNK_STATS_SCHEMA,
    EXPECTED_PARQUET_ACTION_STORAGE,
    EXPECTED_ROTATION_6D_ORDER,
    STATE_20D_NAMES,
)
from common.geometry import rot6d_col_major_to_rotmat, rotmat_to_rot6d_col_major, so3_orthogonality_metrics

STAGE_3_DIR = Path(__file__).resolve().parents[1]
STAGE_2_DIR = STAGE_3_DIR.parent / "stage_2"

from stage_2 import orientation as s21
from stage_2 import se3_alignment as s23
from stage_3 import action_delta as s3
from stage_3 import roundtrip_checks as s3_rt


def test_rot6d_col_major_order_gram_schmidt_and_rejections() -> None:
    # 非对称 3D 旋转，明确区分列优先 [R[:,0], R[:,1]] 与行优先 [R[0,:], R[1,:]]
    R = s21.rpy_to_rotmat(0.42, -0.71, 1.33)
    r6 = rotmat_to_rot6d_col_major(R)
    assert np.allclose(r6[0:3], R[:, 0], atol=1e-15)
    assert np.allclose(r6[3:6], R[:, 1], atol=1e-15)
    assert not np.allclose(r6[0:3], R[0, :], atol=1e-2)

    R_rec = rot6d_col_major_to_rotmat(r6)
    assert s21.geodesic_angle_deg(R, R_rec) < 1e-12
    m_clean = so3_orthogonality_metrics(R_rec)
    assert m_clean["orthogonality_fro_err"] < 1e-14 and m_clean["det_err"] < 1e-14

    # 注入显著非正交预测噪声，Gram-Schmidt 必须拉回严格 SO(3)
    rng = np.random.default_rng(7)
    for _ in range(50):
        noisy = r6 + rng.normal(0.0, 0.15, size=6)
        R_gs = rot6d_col_major_to_rotmat(noisy)
        m = so3_orthogonality_metrics(R_gs)
        assert m["orthogonality_fro_err"] < 1e-14
        assert m["det_err"] < 1e-14

    # 边界拒绝：布尔、NaN/Inf、零列、共线列（含大尺度共线列）、非法形状
    for bad in [
        [True, 0, 0, 0, 1, 0],
        np.array([1, 0, 0, 0, 1, 0], dtype=bool),
        [float("nan"), 0, 0, 0, 1, 0],
        [0.0, 0.0, 0.0, 0.0, 1.0, 0.0],
        [1.0, 0.0, 0.0, -2.5, 0.0, 0.0],
        [1.0, 2.0, 3.0, 1e8, 2e8, 3e8],
        [1e8, 2e8, 3e8, 1.0, 2.0, 3.0],
        [1e8, 0.0, 0.0, 1e8, 1e-5, 0.0],
        [1.0, 0.0, 0.0],
    ]:
        with pytest.raises(ValueError):
            rot6d_col_major_to_rotmat(bad)

    # 小尺度正交与合法小夹角输入仍须收敛到严格 SO(3)
    for ok_vec in (
        [1e-6, 0.0, 0.0, 0.0, 1e-6, 0.0],
        [1.0, 0.0, 0.0, 1.0, 1e-7, 0.0],
    ):
        R_ok = rot6d_col_major_to_rotmat(ok_vec)
        m_ok = so3_orthogonality_metrics(R_ok)
        assert m_ok["orthogonality_fro_err"] < 1e-13
        assert m_ok["det_err"] < 1e-13


def test_gripper_normalization_and_absolute_passthrough() -> None:
    assert math.isclose(s3.normalize_gripper_01(0.0), 0.0, abs_tol=1e-15)
    assert math.isclose(s3.normalize_gripper_01(0.0967), 1.0, abs_tol=1e-15)
    assert math.isclose(s3.normalize_gripper_01(0.04835), 0.5, abs_tol=1e-12)
    assert s3.normalize_gripper_01(0.15, clip=True) == 1.0
    assert s3.normalize_gripper_01(-0.01, clip=True) == 0.0

    with pytest.raises(ValueError):
        s3.normalize_gripper_01(0.15, clip=False)
    with pytest.raises(ValueError):
        s3.normalize_gripper_01(True)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        s3.normalize_gripper_01(0.05, max_open_m=0.0, min_close_m=0.0)

    # 方案 A 连乘绝不能把绝对夹爪当增量累加
    step_a = s3.pack_bimanual_action_20d(
        s23.delta_se3_from_axis_angle((0, 0, 1), 10.0, (0.01, 0.0, 0.0)),
        0.35,
        s23.delta_se3_from_axis_angle((0, 0, 1), -10.0, (0.0, 0.01, 0.0)),
        0.72,
    )
    step_b = s3.pack_bimanual_action_20d(
        s23.delta_se3_from_axis_angle((0, 0, 1), 15.0, (0.02, 0.0, 0.0)),
        0.48,
        s23.delta_se3_from_axis_angle((0, 0, 1), -5.0, (0.0, -0.01, 0.0)),
        0.91,
    )
    comp = compose_step_deltas_to_chunk_anchored(np.vstack([step_a, step_b]))
    assert math.isclose(comp[0, 9], 0.35, abs_tol=1e-15)
    assert math.isclose(comp[1, 9], 0.48, abs_tol=1e-15)
    assert math.isclose(comp[0, 19], 0.72, abs_tol=1e-15)
    assert math.isclose(comp[1, 19], 0.91, abs_tol=1e-15)


def _make_synthetic_trajectory(L: int) -> tuple[list[np.ndarray], list[float], list[np.ndarray], list[float]]:
    ts = np.linspace(0.0, 3.0, L)
    Tl = [
        s23.make_se3(
            s21.rpy_to_rotmat(0.35 * math.sin(t), -0.25 * math.cos(t), 0.7 * t),
            [0.25 + 0.12 * math.sin(t), 0.18 + 0.07 * math.cos(t), 0.10 + 0.05 * math.sin(2 * t)],
        )
        for t in ts
    ]
    Tr = [
        s23.make_se3(
            s21.rpy_to_rotmat(-0.3 * math.cos(t), 0.4 * math.sin(t), -0.6 * t),
            [0.22 + 0.09 * math.cos(t), -0.16 + 0.08 * math.sin(t), 0.14 + 0.04 * math.cos(2 * t)],
        )
        for t in ts
    ]
    gl = [0.5 + 0.45 * math.sin(t) for t in ts]
    gr = [0.5 - 0.45 * math.cos(t) for t in ts]
    return Tl, gl, Tr, gr


def test_scheme_a_roundtrip_batched_compose_and_tail_hold(monkeypatch: pytest.MonkeyPatch) -> None:
    # 离线合成 80 帧光滑 3D 双臂轨迹验证无噪声闭环与批量连乘
    L = 80
    Tl, gl, Tr, gr = _make_synthetic_trajectory(L)

    rt = s3.verify_roundtrip_and_noise_stress(Tl, gl, Tr, gr, chunk_size=50)
    assert rt["status"] == "PASS"
    assert rt["clean_full_trajectory_roundtrip"]["max_pos_err_m"] < 1e-6
    assert rt["clean_full_trajectory_roundtrip"]["max_rot_err_deg"] < 1e-5
    assert rt["scheme_a_step_chunk_bijection"]["compose_vs_direct_max_pos_err_m"] < 1e-12
    assert rt["scheme_a_step_chunk_bijection"]["compose_vs_direct_max_grip_err"] < 1e-12
    assert rt["scheme_a_step_chunk_bijection"]["decompose_roundtrip_max_pos_err_m"] < 1e-12
    assert rt["scheme_a_step_chunk_bijection"]["decompose_roundtrip_max_grip_err"] < 1e-12
    assert rt["noisy_prediction_gram_schmidt"]["max_so3_orthogonality_fro_err"] < 1e-13
    assert rt["noisy_prediction_gram_schmidt"]["max_so3_det_err"] < 1e-13
    assert (
        rt["noisy_prediction_gram_schmidt"]["chunk_anchored_end_pos_err_mm"]
        < rt["noisy_prediction_gram_schmidt"]["step_chained_end_pos_err_mm"]
    )

    # 短轨迹（10 帧 / 50 步窗口）通过尾部补帧平稳通过，绝不崩溃
    Tl10, gl10, Tr10, gr10 = _make_synthetic_trajectory(10)
    rt_short = s3.verify_roundtrip_and_noise_stress(Tl10, gl10, Tr10, gr10, chunk_size=50)
    assert rt_short["status"] == "PASS"
    assert len(rt_short["noisy_prediction_gram_schmidt"]["chunk_anchored_curve_mm"]) == 50

    # 回归验证：若逆分解交换左右夹爪，双射门禁必须判 FAIL
    orig_decomp = s3.decompose_chunk_anchored_to_step_deltas

    def _buggy_swapped_grip_decomp(chunk_actions: np.ndarray, *, clip_gripper: bool = False) -> np.ndarray:
        out = orig_decomp(chunk_actions, clip_gripper=clip_gripper)
        out[:, [9, 19]] = out[:, [19, 9]]
        return out

    monkeypatch.setattr(s3_rt, "decompose_chunk_anchored_to_step_deltas", _buggy_swapped_grip_decomp)
    rt_bad = s3.verify_roundtrip_and_noise_stress(Tl, gl, Tr, gr, chunk_size=20)
    assert rt_bad["status"] == "FAIL"
    assert rt_bad["scheme_a_step_chunk_bijection"]["passed"] is False
    assert rt_bad["scheme_a_step_chunk_bijection"]["decompose_roundtrip_max_grip_err"] > 0.1
    monkeypatch.setattr(s3_rt, "decompose_chunk_anchored_to_step_deltas", orig_decomp)

    # 3D 批量连乘与单条连乘严格等价；末帧 I_4 重复补帧保持位姿完全静止
    steps = s3.encode_trajectory_step_actions_20d(Tl, gl, Tr, gr)
    w1 = steps[10:35]
    w2 = steps[[min(L - 10 + k, L - 1) for k in range(25)]]
    batched = compose_step_deltas_to_chunk_anchored(np.stack([w1, w2], axis=0))
    assert np.allclose(batched[0], compose_step_deltas_to_chunk_anchored(w1), atol=1e-14)
    assert np.allclose(batched[1], compose_step_deltas_to_chunk_anchored(w2), atol=1e-14)
    # 末段 repeat-last-frame 后的所有补帧位置/姿态必须严格冻结不变
    for k in range(10, 25):
        assert np.allclose(batched[1, k], batched[1, 9], atol=1e-14)

    # 加噪夹爪越界：clip_gripper=False 拒绝，clip_gripper=True 裁剪；非有限位移同样拒绝
    bad_g = steps[0].copy()
    bad_g[9] = 1.25
    with pytest.raises(ValueError):
        s3.unpack_bimanual_action_20d(bad_g, clip_gripper=False)
    clamped = s3.unpack_bimanual_action_20d(bad_g, clip_gripper=True)
    assert clamped["left"][1] == 1.0

    bad_nan = steps[0:2].copy()
    bad_nan[0, 0] = float("nan")
    with pytest.raises(ValueError):
        compose_step_deltas_to_chunk_anchored(bad_nan)
    with pytest.raises(ValueError):
        s3.decompose_chunk_anchored_to_step_deltas(bad_nan)


def test_base_frame_invariance_all_six_poses(monkeypatch: pytest.MonkeyPatch) -> None:
    dTs_l = [
        s23.delta_se3_from_axis_angle((0.2, -0.4, 0.9), 2.5 * (k + 1), (0.003 * (k + 1), -0.002 * k, 0.001 * k))
        for k in range(20)
    ]
    dTs_r = [
        s23.delta_se3_from_axis_angle((-0.3, 0.5, 0.8), -1.8 * (k + 1), (-0.002 * (k + 1), 0.003 * k, -0.001 * k))
        for k in range(20)
    ]
    chunk = np.vstack([s3.pack_bimanual_action_20d(dl, 0.35, dr, 0.75) for dl, dr in zip(dTs_l, dTs_r)])
    inv = s3.verify_base_frame_invariance(chunk, urdf_path=s23.DEFAULT_URDF, reference="pad_bbox_center")
    assert inv["status"] == "PASS"
    assert inv["num_base_poses"] == 6
    for c in inv["cases"]:
        assert c["status"] == "PASS"
        assert c["probe_6dir_max_pos_err_m"] < 1e-12
        assert c["probe_6dir_max_grip_err"] < 1e-12
        assert c["real_chunk_max_pos_err_m"] < 1e-12
        assert c["real_chunk_max_rot_err_deg"] < 1e-10
        assert c["real_chunk_max_grip_err"] < 1e-12

    # 回归验证：若 rollout 内部错把左右臂动作互换，跨底座不变性门禁必须直接判 FAIL
    orig_rollout = s3.rollout_action_chunk_on_autolife

    def _buggy_swapped_arms_rollout(
        T_l0: np.ndarray,
        T_r0: np.ndarray,
        actions_20d: np.ndarray,
        **kwargs: object,
    ) -> dict[str, dict[str, object]]:
        swapped = np.asarray(actions_20d, dtype=np.float64).copy()
        swapped[:, :10], swapped[:, 10:] = swapped[:, 10:].copy(), swapped[:, :10].copy()
        return orig_rollout(T_l0, T_r0, swapped, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(s3_rt, "rollout_action_chunk_on_autolife", _buggy_swapped_arms_rollout)
    inv_bad = s3.verify_base_frame_invariance(chunk, urdf_path=s23.DEFAULT_URDF, reference="pad_bbox_center")
    assert inv_bad["status"] == "FAIL"
    assert any(c["real_chunk_max_pos_err_m"] > 0.01 for c in inv_bad["cases"])
    monkeypatch.setattr(s3_rt, "rollout_action_chunk_on_autolife", orig_rollout)

    # 回归验证：若 rollout 内部把左右起始手腕互换 (T_r0, T_l0)，即使动作不变也必须直接判 FAIL
    def _buggy_swapped_start_wrists_rollout(
        T_l0: np.ndarray,
        T_r0: np.ndarray,
        actions_20d: np.ndarray,
        **kwargs: object,
    ) -> dict[str, dict[str, object]]:
        return orig_rollout(T_r0, T_l0, actions_20d, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(s3_rt, "rollout_action_chunk_on_autolife", _buggy_swapped_start_wrists_rollout)
    inv_bad_start = s3.verify_base_frame_invariance(chunk, urdf_path=s23.DEFAULT_URDF, reference="pad_bbox_center")
    assert inv_bad_start["status"] == "FAIL"
    assert any(c["real_chunk_max_pos_err_m"] > 0.1 for c in inv_bad_start["cases"])
    monkeypatch.setattr(s3_rt, "rollout_action_chunk_on_autolife", orig_rollout)


def test_verify_stage_3_offline_opt_in_strict_paths_and_svg_clearance(tmp_path: Path) -> None:
    # 缺失显式路径必须报 FileNotFoundError，严禁静默降级为 PASS
    with pytest.raises(FileNotFoundError):
        s3.verify_stage_3_action_alignment(
            urdf_path=s23.DEFAULT_URDF,
            raw_episode_dir=tmp_path / "missing_raw_ep",
            lerobot_dataset_dir=None,
            allow_offline_synthetic=True,
        )
    with pytest.raises(FileNotFoundError):
        s3.verify_stage_3_action_alignment(
            urdf_path=s23.DEFAULT_URDF,
            raw_episode_dir=None,
            lerobot_dataset_dir=tmp_path / "missing_ds",
            allow_offline_synthetic=True,
        )
    # 未显式开启 allow_offline_synthetic 时，传 None 同样必须拒绝
    with pytest.raises(ValueError):
        s3.verify_stage_3_action_alignment(
            urdf_path=s23.DEFAULT_URDF,
            raw_episode_dir=None,
            lerobot_dataset_dir=None,
        )
    # CLI 传不存在路径必须直接抛错而非写出 PASS 报告
    with pytest.raises(FileNotFoundError):
        s3.main(["--raw-episode", str(tmp_path / "no_such_ep"), "--skip-rerun", "--out-report", str(tmp_path / "r.json")])
    with pytest.raises(FileNotFoundError):
        s3.main(["--lerobot-dataset", str(tmp_path / "no_such_ds"), "--skip-rerun", "--out-report", str(tmp_path / "r.json")])

    # 仅在显式 --offline-synthetic / allow_offline_synthetic=True 时允许离线合成通过
    report = s3.verify_stage_3_action_alignment(
        urdf_path=s23.DEFAULT_URDF,
        raw_episode_dir=None,
        lerobot_dataset_dir=None,
        chunk_size=30,
        allow_offline_synthetic=True,
    )
    assert report["overall_status"] == "PASS"
    assert report["offline_synthetic_mode"] is True
    dumped = json.dumps(report, allow_nan=False)
    assert len(dumped) > 500

    rc = s3.main(
        [
            "--offline-synthetic",
            "--skip-rerun",
            "--chunk-size",
            "20",
            "--out-report",
            str(tmp_path / "offline_report.json"),
            "--out-svg",
            str(tmp_path / "offline_proof.svg"),
        ]
    )
    assert rc == 0
    cli_rep = json.loads((tmp_path / "offline_report.json").read_text(encoding="utf-8"))
    assert cli_rep["offline_synthetic_mode"] is True

    svg_path = s3.generate_stage_3_proof_svg(tmp_path / "proof.svg", report)
    assert svg_path.is_file()
    root = ET.fromstring(svg_path.read_text(encoding="utf-8"))
    assert root.tag.endswith("svg")
    svg_w = float(root.attrib["width"])
    svg_h = float(root.attrib["height"])

    poly_pts: list[tuple[float, float]] = []
    for elem in root.iter():
        if elem.tag.endswith("polyline") and "points" in elem.attrib:
            for tok in elem.attrib["points"].split():
                px, py = tok.split(",")
                poly_pts.append((float(px), float(py)))

    text_boxes: list[tuple[float, float, float, float, str]] = []
    for elem in root.iter():
        if elem.tag.endswith("text") and "x" in elem.attrib and "y" in elem.attrib:
            tx = float(elem.attrib["x"])
            ty = float(elem.attrib["y"])
            fs = float(elem.attrib.get("font-size", "12"))
            txt = elem.text or ""
            est_w = sum(fs if ord(ch) > 127 else 0.58 * fs for ch in txt)
            x0, y0, x1, y1 = tx, ty - fs, tx + est_w, ty + 3.0
            assert x0 >= 0.0 and x1 <= svg_w and y0 >= 0.0 and y1 <= svg_h, f"Clipped SVG label: {txt!r}"
            text_boxes.append((x0, y0, x1, y1, txt))

    for i in range(len(text_boxes)):
        ax0, ay0, ax1, ay1, at = text_boxes[i]
        for j in range(i + 1, len(text_boxes)):
            bx0, by0, bx1, by1, bt = text_boxes[j]
            assert not ((ax0 < bx1) and (ax1 > bx0) and (ay0 < by1) and (ay1 > by0)), (
                f"Overlapping SVG labels: {at!r} vs {bt!r}"
            )
        if ay0 >= 70.0:
            for px, py in poly_pts:
                assert not ((ax0 - 2.0 <= px <= ax1 + 2.0) and (ay0 - 2.0 <= py <= ay1 + 2.0)), (
                    f"SVG label intersects curve: {at!r} @ ({px:.1f},{py:.1f})"
                )


def _write_synthetic_lerobot_dataset(
    ds_dir: Path,
    *,
    ep_len: int,
    chunk_size: int,
    info_overrides: dict[str, object] | None = None,
    action_feat_overrides: dict[str, object] | None = None,
    state_feat_overrides: dict[str, object] | None = None,
    deploy_meta_overrides: dict[str, object] | None = None,
    stats_meta_overrides: dict[str, object] | None = None,
    action_stats_overrides: dict[str, object] | None = None,
    info_state_names: list[str] | None = None,
    mutate_actions: object | None = None,
) -> Path:
    import pyarrow as pa
    import pyarrow.parquet as pq

    Tl, gl, Tr, gr = _make_synthetic_trajectory(ep_len)
    states = np.empty((ep_len, 20), dtype=np.float32)
    for t in range(ep_len):
        states[t, 0:9] = s3.se3_to_pose9d_col_major(Tl[t])
        states[t, 9] = gl[t]
        states[t, 10:19] = s3.se3_to_pose9d_col_major(Tr[t])
        states[t, 19] = gr[t]
    actions = s3.encode_trajectory_step_actions_20d(Tl, gl, Tr, gr).astype(np.float32)
    if callable(mutate_actions):
        actions = mutate_actions(actions.copy())

    chunks = [
        compose_step_deltas_to_chunk_anchored(actions[[min(t0 + k, ep_len - 1) for k in range(chunk_size)]]).astype(
            np.float32
        )
        for t0 in range(ep_len)
    ]
    flat = np.vstack(chunks).astype(np.float64)

    (ds_dir / "data" / "chunk-000").mkdir(parents=True, exist_ok=True)
    (ds_dir / "meta").mkdir(parents=True, exist_ok=True)
    tbl = pa.table(
        {
            "observation.state": pa.array([row.tolist() for row in states], type=pa.list_(pa.float32(), 20)),
            "action": pa.array([row.tolist() for row in actions], type=pa.list_(pa.float32(), 20)),
            "episode_index": pa.array([0] * ep_len, type=pa.int64()),
            "index": pa.array(list(range(ep_len)), type=pa.int64()),
        }
    )
    pq.write_table(tbl, ds_dir / "data" / "chunk-000" / "file-000.parquet")

    state_feat: dict[str, object] = {
        "dtype": "float32",
        "shape": [20],
        "names": list(info_state_names or STATE_20D_NAMES),
    }
    if state_feat_overrides:
        state_feat.update(state_feat_overrides)
    action_feat: dict[str, object] = {
        "dtype": "float32",
        "shape": [20],
        "names": list(ACTION_20D_NAMES),
    }
    if action_feat_overrides:
        action_feat.update(action_feat_overrides)
    info: dict[str, object] = {
        "codebase_version": "v3.0",
        "fps": 30,
        "total_episodes": 1,
        "total_frames": ep_len,
        "features": {
            "observation.state": state_feat,
            "action": action_feat,
        },
    }
    if info_overrides:
        info.update(info_overrides)
    deploy_meta: dict[str, object] = {
        "schema_version": "1.0",
        "action_semantics": EXPECTED_ACTION_SEMANTICS,
        "action_chunk_representation": EXPECTED_ACTION_CHUNK_REPRESENTATION,
        "parquet_action_storage": EXPECTED_PARQUET_ACTION_STORAGE,
        "rotation_6d_order": EXPECTED_ROTATION_6D_ORDER,
        "state_dim": 20,
        "action_dim": 20,
        "chunk_size": chunk_size,
    }
    if deploy_meta_overrides:
        deploy_meta.update(deploy_meta_overrides)

    stats_meta: dict[str, object] = {
        "schema": EXPECTED_CHUNK_STATS_SCHEMA,
        "chunk_size": chunk_size,
        "action_chunk_representation": EXPECTED_ACTION_CHUNK_REPRESENTATION,
        "state_dim": 20,
        "action_dim": 20,
        "rotation_6d_order": EXPECTED_ROTATION_6D_ORDER,
        "num_segments": 1,
        "num_state_frames": ep_len,
        "num_chunk_action_samples": int(flat.shape[0]),
    }
    if stats_meta_overrides:
        stats_meta.update(stats_meta_overrides)

    action_stats: dict[str, object] = {
        "min": np.min(flat, axis=0).tolist(),
        "max": np.max(flat, axis=0).tolist(),
        "mean": np.mean(flat, axis=0).tolist(),
        "std": np.std(flat, axis=0).tolist(),
        "count": [int(flat.shape[0])],
        "q01": np.quantile(flat, 0.01, axis=0).tolist(),
        "q99": np.quantile(flat, 0.99, axis=0).tolist(),
    }
    if action_stats_overrides:
        action_stats.update(action_stats_overrides)
    chunk_stats = {
        "action": action_stats,
        "_meta": stats_meta,
    }
    (ds_dir / "meta" / "info.json").write_text(json.dumps(info), encoding="utf-8")
    (ds_dir / "meta" / "autolife_deploy_meta.json").write_text(json.dumps(deploy_meta), encoding="utf-8")
    (ds_dir / "meta" / "pi05_chunk_anchored_stats.json").write_text(json.dumps(chunk_stats), encoding="utf-8")
    return ds_dir


def test_dataset_manifest_gripper_alignment_and_short_horizons(tmp_path: Path) -> None:
    pytest.importorskip("pyarrow")
    # 1. 短轨迹与短视界（30/50、140/50、200/20）均须平稳通过，含跨端代码契约对齐与双臂几何闭合
    for ep_len, cs in ((30, 50), (140, 50), (200, 20)):
        ds_ok = _write_synthetic_lerobot_dataset(tmp_path / f"ok_{ep_len}_{cs}", ep_len=ep_len, chunk_size=cs)
        res = s3.verify_lerobot_dataset_and_cross_contracts(ds_ok)
        assert res["status"] == "PASS", f"Failed for ep_len={ep_len}, chunk_size={cs}: {res}"
        assert res["manifest_contract_passed"] is True
        assert res["chunk_stats_recompute_passed"] is True
        assert res["stage5_safety_adapter_parity"]["resolved_module_file"] == str(
            (s3.EXP_ROOT / "stage_5" / "safety_interface.py").resolve()
        )
        assert res["episodes"][0]["action_vs_next_state_gripper_max_err"] < 1e-6
        assert res["episodes"][0]["inter_arm_closure_max_pos_err_m"] < 1e-4
        assert res["episodes"][0]["inter_arm_closure_max_rot_err_deg"] < 1e-2

    # P1-02 回归：传入非 stage_5 文件（如 README.md）必须抛 ValueError；外部副本必须同时隔离 common/ 与 stage_5/
    ds_p102 = _write_synthetic_lerobot_dataset(tmp_path / "p102_ds", ep_len=30, chunk_size=15)
    with pytest.raises(ValueError, match="Invalid stage_5_safety_path"):
        s3.verify_lerobot_dataset_and_cross_contracts(
            ds_p102, pika_exporter_path=None, stage_5_safety_path=s3.EXP_ROOT / "README.md"
        )
    orig_s5_mod = sys.modules.get("stage_5")
    orig_common_mod = sys.modules.get("common")
    orig_sys_path = list(sys.path)

    # ① 外部副本完整包含 common/ + stage_5/ 时隔离加载通过并还原 sys.modules / sys.path
    ext_full_root = tmp_path / "ext_repo_full"
    shutil.copytree(s3.EXP_ROOT / "common", ext_full_root / "common", ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copytree(
        s3.EXP_ROOT / "stage_5",
        ext_full_root / "stage_5",
        ignore=shutil.ignore_patterns("__pycache__", "tests", "artifacts"),
    )
    res_ext = s3.verify_lerobot_dataset_and_cross_contracts(
        ds_p102, pika_exporter_path=None, stage_5_safety_path=ext_full_root / "stage_5" / "safety_interface.py"
    )
    assert res_ext["status"] == "PASS"
    assert res_ext["stage5_safety_adapter_parity"]["resolved_module_file"] == str(
        (ext_full_root / "stage_5" / "safety_interface.py").resolve()
    )
    assert sys.modules.get("stage_5") is orig_s5_mod
    assert sys.modules.get("common") is orig_common_mod
    assert sys.path == orig_sys_path

    # ② 外部副本缺失 common/ 时必须真实抛 ModuleNotFoundError，绝不借用本仓 common 假绿
    ext_no_common = tmp_path / "ext_repo_no_common"
    shutil.copytree(
        s3.EXP_ROOT / "stage_5",
        ext_no_common / "stage_5",
        ignore=shutil.ignore_patterns("__pycache__", "tests", "artifacts"),
    )
    with pytest.raises(ModuleNotFoundError, match="common"):
        s3.verify_lerobot_dataset_and_cross_contracts(
            ds_p102, pika_exporter_path=None, stage_5_safety_path=ext_no_common / "stage_5" / "safety_interface.py"
        )
    assert sys.modules.get("stage_5") is orig_s5_mod
    assert sys.modules.get("common") is orig_common_mod
    assert sys.path == orig_sys_path

    # ③ 外部副本配套不兼容 common/ 时必须真实抛 ImportError，绝不假绿
    ext_bad_common = tmp_path / "ext_repo_bad_common"
    (ext_bad_common / "common").mkdir(parents=True)
    (ext_bad_common / "common" / "__init__.py").write_text("", encoding="utf-8")
    (ext_bad_common / "common" / "geometry.py").write_text("# incompatible stub\n", encoding="utf-8")
    shutil.copytree(
        s3.EXP_ROOT / "stage_5",
        ext_bad_common / "stage_5",
        ignore=shutil.ignore_patterns("__pycache__", "tests", "artifacts"),
    )
    with pytest.raises(ImportError):
        s3.verify_lerobot_dataset_and_cross_contracts(
            ds_p102, pika_exporter_path=None, stage_5_safety_path=ext_bad_common / "stage_5" / "safety_interface.py"
        )
    assert sys.modules.get("stage_5") is orig_s5_mod
    assert sys.modules.get("common") is orig_common_mod
    assert sys.path == orig_sys_path

    # 2. 任一清单元数据字段冲突（语义、块表示、存储格式、行优先 rot6d、dtype、total_frames/episodes、null names）必须判 FAIL
    bad_manifest_cases: list[tuple[str, dict[str, object]]] = [
        ("bad_semantics", {"deploy_meta_overrides": {"action_semantics": "raw_world_20d"}}),
        ("bad_deploy_rep", {"deploy_meta_overrides": {"action_chunk_representation": "step_delta"}}),
        ("bad_storage", {"deploy_meta_overrides": {"parquet_action_storage": "chunk_anchored_se3"}}),
        ("bad_deploy_rot6d", {"deploy_meta_overrides": {"rotation_6d_order": "row_major_r00_r01_r02_r10_r11_r12"}}),
        ("bad_stats_rep", {"stats_meta_overrides": {"action_chunk_representation": "step_delta"}}),
        ("bad_stats_rot6d", {"stats_meta_overrides": {"rotation_6d_order": "row_major_r00_r01_r02_r10_r11_r12"}}),
        ("bad_stats_cs", {"stats_meta_overrides": {"chunk_size": 25}}),
        ("bad_action_dtype", {"action_feat_overrides": {"dtype": "int64"}}),
        ("bad_state_dtype", {"state_feat_overrides": {"dtype": "int64"}}),
        ("bad_total_frames", {"info_overrides": {"total_frames": 999}}),
        ("bad_total_episodes", {"info_overrides": {"total_episodes": 9}}),
        ("null_action_names", {"action_feat_overrides": {"names": None}}),
        ("null_state_names", {"state_feat_overrides": {"names": None}}),
        (
            "bad_info_state_row_major",
            {
                "info_state_names": [
                    "left_x", "left_y", "left_z", "left_r00", "left_r01", "left_r02",
                    "left_r10", "left_r11", "left_r12", "left_gripper",
                    "right_x", "right_y", "right_z", "right_r00", "right_r01", "right_r02",
                    "right_r10", "right_r11", "right_r12", "right_gripper",
                ]
            },
        ),
    ]
    for tag, kwargs in bad_manifest_cases:
        ds_bad = _write_synthetic_lerobot_dataset(tmp_path / tag, ep_len=30, chunk_size=15, **kwargs)  # type: ignore[arg-type]
        res_bad = s3.verify_lerobot_dataset_and_cross_contracts(
            ds_bad, pika_exporter_path=None, stage_5_safety_path=None
        )
        assert res_bad["status"] == "FAIL", f"Mutation {tag} unexpectedly passed!"
        assert res_bad["manifest_contract_passed"] is False
        assert len(res_bad["manifest_mismatches"]) >= 1
        json.dumps(res_bad, allow_nan=False)

    # 3. 互换左右臂位姿列 0:9 <-> 10:19（保留夹爪并同步重算统计量），双臂 SE(3) 闭合门禁必须判 FAIL
    def _swap_pose_cols(a: np.ndarray) -> np.ndarray:
        a[:, 0:9], a[:, 10:19] = a[:, 10:19].copy(), a[:, 0:9].copy()
        return a

    ds_swap_pose = _write_synthetic_lerobot_dataset(
        tmp_path / "swap_pose_cols", ep_len=30, chunk_size=15, mutate_actions=_swap_pose_cols
    )
    res_swap_pose = s3.verify_lerobot_dataset_and_cross_contracts(
        ds_swap_pose, pika_exporter_path=None, stage_5_safety_path=None
    )
    assert res_swap_pose["status"] == "FAIL"
    assert res_swap_pose["episodes"][0]["inter_arm_closure_max_pos_err_m"] > 1e-3
    assert res_swap_pose["episodes"][0]["inter_arm_closure_max_rot_err_deg"] > 0.1

    # 4. 互换两帧左夹爪标签 & 破坏末帧原地保持夹爪标签，均必须判 FAIL
    def _swap_left_g(a: np.ndarray) -> np.ndarray:
        a[5, 9], a[20, 9] = a[20, 9], a[5, 9]
        return a

    ds_swap = _write_synthetic_lerobot_dataset(
        tmp_path / "swap_grip", ep_len=30, chunk_size=15, mutate_actions=_swap_left_g
    )
    res_swap = s3.verify_lerobot_dataset_and_cross_contracts(
        ds_swap, pika_exporter_path=None, stage_5_safety_path=None
    )
    assert res_swap["status"] == "FAIL"
    assert res_swap["episodes"][0]["action_vs_next_state_gripper_max_err"] > 0.1

    def _corrupt_tail_g(a: np.ndarray) -> np.ndarray:
        a[-1, 19] = 1.0 - a[-1, 19]
        return a

    ds_tail = _write_synthetic_lerobot_dataset(
        tmp_path / "tail_grip", ep_len=30, chunk_size=15, mutate_actions=_corrupt_tail_g
    )
    res_tail = s3.verify_lerobot_dataset_and_cross_contracts(
        ds_tail, pika_exporter_path=None, stage_5_safety_path=None
    )
    assert res_tail["status"] == "FAIL"
    assert res_tail["episodes"][0]["action_vs_next_state_gripper_max_err"] > 0.1

    # 5. 非法统计量（NaN、19 维错长、错误 count、错误样本数、偏移均值）均须判 FAIL 且保持严格 JSON 可序列化
    bad_stats_cases: list[tuple[str, dict[str, object]]] = [
        ("nan_std", {"action_stats_overrides": {"std": [float("nan")] + [0.01] * 19}}),
        ("short_std_19", {"action_stats_overrides": {"std": [0.01] * 19}}),
        ("bad_count", {"action_stats_overrides": {"count": [9999]}}),
        ("bad_num_samples", {"stats_meta_overrides": {"num_chunk_action_samples": 9999}}),
        ("perturbed_mean", {"action_stats_overrides": {"mean": [0.5] * 20}}),
    ]
    for tag, kwargs in bad_stats_cases:
        ds_bs = _write_synthetic_lerobot_dataset(tmp_path / tag, ep_len=30, chunk_size=15, **kwargs)  # type: ignore[arg-type]
        res_bs = s3.verify_lerobot_dataset_and_cross_contracts(
            ds_bs, pika_exporter_path=None, stage_5_safety_path=None
        )
        assert res_bs["status"] == "FAIL", f"Stats mutation {tag} unexpectedly passed!"
        assert res_bs["chunk_stats_recompute_passed"] is False
        assert len(res_bs["chunk_stats_mismatches"]) >= 1
        json.dumps(res_bs, allow_nan=False)


def test_real_lerobot_dataset_and_cross_contracts_when_available() -> None:
    pytest.importorskip("pyarrow")
    if not s3.DEFAULT_LEROBOT_DATASET.is_dir():
        pytest.skip("Exported LeRobot dataset not present")
    res = s3.verify_lerobot_dataset_and_cross_contracts(s3.DEFAULT_LEROBOT_DATASET)
    assert res["status"] == "PASS"
    assert res["action_schema_matches_20d"] is True
    assert res["manifest_contract_passed"] is True
    assert res["manifest_mismatches"] == []
    assert res["chunk_stats_recompute_passed"] is True
    assert res["chunk_stats_mismatches"] == []
    assert res["pika_exporter_parity"]["status"] == "PASS"
    assert res["stage5_safety_adapter_parity"]["status"] == "PASS"
    for ep in res["episodes"]:
        assert ep["action_vs_next_state_gripper_max_err"] < 1e-6
        assert ep["inter_arm_closure_max_pos_err_m"] < 1e-4
        assert ep["inter_arm_closure_max_rot_err_deg"] < 1e-2


def test_generate_stage_3_rerun_when_installed(tmp_path: Path) -> None:
    pytest.importorskip("rerun")
    pytest.importorskip("pyarrow")
    if not s3.DEFAULT_LEROBOT_DATASET.is_dir():
        pytest.skip("Exported LeRobot dataset not present")
    info = s3.generate_stage_3_rerun(
        tmp_path / "mini_s3.rrd",
        dataset_dir=s3.DEFAULT_LEROBOT_DATASET,
        episode_index=0,
        stride=60,
        include_video=False,
    )
    assert Path(info["rrd_path"]).is_file()
    assert info["logged_frames"] >= 10
    assert info["chunk_vs_step_max_diff_um"] < 1e-3
