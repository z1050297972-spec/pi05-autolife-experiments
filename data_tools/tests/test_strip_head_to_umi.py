#!/usr/bin/env python3
"""``data_tools/umi_strip`` 剥离流程的单元测试与负向变异回归测试。

Covers:
1. Exact head-camera cancellation (algebraic invariance across arbitrary 3D head poses).
2. Inter-hand SE(3) geometric closure, gripper parity, and terminal-hold verification.
3. End-to-end synthetic multi-episode / multi-file LeRobot v3.0 stripping (copy & hardlink).
4. Negative / mutation tests: rejects non-umi_ego source, corrupt rot6d, NaN/Inf,
   overlapping src/dst, broken SE(3) closure, and existing dst without --overwrite.
5. Exact parity with ``pika_to_lerobot_pi05.compute_calibration_fingerprint(mode='umi')``
   and ``inference/robot/stage5_adapter.py`` ``canonical_inter_hand_e_star_20d`` encoding.
6. Constant left-pose I_4 QUANTILES normalization check (exact finite -1.0, zero NaN).
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq


from common.contract import (
    EXPECTED_ACTION_CHUNK_REPRESENTATION,
    EXPECTED_ACTION_SEMANTICS,
    EXPECTED_PARQUET_ACTION_STORAGE,
    EXPECTED_ROTATION_6D_ORDER,
    HEAD_CAM_KEY,
    HEAD_RAW_CHANNEL,
    LEFT_RAW_CHANNEL,
    LEFT_WRIST_CAM_KEY,
    RIGHT_RAW_CHANNEL,
    RIGHT_WRIST_CAM_KEY,
)
from common.geometry import invert_se3
from common.paths import PIKA_EXPORTER
from data_tools.umi_strip import (
    strip_umi_ego_dataset_to_umi,
    verify_stripped_umi_dataset,
)
from data_tools.umi_strip.geometry import (
    IDENTITY_POSE9D_F32,
    IDENTITY_POSE9D_F64,
    transform_state_umi_ego_to_umi,
    verify_episode_geometric_invariants,
)
from data_tools.umi_strip.io import check_metadata_no_head_camera
from data_tools.umi_strip.meta_pass import compute_umi_calibration_fingerprint
from data_tools.umi_strip.stats import (
    ALL_STAT_KEYS,
    STAT_VALUE_KEYS,
    compute_chunk_anchored_stats_from_episodes,
    compute_exact_vector_stats,
)


def _random_so3(rng: np.random.Generator) -> np.ndarray:
    A = rng.normal(size=(3, 3))
    Q, R = np.linalg.qr(A)
    Q = Q * np.sign(np.diag(R))[None, :]
    if np.linalg.det(Q) < 0:
        Q[:, 0] *= -1.0
    return Q


def _random_se3(rng: np.random.Generator, scale_m: float = 0.5) -> np.ndarray:
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = _random_so3(rng)
    T[:3, 3] = rng.uniform(-scale_m, scale_m, size=3)
    return T


def _pack_pose9d(T: np.ndarray) -> np.ndarray:
    return np.concatenate([T[:3, 3], T[:3, 0], T[:3, 1]]).astype(np.float64)


def _make_synthetic_umi_ego_dataset(
    root: Path,
    *,
    ep_lengths: tuple[int, ...] = (12, 15),
    chunk_size: int = 8,
    seed: int = 123,
) -> tuple[list[list[np.ndarray]], list[list[np.ndarray]]]:
    """Create a valid multi-episode synthetic 3-camera umi_ego LeRobot v3.0 dataset on disk."""
    rng = np.random.default_rng(seed)
    root.mkdir(parents=True, exist_ok=True)
    (root / "data/chunk-000").mkdir(parents=True, exist_ok=True)
    (root / "meta/episodes/chunk-000").mkdir(parents=True, exist_ok=True)
    for cam in (HEAD_CAM_KEY, LEFT_WRIST_CAM_KEY, RIGHT_WRIST_CAM_KEY):
        vdir = root / "videos" / cam / "chunk-000"
        vdir.mkdir(parents=True, exist_ok=True)
        (vdir / "file-000.mp4").write_bytes(f"fake-mp4-{cam}".encode("utf-8"))

    all_states: list[np.ndarray] = []
    all_actions: list[np.ndarray] = []
    all_ts: list[float] = []
    all_fidx: list[int] = []
    all_eidx: list[int] = []
    all_gidx: list[int] = []
    all_tidx: list[int] = []

    raw_T_W_El_list: list[list[np.ndarray]] = []
    raw_T_W_Er_list: list[list[np.ndarray]] = []
    ep_meta_rows: list[dict] = []
    ep_data_for_stats: list[tuple[int, np.ndarray, np.ndarray]] = []

    g_cursor = 0
    for ep_i, L in enumerate(ep_lengths):
        T_W_El = [_random_se3(rng, 0.3)]
        T_W_Er = [_random_se3(rng, 0.3)]
        T_W_C = [_random_se3(rng, 0.8)]
        for _ in range(L - 1):
            dL = _random_se3(rng, 0.01)
            dR = _random_se3(rng, 0.01)
            dC = _random_se3(rng, 0.03)
            # Keep small realistic rotations
            dL[:3, :3] = np.eye(3)
            dR[:3, :3] = np.eye(3)
            dC[:3, :3] = _random_so3(rng)
            T_W_El.append(T_W_El[-1] @ dL)
            T_W_Er.append(T_W_Er[-1] @ dR)
            T_W_C.append(dC)
        g_l = rng.uniform(0.1, 0.95, size=L).astype(np.float32)
        g_r = rng.uniform(0.1, 0.95, size=L).astype(np.float32)

        st_ep = np.zeros((L, 20), dtype=np.float32)
        ac_ep = np.zeros((L, 20), dtype=np.float32)
        for t in range(L):
            inv_C = invert_se3(T_W_C[t])
            st_ep[t, 0:9] = _pack_pose9d(inv_C @ T_W_El[t]).astype(np.float32)
            st_ep[t, 9] = g_l[t]
            st_ep[t, 10:19] = _pack_pose9d(inv_C @ T_W_Er[t]).astype(np.float32)
            st_ep[t, 19] = g_r[t]
            tn = min(t + 1, L - 1)
            ac_ep[t, 0:9] = _pack_pose9d(invert_se3(T_W_El[t]) @ T_W_El[tn]).astype(np.float32)
            ac_ep[t, 9] = g_l[tn]
            ac_ep[t, 10:19] = _pack_pose9d(invert_se3(T_W_Er[t]) @ T_W_Er[tn]).astype(np.float32)
            ac_ep[t, 19] = g_r[tn]

        raw_T_W_El_list.append(T_W_El)
        raw_T_W_Er_list.append(T_W_Er)
        all_states.append(st_ep)
        all_actions.append(ac_ep)
        ep_data_for_stats.append((ep_i, st_ep, ac_ep))

        for t in range(L):
            all_ts.append(float(t / 30.0))
            all_fidx.append(t)
            all_eidx.append(ep_i)
            all_gidx.append(g_cursor + t)
            all_tidx.append(0)

        st_stats = compute_exact_vector_stats(st_ep)
        ac_stats = compute_exact_vector_stats(ac_ep)
        row: dict = {
            "episode_index": ep_i,
            "tasks": ["synthetic task"],
            "length": L,
            "data/chunk_index": 0,
            "data/file_index": 0,
            "dataset_from_index": g_cursor,
            "dataset_to_index": g_cursor + L,
            "meta/episodes/chunk_index": 0,
            "meta/episodes/file_index": 0,
        }
        for cam in (HEAD_CAM_KEY, LEFT_WRIST_CAM_KEY, RIGHT_WRIST_CAM_KEY):
            row[f"videos/{cam}/chunk_index"] = 0
            row[f"videos/{cam}/file_index"] = 0
            row[f"videos/{cam}/from_timestamp"] = float(g_cursor / 30.0)
            row[f"videos/{cam}/to_timestamp"] = float((g_cursor + L) / 30.0)
            for k in STAT_VALUE_KEYS:
                row[f"stats/{cam}/{k}"] = [[[0.5]], [[0.5]], [[0.5]]]
            row[f"stats/{cam}/count"] = [L]
        for k in ALL_STAT_KEYS:
            row[f"stats/observation.state/{k}"] = st_stats[k]
            row[f"stats/action/{k}"] = ac_stats[k]
        ep_meta_rows.append(row)
        g_cursor += L

    states_cat = np.concatenate(all_states, axis=0)
    actions_cat = np.concatenate(all_actions, axis=0)

    data_tbl = pa.table(
        {
            "observation.state": pa.FixedSizeListArray.from_arrays(
                pa.array(states_cat.reshape(-1), type=pa.float32()), 20
            ),
            "action": pa.FixedSizeListArray.from_arrays(
                pa.array(actions_cat.reshape(-1), type=pa.float32()), 20
            ),
            "timestamp": pa.array(all_ts, type=pa.float32()),
            "frame_index": pa.array(all_fidx, type=pa.int64()),
            "episode_index": pa.array(all_eidx, type=pa.int64()),
            "index": pa.array(all_gidx, type=pa.int64()),
            "task_index": pa.array(all_tidx, type=pa.int64()),
        }
    )
    pq.write_table(data_tbl, root / "data/chunk-000/file-000.parquet")

    ep_tbl = pa.Table.from_pylist(ep_meta_rows)
    pq.write_table(ep_tbl, root / "meta/episodes/chunk-000/file-000.parquet")

    tasks_tbl = pa.table({"task_index": [0], "task": ["synthetic task"]})
    pq.write_table(tasks_tbl, root / "meta/tasks.parquet")

    info = {
        "codebase_version": "v3.0",
        "fps": 30,
        "features": {
            "observation.state": {"dtype": "float32", "shape": [20], "names": [f"s{i}" for i in range(20)]},
            "action": {"dtype": "float32", "shape": [20], "names": [f"a{i}" for i in range(20)]},
            HEAD_CAM_KEY: {"dtype": "video", "shape": [3, 480, 640], "names": ["c", "h", "w"]},
            LEFT_WRIST_CAM_KEY: {"dtype": "video", "shape": [3, 480, 640], "names": ["c", "h", "w"]},
            RIGHT_WRIST_CAM_KEY: {"dtype": "video", "shape": [3, 480, 640], "names": ["c", "h", "w"]},
            "timestamp": {"dtype": "float32", "shape": [1], "names": None},
            "frame_index": {"dtype": "int64", "shape": [1], "names": None},
            "episode_index": {"dtype": "int64", "shape": [1], "names": None},
            "index": {"dtype": "int64", "shape": [1], "names": None},
            "task_index": {"dtype": "int64", "shape": [1], "names": None},
        },
        "total_episodes": len(ep_lengths),
        "total_frames": g_cursor,
        "total_tasks": 1,
        "chunks_size": 1000,
        "robot_type": "pika_autolife_e_star_20d",
        "splits": {"train": f"0:{len(ep_lengths)}"},
    }
    (root / "meta/info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")

    stats = {
        "observation.state": compute_exact_vector_stats(states_cat),
        "action": compute_exact_vector_stats(actions_cat),
        HEAD_CAM_KEY: {k: [[[0.5]], [[0.5]], [[0.5]]] for k in STAT_VALUE_KEYS} | {"count": [g_cursor]},
        LEFT_WRIST_CAM_KEY: {k: [[[0.5]], [[0.5]], [[0.5]]] for k in STAT_VALUE_KEYS} | {"count": [g_cursor]},
        RIGHT_WRIST_CAM_KEY: {k: [[[0.5]], [[0.5]], [[0.5]]] for k in STAT_VALUE_KEYS} | {"count": [g_cursor]},
    }
    (root / "meta/stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")

    cstats = compute_chunk_anchored_stats_from_episodes(
        [(ep_i, transform_state_umi_ego_to_umi(s), a) for ep_i, s, a in ep_data_for_stats],
        chunk_size=chunk_size,
    )
    # Replace observation.state with ego stats to simulate true ego chunk stats file
    cstats["observation.state"] = compute_exact_vector_stats(states_cat)
    (root / "meta/pi05_chunk_anchored_stats.json").write_text(
        json.dumps(cstats, indent=2), encoding="utf-8"
    )

    deploy = {
        "schema_version": "1.0",
        "action_semantics": EXPECTED_ACTION_SEMANTICS,
        "action_chunk_representation": EXPECTED_ACTION_CHUNK_REPRESENTATION,
        "parquet_action_storage": EXPECTED_PARQUET_ACTION_STORAGE,
        "expected_state_format": "canonical_c_e_star_20d",
        "mode": "umi_ego",
        "state_dim": 20,
        "action_dim": 20,
        "rotation_6d_order": EXPECTED_ROTATION_6D_ORDER,
        "control_hz": 30.0,
        "chunk_size": chunk_size,
        "recommended_bringup_hz": 10.0,
        "recommended_bringup_k_exec": 10,
        "gripper_max_open_m": 0.0967,
        "pika_left_offset_m": [0.0, 0.0, 0.0],
        "pika_right_offset_m": [0.0, 0.0, 0.0],
        "pika_offset_calibrated": False,
        "handeye_yaml": "/tmp/fake_handeye.yaml",
        "camera_feature_map": {
            HEAD_RAW_CHANNEL: HEAD_CAM_KEY,
            LEFT_RAW_CHANNEL: LEFT_WRIST_CAM_KEY,
            RIGHT_RAW_CHANNEL: RIGHT_WRIST_CAM_KEY,
        },
        "calibration_fingerprint": "0123456789abcdef01234567",
    }
    (root / "meta/autolife_deploy_meta.json").write_text(
        json.dumps(deploy, indent=2), encoding="utf-8"
    )
    return raw_T_W_El_list, raw_T_W_Er_list


class TestStripHeadToUmi(unittest.TestCase):
    def test_exact_head_pose_cancellation_invariance(self) -> None:
        rng = np.random.default_rng(7)
        N = 40
        ego_a = np.zeros((N, 20), dtype=np.float32)
        ego_b = np.zeros((N, 20), dtype=np.float32)
        expected_rel = np.zeros((N, 20), dtype=np.float32)
        for i in range(N):
            T_l = _random_se3(rng, 0.6)
            T_r = _random_se3(rng, 0.6)
            T_head_a = _random_se3(rng, 2.0)
            T_head_b = _random_se3(rng, 2.0)
            g_l = np.float32(rng.uniform(0.0, 1.0))
            g_r = np.float32(rng.uniform(0.0, 1.0))

            ego_a[i, 0:9] = _pack_pose9d(invert_se3(T_head_a) @ T_l).astype(np.float32)
            ego_a[i, 9] = g_l
            ego_a[i, 10:19] = _pack_pose9d(invert_se3(T_head_a) @ T_r).astype(np.float32)
            ego_a[i, 19] = g_r

            ego_b[i, 0:9] = _pack_pose9d(invert_se3(T_head_b) @ T_l).astype(np.float32)
            ego_b[i, 9] = g_l
            ego_b[i, 10:19] = _pack_pose9d(invert_se3(T_head_b) @ T_r).astype(np.float32)
            ego_b[i, 19] = g_r

            expected_rel[i, 0:9] = IDENTITY_POSE9D_F32
            expected_rel[i, 9] = g_l
            expected_rel[i, 10:19] = _pack_pose9d(invert_se3(T_l) @ T_r).astype(np.float32)
            expected_rel[i, 19] = g_r

        umi_a = transform_state_umi_ego_to_umi(ego_a)
        umi_b = transform_state_umi_ego_to_umi(ego_b)

        np.testing.assert_array_equal(umi_a[:, 0:9], np.broadcast_to(IDENTITY_POSE9D_F32, (N, 9)))
        np.testing.assert_array_equal(umi_a[:, 9], ego_a[:, 9])
        np.testing.assert_array_equal(umi_a[:, 19], ego_a[:, 19])
        self.assertLess(float(np.max(np.abs(umi_a - expected_rel))), 2e-6)
        self.assertLess(float(np.max(np.abs(umi_a - umi_b))), 2e-6)

    def test_synthetic_end_to_end_strip_and_ground_truth_parity(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            src = Path(td) / "src_ego"
            dst = Path(td) / "dst_umi"
            raw_L, raw_R = _make_synthetic_umi_ego_dataset(src, ep_lengths=(12, 15), chunk_size=8)

            rep = strip_umi_ego_dataset_to_umi(src, dst, video_mode="copy")
            self.assertEqual(rep["mode"], "umi")
            self.assertEqual(rep["total_episodes"], 2)
            self.assertEqual(rep["total_frames"], 27)
            self.assertEqual(rep["geometric_invariants"]["status"], "PASS")
            self.assertFalse((dst / "videos" / HEAD_CAM_KEY).exists())
            self.assertTrue((dst / "videos" / LEFT_WRIST_CAM_KEY / "chunk-000/file-000.mp4").is_file())
            self.assertTrue((dst / "videos" / RIGHT_WRIST_CAM_KEY / "chunk-000/file-000.mp4").is_file())

            # Verify stripped state matches ground-truth inv(T_W_El) @ T_W_Er directly
            dst_tbl = pq.read_table(dst / "data/chunk-000/file-000.parquet")
            dst_states = np.stack(dst_tbl["observation.state"].to_numpy(zero_copy_only=False))
            row_i = 0
            for ep_L, ep_R in zip(raw_L, raw_R):
                for T_l, T_r in zip(ep_L, ep_R):
                    gt_rel = _pack_pose9d(invert_se3(T_l) @ T_r).astype(np.float32)
                    np.testing.assert_array_equal(dst_states[row_i, 0:9], IDENTITY_POSE9D_F32)
                    self.assertLess(float(np.max(np.abs(dst_states[row_i, 10:19] - gt_rel))), 2e-6)
                    row_i += 1

            # Verify meta/episodes has zero base_0_rgb columns & exact updated state stats
            ep_tbl = pq.read_table(dst / "meta/episodes/chunk-000/file-000.parquet")
            self.assertFalse(any(HEAD_CAM_KEY in n for n in ep_tbl.column_names))
            ep0_min = ep_tbl["stats/observation.state/min"][0].as_py()
            ep0_std = ep_tbl["stats/observation.state/std"][0].as_py()
            self.assertEqual(ep0_min[:9], IDENTITY_POSE9D_F64.tolist())
            self.assertEqual(ep0_std[:9], [0.0] * 9)

            # Verify Scheme A metadata loader accepts stripped dataset with empty_cameras=1
            from train.scheme_a.metadata import load_and_validate_scheme_a_metadata

            bundle = load_and_validate_scheme_a_metadata(dst, expected_chunk_size=8)
            self.assertEqual(bundle.mode, "umi")
            self.assertEqual(bundle.expected_state_format, "canonical_inter_hand_e_star_20d")
            self.assertEqual(bundle.expected_empty_cameras, 1)

            # Verify hardlink mode + --overwrite atomic replace
            rep_hl = strip_umi_ego_dataset_to_umi(src, dst, video_mode="hardlink", overwrite=True)
            self.assertEqual(rep_hl["video_mode"], "hardlink")
            src_v = src / "videos" / LEFT_WRIST_CAM_KEY / "chunk-000/file-000.mp4"
            dst_v = dst / "videos" / LEFT_WRIST_CAM_KEY / "chunk-000/file-000.mp4"
            self.assertEqual(src_v.stat().st_ino, dst_v.stat().st_ino)

    def test_quantiles_normalizer_constant_left_identity_finite(self) -> None:
        import torch
        from lerobot.configs.types import FeatureType, NormalizationMode, PolicyFeature
        from lerobot.processor.normalize_processor import NormalizerProcessorStep, UnnormalizerProcessorStep

        rng = np.random.default_rng(42)
        states = np.zeros((30, 20), dtype=np.float32)
        states[:, 0:9] = IDENTITY_POSE9D_F32[None, :]
        states[:, 9] = rng.uniform(0.2, 0.9, size=30).astype(np.float32)
        states[:, 10:19] = rng.uniform(-0.5, 0.5, size=(30, 9)).astype(np.float32)
        states[:, 19] = rng.uniform(0.2, 0.9, size=30).astype(np.float32)

        stats_dict = compute_exact_vector_stats(states, lock_identity_left_pose=True)
        stats_np = {k: np.asarray(v, dtype=np.float64) for k, v in stats_dict.items()}

        feats = {"observation.state": PolicyFeature(type=FeatureType.STATE, shape=(20,))}
        norm_map = {FeatureType.STATE: NormalizationMode.QUANTILES}
        norm = NormalizerProcessorStep(features=feats, norm_map=norm_map, stats={"observation.state": stats_np})
        unnorm = UnnormalizerProcessorStep(features=feats, norm_map=norm_map, stats={"observation.state": stats_np})

        t_in = torch.from_numpy(states)
        t_norm = norm._normalize_observation({"observation.state": t_in}, inverse=False)["observation.state"]
        self.assertTrue(bool(torch.isfinite(t_norm).all().item()))
        # Constant I_4 dims must normalize cleanly to exact -1.0 (zero 1e-7/1e-8 explosion)
        self.assertTrue(bool(torch.allclose(t_norm[:, 0:9], torch.full((30, 9), -1.0), atol=1e-6)))
        t_rec = unnorm._normalize_observation({"observation.state": t_norm}, inverse=True)["observation.state"]
        self.assertLess(float((t_rec - t_in).abs().max().item()), 1e-5)

    def test_rejects_invalid_inputs_and_mutations(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            src = Path(td) / "src_ego"
            dst = Path(td) / "dst_umi"
            _make_synthetic_umi_ego_dataset(src, ep_lengths=(8,), chunk_size=4)

            # 1) src == dst rejected
            with self.assertRaises(ValueError):
                strip_umi_ego_dataset_to_umi(src, src, overwrite=True)

            # 2) Existing dst rejected without overwrite
            dst.mkdir()
            with self.assertRaises(FileExistsError):
                strip_umi_ego_dataset_to_umi(src, dst, overwrite=False)
            dst.rmdir()

            # 3) Already-umi source rejected
            strip_umi_ego_dataset_to_umi(src, dst)
            with self.assertRaises(ValueError):
                strip_umi_ego_dataset_to_umi(dst, Path(td) / "dst_umi_2")

            # 4) Degenerate rot6d rejected
            bad = np.zeros((2, 20), dtype=np.float32)
            with self.assertRaises(ValueError):
                transform_state_umi_ego_to_umi(bad)

            # 5) Corrupted SE(3) closure rejected
            ep_states = np.zeros((5, 20), dtype=np.float32)
            ep_states[:, 0:9] = IDENTITY_POSE9D_F32
            ep_states[:, 10:19] = IDENTITY_POSE9D_F32
            ep_actions = np.zeros((5, 20), dtype=np.float32)
            ep_actions[:, 0:9] = IDENTITY_POSE9D_F32
            ep_actions[:, 10:19] = IDENTITY_POSE9D_F32
            ep_actions[0, 10] = 0.05  # Inject 5 cm inconsistency
            with self.assertRaises(AssertionError):
                verify_episode_geometric_invariants([(0, ep_states, ep_actions)])

    def test_fingerprint_parity_with_pika_exporter(self) -> None:
        if not PIKA_EXPORTER.is_file():
            self.skipTest(f"pika_to_lerobot_pi05.py not found: {PIKA_EXPORTER}")
        exporter_dir = str(PIKA_EXPORTER.parent)
        added_to_path = exporter_dir not in sys.path
        if added_to_path:
            sys.path.insert(0, exporter_dir)
        try:
            import pika_to_lerobot_pi05 as exp

            fp_exp = exp.compute_calibration_fingerprint(
                mode="umi",
                handeye_yaml=None,
                pika_left_offset_m=(0.0, 0.0, 0.0),
                pika_right_offset_m=(0.0, 0.0, 0.0),
                max_open_m=0.0967,
            )
            fp_umi = compute_umi_calibration_fingerprint(
                pika_left_offset_m=(0.0, 0.0, 0.0),
                pika_right_offset_m=(0.0, 0.0, 0.0),
                max_open_m=0.0967,
            )
            self.assertEqual(fp_exp, fp_umi)
        finally:
            if added_to_path:
                try:
                    sys.path.remove(exporter_dir)
                except ValueError:
                    pass

    def test_cli_module_public_reexports(self) -> None:
        """P2-09: data_tools.strip_head_to_umi preserves historical public helper exports."""
        from data_tools import strip_head_to_umi as cli_mod

        expected = (
            "rot6d_col_major_to_rotmat_batch",
            "so3_geodesic_deg_batch",
            "compose_step_deltas_to_chunk_anchored",
            "transform_state_umi_ego_to_umi",
            "compute_exact_vector_stats",
            "compute_umi_calibration_fingerprint",
            "compute_chunk_anchored_stats_from_episodes",
            "verify_episode_geometric_invariants",
            "strip_umi_ego_dataset_to_umi",
            "verify_stripped_umi_dataset",
            "build_arg_parser",
            "main",
        )
        for name in expected:
            self.assertIn(name, cli_mod.__all__)
            self.assertTrue(callable(getattr(cli_mod, name)))

    def test_pandas_metadata_sanitization_and_strict_ordering_guards(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            src = Path(td) / "src_pandas"
            dst = Path(td) / "dst_pandas"
            _make_synthetic_umi_ego_dataset(src, ep_lengths=(8, 10), chunk_size=4)

            # Inject b"pandas" schema metadata (matching merge_datasets output) into meta/episodes
            ep_pf = src / "meta/episodes/chunk-000/file-000.parquet"
            ep_tbl = pq.read_table(ep_pf)
            pd_meta = {
                "index_columns": [],
                "columns": [{"name": c, "field_name": c, "pandas_type": "object"} for c in ep_tbl.column_names],
            }
            ep_tbl_pd = ep_tbl.replace_schema_metadata(
                {b"pandas": json.dumps(pd_meta).encode("utf-8")}
            )
            pq.write_table(ep_tbl_pd, ep_pf)

            # Also add non-zero pika offsets & total_videos in info.json
            deploy_p = src / "meta/autolife_deploy_meta.json"
            dm = json.loads(deploy_p.read_text(encoding="utf-8"))
            dm["pika_left_offset_m"] = [0.012, -0.003, 0.004]
            dm["pika_right_offset_m"] = [0.011, 0.002, -0.005]
            deploy_p.write_text(json.dumps(dm, indent=2), encoding="utf-8")
            info_p = src / "meta/info.json"
            info = json.loads(info_p.read_text(encoding="utf-8"))
            info["total_videos"] = 3
            info_p.write_text(json.dumps(info, indent=2), encoding="utf-8")

            strip_umi_ego_dataset_to_umi(src, dst)

            # Verify b"pandas" footer has ZERO base_0_rgb residue and exact column count
            dst_ep_sc = pq.read_schema(dst / "meta/episodes/chunk-000/file-000.parquet")
            self.assertIn(b"pandas", dst_ep_sc.metadata)
            self.assertNotIn(HEAD_CAM_KEY.encode("utf-8"), dst_ep_sc.metadata[b"pandas"])
            dst_pd_cols = json.loads(dst_ep_sc.metadata[b"pandas"].decode("utf-8"))["columns"]
            self.assertEqual(len(dst_pd_cols), len(dst_ep_sc.names))

            # Verify total_videos updated and fingerprint reflects non-zero offsets
            dst_info = json.loads((dst / "meta/info.json").read_text(encoding="utf-8"))
            self.assertEqual(dst_info["total_videos"], 2)
            dst_dm = json.loads((dst / "meta/autolife_deploy_meta.json").read_text(encoding="utf-8"))
            exp_fp = compute_umi_calibration_fingerprint(
                pika_left_offset_m=(0.012, -0.003, 0.004),
                pika_right_offset_m=(0.011, 0.002, -0.005),
                max_open_m=0.0967,
            )
            self.assertEqual(dst_dm["calibration_fingerprint"], exp_fp)

            # Negative guard 1: missing referenced wrist video file must fail
            bad_ep_tbl = pq.read_table(ep_pf)
            col_i = bad_ep_tbl.column_names.index(f"videos/{LEFT_WRIST_CAM_KEY}/file_index")
            bad_ep_tbl = bad_ep_tbl.set_column(
                col_i, bad_ep_tbl.schema.field(col_i), pa.array([0, 99], type=pa.int64())
            )
            pq.write_table(bad_ep_tbl, ep_pf)
            with self.assertRaises(FileNotFoundError):
                strip_umi_ego_dataset_to_umi(src, Path(td) / "dst_bad_vid")

            # Negative guard 2: out-of-order global index [1, 0, 2, ...] must fail
            pq.write_table(ep_tbl_pd, ep_pf)
            data_pf = src / "data/chunk-000/file-000.parquet"
            dtbl = pq.read_table(data_pf)
            idx_vals = dtbl["index"].to_pylist()
            idx_vals[0], idx_vals[1] = idx_vals[1], idx_vals[0]
            g_col_i = dtbl.column_names.index("index")
            dtbl_bad = dtbl.set_column(
                g_col_i, dtbl.schema.field(g_col_i), pa.array(idx_vals, type=pa.int64())
            )
            pq.write_table(dtbl_bad, data_pf)
            with self.assertRaises(ValueError):
                strip_umi_ego_dataset_to_umi(src, Path(td) / "dst_bad_idx")

            # Negative guard 3: interleaved episode_index [1, 0, 1, ...] must fail
            ep_vals = dtbl["episode_index"].to_pylist()
            ep_vals[0] = 1
            ep_col_i = dtbl.column_names.index("episode_index")
            dtbl_bad_ep = dtbl.set_column(
                ep_col_i, dtbl.schema.field(ep_col_i), pa.array(ep_vals, type=pa.int64())
            )
            pq.write_table(dtbl_bad_ep, data_pf)
            with self.assertRaises(ValueError):
                strip_umi_ego_dataset_to_umi(src, Path(td) / "dst_bad_ep")

            # Negative guard 4: bare 'base_0_rgb' in metadata must be rejected by guard
            with self.assertRaises(AssertionError):
                check_metadata_no_head_camera({b"custom": b"base_0_rgb"}, "test_ctx")

            # Negative guard 5: NaN injected into destination state must be rejected by verify
            dst_pf = dst / "data/chunk-000/file-000.parquet"
            dst_t = pq.read_table(dst_pf)
            dst_st = np.stack(dst_t["observation.state"].to_numpy(zero_copy_only=False)).astype(np.float32)
            dst_st[0, 10] = np.nan
            s_i = dst_t.column_names.index("observation.state")
            s_f = dst_t.schema.field(s_i)
            dst_t_nan = dst_t.set_column(
                s_i, s_f, pa.FixedSizeListArray.from_arrays(pa.array(dst_st.reshape(-1), type=pa.float32()), type=s_f.type)
            )
            pq.write_table(dst_t_nan, dst_pf)
            # Restore clean src before verify call
            pq.write_table(dtbl, data_pf)
            with self.assertRaises(AssertionError):
                verify_stripped_umi_dataset(src, dst, run_scheme_a_dry_run=False)


if __name__ == "__main__":
    unittest.main()
