#!/usr/bin/env python3
"""方案 A π0.5 微调训练包装脚本与 ``train/scheme_a`` 子模块自动化单测。"""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import types
import unittest
from unittest import mock

import numpy as np
import torch

from common import action, contract
from train import domain_adapt_aug as da
from train import train_pi05_scheme_a as tsa
from train.scheme_a import dataset as sa_dataset
from train.scheme_a import dry_run as sa_dry_run
from train.scheme_a import lerobot_patch as sa_patch
from train.scheme_a import metadata as sa_metadata

REAL_DATASET_DIR = Path("/home/shawn/pika_datasets/2_lerobot_pi05")


def _make_valid_meta_dir(
    root: Path,
    *,
    mode: str = "umi_ego",
    chunk_size: int = 50,
    action_semantics: str = "canonical_e_star_20d",
    parquet_storage: str = contract.EXPECTED_PARQUET_ACTION_STORAGE,
) -> Path:
    meta = root / "meta"
    meta.mkdir(parents=True, exist_ok=True)
    expected_state_format = contract.EXPECTED_STATE_FORMAT_BY_MODE[mode]
    cam_features = {
        contract.LEFT_WRIST_CAM_KEY: {"dtype": "video", "shape": [3, 480, 640]},
        contract.RIGHT_WRIST_CAM_KEY: {"dtype": "video", "shape": [3, 480, 640]},
    }
    if mode == "umi_ego":
        cam_features[contract.HEAD_CAM_KEY] = {"dtype": "video", "shape": [3, 480, 640]}
    info = {
        "codebase_version": "v3.0",
        "fps": 30,
        "features": {
            "observation.state": {"dtype": "float32", "shape": [20]},
            "action": {"dtype": "float32", "shape": [20]},
            **cam_features,
        },
    }
    deploy_meta = {
        "schema_version": "1.0",
        "action_semantics": action_semantics,
        "action_chunk_representation": contract.EXPECTED_ACTION_CHUNK_REPRESENTATION,
        "parquet_action_storage": parquet_storage,
        "expected_state_format": expected_state_format,
        "mode": mode,
        "state_dim": 20,
        "action_dim": 20,
        "rotation_6d_order": contract.EXPECTED_ROTATION_6D_ORDER,
        "control_hz": 30.0,
        "chunk_size": chunk_size,
        "calibration_fingerprint": "deadbeef1234",
    }
    stat_block = {
        "min": [-0.5] * 20,
        "max": [0.5] * 20,
        "mean": [0.0] * 20,
        "std": [0.1] * 20,
        "count": [100],
        "q01": [-0.4] * 20,
        "q10": [-0.2] * 20,
        "q50": [0.0] * 20,
        "q90": [0.2] * 20,
        "q99": [0.4] * 20,
    }
    chunk_stats = {
        "observation.state": stat_block,
        "action": {**stat_block, "q01": [-0.25] * 20, "q99": [0.25] * 20},
        "_meta": {
            "schema": contract.EXPECTED_CHUNK_STATS_SCHEMA,
            "chunk_size": chunk_size,
            "action_chunk_representation": contract.EXPECTED_ACTION_CHUNK_REPRESENTATION,
            "state_dim": 20,
            "action_dim": 20,
        },
    }
    (meta / "info.json").write_text(json.dumps(info), encoding="utf-8")
    (meta / "autolife_deploy_meta.json").write_text(json.dumps(deploy_meta), encoding="utf-8")
    (meta / "pi05_chunk_anchored_stats.json").write_text(json.dumps(chunk_stats), encoding="utf-8")
    return root


class _DummyBaseDataset:
    def __init__(self, samples: list[dict[str, torch.Tensor]], *, single_step_stats: dict[str, dict[str, np.ndarray]]):
        self._samples = samples
        self.num_frames = len(samples)
        self.num_episodes = 1
        self.meta = types.SimpleNamespace(stats=single_step_stats, fps=30)

    def __len__(self) -> int:
        return len(self._samples)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        return self._samples[idx]


class TestSchemeATrainingWrapper(unittest.TestCase):
    def test_metadata_validation_and_fail_fast(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = _make_valid_meta_dir(Path(td) / "ok_ego", mode="umi_ego", chunk_size=50)
            bundle = sa_metadata.load_and_validate_scheme_a_metadata(root, expected_chunk_size=50)
            self.assertEqual(bundle.mode, "umi_ego")
            self.assertEqual(bundle.expected_state_format, "canonical_c_e_star_20d")
            self.assertEqual(bundle.expected_empty_cameras, 0)
            self.assertEqual(bundle.chunk_stats_numpy["action"]["q99"].shape, (20,))
            self.assertEqual(bundle.chunk_stats_numpy["action"]["count"].dtype, np.int64)

            with self.assertRaises(ValueError):
                sa_metadata.load_and_validate_scheme_a_metadata(root, expected_chunk_size=16)

            bad_sem = _make_valid_meta_dir(Path(td) / "bad_sem", action_semantics="delta_eef_7d")
            with self.assertRaises(ValueError):
                sa_metadata.load_and_validate_scheme_a_metadata(bad_sem)

            bad_storage = _make_valid_meta_dir(Path(td) / "bad_store", parquet_storage="raw_abs_pose")
            with self.assertRaises(ValueError):
                sa_metadata.load_and_validate_scheme_a_metadata(bad_storage)

            umi_root = _make_valid_meta_dir(Path(td) / "ok_umi", mode="umi", chunk_size=50)
            umi_bundle = sa_metadata.load_and_validate_scheme_a_metadata(umi_root, expected_chunk_size=50)
            self.assertEqual(umi_bundle.expected_state_format, "canonical_inter_hand_e_star_20d")
            self.assertEqual(umi_bundle.expected_empty_cameras, 1)

    def test_config_validation_rejects_relative_actions_and_wrong_empty_cameras(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = _make_valid_meta_dir(Path(td) / "ego", mode="umi_ego", chunk_size=50)
            bundle = sa_metadata.load_and_validate_scheme_a_metadata(root)

            def _make_cfg(**policy_overrides):
                pol = types.SimpleNamespace(
                    type="pi05",
                    use_relative_actions=False,
                    chunk_size=50,
                    empty_cameras=0,
                )
                for k, v in policy_overrides.items():
                    setattr(pol, k, v)
                return types.SimpleNamespace(
                    policy=pol,
                    dataset=types.SimpleNamespace(streaming=False),
                )

            sa_patch.validate_train_pipeline_config(_make_cfg(), bundle)

            with self.assertRaises(ValueError):
                sa_patch.validate_train_pipeline_config(_make_cfg(use_relative_actions=True), bundle)
            with self.assertRaises(ValueError):
                sa_patch.validate_train_pipeline_config(_make_cfg(chunk_size=25), bundle)
            with self.assertRaises(ValueError):
                sa_patch.validate_train_pipeline_config(_make_cfg(empty_cameras=1), bundle)

    def test_dataset_wrapper_composes_se3_and_injects_chunk_stats(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = _make_valid_meta_dir(Path(td) / "ds", chunk_size=10)
            bundle = sa_metadata.load_and_validate_scheme_a_metadata(root, expected_chunk_size=10)

            # 构造 6 步真实移动 + 4 步末帧 I_4 补帧（模拟 episode 尾部 repeat-last-frame）
            step_delta = np.zeros((10, 20), dtype=np.float32)
            # 每步沿 +X_E* 移动 10 mm，绕 Z_E* 旋转 3 deg
            rad = np.deg2rad(3.0)
            c, s = float(np.cos(rad)), float(np.sin(rad))
            for k in range(6):
                # 左臂: dx=0.01, R_z(3 deg), gripper=0.2 + 0.1*k
                step_delta[k, 0:3] = [0.01, 0.0, 0.0]
                step_delta[k, 3:9] = [c, s, 0.0, -s, c, 0.0]
                step_delta[k, 9] = 0.2 + 0.1 * k
                # 右臂: dy=-0.005, I_3, gripper=0.8 - 0.05*k
                step_delta[k, 10:13] = [0.0, -0.005, 0.0]
                step_delta[k, 13:19] = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0]
                step_delta[k, 19] = 0.8 - 0.05 * k
            for k in range(6, 10):
                # 末帧 repeat: I_4 + final gripper
                step_delta[k, 3:9] = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0]
                step_delta[k, 9] = 0.7
                step_delta[k, 13:19] = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0]
                step_delta[k, 19] = 0.55

            base = _DummyBaseDataset(
                [{"action": torch.from_numpy(step_delta.copy()), "observation.state": torch.zeros(20)}],
                single_step_stats={"action": {"q99": np.full(20, 0.003)}},
            )
            wrapped = sa_dataset.SchemeAChunkAnchoredDataset(base, bundle)

            # 1) 验证 dataset.meta.stats["action"] 已被替换为 chunk_anchored 统计量 (0.25 而非 0.003)
            self.assertAlmostEqual(float(wrapped.meta.stats["action"]["q99"][0]), 0.25, places=7)

            # 2) 验证 __getitem__ 实时连乘与 common.action 逐元素一致
            item = wrapped[0]
            comp = item["action"].numpy()
            ref = action.compose_step_deltas_to_chunk_anchored(step_delta, clip_gripper=False).astype(np.float32)
            np.testing.assert_allclose(comp, ref, atol=1e-6)

            # 3) 验证右臂第 6 步累积位移为 -0.030 m，且尾帧 pad 6..9 严格原地保持
            self.assertAlmostEqual(float(comp[5, 11]), -0.030, places=6)
            for k in range(6, 10):
                np.testing.assert_allclose(comp[k], comp[5], atol=1e-6)

            # 4) 验证 checkpoint 元数据落盘（含 pretrained_model 与 pretrained_model_ema）
            ckpt = Path(td) / "ckpt_000100"
            (ckpt / "pretrained_model").mkdir(parents=True)
            (ckpt / "pretrained_model_ema").mkdir(parents=True)
            written = sa_patch.save_scheme_a_checkpoint_metadata(ckpt, bundle, step=100)
            self.assertEqual(len(written), 4)
            for sub in ("pretrained_model", "pretrained_model_ema"):
                self.assertTrue((ckpt / sub / "autolife_deploy_meta.json").is_file())
                saved_meta = json.loads((ckpt / sub / "scheme_a_training_meta.json").read_text())
                self.assertEqual(saved_meta["expected_state_format"], "canonical_c_e_star_20d")
                self.assertEqual(saved_meta["step"], 100)

    def test_analytic_se3_ground_truth_and_sign_flip_mutation_detection(self) -> None:
        """P2-03: 固定解析 SE(3) 真值校验 + 左臂 X 符号翻转变异必须被独立校验立即检出。"""
        with tempfile.TemporaryDirectory() as td:
            root = _make_valid_meta_dir(Path(td) / "analytic_ds", chunk_size=4)
            bundle = sa_metadata.load_and_validate_scheme_a_metadata(root, expected_chunk_size=4)

            # 构造 4 步已知解析步增量（左右臂均有非零平移、90° 旋转与独立夹爪开度；第 4 步为 I_4 尾帧保持）：
            # 左臂：
            #   step 0: t=[0.10, 0, 0], R=Rz(+90°), g=0.25 -> T_cum=[0.10, 0, 0], Rz(+90°)
            #   step 1: t=[0.20, 0, 0.05] (局部 +X 经 Rz(+90°) 变为基帧 +Y!), R=Rx(+90°), g=0.60
            #           -> p=[0.10, 0.20, 0.05], R=Rz(+90°)@Rx(+90°): c0=[0,1,0], c1=[0,0,1]
            #   step 2: t=[0, 0.30, 0] (局部 +Y 经 R_cum[1] 变为基帧 +Z!), R=I_3, g=0.90
            #           -> p=[0.10, 0.20, 0.35], R=Rz(+90°)@Rx(+90°)
            #   step 3: I_4 尾帧保持, g=0.90
            # 右臂：
            #   step 0: t=[0, -0.15, 0.05], R=Ry(+90°) (c0=[0,0,-1], c1=[0,1,0]), g=0.85
            #   step 1: t=[0.10, 0.05, 0] (经 Ry(+90°) 变为 [0, 0.05, -0.10]), R=Ry(-90°), g=0.45
            #           -> p=[0, -0.10, -0.05], R=I_3
            #   step 2: t=[-0.05, 0, 0.20], R=Rz(-90°) (c0=[0,-1,0], c1=[1,0,0]), g=0.15
            #           -> p=[-0.05, -0.10, 0.15], R=Rz(-90°)
            #   step 3: I_4 尾帧保持, g=0.15
            step_delta = np.array(
                [
                    [0.10, 0.00, 0.00, 0.0, 1.0, 0.0, -1.0, 0.0, 0.0, 0.25,
                     0.00, -0.15, 0.05, 0.0, 0.0, -1.0, 0.0, 1.0, 0.0, 0.85],
                    [0.20, 0.00, 0.05, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.60,
                     0.10, 0.05, 0.00, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.45],
                    [0.00, 0.30, 0.00, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.90,
                     -0.05, 0.00, 0.20, 0.0, -1.0, 0.0, 1.0, 0.0, 0.0, 0.15],
                    [0.00, 0.00, 0.00, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.90,
                     0.00, 0.00, 0.00, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.15],
                ],
                dtype=np.float32,
            )
            expected_gt = np.array(
                [
                    [0.10, 0.00, 0.00, 0.0, 1.0, 0.0, -1.0, 0.0, 0.0, 0.25,
                     0.00, -0.15, 0.05, 0.0, 0.0, -1.0, 0.0, 1.0, 0.0, 0.85],
                    [0.10, 0.20, 0.05, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.60,
                     0.00, -0.10, -0.05, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.45],
                    [0.10, 0.20, 0.35, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.90,
                     -0.05, -0.10, 0.15, 0.0, -1.0, 0.0, 1.0, 0.0, 0.0, 0.15],
                    [0.10, 0.20, 0.35, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.90,
                     -0.05, -0.10, 0.15, 0.0, -1.0, 0.0, 1.0, 0.0, 0.0, 0.15],
                ],
                dtype=np.float32,
            )

            sample = {
                "action": torch.from_numpy(step_delta.copy()),
                "action_is_pad": torch.tensor([False, False, False, True]),
                "observation.state": torch.zeros(20, dtype=torch.float32),
            }
            base = _DummyBaseDataset([sample], single_step_stats={})
            wrapped = sa_dataset.SchemeAChunkAnchoredDataset(base, bundle)

            # 1) 核对包装器输出与独立 4x4 SE(3) 参考均严格匹配手算解析真值
            comp_np = wrapped[0]["action"].numpy()
            ref_np = sa_dry_run._independent_se3_chain_reference(step_delta)
            np.testing.assert_allclose(ref_np, expected_gt, atol=1e-6)
            np.testing.assert_allclose(comp_np, expected_gt, atol=1e-6)

            # 2) 未注入变异时 _verify_dataset_samples 通过且误差为 0
            reports = sa_dry_run._verify_dataset_samples(base, wrapped, bundle, action_key="action")
            self.assertEqual(len(reports), 1)
            self.assertLess(reports[0]["compose_parity_err"], 1e-6)

            # 3) 负向变异：将 compose_step_deltas_to_chunk_anchored 左臂 X 位移符号翻转，
            #    验证 _verify_dataset_samples 与 run_dry_run_check 均立即检出并失败（绝不假绿）！
            real_compose = action.compose_step_deltas_to_chunk_anchored

            def _mutated_left_x_sign_flip(step_actions, *, clip_gripper: bool = False):
                out = real_compose(step_actions, clip_gripper=clip_gripper).copy()
                out[..., 0] = -out[..., 0]
                return out

            with (
                mock.patch.object(action, "compose_step_deltas_to_chunk_anchored", side_effect=_mutated_left_x_sign_flip),
                mock.patch.object(sa_dataset, "compose_step_deltas_to_chunk_anchored", side_effect=_mutated_left_x_sign_flip),
            ):
                with self.assertRaisesRegex(AssertionError, "compose parity error"):
                    sa_dry_run._verify_dataset_samples(base, wrapped, bundle, action_key="action")

                with mock.patch(
                    "lerobot.datasets.lerobot_dataset.LeRobotDataset",
                    return_value=_DummyBaseDataset([sample], single_step_stats={}),
                ):
                    with self.assertRaisesRegex(AssertionError, "compose parity error"):
                        sa_dry_run.run_dry_run_check(root, chunk_size=4)

    def test_reset_stale_32d_pretrained_input_features(self) -> None:
        pol_cfg = types.SimpleNamespace(
            pretrained_path="/tmp/pi05_base",
            input_features={
                "observation.state": types.SimpleNamespace(shape=(32,)),
                contract.HEAD_CAM_KEY: types.SimpleNamespace(shape=(3, 224, 224)),
            },
        )
        ds_meta = types.SimpleNamespace(
            features={"observation.state": {"shape": [20]}},
            camera_keys=[contract.HEAD_CAM_KEY, contract.LEFT_WRIST_CAM_KEY],
        )
        changed = sa_patch.reset_stale_pretrained_input_features_if_needed(pol_cfg, ds_meta, is_resume=False)
        self.assertTrue(changed)
        self.assertEqual(pol_cfg.input_features, {})

    def test_cli_reexports_and_lerobot_patch_lifecycle(self) -> None:
        # 1) CLI 入口保留核心符号重导出，确保外部脚本兼容
        self.assertIs(tsa.load_and_validate_scheme_a_metadata, sa_metadata.load_and_validate_scheme_a_metadata)
        self.assertIs(tsa.SchemeAChunkAnchoredDataset, sa_dataset.SchemeAChunkAnchoredDataset)
        self.assertIs(tsa.validate_train_pipeline_config, sa_patch.validate_train_pipeline_config)
        self.assertIs(tsa.save_scheme_a_checkpoint_metadata, sa_patch.save_scheme_a_checkpoint_metadata)
        self.assertIs(tsa.patch_lerobot_train_for_scheme_a, sa_patch.patch_lerobot_train_for_scheme_a)
        self.assertIs(tsa.run_dry_run_check, sa_dry_run.run_dry_run_check)

        # 2) patch_lerobot_train_for_scheme_a 上下文在退出（含异常退出）时严格恢复原函数，且触发 checkpoint 落盘
        from lerobot.scripts import lerobot_train

        orig_make_ds = lerobot_train.make_train_eval_datasets
        orig_make_pol = lerobot_train.make_policy
        orig_save = lerobot_train.save_checkpoint
        orig_update = getattr(lerobot_train, "update_last_checkpoint", None)

        with tempfile.TemporaryDirectory() as td:
            root = _make_valid_meta_dir(Path(td) / "ds", chunk_size=10)
            bundle = sa_metadata.load_and_validate_scheme_a_metadata(root, expected_chunk_size=10)
            ckpt = Path(td) / "ckpt_000050"
            (ckpt / "pretrained_model").mkdir(parents=True)

            holder: dict[str, object] = {"bundle": bundle}
            with mock.patch.object(lerobot_train, "save_checkpoint", return_value="ok"), mock.patch.object(
                lerobot_train, "is_main_process", return_value=True
            ):
                with sa_patch.patch_lerobot_train_for_scheme_a(holder):
                    self.assertIsNot(lerobot_train.make_train_eval_datasets, orig_make_ds)
                    self.assertIsNot(lerobot_train.make_policy, orig_make_pol)
                    lerobot_train.save_checkpoint(ckpt, 50)
                    self.assertEqual(holder["last_step"], 50)
                    self.assertTrue((ckpt / "pretrained_model" / "autolife_deploy_meta.json").is_file())
                    self.assertTrue((ckpt / "pretrained_model" / "scheme_a_training_meta.json").is_file())

        self.assertIs(lerobot_train.make_train_eval_datasets, orig_make_ds)
        self.assertIs(lerobot_train.make_policy, orig_make_pol)
        self.assertIs(lerobot_train.save_checkpoint, orig_save)
        self.assertIs(getattr(lerobot_train, "update_last_checkpoint", None), orig_update)

    def test_real_dataset_dry_run_check(self) -> None:
        if not REAL_DATASET_DIR.is_dir():
            self.skipTest(f"Real dataset not present: {REAL_DATASET_DIR}")
        rep = sa_dry_run.run_dry_run_check(REAL_DATASET_DIR, chunk_size=50)
        self.assertEqual(rep["status"], "PASS")
        self.assertEqual(rep["mode"], "umi_ego")
        self.assertEqual(rep["expected_state_format"], "canonical_c_e_star_20d")
        self.assertEqual(rep["policy_input_state_shape"], [20])
        self.assertEqual(rep["policy_output_action_shape"], [20])
        self.assertLess(rep["unnormalize_max_abs_err"], 1e-5)
        self.assertGreaterEqual(len(rep["samples"]), 2)
        self.assertLess(rep["samples"][-1]["tail_hold_err"], 1e-5)

    def test_domain_adapt_preserves_pure_umi_identity_and_inter_hand_bounds(self) -> None:
        cfg = da.AutolifeDomainAdaptConfig()
        id9 = np.array([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0], dtype=np.float64)
        base_stats = {
            k: np.concatenate([id9, [0.7], [0.05, -0.22, 0.04, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0], [0.6]])
            for k in ("min", "max", "mean", "q01", "q10", "q50", "q90", "q99")
        }
        base_stats["std"] = np.concatenate([np.zeros(9), [0.1], np.full(9, 0.05), [0.1]])
        base_stats["count"] = np.array([100], dtype=np.int64)

        # 1) Pure UMI stats MUST remain unchanged (no head-camera bound expansion)
        umi_stats = da.expand_state_stats_for_domain_adapt(base_stats, cfg, mode="umi")
        for k in base_stats:
            np.testing.assert_array_equal(umi_stats[k], base_stats[k])

        # 2) UMI+Ego stats MUST still expand as before
        ego_stats = da.expand_state_stats_for_domain_adapt(base_stats, cfg, mode="umi_ego")
        self.assertGreater(float(ego_stats["q99"][2]), float(base_stats["q99"][2]) + 0.15)

        # 3) Pure UMI sample aug keeps [0:9] exact I_4, skips camera SE(3) shift/rot, keeps wrist aug
        rng = np.random.default_rng(2026)
        st_in = np.concatenate([id9, [0.75], [0.04, -0.20, 0.05, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0], [0.65]]).astype(np.float32)
        wrist_img = torch.linspace(0.0, 1.0, 3 * 64 * 64, dtype=torch.float32).reshape(3, 64, 64)
        sample = {
            "observation.state": torch.from_numpy(st_in.copy()),
            da.LEFT_WRIST_CAM_KEY: wrist_img.clone(),
            da.RIGHT_WRIST_CAM_KEY: wrist_img.clone(),
        }
        for _ in range(25):
            aug = da.apply_autolife_domain_adapt_sample(sample, cfg, rng=rng, mode="umi")
            st_out = aug["observation.state"].numpy()
            np.testing.assert_array_equal(st_out[0:9], id9.astype(np.float32))
            # Right rot6d untouched; right xyz only small Gaussian proprioception noise (<< 5 cm)
            np.testing.assert_array_equal(st_out[13:19], st_in[13:19])
            self.assertLess(float(np.linalg.norm(st_out[10:13] - st_in[10:13])), 0.04)
            self.assertTrue(0.0 <= float(st_out[9]) <= 1.0 and 0.0 <= float(st_out[19]) <= 1.0)
            # Wrist image augmentation actually ran
            self.assertGreater(float((aug[da.LEFT_WRIST_CAM_KEY] - wrist_img).abs().max().item()), 1e-3)


if __name__ == "__main__":
    unittest.main()
