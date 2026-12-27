#!/usr/bin/env python3
"""π0.5 块锚定微调训练包装脚本与 ``train/chunk_anchored`` 单功能子模块自动化单测。"""

from __future__ import annotations

import ast
import json
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest import mock

import numpy as np
import torch

import policy_contract
from train import domain_adapt as da
from train import train_pi05 as tsa
from train.chunk_anchored import checkpoint_meta as sa_ckpt_meta
from train.chunk_anchored import dataset as sa_dataset
from train.chunk_anchored import dry_run as sa_dry_run
from train.chunk_anchored import feature_reset as sa_feat_reset
from train.chunk_anchored import lerobot_patch as sa_patch
from train.chunk_anchored import metadata as sa_metadata
from train.chunk_anchored import pretrained_loader as sa_pre_loader

REPO_ROOT = Path(__file__).resolve().parents[3]
REAL_DATASET_DIR = Path("/home/shawn/pika_datasets/2_lerobot_pi05")


def _make_valid_meta_dir(
    root: Path,
    *,
    mode: str = "umi_ego",
    chunk_size: int = 50,
    action_semantics: str = "canonical_e_star_20d",
    parquet_storage: str = policy_contract.EXPECTED_PARQUET_ACTION_STORAGE,
    expected_state_format: str | None = None,
) -> Path:
    meta = root / "meta"
    meta.mkdir(parents=True, exist_ok=True)
    resolved_state_format = (
        policy_contract.EXPECTED_STATE_FORMAT_BY_MODE[mode]
        if expected_state_format is None
        else expected_state_format
    )
    cam_features = {
        policy_contract.LEFT_WRIST_CAM_KEY: {"dtype": "video", "shape": [3, 480, 640]},
        policy_contract.RIGHT_WRIST_CAM_KEY: {"dtype": "video", "shape": [3, 480, 640]},
    }
    if mode == "umi_ego":
        cam_features[policy_contract.HEAD_CAM_KEY] = {"dtype": "video", "shape": [3, 480, 640]}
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
        "action_chunk_representation": policy_contract.EXPECTED_ACTION_CHUNK_REPRESENTATION,
        "parquet_action_storage": parquet_storage,
        "expected_state_format": resolved_state_format,
        "table_axes": list(policy_contract.TABLE_AXES),
        "table_fingerprint": "b" * 64,
        "mode": mode,
        "state_dim": 20,
        "action_dim": 20,
        "rotation_6d_order": policy_contract.EXPECTED_ROTATION_6D_ORDER,
        "control_hz": 30.0,
        "chunk_size": chunk_size,
        "gripper_unit": policy_contract.EXPECTED_GRIPPER_UNIT,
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
            "schema": policy_contract.EXPECTED_CHUNK_STATS_SCHEMA,
            "expected_state_format": resolved_state_format,
            "table_fingerprint": "b" * 64,
            "chunk_size": chunk_size,
            "action_chunk_representation": policy_contract.EXPECTED_ACTION_CHUNK_REPRESENTATION,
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


class TestChunkAnchoredTrainingWrapper(unittest.TestCase):
    def test_train_package_ast_dependency_whitelist_and_zero_reinvention(self) -> None:
        train_dir = REPO_ROOT / "policy" / "train"
        tests_train_dir = REPO_ROOT / "tests" / "train"

        allowed_in_repo = {"train", "se3_math", "relative_pose", "gripper_mapping", "policy_contract"}
        forbidden_in_repo = {
            "rigid_body",
            "robot_kinematics",
            "spatial_calibration",
            "embodiment_specs",
            "device_connect",
            "virtual_camera",
            "robot_safety",
            "robot_posture",
            "data_pipeline",
            "inference",
            "verification",
            "studio",
            "tests",
        }
        scan_parents = [REPO_ROOT, *(REPO_ROOT / c for c in ("core", "embodiment", "policy", "robot_ops"))]
        for parent_dir in scan_parents:
            if not parent_dir.is_dir():
                continue
            for child in parent_dir.iterdir():
                if child.is_dir() and not child.name.startswith(".") and (child / "__init__.py").is_file():
                    if child.name not in allowed_in_repo:
                        forbidden_in_repo.add(child.name)

        allowed_third_party = {"numpy", "torch", "lerobot", "safetensors"}
        stdlib_names = set(sys.stdlib_module_names) | set(sys.builtin_module_names) | {"__future__"}
        allowed_top_imports = stdlib_names | allowed_in_repo | allowed_third_party

        forbidden_legacy_modules = (
            "relative_pose.contract_20d",
            "relative_pose.inter_hand_state",
            "relative_pose.gripper_norm",
            "relative_pose.chunk_composition",
        )
        forbidden_duplicate_defs = {
            "_affine_crop_rotate_chw",
            "_apply_photometric_chw",
            "_augment_state_20d",
            "_bound",
            "_frozen_vec",
            "_req_finite_float",
            "_resolve_effective_state_format",
            "_strict_bool",
            "_validate_gripper_max_open_m",
            "_validate_non_negative",
            "_validate_prob",
        }
        forbidden_dead_aliases = {
            "_affine_crop_rotate_chw",
            "_apply_photometric_chw",
            "_augment_state_20d",
            "_check_local_pretrained_weights_exist",
            "_load_policy_staggered",
            "_verify_loaded_pretrained_weights",
        }

        train_py_files = sorted(train_dir.rglob("*.py"))
        self.assertGreaterEqual(len(train_py_files), 15)

        for py_path in train_py_files:
            rel_path = py_path.relative_to(REPO_ROOT)
            tree = ast.parse(py_path.read_text(encoding="utf-8"), filename=str(py_path))
            pkg_depth = len(rel_path.parent.parts)

            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        top = alias.name.split(".")[0]
                        self.assertNotIn(top, forbidden_in_repo, f"Forbidden repo import {alias.name!r} in {rel_path}")
                        self.assertIn(top, allowed_top_imports, f"Unlisted import {alias.name!r} in {rel_path}")
                        for legacy in forbidden_legacy_modules:
                            self.assertFalse(
                                alias.name == legacy or alias.name.startswith(f"{legacy}."),
                                f"Legacy module {alias.name!r} imported in {rel_path}",
                            )
                elif isinstance(node, ast.ImportFrom):
                    if node.level > 0:
                        self.assertLessEqual(
                            node.level, pkg_depth, f"Relative import escapes train/ package in {rel_path}"
                        )
                    elif node.module:
                        top = node.module.split(".")[0]
                        self.assertNotIn(top, forbidden_in_repo, f"Forbidden repo import {node.module!r} in {rel_path}")
                        self.assertIn(top, allowed_top_imports, f"Unlisted import {node.module!r} in {rel_path}")
                        for legacy in forbidden_legacy_modules:
                            self.assertFalse(
                                node.module == legacy or node.module.startswith(f"{legacy}."),
                                f"Legacy module {node.module!r} imported in {rel_path}",
                            )
                        if node.module == "relative_pose":
                            imported_names = {a.name for a in node.names}
                            self.assertTrue(
                                imported_names.isdisjoint(
                                    {"contract_20d", "inter_hand_state", "gripper_norm", "chunk_composition"}
                                ),
                                f"Legacy relative_pose submodule imported in {rel_path}: {imported_names}",
                            )
                elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    self.assertNotIn(
                        node.name,
                        forbidden_duplicate_defs,
                        f"Duplicate private helper {node.name!r} defined in {rel_path}",
                    )
                elif isinstance(node, ast.Assign):
                    for target in node.targets:
                        if isinstance(target, ast.Name):
                            self.assertNotIn(
                                target.id,
                                forbidden_dead_aliases,
                                f"Dead private compatibility alias {target.id!r} in {rel_path}",
                            )

        for test_py in sorted(tests_train_dir.rglob("*.py")):
            rel_test = test_py.relative_to(REPO_ROOT)
            tree = ast.parse(test_py.read_text(encoding="utf-8"), filename=str(test_py))
            for node in ast.walk(tree):
                if isinstance(node, ast.ImportFrom) and node.module:
                    for legacy in forbidden_legacy_modules:
                        self.assertFalse(
                            node.module == legacy or node.module.startswith(f"{legacy}."),
                            f"Legacy module {node.module!r} imported in {rel_test}",
                        )
                    if node.module == "relative_pose":
                        imported_names = {a.name for a in node.names}
                        self.assertTrue(
                            imported_names.isdisjoint(
                                {"contract_20d", "inter_hand_state", "gripper_norm", "chunk_composition"}
                            ),
                            f"Legacy relative_pose submodule imported in {rel_test}: {imported_names}",
                        )

    def test_metadata_validation_and_fail_fast(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = _make_valid_meta_dir(Path(td) / "ok_ego", mode="umi_ego", chunk_size=50)
            bundle = sa_metadata.load_and_validate_chunk_anchored_metadata(root, expected_chunk_size=50)
            self.assertEqual(bundle.mode, "umi_ego")
            self.assertEqual(bundle.expected_state_format, "canonical_table_e_star_20d")
            self.assertEqual(bundle.expected_empty_cameras, 0)
            self.assertEqual(bundle.chunk_stats_numpy["action"]["q99"].shape, (20,))
            self.assertEqual(bundle.chunk_stats_numpy["action"]["count"].dtype, np.int64)

            with self.assertRaises(ValueError):
                sa_metadata.load_and_validate_chunk_anchored_metadata(root, expected_chunk_size=16)

            bad_fmt = _make_valid_meta_dir(Path(td) / "bad_fmt", expected_state_format="unknown_e_star_20d")
            with self.assertRaisesRegex(ValueError, "expected_state_format"):
                sa_metadata.load_and_validate_chunk_anchored_metadata(bad_fmt)

            self.assertEqual(bundle.deploy_meta["table_axes"], ["into_table", "left", "up"])
            mutated = _make_valid_meta_dir(Path(td) / "wrong_table")
            path = mutated / "meta/pi05_chunk_anchored_stats.json"
            raw = json.loads(path.read_text())
            raw["_meta"]["table_fingerprint"] = "a" * 64
            path.write_text(json.dumps(raw))
            with self.assertRaisesRegex(ValueError, "table_fingerprint"):
                sa_metadata.load_and_validate_chunk_anchored_metadata(mutated)

            bad_sem = _make_valid_meta_dir(Path(td) / "bad_sem", action_semantics="delta_eef_7d")
            with self.assertRaises(ValueError):
                sa_metadata.load_and_validate_chunk_anchored_metadata(bad_sem)

            bad_storage = _make_valid_meta_dir(Path(td) / "bad_store", parquet_storage="raw_abs_pose")
            with self.assertRaises(ValueError):
                sa_metadata.load_and_validate_chunk_anchored_metadata(bad_storage)

            bad_unit = _make_valid_meta_dir(Path(td) / "bad_unit")
            dm_bad = json.loads((bad_unit / "meta" / "autolife_deploy_meta.json").read_text(encoding="utf-8"))
            dm_bad["gripper_unit"] = "normalized_01"
            (bad_unit / "meta" / "autolife_deploy_meta.json").write_text(json.dumps(dm_bad), encoding="utf-8")
            with self.assertRaises(ValueError):
                sa_metadata.load_and_validate_chunk_anchored_metadata(bad_unit)

            # 自定义宽量程 gripper_max_open_m > 0.0967（如 0.110 m）贯穿 metadata + dataset + domain_adapt 不被误裁或报错
            wide_root = _make_valid_meta_dir(
                Path(td) / "wide_grip", chunk_size=4, expected_state_format="canonical_table_e_star_20d"
            )
            dm_wide = json.loads((wide_root / "meta" / "autolife_deploy_meta.json").read_text(encoding="utf-8"))
            dm_wide["gripper_max_open_m"] = 0.110
            (wide_root / "meta" / "autolife_deploy_meta.json").write_text(json.dumps(dm_wide), encoding="utf-8")
            cfg_da_zero = da.AutolifeDomainAdaptConfig(
                state_xyz_noise_std_m=0.0,
                state_gripper_noise_std=0.0,
            )
            wide_bundle = sa_metadata.load_and_validate_chunk_anchored_metadata(
                wide_root, expected_chunk_size=4
            )
            self.assertAlmostEqual(wide_bundle.gripper_max_open_m, 0.110, places=9)
            wide_steps = np.zeros((4, 20), dtype=np.float32)
            wide_steps[:, 3:9] = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0]
            wide_steps[:, 13:19] = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0]
            wide_steps[:, 9] = 0.104
            wide_steps[:, 19] = 0.102
            wide_st = np.zeros(20, dtype=np.float32)
            wide_st[0:9] = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0]
            wide_st[9] = 0.104
            wide_st[13:19] = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0]
            wide_st[19] = 0.102
            wide_wrapped = sa_dataset.ChunkAnchoredDataset(
                _DummyBaseDataset(
                    [{"action": torch.from_numpy(wide_steps), "observation.state": torch.from_numpy(wide_st)}],
                    single_step_stats={},
                ),
                wide_bundle,
                domain_adapt_cfg=cfg_da_zero,
            )
            wide_item = wide_wrapped[0]
            self.assertAlmostEqual(float(wide_item["action"][0, 9]), 0.104, places=6)
            self.assertAlmostEqual(float(wide_item["observation.state"][9]), 0.104, places=6)

            umi_root = _make_valid_meta_dir(Path(td) / "ok_umi", mode="umi", chunk_size=50)
            umi_bundle = sa_metadata.load_and_validate_chunk_anchored_metadata(umi_root, expected_chunk_size=50)
            self.assertEqual(umi_bundle.expected_state_format, "canonical_table_e_star_20d")
            self.assertEqual(umi_bundle.expected_empty_cameras, 1)

    def test_config_validation_rejects_relative_actions_and_wrong_empty_cameras(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = _make_valid_meta_dir(Path(td) / "ego", mode="umi_ego", chunk_size=50)
            bundle = sa_metadata.load_and_validate_chunk_anchored_metadata(root)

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
            bundle = sa_metadata.load_and_validate_chunk_anchored_metadata(root, expected_chunk_size=10)

            step_delta = np.zeros((10, 20), dtype=np.float32)
            rad = np.deg2rad(3.0)
            c, s = float(np.cos(rad)), float(np.sin(rad))
            for k in range(6):
                step_delta[k, 0:3] = [0.01, 0.0, 0.0]
                step_delta[k, 3:9] = [c, s, 0.0, -s, c, 0.0]
                step_delta[k, 9] = 0.02 + 0.01 * k
                step_delta[k, 10:13] = [0.0, -0.005, 0.0]
                step_delta[k, 13:19] = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0]
                step_delta[k, 19] = 0.08 - 0.005 * k
            for k in range(6, 10):
                step_delta[k, 3:9] = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0]
                step_delta[k, 9] = 0.07
                step_delta[k, 13:19] = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0]
                step_delta[k, 19] = 0.055

            base = _DummyBaseDataset(
                [{"action": torch.from_numpy(step_delta.copy()), "observation.state": torch.zeros(20)}],
                single_step_stats={"action": {"q99": np.full(20, 0.003)}},
            )
            wrapped = sa_dataset.ChunkAnchoredDataset(base, bundle)

            self.assertAlmostEqual(float(wrapped.meta.stats["action"]["q99"][0]), 0.25, places=7)

            item = wrapped[0]
            comp = item["action"].numpy()
            ref = policy_contract.compose_step_deltas_to_chunk_anchored(
                step_delta, clip_gripper=False
            ).astype(np.float32)
            np.testing.assert_allclose(comp, ref, atol=1e-6)

            self.assertAlmostEqual(float(comp[5, 11]), -0.030, places=6)
            for k in range(6, 10):
                np.testing.assert_allclose(comp[k], comp[5], atol=1e-6)

            ckpt = Path(td) / "ckpt_000100"
            (ckpt / "pretrained_model").mkdir(parents=True)
            (ckpt / "pretrained_model_ema").mkdir(parents=True)
            written = sa_ckpt_meta.save_chunk_anchored_checkpoint_metadata(ckpt, bundle, step=100)
            self.assertEqual(len(written), 4)
            for sub in ("pretrained_model", "pretrained_model_ema"):
                self.assertTrue((ckpt / sub / "autolife_deploy_meta.json").is_file())
                saved_meta = json.loads((ckpt / sub / "pi05_training_meta.json").read_text())
                self.assertEqual(saved_meta["expected_state_format"], "canonical_table_e_star_20d")
                self.assertEqual(saved_meta["step"], 100)

    def test_analytic_se3_ground_truth_and_sign_flip_mutation_detection(self) -> None:
        """固定解析 SE(3) 真值校验 + 左臂 X 符号翻转变异必须被独立校验立即检出。"""
        with tempfile.TemporaryDirectory() as td:
            root = _make_valid_meta_dir(Path(td) / "analytic_ds", chunk_size=4)
            bundle = sa_metadata.load_and_validate_chunk_anchored_metadata(root, expected_chunk_size=4)

            step_delta = np.array(
                [
                    [
                        0.10, 0.00, 0.00, 0.0, 1.0, 0.0, -1.0, 0.0, 0.0, 0.025,
                        0.00, -0.15, 0.05, 0.0, 0.0, -1.0, 0.0, 1.0, 0.0, 0.085,
                    ],
                    [
                        0.20, 0.00, 0.05, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.060,
                        0.10, 0.05, 0.00, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.045,
                    ],
                    [
                        0.00, 0.30, 0.00, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.090,
                        -0.05, 0.00, 0.20, 0.0, -1.0, 0.0, 1.0, 0.0, 0.0, 0.015,
                    ],
                    [
                        0.00, 0.00, 0.00, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.090,
                        0.00, 0.00, 0.00, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.015,
                    ],
                ],
                dtype=np.float32,
            )
            expected_gt = np.array(
                [
                    [
                        0.10, 0.00, 0.00, 0.0, 1.0, 0.0, -1.0, 0.0, 0.0, 0.025,
                        0.00, -0.15, 0.05, 0.0, 0.0, -1.0, 0.0, 1.0, 0.0, 0.085,
                    ],
                    [
                        0.10, 0.20, 0.05, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.060,
                        0.00, -0.10, -0.05, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.045,
                    ],
                    [
                        0.10, 0.20, 0.35, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.090,
                        -0.05, -0.10, 0.15, 0.0, -1.0, 0.0, 1.0, 0.0, 0.0, 0.015,
                    ],
                    [
                        0.10, 0.20, 0.35, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.090,
                        -0.05, -0.10, 0.15, 0.0, -1.0, 0.0, 1.0, 0.0, 0.0, 0.015,
                    ],
                ],
                dtype=np.float32,
            )

            sample = {
                "action": torch.from_numpy(step_delta.copy()),
                "action_is_pad": torch.tensor([False, False, False, True]),
                "observation.state": torch.zeros(20, dtype=torch.float32),
            }
            base = _DummyBaseDataset([sample], single_step_stats={})
            wrapped = sa_dataset.ChunkAnchoredDataset(base, bundle)

            comp_np = wrapped[0]["action"].numpy()
            ref_np = sa_dry_run._independent_se3_chain_reference(step_delta)
            np.testing.assert_allclose(ref_np, expected_gt, atol=1e-6)
            np.testing.assert_allclose(comp_np, expected_gt, atol=1e-6)

            reports = sa_dry_run._verify_dataset_samples(base, wrapped, bundle, action_key="action")
            self.assertEqual(len(reports), 1)
            self.assertLess(reports[0]["compose_parity_err"], 1e-6)

            real_compose = policy_contract.compose_step_deltas_to_chunk_anchored

            def _mutated_left_x_sign_flip(step_actions, *, clip_gripper: bool = False, **kwargs):
                out = real_compose(step_actions, clip_gripper=clip_gripper, **kwargs).copy()
                out[..., 0] = -out[..., 0]
                return out

            with (
                mock.patch.object(
                    policy_contract, "compose_step_deltas_to_chunk_anchored", side_effect=_mutated_left_x_sign_flip
                ),
                mock.patch.object(
                    sa_dataset, "compose_step_deltas_to_chunk_anchored", side_effect=_mutated_left_x_sign_flip
                ),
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
                policy_contract.HEAD_CAM_KEY: types.SimpleNamespace(shape=(3, 224, 224)),
            },
        )
        ds_meta = types.SimpleNamespace(
            features={"observation.state": {"shape": [20]}},
            camera_keys=[policy_contract.HEAD_CAM_KEY, policy_contract.LEFT_WRIST_CAM_KEY],
        )
        changed = sa_feat_reset.reset_stale_pretrained_input_features_if_needed(pol_cfg, ds_meta, is_resume=False)
        self.assertTrue(changed)
        self.assertEqual(pol_cfg.input_features, {})

    def test_pretrained_loader_guards_missing_safetensors(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            empty_dir = Path(td) / "empty_ckpt"
            empty_dir.mkdir()
            with self.assertRaises(FileNotFoundError):
                sa_pre_loader.check_local_pretrained_weights_exist(empty_dir)

            (empty_dir / "model.safetensors").write_bytes(b"")
            with self.assertRaises(FileNotFoundError):
                sa_pre_loader.check_local_pretrained_weights_exist(empty_dir)

            (empty_dir / "model.safetensors").write_bytes(b"ok")
            sa_pre_loader.check_local_pretrained_weights_exist(empty_dir)
            self.assertEqual(sa_pre_loader.load_policy_staggered(lambda: "loaded"), "loaded")

    def test_cli_reexports_and_lerobot_patch_lifecycle(self) -> None:
        self.assertIs(tsa.load_and_validate_chunk_anchored_metadata, sa_metadata.load_and_validate_chunk_anchored_metadata)
        self.assertIs(tsa.ChunkAnchoredDataset, sa_dataset.ChunkAnchoredDataset)
        self.assertIs(tsa.validate_train_pipeline_config, sa_patch.validate_train_pipeline_config)
        self.assertIs(tsa.save_chunk_anchored_checkpoint_metadata, sa_ckpt_meta.save_chunk_anchored_checkpoint_metadata)
        self.assertIs(
            tsa.reset_stale_pretrained_input_features_if_needed,
            sa_feat_reset.reset_stale_pretrained_input_features_if_needed,
        )
        self.assertIs(tsa.patch_lerobot_train_for_chunk_anchored, sa_patch.patch_lerobot_train_for_chunk_anchored)
        self.assertIs(tsa.run_dry_run_check, sa_dry_run.run_dry_run_check)
        self.assertIs(tsa.AutolifeDomainAdaptConfig, da.AutolifeDomainAdaptConfig)
        self.assertIs(tsa.make_domain_adapt_config, da.make_domain_adapt_config)
        self.assertIs(tsa.apply_autolife_domain_adapt_sample, da.apply_autolife_domain_adapt_sample)

        from lerobot.scripts import lerobot_train

        orig_make_ds = lerobot_train.make_train_eval_datasets
        orig_make_pol = lerobot_train.make_policy
        orig_save = lerobot_train.save_checkpoint
        orig_update = getattr(lerobot_train, "update_last_checkpoint", None)

        with tempfile.TemporaryDirectory() as td:
            root = _make_valid_meta_dir(Path(td) / "ds", chunk_size=10)
            bundle = sa_metadata.load_and_validate_chunk_anchored_metadata(root, expected_chunk_size=10)
            ckpt = Path(td) / "ckpt_000050"
            (ckpt / "pretrained_model").mkdir(parents=True)

            holder: dict[str, object] = {"bundle": bundle}
            with mock.patch.object(lerobot_train, "save_checkpoint", return_value="ok"), mock.patch.object(
                lerobot_train, "is_main_process", return_value=True
            ):
                with sa_patch.patch_lerobot_train_for_chunk_anchored(holder):
                    self.assertIsNot(lerobot_train.make_train_eval_datasets, orig_make_ds)
                    self.assertIsNot(lerobot_train.make_policy, orig_make_pol)
                    lerobot_train.save_checkpoint(ckpt, 50)
                    self.assertEqual(holder["last_step"], 50)
                    self.assertTrue((ckpt / "pretrained_model" / "autolife_deploy_meta.json").is_file())
                    self.assertTrue((ckpt / "pretrained_model" / "pi05_training_meta.json").is_file())
                    ordinary = ckpt / "pretrained_model" / "pi05_training_meta.json"
                    original_meta = ordinary.read_bytes()
                    ema = ckpt / "pretrained_model_ema"
                    ema.mkdir()
                    lerobot_train.update_last_checkpoint(ckpt)
                    self.assertEqual(ordinary.read_bytes(), original_meta)
                    self.assertEqual(json.loads((ema / ordinary.name).read_text())["step"], 50)
                    self.assertTrue((ema / "autolife_deploy_meta.json").is_file())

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
        self.assertEqual(rep["expected_state_format"], "canonical_table_e_star_20d")
        self.assertEqual(rep["policy_input_state_shape"], [20])
        self.assertEqual(rep["policy_output_action_shape"], [20])
        self.assertLess(rep["unnormalize_max_abs_err"], 1e-5)
        self.assertGreaterEqual(len(rep["samples"]), 2)
        self.assertLess(rep["samples"][-1]["tail_hold_err"], 1e-5)

    def test_domain_adapt_preserves_both_rotations_and_bounds_table_noise(self) -> None:
        cfg = da.AutolifeDomainAdaptConfig()
        id9 = policy_contract.IDENTITY_POSE9D_F64.copy()
        id9[:3] = [.10, .13, .11]
        rng = np.random.default_rng(2026)
        st_in = np.concatenate(
            [id9, [0.075], [0.04, -0.20, 0.05, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0], [0.065]]
        ).astype(np.float32)
        wrist_img = torch.linspace(0.0, 1.0, 3 * 64 * 64, dtype=torch.float32).reshape(3, 64, 64)
        sample = {
            "observation.state": torch.from_numpy(st_in.copy()),
            da.LEFT_WRIST_CAM_KEY: wrist_img.clone(),
            da.RIGHT_WRIST_CAM_KEY: wrist_img.clone(),
        }
        for _ in range(25):
            aug = da.apply_autolife_domain_adapt_sample(sample, cfg, rng=rng, mode="umi")
            st_out = aug["observation.state"].numpy()
            np.testing.assert_array_equal(st_out[3:9], st_in[3:9])
            self.assertGreater(float(np.linalg.norm(st_out[:3] - st_in[:3])), 0.0)
            self.assertLess(float(np.linalg.norm(st_out[:3] - st_in[:3])), 0.04)
            np.testing.assert_array_equal(st_out[13:19], st_in[13:19])
            self.assertLess(float(np.linalg.norm(st_out[10:13] - st_in[10:13])), 0.04)
            self.assertTrue(
                0.0 <= float(st_out[9]) <= cfg.state_gripper_max_open_m
                and 0.0 <= float(st_out[19]) <= cfg.state_gripper_max_open_m
            )
            self.assertGreater(float((aug[da.LEFT_WRIST_CAM_KEY] - wrist_img).abs().max().item()), 1e-3)

    def test_table_metadata_stats_zero_noise_and_dataset_wrapper(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = _make_valid_meta_dir(
                Path(td) / "table_no_noise",
                mode="umi_ego",
                chunk_size=4,
                expected_state_format="canonical_table_e_star_20d",
            )
            bundle_da = sa_metadata.load_and_validate_chunk_anchored_metadata(root, expected_chunk_size=4)
            saved_stats = json.loads(bundle_da.chunk_stats_path.read_text(encoding="utf-8"))["observation.state"]
            self.assertEqual(bundle_da.mode, "umi_ego")
            self.assertEqual(bundle_da.expected_state_format, "canonical_table_e_star_20d")
            self.assertEqual(bundle_da.expected_empty_cameras, 0)
            for k in saved_stats:
                np.testing.assert_array_equal(
                    bundle_da.chunk_stats_numpy["observation.state"][k],
                    saved_stats[k],
                )

            cfg_no_noise = da.AutolifeDomainAdaptConfig(
                state_xyz_noise_std_m=0.0,
                state_gripper_noise_std=0.0,
            )
            step_delta = np.zeros((4, 20), dtype=np.float32)
            step_delta[:, 3:9] = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0]
            step_delta[:, 13:19] = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0]
            step_delta[:, 9] = 0.08
            step_delta[:, 19] = 0.07
            st0 = np.array(
                [
                    0.02, -0.01, 0.03, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.08,
                    -0.02, 0.04, 0.01, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.07,
                ],
                dtype=np.float32,
            )
            img = torch.linspace(0.0, 1.0, 3 * 32 * 32, dtype=torch.float32).reshape(3, 32, 32)
            base = _DummyBaseDataset(
                [
                    {
                        "action": torch.from_numpy(step_delta.copy()),
                        "observation.state": torch.from_numpy(st0.copy()),
                        policy_contract.HEAD_CAM_KEY: img.clone(),
                        policy_contract.LEFT_WRIST_CAM_KEY: img.clone(),
                        policy_contract.RIGHT_WRIST_CAM_KEY: img.clone(),
                    }
                ],
                single_step_stats={},
            )
            wrapped = sa_dataset.ChunkAnchoredDataset(base, bundle_da, domain_adapt_cfg=cfg_no_noise)
            item = wrapped[0]
            np.testing.assert_array_equal(item["observation.state"].numpy(), st0)
            for cam_key in (
                policy_contract.HEAD_CAM_KEY,
                policy_contract.LEFT_WRIST_CAM_KEY,
                policy_contract.RIGHT_WRIST_CAM_KEY,
            ):
                self.assertGreater(float((item[cam_key] - img).abs().max().item()), 1e-3)

            ckpt = Path(td) / "ckpt_table_no_noise"
            (ckpt / "pretrained_model").mkdir(parents=True)
            sa_ckpt_meta.save_chunk_anchored_checkpoint_metadata(ckpt, bundle_da, step=10)
            saved_train_meta = json.loads((ckpt / "pretrained_model" / "pi05_training_meta.json").read_text())
            self.assertEqual(saved_train_meta["expected_state_format"], "canonical_table_e_star_20d")

            self.assertEqual(saved_train_meta["table_axes"], ["into_table", "left", "up"])
            self.assertEqual(saved_train_meta["table_fingerprint"], "b" * 64)
            bad_umi = _make_valid_meta_dir(
                Path(td) / "bad_umi_format",
                mode="umi",
                chunk_size=4,
                expected_state_format="unknown_20d",
            )
            with self.assertRaises(ValueError):
                sa_metadata.load_and_validate_chunk_anchored_metadata(bad_umi, expected_chunk_size=4)

    def test_table_dataset_wrapper_stats_and_checkpoint(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = _make_valid_meta_dir(
                Path(td) / "ok_table_ego",
                mode="umi_ego",
                chunk_size=4,
                expected_state_format="canonical_table_e_star_20d",
            )
            bundle_da = sa_metadata.load_and_validate_chunk_anchored_metadata(root, expected_chunk_size=4)
            saved_stats = json.loads(bundle_da.chunk_stats_path.read_text(encoding="utf-8"))["observation.state"]
            self.assertEqual(bundle_da.mode, "umi_ego")
            self.assertEqual(bundle_da.expected_state_format, "canonical_table_e_star_20d")
            self.assertEqual(bundle_da.expected_empty_cameras, 0)
            for k in saved_stats:
                np.testing.assert_array_equal(
                    bundle_da.chunk_stats_numpy["observation.state"][k],
                    saved_stats[k],
                )

            id9 = policy_contract.IDENTITY_POSE9D_F32.copy()
            id9[:3] = [.10, .13, .11]
            step_delta = np.zeros((4, 20), dtype=np.float32)
            step_delta[:, 3:9] = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0]
            step_delta[:, 13:19] = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0]
            step_delta[:, 9] = 0.08
            step_delta[:, 19] = 0.07
            table_state = np.concatenate(
                [id9, [0.08], [0.05, -0.22, 0.04, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0], [0.07]]
            ).astype(np.float32)
            img = torch.linspace(0.0, 1.0, 3 * 32 * 32, dtype=torch.float32).reshape(3, 32, 32)
            base = _DummyBaseDataset(
                [
                    {
                        "action": torch.from_numpy(step_delta.copy()),
                        "observation.state": torch.from_numpy(table_state.copy()),
                        policy_contract.HEAD_CAM_KEY: img.clone(),
                        policy_contract.LEFT_WRIST_CAM_KEY: img.clone(),
                        policy_contract.RIGHT_WRIST_CAM_KEY: img.clone(),
                    }
                ],
                single_step_stats={},
            )
            cfg_da = da.make_domain_adapt_config("v2_vis_servo")
            wrapped = sa_dataset.ChunkAnchoredDataset(base, bundle_da, domain_adapt_cfg=cfg_da)
            item = wrapped[0]
            st_out = item["observation.state"].numpy()
            np.testing.assert_array_equal(st_out[3:9], table_state[3:9])
            self.assertGreater(float(np.linalg.norm(st_out[:3] - table_state[:3])), 0.0)
            self.assertLess(float(np.linalg.norm(st_out[:3] - table_state[:3])), 0.05)
            np.testing.assert_array_equal(st_out[13:19], table_state[13:19])
            for cam_key in (
                policy_contract.HEAD_CAM_KEY,
                policy_contract.LEFT_WRIST_CAM_KEY,
                policy_contract.RIGHT_WRIST_CAM_KEY,
            ):
                self.assertGreater(float((item[cam_key] - img).abs().max().item()), 1e-3)

            ckpt = Path(td) / "ckpt_table"
            (ckpt / "pretrained_model").mkdir(parents=True)
            sa_ckpt_meta.save_chunk_anchored_checkpoint_metadata(ckpt, bundle_da, step=20)
            saved_train_meta = json.loads((ckpt / "pretrained_model" / "pi05_training_meta.json").read_text())
            self.assertEqual(saved_train_meta["mode"], "umi_ego")
            self.assertEqual(saved_train_meta["expected_state_format"], "canonical_table_e_star_20d")

    def test_expert_only_fast_forward_loss_and_gradient_parity(self) -> None:
        import gc
        from types import SimpleNamespace
        from lerobot.policies.pi05 import modeling_pi05 as m
        from train.chunk_anchored.expert_fast_forward import install_expert_only_fast_forward

        orig_cm = m.CONFIG_MAPPING["paligemma"]
        orig_get_gemma = m.get_gemma_config
        orig_pg_cls = m.PaliGemmaForConditionalGenerationWithPiGemma
        orig_exp_cls = m.PiGemmaForCausalLM

        def _tiny_paligemma_cfg():
            c = orig_cm()
            c.vision_config.num_hidden_layers = 1
            c.vision_config.hidden_size = 64
            c.vision_config.intermediate_size = 128
            c.vision_config.num_attention_heads = 4
            return c

        def _tiny_pg_cls(config):
            config._vocab_size = 256  # noqa: SLF001
            config.image_token_index = 255
            config.text_config.vocab_size = 256
            return orig_pg_cls(config=config)

        def _tiny_exp_cls(config):
            config.vocab_size = 256
            return orig_exp_cls(config=config)

        try:
            m.CONFIG_MAPPING["paligemma"] = _tiny_paligemma_cfg
            m.PaliGemmaForConditionalGenerationWithPiGemma = _tiny_pg_cls
            m.PiGemmaForCausalLM = _tiny_exp_cls
            m.get_gemma_config = lambda v: m.GemmaConfig(
                width=2048 if v == "gemma_2b" else 1024, depth=2, mlp_dim=128, num_heads=8, num_kv_heads=1, head_dim=256
            )
            for prec, tol in (("float32", 1e-5), ("bfloat16", 3e-2)):
                cfg = m.PI05Config(
                    dtype=prec,
                    train_expert_only=True,
                    gradient_checkpointing=True,
                    chunk_size=8,
                    n_action_steps=8,
                    image_resolution=(64, 64),
                )
                torch.manual_seed(17)
                core = m.PI05Pytorch(cfg)
                core.gradient_checkpointing_enable()
                core.train()

                B = 2
                imgs = [torch.randn(B, 3, 64, 64), torch.randn(B, 3, 64, 64)]
                img_masks = [torch.ones(B, dtype=torch.bool), torch.tensor([True, False])]
                tokens = torch.randint(1, 100, (B, 10))
                masks = torch.ones(B, 10, dtype=torch.bool)
                masks[1, 6:] = False
                actions = torch.randn(B, 8, cfg.max_action_dim)
                noise = torch.randn_like(actions)
                time_t = torch.rand(B)

                core.zero_grad(set_to_none=True)
                loss_ref = core.forward(imgs, img_masks, tokens, masks, actions, noise, time_t)
                loss_ref.mean().backward()
                grads_ref = {
                    k: (None if p.grad is None else p.grad.detach().clone())
                    for k, p in core.named_parameters()
                    if p.requires_grad
                }

                pol_stub = SimpleNamespace(config=cfg, model=core)
                self.assertTrue(install_expert_only_fast_forward(pol_stub))

                core.zero_grad(set_to_none=True)
                loss_fast = core.forward(imgs, img_masks, tokens, masks, actions, noise, time_t)
                loss_fast.mean().backward()
                grads_fast = {
                    k: (None if p.grad is None else p.grad.detach().clone())
                    for k, p in core.named_parameters()
                    if p.requires_grad
                }

                self.assertTrue(torch.isfinite(loss_fast).all())
                self.assertLess(float((loss_ref - loss_fast).abs().max().item()), tol)
                for k, g_ref in grads_ref.items():
                    if g_ref is None:
                        self.assertIsNone(grads_fast[k])
                    else:
                        self.assertTrue(torch.isfinite(grads_fast[k]).all())
                        self.assertLess(float((g_ref - grads_fast[k]).abs().max().item()), tol)

                core.paligemma_with_expert.paligemma.model.language_model.config._attn_implementation = "eager"
                core.paligemma_with_expert.gemma_expert.model.config._attn_implementation = "eager"
                _ = core.forward(imgs, img_masks, tokens, masks, actions, noise, time_t)
                self.assertEqual(
                    core.paligemma_with_expert.paligemma.model.language_model.config._attn_implementation, "sdpa"
                )
                self.assertEqual(core.paligemma_with_expert.gemma_expert.model.config._attn_implementation, "sdpa")

                next(core.paligemma_with_expert.paligemma.parameters()).requires_grad_(True)
                _ = core.forward(imgs, img_masks, tokens, masks, actions, noise, time_t)
                self.assertTrue(core.paligemma_with_expert.gemma_expert.model.gradient_checkpointing)
                self.assertTrue(core.paligemma_with_expert.paligemma.model.language_model.gradient_checkpointing)
                del core, grads_ref, grads_fast, pol_stub
                gc.collect()
        finally:
            m.CONFIG_MAPPING["paligemma"] = orig_cm
            m.get_gemma_config = orig_get_gemma
            m.PaliGemmaForConditionalGenerationWithPiGemma = orig_pg_cls
            m.PiGemmaForCausalLM = orig_exp_cls


if __name__ == "__main__":
    unittest.main()
