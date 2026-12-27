#!/usr/bin/env python3
"""``train.domain_adapt`` 各单功能域适应算子独立单元测试。"""

from __future__ import annotations

import argparse
import math
import unittest

import numpy as np
import torch

from policy_contract import (
    HEAD_CAM_KEY,
    IDENTITY_POSE9D_F32,
    LEFT_WRIST_CAM_KEY,
    RIGHT_WRIST_CAM_KEY,
)
from se3_math import rotmat_to_rot6d_col_major, rpy_to_rotmat
from train.domain_adapt import (
    AutolifeDomainAdaptConfig,
    add_domain_adapt_cli_args,
    affine_crop_rotate_chw,
    apply_autolife_domain_adapt_sample,
    apply_color_jitter_chw,
    apply_gaussian_blur_chw,
    apply_photometric_chw,
    augment_state_20d,
    domain_adapt_config_from_dict,
    make_domain_adapt_config,
    validate_domain_adapt_mode,
    warp_head_camera_chw,
    warp_wrist_camera_chw,
)


class TestDomainAdaptModules(unittest.TestCase):
    def test_config_presets_validation_and_dict_cli_parsing(self) -> None:
        v1 = make_domain_adapt_config("v1")
        v2 = make_domain_adapt_config("v2_vis_servo")
        self.assertEqual(v1, AutolifeDomainAdaptConfig())
        self.assertAlmostEqual(v2.state_xyz_noise_std_m, 0.015)
        self.assertAlmostEqual(v2.state_gripper_noise_std, 0.003)

        with self.assertRaises(ValueError):
            make_domain_adapt_config("unknown_preset")
        with self.assertRaises(ValueError):
            AutolifeDomainAdaptConfig(color_jitter_prob=1.5)
        with self.assertRaises(ValueError):
            AutolifeDomainAdaptConfig(color_jitter_prob=True)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            AutolifeDomainAdaptConfig(head_scale_range=(0.8, 0.5))
        with self.assertRaises(ValueError):
            AutolifeDomainAdaptConfig(wrist_scale_range=(0.0, 0.6))
        with self.assertRaises(ValueError):
            validate_domain_adapt_mode("invalid_mode")

        cfg_from_dict = domain_adapt_config_from_dict(
            {"head_scale_range": [0.60, 0.70], "blur_prob": 0.25}, preset="v1"
        )
        self.assertEqual(cfg_from_dict.head_scale_range, (0.60, 0.70))
        self.assertAlmostEqual(cfg_from_dict.blur_prob, 0.25)
        with self.assertRaises(ValueError):
            domain_adapt_config_from_dict({"nonexistent_field": 1})

        parser = argparse.ArgumentParser()
        add_domain_adapt_cli_args(parser)
        ns = parser.parse_args(
            ["--autolife-domain-adapt", "--autolife-da-preset", "v2_vis_servo", "--autolife-da-seed", "77"]
        )
        self.assertTrue(ns.autolife_domain_adapt)
        self.assertEqual(ns.autolife_da_preset, "v2_vis_servo")
        self.assertEqual(ns.autolife_da_seed, 77)

    def test_camera_fov_warp_preserves_dtype_shape_and_identity(self) -> None:
        img_f32 = torch.linspace(0.0, 1.0, 3 * 32 * 40, dtype=torch.float32).reshape(3, 32, 40)
        same = affine_crop_rotate_chw(img_f32, scale=1.0, angle_deg=0.0, tx=0.0, ty=0.0)
        self.assertEqual(same.dtype, torch.float32)
        self.assertEqual(same.shape, img_f32.shape)
        self.assertLess(float((same - img_f32).abs().max().item()), 1e-5)

        img_u8 = (img_f32 * 255.0).round().to(dtype=torch.uint8)
        cfg = make_domain_adapt_config("v1")
        rng = np.random.default_rng(11)
        head_det = warp_head_camera_chw(img_u8, cfg, rng, deterministic_eval=True)
        wrist_det = warp_wrist_camera_chw(img_u8, cfg, rng, deterministic_eval=True)
        self.assertEqual(head_det.dtype, torch.uint8)
        self.assertEqual(wrist_det.dtype, torch.uint8)
        self.assertEqual(head_det.shape, img_u8.shape)
        self.assertEqual(wrist_det.shape, img_u8.shape)

    def test_photometric_jitter_and_gaussian_blur(self) -> None:
        impulse = torch.zeros((3, 15, 15), dtype=torch.float32)
        impulse[:, 7, 7] = 1.0
        blurred = apply_gaussian_blur_chw(impulse, sigma=0.8, kernel_size=3)
        self.assertEqual(blurred.shape, impulse.shape)
        self.assertLess(float(blurred[0, 7, 7].item()), 0.5)
        self.assertGreater(float(blurred[0, 7, 8].item()), 0.05)

        u8_in = (impulse * 255.0).to(dtype=torch.uint8)
        u8_blur = apply_gaussian_blur_chw(u8_in, sigma=0.8, kernel_size=3)
        self.assertEqual(u8_blur.dtype, torch.uint8)

        with self.assertRaises(ValueError):
            apply_gaussian_blur_chw(impulse, sigma=0.8, kernel_size=4)
        with self.assertRaises(ValueError):
            apply_gaussian_blur_chw(impulse, sigma=0.0, kernel_size=3)

        cfg_blur = AutolifeDomainAdaptConfig(
            color_jitter_prob=1.0,
            blur_prob=1.0,
        )
        grad = torch.linspace(0.1, 0.9, 3 * 24 * 24, dtype=torch.float32).reshape(3, 24, 24)
        jittered = apply_color_jitter_chw(grad.clone(), np.random.default_rng(7), cfg_blur)
        self.assertTrue(bool((jittered >= 0.0).all() and (jittered <= 1.0).all()))
        out = apply_photometric_chw(grad, np.random.default_rng(7), cfg_blur)
        self.assertEqual(out.dtype, torch.float32)
        self.assertGreater(float((out - grad).abs().max().item()), 1e-3)

    def test_default_state_noise_is_independent_of_image_count(self) -> None:
        st = torch.tensor([*IDENTITY_POSE9D_F32, 0.04, *IDENTITY_POSE9D_F32, 0.06])
        st[10:13] = torch.tensor([0.1, -0.3, 0.05])
        for preset in ("v1", "v2_vis_servo", "v3_virtual_cam"):
            cfg = make_domain_adapt_config(preset)
            both = [
                augment_state_20d(st, cfg, np.random.default_rng(42), mode=mode)
                for mode in ("umi_ego", "umi")
            ]
            self.assertTrue(torch.equal(*both))
            self.assertFalse(torch.equal(st[:3], both[0][:3]))
            self.assertTrue(torch.equal(st[3:9], both[0][3:9]))
            self.assertTrue(torch.equal(st[13:19], both[0][13:19]))
            self.assertFalse(torch.equal(st[10:13], both[0][10:13]))
        with self.assertRaises(ValueError):
            augment_state_20d(st, cfg, np.random.default_rng(42), mode="umi_ego", state_format="unknown")

    def test_pipeline_seed_reproducibility_and_deterministic_eval(self) -> None:
        cfg = make_domain_adapt_config("v2_vis_servo")
        img = torch.linspace(0.0, 1.0, 3 * 32 * 32, dtype=torch.float32).reshape(3, 32, 32)
        st = torch.zeros(20, dtype=torch.float32)
        st[3:9] = torch.tensor([1.0, 0.0, 0.0, 0.0, 1.0, 0.0])
        st[13:19] = torch.tensor([1.0, 0.0, 0.0, 0.0, 1.0, 0.0])
        sample = {
            HEAD_CAM_KEY: img.clone(),
            LEFT_WRIST_CAM_KEY: img.clone(),
            RIGHT_WRIST_CAM_KEY: img.clone(),
            "observation.state": st.clone(),
        }
        out_a = apply_autolife_domain_adapt_sample(sample, cfg, rng=np.random.default_rng(2026), mode="umi_ego")
        out_b = apply_autolife_domain_adapt_sample(sample, cfg, rng=np.random.default_rng(2026), mode="umi_ego")
        for k in sample:
            self.assertTrue(torch.equal(out_a[k], out_b[k]))

        det = apply_autolife_domain_adapt_sample(sample, cfg, deterministic_eval=True, mode="umi_ego")
        self.assertTrue(torch.equal(det["observation.state"], sample["observation.state"]))

    def test_table_preserves_rotations_and_keeps_3cam_visual_aug(self) -> None:
        R_l = rpy_to_rotmat(math.radians(10.0), math.radians(-6.0), math.radians(20.0))
        R_r = rpy_to_rotmat(math.radians(-12.0), math.radians(14.0), math.radians(-18.0))
        st = np.zeros(20, dtype=np.float32)
        st[0:3] = [0.05, -0.04, 0.08]
        st[3:9] = rotmat_to_rot6d_col_major(R_l).astype(np.float32)
        st[9] = 0.072
        st[10:13] = [-0.03, 0.06, 0.02]
        st[13:19] = rotmat_to_rot6d_col_major(R_r).astype(np.float32)
        st[19] = 0.035

        cfg_v2 = make_domain_adapt_config("v2_vis_servo")
        cfg_no_noise = AutolifeDomainAdaptConfig(
            state_xyz_noise_std_m=0.0,
            state_gripper_noise_std=0.0,
        )
        out_exact = augment_state_20d(
            torch.from_numpy(st),
            cfg_no_noise,
            np.random.default_rng(123),
            mode="umi_ego",
            state_format="canonical_table_e_star_20d",
        ).numpy()
        np.testing.assert_array_equal(out_exact, st)

        out_noisy = augment_state_20d(
            torch.from_numpy(st),
            cfg_v2,
            np.random.default_rng(123),
            mode="umi_ego",
            state_format="canonical_table_e_star_20d",
        ).numpy()
        np.testing.assert_array_equal(out_noisy[3:9], st[3:9])
        np.testing.assert_array_equal(out_noisy[13:19], st[13:19])
        self.assertGreater(float(np.linalg.norm(out_noisy[0:3] - st[0:3])), 0.0)
        self.assertLess(float(np.linalg.norm(out_noisy[0:3] - st[0:3])), 0.05)
        self.assertGreater(float(np.linalg.norm(out_noisy[10:13] - st[10:13])), 0.0)
        self.assertLess(float(np.linalg.norm(out_noisy[10:13] - st[10:13])), 0.05)
        self.assertTrue(
            0.0 <= float(out_noisy[9]) <= cfg_v2.state_gripper_max_open_m
            and 0.0 <= float(out_noisy[19]) <= cfg_v2.state_gripper_max_open_m
        )

        img = torch.linspace(0.0, 1.0, 3 * 32 * 32, dtype=torch.float32).reshape(3, 32, 32)
        sample = {
            HEAD_CAM_KEY: img.clone(),
            LEFT_WRIST_CAM_KEY: img.clone(),
            RIGHT_WRIST_CAM_KEY: img.clone(),
            "observation.state": torch.from_numpy(st.copy()),
        }
        aug_pipe = apply_autolife_domain_adapt_sample(
            sample,
            cfg_no_noise,
            rng=np.random.default_rng(2026),
            mode="umi_ego",
            state_format="canonical_table_e_star_20d",
        )
        np.testing.assert_array_equal(aug_pipe["observation.state"].numpy(), st)
        for cam_key in (HEAD_CAM_KEY, LEFT_WRIST_CAM_KEY, RIGHT_WRIST_CAM_KEY):
            self.assertGreater(float((aug_pipe[cam_key] - img).abs().max().item()), 1e-3)

        with self.assertRaises(ValueError):
            apply_autolife_domain_adapt_sample(
                sample, cfg_v2, mode="umi", state_format="raw_world_20d"
            )

    def test_both_table_translations_are_augmented_with_three_images(self) -> None:
        R_r = rpy_to_rotmat(math.radians(-12.0), math.radians(14.0), math.radians(-18.0))
        table_state = np.zeros(20, dtype=np.float32)
        table_state[0:9] = IDENTITY_POSE9D_F32
        table_state[:3] = [.1, .14, .085]
        table_state[9] = 0.072
        table_state[10:13] = [0.06, -0.24, 0.03]
        table_state[13:19] = rotmat_to_rot6d_col_major(R_r).astype(np.float32)
        table_state[19] = 0.035

        cfg_v2 = make_domain_adapt_config("v2_vis_servo")
        aug_table = augment_state_20d(
            torch.from_numpy(table_state),
            cfg_v2,
            np.random.default_rng(77),
            mode="umi_ego",
            state_format="canonical_table_e_star_20d",
        ).numpy()
        np.testing.assert_array_equal(aug_table[3:9], table_state[3:9])
        self.assertGreater(float(np.linalg.norm(aug_table[:3] - table_state[:3])), 0.0)
        self.assertLess(float(np.linalg.norm(aug_table[:3] - table_state[:3])), 0.05)
        np.testing.assert_array_equal(aug_table[13:19], table_state[13:19])
        self.assertGreater(float(np.linalg.norm(aug_table[10:13] - table_state[10:13])), 0.0)
        self.assertLess(float(np.linalg.norm(aug_table[10:13] - table_state[10:13])), 0.05)
        self.assertTrue(
            0.0 <= float(aug_table[9]) <= cfg_v2.state_gripper_max_open_m
            and 0.0 <= float(aug_table[19]) <= cfg_v2.state_gripper_max_open_m
        )

        img = torch.linspace(0.0, 1.0, 3 * 32 * 32, dtype=torch.float32).reshape(3, 32, 32)
        sample = {
            HEAD_CAM_KEY: img.clone(),
            LEFT_WRIST_CAM_KEY: img.clone(),
            RIGHT_WRIST_CAM_KEY: img.clone(),
            "observation.state": torch.from_numpy(table_state.copy()),
        }
        aug_pipe = apply_autolife_domain_adapt_sample(
            sample,
            cfg_v2,
            rng=np.random.default_rng(2026),
            mode="umi_ego",
            state_format="canonical_table_e_star_20d",
        )
        st_out = aug_pipe["observation.state"].numpy()
        np.testing.assert_array_equal(st_out[3:9], table_state[3:9])
        self.assertGreater(float(np.linalg.norm(st_out[:3] - table_state[:3])), 0.0)
        self.assertLess(float(np.linalg.norm(st_out[:3] - table_state[:3])), 0.05)
        np.testing.assert_array_equal(st_out[13:19], table_state[13:19])
        for cam_key in (HEAD_CAM_KEY, LEFT_WRIST_CAM_KEY, RIGHT_WRIST_CAM_KEY):
            self.assertGreater(float((aug_pipe[cam_key] - img).abs().max().item()), 1e-3)

        cfg_v3 = make_domain_adapt_config("v3_virtual_cam")
        self.assertGreaterEqual(cfg_v3.head_scale_range[0], 0.90)
        self.assertGreaterEqual(cfg_v3.wrist_scale_range[0], 0.90)
        parser = argparse.ArgumentParser()
        add_domain_adapt_cli_args(parser)
        ns_v3 = parser.parse_args(["--autolife-domain-adapt", "--autolife-da-preset", "v3_virtual_cam"])
        self.assertEqual(ns_v3.autolife_da_preset, "v3_virtual_cam")
        det_v3 = apply_autolife_domain_adapt_sample(
            sample, cfg_v3, deterministic_eval=True, mode="umi_ego", state_format="canonical_table_e_star_20d"
        )
        self.assertEqual(det_v3[HEAD_CAM_KEY].shape, img.shape)
        self.assertEqual(det_v3[LEFT_WRIST_CAM_KEY].shape, img.shape)

        cfg_hi_scale = domain_adapt_config_from_dict(
            {
                "wrist_scale_range": [1.0, 1.0],
                "wrist_rot_deg": 0.0,
                "wrist_shift_x": 0.06,
                "wrist_shift_y_range": [0.06, 0.06],
            },
            preset="v3_virtual_cam",
        )
        warped_hi = warp_wrist_camera_chw(img, cfg_hi_scale, np.random.default_rng(123), deterministic_eval=False)
        self.assertGreater(float((warped_hi - img).abs().max().item()), 1e-2)


if __name__ == "__main__":
    unittest.main()
