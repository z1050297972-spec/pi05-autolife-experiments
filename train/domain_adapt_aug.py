"""Optical FOV alignment & domain-randomization augmentation for 30-ep UMI->AutoLife 310 fine-tuning.

Calibrated strictly from measured hardware intrinsics & live causal ablation on AutoLife 310:
- Training Pika D405 (head & wrists): 640x480, fx=393.5, fy=392.5 (78.2 deg HFOV)
- AutoLife 310 rgbd_head_color:       640x480, fx=605.2, fy=605.0 (55.7 deg HFOV -> ratio 0.650)
- AutoLife 310 hand_left/right:       640x480, ~1.63x zoomed vs D405 + ~15-22 deg horizon roll,
  NO black Pika fingers in bottom corners (-> ratio ~0.59, downward vertical shift ty in [-0.08, +0.22])
- Live bottle depth offset:           Z_C up to ~0.77 m vs 30-ep raw max 0.664 m
  -> shared rigid camera-frame SE(3) augmentation (Delta_R_C, Delta_p_C) on BOTH L & R poses in C
     (preserves exact inter-hand SE(3) T_{E*_L <- E*_R} and exact local SE(3) E* actions).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Mapping

import numpy as np
import torch
import torch.nn.functional as F

HEAD_CAM_KEY = "observation.images.base_0_rgb"
LEFT_WRIST_CAM_KEY = "observation.images.left_wrist_0_rgb"
RIGHT_WRIST_CAM_KEY = "observation.images.right_wrist_0_rgb"


@dataclass(frozen=True)
class AutolifeDomainAdaptConfig:
    """Hyperparameters for AutoLife 310 optical FOV alignment + visual/state domain adaptation."""

    # Exact optical crop ratios (fraction of 640x480 retained; smaller = more zoomed in to match 310)
    head_scale_range: tuple[float, float] = (0.58, 0.76)       # centered near 0.650 = 393.5/605.2
    head_shift_xy: tuple[float, float] = (0.07, 0.08)          # normalized [-1, 1] shift half-range
    head_rot_deg: float = 6.0

    # Wrist cameras (dominant visual servoing sensor proved by live causal ablation)
    wrist_scale_range: tuple[float, float] = (0.50, 0.68)      # centered near 0.59 (~1.63x zoom)
    wrist_shift_x: float = 0.10
    wrist_shift_y_range: tuple[float, float] = (-0.06, 0.28)   # covers upper-mid & lower bottle positions
    wrist_rot_deg: float = 24.0                                # covers AutoLife 310 ~15-22 deg tilted wrist horizon

    # Photometric jitter (keeps green bottle hue intact while generalizing across lighting/WB)
    color_jitter_prob: float = 0.85
    contrast_range: tuple[float, float] = (0.75, 1.25)
    brightness_range: tuple[float, float] = (-0.12, 0.12)
    saturation_range: tuple[float, float] = (0.75, 1.25)
    rgb_gain_range: tuple[float, float] = (0.93, 1.07)

    # Head-camera bottom-region black Pika gripper -> light-gray/white appearance randomization
    gripper_recolor_prob: float = 0.55
    # Wrist-camera bottom-corner residual black Pika finger neutralization (310 wrists see no open fingers)
    wrist_corner_recolor_prob: float = 0.50

    # Shared rigid camera-frame SE(3) augmentation applied identically to BOTH hands' T_{C <- E*}
    # (preserves inter-hand T_{E*_L <- E*_R} and leaves local E* action deltas 100% invariant)
    state_shift_prob: float = 0.85
    state_dx_range_m: tuple[float, float] = (-0.06, 0.20)
    state_dy_range_m: tuple[float, float] = (-0.08, 0.06)
    state_dz_range_m: tuple[float, float] = (-0.04, 0.24)      # covers Z_C up to ~0.88 m (live bottle 0.766 m)

    state_rot_prob: float = 0.60
    state_rot_deg_xyz: tuple[float, float, float] = (6.0, 4.0, 4.0)  # pitch/yaw/roll in C frame

    # Small independent proprioception jitter (matches real 310 servo lag / encoder noise)
    state_xyz_noise_std_m: float = 0.004
    state_gripper_noise_std: float = 0.012
    # Optional probability of masking L_xyz_C & R_xyz_C to normalized midpoint (breaks open-loop state memorization!)
    state_xyz_dropout_prob: float = 0.0
    state_xyz_dropout_left_m: tuple[float, float, float] = (-0.06, 0.09, 0.61)
    state_xyz_dropout_right_m: tuple[float, float, float] = (0.14, 0.08, 0.58)

    # Matching expansion of observation.state [q01, q99] bounds for L_xyz_C (0:3), R_xyz_C (10:13),
    # and rot6d (3:9, 13:19) so PI05's 256-bin [-1, +1] state tokenizer never saturates on AutoLife 310
    stats_dx_expand_m: tuple[float, float] = (-0.05, 0.18)
    stats_dy_expand_m: tuple[float, float] = (-0.08, 0.08)
    stats_dz_expand_m: tuple[float, float] = (-0.03, 0.22)
    stats_rot6d_expand: float = 0.06


def make_domain_adapt_config(preset: str = "v1") -> AutolifeDomainAdaptConfig:
    """Build a named AutoLife 310 domain-adaptation config preset."""
    if preset == "v1":
        return AutolifeDomainAdaptConfig()
    if preset == "v2_vis_servo":
        # Calibrated from real AutoLife 310 rollout 182944 pixel measurements:
        # - hand_left/hand_right true effective magnification vs Pika D405 is ~2.1x (crop 0.38..0.52, center 0.45)
        # - 100% shared SE(3) shift + 1.5cm independent per-arm jitter + 30% xyz midpoint dropout + 0.03 gripper noise
        #   forces genuine closed-loop visual servoing for grasp, bimanual handover, and table placement.
        return AutolifeDomainAdaptConfig(
            head_scale_range=(0.58, 0.72),
            head_shift_xy=(0.07, 0.08),
            head_rot_deg=6.0,
            wrist_scale_range=(0.38, 0.52),
            wrist_shift_x=0.10,
            wrist_shift_y_range=(-0.06, 0.26),
            wrist_rot_deg=24.0,
            gripper_recolor_prob=0.60,
            wrist_corner_recolor_prob=0.65,
            state_shift_prob=1.0,
            state_dx_range_m=(-0.10, 0.20),
            state_dy_range_m=(-0.10, 0.10),
            state_dz_range_m=(-0.08, 0.24),
            state_rot_prob=0.70,
            state_rot_deg_xyz=(8.0, 5.0, 5.0),
            state_xyz_noise_std_m=0.015,
            state_gripper_noise_std=0.030,
            state_xyz_dropout_prob=0.30,
            state_xyz_dropout_left_m=(-0.06, 0.09, 0.61),
            state_xyz_dropout_right_m=(0.14, 0.08, 0.58),
            stats_dx_expand_m=(-0.08, 0.18),
            stats_dy_expand_m=(-0.09, 0.09),
            stats_dz_expand_m=(-0.06, 0.22),
            stats_rot6d_expand=0.08,
        )
    raise ValueError(f"Unknown autolife domain-adapt preset: {preset!r} (expected 'v1' or 'v2_vis_servo')")


def expand_state_stats_for_domain_adapt(
    state_stats: Mapping[str, np.ndarray],
    cfg: AutolifeDomainAdaptConfig,
    *,
    mode: str = "umi_ego",
) -> dict[str, np.ndarray]:
    """Return a copy of observation.state stats with L/R xyz & rot6d bounds expanded consistently.

    In pure ``umi`` mode (``canonical_inter_hand_e_star_20d``), dims ``[0:9]`` are exact constant
    ``I_4`` and dims ``[10:19]`` are camera-invariant inter-hand ``T_{E*_L <- E*_R}``, so camera-frame
    depth/shift bound expansion MUST be skipped to preserve exact ``I_4`` normalization and 256-bin
    quantization resolution.
    """
    if mode not in ("umi_ego", "umi"):
        raise ValueError(f"Unsupported mode={mode!r} for expand_state_stats_for_domain_adapt.")
    out = {k: np.array(v, copy=True) for k, v in state_stats.items()}
    if mode == "umi":
        return out
    lo_d = np.array([cfg.stats_dx_expand_m[0], cfg.stats_dy_expand_m[0], cfg.stats_dz_expand_m[0]], dtype=np.float64)
    hi_d = np.array([cfg.stats_dx_expand_m[1], cfg.stats_dy_expand_m[1], cfg.stats_dz_expand_m[1]], dtype=np.float64)
    mean_d = 0.5 * (lo_d + hi_d) * cfg.state_shift_prob

    for offset in (0, 10):
        sl = slice(offset, offset + 3)
        if "min" in out:
            out["min"][sl] = out["min"][sl] + lo_d
        if "q01" in out:
            out["q01"][sl] = out["q01"][sl] + lo_d
        if "q10" in out:
            out["q10"][sl] = out["q10"][sl] + 0.5 * lo_d
        if "mean" in out:
            out["mean"][sl] = out["mean"][sl] + mean_d
        if "q50" in out:
            out["q50"][sl] = out["q50"][sl] + mean_d
        if "q90" in out:
            out["q90"][sl] = out["q90"][sl] + 0.5 * hi_d
        if "q99" in out:
            out["q99"][sl] = out["q99"][sl] + hi_d
        if "max" in out:
            out["max"][sl] = out["max"][sl] + hi_d
        if "std" in out:
            extra_var = ((hi_d - lo_d) ** 2) / 12.0 * cfg.state_shift_prob
            out["std"][sl] = np.sqrt(np.maximum(out["std"][sl] ** 2 + extra_var, 1e-12))

        if cfg.stats_rot6d_expand > 0.0:
            rsl = slice(offset + 3, offset + 9)
            pad = float(cfg.stats_rot6d_expand)
            if "min" in out:
                out["min"][rsl] = np.clip(out["min"][rsl] - pad, -1.0, 1.0)
            if "q01" in out:
                out["q01"][rsl] = np.clip(out["q01"][rsl] - pad, -1.0, 1.0)
            if "q99" in out:
                out["q99"][rsl] = np.clip(out["q99"][rsl] + pad, -1.0, 1.0)
            if "max" in out:
                out["max"][rsl] = np.clip(out["max"][rsl] + pad, -1.0, 1.0)
    return out


def _euler_xyz_matrix(rx_deg: float, ry_deg: float, rz_deg: float) -> np.ndarray:
    rx, ry, rz = math.radians(rx_deg), math.radians(ry_deg), math.radians(rz_deg)
    cx, sx = math.cos(rx), math.sin(rx)
    cy, sy = math.cos(ry), math.sin(ry)
    cz, sz = math.cos(rz), math.sin(rz)
    Rx = np.array([[1.0, 0.0, 0.0], [0.0, cx, -sx], [0.0, sx, cx]], dtype=np.float64)
    Ry = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]], dtype=np.float64)
    Rz = np.array([[cz, -sz, 0.0], [sz, cz, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    return Rz @ Ry @ Rx


def _rot6d_col_major_to_mat(r6: np.ndarray) -> np.ndarray:
    c0 = r6[0:3].astype(np.float64)
    c1 = r6[3:6].astype(np.float64)
    n0 = np.linalg.norm(c0)
    u0 = c0 / n0 if n0 > 1e-12 else np.array([1.0, 0.0, 0.0], dtype=np.float64)
    c1_orth = c1 - float(np.dot(u0, c1)) * u0
    n1 = np.linalg.norm(c1_orth)
    u1 = c1_orth / n1 if n1 > 1e-12 else np.array([0.0, 1.0, 0.0], dtype=np.float64)
    u2 = np.cross(u0, u1)
    return np.column_stack((u0, u1, u2))


def _mat_to_rot6d_col_major(R: np.ndarray) -> np.ndarray:
    return np.concatenate((R[:, 0], R[:, 1]), axis=0)


def _affine_crop_rotate_chw(
    img: torch.Tensor,
    *,
    scale: float,
    angle_deg: float,
    tx: float,
    ty: float,
) -> torch.Tensor:
    """Pixel-isotropic center-crop + shift + rotation in one bilinear grid_sample pass.

    Input & output: CHW tensor (3, H, W), preserving uint8 or float32 [0, 1].
    ``scale`` is fraction of source FOV retained (e.g. 0.65 zooms in 1.54x).
    """
    was_uint8 = img.dtype == torch.uint8
    x = img.to(dtype=torch.float32) / 255.0 if was_uint8 else img.to(dtype=torch.float32)
    _, h, w = x.shape
    aspect = float(w) / float(h)
    rad = math.radians(angle_deg)
    c, s = math.cos(rad), math.sin(rad)

    theta = torch.tensor(
        [
            [scale * c, -scale * s / aspect, tx],
            [scale * s * aspect, scale * c, ty],
        ],
        dtype=torch.float32,
        device=x.device,
    ).unsqueeze(0)
    grid = F.affine_grid(theta, size=(1, 3, h, w), align_corners=False)
    warped = F.grid_sample(
        x.unsqueeze(0),
        grid,
        mode="bilinear",
        padding_mode="border",
        align_corners=False,
    ).squeeze(0)
    warped = warped.clamp_(0.0, 1.0)
    if was_uint8:
        return (warped * 255.0).round().to(dtype=torch.uint8)
    return warped


def _apply_photometric_chw(
    img: torch.Tensor,
    rng: np.random.Generator,
    cfg: AutolifeDomainAdaptConfig,
    *,
    recolor_bottom_black_grippers: bool = False,
    recolor_wrist_black_corners: bool = False,
) -> torch.Tensor:
    was_uint8 = img.dtype == torch.uint8
    x = img.to(dtype=torch.float32) / 255.0 if was_uint8 else img.clone().to(dtype=torch.float32)

    if recolor_bottom_black_grippers and float(rng.random()) < cfg.gripper_recolor_prob:
        # Soft-masked lifting of dark neutral plastic pixels in bottom 44% (black Pika grippers -> white/light-gray),
        # strictly excluding green bottle and warm brown wood pixels.
        _, h, _ = x.shape
        y_cut = int(round(h * 0.56))
        bot = x[:, y_cut:, :]
        c_max = bot.max(dim=0).values
        c_min = bot.min(dim=0).values
        c_mean = bot.mean(dim=0)
        sat = c_max - c_min
        not_green = ((bot[1] - bot[0]) < 0.03) & ((bot[1] - bot[2]) < 0.03)
        not_warm = (bot[0] - bot[2]) < 0.06
        w_dark = ((0.25 - c_mean) / 0.10).clamp(0.0, 1.0)
        w_gray = ((0.08 - sat) / 0.04).clamp(0.0, 1.0)
        alpha = (w_dark * w_gray) * (not_green & not_warm).to(dtype=torch.float32)
        if float(alpha.max().item()) > 0.05:
            lift = float(rng.uniform(0.48, 0.74))
            tint = torch.tensor(
                [lift * float(rng.uniform(0.97, 1.03)) for _ in range(3)],
                dtype=torch.float32,
                device=x.device,
            ).view(3, 1, 1)
            lifted = (bot + tint).clamp(0.0, 0.92)
            x[:, y_cut:, :] = bot * (1.0 - alpha.unsqueeze(0)) + lifted * alpha.unsqueeze(0)

    if recolor_wrist_black_corners and float(rng.random()) < cfg.wrist_corner_recolor_prob:
        # Soft-masked neutralization of residual black Pika finger tips strictly in bottom outer corners
        _, h, w = x.shape
        y_cut = int(round(h * 0.72))
        x_l = int(round(w * 0.26))
        x_r = int(round(w * 0.74))
        bg = x[:, int(round(h * 0.45)) : int(round(h * 0.65)), :].mean(dim=(1, 2), keepdim=True)
        bg = (bg * float(rng.uniform(0.85, 1.12))).clamp(0.18, 0.82)
        for xs, xe in ((0, x_l), (x_r, w)):
            patch = x[:, y_cut:, xs:xe]
            c_max = patch.max(dim=0).values
            c_min = patch.min(dim=0).values
            c_mean = patch.mean(dim=0)
            sat = c_max - c_min
            not_green = ((patch[1] - patch[0]) < 0.02) & ((patch[1] - patch[2]) < 0.02)
            w_dark = ((0.16 - c_mean) / 0.07).clamp(0.0, 1.0)
            w_gray = ((0.06 - sat) / 0.03).clamp(0.0, 1.0)
            alpha = (w_dark * w_gray) * not_green.to(dtype=torch.float32) * 0.85
            if float(alpha.max().item()) > 0.05:
                x[:, y_cut:, xs:xe] = patch * (1.0 - alpha.unsqueeze(0)) + bg.expand_as(patch) * alpha.unsqueeze(0)

    if float(rng.random()) < cfg.color_jitter_prob:
        contrast = float(rng.uniform(*cfg.contrast_range))
        brightness = float(rng.uniform(*cfg.brightness_range))
        sat = float(rng.uniform(*cfg.saturation_range))
        gains = torch.tensor(
            [float(rng.uniform(*cfg.rgb_gain_range)) for _ in range(3)],
            dtype=torch.float32,
            device=x.device,
        ).view(3, 1, 1)

        mean = x.mean(dim=(1, 2), keepdim=True)
        x = (x - mean) * contrast + mean + brightness
        gray = (0.2989 * x[0] + 0.5870 * x[1] + 0.1140 * x[2]).unsqueeze(0)
        x = gray + (x - gray) * sat
        x = x * gains
        x = x.clamp_(0.0, 1.0)

    if was_uint8:
        return (x * 255.0).round().to(dtype=torch.uint8)
    return x


def apply_autolife_domain_adapt_sample(
    item: dict[str, Any],
    cfg: AutolifeDomainAdaptConfig,
    rng: np.random.Generator | None = None,
    *,
    deterministic_eval: bool = False,
    mode: str = "umi_ego",
) -> dict[str, Any]:
    """Apply calibrated AutoLife 310 FOV alignment + domain randomization to one training sample."""
    if mode not in ("umi_ego", "umi"):
        raise ValueError(f"Unsupported mode={mode!r} for apply_autolife_domain_adapt_sample.")
    g = rng if rng is not None else np.random.default_rng()
    out = dict(item)

    # 1. Head camera (base_0_rgb): 65% optical FOV alignment + small jitter
    if HEAD_CAM_KEY in out and isinstance(out[HEAD_CAM_KEY], torch.Tensor):
        if deterministic_eval:
            scale, angle, tx, ty = 0.65, 0.0, 0.0, 0.0
        else:
            scale = float(g.uniform(*cfg.head_scale_range))
            angle = float(g.uniform(-cfg.head_rot_deg, cfg.head_rot_deg))
            tx = float(g.uniform(-cfg.head_shift_xy[0], cfg.head_shift_xy[0]))
            ty = float(g.uniform(-cfg.head_shift_xy[1], cfg.head_shift_xy[1]))
        img = _affine_crop_rotate_chw(out[HEAD_CAM_KEY], scale=scale, angle_deg=angle, tx=tx, ty=ty)
        if not deterministic_eval:
            img = _apply_photometric_chw(img, g, cfg, recolor_bottom_black_grippers=True)
        out[HEAD_CAM_KEY] = img

    # 2. Wrist cameras (left_wrist_0_rgb, right_wrist_0_rgb): optical FOV alignment + vertical shift + roll
    for cam_key in (LEFT_WRIST_CAM_KEY, RIGHT_WRIST_CAM_KEY):
        if cam_key in out and isinstance(out[cam_key], torch.Tensor):
            if deterministic_eval:
                scale = 0.5 * (cfg.wrist_scale_range[0] + cfg.wrist_scale_range[1])
                angle, tx, ty = 0.0, 0.0, 0.06
            else:
                scale = float(g.uniform(*cfg.wrist_scale_range))
                angle = float(g.uniform(-cfg.wrist_rot_deg, cfg.wrist_rot_deg))
                max_shift = max(0.0, 1.0 - scale - 0.02)
                tx = float(np.clip(g.uniform(-cfg.wrist_shift_x, cfg.wrist_shift_x), -max_shift, max_shift))
                ty = float(np.clip(g.uniform(*cfg.wrist_shift_y_range), -max_shift, max_shift))
            img = _affine_crop_rotate_chw(out[cam_key], scale=scale, angle_deg=angle, tx=tx, ty=ty)
            if not deterministic_eval:
                img = _apply_photometric_chw(
                    img,
                    g,
                    cfg,
                    recolor_bottom_black_grippers=False,
                    recolor_wrist_black_corners=True,
                )
            out[cam_key] = img

    # 3. State augmentation:
    #    - umi_ego (canonical_c_e_star_20d): shared rigid camera-frame SE(3) aug + proprioception noise
    #    - umi (canonical_inter_hand_e_star_20d): keep [0:9] locked to exact I_4 and skip camera-frame
    #      SE(3) shift/rot (T_{E*_L<-E*_R} is camera-invariant); apply small proprioception jitter only
    #      to right inter-hand position [10:13] and grippers [9, 19].
    if not deterministic_eval and "observation.state" in out and isinstance(out["observation.state"], torch.Tensor):
        st = out["observation.state"]
        if st.ndim == 1 and st.shape[0] == 20:
            st_np = st.detach().cpu().numpy().astype(np.float64, copy=True)

            if mode == "umi":
                st_np[0:9] = np.array([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0], dtype=np.float64)
                if cfg.state_xyz_noise_std_m > 0.0:
                    st_np[10:13] += g.normal(0.0, cfg.state_xyz_noise_std_m, size=3)
                if cfg.state_gripper_noise_std > 0.0:
                    st_np[9] = float(np.clip(st_np[9] + g.normal(0.0, cfg.state_gripper_noise_std), 0.0, 1.0))
                    st_np[19] = float(np.clip(st_np[19] + g.normal(0.0, cfg.state_gripper_noise_std), 0.0, 1.0))
            else:
                if float(g.random()) < cfg.state_rot_prob:
                    dR = _euler_xyz_matrix(
                        float(g.uniform(-cfg.state_rot_deg_xyz[0], cfg.state_rot_deg_xyz[0])),
                        float(g.uniform(-cfg.state_rot_deg_xyz[1], cfg.state_rot_deg_xyz[1])),
                        float(g.uniform(-cfg.state_rot_deg_xyz[2], cfg.state_rot_deg_xyz[2])),
                    )
                    for offset in (0, 10):
                        st_np[offset : offset + 3] = dR @ st_np[offset : offset + 3]
                        R_cur = _rot6d_col_major_to_mat(st_np[offset + 3 : offset + 9])
                        st_np[offset + 3 : offset + 9] = _mat_to_rot6d_col_major(dR @ R_cur)

                if cfg.state_xyz_dropout_prob > 0.0 and float(g.random()) < cfg.state_xyz_dropout_prob:
                    st_np[0:3] = np.asarray(cfg.state_xyz_dropout_left_m, dtype=np.float64)
                    st_np[10:13] = np.asarray(cfg.state_xyz_dropout_right_m, dtype=np.float64)
                else:
                    if float(g.random()) < cfg.state_shift_prob:
                        dp = np.array(
                            [
                                float(g.uniform(*cfg.state_dx_range_m)),
                                float(g.uniform(*cfg.state_dy_range_m)),
                                float(g.uniform(*cfg.state_dz_range_m)),
                            ],
                            dtype=np.float64,
                        )
                        st_np[0:3] += dp
                        st_np[10:13] += dp

                    if cfg.state_xyz_noise_std_m > 0.0:
                        st_np[0:3] += g.normal(0.0, cfg.state_xyz_noise_std_m, size=3)
                        st_np[10:13] += g.normal(0.0, cfg.state_xyz_noise_std_m, size=3)

                if cfg.state_gripper_noise_std > 0.0:
                    st_np[9] = float(np.clip(st_np[9] + g.normal(0.0, cfg.state_gripper_noise_std), 0.0, 1.0))
                    st_np[19] = float(np.clip(st_np[19] + g.normal(0.0, cfg.state_gripper_noise_std), 0.0, 1.0))

            out["observation.state"] = torch.from_numpy(st_np.astype(np.float32)).to(dtype=st.dtype, device=st.device)

    return out
