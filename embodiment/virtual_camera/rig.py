"""三路纯 RGB 相机统一虚拟相机层与畸变重投影核心模块（零夹爪/位姿/ROS 2 依赖）。"""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
from typing import Any, Literal, Mapping

import numpy as np

from se3_math.optical_frames import (
    R_FLU_FROM_OPTICAL_ZERO,
    optical_angles_to_rotmat,
    rotmat_to_optical_angles_deg,
)
from se3_math.se3_transform import invert_se3, make_se3, make_validated_se3, validate_se3
from se3_math.validators import (
    as_finite_float,
    as_finite_vec,
    as_positive_int,
    as_real_numeric_array,
    freeze_array,
)
from virtual_camera.config_loader import (
    CAMERA_SLOTS,
    DEFAULT_VIRTUAL_CAMERA_CONFIG_PATH,
    CameraExtrinsic,
    CameraIntrinsics,
    CameraSlot,
    VirtualCameraConfig,
    load_virtual_camera_config,
)

EmbodimentProfile = Literal["pika", "autolife_real", "autolife_model"]
EMBODIMENT_PROFILES: tuple[EmbodimentProfile, ...] = ("pika", "autolife_real", "autolife_model")

# Link_Neck_Yaw_to_Head 相对自然头部 FLU (+X前, +Y左, +Z上) 的坐标轴定义：(+X前, -Y左, -Z上)
_R_HEAD_LINK_FROM_FLU: np.ndarray = freeze_array(np.diag([1.0, -1.0, -1.0]))

_VALID_FOCAL_POLICIES = ("match_autolife", "explicit")
_VALID_HEAD_RECTIFY_MODES = ("shell_aligned", "intrinsics_only")
_FORWARD_DISTORTION_MODELS = ("plumb_bob", "brown_conrady", "rational_polynomial", "none", "")
_INVERSE_DISTORTION_MODEL = "inverse_brown_conrady"
_SUPPORTED_DIST_LENGTHS = (0, 4, 5, 8)
_MIN_DEPTH = 1e-6
_MAX_ABS_RAW_UV = 1e7


def _as_trailing_points(obj: Any, dim: int, name: str) -> np.ndarray:
    arr = as_real_numeric_array(obj, name, dtype=np.float64)
    if arr.ndim < 1 or arr.shape[-1] != dim:
        raise ValueError(f"{name} must have trailing dimension {dim}, got shape {arr.shape}.")
    return arr


def _expand_brown_conrady(D: np.ndarray) -> tuple[float, float, float, float, float, float, float, float]:
    n = int(D.shape[0])
    if n not in _SUPPORTED_DIST_LENGTHS:
        raise ValueError(f"Unsupported distortion vector length {n}; expected one of {_SUPPORTED_DIST_LENGTHS}.")
    c = np.zeros(8, dtype=np.float64)
    if n > 0:
        c[:n] = D
    return tuple(float(v) for v in c)  # type: ignore[return-value]


def _normalize_distortion_model(model: str) -> str:
    norm = model.strip().lower()
    if norm in _FORWARD_DISTORTION_MODELS or norm == _INVERSE_DISTORTION_MODEL:
        return norm
    raise ValueError(
        f"Unsupported distortion_model {model!r}; expected one of "
        f"{(*_FORWARD_DISTORTION_MODELS, _INVERSE_DISTORTION_MODEL)}."
    )


def _eval_brown_conrady(
    x: np.ndarray,
    y: np.ndarray,
    coeffs: tuple[float, float, float, float, float, float, float, float],
    *,
    with_jacobian: bool = False,
) -> tuple[np.ndarray, ...]:
    k1, k2, p1, p2, k3, k4, k5, k6 = coeffs
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        r2 = x * x + y * y
        r4 = r2 * r2
        r6 = r4 * r2
        num = 1.0 + k1 * r2 + k2 * r4 + k3 * r6
        den = 1.0 + k4 * r2 + k5 * r4 + k6 * r6
        radial = num / den
        gx = x * radial + 2.0 * p1 * x * y + p2 * (r2 + 2.0 * x * x)
        gy = y * radial + p1 * (r2 + 2.0 * y * y) + 2.0 * p2 * x * y
        den_ok = np.isfinite(den) & (np.abs(den) > 1e-12)
        if not with_jacobian:
            return gx, gy, den_ok
        dnum = k1 + 2.0 * k2 * r2 + 3.0 * k3 * r4
        dden = k4 + 2.0 * k5 * r2 + 3.0 * k6 * r4
        drad = (dnum * den - num * dden) / (den * den)
        j00 = radial + 2.0 * x * x * drad + 2.0 * p1 * y + 6.0 * p2 * x
        j01 = 2.0 * x * y * drad + 2.0 * p1 * x + 2.0 * p2 * y
        j11 = radial + 2.0 * y * y * drad + 6.0 * p1 * y + 2.0 * p2 * x
    return gx, gy, den_ok, j00, j01, j11


def _invert_brown_conrady_f64(
    xn: np.ndarray,
    yn: np.ndarray,
    coeffs: tuple[float, float, float, float, float, float, float, float],
    *,
    max_iters: int = 25,
    tol: float = 1e-10,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """阻尼 2x2 牛顿法反解 Brown-Conrady：求解 f_bc(x_d, y_d) = (x_n, y_n)。"""
    xd = xn.copy()
    yd = yn.copy()
    alive = np.ones(xn.shape, dtype=bool)
    active = np.ones(xn.shape, dtype=bool)
    conv_tol = 1e-11
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        for _ in range(max_iters):
            idx = np.flatnonzero(active)
            if idx.size == 0:
                break
            x_cur, y_cur = xd[idx], yd[idx]
            gx, gy, den_ok, j00, j01, j11 = _eval_brown_conrady(x_cur, y_cur, coeffs, with_jacobian=True)
            ex = gx - xn[idx]
            ey = gy - yn[idx]
            err = np.maximum(np.abs(ex), np.abs(ey))
            det = j00 * j11 - j01 * j01
            ok = den_ok & np.isfinite(err) & np.isfinite(det) & (np.abs(det) > 1e-12)
            bad_idx = idx[~ok]
            if bad_idx.size:
                alive[bad_idx] = False
                active[bad_idx] = False
            done_mask = ok & (err <= conv_tol)
            if np.any(done_mask):
                active[idx[done_mask]] = False
            step_mask = ok & (err > conv_tol)
            if not np.any(step_mask):
                continue
            s_idx = idx[step_mask]
            inv_det = 1.0 / det[step_mask]
            sx = (j11[step_mask] * ex[step_mask] - j01[step_mask] * ey[step_mask]) * inv_det
            sy = (-j01[step_mask] * ex[step_mask] + j00[step_mask] * ey[step_mask]) * inv_det
            step_ok = np.isfinite(sx) & np.isfinite(sy)
            if np.any(~step_ok):
                alive[s_idx[~step_ok]] = False
                active[s_idx[~step_ok]] = False
                s_idx = s_idx[step_ok]
                sx = sx[step_ok]
                sy = sy[step_ok]
            err_cur = err[step_mask][step_ok]
            alpha = np.ones_like(sx)
            for _ in range(5):
                x_try = xd[s_idx] - alpha * sx
                y_try = yd[s_idx] - alpha * sy
                gx_t, gy_t, den_t = _eval_brown_conrady(x_try, y_try, coeffs)
                err_try = np.maximum(np.abs(gx_t - xn[s_idx]), np.abs(gy_t - yn[s_idx]))
                worse = (~den_t) | (~np.isfinite(err_try)) | (err_try >= err_cur)
                if not np.any(worse):
                    break
                alpha[worse] *= 0.5
            alive[s_idx[worse]] = False
            active[s_idx[worse]] = False
            accept = ~worse
            xd[s_idx[accept]] = x_try[accept]
            yd[s_idx[accept]] = y_try[accept]
        gx_f, gy_f, den_f = _eval_brown_conrady(xd, yd, coeffs)
        res_f = np.maximum(np.abs(gx_f - xn), np.abs(gy_f - yn))
        converged = alive & den_f & np.isfinite(res_f) & (res_f <= tol)
    return xd, yd, converged


def _distort_and_project_f64(
    x_dev: np.ndarray,
    y_dev: np.ndarray,
    z_dev: np.ndarray,
    ray_valid: np.ndarray,
    cam: CameraIntrinsics,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Brown-Conrady 前向/逆向畸变投影（支持 0/4/5/8 系数），全程 float64 并防 float32 溢出。"""
    model = _normalize_distortion_model(cam.distortion_model)
    d_eff = cam.effective_D
    coeffs = _expand_brown_conrady(d_eff)
    valid = ray_valid & (z_dev > _MIN_DEPTH)
    u_out = np.full(z_dev.shape, np.nan, dtype=np.float64)
    v_out = np.full(z_dev.shape, np.nan, dtype=np.float64)
    if not np.any(valid):
        return u_out, v_out, valid

    valid_idx = np.flatnonzero(valid)
    xn = x_dev[valid_idx] / z_dev[valid_idx]
    yn = y_dev[valid_idx] / z_dev[valid_idx]
    if model == _INVERSE_DISTORTION_MODEL:
        if not np.any(d_eff != 0.0):
            xd, yd, ok = xn, yn, np.isfinite(xn) & np.isfinite(yn)
        else:
            xd, yd, ok = _invert_brown_conrady_f64(xn, yn, coeffs)
    else:
        xd, yd, den_ok = _eval_brown_conrady(xn, yn, coeffs)
        ok = den_ok & np.isfinite(xd) & np.isfinite(yd)

    with np.errstate(over="ignore", invalid="ignore"):
        u_cand = cam.fx * xd + cam.cx
        v_cand = cam.fy * yd + cam.cy
    ok = (
        ok
        & np.isfinite(u_cand)
        & np.isfinite(v_cand)
        & (np.abs(u_cand) <= _MAX_ABS_RAW_UV)
        & (np.abs(v_cand) <= _MAX_ABS_RAW_UV)
    )
    if np.any(~ok):
        valid[valid_idx[~ok]] = False
    ok_idx = valid_idx[ok]
    u_out[ok_idx] = u_cand[ok]
    v_out[ok_idx] = v_cand[ok]
    return u_out, v_out, valid


def project_points_in_camera_to_raw_uv(
    points_cam_m: Any,
    intrinsics: CameraIntrinsics,
    *,
    min_depth_m: float = 0.02,
) -> tuple[np.ndarray, np.ndarray]:
    """将物理相机光学系下的 ``(N, 3)`` 点投影至原生像素坐标 ``(N, 2)``（兼容前向与逆向畸变模型）。"""
    pts = as_real_numeric_array(points_cam_m, "points_cam_m", ndim=2, dtype=np.float64)
    if pts.shape[1] != 3:
        raise ValueError(f"points_cam_m must be finite (N, 3), got shape={pts.shape}.")
    min_d = as_finite_float(min_depth_m, "min_depth_m")
    ray_ok = pts[:, 2] > min_d
    u, v, valid = _distort_and_project_f64(pts[:, 0], pts[:, 1], pts[:, 2], ray_ok, intrinsics)
    return np.stack([u, v], axis=-1), valid


def _project_virtual_uv_to_raw_uv_f64(
    uv_virtual: np.ndarray,
    K_star_inv: np.ndarray,
    plane_normal_in_c_star: np.ndarray | None,
    M_dev_from_c_star: np.ndarray,
    src_intrinsics: CameraIntrinsics,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    lead_shape = uv_virtual.shape[:-1]
    flat = uv_virtual.reshape(-1, 2)
    ones = np.ones((flat.shape[0], 1), dtype=np.float64)
    hom = np.concatenate([flat, ones], axis=1)
    x_star = hom @ K_star_inv.T
    if plane_normal_in_c_star is None:
        ray_valid = np.ones(flat.shape[0], dtype=bool)
    else:
        ray_valid = (x_star @ plane_normal_in_c_star) > _MIN_DEPTH
    X_dev = x_star @ M_dev_from_c_star.T
    u_raw, v_raw, valid = _distort_and_project_f64(
        X_dev[:, 0], X_dev[:, 1], X_dev[:, 2], ray_valid, src_intrinsics
    )
    return u_raw.reshape(lead_shape), v_raw.reshape(lead_shape), valid.reshape(lead_shape)


def _project_pinhole_points(points: np.ndarray, K: np.ndarray) -> np.ndarray:
    z = points[..., 2]
    valid = z > _MIN_DEPTH
    out = np.full((*points.shape[:-1], 2), np.nan, dtype=np.float64)
    if np.any(valid):
        zv = z[valid]
        out[valid, 0] = K[0, 0] * (points[valid, 0] / zv) + K[0, 2]
        out[valid, 1] = K[1, 1] * (points[valid, 1] / zv) + K[1, 2]
    return out


def _select_profile_params(
    cfg: Any,
    profile: EmbodimentProfile,
) -> tuple[dict[CameraSlot, CameraIntrinsics], dict[CameraSlot, CameraExtrinsic]]:
    if profile == "pika":
        return cfg.pika_cameras, cfg.active_pika_extrinsics
    if profile == "autolife_real":
        return cfg.autolife_cameras, cfg.active_autolife_real_extrinsics
    if profile == "autolife_model":
        return cfg.autolife_cameras, cfg.active_autolife_model_extrinsics
    raise ValueError(f"Unknown embodiment profile {profile!r}; expected one of {EMBODIMENT_PROFILES}.")


def _view_calibration(
    cfg: Any, profile: EmbodimentProfile, slot: CameraSlot
) -> tuple[CameraIntrinsics, np.ndarray, np.ndarray]:
    cams, exts = _select_profile_params(cfg, profile)
    cam = cams[slot]
    _normalize_distortion_model(cam.distortion_model)
    _expand_brown_conrady(cam.effective_D)
    return cam, exts[slot].T_parent_from_optical, _build_k_star(cfg, slot)


def head_camera_extrinsic(
    cfg: Any, profile: EmbodimentProfile, *, rectify_to_shell: bool | None = None
) -> np.ndarray:
    """校验头摄标定并计算 T_parent_from_c_star，无需生成整幅重映射表。"""
    _, T_dev, _ = _view_calibration(cfg, profile, "head")
    return _head_camera_transforms(cfg.virtual_camera_layer, profile, T_dev, rectify_to_shell)[0]


def _head_camera_transforms(
    vc: Any, profile: EmbodimentProfile, T_dev: np.ndarray, rectify_to_shell: bool | None = None
) -> tuple[np.ndarray, np.ndarray]:
    if rectify_to_shell is None:
        if vc.head_rectify_mode not in _VALID_HEAD_RECTIFY_MODES:
            raise ValueError(
                f"Unknown head rectify_mode {vc.head_rectify_mode!r}; expected one of {_VALID_HEAD_RECTIFY_MODES}."
            )
        rectify_to_shell = vc.head_rectify_mode == "shell_aligned"
    if profile == "pika" or not rectify_to_shell:
        return T_dev.copy(), np.eye(3, dtype=np.float64)
    R_shell = _R_HEAD_LINK_FROM_FLU @ optical_angles_to_rotmat(vc.nominal_head_elevation_in_shell_deg, 0.0, 0.0)
    return make_validated_se3(R_shell, T_dev[:3, 3]), T_dev[:3, :3].T @ R_shell


def _resolve_wrist_from_e_star(cfg: Any, side: str) -> np.ndarray:
    if hasattr(cfg, "T_wrist_from_e_star"):
        return cfg.T_wrist_from_e_star(side, cfg.gripper_reference)
    return cfg.autolife_kinematics.T_wrist_from_e_star(side, cfg.gripper_reference)


def _build_k_star(cfg: Any, slot: CameraSlot) -> np.ndarray:
    vc = cfg.virtual_camera_layer
    W, H = float(vc.width), float(vc.height)
    if slot == "head":
        policy = vc.head_focal_policy
        if policy == "match_autolife":
            al_h = cfg.autolife_cameras["head"]
            f = min(al_h.fx, al_h.fy) * max(W / al_h.width, H / al_h.height)
            fx, fy, cx, cy = f, f, W / 2.0, H / 2.0
        elif policy == "explicit":
            fx, fy, cx, cy = vc.head_explicit_fx, vc.head_explicit_fy, vc.head_explicit_cx, vc.head_explicit_cy
        else:
            raise ValueError(f"Unknown head focal_policy {policy!r}; expected one of {_VALID_FOCAL_POLICIES}.")
    else:
        policy = vc.wrist_focal_policy
        if policy == "match_autolife":
            al_l = cfg.autolife_cameras["left_wrist"]
            al_r = cfg.autolife_cameras["right_wrist"]
            scale_l = max(W / al_l.width, H / al_l.height)
            scale_r = max(W / al_r.width, H / al_r.height)
            f = 0.25 * ((al_l.fx + al_l.fy) * scale_l + (al_r.fx + al_r.fy) * scale_r)
            fx, fy, cx, cy = f, f, W / 2.0, H / 2.0
        elif policy == "explicit":
            fx, fy, cx, cy = vc.wrist_explicit_fx, vc.wrist_explicit_fy, vc.wrist_explicit_cx, vc.wrist_explicit_cy
        else:
            raise ValueError(f"Unknown wrist focal_policy {policy!r}; expected one of {_VALID_FOCAL_POLICIES}.")
    if fx <= 0.0 or fy <= 0.0:
        raise ValueError(f"Virtual camera {slot} focal lengths must be > 0, got fx={fx}, fy={fy}.")
    return np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)


def _remap_tables(
    u: np.ndarray, v: np.ndarray, valid: np.ndarray, cam: CameraIntrinsics
) -> tuple[np.ndarray, np.ndarray, float]:
    mx = np.where(valid, u, -1.0).astype(np.float32)
    my = np.where(valid, v, -1.0).astype(np.float32)
    inside = valid & (mx >= 0) & (mx <= cam.width - 1) & (my >= 0) & (my <= cam.height - 1)
    return mx, my, float(np.mean(inside))


def _source_image(image: np.ndarray, cam: CameraIntrinsics, label: str) -> np.ndarray:
    arr = np.asarray(image)
    if not (arr.ndim == 2 or (arr.ndim == 3 and arr.shape[2] == 3)):
        raise ValueError(f"Expected image shape (H, W) or (H, W, 3), got {arr.shape}.")
    expected_hw = (cam.height, cam.width)
    if arr.shape[:2] != expected_hw:
        raise ValueError(f"Image resolution {arr.shape[:2]} does not match calibrated {label} {expected_hw}.")
    return arr


@dataclass(frozen=True)
class VirtualCameraView:
    """单路统一虚拟相机视图及其 ``cv2.remap`` 查表。"""

    profile: EmbodimentProfile
    slot: CameraSlot
    width: int
    height: int
    K_star: np.ndarray
    T_parent_from_c_star: np.ndarray
    T_e_star_from_c_star: np.ndarray | None
    R_dev_from_c_star: np.ndarray
    t_dev_from_c_star_m: np.ndarray
    M_dev_from_c_star: np.ndarray
    map_x: np.ndarray
    map_y: np.ndarray
    in_bounds_ratio: float
    src_intrinsics: CameraIntrinsics
    _K_star_inv: np.ndarray
    _plane_normal_in_c_star: np.ndarray | None

    def __post_init__(self) -> None:
        object.__setattr__(self, "K_star", freeze_array(self.K_star, dtype=np.float64))
        object.__setattr__(self, "T_parent_from_c_star", freeze_array(self.T_parent_from_c_star, dtype=np.float64))
        if self.T_e_star_from_c_star is not None:
            object.__setattr__(self, "T_e_star_from_c_star", freeze_array(self.T_e_star_from_c_star, dtype=np.float64))
        object.__setattr__(self, "R_dev_from_c_star", freeze_array(self.R_dev_from_c_star, dtype=np.float64))
        object.__setattr__(self, "t_dev_from_c_star_m", freeze_array(self.t_dev_from_c_star_m, dtype=np.float64))
        object.__setattr__(self, "M_dev_from_c_star", freeze_array(self.M_dev_from_c_star, dtype=np.float64))
        object.__setattr__(self, "map_x", freeze_array(self.map_x, dtype=np.float32))
        object.__setattr__(self, "map_y", freeze_array(self.map_y, dtype=np.float32))
        object.__setattr__(self, "_K_star_inv", freeze_array(self._K_star_inv, dtype=np.float64))
        if self._plane_normal_in_c_star is not None:
            object.__setattr__(
                self, "_plane_normal_in_c_star", freeze_array(self._plane_normal_in_c_star, dtype=np.float64)
            )

    def _virtual_uv_to_raw_uv_f64(self, uv_virtual: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        return _project_virtual_uv_to_raw_uv_f64(
            uv_virtual,
            self._K_star_inv,
            self._plane_normal_in_c_star,
            self.M_dev_from_c_star,
            self.src_intrinsics,
        )

    def remap(
        self,
        image: np.ndarray,
        *,
        interpolation: int | None = None,
        border_mode: int | None = None,
        border_value: tuple[int, int, int] = (0, 0, 0),
    ) -> np.ndarray:
        """执行单次 ``cv2.remap``，输入为 ``(H_src, W_src, 3)`` RGB/BGR 或 ``(H_src, W_src)`` 灰度图。"""
        import cv2

        arr = _source_image(image, self.src_intrinsics, f"{self.profile}/{self.slot}")
        interp = cv2.INTER_LINEAR if interpolation is None else interpolation
        bmode = cv2.BORDER_CONSTANT if border_mode is None else border_mode
        bval: int | float | tuple[int, int, int] = border_value[0] if arr.ndim == 2 else border_value
        return cv2.remap(arr, self.map_x, self.map_y, interpolation=interp, borderMode=bmode, borderValue=bval)

    def project_from_c_star(self, points_c_star: np.ndarray) -> np.ndarray:
        pts = _as_trailing_points(points_c_star, 3, "points_c_star")
        return _project_pinhole_points(pts, self.K_star)

    def project_from_e_star(self, points_e_star: np.ndarray) -> np.ndarray:
        if self.T_e_star_from_c_star is None:
            raise ValueError("project_from_e_star is only defined for wrist cameras (left_wrist, right_wrist).")
        pts = _as_trailing_points(points_e_star, 3, "points_e_star")
        T_c_from_e = invert_se3(self.T_e_star_from_c_star)
        pts_c = pts @ T_c_from_e[:3, :3].T + T_c_from_e[:3, 3]
        return _project_pinhole_points(pts_c, self.K_star)

    def virtual_uv_to_raw_uv(self, uv_virtual: np.ndarray) -> np.ndarray:
        uv = _as_trailing_points(uv_virtual, 2, "uv_virtual")
        u_raw, v_raw, _ = self._virtual_uv_to_raw_uv_f64(uv)
        return np.stack([u_raw, v_raw], axis=-1)

    def summary_dict(self) -> dict[str, Any]:
        return {
            "profile": self.profile,
            "slot": self.slot,
            "width": self.width,
            "height": self.height,
            "src_width": self.src_intrinsics.width,
            "src_height": self.src_intrinsics.height,
            "distortion_model": self.src_intrinsics.distortion_model,
            "apply_undistort": self.src_intrinsics.apply_undistort,
            "in_bounds_ratio": self.in_bounds_ratio,
            "K_star": self.K_star.tolist(),
            "T_parent_from_c_star": self.T_parent_from_c_star.tolist(),
            "T_e_star_from_c_star": None if self.T_e_star_from_c_star is None else self.T_e_star_from_c_star.tolist(),
            "R_dev_from_c_star": self.R_dev_from_c_star.tolist(),
            "t_dev_from_c_star_m": self.t_dev_from_c_star_m.tolist(),
            "M_dev_from_c_star": self.M_dev_from_c_star.tolist(),
        }


@dataclass(frozen=True)
class VirtualCameraRig:
    """同一设备配置下的三路统一虚拟相机集合。"""

    profile: EmbodimentProfile
    views: dict[CameraSlot, VirtualCameraView]

    def remap_all(
        self,
        frames: Mapping[CameraSlot, np.ndarray],
        *,
        interpolation: int | None = None,
        border_mode: int | None = None,
        border_value: tuple[int, int, int] = (0, 0, 0),
    ) -> dict[CameraSlot, np.ndarray]:
        missing = [slot for slot in self.views if slot not in frames]
        if missing:
            raise ValueError(f"Missing camera frames for slots: {missing}.")
        return {
            slot: view.remap(
                frames[slot],
                interpolation=interpolation,
                border_mode=border_mode,
                border_value=border_value,
            )
            for slot, view in self.views.items()
        }

    def summary_dict(self) -> dict[str, Any]:
        return {
            "profile": self.profile,
            "views": {slot: view.summary_dict() for slot, view in self.views.items()},
        }


def build_virtual_camera_view(
    cfg: VirtualCameraConfig | Any,
    profile: EmbodimentProfile,
    slot: CameraSlot,
) -> VirtualCameraView:
    """根据 ``VirtualCameraConfig`` 构建指定设备与相机槽位的统一虚拟相机视图。"""
    if slot not in CAMERA_SLOTS:
        raise ValueError(f"Unknown camera slot {slot!r}; expected one of {CAMERA_SLOTS}.")
    vc = cfg.virtual_camera_layer
    cam, T_parent_from_dev, K_star = _view_calibration(cfg, profile, slot)
    K_star_inv = np.linalg.inv(K_star)

    if slot == "head":
        T_parent_from_c_star, R_dev_from_c_star = _head_camera_transforms(vc, profile, T_parent_from_dev)
        t_dev_from_c_star = np.zeros(3, dtype=np.float64)
        M_dev_from_c_star = R_dev_from_c_star.copy()
        T_e_star_from_c_star = None
        plane_normal: np.ndarray | None = None
    else:
        side = "left" if slot == "left_wrist" else "right"
        if profile == "pika":
            T_w_from_e: np.ndarray | None = None
            T_e_from_dev = T_parent_from_dev
        else:
            T_w_from_e = _resolve_wrist_from_e_star(cfg, side)
            T_e_from_dev = invert_se3(T_w_from_e) @ T_parent_from_dev
        T_e_star_from_c_star = make_se3(R_FLU_FROM_OPTICAL_ZERO, vc.canonical_palm_camera_in_e_star_m)
        T_dev_from_c_star = invert_se3(T_e_from_dev) @ T_e_star_from_c_star
        R_dev_from_c_star = T_dev_from_c_star[:3, :3]
        t_dev_from_c_star = T_dev_from_c_star[:3, 3]
        work_d = as_finite_float(vc.wrist_working_depth_m, "wrist_working_depth_m")
        if work_d <= 0.0:
            raise ValueError(f"wrist_working_depth_m must be finite and > 0, got {work_d}.")
        raw_normal = as_finite_vec(vc.plane_normal_in_c_star, 3, "plane_normal_in_c_star")
        n_len = float(np.linalg.norm(raw_normal))
        if n_len <= 1e-8:
            raise ValueError("plane_normal_in_c_star must be non-zero.")
        plane_normal = raw_normal / n_len
        M_dev_from_c_star = R_dev_from_c_star + np.outer(t_dev_from_c_star, plane_normal) / work_d
        T_parent_from_c_star = T_e_star_from_c_star if T_w_from_e is None else (T_w_from_e @ T_e_star_from_c_star)

    u_grid, v_grid = np.meshgrid(
        np.arange(vc.width, dtype=np.float64),
        np.arange(vc.height, dtype=np.float64),
    )
    uv_grid = np.stack([u_grid, v_grid], axis=-1)
    u_raw, v_raw, valid = _project_virtual_uv_to_raw_uv_f64(
        uv_grid, K_star_inv, plane_normal, M_dev_from_c_star, cam
    )
    map_x, map_y, in_bounds_ratio = _remap_tables(u_raw, v_raw, valid, cam)
    return VirtualCameraView(
        profile=profile,
        slot=slot,
        width=vc.width,
        height=vc.height,
        K_star=K_star,
        T_parent_from_c_star=T_parent_from_c_star,
        T_e_star_from_c_star=T_e_star_from_c_star,
        R_dev_from_c_star=R_dev_from_c_star,
        t_dev_from_c_star_m=t_dev_from_c_star,
        M_dev_from_c_star=M_dev_from_c_star,
        map_x=map_x,
        map_y=map_y,
        in_bounds_ratio=in_bounds_ratio,
        src_intrinsics=cam,
        _K_star_inv=K_star_inv,
        _plane_normal_in_c_star=plane_normal,
    )


class PikaGravityLeveledHeadRemapper:
    """按逐帧 ``pika_h`` 重力系姿态消除人头横滚歪斜的零视差纯旋转重映射器（带角度量化 LUT 缓存）。"""

    def __init__(
        self,
        cfg: VirtualCameraConfig | Any | None = None,
        *,
        head_fx_star: float | None = None,
        roll_bin_deg: float | None = None,
        max_cache_entries: int = 512,
        config_path: Path | str = DEFAULT_VIRTUAL_CAMERA_CONFIG_PATH,
    ) -> None:
        resolved_cfg = load_virtual_camera_config(config_path) if cfg is None else cfg
        vc = resolved_cfg.virtual_camera_layer
        fx = as_finite_float(
            vc.pika_legacy_close_capture_fx if head_fx_star is None else head_fx_star,
            "head_fx_star",
        )
        rbin = as_finite_float(
            vc.pika_gravity_roll_bin_deg if roll_bin_deg is None else roll_bin_deg,
            "roll_bin_deg",
        )
        if fx <= 0.0:
            raise ValueError(f"head_fx_star must be finite and > 0, got {fx}.")
        if rbin <= 0.0 or rbin > 5.0:
            raise ValueError(f"roll_bin_deg must be in (0, 5], got {rbin}.")
        cache_cap = as_positive_int(max_cache_entries, "max_cache_entries")

        cam_h = resolved_cfg.pika_cameras["head"]
        _normalize_distortion_model(cam_h.distortion_model)
        _expand_brown_conrady(cam_h.effective_D)

        self.width = int(vc.width)
        self.height = int(vc.height)
        self.fx_star = fx
        self.roll_bin_deg = rbin
        self.max_cache_entries = cache_cap
        self.src_intrinsics = cam_h
        self.K_star = freeze_array(
            np.array(
                [[fx, 0.0, self.width / 2.0], [0.0, fx, self.height / 2.0], [0.0, 0.0, 1.0]],
                dtype=np.float64,
            )
        )
        self._T_h_from_ch = freeze_array(resolved_cfg.active_pika_extrinsics["head"].T_parent_from_optical)
        u_grid, v_grid = np.meshgrid(
            np.arange(self.width, dtype=np.float64),
            np.arange(self.height, dtype=np.float64),
        )
        hom = np.stack([u_grid, v_grid, np.ones_like(u_grid)], axis=-1).reshape(-1, 3)
        self._x_star = hom @ np.linalg.inv(self.K_star).T
        self._ray_valid = np.ones(self._x_star.shape[0], dtype=bool)
        self._lut_cache: dict[int, tuple[np.ndarray, np.ndarray, float]] = {}

    def extract_head_optical_roll_deg(self, T_base_from_pika_h: np.ndarray) -> float:
        """从重力调平 ``base_link`` 下的 ``pika_h`` 位姿提取物理头摄光轴横滚角（度）。"""
        T_base_from_ch = validate_se3(T_base_from_pika_h) @ self._T_h_from_ch
        _el, _yaw, roll_deg = rotmat_to_optical_angles_deg(T_base_from_ch[:3, :3])
        return float(roll_deg)

    def _get_lut_for_roll(self, roll_deg: float) -> tuple[np.ndarray, np.ndarray, float]:
        q_bin = int(round(float(roll_deg) / self.roll_bin_deg))
        cached = self._lut_cache.get(q_bin)
        if cached is not None:
            return cached
        q_roll_deg = q_bin * self.roll_bin_deg
        rad = math.radians(-q_roll_deg)
        c, s = math.cos(rad), math.sin(rad)
        R_dev_from_c_star = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        X_dev = self._x_star @ R_dev_from_c_star.T
        u_raw, v_raw, valid = _distort_and_project_f64(
            X_dev[:, 0], X_dev[:, 1], X_dev[:, 2], self._ray_valid, self.src_intrinsics
        )
        shape = (self.height, self.width)
        entry = _remap_tables(u_raw.reshape(shape), v_raw.reshape(shape), valid.reshape(shape), self.src_intrinsics)
        if len(self._lut_cache) >= self.max_cache_entries:
            self._lut_cache.pop(next(iter(self._lut_cache)))
        self._lut_cache[q_bin] = entry
        return entry

    def remap(
        self,
        image: np.ndarray,
        T_base_from_pika_h: np.ndarray | None = None,
        *,
        roll_deg_override: float | None = None,
        interpolation: int | None = None,
        border_mode: int | None = None,
        border_value: tuple[int, int, int] = (0, 0, 0),
    ) -> tuple[np.ndarray, float, float]:
        """单遍 ``cv2.remap`` 完成去畸变、主点居中与重力横滚归零，返回 ``(image_out, roll_deg, in_bounds_ratio)``。"""
        import cv2

        arr = _source_image(image, self.src_intrinsics, "pika/head")
        if roll_deg_override is not None:
            roll_deg = as_finite_float(roll_deg_override, "roll_deg_override")
        elif T_base_from_pika_h is not None:
            roll_deg = self.extract_head_optical_roll_deg(T_base_from_pika_h)
        else:
            roll_deg = 0.0
        mx, my, ib = self._get_lut_for_roll(roll_deg)
        interp = cv2.INTER_LINEAR if interpolation is None else interpolation
        bmode = cv2.BORDER_REPLICATE if border_mode is None else border_mode
        bval: int | float | tuple[int, int, int] = border_value[0] if arr.ndim == 2 else border_value
        out = cv2.remap(arr, mx, my, interpolation=interp, borderMode=bmode, borderValue=bval)
        return out, roll_deg, ib


def build_virtual_camera_rig(
    cfg: VirtualCameraConfig | Any | None = None,
    *,
    profile: EmbodimentProfile = "autolife_real",
    config_path: Path | str = DEFAULT_VIRTUAL_CAMERA_CONFIG_PATH,
) -> VirtualCameraRig:
    """构建指定设备配置的三路统一虚拟相机集合。"""
    resolved_cfg = load_virtual_camera_config(config_path) if cfg is None else cfg
    views = {slot: build_virtual_camera_view(resolved_cfg, profile, slot) for slot in CAMERA_SLOTS}
    return VirtualCameraRig(profile=profile, views=views)


__all__ = [
    "EMBODIMENT_PROFILES",
    "EmbodimentProfile",
    "PikaGravityLeveledHeadRemapper",
    "VirtualCameraRig",
    "VirtualCameraView",
    "build_virtual_camera_rig",
    "build_virtual_camera_view",
    "head_camera_extrinsic",
    "project_points_in_camera_to_raw_uv",
]
