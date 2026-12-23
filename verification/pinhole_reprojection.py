"""3D 规范指尖系 ``E*`` 到头摄 RGB 图像的针孔+畸变 2D 重投影与 2×3 接触表拼图工具。"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from relative_pose.contract_20d import ArmSide
from se3_math import as_finite_float, as_float_array, reject_booleans, validate_se3
from verification.ascii_json import assert_pure_ascii


def project_canonical_axes_to_head_image(
    img_bgr: np.ndarray,
    T_C_El: np.ndarray,
    T_C_Er: np.ndarray,
    K: np.ndarray,
    D: np.ndarray,
    *,
    axis_len_m: float = 0.06,
    title_ascii: str | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """将双臂 ``T_{C<-E*}`` 原点与三轴按真实内参 ``(K, D)`` 投影至头摄 RGB 图像并返回诊断。"""
    import cv2

    if not isinstance(img_bgr, np.ndarray) or img_bgr.ndim != 3 or img_bgr.shape[2] != 3:
        raise ValueError(f"img_bgr must be HxWx3 uint8/numeric image, got shape={getattr(img_bgr, 'shape', None)}.")
    ax_len = as_finite_float(axis_len_m, "axis_len_m")
    if ax_len <= 0.0:
        raise ValueError(f"axis_len_m must be > 0, got {ax_len}.")
    if title_ascii is not None:
        assert_pure_ascii(title_ascii, "title_ascii")

    Km = as_float_array(K, (3, 3), "K")
    reject_booleans(D, "D")
    Dm = np.asarray(D, dtype=np.float64).reshape(-1)
    if not np.all(np.isfinite(Dm)):
        raise ValueError("Distortion vector D contains non-finite values.")

    poses: dict[ArmSide, np.ndarray] = {
        "left": validate_se3(T_C_El),
        "right": validate_se3(T_C_Er),
    }

    canvas = img_bgr.copy()
    H, W = int(canvas.shape[0]), int(canvas.shape[1])
    rvec0 = np.zeros(3, dtype=np.float64)
    tvec0 = np.zeros(3, dtype=np.float64)

    # OpenCV BGR 配色：+X 红，+Y 绿，+Z 蓝
    axis_specs = (
        (0, (0, 0, 255), "+X"),
        (1, (0, 220, 0), "+Y"),
        (2, (255, 110, 0), "+Z"),
    )
    origin_colors: dict[ArmSide, tuple[int, int, int]] = {
        "left": (110, 245, 70),
        "right": (245, 95, 245),
    }

    diag: dict[str, Any] = {
        "image_width": W,
        "image_height": H,
        "axis_len_m": ax_len,
        "arms": {},
    }

    for side in ("left", "right"):
        T_CE = poses[side]
        o_c = T_CE[:3, 3]
        R_ce = T_CE[:3, :3]
        z_c = float(o_c[2])
        tag = "L" if side == "left" else "R"

        arm_diag: dict[str, Any] = {
            "xyz_c_m": [float(v) for v in o_c],
            "z_c_m": z_c,
            "positive_z": bool(z_c > 0.0),
            "uv_px": None,
            "in_bounds": False,
            "all_axes_positive_z": False,
            "axes_uv_px": {},
        }

        if z_c > 0.02:
            axis_tips = [o_c + ax_len * R_ce[:, k] for k in range(3)]
            uv_origin, _ = cv2.projectPoints(o_c.reshape(1, 1, 3), rvec0, tvec0, Km, Dm)
            u0, v0 = float(uv_origin[0, 0, 0]), float(uv_origin[0, 0, 1])
            in_bounds = bool(0.0 <= u0 < W and 0.0 <= v0 < H)
            arm_diag["uv_px"] = [u0, v0]
            arm_diag["in_bounds"] = in_bounds

            arm_diag["all_axes_positive_z"] = bool(all(float(pt[2]) > 0.02 for pt in axis_tips))
            po = (int(round(u0)), int(round(v0)))
            for k, bgr, ax_lbl in axis_specs:
                tip_pt = axis_tips[k]
                if float(tip_pt[2]) <= 0.02:
                    continue
                uv_tip, _ = cv2.projectPoints(tip_pt.reshape(1, 1, 3), rvec0, tvec0, Km, Dm)
                uk, vk = float(uv_tip[0, 0, 0]), float(uv_tip[0, 0, 1])
                arm_diag["axes_uv_px"][ax_lbl] = [uk, vk]
                if -W <= uk <= 2 * W and -H <= vk <= 2 * H and -W <= u0 <= 2 * W and -H <= v0 <= 2 * H:
                    pe = (int(round(uk)), int(round(vk)))
                    cv2.arrowedLine(canvas, po, pe, bgr, 2, tipLength=0.22, line_type=cv2.LINE_AA)
                    if 4 <= pe[0] <= W - 36 and 16 <= pe[1] <= H - 6:
                        cv2.putText(
                            canvas,
                            f"{tag}{ax_lbl}",
                            (pe[0] + 3, pe[1] - 3),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.42,
                            bgr,
                            1,
                            cv2.LINE_AA,
                        )
            if in_bounds:
                cv2.circle(canvas, po, 6, (0, 0, 0), -1, lineType=cv2.LINE_AA)
                cv2.circle(canvas, po, 4, origin_colors[side], -1, lineType=cv2.LINE_AA)
                tx = min(max(6, po[0] + 8), W - 26)
                ty = min(max(22, po[1] - 8), H - 8)
                cv2.putText(canvas, tag, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (0, 0, 0), 3, cv2.LINE_AA)
                cv2.putText(canvas, tag, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.58, origin_colors[side], 2, cv2.LINE_AA)

        diag["arms"][side] = arm_diag

    if title_ascii is not None:
        bar_h = 28
        overlay = canvas.copy()
        cv2.rectangle(overlay, (0, 0), (W, bar_h), (18, 24, 38), -1)
        cv2.addWeighted(overlay, 0.72, canvas, 0.28, 0.0, canvas)
        cv2.putText(
            canvas,
            title_ascii,
            (8, 19),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.50,
            (240, 245, 255),
            1,
            cv2.LINE_AA,
        )

    return canvas, diag


def build_reprojection_contact_sheet(
    out_jpg: Path,
    tiles_bgr: list[np.ndarray],
    header_ascii: str,
) -> tuple[Path, dict[str, Any]]:
    """将 6 张标注帧拼为 2×3 接触表并加纯 ASCII 自适应缩放页眉（绝不右边界裁切）。"""
    import cv2

    assert_pure_ascii(header_ascii, "header_ascii")
    if len(tiles_bgr) != 6:
        raise ValueError(f"Expected 6 tiles for 2x3 contact sheet, got {len(tiles_bgr)}.")
    grid = np.vstack([np.hstack(tiles_bgr[0:3]), np.hstack(tiles_bgr[3:6])])
    W = int(grid.shape[1])
    banner_h, margin_x = 46, 18
    banner = np.full((banner_h, W, 3), (15, 23, 42), dtype=np.uint8)

    max_text_w = W - 2 * margin_x
    font, scale, thickness = cv2.FONT_HERSHEY_SIMPLEX, 0.78, 2
    (text_w, text_h), _ = cv2.getTextSize(header_ascii, font, scale, thickness)
    while text_w > max_text_w and scale > 0.30:
        scale = round(scale - 0.02, 3)
        thickness = 2 if scale >= 0.56 else 1
        (text_w, text_h), _ = cv2.getTextSize(header_ascii, font, scale, thickness)
    cv2.putText(
        banner,
        header_ascii,
        (margin_x, (banner_h + text_h) // 2),
        font,
        scale,
        (241, 245, 249),
        thickness,
        cv2.LINE_AA,
    )

    out_jpg = Path(out_jpg).resolve()
    out_jpg.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(out_jpg), np.vstack([banner, grid]), [cv2.IMWRITE_JPEG_QUALITY, 92]):
        raise OSError(f"Failed to write contact sheet JPEG: {out_jpg}")
    return out_jpg, {
        "banner_width_px": W,
        "banner_text_width_px": int(text_w),
        "banner_margin_x_px": margin_x,
        "banner_font_scale": float(scale),
        "banner_fits_without_clip": bool(margin_x + text_w <= W - margin_x),
    }


__all__ = [
    "build_reprojection_contact_sheet",
    "project_canonical_axes_to_head_image",
]
