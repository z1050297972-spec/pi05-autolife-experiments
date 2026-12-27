"""通用平行四连杆夹爪接触面几何提取与 361 点 URDF 二分单调开合运动学。"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import math
from pathlib import Path
from types import MappingProxyType
from typing import Any, Literal, Mapping, Sequence, cast

import numpy as np

from robot_kinematics.stl_mesh import read_binary_stl_triangles, transform_stl_triangles
from robot_kinematics.urdf_loader import UrdfKinematics, load_urdf_kinematics
from se3_math.euler_rpy import rpy_to_rotmat
from se3_math.piecewise_linear import MonotonicPiecewiseLinear1D
from se3_math.rotation_matrix import validate_rotation_matrix
from se3_math.se3_transform import make_se3
from se3_math.validators import (
    as_finite_float,
    as_positive_int,
    as_real_numeric_array,
    as_strict_bool,
)

ArmSide = Literal["left", "right"]
VALID_ARM_SIDES: tuple[ArmSide, ...] = ("left", "right")
VALID_CONTACT_REFERENCES: tuple[str, ...] = ("pad_bbox_center", "pad_area_centroid", "distal_tip")


def _validate_side(side: str) -> ArmSide:
    if not isinstance(side, str) or side not in VALID_ARM_SIDES:
        raise ValueError(f"side must be one of {VALID_ARM_SIDES}, got {side!r}.")
    return cast(ArmSide, side)


def _format_side_template(template: str, side: ArmSide, label: str = "template") -> str:
    if not isinstance(template, str) or not template.strip():
        raise ValueError(f"{label} must be a non-empty string, got {template!r}.")
    try:
        rendered = template.format(Side=side.capitalize(), side=side)
    except (KeyError, ValueError, IndexError) as exc:
        raise ValueError(f"Invalid side template {template!r} for {label}: {exc}") from exc
    if not rendered.strip():
        raise ValueError(f"Rendered {label} for side={side!r} is empty.")
    return rendered


@dataclass(frozen=True)
class ParallelGripperSpec:
    """通用双侧平行四连杆夹爪拓扑、``<mimic>`` 倍率与工具坐标系方向规格。"""

    urdf_path: Path
    wrist_link_template: str
    master_joint_template: str
    left_finger_link_template: str
    right_finger_link_template: str
    mimic_multipliers: tuple[tuple[str, float], ...]
    R_wrist_from_tool: np.ndarray
    expected_sha256: Mapping[str, str] | None = None

    def link_names(self, side: ArmSide) -> tuple[str, str, str, str]:
        return (
            _format_side_template(self.wrist_link_template, side, "wrist_link_template"),
            _format_side_template(self.master_joint_template, side, "master_joint_template"),
            _format_side_template(self.left_finger_link_template, side, "left_finger_link_template"),
            _format_side_template(self.right_finger_link_template, side, "right_finger_link_template"),
        )

    def __post_init__(self) -> None:
        if not isinstance(self.urdf_path, (Path, str)):
            raise ValueError(f"urdf_path must be a Path or str, got {type(self.urdf_path).__name__}.")
        object.__setattr__(self, "urdf_path", Path(self.urdf_path))

        for side in VALID_ARM_SIDES:
            self.link_names(side)

        if not isinstance(self.mimic_multipliers, (tuple, list)) or len(self.mimic_multipliers) == 0:
            raise ValueError("mimic_multipliers must be a non-empty sequence of (suffix_or_template, multiplier).")
        parsed_mimics: list[tuple[str, float]] = []
        for idx, item in enumerate(self.mimic_multipliers):
            if not isinstance(item, (tuple, list)) or len(item) != 2 or not isinstance(item[0], str):
                raise ValueError(
                    f"mimic_multipliers[{idx}] must be a (str, float) pair, got {item!r}."
                )
            parsed_mimics.append(
                (item[0], as_finite_float(item[1], f"mimic_multipliers[{idx}].multiplier"))
            )
        object.__setattr__(self, "mimic_multipliers", tuple(parsed_mimics))

        R_wt = validate_rotation_matrix(self.R_wrist_from_tool).copy()
        R_wt.setflags(write=False)
        object.__setattr__(self, "R_wrist_from_tool", R_wt)

        if self.expected_sha256 is not None:
            if not isinstance(self.expected_sha256, Mapping):
                raise ValueError(
                    f"expected_sha256 must be a mapping or None, got {type(self.expected_sha256).__name__}."
                )
            cleaned_hashes: dict[str, str] = {}
            for k, v in self.expected_sha256.items():
                if not isinstance(k, str) or not k.strip() or not isinstance(v, str) or not v.strip():
                    raise ValueError(f"Invalid expected_sha256 entry ({k!r}: {v!r}).")
                cleaned_hashes[k.strip()] = v.strip().lower()
            object.__setattr__(self, "expected_sha256", MappingProxyType(cleaned_hashes))


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _resolve_mimic_joint_multipliers(
    spec: ParallelGripperSpec,
    side: ArmSide,
) -> list[tuple[str, float]]:
    master_joint = _format_side_template(spec.master_joint_template, side, "master_joint_template")
    resolved: list[tuple[str, float]] = []
    for sfx_or_tpl, mult in spec.mimic_multipliers:
        if "{Side}" in sfx_or_tpl or "{side}" in sfx_or_tpl:
            jname = _format_side_template(sfx_or_tpl, side, "mimic_multipliers")
        else:
            jname = f"{master_joint}{sfx_or_tpl}"
        resolved.append((jname, mult))
    return resolved


def _load_finger_triangles_in_link_frame(
    kin: UrdfKinematics,
    link_name: str,
) -> tuple[Path, np.ndarray]:
    vis_list = kin.visual_meshes.get(link_name)
    if not vis_list:
        raise ValueError(f"URDF link {link_name!r} has no <visual><geometry><mesh> entry.")
    vis = vis_list[0]
    if not vis.mesh_path.is_file():
        raise FileNotFoundError(f"Finger STL mesh file not found for {link_name!r}: {vis.mesh_path}")
    tris = read_binary_stl_triangles(vis.mesh_path)
    if np.any(vis.origin_xyz != 0.0) or np.any(vis.origin_rpy != 0.0):
        T_lv = make_se3(rpy_to_rotmat(*vis.origin_rpy), vis.origin_xyz)
        tris = transform_stl_triangles(tris, T_lv)
    return vis.mesh_path, tris


class _FingerGeometry:
    """一次解析单侧双指几何，供间距查表与接触面提取共用。"""

    def __init__(self, kin: UrdfKinematics, spec: ParallelGripperSpec, side: ArmSide, window: float):
        self.kin = kin
        self.wrist_link, self.master_joint, left_link, right_link = spec.link_names(side)
        self.R_wt = spec.R_wrist_from_tool
        self.window = window
        self.bounds = _resolve_master_angle_search_bounds_deg(kin, self.master_joint)
        self.fingers = {}
        for name, link in (("left", left_link), ("right", right_link)):
            path, triangles = _load_finger_triangles_in_link_frame(kin, link)
            self.fingers[name] = (link, path, triangles, np.unique(triangles.reshape(-1, 3), axis=0))

    def gap_at_deg(self, q_deg: float) -> float:
        y_inners: dict[str, float] = {}
        q_map = {self.master_joint: float(q_deg)}
        for fside, (flink, _, _, verts) in self.fingers.items():
            T_wf = self.kin.fk(flink, q_map, base_link=self.wrist_link)
            R_tf = self.R_wt.T @ T_wf[:3, :3]
            t_tf = self.R_wt.T @ T_wf[:3, 3]
            pts_t = verts @ R_tf.T + t_tf
            x_tip = float(pts_t[:, 0].max())
            front = pts_t[pts_t[:, 0] >= x_tip - self.window]
            if front.size == 0:
                raise ValueError(f"No front pad vertices found for {flink!r} at q={q_deg} deg.")
            y_inners[fside] = float(front[:, 1].min() if fside == "left" else front[:, 1].max())
        return y_inners["left"] - y_inners["right"]


def _eval_parallel_gripper_at_angle(
    kin: UrdfKinematics,
    spec: ParallelGripperSpec,
    side: ArmSide,
    q_deg: float,
    left_tris: np.ndarray,
    right_tris: np.ndarray,
    *,
    pad_front_window_m: float = 0.027,
    plane_tol_m: float = 1e-4,
) -> dict[str, Any]:
    """在指定主关节角（度）下，精确提取双指内侧接触垫面积质心、包围盒中心与远端尖部几何。"""
    wrist_link, master_joint, left_link, right_link = spec.link_names(side)
    R_wt = spec.R_wrist_from_tool

    finger_data: dict[str, dict[str, Any]] = {}
    for fside, flink, tris in (("left", left_link, left_tris), ("right", right_link, right_tris)):
        T_wf = kin.fk(flink, {master_joint: float(q_deg)}, base_link=wrist_link)
        pts = tris.reshape(-1, 3)
        pts_w = (T_wf[:3, :3] @ pts.T).T + T_wf[:3, 3]
        pts_t = (R_wt.T @ pts_w.T).T.reshape(-1, 3, 3)

        x_tip = float(pts_t[:, :, 0].max())
        x_cut = x_tip - pad_front_window_m
        front_verts = pts_t[pts_t[:, :, 0] >= x_cut]
        if front_verts.size == 0:
            raise ValueError(f"No front pad vertices found for {flink!r} at q={q_deg} deg.")
        y_inner = float(front_verts[:, 1].min() if fside == "left" else front_verts[:, 1].max())

        on_pad = np.all(np.abs(pts_t[:, :, 1] - y_inner) <= plane_tol_m, axis=1) & np.all(
            pts_t[:, :, 0] >= x_cut,
            axis=1,
        )
        t_pad = pts_t[on_pad]
        if len(t_pad) == 0:
            raise ValueError(f"Failed to isolate inner contact pad triangles for {flink!r} at q={q_deg} deg.")

        v0, v1, v2 = t_pad[:, 0], t_pad[:, 1], t_pad[:, 2]
        areas = 0.5 * np.linalg.norm(np.cross(v1 - v0, v2 - v0), axis=1)
        area_tot = float(areas.sum())
        if area_tot <= 0.0:
            raise ValueError(f"Degenerate zero-area contact pad on {flink!r}.")
        ctrs = (v0 + v1 + v2) / 3.0
        area_ctr = (areas[:, None] * ctrs).sum(axis=0) / area_tot
        pad_verts = t_pad.reshape(-1, 3)
        bb_min, bb_max = pad_verts.min(axis=0), pad_verts.max(axis=0)
        bb_ctr = 0.5 * (bb_min + bb_max)

        finger_data[fside] = {
            "y_inner_m": y_inner,
            "x_tip_m": x_tip,
            "pad_x_range_m": [float(bb_min[0]), float(bb_max[0])],
            "pad_z_range_m": [float(bb_min[2]), float(bb_max[2])],
            "pad_area_mm2": area_tot * 1e6,
            "pad_triangle_count": int(len(t_pad)),
            "area_centroid_tool_m": area_ctr,
            "bbox_center_tool_m": bb_ctr,
        }

    fl, fr = finger_data["left"], finger_data["right"]
    gap_m = fl["y_inner_m"] - fr["y_inner_m"]
    pad_bbox_t = 0.5 * (fl["bbox_center_tool_m"] + fr["bbox_center_tool_m"])
    pad_area_t = 0.5 * (fl["area_centroid_tool_m"] + fr["area_centroid_tool_m"])
    distal_tip_t = np.array(
        [
            0.5 * (fl["pad_x_range_m"][1] + fr["pad_x_range_m"][1]),
            0.5 * (fl["y_inner_m"] + fr["y_inner_m"]),
            float(pad_bbox_t[2]),
        ],
        dtype=np.float64,
    )
    return {
        "q_deg": float(q_deg),
        "q_rad": math.radians(q_deg),
        "gap_m": float(gap_m),
        "pad_bbox_center_tool_m": pad_bbox_t,
        "pad_area_centroid_tool_m": pad_area_t,
        "distal_tip_tool_m": distal_tip_t,
        "pad_bbox_center_wrist_m": R_wt @ pad_bbox_t,
        "pad_area_centroid_wrist_m": R_wt @ pad_area_t,
        "distal_tip_wrist_m": R_wt @ distal_tip_t,
        "left_finger": fl,
        "right_finger": fr,
    }


def _bisect_angle_deg_for_gap(
    gap_fn: Any,
    target_gap_m: float,
    *,
    q_lo_deg: float,
    q_hi_deg: float,
    g_lo_m: float | None = None,
    g_hi_m: float | None = None,
    tol_m: float = 1e-8,
    max_iter: int = 60,
) -> float:
    g_lo = float(gap_fn(q_lo_deg)) if g_lo_m is None else float(g_lo_m)
    g_hi = float(gap_fn(q_hi_deg)) if g_hi_m is None else float(g_hi_m)
    if abs(g_lo - target_gap_m) <= tol_m:
        return float(q_lo_deg)
    if abs(g_hi - target_gap_m) <= tol_m:
        return float(q_hi_deg)

    increasing = g_lo < g_hi
    g_min, g_max = (g_lo, g_hi) if increasing else (g_hi, g_lo)
    if not (g_min <= target_gap_m <= g_max):
        raise ValueError(
            f"Target gap {target_gap_m * 1000.0:.3f} mm not bracketed by "
            f"[{g_min * 1000.0:.3f}, {g_max * 1000.0:.3f}] mm."
        )

    lo, hi = float(q_lo_deg), float(q_hi_deg)
    mid = 0.5 * (lo + hi)
    for _ in range(max_iter):
        mid = 0.5 * (lo + hi)
        g_mid = float(gap_fn(mid))
        if abs(g_mid - target_gap_m) <= tol_m:
            return mid
        if (g_mid < target_gap_m) if increasing else (g_mid > target_gap_m):
            lo = mid
        else:
            hi = mid
    return mid


def _resolve_master_angle_search_bounds_deg(
    kin: UrdfKinematics,
    master_joint: str,
    *,
    default_lo_deg: float = -30.0,
    default_hi_deg: float = 40.0,
) -> tuple[float, float]:
    if master_joint not in kin.joints_by_name:
        raise KeyError(f"Master gripper joint {master_joint!r} not found in URDF.")
    j_spec = kin.joints_by_name[master_joint]
    j_lo_deg = math.degrees(j_spec.lower)
    j_hi_deg = math.degrees(j_spec.upper)
    lo_deg = max(default_lo_deg, j_lo_deg)
    hi_deg = min(default_hi_deg, j_hi_deg)
    if not (lo_deg < hi_deg):
        raise ValueError(
            f"Invalid master joint search interval [{lo_deg}, {hi_deg}] deg for {master_joint!r}."
        )
    return lo_deg, hi_deg


def _match_expected_sha256_key(
    fpath: Path,
    *,
    urdf_root: Path,
    expected_hashes: Mapping[str, str],
) -> tuple[str, str | None]:
    posix_path = fpath.as_posix()
    for k, exp in expected_hashes.items():
        norm_k = k.lstrip("/")
        if posix_path.endswith("/" + norm_k) or fpath.name == norm_k:
            return k, exp
    try:
        rel_key = fpath.relative_to(urdf_root).as_posix()
    except ValueError:
        rel_key = fpath.name
    return rel_key, expected_hashes.get(rel_key)


def extract_parallel_gripper_translation_offsets(
    spec: ParallelGripperSpec,
    *,
    urdf_path: Path | str | None = None,
    verify_sha256: bool = True,
    pad_front_window_m: float = 0.027,
    plane_tol_m: float = 1e-4,
    default_reference: str = "pad_bbox_center",
    curve_gaps_mm: Sequence[float] = (0.0, 10.0, 20.0, 30.0, 40.0, 45.0, 50.0, 60.0, 75.0, 90.0),
) -> dict[str, Any]:
    """从 URDF 与双指二进制 STL 精确二分提取平行四连杆夹爪闭合/张开接触面几何、平移偏置与回缩曲线。"""
    if not isinstance(spec, ParallelGripperSpec):
        raise ValueError(f"spec must be a ParallelGripperSpec, got {type(spec).__name__}.")
    as_strict_bool(verify_sha256, "verify_sha256")
    win_m = as_finite_float(pad_front_window_m, "pad_front_window_m", min_val=1e-4)
    tol_m = as_finite_float(plane_tol_m, "plane_tol_m", min_val=1e-9)
    if default_reference not in VALID_CONTACT_REFERENCES:
        raise ValueError(
            f"default_reference must be one of {VALID_CONTACT_REFERENCES}, got {default_reference!r}."
        )
    gaps_arr = as_real_numeric_array(curve_gaps_mm, "curve_gaps_mm", ndim=1, dtype=np.float64)
    if gaps_arr.shape[0] < 2:
        raise ValueError("curve_gaps_mm must contain at least 2 gap samples in millimeters.")
    if float(gaps_arr[0]) < 0.0 or not bool(np.all(np.diff(gaps_arr) > 0.0)):
        raise ValueError("curve_gaps_mm must be non-negative and strictly increasing.")
    gaps_mm = tuple(float(g) for g in gaps_arr)

    up = Path(spec.urdf_path if urdf_path is None else urdf_path).resolve()
    if not up.is_file():
        raise FileNotFoundError(f"URDF file not found: {up}")
    kin = load_urdf_kinematics(up)
    R_wt = spec.R_wrist_from_tool
    expected_hashes: Mapping[str, str] = spec.expected_sha256 or {}
    desc_root = up.parent.parent

    sha_checks: dict[str, dict[str, Any]] = {}
    urdf_key, urdf_exp = _match_expected_sha256_key(up, urdf_root=desc_root, expected_hashes=expected_hashes)
    urdf_sha = _sha256_file(up)
    sha_checks[urdf_key] = {
        "local_sha256": urdf_sha,
        "matches_expected": (urdf_sha == urdf_exp) if urdf_exp is not None else None,
    }

    arms_out: dict[str, Any] = {}
    for side in VALID_ARM_SIDES:
        geometry = _FingerGeometry(kin, spec, side, win_m)
        q_lo_deg, q_hi_deg = geometry.bounds
        for _, fpath, _, _ in geometry.fingers.values():
            fkey, fexp = _match_expected_sha256_key(
                fpath,
                urdf_root=desc_root,
                expected_hashes=expected_hashes,
            )
            h = _sha256_file(fpath)
            sha_checks[fkey] = {
                "local_sha256": h,
                "matches_expected": (h == fexp) if fexp is not None else None,
            }

        g_lo = geometry.gap_at_deg(q_lo_deg)
        g_hi = geometry.gap_at_deg(q_hi_deg)
        bisected: dict[float, dict[str, Any]] = {}
        for g_mm in gaps_mm:
            q_sol = _bisect_angle_deg_for_gap(
                geometry.gap_at_deg,
                g_mm / 1000.0,
                q_lo_deg=q_lo_deg,
                q_hi_deg=q_hi_deg,
                g_lo_m=g_lo,
                g_hi_m=g_hi,
                tol_m=1e-7,
            )
            bisected[g_mm] = _eval_parallel_gripper_at_angle(
                kin, spec, side, q_sol, geometry.fingers["left"][2], geometry.fingers["right"][2],
                pad_front_window_m=win_m, plane_tol_m=tol_m,
            )

        closed = bisected[gaps_mm[0]]
        open_max = bisected[gaps_mm[-1]]
        mid_key = min(gaps_mm, key=lambda x: abs(x - 0.5 * (gaps_mm[0] + gaps_mm[-1])))
        mid_rec = bisected[mid_key]

        opening_curve = [
            {
                "gap_mm": float(g_mm),
                "gap_m": float(g_mm / 1000.0),
                "q_deg": round(bisected[g_mm]["q_deg"], 4),
                "pad_bbox_x_mm": round(float(bisected[g_mm]["pad_bbox_center_tool_m"][0] * 1000.0), 3),
                "distal_tip_x_mm": round(float(bisected[g_mm]["distal_tip_tool_m"][0] * 1000.0), 3),
                "x_retraction_from_closed_mm": round(
                    float((bisected[g_mm]["pad_bbox_center_tool_m"][0] - closed["pad_bbox_center_tool_m"][0]) * 1000.0),
                    3,
                ),
                "lateral_y_tool_mm": round(float(bisected[g_mm]["pad_bbox_center_tool_m"][1] * 1000.0), 3),
            }
            for g_mm in gaps_mm
        ]

        refs = {
            "pad_bbox_center": {
                "t_wrist_from_tool_m": closed["pad_bbox_center_wrist_m"].tolist(),
                "t_in_tool_dirs_m": closed["pad_bbox_center_tool_m"].tolist(),
                "setback_from_distal_tip_mm": round(
                    float((closed["distal_tip_tool_m"][0] - closed["pad_bbox_center_tool_m"][0]) * 1000.0),
                    3,
                ),
            },
            "pad_area_centroid": {
                "t_wrist_from_tool_m": closed["pad_area_centroid_wrist_m"].tolist(),
                "t_in_tool_dirs_m": closed["pad_area_centroid_tool_m"].tolist(),
                "setback_from_distal_tip_mm": round(
                    float((closed["distal_tip_tool_m"][0] - closed["pad_area_centroid_tool_m"][0]) * 1000.0),
                    3,
                ),
            },
            "distal_tip": {
                "t_wrist_from_tool_m": closed["distal_tip_wrist_m"].tolist(),
                "t_in_tool_dirs_m": closed["distal_tip_tool_m"].tolist(),
                "setback_from_distal_tip_mm": 0.0,
            },
        }
        chosen_wrist = np.asarray(refs[default_reference]["t_wrist_from_tool_m"], dtype=np.float64)
        chosen_tool = np.asarray(refs[default_reference]["t_in_tool_dirs_m"], dtype=np.float64)
        lateral_err_90_mm = math.sqrt(2.0) * abs(float(chosen_tool[1])) * 1000.0
        full_lever_err_90_mm = math.sqrt(2.0) * math.hypot(float(chosen_tool[0]), float(chosen_tool[1])) * 1000.0

        arms_out[side] = {
            "wrist_link": geometry.wrist_link,
            "default_reference": default_reference,
            "t_wrist_from_tool_m": chosen_wrist.tolist(),
            "t_in_tool_dirs_m": chosen_tool.tolist(),
            "references": refs,
            "contact_pad_geometry": {
                "length_x_mm": round(
                    float(
                        (closed["left_finger"]["pad_x_range_m"][1] - closed["left_finger"]["pad_x_range_m"][0])
                        * 1000.0
                    ),
                    3,
                ),
                "height_z_mm": round(
                    float(
                        (closed["left_finger"]["pad_z_range_m"][1] - closed["left_finger"]["pad_z_range_m"][0])
                        * 1000.0
                    ),
                    3,
                ),
                "area_per_finger_mm2": round(float(closed["left_finger"]["pad_area_mm2"]), 2),
                "triangles_per_finger": closed["left_finger"]["pad_triangle_count"],
            },
            "closed_state": {
                "q_deg": round(closed["q_deg"], 6),
                "q_rad": round(closed["q_rad"], 6),
                "residual_gap_mm": round(closed["gap_m"] * 1000.0, 4),
            },
            "open_max_state": {
                "q_deg": round(open_max["q_deg"], 6),
                "q_rad": round(open_max["q_rad"], 6),
                "gap_mm": round(open_max["gap_m"] * 1000.0, 4),
                "x_retraction_vs_closed_mm": round(
                    float((open_max["pad_bbox_center_tool_m"][0] - closed["pad_bbox_center_tool_m"][0]) * 1000.0),
                    3,
                ),
            },
            "mid_x_retraction_vs_closed_mm": round(
                float((mid_rec["pad_bbox_center_tool_m"][0] - closed["pad_bbox_center_tool_m"][0]) * 1000.0),
                3,
            ),
            "opening_curve": opening_curve,
            "lever_arm_90deg_yaw_error_if_ignored_mm": {
                "ignore_entire_t": round(full_lever_err_90_mm, 2),
                "ignore_lateral_eccentricity_only": round(lateral_err_90_mm, 2),
            },
        }

    for exp_key, exp_hash in expected_hashes.items():
        if exp_key not in sha_checks:
            candidate = (desc_root / exp_key).resolve()
            if candidate.is_file():
                local_h = _sha256_file(candidate)
                sha_checks[exp_key] = {
                    "local_sha256": local_h,
                    "matches_expected": local_h == exp_hash,
                }
            else:
                sha_checks[exp_key] = {
                    "local_sha256": None,
                    "matches_expected": False,
                }

    if expected_hashes:
        sha_all_matched: bool | None = all(v["matches_expected"] is True for v in sha_checks.values())
        if verify_sha256 and not sha_all_matched:
            mismatched = [k for k, v in sha_checks.items() if v["matches_expected"] is not True]
            raise ValueError(f"SHA-256 verification failed for mesh/URDF assets: {mismatched}.")
    else:
        sha_all_matched = None

    t_l = np.asarray(arms_out["left"]["t_wrist_from_tool_m"], dtype=np.float64)
    t_r = np.asarray(arms_out["right"]["t_wrist_from_tool_m"], dtype=np.float64)
    lr_diff_mm = float(np.linalg.norm(t_l - t_r) * 1000.0)

    return {
        "urdf_path": str(up),
        "default_reference": default_reference,
        "R_wrist_from_tool": R_wt.tolist(),
        "left_right_diff_mm": round(lr_diff_mm, 4),
        "left_right_symmetric_within_0_5mm": lr_diff_mm < 0.5,
        "sha256_all_matched": sha_all_matched,
        "sha256_checks": sha_checks,
        "arms": arms_out,
    }


class ParallelFourBarGripperKinematics:
    """通用平行四连杆夹爪开合运动学：委托 ``MonotonicPiecewiseLinear1D`` 并结合 361 点 URDF 二分表展开关节角。"""

    def __init__(
        self,
        spec: ParallelGripperSpec,
        *,
        motor_to_gap_curve: MonotonicPiecewiseLinear1D,
        urdf_path: Path | str | None = None,
        pad_front_window_m: float = 0.027,
        num_urdf_table_points: int = 361,
    ) -> None:
        if not isinstance(spec, ParallelGripperSpec):
            raise ValueError(f"spec must be a ParallelGripperSpec, got {type(spec).__name__}.")
        if not isinstance(motor_to_gap_curve, MonotonicPiecewiseLinear1D):
            raise ValueError(
                "motor_to_gap_curve must be a MonotonicPiecewiseLinear1D instance, "
                f"got {type(motor_to_gap_curve).__name__}."
            )
        if motor_to_gap_curve.y_min < 0.0:
            raise ValueError(
                f"motor_to_gap_curve minimum gap_m must be >= 0.0, got {motor_to_gap_curve.y_min}."
            )
        win_m = as_finite_float(pad_front_window_m, "pad_front_window_m", min_val=1e-4)
        n_pts = as_positive_int(num_urdf_table_points, "num_urdf_table_points")
        if n_pts < 2:
            raise ValueError(f"num_urdf_table_points must be >= 2, got {n_pts}.")

        up = Path(spec.urdf_path if urdf_path is None else urdf_path).resolve()
        if not up.is_file():
            raise FileNotFoundError(f"URDF file not found: {up}")
        kin = load_urdf_kinematics(up)

        self._spec = spec
        self._urdf_path = up
        self._motor_to_gap = motor_to_gap_curve
        self._mimic_specs: dict[ArmSide, tuple[tuple[str, float], ...]] = {}
        self._gap_to_master_rad: dict[ArmSide, MonotonicPiecewiseLinear1D] = {}

        target_gaps_m = np.linspace(motor_to_gap_curve.y_min, motor_to_gap_curve.y_max, n_pts)
        target_gaps_m[0] = motor_to_gap_curve.y_min
        target_gaps_m[-1] = motor_to_gap_curve.y_max

        for side in VALID_ARM_SIDES:
            mimic_pairs = _resolve_mimic_joint_multipliers(spec, side)
            seen_jnames: set[str] = set()
            for jname, _ in mimic_pairs:
                if jname not in kin.known_joints:
                    raise KeyError(f"Gripper joint {jname!r} not found in URDF {up}.")
                if jname in seen_jnames:
                    raise ValueError(f"Duplicate gripper joint {jname!r} in mimic_multipliers.")
                seen_jnames.add(jname)
            self._mimic_specs[side] = tuple(mimic_pairs)

            geometry = _FingerGeometry(kin, spec, side, win_m)
            q_lo_deg, q_hi_deg = geometry.bounds
            coarse_q = np.linspace(q_lo_deg, q_hi_deg, 37)
            coarse_g = np.array([geometry.gap_at_deg(float(q)) for q in coarse_q], dtype=np.float64)
            diffs = np.diff(coarse_g)
            if not (np.all(diffs > 0.0) or np.all(diffs < 0.0)):
                raise ValueError(
                    f"Non-monotonic four-bar gap(q) over [{q_lo_deg}, {q_hi_deg}] deg for side={side!r}."
                )
            increasing = bool(coarse_g[-1] > coarse_g[0])

            knots: list[tuple[float, float]] = []
            for g_tgt in target_gaps_m:
                g_val = float(g_tgt)
                if increasing:
                    if not (coarse_g[0] <= g_val <= coarse_g[-1]):
                        raise ValueError(
                            f"Target gap {g_val:.6f} m outside URDF range "
                            f"[{coarse_g[0]:.6f}, {coarse_g[-1]:.6f}] m for side={side!r}."
                        )
                    idx = int(np.searchsorted(coarse_g, g_val, side="right")) - 1
                else:
                    coarse_g_desc = coarse_g[::-1]
                    if not (coarse_g_desc[0] <= g_val <= coarse_g_desc[-1]):
                        raise ValueError(
                            f"Target gap {g_val:.6f} m outside URDF range "
                            f"[{coarse_g_desc[0]:.6f}, {coarse_g_desc[-1]:.6f}] m for side={side!r}."
                        )
                    rev_idx = int(np.searchsorted(coarse_g_desc, g_val, side="right")) - 1
                    idx = len(coarse_q) - 2 - max(0, min(len(coarse_q) - 2, rev_idx))
                idx = max(0, min(len(coarse_q) - 2, idx))
                q_sol_deg = _bisect_angle_deg_for_gap(
                    geometry.gap_at_deg,
                    g_val,
                    q_lo_deg=float(coarse_q[idx]),
                    q_hi_deg=float(coarse_q[idx + 1]),
                    g_lo_m=float(coarse_g[idx]),
                    g_hi_m=float(coarse_g[idx + 1]),
                    tol_m=1e-8,
                )
                knots.append((g_val, math.radians(q_sol_deg)))

            self._gap_to_master_rad[side] = MonotonicPiecewiseLinear1D.from_knots(
                knots,
                name=f"gap_to_master_rad[{side}]",
            )

    @property
    def spec(self) -> ParallelGripperSpec:
        return self._spec

    @property
    def motor_to_gap_curve(self) -> MonotonicPiecewiseLinear1D:
        return self._motor_to_gap

    def gap_to_master_rad_curve(self, side: str) -> MonotonicPiecewiseLinear1D:
        return self._gap_to_master_rad[_validate_side(side)]

    def motor_deg_to_gap_m(self, motor_deg: float, *, clip: bool = False) -> float:
        """电机角度（度）→ 双指内侧物理开口间距（米）。"""
        return self._motor_to_gap.eval_y(motor_deg, clip=clip, name="motor_deg")

    def gap_m_to_motor_deg(self, gap_m: float, *, clip: bool = False) -> float:
        """双指内侧物理开口间距（米）→ 电机角度（度）。"""
        return self._motor_to_gap.eval_x(gap_m, clip=clip, name="gap_m")

    def gripper_01_to_motor_deg(self, g_01: float, *, clip: bool = False) -> float:
        """归一化开合度 ``[0, 1]`` → 电机角度（度）。"""
        return self._motor_to_gap.eval_x_from_normalized_01(g_01, clip=clip, name="g_01")

    def motor_deg_to_gripper_01(self, motor_deg: float, *, tol_deg: float = 0.0) -> float:
        """电机角度（度，允许 ``tol_deg >= 0`` 编码器过冲容差）→ 归一化开合度 ``[0, 1]``。"""
        return self._motor_to_gap.eval_normalized_01(
            motor_deg,
            clip=False,
            tol=tol_deg,
            name="motor_deg",
        )

    def master_angle_rad_for_gap_m(self, side: str, gap_m: float, *, clip: bool = False) -> float:
        """由物理开口间距（米）查 361 点 URDF 二分表返回主动关节角（弧度）。"""
        valid_side = _validate_side(side)
        return self._gap_to_master_rad[valid_side].eval_y(gap_m, clip=clip, name="gap_m")

    def expand_mimic_joints_rad(self, side: str, master_angle_rad: float) -> dict[str, float]:
        """按 ``spec.mimic_multipliers`` 将主动关节弧度角展开为全部平行四连杆关节角字典（弧度）。"""
        valid_side = _validate_side(side)
        q_rad = as_finite_float(master_angle_rad, "master_angle_rad")
        return {jname: q_rad * mult for jname, mult in self._mimic_specs[valid_side]}

    def joint_angles_rad_for_gap_m(self, side: str, gap_m: float) -> dict[str, float]:
        """由物理开口间距（米）求解主关节及全部 ``<mimic>`` 关节角度字典（弧度）。"""
        valid_side = _validate_side(side)
        master_rad = self._gap_to_master_rad[valid_side].eval_y(gap_m, clip=False, name="gap_m")
        return {jname: master_rad * mult for jname, mult in self._mimic_specs[valid_side]}

    def joint_angles_rad_for_motor_deg(self, side: str, motor_deg: float) -> dict[str, float]:
        """由电机角度（度）求解主关节及全部 ``<mimic>`` 关节角度字典（弧度）。"""
        valid_side = _validate_side(side)
        gap_m = self.motor_deg_to_gap_m(motor_deg, clip=False)
        return self.joint_angles_rad_for_gap_m(valid_side, gap_m)

    def joint_angles_rad_for_gripper_01(self, side: str, g_01: float) -> dict[str, float]:
        """由归一化开合度 ``[0, 1]`` 求解主关节及全部 ``<mimic>`` 关节角度字典（弧度）。"""
        valid_side = _validate_side(side)
        motor_deg = self.gripper_01_to_motor_deg(g_01, clip=False)
        return self.joint_angles_rad_for_motor_deg(valid_side, motor_deg)


__all__ = [
    "ParallelFourBarGripperKinematics",
    "ParallelGripperSpec",
    "extract_parallel_gripper_translation_offsets",
]
