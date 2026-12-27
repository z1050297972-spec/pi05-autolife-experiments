"""``config/virtual_camera.yaml``（及等价 JSON）解析器与类型化相机/虚拟相机层配置结构。"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, Literal, Mapping

import numpy as np

from embodiment_specs import get_autolife_T_robot_from_e_star, validate_gripper_ref, validate_side
from se3_math.euler_rpy import rpy_to_rotmat
from se3_math.quaternion import normalize_quat_xyzw, quat_xyzw_to_rotmat
from se3_math.se3_transform import make_validated_se3
from se3_math.validators import (
    as_finite_float,
    as_finite_vec,
    as_positive_int,
    as_real_numeric_array,
    as_strict_bool,
    freeze_array,
)

CameraSlot = Literal["head", "left_wrist", "right_wrist"]
CAMERA_SLOTS: tuple[CameraSlot, ...] = ("head", "left_wrist", "right_wrist")

EXP_ROOT: Path = next(
    (
        p
        for p in Path(__file__).resolve().parents
        if (p / "pyproject.toml").is_file() or (p / "config" / "virtual_camera.yaml").is_file()
    ),
    Path(__file__).resolve().parents[2],
)
DEFAULT_VIRTUAL_CAMERA_CONFIG_PATH: Path = EXP_ROOT / "config" / "virtual_camera.yaml"


@dataclass(frozen=True)
class CameraIntrinsics:
    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float
    distortion_model: str
    D: np.ndarray
    apply_undistort: bool = True
    focus_absolute: int | None = None

    @property
    def K(self) -> np.ndarray:
        return np.array(
            [[self.fx, 0.0, self.cx], [0.0, self.fy, self.cy], [0.0, 0.0, 1.0]],
            dtype=np.float64,
        )

    @property
    def effective_D(self) -> np.ndarray:
        return self.D.copy() if self.apply_undistort else np.zeros_like(self.D)


@dataclass(frozen=True)
class CameraExtrinsic:
    parent_frame: str
    child_frame: str
    t_m: np.ndarray
    quat_xyzw: np.ndarray

    @property
    def T_parent_from_optical(self) -> np.ndarray:
        return make_validated_se3(quat_xyzw_to_rotmat(self.quat_xyzw), self.t_m)


@dataclass(frozen=True)
class CanonicalFingertipConfig:
    r_wrist_from_e_star: np.ndarray
    canonical_translations_m: dict[str, dict[str, np.ndarray]]

    def T_wrist_from_e_star(self, side: str, reference: str) -> np.ndarray:
        valid_side = validate_side(side)
        valid_ref = validate_gripper_ref(reference)
        if valid_ref not in self.canonical_translations_m:
            raise ValueError(f"Unknown gripper_reference {valid_ref!r}.")
        if valid_side not in self.canonical_translations_m[valid_ref]:
            raise ValueError(f"Unknown arm side {valid_side!r}.")
        return make_validated_se3(
            self.r_wrist_from_e_star,
            self.canonical_translations_m[valid_ref][valid_side],
        )


@dataclass(frozen=True)
class VirtualCameraLayerConfig:
    width: int
    height: int
    head_focal_policy: str
    head_explicit_fx: float
    head_explicit_fy: float
    head_explicit_cx: float
    head_explicit_cy: float
    head_rectify_mode: str
    nominal_head_elevation_in_shell_deg: float
    wrist_focal_policy: str
    wrist_explicit_fx: float
    wrist_explicit_fy: float
    wrist_explicit_cx: float
    wrist_explicit_cy: float
    canonical_palm_camera_in_e_star_m: np.ndarray
    wrist_working_depth_m: float
    plane_normal_in_c_star: np.ndarray
    pika_legacy_close_capture_fx: float = 410.0
    pika_gravity_roll_bin_deg: float = 0.05


@dataclass(frozen=True)
class VirtualCameraConfig:
    source_path: Path
    pika_extrinsic_preset: str
    autolife_real_extrinsic_preset: str
    autolife_model_extrinsic_preset: str
    gripper_reference: str
    pika_cameras: dict[CameraSlot, CameraIntrinsics]
    pika_extrinsics_presets: dict[str, dict[CameraSlot, CameraExtrinsic]]
    autolife_cameras: dict[CameraSlot, CameraIntrinsics]
    autolife_extrinsics_presets: dict[str, dict[CameraSlot, CameraExtrinsic]]
    virtual_camera_layer: VirtualCameraLayerConfig
    canonical_fingertip_in_wrist: CanonicalFingertipConfig | None = None

    @property
    def active_pika_extrinsics(self) -> dict[CameraSlot, CameraExtrinsic]:
        return self.pika_extrinsics_presets[self.pika_extrinsic_preset]

    @property
    def active_autolife_real_extrinsics(self) -> dict[CameraSlot, CameraExtrinsic]:
        return self.autolife_extrinsics_presets[self.autolife_real_extrinsic_preset]

    @property
    def active_autolife_model_extrinsics(self) -> dict[CameraSlot, CameraExtrinsic]:
        return self.autolife_extrinsics_presets[self.autolife_model_extrinsic_preset]

    def T_wrist_from_e_star(self, side: str, reference: str | None = None) -> np.ndarray:
        ref = validate_gripper_ref(self.gripper_reference if reference is None else reference)
        if self.canonical_fingertip_in_wrist is not None:
            return self.canonical_fingertip_in_wrist.T_wrist_from_e_star(side, ref)
        return get_autolife_T_robot_from_e_star(side, reference=ref)


def _parse_intrinsics(raw: Mapping[str, Any], prefix: str) -> CameraIntrinsics:
    w = as_positive_int(raw["width"], f"{prefix}.width")
    h = as_positive_int(raw["height"], f"{prefix}.height")
    fx = as_finite_float(raw["fx"], f"{prefix}.fx")
    fy = as_finite_float(raw["fy"], f"{prefix}.fy")
    if fx <= 0.0 or fy <= 0.0:
        raise ValueError(f"{prefix} focal lengths fx, fy must be > 0.")
    cx = as_finite_float(raw["cx"], f"{prefix}.cx")
    cy = as_finite_float(raw["cy"], f"{prefix}.cy")
    d_arr = freeze_array(as_real_numeric_array(raw["D"], f"{prefix}.D", dtype=np.float64).reshape(-1))
    foc = raw.get("focus_absolute")
    foc_int = None if foc is None else as_positive_int(foc, f"{prefix}.focus_absolute")
    return CameraIntrinsics(
        width=w,
        height=h,
        fx=fx,
        fy=fy,
        cx=cx,
        cy=cy,
        distortion_model=str(raw["distortion_model"]),
        D=d_arr,
        apply_undistort=as_strict_bool(raw.get("apply_undistort", True), f"{prefix}.apply_undistort"),
        focus_absolute=foc_int,
    )


def _parse_extrinsic_presets(
    raw_presets: Mapping[str, Any], prefix: str
) -> dict[str, dict[CameraSlot, CameraExtrinsic]]:
    out: dict[str, dict[CameraSlot, CameraExtrinsic]] = {}
    for preset_name, pmap in raw_presets.items():
        slot_map: dict[CameraSlot, CameraExtrinsic] = {}
        for slot in CAMERA_SLOTS:
            entry = pmap[slot]
            q = freeze_array(
                normalize_quat_xyzw(entry["quat_xyzw"], name=f"{prefix}.{preset_name}.{slot}.quat_xyzw")
            )
            slot_map[slot] = CameraExtrinsic(
                parent_frame=str(entry["parent_frame"]),
                child_frame=str(entry["child_frame"]),
                t_m=as_finite_vec(entry["t_m"], 3, f"{prefix}.{preset_name}.{slot}.t_m", read_only=True),
                quat_xyzw=q,
            )
        out[str(preset_name)] = slot_map
    return out


def _read_yaml_or_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"Virtual camera config file not found: {path}")
    text = path.read_text(encoding="utf-8")
    if path.suffix.lower() == ".json":
        data = json.loads(text)
    elif path.suffix.lower() in (".yaml", ".yml"):
        import yaml

        data = yaml.safe_load(text)
    else:
        raise ValueError(f"Unsupported config extension {path.suffix!r}; expected .yaml/.yml/.json.")
    if not isinstance(data, dict):
        raise ValueError(f"Config root must be a mapping in {path}.")
    return data


def has_virtual_camera_sections(raw: Mapping[str, Any]) -> bool:
    """判断原始配置字典是否包含虚拟相机与相机内外参配置段。"""
    pika = raw.get("pika")
    auto = raw.get("autolife")
    return (
        isinstance(raw.get("active_presets"), Mapping)
        and isinstance(pika, Mapping)
        and "cameras" in pika
        and "extrinsics_presets" in pika
        and isinstance(auto, Mapping)
        and "cameras" in auto
        and "extrinsics_presets" in auto
        and isinstance(raw.get("virtual_camera_layer"), Mapping)
    )


def parse_virtual_camera_config_mapping(raw: Mapping[str, Any], *, source_path: Path) -> VirtualCameraConfig:
    """从已解析字典构建并严格校验 ``VirtualCameraConfig``。"""
    presets = raw["active_presets"]
    pika_preset = str(presets["pika_extrinsic_preset"])
    auto_real_preset = str(presets["autolife_real_extrinsic_preset"])
    auto_model_preset = str(presets["autolife_model_extrinsic_preset"])
    grip_ref = validate_gripper_ref(presets["gripper_reference"])

    pika_raw = raw["pika"]
    pika_cams = {slot: _parse_intrinsics(pika_raw["cameras"][slot], f"pika.cameras.{slot}") for slot in CAMERA_SLOTS}
    pika_exts = _parse_extrinsic_presets(pika_raw["extrinsics_presets"], "pika.extrinsics_presets")
    if pika_preset not in pika_exts:
        raise ValueError(f"active_presets.pika_extrinsic_preset={pika_preset!r} not in {sorted(pika_exts)}.")

    auto_raw = raw["autolife"]
    auto_cams = {
        slot: _parse_intrinsics(auto_raw["cameras"][slot], f"autolife.cameras.{slot}") for slot in CAMERA_SLOTS
    }
    auto_exts = _parse_extrinsic_presets(auto_raw["extrinsics_presets"], "autolife.extrinsics_presets")
    if auto_real_preset not in auto_exts:
        raise ValueError(f"autolife_real_extrinsic_preset={auto_real_preset!r} not in {sorted(auto_exts)}.")
    if auto_model_preset not in auto_exts:
        raise ValueError(f"autolife_model_extrinsic_preset={auto_model_preset!r} not in {sorted(auto_exts)}.")

    cf_raw = auto_raw.get("canonical_fingertip_in_wrist")
    if cf_raw is None:
        cf_cfg: CanonicalFingertipConfig | None = None
    else:
        if not isinstance(cf_raw, Mapping):
            raise ValueError("autolife.canonical_fingertip_in_wrist must be a mapping.")
        rpy_w_e = as_finite_vec(
            cf_raw["r_wrist_from_e_star_rpy_deg"], 3, "r_wrist_from_e_star_rpy_deg", read_only=True
        )
        r_w_e = freeze_array(rpy_to_rotmat(*(np.radians(rpy_w_e))))
        trans_map: dict[str, dict[str, np.ndarray]] = {}
        for ref_name, sides_map in cf_raw["translations_m"].items():
            valid_ref = validate_gripper_ref(ref_name)
            trans_map[valid_ref] = {
                side: as_finite_vec(
                    sides_map[side], 3, f"translations_m.{valid_ref}.{side}", read_only=True
                )
                for side in ("left", "right")
            }
        if grip_ref not in trans_map:
            raise ValueError(f"gripper_reference={grip_ref!r} not in {sorted(trans_map)}.")
        cf_cfg = CanonicalFingertipConfig(r_wrist_from_e_star=r_w_e, canonical_translations_m=trans_map)

    vc_raw = raw["virtual_camera_layer"]
    vc_h = vc_raw["head"]
    vc_w = vc_raw["wrist"]
    work_d = as_finite_float(vc_w["working_depth_m"], "wrist.working_depth_m")
    if work_d <= 0.0:
        raise ValueError(f"wrist.working_depth_m must be > 0, got {work_d}.")
    p_norm = as_finite_vec(vc_w["plane_normal_in_c_star"], 3, "plane_normal_in_c_star", read_only=True)
    n_len = float(np.linalg.norm(p_norm))
    if n_len <= 1e-8:
        raise ValueError("plane_normal_in_c_star must be non-zero.")
    p_norm_unit = freeze_array(p_norm / n_len)
    legacy_h_fx = as_finite_float(vc_h.get("pika_legacy_close_capture_fx", 410.0), "head.pika_legacy_close_capture_fx")
    if legacy_h_fx <= 0.0:
        raise ValueError(f"head.pika_legacy_close_capture_fx must be > 0, got {legacy_h_fx}.")
    roll_bin_deg = as_finite_float(vc_h.get("pika_gravity_roll_bin_deg", 0.05), "head.pika_gravity_roll_bin_deg")
    if roll_bin_deg <= 0.0 or roll_bin_deg > 5.0:
        raise ValueError(f"head.pika_gravity_roll_bin_deg must be in (0, 5], got {roll_bin_deg}.")

    vc_cfg = VirtualCameraLayerConfig(
        width=as_positive_int(vc_raw["width"], "virtual_camera_layer.width"),
        height=as_positive_int(vc_raw["height"], "virtual_camera_layer.height"),
        head_focal_policy=str(vc_h["focal_policy"]),
        head_explicit_fx=as_finite_float(vc_h["explicit_fx"], "head.explicit_fx"),
        head_explicit_fy=as_finite_float(vc_h["explicit_fy"], "head.explicit_fy"),
        head_explicit_cx=as_finite_float(vc_h["explicit_cx"], "head.explicit_cx"),
        head_explicit_cy=as_finite_float(vc_h["explicit_cy"], "head.explicit_cy"),
        head_rectify_mode=str(vc_h["rectify_mode"]),
        nominal_head_elevation_in_shell_deg=as_finite_float(
            vc_h["nominal_head_elevation_in_shell_deg"], "nominal_head_elevation_in_shell_deg"
        ),
        wrist_focal_policy=str(vc_w["focal_policy"]),
        wrist_explicit_fx=as_finite_float(vc_w["explicit_fx"], "wrist.explicit_fx"),
        wrist_explicit_fy=as_finite_float(vc_w["explicit_fy"], "wrist.explicit_fy"),
        wrist_explicit_cx=as_finite_float(vc_w["explicit_cx"], "wrist.explicit_cx"),
        wrist_explicit_cy=as_finite_float(vc_w["explicit_cy"], "wrist.explicit_cy"),
        canonical_palm_camera_in_e_star_m=as_finite_vec(
            vc_w["canonical_palm_camera_in_e_star_m"],
            3,
            "canonical_palm_camera_in_e_star_m",
            read_only=True,
        ),
        wrist_working_depth_m=work_d,
        plane_normal_in_c_star=p_norm_unit,
        pika_legacy_close_capture_fx=legacy_h_fx,
        pika_gravity_roll_bin_deg=roll_bin_deg,
    )

    return VirtualCameraConfig(
        source_path=source_path,
        pika_extrinsic_preset=pika_preset,
        autolife_real_extrinsic_preset=auto_real_preset,
        autolife_model_extrinsic_preset=auto_model_preset,
        gripper_reference=grip_ref,
        pika_cameras=pika_cams,
        pika_extrinsics_presets=pika_exts,
        autolife_cameras=auto_cams,
        autolife_extrinsics_presets=auto_exts,
        virtual_camera_layer=vc_cfg,
        canonical_fingertip_in_wrist=cf_cfg,
    )


def load_virtual_camera_config(
    config_path: Path | str = DEFAULT_VIRTUAL_CAMERA_CONFIG_PATH,
) -> VirtualCameraConfig:
    """加载并严格校验 ``config/virtual_camera.yaml``（或传入配置目录中的 ``virtual_camera.yaml``）。"""
    path = Path(config_path).expanduser().resolve()
    if path.is_dir():
        path = (path / "virtual_camera.yaml").resolve()
    raw = _read_yaml_or_json(path)
    return parse_virtual_camera_config_mapping(raw, source_path=path)


__all__ = [
    "CAMERA_SLOTS",
    "CameraExtrinsic",
    "CameraIntrinsics",
    "CameraSlot",
    "CanonicalFingertipConfig",
    "DEFAULT_VIRTUAL_CAMERA_CONFIG_PATH",
    "VirtualCameraConfig",
    "VirtualCameraLayerConfig",
    "has_virtual_camera_sections",
    "load_virtual_camera_config",
    "parse_virtual_camera_config_mapping",
]
