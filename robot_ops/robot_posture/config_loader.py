"""``config/robot_posture.yaml`` 解析器与组合式 ``RobotPostureConfig``（单向引用 ``embodiment_specs``、``virtual_camera`` 与 ``gripper_mapping``）。"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import numpy as np

from embodiment_specs import (
    AUTOLIFE_ARM_JOINT_NAMES,
    AUTOLIFE_CONTROLLER_REL_PATH,
    AUTOLIFE_HEAD_FK_CHAIN_TO_HEAD_LINK,
    AUTOLIFE_LEG_WAIST_JOINTS,
    AUTOLIFE_NECK_JOINTS,
    AUTOLIFE_URDF_REL_PATH,
    DEFAULT_MIN_BIMANUAL_TIP_SEP_M,
    DEFAULT_MODEL_ARM_REST_DEG,
    DEFAULT_NODE_ID,
    DEFAULT_SAFE_WS_MAX_M,
    DEFAULT_SAFE_WS_MIN_M,
    get_autolife_T_robot_from_e_star,
    make_autolife_bimanual_ik_spec_kwargs,
)
from gripper_mapping.config_loader import (
    DEFAULT_GRIPPER_CONFIG_PATH,
    AutolifeGripperConfig,
    PikaGripperConfig,
    has_gripper_sections,
    load_gripper_config,
    parse_gripper_config_mapping,
)
from rigid_body import JointKind, SerialJointSpec, forward_kinematics_serial_chain
from se3_math.validators import (
    as_finite_float,
    as_finite_vec,
    as_positive_int,
)
from virtual_camera.config_loader import (
    DEFAULT_VIRTUAL_CAMERA_CONFIG_PATH,
    CameraExtrinsic,
    CameraIntrinsics,
    CameraSlot,
    CanonicalFingertipConfig,
    VirtualCameraLayerConfig,
    has_virtual_camera_sections,
    load_virtual_camera_config,
    parse_virtual_camera_config_mapping,
)

EXP_ROOT: Path = next(
    (
        p
        for p in Path(__file__).resolve().parents
        if (p / "pyproject.toml").is_file() or (p / "config" / "virtual_camera.yaml").is_file()
    ),
    Path(__file__).resolve().parents[2],
)
DEFAULT_ROBOT_POSTURE_CONFIG_PATH: Path = EXP_ROOT / "config" / "robot_posture.yaml"
CONTROLLER_MODES = ("ASYNC", "SYNC")
DEFAULT_CONTROLLER_MODE = CONTROLLER_MODES[0]


@dataclass(frozen=True)
class AutolifeKinematicsConfig:
    model_urdf_path: Path
    real_ground_z_offset_m: float
    head_fk_chain_to_head_link: tuple[SerialJointSpec, ...]
    joint_limits_deg: dict[str, tuple[float, float]]
    ws_min_m: np.ndarray
    ws_max_m: np.ndarray
    min_bimanual_tip_sep_m: float
    canonical_fingertip_override: CanonicalFingertipConfig | None = None

    def body_fk(self, leg_waist_deg, neck_deg, *, stop_at_joint_origin: str | None = None) -> np.ndarray:
        names = (*AUTOLIFE_LEG_WAIST_JOINTS, *AUTOLIFE_NECK_JOINTS)
        angles = (*as_finite_vec(leg_waist_deg, 4, "leg_waist_deg"), *as_finite_vec(neck_deg, 3, "neck_deg"))
        return forward_kinematics_serial_chain(
            self.head_fk_chain_to_head_link, dict(zip(names, np.radians(angles))),
            stop_at_joint_origin=stop_at_joint_origin,
        )

    def T_wrist_from_e_star(self, side: str, reference: str = "pad_bbox_center") -> np.ndarray:
        if self.canonical_fingertip_override is not None:
            return self.canonical_fingertip_override.T_wrist_from_e_star(side, reference)
        return get_autolife_T_robot_from_e_star(side, reference=reference)


@dataclass(frozen=True)
class Ros2PrepareConfig:
    node_id: str
    hz: float
    max_steps: int
    max_step_m: float
    max_rot_deg: float
    pos_tol_m: float
    rot_tol_deg: float
    gripper_tol_01: float


@dataclass(frozen=True)
class InitialPostureSolverConfig:
    table_height_m: float
    table_front_x_m: float
    table_depth_m: float
    table_width_m: float
    table_thickness_m: float
    min_elbow_table_clearance_m: float
    elbow_link_radius_m: float
    min_elbow_torso_lateral_y_m: float
    max_elbow_bend_deg: float
    knee_front_radius_m: float
    model_arm_rest_deg: dict[str, tuple[float, ...]]
    ros2: Ros2PrepareConfig


@dataclass(frozen=True)
class RobotPostureConfig:
    source_path: Path
    virtual_camera_source_path: Path
    gripper_source_path: Path
    pika_extrinsic_preset: str
    autolife_real_extrinsic_preset: str
    autolife_model_extrinsic_preset: str
    gripper_reference: str
    pika_cameras: dict[CameraSlot, CameraIntrinsics]
    pika_extrinsics_presets: dict[str, dict[CameraSlot, CameraExtrinsic]]
    pika_gripper: PikaGripperConfig
    autolife_cameras: dict[CameraSlot, CameraIntrinsics]
    autolife_extrinsics_presets: dict[str, dict[CameraSlot, CameraExtrinsic]]
    autolife_gripper: AutolifeGripperConfig
    autolife_kinematics: AutolifeKinematicsConfig
    virtual_camera_layer: VirtualCameraLayerConfig
    initial_posture_solver: InitialPostureSolverConfig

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
        ref = self.gripper_reference if reference is None else reference
        return self.autolife_kinematics.T_wrist_from_e_star(side, ref)


def _read_yaml_or_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"Robot posture config file not found: {path}")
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


def _controller_settings(controller_mode: str) -> dict[str, Any]:
    if not isinstance(controller_mode, str) or controller_mode not in CONTROLLER_MODES:
        raise ValueError(f"controller_mode must be one of {CONTROLLER_MODES}, got {controller_mode!r}.")
    archive = _read_yaml_or_json(EXP_ROOT / AUTOLIFE_CONTROLLER_REL_PATH)
    source = archive.get("source")
    if (
        not isinstance(source, Mapping) or source.get("robot") != DEFAULT_NODE_ID
        or source.get("robot_version") != AUTOLIFE_URDF_REL_PATH.stem
    ):
        raise ValueError(f"Expected controller settings for {DEFAULT_NODE_ID} / {AUTOLIFE_URDF_REL_PATH.stem}.")
    return archive["controller"]


def load_arm_jerk_limits_deg_s3(controller_mode: str = DEFAULT_CONTROLLER_MODE) -> np.ndarray:
    key = f"ARM_JERK_LIMIT_{controller_mode}"
    values = _controller_settings(controller_mode)[key]
    limits = as_finite_vec(values, len(AUTOLIFE_ARM_JOINT_NAMES["left"]), key)
    if np.any(limits <= 0.):
        raise ValueError(f"{key} must be positive.")
    return limits


def load_controller_ik_spec_kwargs(
    urdf_path: Path | str, *, controller_mode: str = DEFAULT_CONTROLLER_MODE,
) -> dict[str, Any]:
    """仅离线规划加载机载控制器的预留角和限速。回读与正运动学保留原始角度。"""
    controller = _controller_settings(controller_mode)
    zones = controller["MOTOR_DEAD_ZONE"]
    margins = {}
    speeds = {}
    for group, names in (
        ("LEG_WAIST", AUTOLIFE_LEG_WAIST_JOINTS),
        ("NECK", AUTOLIFE_NECK_JOINTS),
        ("LEFT_ARM", AUTOLIFE_ARM_JOINT_NAMES["left"]),
        ("RIGHT_ARM", AUTOLIFE_ARM_JOINT_NAMES["right"]),
    ):
        lower = as_finite_vec(zones[f"{group}_LOWER_DEAD_ZONE"], len(names), f"{group} lower margins")
        upper = as_finite_vec(zones[f"{group}_UPPER_DEAD_ZONE"], len(names), f"{group} upper margins")
        margins.update(zip(names, zip(lower, upper)))
        speed_group = "ARM" if group.endswith("_ARM") else group
        key = f"{speed_group}_{controller_mode}_SPEED_LIMIT"
        speeds.update(zip(names, as_finite_vec(controller[key], len(names), key)))
    kwargs = make_autolife_bimanual_ik_spec_kwargs(EXP_ROOT)
    kwargs.update(urdf_path=Path(urdf_path), joint_margins_deg=margins, joint_velocity_limits_deg_s=speeds)
    return kwargs


def _parse_head_fk_chain_override(raw_chain: Any) -> tuple[SerialJointSpec, ...]:
    if not isinstance(raw_chain, list) or not raw_chain:
        raise ValueError("autolife.kinematics.head_fk_chain_to_head_link must be a non-empty list.")
    specs: list[SerialJointSpec] = []
    for idx, item in enumerate(raw_chain):
        if not isinstance(item, Mapping):
            raise ValueError(f"head_fk_chain_to_head_link[{idx}] must be a mapping.")
        jname = str(item["name"])
        jtype = cast(JointKind, str(item.get("type", item.get("joint_type", ""))))
        xyz = as_finite_vec(item["xyz_m"], 3, f"{jname}.xyz_m")
        rpy = as_finite_vec(item["rpy_rad"], 3, f"{jname}.rpy_rad")
        ax = as_finite_vec(item.get("axis", (0.0, 0.0, 0.0)), 3, f"{jname}.axis")
        specs.append(
            SerialJointSpec(
                name=jname,
                joint_type=jtype,
                xyz_m=(float(xyz[0]), float(xyz[1]), float(xyz[2])),
                rpy_rad=(float(rpy[0]), float(rpy[1]), float(rpy[2])),
                axis=(float(ax[0]), float(ax[1]), float(ax[2])),
            )
        )
    return tuple(specs)


def load_posture_config(
    config_path: Path | str = DEFAULT_ROBOT_POSTURE_CONFIG_PATH,
    *,
    virtual_camera_config_path: Path | str | None = None,
    gripper_config_path: Path | str | None = None,
) -> RobotPostureConfig:
    """加载 ``config/robot_posture.yaml``，并单向组合 ``virtual_camera`` 与 ``gripper_mapping`` 配置。"""
    path = Path(config_path).expanduser().resolve()
    config_dir: Path | None = None
    if path.is_dir():
        config_dir = path
        path = (path / "robot_posture.yaml").resolve()
    raw = _read_yaml_or_json(path)

    if virtual_camera_config_path is not None:
        vc_cfg = load_virtual_camera_config(virtual_camera_config_path)
    elif has_virtual_camera_sections(raw):
        vc_cfg = parse_virtual_camera_config_mapping(raw, source_path=path)
    elif config_dir is not None and (config_dir / "virtual_camera.yaml").is_file():
        vc_cfg = load_virtual_camera_config(config_dir / "virtual_camera.yaml")
    elif (path.parent / "virtual_camera.yaml").is_file():
        vc_cfg = load_virtual_camera_config(path.parent / "virtual_camera.yaml")
    else:
        vc_cfg = load_virtual_camera_config(DEFAULT_VIRTUAL_CAMERA_CONFIG_PATH)

    if gripper_config_path is not None:
        grip_cfg = load_gripper_config(gripper_config_path)
    elif has_gripper_sections(raw):
        grip_cfg = parse_gripper_config_mapping(raw, source_path=path)
    elif config_dir is not None and (config_dir / "gripper_mapping.yaml").is_file():
        grip_cfg = load_gripper_config(config_dir / "gripper_mapping.yaml")
    elif (path.parent / "gripper_mapping.yaml").is_file():
        grip_cfg = load_gripper_config(path.parent / "gripper_mapping.yaml")
    else:
        grip_cfg = load_gripper_config(DEFAULT_GRIPPER_CONFIG_PATH)

    kin_raw = raw["autolife"]["kinematics"]
    urdf_rel = Path(str(kin_raw.get("model_urdf_path", AUTOLIFE_URDF_REL_PATH)))
    urdf_path = urdf_rel if urdf_rel.is_absolute() else (EXP_ROOT / urdf_rel).resolve()

    raw_chain = kin_raw.get("head_fk_chain_to_head_link")
    head_fk_chain = (
        AUTOLIFE_HEAD_FK_CHAIN_TO_HEAD_LINK
        if raw_chain is None
        else _parse_head_fk_chain_override(raw_chain)
    )

    jlims: dict[str, tuple[float, float]] = {}
    for jn, bounds in kin_raw["joint_limits_deg"].items():
        bvec = as_finite_vec(bounds, 2, f"joint_limits_deg.{jn}", read_only=True)
        if bvec[0] >= bvec[1]:
            raise ValueError(f"joint_limits_deg.{jn} lower >= upper: {bvec.tolist()}")
        jlims[str(jn)] = (float(bvec[0]), float(bvec[1]))

    ws_raw = kin_raw.get("workspace_bounds_m")
    if ws_raw is None:
        ws_min = as_finite_vec(list(DEFAULT_SAFE_WS_MIN_M), 3, "ws_min_m", read_only=True)
        ws_max = as_finite_vec(list(DEFAULT_SAFE_WS_MAX_M), 3, "ws_max_m", read_only=True)
        min_tip_sep = float(DEFAULT_MIN_BIMANUAL_TIP_SEP_M)
    else:
        if not isinstance(ws_raw, Mapping):
            raise ValueError("autolife.kinematics.workspace_bounds_m must be a mapping.")
        ws_min = as_finite_vec(
            ws_raw.get("ws_min_m", list(DEFAULT_SAFE_WS_MIN_M)), 3, "ws_min_m", read_only=True
        )
        ws_max = as_finite_vec(
            ws_raw.get("ws_max_m", list(DEFAULT_SAFE_WS_MAX_M)), 3, "ws_max_m", read_only=True
        )
        min_tip_sep = as_finite_float(
            ws_raw.get("min_bimanual_tip_sep_m", DEFAULT_MIN_BIMANUAL_TIP_SEP_M),
            "min_bimanual_tip_sep_m",
        )

    auto_kin = AutolifeKinematicsConfig(
        model_urdf_path=urdf_path,
        real_ground_z_offset_m=as_finite_float(kin_raw["real_ground_z_offset_m"], "real_ground_z_offset_m"),
        head_fk_chain_to_head_link=head_fk_chain,
        joint_limits_deg=jlims,
        ws_min_m=ws_min,
        ws_max_m=ws_max,
        min_bimanual_tip_sep_m=min_tip_sep,
        canonical_fingertip_override=vc_cfg.canonical_fingertip_in_wrist,
    )

    ip_raw = raw["initial_posture_solver"]
    r2_raw = ip_raw["ros2"]
    ros2_cfg = Ros2PrepareConfig(
        node_id=str(r2_raw["node_id"]),
        hz=as_finite_float(r2_raw["hz"], "ros2.hz"),
        max_steps=as_positive_int(r2_raw["max_steps"], "ros2.max_steps"),
        max_step_m=as_finite_float(r2_raw["max_step_m"], "ros2.max_step_m"),
        max_rot_deg=as_finite_float(r2_raw["max_rot_deg"], "ros2.max_rot_deg"),
        pos_tol_m=as_finite_float(r2_raw["pos_tol_m"], "ros2.pos_tol_m"),
        rot_tol_deg=as_finite_float(r2_raw["rot_tol_deg"], "ros2.rot_tol_deg"),
        gripper_tol_01=as_finite_float(r2_raw["gripper_tol_01"], "ros2.gripper_tol_01"),
    )
    table_front_x = as_finite_float(ip_raw["table_front_x_m"], "table_front_x_m")
    table_depth = as_finite_float(ip_raw["table_depth_m"], "table_depth_m")
    table_width = as_finite_float(ip_raw["table_width_m"], "table_width_m")
    table_thickness = as_finite_float(ip_raw["table_thickness_m"], "table_thickness_m")
    if table_front_x <= 0.0 or table_depth <= 0.0 or table_width <= 0.0 or table_thickness <= 0.0:
        raise ValueError("table_front_x_m, table_depth_m, table_width_m, table_thickness_m must all be > 0.")

    min_elb_tbl = as_finite_float(ip_raw["min_elbow_table_clearance_m"], "min_elbow_table_clearance_m", min_val=0.0)
    elb_rad = as_finite_float(ip_raw["elbow_link_radius_m"], "elbow_link_radius_m", min_val=0.0)
    min_elb_lat = as_finite_float(ip_raw["min_elbow_torso_lateral_y_m"], "min_elbow_torso_lateral_y_m", min_val=0.0)
    max_elb_bend = as_finite_float(ip_raw["max_elbow_bend_deg"], "max_elbow_bend_deg")
    knee_rad = as_finite_float(ip_raw["knee_front_radius_m"], "knee_front_radius_m", min_val=0.0)
    if not (0.0 < max_elb_bend <= 180.0):
        raise ValueError(f"max_elbow_bend_deg={max_elb_bend} must be in (0, 180].")

    arm_rest_raw = ip_raw.get("model_arm_rest_deg", DEFAULT_MODEL_ARM_REST_DEG)
    if not isinstance(arm_rest_raw, Mapping):
        raise ValueError("initial_posture_solver.model_arm_rest_deg must be a mapping.")
    arm_rest_deg: dict[str, tuple[float, ...]] = {}
    for side in ("left", "right"):
        rvec = as_finite_vec(arm_rest_raw[side], 7, f"model_arm_rest_deg.{side}", read_only=True)
        arm_rest_deg[side] = tuple(float(v) for v in rvec)

    ip_cfg = InitialPostureSolverConfig(
        table_height_m=as_finite_float(ip_raw["table_height_m"], "table_height_m"),
        table_front_x_m=table_front_x,
        table_depth_m=table_depth,
        table_width_m=table_width,
        table_thickness_m=table_thickness,
        min_elbow_table_clearance_m=min_elb_tbl,
        elbow_link_radius_m=elb_rad,
        min_elbow_torso_lateral_y_m=min_elb_lat,
        max_elbow_bend_deg=max_elb_bend,
        knee_front_radius_m=knee_rad,
        model_arm_rest_deg=arm_rest_deg,
        ros2=ros2_cfg,
    )

    return RobotPostureConfig(
        source_path=path,
        virtual_camera_source_path=vc_cfg.source_path,
        gripper_source_path=grip_cfg.source_path,
        pika_extrinsic_preset=vc_cfg.pika_extrinsic_preset,
        autolife_real_extrinsic_preset=vc_cfg.autolife_real_extrinsic_preset,
        autolife_model_extrinsic_preset=vc_cfg.autolife_model_extrinsic_preset,
        gripper_reference=vc_cfg.gripper_reference,
        pika_cameras=vc_cfg.pika_cameras,
        pika_extrinsics_presets=vc_cfg.pika_extrinsics_presets,
        pika_gripper=grip_cfg.pika_gripper,
        autolife_cameras=vc_cfg.autolife_cameras,
        autolife_extrinsics_presets=vc_cfg.autolife_extrinsics_presets,
        autolife_gripper=grip_cfg.autolife_gripper,
        autolife_kinematics=auto_kin,
        virtual_camera_layer=vc_cfg.virtual_camera_layer,
        initial_posture_solver=ip_cfg,
    )


__all__ = [
    "CONTROLLER_MODES",
    "DEFAULT_CONTROLLER_MODE",
    "DEFAULT_ROBOT_POSTURE_CONFIG_PATH",
    "AutolifeKinematicsConfig",
    "InitialPostureSolverConfig",
    "RobotPostureConfig",
    "Ros2PrepareConfig",
    "load_arm_jerk_limits_deg_s3",
    "load_controller_ik_spec_kwargs",
    "load_posture_config",
]
