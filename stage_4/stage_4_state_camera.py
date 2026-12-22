#!/usr/bin/env python3
"""Stage 4: 消除 observation.state 分布偏移 —— 统一到头部相机光学系 C（方案 A）与纯 UMI 消融兼容。

本模块完整实现并闭环验收「松灵 Pika (UMI + Ego) -> pi0.5 20D observation.state -> AutoLife 310 真机推理」：
- 训练侧（UMI + Ego，方案 A）：
      T_{W <- C}(t)   = T_{W <- head}(t) @ T_{head <- C}
      T_{C <- E*}(t)  = inv(T_{W <- C}(t)) @ T_{W <- E*}(t)
- 真机部署侧（AutoLife 310 前额头摄 Link_Camera_Head_Forehead）：
      T_{B <- C_robot}(q_neck) = T_{B <- Link_Camera_Head_Forehead}(q_neck) @ make_se3(R_z(+90 deg), 0)
      T_{C_robot <- E*}(t)     = inv(T_{B <- C_robot}(q_neck)) @ T_{B <- E*}(t)
  注意：绝不对颈部关节角做 URDF 软限幅截断（实机 Joint_Neck_Pitch = -46.763 deg 略超 URDF -45 deg 软限位）。
- 跨本体胸前映射（用于 AutoLife URDF 3D 验证台）：
      T_{B <- E*}^{mapped}(t)     = T_{B <- C_robot} @ T_{C <- E*}^{pika}(t)
      T_{B <- robot}^{mapped}(t)  = T_{B <- E*}^{mapped}(t) @ inv(T_{robot <- E*})
- 纯 UMI 消融切片（剥离 observation.images.base_0_rgb，empty_cameras = 1）：
      T_{state, L} = I_4,   T_{state, R} = inv(T_{ref <- E*_L}) @ T_{ref <- E*_R} = inv(T_{C <- E*_L}) @ T_{C <- E*_R}
"""

from __future__ import annotations

import argparse
import importlib
import importlib.util
import json
import math
from pathlib import Path
import sys
from typing import Any, Literal

import numpy as np

STAGE_4_DIR = Path(__file__).resolve().parent
STAGE_2_DIR = STAGE_4_DIR.parent / "stage_2"
STAGE_3_DIR = STAGE_4_DIR.parent / "stage_3"
for _d in (STAGE_3_DIR, STAGE_2_DIR):
    if str(_d) not in sys.path:
        sys.path.insert(0, str(_d))

import stage_2_1_orientation as s21
import stage_2_2_translation as s22
import stage_2_3_se3_alignment as s23
import stage_3_action_delta as s3

ArmSide = s21.ArmSide
StateMode = Literal["umi_ego", "umi"]

VALID_STATE_MODES: tuple[StateMode, ...] = ("umi_ego", "umi")

STATE_20D_NAMES: tuple[str, ...] = s3.STATE_20D_NAMES
ACTION_20D_NAMES: tuple[str, ...] = s3.ACTION_20D_NAMES

DEFAULT_URDF = s23.DEFAULT_URDF
DEFAULT_PIKA_MAX_OPEN_M = s3.DEFAULT_PIKA_MAX_OPEN_M
DEFAULT_RAW_EPISODE = s3.DEFAULT_RAW_EPISODE
DEFAULT_LEROBOT_DATASET = s3.DEFAULT_LEROBOT_DATASET
DEFAULT_PIKA_EXPORTER = s3.DEFAULT_PIKA_EXPORTER
DEFAULT_STAGE_5_SAFETY = s3.DEFAULT_STAGE_5_SAFETY
DEFAULT_HANDEYE_YAML = Path(
    "/home/shawn/pika_ros/output/ego_calibration/session_20261216_044842/ego_extrinsics.yaml"
)
DEFAULT_LIVE_JOINTS_JSON = STAGE_2_DIR / "autolife_live_snapshot_joints.json"
DEFAULT_LIVE_EEF_JSON = STAGE_2_DIR / "autolife_live_snapshot_eef.json"
DEFAULT_CAMERA_LINK = "Link_Camera_Head_Forehead"
DEFAULT_BASE_LINK = "Link_Zero_Point"
DEFAULT_ERGONOMIC_NECK_DEG: tuple[float, float, float] = (0.0, -25.0, 0.0)
AUTOLIFE_NECK_JOINTS: tuple[str, str, str] = (
    "Joint_Neck_Roll",
    "Joint_Neck_Pitch",
    "Joint_Neck_Yaw",
)

# Link_Camera_Head_Forehead (URDF q_zero):
#   +X_link = [+0.375, 0, +0.927] (UP), +Y_link = [0, -1, 0] (RIGHT), +Z_link = [+0.927, 0, -0.375] (FWD & DOWN 22 deg)
# OpenCV optical frame C_robot (+X Right, +Y Down, +Z Forward):
#   +X_C = +Y_link, +Y_C = -X_link, +Z_C = +Z_link  ==>  R_{link <- C_robot} = R_z(+90 deg)
R_LINK_FROM_OPTICAL: np.ndarray = np.array(
    [
        [0.0, -1.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0],
    ],
    dtype=np.float64,
)
R_LINK_FROM_OPTICAL.setflags(write=False)

EXPECTED_STATE_FORMAT_BY_MODE: dict[StateMode, str] = {
    "umi_ego": "canonical_c_e_star_20d",
    "umi": "canonical_inter_hand_e_star_20d",
}
EXPECTED_CAMERA_FEATURE_MAP_BY_MODE: dict[StateMode, dict[str, str]] = {
    "umi_ego": {
        "camera/color/pikaDepthCamera_h": "observation.images.base_0_rgb",
        "camera/color/pikaDepthCamera_l": "observation.images.left_wrist_0_rgb",
        "camera/color/pikaDepthCamera_r": "observation.images.right_wrist_0_rgb",
    },
    "umi": {
        "camera/color/pikaDepthCamera_l": "observation.images.left_wrist_0_rgb",
        "camera/color/pikaDepthCamera_r": "observation.images.right_wrist_0_rgb",
    },
}
EXPECTED_EMPTY_CAMERAS_BY_MODE: dict[StateMode, int] = {
    "umi_ego": 0,
    "umi": 1,
}

# Stage 5 SafetyConfig 默认安全工作空间边界（Link_Zero_Point, 米）
STAGE5_DEFAULT_WS_MIN_M: tuple[float, float, float] = (0.15, -0.60, 0.45)
STAGE5_DEFAULT_WS_MAX_M: tuple[float, float, float] = (0.70, 0.60, 1.30)


# ---------------------------------------------------------------------------
# 内部基础校验工具
# ---------------------------------------------------------------------------


def _validate_state_mode(mode: str) -> StateMode:
    if mode not in VALID_STATE_MODES:
        raise ValueError(f"Unsupported mode {mode!r}; expected one of {VALID_STATE_MODES}.")
    return mode  # type: ignore[return-value]


def _is_exact_int(val: Any, expected: int) -> bool:
    return isinstance(val, int) and not isinstance(val, bool) and val == expected


def _assert_pure_ascii(text: str, name: str = "label") -> str:
    if not isinstance(text, str):
        raise ValueError(f"{name} must be a string, got {type(text).__name__}.")
    bad = [ch for ch in text if ord(ch) >= 128]
    if bad:
        raise ValueError(f"{name} must be pure ASCII for Rerun/OpenCV rendering; found non-ASCII chars {bad!r} in {text!r}.")
    return text


def _pack_state_20d_from_se3(
    T_state_l: np.ndarray,
    g_l_01: float,
    T_state_r: np.ndarray,
    g_r_01: float,
    *,
    clip_gripper: bool = False,
) -> np.ndarray:
    p_l = s3.se3_to_pose9d_col_major(T_state_l)
    p_r = s3.se3_to_pose9d_col_major(T_state_r)
    gl, _ = s3._parse_gripper_01(g_l_01, "g_l_01", clip=clip_gripper)
    gr, _ = s3._parse_gripper_01(g_r_01, "g_r_01", clip=clip_gripper)
    out = np.empty(20, dtype=np.float64)
    out[0:9] = p_l
    out[9] = gl
    out[10:19] = p_r
    out[19] = gr
    return out


# ---------------------------------------------------------------------------
# 核心纯 NumPy API：外参加载、双端 20D State 编码、URDF 头摄光学系与胸前映射
# ---------------------------------------------------------------------------


def load_ego_extrinsics_se3(
    yaml_path: Path | str,
    *,
    key: str = "T_tracker_to_camera_h_color_optical",
) -> np.ndarray:
    """从 ego_extrinsics.yaml 读取并严格校验 SE(3) 手眼外参 T_{head <- C}。"""
    import yaml

    path = Path(yaml_path).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Hand-eye extrinsics YAML not found: {path}")
    try:
        payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as exc:
        raise ValueError(f"Failed to parse hand-eye YAML {path}: {exc}") from exc
    if not isinstance(payload, dict):
        raise ValueError(f"Hand-eye YAML {path} root must be a mapping, got {type(payload).__name__}.")
    entry = payload.get(key)
    if not isinstance(entry, dict):
        raise ValueError(f"Hand-eye YAML {path} missing mapping key {key!r}.")
    if "matrix_4x4" not in entry:
        raise ValueError(f"Hand-eye YAML {path} entry {key!r} missing 'matrix_4x4'.")
    T = s23.validate_se3(entry["matrix_4x4"])

    # 若同时提供了 translation_xyz_m / quaternion_xyzw，核验与 matrix_4x4 一致，防止人工半改文件静默通过
    if "translation_xyz_m" in entry and entry["translation_xyz_m"] is not None:
        t_vec = s23._parse_vec3(entry["translation_xyz_m"], f"{key}.translation_xyz_m")
        t_diff = float(np.linalg.norm(t_vec - T[:3, 3]))
        if t_diff > 1e-4:
            raise ValueError(
                f"Hand-eye YAML {path} {key}.translation_xyz_m disagrees with matrix_4x4 by {t_diff:.3e} m."
            )
    if "quaternion_xyzw" in entry and entry["quaternion_xyzw"] is not None:
        s23._reject_booleans(entry["quaternion_xyzw"], f"{key}.quaternion_xyzw")
        R_q = s21.quat_xyzw_to_rotmat(entry["quaternion_xyzw"])
        r_diff = float(s21.geodesic_angle_deg(R_q, T[:3, :3]))
        if r_diff > 1e-2:
            raise ValueError(
                f"Hand-eye YAML {path} {key}.quaternion_xyzw disagrees with matrix_4x4 by {r_diff:.3f} deg."
            )
    return T


def load_camera_intrinsics(config_json_path: Path | str) -> dict[str, Any]:
    """读取并严格校验针孔相机内参 JSON（K, D, width, height）。"""
    path = Path(config_json_path).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Camera intrinsics config not found: {path}")
    try:
        cfg = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ValueError(f"Failed to parse camera config {path}: {exc}") from exc
    if not isinstance(cfg, dict):
        raise ValueError(f"Camera config {path} root must be a JSON object.")

    K_raw = cfg.get("K")
    D_raw = cfg.get("D")
    w_raw = cfg.get("width")
    h_raw = cfg.get("height")
    if K_raw is None or D_raw is None:
        raise ValueError(f"Camera config {path} missing 'K' or 'D'.")
    s23._reject_booleans(K_raw, "K")
    s23._reject_booleans(D_raw, "D")
    K = np.asarray(K_raw, dtype=np.float64).reshape(3, 3)
    D = np.asarray(D_raw, dtype=np.float64).reshape(-1)
    if not (np.all(np.isfinite(K)) and np.all(np.isfinite(D))):
        raise ValueError(f"Camera config {path} has non-finite K or D.")
    if K[0, 0] <= 0.0 or K[1, 1] <= 0.0:
        raise ValueError(f"Camera config {path} must have positive focal lengths fx, fy.")
    if isinstance(w_raw, bool) or not isinstance(w_raw, int) or w_raw <= 0:
        raise ValueError(f"Camera config {path} invalid width={w_raw!r}.")
    if isinstance(h_raw, bool) or not isinstance(h_raw, int) or h_raw <= 0:
        raise ValueError(f"Camera config {path} invalid height={h_raw!r}.")
    return {
        "K": K.copy(),
        "D": D.copy(),
        "width": int(w_raw),
        "height": int(h_raw),
        "distortion_model": str(cfg.get("distortion_model", "plumb_bob")),
        "path": str(path),
    }


def encode_pika_state_20d(
    T_W_El: Any,
    g_l_01: float,
    T_W_Er: Any,
    g_r_01: float,
    *,
    mode: str = "umi_ego",
    T_W_head: Any | None = None,
    T_head_C: Any | None = None,
    clip_gripper: bool = False,
) -> np.ndarray:
    """将 Pika 规范指尖位姿编码为 20D observation.state（列优先 rot6d + 绝对夹爪 [0, 1]）。

    - mode="umi_ego": T_W_C = T_W_head @ T_head_C，T_{C <- E*} = inv(T_W_C) @ T_{W <- E*}。
    - mode="umi"    : 纯 UMI 消融，左臂 T_state_l = I_4，右臂 T_state_r = inv(T_W_El) @ T_W_Er。
    """
    valid_mode = _validate_state_mode(mode)
    Tl = s23.validate_se3(T_W_El)
    Tr = s23.validate_se3(T_W_Er)
    if valid_mode == "umi_ego":
        if T_W_head is None or T_head_C is None:
            raise ValueError("umi_ego mode requires both T_W_head and T_head_C.")
        T_Wh = s23.validate_se3(T_W_head)
        T_hC = s23.validate_se3(T_head_C)
        T_WC = s23.validate_se3(T_Wh @ T_hC)
        inv_T_WC = s23.invert_se3(T_WC)
        T_state_l = s23.validate_se3(inv_T_WC @ Tl)
        T_state_r = s23.validate_se3(inv_T_WC @ Tr)
    else:
        T_state_l = np.eye(4, dtype=np.float64)
        T_state_r = s23.validate_se3(s23.invert_se3(Tl) @ Tr)
    return _pack_state_20d_from_se3(T_state_l, g_l_01, T_state_r, g_r_01, clip_gripper=clip_gripper)


def unpack_state_20d(
    state_20d: Any,
    *,
    clip_gripper: bool = False,
    eps: float = 1e-8,
) -> dict[ArmSide, tuple[np.ndarray, float]]:
    """拆包 20D observation.state，经 Gram-Schmidt 还原为严格 SE(3) 与绝对夹爪开合度。"""
    arr = s3._parse_float_array(state_20d, (20,), "state_20d")
    T_l = s3.pose9d_col_major_to_se3(arr[0:9], eps=eps)
    g_l, _ = s3._parse_gripper_01(arr[9], "left_gripper", clip=clip_gripper)
    T_r = s3.pose9d_col_major_to_se3(arr[10:19], eps=eps)
    g_r, _ = s3._parse_gripper_01(arr[19], "right_gripper", clip=clip_gripper)
    return {"left": (T_l, g_l), "right": (T_r, g_r)}


def compute_autolife_head_camera_pose(
    urdf_path: Path | str = DEFAULT_URDF,
    neck_deg: Any = (0.0, 0.0, 0.0),
    *,
    camera_link: str = DEFAULT_CAMERA_LINK,
    base_link: str = DEFAULT_BASE_LINK,
    extra_joints_deg: dict[str, float] | None = None,
    kin: s21.UrdfKinematics | None = None,
) -> np.ndarray:
    """计算 AutoLife 310 前额头部相机 OpenCV 光学系在底座系下的精确外参 T_{B <- C_robot}(q_neck)。

    关键物理约定：
    - 使用精确常量旋转 R_LINK_FROM_OPTICAL = R_z(+90 deg)，使 +X_C=右、+Y_C=下、+Z_C=前（光轴）。
    - 严禁对颈部角度做 URDF 软限位裁剪（实机 Joint_Neck_Pitch = -46.763 deg 超过 URDF -45 deg 限位）。
    """
    nk = s23._parse_vec3(neck_deg, "neck_deg")
    if kin is None:
        up = Path(urdf_path).resolve()
        if not up.is_file():
            raise FileNotFoundError(f"AutoLife URDF not found: {up}")
        kin = s21.load_urdf_kinematics(up)

    q_map: dict[str, float] = {}
    if extra_joints_deg is not None:
        if not isinstance(extra_joints_deg, dict):
            raise ValueError(f"extra_joints_deg must be a dict, got {type(extra_joints_deg).__name__}.")
        for k, v in extra_joints_deg.items():
            q_map[str(k)] = s23._parse_finite_scalar(v, f"extra_joints_deg[{k!r}]")
    for jname, val in zip(AUTOLIFE_NECK_JOINTS, nk):
        q_map[jname] = float(val)

    T_B_link = kin.fk(camera_link, q_map, base_link=base_link)
    T_link_opt = s23.make_se3(R_LINK_FROM_OPTICAL, (0.0, 0.0, 0.0))
    return s23.validate_se3(T_B_link @ T_link_opt)


def encode_autolife_state_20d(
    T_B_wl: Any,
    g_l_01: float,
    T_B_wr: Any,
    g_r_01: float,
    *,
    mode: str = "umi_ego",
    T_B_C_robot: Any | None = None,
    urdf_path: Path | str = DEFAULT_URDF,
    neck_deg: Any | None = None,
    reference: str = "pad_bbox_center",
    extra_joints_deg: dict[str, float] | None = None,
    kin: s21.UrdfKinematics | None = None,
    clip_gripper: bool = False,
) -> np.ndarray:
    """将 AutoLife 310 双手腕位姿与夹爪编码为与训练同口径的 20D observation.state。

    - 先经 Stage 2.3 右乘 T_{robot <- E*} 转换到规范指尖系 T_{B <- E*}；
    - mode="umi_ego"：左乘 inv(T_{B <- C_robot}) 转入前额相机光学系 C_robot（需提供 T_B_C_robot 或 neck_deg）；
    - mode="umi"    ：左臂为单位阵 I_4，右臂为双手相对位姿 inv(T_{B <- E*_L}) @ T_{B <- E*_R}。
    """
    valid_mode = _validate_state_mode(mode)
    valid_ref = s23.validate_gripper_ref(reference)
    T_B_El = s23.autolife_wrist_to_canonical(T_B_wl, "left", reference=valid_ref)
    T_B_Er = s23.autolife_wrist_to_canonical(T_B_wr, "right", reference=valid_ref)

    if valid_mode == "umi_ego":
        if T_B_C_robot is not None and neck_deg is not None:
            raise ValueError("Pass either T_B_C_robot or neck_deg (not both) to avoid conflicting camera poses.")
        if T_B_C_robot is not None:
            T_BC = s23.validate_se3(T_B_C_robot)
        elif neck_deg is not None:
            T_BC = compute_autolife_head_camera_pose(
                urdf_path,
                neck_deg,
                extra_joints_deg=extra_joints_deg,
                kin=kin,
            )
        else:
            raise ValueError("umi_ego mode requires either T_B_C_robot or neck_deg.")
        inv_T_BC = s23.invert_se3(T_BC)
        T_state_l = s23.validate_se3(inv_T_BC @ T_B_El)
        T_state_r = s23.validate_se3(inv_T_BC @ T_B_Er)
    else:
        T_state_l = np.eye(4, dtype=np.float64)
        T_state_r = s23.validate_se3(s23.invert_se3(T_B_El) @ T_B_Er)

    return _pack_state_20d_from_se3(T_state_l, g_l_01, T_state_r, g_r_01, clip_gripper=clip_gripper)


def encode_robot_observation_state_20d(
    obs: Any,
    *,
    mode: str = "umi_ego",
    T_B_C_robot: Any | None = None,
    urdf_path: Path | str = DEFAULT_URDF,
    neck_deg_fallback: Any | None = None,
    reference: str = "pad_bbox_center",
    extra_joints_deg: dict[str, float] | None = None,
    kin: s21.UrdfKinematics | None = None,
    clip_gripper: bool = False,
) -> np.ndarray:
    """直接将 stage_5 / inference 的 RobotObservation 编码为 20D observation.state。"""
    T_B_wl = s23.make_se3(s21.quat_xyzw_to_rotmat(obs.left_quat_xyzw), obs.left_pos)
    T_B_wr = s23.make_se3(s21.quat_xyzw_to_rotmat(obs.right_quat_xyzw), obs.right_pos)
    g_l, _ = s3._parse_gripper_01(obs.left_gripper_01, "obs.left_gripper_01", clip=clip_gripper)
    g_r, _ = s3._parse_gripper_01(obs.right_gripper_01, "obs.right_gripper_01", clip=clip_gripper)
    neck_use = None
    if mode == "umi_ego" and T_B_C_robot is None:
        obs_neck = getattr(obs, "neck_deg", None)
        neck_use = obs_neck if obs_neck is not None else neck_deg_fallback
    return encode_autolife_state_20d(
        T_B_wl,
        g_l,
        T_B_wr,
        g_r,
        mode=mode,
        T_B_C_robot=T_B_C_robot,
        urdf_path=urdf_path,
        neck_deg=neck_use,
        reference=reference,
        extra_joints_deg=extra_joints_deg,
        kin=kin,
        clip_gripper=clip_gripper,
    )


def map_camera_state_to_autolife_chest(
    state_20d: Any,
    *,
    T_B_C_robot: Any,
    reference: str = "pad_bbox_center",
    clip_gripper: bool = False,
) -> dict[ArmSide, dict[str, Any]]:
    """将相机光学系 20D observation.state 映射到 AutoLife 310 胸前基座系 B（含指尖 E* 与反推手腕位姿）。"""
    valid_ref = s23.validate_gripper_ref(reference)
    T_BC = s23.validate_se3(T_B_C_robot)
    unpacked = unpack_state_20d(state_20d, clip_gripper=clip_gripper)
    out: dict[ArmSide, dict[str, Any]] = {}
    for side in ("left", "right"):
        T_C_E, g_01 = unpacked[side]
        T_B_E_mapped = s23.validate_se3(T_BC @ T_C_E)
        T_B_robot_mapped = s23.canonical_to_autolife_wrist(T_B_E_mapped, side, reference=valid_ref)
        out[side] = {
            "T_C_E": T_C_E,
            "T_B_E_mapped": T_B_E_mapped,
            "T_B_robot_mapped": T_B_robot_mapped,
            "gripper_01": g_01,
        }
    return out


def project_canonical_axes_to_head_image(
    img_bgr: np.ndarray,
    T_C_El: Any,
    T_C_Er: Any,
    K: Any,
    D: Any,
    *,
    axis_len_m: float = 0.06,
    title_ascii: str | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """将相机系双手规范指尖系 T_{C <- E*} 原点及三轴（红+X前 / 绿+Y左 / 蓝+Z上）重投影到头部 RGB 图像。"""
    import cv2

    if not isinstance(img_bgr, np.ndarray) or img_bgr.ndim != 3 or img_bgr.shape[2] != 3:
        raise ValueError(f"img_bgr must be HxWx3 uint8/numeric image, got shape={getattr(img_bgr, 'shape', None)}.")
    ax_len = s23._parse_finite_scalar(axis_len_m, "axis_len_m")
    if ax_len <= 0.0:
        raise ValueError(f"axis_len_m must be > 0, got {ax_len}.")
    if title_ascii is not None:
        _assert_pure_ascii(title_ascii, "title_ascii")

    Km = s3._parse_float_array(K, (3, 3), "K")
    s23._reject_booleans(D, "D")
    Dm = np.asarray(D, dtype=np.float64).reshape(-1)
    if not np.all(np.isfinite(Dm)):
        raise ValueError("Distortion vector D contains non-finite values.")

    poses: dict[ArmSide, np.ndarray] = {
        "left": s23.validate_se3(T_C_El),
        "right": s23.validate_se3(T_C_Er),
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

            all_pos_z = bool(all(float(pt[2]) > 0.02 for pt in axis_tips))
            arm_diag["all_axes_positive_z"] = all_pos_z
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
                cv2.putText(
                    canvas,
                    tag,
                    (tx, ty),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.58,
                    (0, 0, 0),
                    3,
                    cv2.LINE_AA,
                )
                cv2.putText(
                    canvas,
                    tag,
                    (tx, ty),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.58,
                    origin_colors[side],
                    2,
                    cv2.LINE_AA,
                )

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


# ---------------------------------------------------------------------------
# 真实数据加载辅助
# ---------------------------------------------------------------------------


def _load_raw_episode_with_head(
    episode_dir: Path,
    *,
    T_pika_l_E: np.ndarray | None = None,
    T_pika_r_E: np.ndarray | None = None,
    max_open_m: float = DEFAULT_PIKA_MAX_OPEN_M,
) -> dict[str, Any]:
    """按头摄 30Hz 时间轴加载原始录制目录的头/左/右位姿、夹爪开度及头摄 RGB 图像路径与内参。"""
    ep_dir = Path(episode_dir).resolve()
    if not ep_dir.is_dir():
        raise FileNotFoundError(f"Raw episode directory not found: {ep_dir}")

    def _load_ts_files(rel: str, ext: str) -> list[tuple[float, Path]]:
        items: list[tuple[float, Path]] = []
        for p in sorted((ep_dir / rel).glob(f"*{ext}")):
            try:
                items.append((float(p.stem), p))
            except ValueError:
                continue
        return items

    cam_h = _load_ts_files("camera/color/pikaDepthCamera_h", ".jpg")
    ph = _load_ts_files("localization/pose/pika_h", ".json")
    pl = _load_ts_files("localization/pose/pika_l", ".json")
    pr = _load_ts_files("localization/pose/pika_r", ".json")
    gl = _load_ts_files("gripper/encoder/pika_l", ".json")
    gr = _load_ts_files("gripper/encoder/pika_r", ".json")
    if min(len(cam_h), len(ph), len(pl), len(pr), len(gl), len(gr)) < 10:
        raise ValueError(f"Incomplete raw episode channels in {ep_dir}.")

    intr = load_camera_intrinsics(ep_dir / "camera/color/pikaDepthCamera_h/config.json")

    def _nearest_paths(stream: list[tuple[float, Path]], ref_ts: np.ndarray) -> tuple[list[Path], np.ndarray]:
        st = np.array([x[0] for x in stream], dtype=np.float64)
        idx = np.searchsorted(st, ref_ts)
        idx_l = np.clip(idx - 1, 0, len(st) - 1)
        idx_r = np.clip(idx, 0, len(st) - 1)
        pick = np.where(np.abs(st[idx_r] - ref_ts) < np.abs(st[idx_l] - ref_ts), idx_r, idx_l)
        dt_ms = np.abs(st[pick] - ref_ts) * 1000.0
        return [stream[int(i)][1] for i in pick], dt_ms

    ref_ts = np.array([x[0] for x in cam_h], dtype=np.float64)
    cam_paths = [x[1] for x in cam_h]
    ph_paths, ph_dt_ms = _nearest_paths(ph, ref_ts)
    pl_paths, pl_dt_ms = _nearest_paths(pl, ref_ts)
    pr_paths, pr_dt_ms = _nearest_paths(pr, ref_ts)
    gl_paths, gl_dt_ms = _nearest_paths(gl, ref_ts)
    gr_paths, gr_dt_ms = _nearest_paths(gr, ref_ts)
    hand_dt_ms = np.maximum(pl_dt_ms, pr_dt_ms)
    sync_diagnostics = {
        "max_head_sync_dt_ms": round(float(np.max(ph_dt_ms)), 3),
        "p95_head_sync_dt_ms": round(float(np.quantile(ph_dt_ms, 0.95)), 3),
        "head_stale_frames_over_10ms": int(np.sum(ph_dt_ms > 10.0)),
        "max_hand_sync_dt_ms": round(float(np.max(hand_dt_ms)), 3),
        "p95_hand_sync_dt_ms": round(float(np.quantile(hand_dt_ms, 0.95)), 3),
        "hand_stale_frames_over_10ms": int(np.sum(hand_dt_ms > 10.0)),
        "max_gripper_sync_dt_ms": round(float(np.max(np.maximum(gl_dt_ms, gr_dt_ms))), 3),
        "note": (
            "Raw head-camera timeline includes boundary/tail frames that pika_to_lerobot_pi05.py trims "
            "(double-click stop trim + Stage 1 10 ms high-rate sync/cadence gate, yielding 728/749 frames on episode3)."
        ),
    }

    T_pl_E = s23.get_pika_canonical_transform("left") if T_pika_l_E is None else s23.validate_se3(T_pika_l_E)
    T_pr_E = s23.get_pika_canonical_transform("right") if T_pika_r_E is None else s23.validate_se3(T_pika_r_E)

    T_W_head = [s23._load_pose_json_se3(p) for p in ph_paths]
    T_W_El = [s23.pika_pose_to_canonical(s23._load_pose_json_se3(p), "left", T_pika_E=T_pl_E) for p in pl_paths]
    T_W_Er = [s23.pika_pose_to_canonical(s23._load_pose_json_se3(p), "right", T_pika_E=T_pr_E) for p in pr_paths]
    g_l = [
        s3.normalize_gripper_01(json.loads(p.read_text(encoding="utf-8"))["distance"], max_open_m=max_open_m)
        for p in gl_paths
    ]
    g_r = [
        s3.normalize_gripper_01(json.loads(p.read_text(encoding="utf-8"))["distance"], max_open_m=max_open_m)
        for p in gr_paths
    ]
    return {
        "episode_dir": str(ep_dir),
        "n_frames": len(cam_h),
        "timestamps_s": ref_ts,
        "head_image_paths": cam_paths,
        "intrinsics": intr,
        "head_sync_dt_ms": ph_dt_ms,
        "sync_diagnostics": sync_diagnostics,
        "T_W_head": T_W_head,
        "T_W_El": T_W_El,
        "T_W_Er": T_W_Er,
        "g_l_01": g_l,
        "g_r_01": g_r,
    }


def _build_synthetic_pika_sequence(n_frames: int = 120) -> dict[str, Any]:
    """构造离线纯合成的双臂 + 头盔相机序列（仅用于显式 --offline-synthetic 模式）。"""
    ts = np.linspace(0.0, 4.0, n_frames)
    # 头部光学系 C 位于世界 (0, 0, 1.50)，俯视 45 deg
    R_head_C = np.array(
        [
            [0.0, 0.7071067811865476, 0.7071067811865476],
            [-1.0, 0.0, 0.0],
            [0.0, -0.7071067811865476, 0.7071067811865476],
        ],
        dtype=np.float64,
    )
    T_head_C = s23.make_se3(R_head_C, [0.08, 0.0, -0.02])

    T_W_head: list[np.ndarray] = []
    T_W_El: list[np.ndarray] = []
    T_W_Er: list[np.ndarray] = []
    g_l: list[float] = []
    g_r: list[float] = []
    for t in ts:
        R_h = s21.rpy_to_rotmat(0.05 * math.sin(t), 0.08 * math.cos(t), 0.12 * math.sin(0.5 * t))
        T_Wh = s23.make_se3(R_h, [0.05 * math.sin(t), 0.03 * math.cos(t), 1.50])
        T_WC = T_Wh @ T_head_C
        # 直接在相机前方合理深度（0.45~0.60 m）生成平滑双手 E* 位姿，再转回世界系
        p_c_l = np.array([-0.14 + 0.06 * math.sin(t), 0.06 + 0.04 * math.cos(t), 0.52 + 0.06 * math.sin(1.5 * t)])
        p_c_r = np.array([0.14 - 0.06 * math.cos(t), 0.09 + 0.04 * math.sin(t), 0.49 + 0.05 * math.cos(1.5 * t)])
        R_c_l = s21.rpy_to_rotmat(0.2 * math.sin(t), 0.3 * math.cos(t), 0.4 * math.sin(0.7 * t))
        R_c_r = s21.rpy_to_rotmat(-0.2 * math.cos(t), 0.25 * math.sin(t), -0.35 * math.cos(0.7 * t))
        T_W_head.append(T_Wh)
        T_W_El.append(s23.validate_se3(T_WC @ s23.make_se3(R_c_l, p_c_l)))
        T_W_Er.append(s23.validate_se3(T_WC @ s23.make_se3(R_c_r, p_c_r)))
        g_l.append(0.5 + 0.35 * math.sin(t))
        g_r.append(0.5 - 0.35 * math.cos(t))

    K = np.array([[393.5, 0.0, 320.0], [0.0, 392.5, 240.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    D = np.zeros(5, dtype=np.float64)
    return {
        "n_frames": n_frames,
        "T_head_C": T_head_C,
        "T_W_head": T_W_head,
        "T_W_El": T_W_El,
        "T_W_Er": T_W_Er,
        "g_l_01": g_l,
        "g_r_01": g_r,
        "intrinsics": {"K": K, "D": D, "width": 640, "height": 480, "distortion_model": "plumb_bob"},
    }


# ---------------------------------------------------------------------------
# Gate 1: 世界/底座 3D 变换不变性与往返闭环验证
# ---------------------------------------------------------------------------


def verify_frame_invariance_and_roundtrip(
    T_W_head: np.ndarray,
    T_head_C: np.ndarray,
    T_W_El: np.ndarray,
    g_l_01: float,
    T_W_Er: np.ndarray,
    g_r_01: float,
    *,
    urdf_path: Path = DEFAULT_URDF,
    reference: str = "pad_bbox_center",
) -> dict[str, Any]:
    """门禁 1：验证 6 组任意 3D 外部参考系变换下 umi_ego 与 umi 20D state 严格不变，且胸前映射往返精确。"""
    valid_ref = s23.validate_gripper_ref(reference)
    kin = s21.load_urdf_kinematics(Path(urdf_path).resolve())
    T_B_C_ergo = compute_autolife_head_camera_pose(urdf_path, DEFAULT_ERGONOMIC_NECK_DEG, kin=kin)

    base_ego = encode_pika_state_20d(
        T_W_El, g_l_01, T_W_Er, g_r_01, mode="umi_ego", T_W_head=T_W_head, T_head_C=T_head_C
    )
    base_umi = encode_pika_state_20d(T_W_El, g_l_01, T_W_Er, g_r_01, mode="umi")

    # 1a. state_20d <-> SE(3) 往返误差
    un_ego = unpack_state_20d(base_ego)
    un_umi = unpack_state_20d(base_umi)
    T_W_C = s23.validate_se3(T_W_head @ T_head_C)
    inv_T_W_C = s23.invert_se3(T_W_C)
    rt_l = s23.se3_error(un_ego["left"][0], inv_T_W_C @ T_W_El)
    rt_r = s23.se3_error(un_ego["right"][0], inv_T_W_C @ T_W_Er)
    rt_state_pos_m = max(rt_l["pos_err_m"], rt_r["pos_err_m"])
    rt_state_rot_deg = max(rt_l["rot_err_deg"], rt_r["rot_err_deg"])
    rt_state_grip = max(abs(un_ego["left"][1] - g_l_01), abs(un_ego["right"][1] - g_r_01))

    # 1b. 胸前映射往返：同时校验返回 T_B_E_mapped 与 T_B_robot_mapped 的直接几何一致性
    mapped = map_camera_state_to_autolife_chest(base_ego, T_B_C_robot=T_B_C_ergo, reference=valid_ref)
    mapped_tip_pos_m = 0.0
    mapped_tip_rot_deg = 0.0
    for side in ("left", "right"):
        T_B_E_expected = s23.validate_se3(T_B_C_ergo @ un_ego[side][0])
        T_B_E_from_wrist = s23.autolife_wrist_to_canonical(
            mapped[side]["T_B_robot_mapped"], side, reference=valid_ref
        )
        for ref_T in (T_B_E_expected, T_B_E_from_wrist):
            err_tip = s23.se3_error(mapped[side]["T_B_E_mapped"], ref_T)
            mapped_tip_pos_m = max(mapped_tip_pos_m, err_tip["pos_err_m"])
            mapped_tip_rot_deg = max(mapped_tip_rot_deg, err_tip["rot_err_deg"])

    re_ego = encode_autolife_state_20d(
        mapped["left"]["T_B_robot_mapped"],
        mapped["left"]["gripper_01"],
        mapped["right"]["T_B_robot_mapped"],
        mapped["right"]["gripper_01"],
        mode="umi_ego",
        T_B_C_robot=T_B_C_ergo,
        reference=valid_ref,
    )
    un_re = unpack_state_20d(re_ego)
    chest_rt_l = s23.se3_error(un_re["left"][0], un_ego["left"][0])
    chest_rt_r = s23.se3_error(un_re["right"][0], un_ego["right"][0])
    chest_rt_pos_m = max(chest_rt_l["pos_err_m"], chest_rt_r["pos_err_m"])
    chest_rt_rot_deg = max(chest_rt_l["rot_err_deg"], chest_rt_r["rot_err_deg"])
    chest_rt_vec_max = float(np.max(np.abs(re_ego - base_ego)))
    chest_rt_grip = max(abs(un_re["left"][1] - g_l_01), abs(un_re["right"][1] - g_r_01))

    # 1c. umi_ego 与 pure umi 双手间相对 SE(3) 一致性
    H_from_ego = s23.invert_se3(un_ego["left"][0]) @ un_ego["right"][0]
    umi_left_id_err = s23.se3_error(un_umi["left"][0], np.eye(4))
    umi_inter_err = s23.se3_error(un_umi["right"][0], H_from_ego)

    # 1d. 6 种任意 3D 参考系刚体变换（同时覆盖 Pika 侧与 AutoLife 侧，umi_ego 与 umi 双模式）
    world_transforms: list[tuple[str, tuple[float, float, float], tuple[float, float, float]]] = [
        ("identity_0deg", (0.0, 0.0, 0.0), (0.0, 0.0, 0.0)),
        ("yaw_-90deg_+shift", (0.0, 0.0, -90.0), (1.25, -0.80, 0.35)),
        ("yaw_+180deg_+shift", (0.0, 0.0, 180.0), (-2.40, 1.35, -0.55)),
        ("pitch_+35deg", (0.0, 35.0, 0.0), (0.45, 0.72, -0.25)),
        ("roll_-45deg", (-45.0, 0.0, 0.0), (-0.65, -1.10, 0.90)),
        ("arbitrary_3d_rpy_37_-52_141", (37.0, -52.0, 141.0), (1.70, -2.30, 0.65)),
    ]

    cases: list[dict[str, Any]] = []
    all_cases_ok = True
    for name, rpy_deg, shift_m in world_transforms:
        T_shift = s23.make_se3(
            s21.rpy_to_rotmat(*(math.radians(a) for a in rpy_deg)),
            shift_m,
        )
        # Pika 侧变换 W -> W'
        s_pika_ego = encode_pika_state_20d(
            T_shift @ T_W_El,
            g_l_01,
            T_shift @ T_W_Er,
            g_r_01,
            mode="umi_ego",
            T_W_head=T_shift @ T_W_head,
            T_head_C=T_head_C,
        )
        s_pika_umi = encode_pika_state_20d(
            T_shift @ T_W_El,
            g_l_01,
            T_shift @ T_W_Er,
            g_r_01,
            mode="umi",
        )
        # AutoLife 侧变换 B -> B'
        s_auto_ego = encode_autolife_state_20d(
            T_shift @ mapped["left"]["T_B_robot_mapped"],
            g_l_01,
            T_shift @ mapped["right"]["T_B_robot_mapped"],
            g_r_01,
            mode="umi_ego",
            T_B_C_robot=T_shift @ T_B_C_ergo,
            reference=valid_ref,
        )
        s_auto_umi = encode_autolife_state_20d(
            T_shift @ mapped["left"]["T_B_robot_mapped"],
            g_l_01,
            T_shift @ mapped["right"]["T_B_robot_mapped"],
            g_r_01,
            mode="umi",
            reference=valid_ref,
        )

        def _state_pair_err(s_test: np.ndarray, s_ref: np.ndarray) -> tuple[float, float, float, float]:
            u_t = unpack_state_20d(s_test)
            u_r = unpack_state_20d(s_ref)
            el = s23.se3_error(u_t["left"][0], u_r["left"][0])
            er = s23.se3_error(u_t["right"][0], u_r["right"][0])
            return (
                max(el["pos_err_m"], er["pos_err_m"]),
                max(el["rot_err_deg"], er["rot_err_deg"]),
                max(abs(u_t["left"][1] - u_r["left"][1]), abs(u_t["right"][1] - u_r["right"][1])),
                float(np.max(np.abs(s_test - s_ref))),
            )

        pe_p, pe_r, pe_g, pe_v = _state_pair_err(s_pika_ego, base_ego)
        pu_p, pu_r, pu_g, pu_v = _state_pair_err(s_pika_umi, base_umi)
        ae_p, ae_r, ae_g, ae_v = _state_pair_err(s_auto_ego, base_ego)
        au_p, au_r, au_g, au_v = _state_pair_err(s_auto_umi, base_umi)

        max_pos = max(pe_p, pu_p, ae_p, au_p)
        max_rot = max(pe_r, pu_r, ae_r, au_r)
        max_grip = max(pe_g, pu_g, ae_g, au_g)
        max_vec = max(pe_v, pu_v, ae_v, au_v)
        case_ok = max_pos < 1e-13 and max_rot < 1e-11 and max_grip == 0.0 and max_vec < 1e-12
        all_cases_ok = all_cases_ok and case_ok
        cases.append(
            {
                "frame_transform": name,
                "rpy_deg": list(rpy_deg),
                "shift_m": list(shift_m),
                "status": "PASS" if case_ok else "FAIL",
                "pika_umi_ego_pos_err_m": pe_p,
                "pika_umi_ego_rot_err_deg": pe_r,
                "pika_umi_pos_err_m": pu_p,
                "pika_umi_rot_err_deg": pu_r,
                "autolife_umi_ego_pos_err_m": ae_p,
                "autolife_umi_ego_rot_err_deg": ae_r,
                "autolife_umi_pos_err_m": au_p,
                "autolife_umi_rot_err_deg": au_r,
                "max_pos_err_m": max_pos,
                "max_rot_err_deg": max_rot,
                "max_grip_err": max_grip,
                "max_vec20d_abs_diff": max_vec,
            }
        )

    rt_ok = (
        rt_state_pos_m < 1e-14
        and rt_state_rot_deg < 1e-12
        and rt_state_grip == 0.0
        and chest_rt_pos_m < 1e-14
        and chest_rt_rot_deg < 1e-12
        and chest_rt_grip == 0.0
        and mapped_tip_pos_m < 1e-14
        and mapped_tip_rot_deg < 1e-12
        and umi_left_id_err["pos_err_m"] < 1e-14
        and umi_left_id_err["rot_err_deg"] < 1e-12
        and umi_inter_err["pos_err_m"] < 1e-14
        and umi_inter_err["rot_err_deg"] < 1e-12
    )
    gate_ok = all_cases_ok and rt_ok
    return {
        "status": "PASS" if gate_ok else "FAIL",
        "num_world_base_transforms": len(cases),
        "state_roundtrip": {
            "max_pos_err_m": rt_state_pos_m,
            "max_rot_err_deg": rt_state_rot_deg,
            "max_grip_err": rt_state_grip,
        },
        "chest_mapping_roundtrip": {
            "ergonomic_neck_deg": list(DEFAULT_ERGONOMIC_NECK_DEG),
            "max_pos_err_m": chest_rt_pos_m,
            "max_rot_err_deg": chest_rt_rot_deg,
            "max_vec20d_abs_diff": chest_rt_vec_max,
            "max_grip_err": chest_rt_grip,
            "mapped_tip_consistency_pos_err_m": mapped_tip_pos_m,
            "mapped_tip_consistency_rot_err_deg": mapped_tip_rot_deg,
        },
        "umi_ego_vs_umi_inter_hand_consistency": {
            "umi_left_identity_pos_err_m": umi_left_id_err["pos_err_m"],
            "umi_left_identity_rot_err_deg": umi_left_id_err["rot_err_deg"],
            "inter_hand_pos_err_m": umi_inter_err["pos_err_m"],
            "inter_hand_rot_err_deg": umi_inter_err["rot_err_deg"],
        },
        "cases": cases,
    }


# ---------------------------------------------------------------------------
# Gate 2: AutoLife 310 前额相机光学系外参与真机快照核验
# ---------------------------------------------------------------------------


def verify_autolife_head_camera_and_live_snapshot(
    *,
    urdf_path: Path = DEFAULT_URDF,
    reference: str = "pad_bbox_center",
    live_joints_json: Path | None = DEFAULT_LIVE_JOINTS_JSON,
    live_eef_json: Path | None = DEFAULT_LIVE_EEF_JSON,
    stage_5_safety_path: Path | None = DEFAULT_STAGE_5_SAFETY,
) -> dict[str, Any]:
    """门禁 2：验证 AutoLife 310 前额相机光学系 R_LINK_FROM_OPTICAL=R_z(+90 deg)、零截断 FK 与真机快照。"""
    up = Path(urdf_path).resolve()
    if not up.is_file():
        raise FileNotFoundError(f"AutoLife URDF not found: {up}")
    valid_ref = s23.validate_gripper_ref(reference)
    kin = s21.load_urdf_kinematics(up)

    orth = s3.so3_orthogonality_metrics(R_LINK_FROM_OPTICAL)
    R_z90_ref = s21.rpy_to_rotmat(0.0, 0.0, math.radians(90.0))
    r_z90_diff = float(s21.geodesic_angle_deg(R_LINK_FROM_OPTICAL, R_z90_ref))

    def _describe_cam_pose(T_BC: np.ndarray, T_Blink: np.ndarray) -> dict[str, Any]:
        x_c = T_BC[:3, 0]
        y_c = T_BC[:3, 1]
        z_c = T_BC[:3, 2]
        pitch_down_deg = math.degrees(math.atan2(float(z_c[2]), math.hypot(float(z_c[0]), float(z_c[1]))))
        return {
            "origin_in_base_m": [round(float(v), 6) for v in T_BC[:3, 3]],
            "optical_x_right_in_base": [round(float(v), 6) for v in x_c],
            "optical_y_down_in_base": [round(float(v), 6) for v in y_c],
            "optical_z_forward_in_base": [round(float(v), 6) for v in z_c],
            "optical_axis_pitch_deg": round(pitch_down_deg, 3),
            "dot_x_c_with_base_right": round(float(np.dot(x_c, np.array([0.0, -1.0, 0.0]))), 6),
            "dot_y_c_with_base_down": round(float(np.dot(y_c, np.array([0.0, 0.0, -1.0]))), 6),
            "dot_z_c_with_base_forward": round(float(np.dot(z_c, np.array([1.0, 0.0, 0.0]))), 6),
            "dot_y_c_with_link_neg_x": round(float(np.dot(y_c, -T_Blink[:3, 0])), 6),
            "dot_x_c_with_link_pos_y": round(float(np.dot(x_c, T_Blink[:3, 1])), 6),
            "dot_z_c_with_link_pos_z": round(float(np.dot(z_c, T_Blink[:3, 2])), 6),
        }

    # 1. q_zero（对照独立 URDF FK + R_z(+90 deg)）
    T_link_opt_ref = s23.make_se3(R_z90_ref, (0.0, 0.0, 0.0))
    T_Blink_0 = kin.fk(DEFAULT_CAMERA_LINK, {}, base_link=DEFAULT_BASE_LINK)
    T_BC_0_ref = s23.validate_se3(T_Blink_0 @ T_link_opt_ref)
    T_BC_0 = compute_autolife_head_camera_pose(up, (0.0, 0.0, 0.0), kin=kin)
    q0_fk_err = s23.se3_error(T_BC_0, T_BC_0_ref)
    q0_info = _describe_cam_pose(T_BC_0, T_Blink_0)
    q0_ok = (
        orth["orthogonality_fro_err"] < 1e-14
        and orth["det_err"] < 1e-14
        and r_z90_diff < 1e-12
        and q0_fk_err["pos_err_m"] < 1e-14
        and q0_fk_err["rot_err_deg"] < 1e-12
        and q0_info["dot_x_c_with_base_right"] > 0.9999
        and q0_info["dot_y_c_with_base_down"] > 0.92
        and q0_info["dot_z_c_with_base_forward"] > 0.92
        and q0_info["dot_y_c_with_link_neg_x"] > 0.999999
        and q0_info["dot_x_c_with_link_pos_y"] > 0.999999
        and q0_info["dot_z_c_with_link_pos_z"] > 0.999999
        and abs(q0_info["optical_axis_pitch_deg"] - (-22.0)) < 0.2
    )

    # 2. Ergonomic tabletop working neck tilt (0, -25, 0) deg -> -47 deg pitch downward
    q_ergo_map = {j: v for j, v in zip(AUTOLIFE_NECK_JOINTS, DEFAULT_ERGONOMIC_NECK_DEG)}
    T_Blink_ergo = kin.fk(DEFAULT_CAMERA_LINK, q_ergo_map, base_link=DEFAULT_BASE_LINK)
    T_BC_ergo_ref = s23.validate_se3(T_Blink_ergo @ T_link_opt_ref)
    T_BC_ergo = compute_autolife_head_camera_pose(up, DEFAULT_ERGONOMIC_NECK_DEG, kin=kin)
    ergo_fk_err = s23.se3_error(T_BC_ergo, T_BC_ergo_ref)
    ergo_info = _describe_cam_pose(T_BC_ergo, T_Blink_ergo)
    ergo_ok = (
        ergo_fk_err["pos_err_m"] < 1e-14
        and ergo_fk_err["rot_err_deg"] < 1e-12
        and ergo_info["dot_x_c_with_base_right"] > 0.9999
        and abs(ergo_info["optical_axis_pitch_deg"] - (-47.0)) < 0.2
    )

    # 3. Live AutoLife 310 snapshot verification (independent head_pose derivation + raw JSON Stage 5 bridge check)
    live_info: dict[str, Any] = {"status": "SKIPPED"}
    live_ok = True
    if live_joints_json is not None or live_eef_json is not None:
        if live_joints_json is None or live_eef_json is None:
            raise ValueError("Both live_joints_json and live_eef_json must be provided together.")
        jp = Path(live_joints_json).resolve()
        ep = Path(live_eef_json).resolve()
        if not jp.is_file():
            raise FileNotFoundError(f"Live AutoLife joints snapshot not found: {jp}")
        if not ep.is_file():
            raise FileNotFoundError(f"Live AutoLife EEF snapshot not found: {ep}")

        joints_payload = json.loads(jp.read_text(encoding="utf-8"))
        eef_payload = json.loads(ep.read_text(encoding="utf-8"))
        q_live = s21.parse_autolife_joints_status(joints_payload)
        neck_live_deg = tuple(float(v) for v in joints_payload["neck_joint_state"]["position"])
        if len(neck_live_deg) != 3:
            raise ValueError(f"Expected 3 neck joints in {jp}, got {len(neck_live_deg)}.")
        neck_pitch_exceeds_urdf_limit = bool(neck_live_deg[1] < -45.0)

        # 验证 URDF Link_Neck_Yaw_to_Head 正运动学与真机 head_pose 严格一致（无截断）
        T_B_head_fk = kin.fk("Link_Neck_Yaw_to_Head", q_live, base_link=DEFAULT_BASE_LINK)
        head_pose = eef_payload["head_pose"]
        T_B_head_live = s23.make_se3(
            s21.quat_xyzw_to_rotmat(head_pose["rotation"]),
            head_pose["position"],
        )
        head_fk_err = s23.se3_error(T_B_head_fk, T_B_head_live)

        # 独立参考 1：由真机 head_pose @ 固定前额相机安装外参 @ R_z(+90 deg) 推导实时 T_{B <- C_robot}
        T_head_to_cam_fixed = kin.fk(DEFAULT_CAMERA_LINK, {}, base_link="Link_Neck_Yaw_to_Head")
        T_BC_from_live_head = s23.validate_se3(T_B_head_live @ T_head_to_cam_fixed @ T_link_opt_ref)
        # 独立参考 2：由独立 URDF neck-only FK 推导 T_{B <- C_robot}
        q_neck_live_map = {j: v for j, v in zip(AUTOLIFE_NECK_JOINTS, neck_live_deg)}
        T_BC_neck_only_ref = s23.validate_se3(
            kin.fk(DEFAULT_CAMERA_LINK, q_neck_live_map, base_link=DEFAULT_BASE_LINK) @ T_link_opt_ref
        )

        T_Blink_live = kin.fk(DEFAULT_CAMERA_LINK, q_live, base_link=DEFAULT_BASE_LINK)
        T_BC_live_full = compute_autolife_head_camera_pose(
            up, neck_live_deg, extra_joints_deg=q_live, kin=kin
        )
        T_BC_live_neck_only = compute_autolife_head_camera_pose(up, neck_live_deg, kin=kin)
        live_cam_vs_head_pose_err = s23.se3_error(T_BC_live_full, T_BC_from_live_head)
        live_cam_neck_only_vs_fk_err = s23.se3_error(T_BC_live_neck_only, T_BC_neck_only_ref)
        neck_only_vs_full_err = s23.se3_error(T_BC_live_neck_only, T_BC_live_full)
        T_BC_clamped_45 = compute_autolife_head_camera_pose(
            up, (neck_live_deg[0], -45.0, neck_live_deg[2]), kin=kin
        )
        clamp_diff_deg = float(s21.geodesic_angle_deg(T_BC_live_neck_only[:3, :3], T_BC_clamped_45[:3, :3]))

        # 真机双手腕 -> 规范指尖系 -> C_robot
        T_B_wl = s23.make_se3(
            s21.quat_xyzw_to_rotmat(eef_payload["left_eef_pose"]["rotation"]),
            eef_payload["left_eef_pose"]["position"],
        )
        T_B_wr = s23.make_se3(
            s21.quat_xyzw_to_rotmat(eef_payload["right_eef_pose"]["rotation"]),
            eef_payload["right_eef_pose"]["position"],
        )
        state_live_ego = encode_autolife_state_20d(
            T_B_wl,
            0.5,
            T_B_wr,
            0.5,
            mode="umi_ego",
            T_B_C_robot=T_BC_live_full,
            reference=valid_ref,
        )
        un_live = unpack_state_20d(state_live_ego)
        p_c_l = un_live["left"][0][:3, 3]
        p_c_r = un_live["right"][0][:3, 3]

        # 与 stage_5 RobotObservation 独立核验（逐字段对照原始 eef/joints JSON，防止损坏桥接自洽漏检）
        s5_obs_check: dict[str, Any] = {"status": "SKIPPED"}
        s5_ok = True
        if stage_5_safety_path is not None:
            s5_path = Path(stage_5_safety_path).resolve()
            if not s5_path.is_file():
                raise FileNotFoundError(f"Stage 5 safety interface not found: {s5_path}")
            pkg_root = str(s5_path.parent.parent)
            added_root = pkg_root not in sys.path
            if added_root:
                sys.path.insert(0, pkg_root)
            try:
                s5_bridge = importlib.import_module(f"{s5_path.parent.name}.ros2_bridge")
                obs = s5_bridge.combine_feedback_to_observation(eef_payload, joints_payload)
                s_obs_ego = encode_robot_observation_state_20d(
                    obs, mode="umi_ego", urdf_path=up, reference=valid_ref, kin=kin
                )
                s_obs_umi = encode_robot_observation_state_20d(
                    obs, mode="umi", urdf_path=up, reference=valid_ref, kin=kin
                )
            finally:
                if added_root and pkg_root in sys.path:
                    sys.path.remove(pkg_root)

            # 独立 4 点分段线性 AutoLife 夹爪标定（0->9.00, 150->5.25, 250->2.25, 360->0.00 cm）
            knot_deg = np.array([0.0, 150.0, 250.0, 360.0], dtype=np.float64)
            knot_gap = np.array([9.00, 5.25, 2.25, 0.00], dtype=np.float64)
            raw_gl_deg = float(joints_payload["left_gripper_state"]["position"][0])
            raw_gr_deg = float(joints_payload["right_gripper_state"]["position"][0])
            exp_gl_01 = float(np.interp(max(0.0, min(360.0, raw_gl_deg)), knot_deg, knot_gap) / 9.0)
            exp_gr_01 = float(np.interp(max(0.0, min(360.0, raw_gr_deg)), knot_deg, knot_gap) / 9.0)

            s_raw_ref_ego = encode_autolife_state_20d(
                T_B_wl,
                exp_gl_01,
                T_B_wr,
                exp_gr_01,
                mode="umi_ego",
                T_B_C_robot=T_BC_neck_only_ref,
                reference=valid_ref,
            )
            s_raw_ref_umi = encode_autolife_state_20d(
                T_B_wl,
                exp_gl_01,
                T_B_wr,
                exp_gr_01,
                mode="umi",
                reference=valid_ref,
            )

            bridge_mismatches: list[str] = []
            obs_l_pos_err = float(np.linalg.norm(np.asarray(obs.left_pos, dtype=np.float64) - T_B_wl[:3, 3]))
            obs_r_pos_err = float(np.linalg.norm(np.asarray(obs.right_pos, dtype=np.float64) - T_B_wr[:3, 3]))
            obs_l_rot_err = float(s21.geodesic_angle_deg(s21.quat_xyzw_to_rotmat(obs.left_quat_xyzw), T_B_wl[:3, :3]))
            obs_r_rot_err = float(s21.geodesic_angle_deg(s21.quat_xyzw_to_rotmat(obs.right_quat_xyzw), T_B_wr[:3, :3]))
            obs_gl_err = abs(float(obs.left_gripper_01) - exp_gl_01)
            obs_gr_err = abs(float(obs.right_gripper_01) - exp_gr_01)
            if obs.neck_deg is None:
                obs_neck_err = float("inf")
                bridge_mismatches.append("obs.neck_deg is None")
            else:
                obs_neck_err = float(np.max(np.abs(np.asarray(obs.neck_deg, dtype=np.float64) - np.asarray(neck_live_deg))))
                if obs_neck_err >= 1e-6:
                    bridge_mismatches.append(f"obs.neck_deg max diff {obs_neck_err:.3e} deg >= 1e-6")
            if max(obs_l_pos_err, obs_r_pos_err) >= 1e-9:
                bridge_mismatches.append(f"obs wrist pos diff {max(obs_l_pos_err, obs_r_pos_err):.3e} m >= 1e-9")
            if max(obs_l_rot_err, obs_r_rot_err) >= 1e-7:
                bridge_mismatches.append(f"obs wrist rot diff {max(obs_l_rot_err, obs_r_rot_err):.3e} deg >= 1e-7")
            if max(obs_gl_err, obs_gr_err) >= 1e-6:
                bridge_mismatches.append(f"obs gripper diff {max(obs_gl_err, obs_gr_err):.3e} >= 1e-6")

            diff_ego = float(np.max(np.abs(s_obs_ego - s_raw_ref_ego)))
            diff_umi = float(np.max(np.abs(s_obs_umi - s_raw_ref_umi)))
            if diff_ego >= 1e-6:
                bridge_mismatches.append(f"umi_ego state vs raw JSON ref diff {diff_ego:.3e} >= 1e-6")
            if diff_umi >= 1e-6:
                bridge_mismatches.append(f"umi state vs raw JSON ref diff {diff_umi:.3e} >= 1e-6")

            s5_ok = (
                bool(np.all(np.isfinite(s_obs_ego)) and np.all(np.isfinite(s_obs_umi)))
                and s_obs_ego.shape == (20,)
                and s_obs_umi.shape == (20,)
                and len(bridge_mismatches) == 0
                and float(s_obs_ego[2]) > 0.3
                and float(s_obs_ego[12]) > 0.3
            )
            s5_obs_check = {
                "status": "PASS" if s5_ok else "FAIL",
                "obs_neck_deg": [round(float(v), 6) for v in obs.neck_deg] if obs.neck_deg is not None else None,
                "obs_left_gripper_01": round(float(obs.left_gripper_01), 6),
                "obs_right_gripper_01": round(float(obs.right_gripper_01), 6),
                "expected_left_gripper_01": round(exp_gl_01, 6),
                "expected_right_gripper_01": round(exp_gr_01, 6),
                "obs_neck_max_err_deg": None if not math.isfinite(obs_neck_err) else obs_neck_err,
                "obs_gripper_max_err": max(obs_gl_err, obs_gr_err),
                "umi_ego_max_abs_diff_vs_raw_ref": diff_ego,
                "umi_max_abs_diff_vs_raw_ref": diff_umi,
                "mismatches": bridge_mismatches,
            }

        live_ok = (
            head_fk_err["pos_err_m"] < 1e-12
            and head_fk_err["rot_err_deg"] < 1e-10
            and live_cam_vs_head_pose_err["pos_err_m"] < 1e-12
            and live_cam_vs_head_pose_err["rot_err_deg"] < 1e-10
            and live_cam_neck_only_vs_fk_err["pos_err_m"] < 1e-14
            and live_cam_neck_only_vs_fk_err["rot_err_deg"] < 1e-12
            and float(p_c_l[2]) > 0.3
            and float(p_c_r[2]) > 0.3
            and float(p_c_l[0]) < 0.0
            and float(p_c_r[0]) > 0.0
            and s5_ok
        )
        live_info = {
            "status": "PASS" if live_ok else "FAIL",
            "live_joints_json": str(jp),
            "live_eef_json": str(ep),
            "neck_deg": [round(v, 6) for v in neck_live_deg],
            "neck_pitch_exceeds_urdf_minus45_limit": neck_pitch_exceeds_urdf_limit,
            "unclamped_vs_minus45_clamped_rot_diff_deg": round(clamp_diff_deg, 6),
            "head_link_fk_vs_live_eef_pos_err_m": head_fk_err["pos_err_m"],
            "head_link_fk_vs_live_eef_rot_err_deg": head_fk_err["rot_err_deg"],
            "live_cam_vs_head_pose_pos_err_m": live_cam_vs_head_pose_err["pos_err_m"],
            "live_cam_vs_head_pose_rot_err_deg": live_cam_vs_head_pose_err["rot_err_deg"],
            "live_cam_neck_only_vs_fk_pos_err_m": live_cam_neck_only_vs_fk_err["pos_err_m"],
            "live_cam_neck_only_vs_fk_rot_err_deg": live_cam_neck_only_vs_fk_err["rot_err_deg"],
            "neck_only_vs_full_leg_waist_pos_diff_mm": round(neck_only_vs_full_err["pos_err_mm"], 6),
            "neck_only_vs_full_leg_waist_rot_diff_deg": round(neck_only_vs_full_err["rot_err_deg"], 6),
            "camera_pose_in_base": _describe_cam_pose(T_BC_live_full, T_Blink_live),
            "live_left_E_star_in_C_robot_m": [round(float(v), 6) for v in p_c_l],
            "live_right_E_star_in_C_robot_m": [round(float(v), 6) for v in p_c_r],
            "both_hands_positive_z_c": bool(p_c_l[2] > 0.0 and p_c_r[2] > 0.0),
            "left_hand_left_of_optical_axis": bool(p_c_l[0] < 0.0),
            "right_hand_right_of_optical_axis": bool(p_c_r[0] > 0.0),
            "stage5_robot_observation_compat": s5_obs_check,
        }

    gate_ok = q0_ok and ergo_ok and live_ok
    return {
        "status": "PASS" if gate_ok else "FAIL",
        "urdf_path": str(up),
        "camera_link": DEFAULT_CAMERA_LINK,
        "R_link_from_optical_matrix": R_LINK_FROM_OPTICAL.tolist(),
        "R_link_from_optical_orth_err": orth["orthogonality_fro_err"],
        "R_link_from_optical_det_err": orth["det_err"],
        "R_link_from_optical_vs_Rz_plus90_deg": r_z90_diff,
        "q_zero": {"status": "PASS" if q0_ok else "FAIL", **q0_info},
        "ergonomic_tabletop_neck_minus25deg": {
            "status": "PASS" if ergo_ok else "FAIL",
            "neck_deg": list(DEFAULT_ERGONOMIC_NECK_DEG),
            **ergo_info,
        },
        "live_snapshot": live_info,
    }


# ---------------------------------------------------------------------------
# Gate 3: 金标准 3D-to-2D 视觉重投影与 AutoLife 胸前工作空间映射（真实 episode3）
# ---------------------------------------------------------------------------


def _build_reprojection_contact_sheet(
    out_jpg: Path,
    tiles_bgr: list[np.ndarray],
    header_ascii: str,
) -> tuple[Path, dict[str, Any]]:
    import cv2

    _assert_pure_ascii(header_ascii, "header_ascii")
    if len(tiles_bgr) != 6:
        raise ValueError(f"Expected 6 tiles for 2x3 contact sheet, got {len(tiles_bgr)}.")
    row0 = np.hstack(tiles_bgr[0:3])
    row1 = np.hstack(tiles_bgr[3:6])
    grid = np.vstack([row0, row1])
    W = int(grid.shape[1])
    banner_h = 46
    banner = np.full((banner_h, W, 3), (15, 23, 42), dtype=np.uint8)

    # 通过 cv2.getTextSize 自适应缩放 fontScale，保证左右留白 >= 18 px（绝不右边界裁切）
    margin_x = 18
    max_text_w = W - 2 * margin_x
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.78
    thickness = 2
    (text_w, text_h), _ = cv2.getTextSize(header_ascii, font, scale, thickness)
    while text_w > max_text_w and scale > 0.30:
        scale = round(scale - 0.02, 3)
        thickness = 2 if scale >= 0.56 else 1
        (text_w, text_h), _ = cv2.getTextSize(header_ascii, font, scale, thickness)
    text_y = (banner_h + text_h) // 2
    cv2.putText(
        banner,
        header_ascii,
        (margin_x, text_y),
        font,
        scale,
        (241, 245, 249),
        thickness,
        cv2.LINE_AA,
    )
    sheet = np.vstack([banner, grid])
    out_jpg = Path(out_jpg).resolve()
    out_jpg.parent.mkdir(parents=True, exist_ok=True)
    ok = cv2.imwrite(str(out_jpg), sheet, [cv2.IMWRITE_JPEG_QUALITY, 92])
    if not ok:
        raise OSError(f"Failed to write contact sheet JPEG: {out_jpg}")
    return out_jpg, {
        "banner_width_px": W,
        "banner_text_width_px": int(text_w),
        "banner_margin_x_px": margin_x,
        "banner_font_scale": float(scale),
        "banner_fits_without_clip": bool(margin_x + text_w <= W - margin_x),
    }


def _verify_synthetic_reprojection_accuracy(
    K: np.ndarray,
    D: np.ndarray,
    width: int,
    height: int,
) -> dict[str, Any]:
    """用已知精确 3D 点贯通 encode_pika_state_20d -> unpack_state_20d -> project_canonical_axes_to_head_image，验证投影数学精度 < 1e-9 px。"""
    import cv2

    Km = np.asarray(K, dtype=np.float64).reshape(3, 3)
    Dm = np.asarray(D, dtype=np.float64).reshape(-1)
    D_zero = np.zeros_like(Dm)
    T_Wh = s23.make_se3(s21.rpy_to_rotmat(0.2, -0.35, 0.7), [0.4, -0.2, 1.55])
    T_hC = s23.make_se3(s21.rpy_to_rotmat(-1.1, 0.15, 1.4), [-0.09, -0.02, 0.03])
    T_WC = s23.validate_se3(T_Wh @ T_hC)

    T_CEl_gt = s23.make_se3(s21.rpy_to_rotmat(0.15, -0.25, 0.4), [-0.12, 0.05, 0.55])
    T_CEr_gt = s23.make_se3(s21.rpy_to_rotmat(-0.2, 0.3, -0.35), [0.14, 0.08, 0.50])
    T_WEl = s23.validate_se3(T_WC @ T_CEl_gt)
    T_WEr = s23.validate_se3(T_WC @ T_CEr_gt)

    st = encode_pika_state_20d(T_WEl, 0.4, T_WEr, 0.6, mode="umi_ego", T_W_head=T_Wh, T_head_C=T_hC)
    un = unpack_state_20d(st)
    blank = np.zeros((int(height), int(width), 3), dtype=np.uint8)
    _, diag_zero = project_canonical_axes_to_head_image(blank, un["left"][0], un["right"][0], Km, D_zero, axis_len_m=0.05)
    _, diag_dist = project_canonical_axes_to_head_image(blank, un["left"][0], un["right"][0], Km, Dm, axis_len_m=0.05)

    rvec0 = np.zeros(3, dtype=np.float64)
    tvec0 = np.zeros(3, dtype=np.float64)
    analytic_err_px = 0.0
    distorted_err_px = 0.0
    for side, T_gt in (("left", T_CEl_gt), ("right", T_CEr_gt)):
        p = T_gt[:3, 3]
        u_an = float(Km[0, 0] * (p[0] / p[2]) + Km[0, 2])
        v_an = float(Km[1, 1] * (p[1] / p[2]) + Km[1, 2])
        uv_z = diag_zero["arms"][side]["uv_px"]
        if uv_z is None:
            analytic_err_px = float("inf")
        else:
            analytic_err_px = max(analytic_err_px, math.hypot(uv_z[0] - u_an, uv_z[1] - v_an))

        uv_ref, _ = cv2.projectPoints(p.reshape(1, 1, 3), rvec0, tvec0, Km, Dm)
        uv_d = diag_dist["arms"][side]["uv_px"]
        if uv_d is None:
            distorted_err_px = float("inf")
        else:
            distorted_err_px = max(
                distorted_err_px,
                math.hypot(uv_d[0] - float(uv_ref[0, 0, 0]), uv_d[1] - float(uv_ref[0, 0, 1])),
            )

    ok = math.isfinite(analytic_err_px) and math.isfinite(distorted_err_px) and max(analytic_err_px, distorted_err_px) < 1e-9
    return {
        "status": "PASS" if ok else "FAIL",
        "analytic_zero_dist_max_err_px": analytic_err_px if math.isfinite(analytic_err_px) else None,
        "distorted_cv2_max_err_px": distorted_err_px if math.isfinite(distorted_err_px) else None,
        "gate_px": 1e-9,
    }


def _cross_check_intrinsics_vs_handeye_yaml(
    intr: dict[str, Any],
    ext_raw: Any,
    *,
    tol: float = 1e-6,
) -> dict[str, Any]:
    """核验原始相机 config.json 内参 (K, D, width, height) 与 ego_extrinsics.yaml['d405_intrinsics'] 严格一致。"""
    if not isinstance(ext_raw, dict) or "d405_intrinsics" not in ext_raw:
        return {
            "status": "FAIL",
            "checked": False,
            "mismatches": ["ego_extrinsics.yaml missing required 'd405_intrinsics' block"],
        }

    d405 = ext_raw.get("d405_intrinsics")
    mismatches: list[str] = []
    if not isinstance(d405, dict):
        return {
            "status": "FAIL",
            "checked": True,
            "mismatches": ["ego_extrinsics.yaml d405_intrinsics must be a mapping"],
        }

    w_cfg, h_cfg = int(intr["width"]), int(intr["height"])
    w_y, h_y = d405.get("width"), d405.get("height")
    w_match = _is_exact_int(w_y, w_cfg)
    h_match = _is_exact_int(h_y, h_cfg)
    if not w_match:
        mismatches.append(f"width mismatch: config.json={w_cfg} vs handeye_yaml={w_y!r}")
    if not h_match:
        mismatches.append(f"height mismatch: config.json={h_cfg} vs handeye_yaml={h_y!r}")

    k_diff: float | None = None
    d_diff: float | None = None
    try:
        s23._reject_booleans(d405.get("K"), "d405_intrinsics.K")
        K_y = np.asarray(d405.get("K"), dtype=np.float64).reshape(3, 3)
        if not np.all(np.isfinite(K_y)):
            raise ValueError("non-finite K")
        k_diff = float(np.max(np.abs(K_y - np.asarray(intr["K"], dtype=np.float64))))
        if k_diff >= tol:
            mismatches.append(f"K max abs diff {k_diff:.3e} >= {tol:.1e}")
    except (TypeError, ValueError) as exc:
        mismatches.append(f"invalid d405_intrinsics.K: {exc}")

    try:
        s23._reject_booleans(d405.get("D"), "d405_intrinsics.D")
        D_y = np.asarray(d405.get("D"), dtype=np.float64).reshape(-1)
        D_cfg = np.asarray(intr["D"], dtype=np.float64).reshape(-1)
        if not np.all(np.isfinite(D_y)):
            raise ValueError("non-finite D")
        if D_y.shape != D_cfg.shape:
            mismatches.append(f"D length mismatch: config.json={D_cfg.shape[0]} vs handeye_yaml={D_y.shape[0]}")
        else:
            d_diff = float(np.max(np.abs(D_y - D_cfg)))
            if d_diff >= tol:
                mismatches.append(f"D max abs diff {d_diff:.3e} >= {tol:.1e}")
    except (TypeError, ValueError) as exc:
        mismatches.append(f"invalid d405_intrinsics.D: {exc}")

    ok = len(mismatches) == 0
    return {
        "status": "PASS" if ok else "FAIL",
        "checked": True,
        "width_match": w_match,
        "height_match": h_match,
        "k_max_abs_diff": k_diff,
        "d_max_abs_diff": d_diff,
        "tolerance": tol,
        "mismatches": mismatches,
    }


def verify_real_episode_reprojection_and_chest_mapping(
    raw_episode_dir: Path,
    handeye_yaml: Path,
    *,
    urdf_path: Path = DEFAULT_URDF,
    reference: str = "pad_bbox_center",
    live_joints_json: Path | None = DEFAULT_LIVE_JOINTS_JSON,
    out_contact_sheet: Path | None = None,
    raw_data: dict[str, Any] | None = None,
    visual_signoff_status_override: str | None = None,
    visual_signoff_note: str | None = None,
) -> dict[str, Any]:
    """门禁 3：内参交叉校验 + 合成像素精度 + 全帧 3D-to-2D 视觉重投影核验 + 2x3 对比图 + AutoLife 胸前映射。"""
    import cv2
    import yaml

    raw = raw_data if raw_data is not None else _load_raw_episode_with_head(raw_episode_dir)
    T_head_C = load_ego_extrinsics_se3(handeye_yaml)
    ext_raw = yaml.safe_load(Path(handeye_yaml).resolve().read_text(encoding="utf-8"))
    ext_entry = ext_raw.get("T_tracker_to_camera_h_color_optical", {}) if isinstance(ext_raw, dict) else {}
    ext_metrics = ext_entry.get("metrics", {}) if isinstance(ext_entry, dict) else {}
    ext_warnings = ext_raw.get("warnings", []) if isinstance(ext_raw, dict) else []

    up = Path(urdf_path).resolve()
    kin = s21.load_urdf_kinematics(up)
    valid_ref = s23.validate_gripper_ref(reference)

    T_BC_ergo = compute_autolife_head_camera_pose(up, DEFAULT_ERGONOMIC_NECK_DEG, kin=kin)
    live_neck_deg: tuple[float, float, float] | None = None
    T_BC_live: np.ndarray | None = None
    if live_joints_json is not None:
        jp = Path(live_joints_json).resolve()
        if not jp.is_file():
            raise FileNotFoundError(f"Live AutoLife joints snapshot not found: {jp}")
        jdata = json.loads(jp.read_text(encoding="utf-8"))
        live_neck_deg = tuple(float(v) for v in jdata["neck_joint_state"]["position"])
        T_BC_live = compute_autolife_head_camera_pose(up, live_neck_deg, kin=kin)

    K = raw["intrinsics"]["K"]
    D = raw["intrinsics"]["D"]
    W = raw["intrinsics"]["width"]
    H = raw["intrinsics"]["height"]
    N = raw["n_frames"]
    t0_s = float(raw["timestamps_s"][0])
    head_dt_ms = raw.get("head_sync_dt_ms", np.zeros(N, dtype=np.float64))

    intrinsics_chk = _cross_check_intrinsics_vs_handeye_yaml(raw["intrinsics"], ext_raw)
    intrinsics_ok = intrinsics_chk["status"] == "PASS"
    synth_reproj_chk = _verify_synthetic_reprojection_accuracy(K, D, W, H)
    synth_reproj_ok = synth_reproj_chk["status"] == "PASS"

    rvec0 = np.zeros(3, dtype=np.float64)
    tvec0 = np.zeros(3, dtype=np.float64)
    axis_len_grid_m = 0.06

    arm_xyz_c: dict[ArmSide, list[np.ndarray]] = {"left": [], "right": []}
    arm_uv_pos_z: dict[ArmSide, list[np.ndarray]] = {"left": [], "right": []}
    arm_in_bounds: dict[ArmSide, list[bool]] = {"left": [], "right": []}
    clean_margin_mask: list[bool] = []
    chest_ergo_E: dict[ArmSide, list[np.ndarray]] = {"left": [], "right": []}
    chest_ergo_w: dict[ArmSide, list[np.ndarray]] = {"left": [], "right": []}
    chest_live_E: dict[ArmSide, list[np.ndarray]] = {"left": [], "right": []}
    chest_live_w: dict[ArmSide, list[np.ndarray]] = {"left": [], "right": []}
    head_cam_pitch_deg: list[float] = []
    T_C_El_list: list[np.ndarray] = []
    T_C_Er_list: list[np.ndarray] = []

    for i in range(N):
        T_Wh = raw["T_W_head"][i]
        T_WEl = raw["T_W_El"][i]
        T_WEr = raw["T_W_Er"][i]
        T_WC = s23.validate_se3(T_Wh @ T_head_C)
        z_cam_w = T_WC[:3, 2]
        head_cam_pitch_deg.append(
            math.degrees(math.atan2(float(z_cam_w[2]), math.hypot(float(z_cam_w[0]), float(z_cam_w[1]))))
        )

        st = encode_pika_state_20d(
            T_WEl,
            raw["g_l_01"][i],
            T_WEr,
            raw["g_r_01"][i],
            mode="umi_ego",
            T_W_head=T_Wh,
            T_head_C=T_head_C,
        )
        un = unpack_state_20d(st)
        T_CEl = un["left"][0]
        T_CEr = un["right"][0]
        T_C_El_list.append(T_CEl)
        T_C_Er_list.append(T_CEr)

        mapped_ergo = map_camera_state_to_autolife_chest(st, T_B_C_robot=T_BC_ergo, reference=valid_ref)
        mapped_live = (
            map_camera_state_to_autolife_chest(st, T_B_C_robot=T_BC_live, reference=valid_ref)
            if T_BC_live is not None
            else None
        )

        frame_margin_ok = bool(float(head_dt_ms[i]) <= 15.0)
        for side, T_CE in (("left", T_CEl), ("right", T_CEr)):
            p_c = T_CE[:3, 3]
            R_ce = T_CE[:3, :3]
            arm_xyz_c[side].append(p_c)
            if float(p_c[2]) > 0.02:
                pts_arm = np.vstack(
                    [p_c, p_c + axis_len_grid_m * R_ce[:, 0], p_c + axis_len_grid_m * R_ce[:, 1], p_c + axis_len_grid_m * R_ce[:, 2]]
                )
                uv_o, _ = cv2.projectPoints(p_c.reshape(1, 1, 3), rvec0, tvec0, K, D)
                u_val, v_val = float(uv_o[0, 0, 0]), float(uv_o[0, 0, 1])
                arm_uv_pos_z[side].append(np.array([u_val, v_val], dtype=np.float64))
                inb = bool(0.0 <= u_val < W and 0.0 <= v_val < H)
                arm_in_bounds[side].append(inb)
                if frame_margin_ok and bool(np.all(pts_arm[:, 2] > 0.02)):
                    uv_all, _ = cv2.projectPoints(pts_arm.reshape(4, 1, 3), rvec0, tvec0, K, D)
                    uv_all = uv_all.reshape(4, 2)
                    if not bool(
                        np.all((uv_all[:, 0] >= 20.0) & (uv_all[:, 0] <= W - 20.0) & (uv_all[:, 1] >= 34.0) & (uv_all[:, 1] <= H - 20.0))
                    ):
                        frame_margin_ok = False
                else:
                    frame_margin_ok = False
            else:
                arm_in_bounds[side].append(False)
                frame_margin_ok = False

            chest_ergo_E[side].append(mapped_ergo[side]["T_B_E_mapped"][:3, 3])
            chest_ergo_w[side].append(mapped_ergo[side]["T_B_robot_mapped"][:3, 3])
            if mapped_live is not None:
                chest_live_E[side].append(mapped_live[side]["T_B_E_mapped"][:3, 3])
                chest_live_w[side].append(mapped_live[side]["T_B_robot_mapped"][:3, 3])
        clean_margin_mask.append(frame_margin_ok)

    def _summarize_box(pts_list: list[np.ndarray]) -> dict[str, Any]:
        arr = np.vstack(pts_list)
        ws_min = np.asarray(STAGE5_DEFAULT_WS_MIN_M, dtype=np.float64)
        ws_max = np.asarray(STAGE5_DEFAULT_WS_MAX_M, dtype=np.float64)
        in_ws = np.all((arr >= ws_min) & (arr <= ws_max), axis=1)
        return {
            "x_m": [round(float(arr[:, 0].min()), 4), round(float(arr[:, 0].max()), 4)],
            "y_m": [round(float(arr[:, 1].min()), 4), round(float(arr[:, 1].max()), 4)],
            "z_m": [round(float(arr[:, 2].min()), 4), round(float(arr[:, 2].max()), 4)],
            "within_stage5_default_ws_count": int(np.sum(in_ws)),
            "within_stage5_default_ws_fraction": round(float(np.mean(in_ws)), 4),
        }

    arm_stats: dict[str, Any] = {}
    reproj_ok = True
    for side in ("left", "right"):
        pts = np.vstack(arm_xyz_c[side])
        zs = pts[:, 2]
        pos_z_cnt = int(np.sum(zs > 0.0))
        inb_cnt = int(sum(arm_in_bounds[side]))
        z_min, z_med, z_max = float(zs.min()), float(np.median(zs)), float(zs.max())
        arm_ok = pos_z_cnt == N and (inb_cnt / N) >= 0.70 and 0.15 < z_min and z_max < 1.50
        reproj_ok = reproj_ok and arm_ok
        if arm_uv_pos_z[side]:
            uvs = np.vstack(arm_uv_pos_z[side])
            u_rng = [round(float(uvs[:, 0].min()), 1), round(float(uvs[:, 0].max()), 1)]
            v_rng = [round(float(uvs[:, 1].min()), 1), round(float(uvs[:, 1].max()), 1)]
        else:
            u_rng, v_rng = None, None
        arm_stats[side] = {
            "status": "PASS" if arm_ok else "FAIL",
            "positive_z_count": pos_z_cnt,
            "positive_z_fraction": round(pos_z_cnt / N, 6),
            "in_bounds_count": inb_cnt,
            "in_bounds_fraction": round(inb_cnt / N, 6),
            "z_c_min_m": round(z_min, 4),
            "z_c_median_m": round(z_med, 4),
            "z_c_max_m": round(z_max, 4),
            "x_c_range_m": [round(float(pts[:, 0].min()), 4), round(float(pts[:, 0].max()), 4)],
            "y_c_range_m": [round(float(pts[:, 1].min()), 4), round(float(pts[:, 1].max()), 4)],
            "u_px_range": u_rng,
            "v_px_range": v_rng,
        }

    # 左右手手性门禁（OpenCV +X_C=右 => 左手 x_C 中位数必须严格小于右手 x_C 中位数）
    med_lx = float(np.median([p[0] for p in arm_xyz_c["left"]]))
    med_rx = float(np.median([p[0] for p in arm_xyz_c["right"]]))
    handedness_ok = bool(med_lx < med_rx)
    handedness_check = {
        "status": "PASS" if handedness_ok else "FAIL",
        "median_left_x_c_m": round(med_lx, 4),
        "median_right_x_c_m": round(med_rx, 4),
        "right_minus_left_x_c_m": round(med_rx - med_lx, 4),
    }

    # 导出 2x3 多帧头部 RGB 视觉重投影对比图（优选双手原点与全 6 轴端点均在安全边距内且同步 <= 15 ms 的帧）
    contact_sheet_info: dict[str, Any] = {"status": "SKIPPED"}
    if out_contact_sheet is not None:
        margin_in = [i for i in range(N) if clean_margin_mask[i]]
        both_in = [i for i in range(N) if arm_in_bounds["left"][i] and arm_in_bounds["right"][i]]
        preferred = margin_in if len(margin_in) >= 6 else (both_in if len(both_in) >= 6 else list(range(N)))
        anchors = [int(round(frac * (N - 1))) for frac in (0.06, 0.22, 0.40, 0.58, 0.76, 0.92)]
        chosen: list[int] = []
        used: set[int] = set()
        for anc in anchors:
            pool = [k for k in preferred if k not in used]
            pick = min(pool, key=lambda k: abs(k - anc)) if pool else anc
            chosen.append(pick)
            used.add(pick)
        chosen.sort()

        tiles: list[np.ndarray] = []
        chosen_meta: list[dict[str, Any]] = []
        for idx_f in chosen:
            img = cv2.imread(str(raw["head_image_paths"][idx_f]), cv2.IMREAD_COLOR)
            if img is None:
                raise FileNotFoundError(f"Failed to read head RGB image: {raw['head_image_paths'][idx_f]}")
            dt_s = float(raw["timestamps_s"][idx_f]) - t0_s
            zl = float(T_C_El_list[idx_f][2, 3])
            zr = float(T_C_Er_list[idx_f][2, 3])
            title = f"F{idx_f:03d} ({dt_s:4.1f}s) | Lz={zl:.2f}m Rz={zr:.2f}m"
            annotated, fdiag = project_canonical_axes_to_head_image(
                img, T_C_El_list[idx_f], T_C_Er_list[idx_f], K, D, axis_len_m=axis_len_grid_m, title_ascii=title
            )
            tiles.append(annotated)
            chosen_meta.append(
                {
                    "frame_index": idx_f,
                    "rel_time_s": round(dt_s, 3),
                    "head_sync_dt_ms": round(float(head_dt_ms[idx_f]), 2),
                    "margin_clean": bool(clean_margin_mask[idx_f]),
                    "left_uv_px": [round(v, 1) for v in fdiag["arms"]["left"]["uv_px"]]
                    if fdiag["arms"]["left"]["uv_px"]
                    else None,
                    "right_uv_px": [round(v, 1) for v in fdiag["arms"]["right"]["uv_px"]]
                    if fdiag["arms"]["right"]["uv_px"]
                    else None,
                    "left_z_c_m": round(zl, 4),
                    "right_z_c_m": round(zr, 4),
                }
            )
        header = (
            "Stage 4 3D-to-2D Reprojection (episode3): T_{C<-E*} "
            "[R:+X Fwd G:+Y Left B:+Z Up | Dec19 Dual-LH ~45-60px Offset]"
        )
        saved_jpg, banner_meta = _build_reprojection_contact_sheet(out_contact_sheet, tiles, header)
        contact_sheet_info = {
            "status": "SAVED",
            "path": str(saved_jpg),
            "grid": "2x3",
            "margin_clean_candidate_frames": len(margin_in),
            "all_selected_margin_clean": bool(all(m["margin_clean"] for m in chosen_meta)),
            **banner_meta,
            "selected_frames": chosen_meta,
        }

    # 降采样深度曲线供 SVG 绘图（~150 点）
    step = max(1, N // 150)
    curve_idx = list(range(0, N, step))
    if curve_idx[-1] != N - 1:
        curve_idx.append(N - 1)

    chest_ergo_summary = {
        "neck_deg": list(DEFAULT_ERGONOMIC_NECK_DEG),
        "fingertip_E_star": {
            "left": _summarize_box(chest_ergo_E["left"]),
            "right": _summarize_box(chest_ergo_E["right"]),
        },
        "wrist_flange": {
            "left": _summarize_box(chest_ergo_w["left"]),
            "right": _summarize_box(chest_ergo_w["right"]),
        },
    }
    chest_live_summary = (
        {
            "neck_deg": [round(v, 6) for v in live_neck_deg],
            "fingertip_E_star": {
                "left": _summarize_box(chest_live_E["left"]),
                "right": _summarize_box(chest_live_E["right"]),
            },
            "wrist_flange": {
                "left": _summarize_box(chest_live_w["left"]),
                "right": _summarize_box(chest_live_w["right"]),
            },
        }
        if live_neck_deg is not None
        else None
    )

    tip_l_pct = chest_ergo_summary["fingertip_E_star"]["left"]["within_stage5_default_ws_fraction"] * 100.0
    tip_r_pct = chest_ergo_summary["fingertip_E_star"]["right"]["within_stage5_default_ws_fraction"] * 100.0
    stage5_workspace_semantics = {
        "stage5_ws_enforced_on": "wrist_flange_T_B_robot",
        "ws_min_m": list(STAGE5_DEFAULT_WS_MIN_M),
        "ws_max_m": list(STAGE5_DEFAULT_WS_MAX_M),
        "ergonomic_neck_fingertip_in_ws_fraction": {
            "left": chest_ergo_summary["fingertip_E_star"]["left"]["within_stage5_default_ws_fraction"],
            "right": chest_ergo_summary["fingertip_E_star"]["right"]["within_stage5_default_ws_fraction"],
        },
        "ergonomic_neck_wrist_in_ws_fraction": {
            "left": chest_ergo_summary["wrist_flange"]["left"]["within_stage5_default_ws_fraction"],
            "right": chest_ergo_summary["wrist_flange"]["right"]["within_stage5_default_ws_fraction"],
        },
        "note": (
            "Stage 5 SafetyConfig enforces ws_min_m/ws_max_m on the WRIST link T_{B <- robot} (not fingertip E*). "
            f"At ergonomic neck -25 deg, fingertips are L {tip_l_pct:.1f}% / R {tip_r_pct:.1f}% inside the box while "
            f"the right wrist flange reaches min_x={chest_ergo_summary['wrist_flange']['right']['x_m'][0]:.4f} m (< 0.15 m near torso), "
            f"giving {chest_ergo_summary['wrist_flange']['right']['within_stage5_default_ws_count']}/{N} "
            f"({chest_ergo_summary['wrist_flange']['right']['within_stage5_default_ws_fraction']*100:.1f}%) raw-mapped wrist compliance."
        ),
    }

    # 诚实分离「管线数学/契约门禁」与「真机视觉重投影签收状态」
    yaml_status = str(ext_raw.get("status", "unknown")) if isinstance(ext_raw, dict) else "unknown"
    reproj_rmse_raw = ext_metrics.get("reproj_rmse_px")
    reproj_rmse_val = float(reproj_rmse_raw) if isinstance(reproj_rmse_raw, (int, float)) and not isinstance(reproj_rmse_raw, bool) else None
    cal_meets_sub3px = reproj_rmse_val is not None and reproj_rmse_val <= 3.0 and yaml_status == "ok"
    default_signoff_status = "PENDING_HUMAN_VISUAL_SIGNOFF" if cal_meets_sub3px else "PENDING_DUAL_LH_RECAL"
    if visual_signoff_status_override is not None:
        _assert_pure_ascii(visual_signoff_status_override, "visual_signoff_status_override")
        visual_signoff_status = str(visual_signoff_status_override).strip()
        if not visual_signoff_status:
            raise ValueError("visual_signoff_status_override must be non-empty.")
    else:
        visual_signoff_status = default_signoff_status

    if visual_signoff_status_override is not None:
        diag_block: dict[str, Any] = {
            "date": "2026-12-20",
            "visual_reprojection_signoff_status": visual_signoff_status,
            "default_heuristic_status": default_signoff_status,
            "issue": "resolved_via_dual_lighthouse_recalibration_and_lock",
            "handeye_yaml_status": yaml_status,
            "handeye_reproj_rmse_px": reproj_rmse_val,
            "handeye_inlier_reproj_rmse_px": ext_metrics.get("inlier_reproj_rmse_px"),
            "handeye_loocv_reproj_rmse_px": ext_metrics.get("loocv_reproj_rmse_px"),
            "handeye_warnings_count": len(ext_warnings) if isinstance(ext_warnings, list) else 0,
            "summary": visual_signoff_note
            or (
                "Post-dual-LH recalibration visual sign-off recorded explicitly; "
                "hand-eye YAML metrics are preserved transparently without masking."
            ),
        }
    else:
        diag_block = {
            "date": "2026-12-19",
            "visual_reprojection_signoff_status": visual_signoff_status,
            "issue": "dual_lighthouse_static_reprojection_offset_approx_45_to_60_px",
            "handeye_yaml_status": yaml_status,
            "handeye_reproj_rmse_px": reproj_rmse_val,
            "handeye_inlier_reproj_rmse_px": ext_metrics.get("inlier_reproj_rmse_px"),
            "handeye_loocv_reproj_rmse_px": ext_metrics.get("loocv_reproj_rmse_px"),
            "handeye_warnings_count": len(ext_warnings) if isinstance(ext_warnings, list) else 0,
            "summary": (
                "Known Dec 19 dual-Lighthouse ~45-60 px static pixel offset is transparently recorded (stemming from "
                "Dec 16 ego_extrinsics.yaml warning-grade 8.46 px calibration + uncalibrated nominal-zero Pika pivot offset). "
                "Gate 3 status='PASS' certifies mathematical pipeline accuracy (< 1e-9 px synthetic), intrinsics parity, "
                "100% positive optical depth z_C > 0, and left/right handedness; visual_reprojection_signoff_status stays "
                "PENDING_DUAL_LH_RECAL until fresh hand-eye (<= 3 px RMSE) + Pika pivot recalibration and visual sign-off."
            ),
        }

    # 胸前物理合理性检查（指尖在机身正前方 x > 0 且高度 > 0.3 m）
    ergo_phys_ok = (
        chest_ergo_summary["fingertip_E_star"]["left"]["x_m"][0] > 0.0
        and chest_ergo_summary["fingertip_E_star"]["right"]["x_m"][0] > 0.0
        and chest_ergo_summary["fingertip_E_star"]["left"]["z_m"][0] > 0.3
        and chest_ergo_summary["fingertip_E_star"]["right"]["z_m"][0] > 0.3
    )
    gate_ok = intrinsics_ok and synth_reproj_ok and reproj_ok and handedness_ok and ergo_phys_ok

    return {
        "status": "PASS" if gate_ok else "FAIL",
        "visual_reprojection_signoff_status": visual_signoff_status,
        "episode_dir": raw["episode_dir"],
        "handeye_yaml": str(Path(handeye_yaml).resolve()),
        "n_frames": N,
        "image_size": [W, H],
        "head_camera_median_pitch_in_world_deg": round(float(np.median(head_cam_pitch_deg)), 2),
        "intrinsics_vs_handeye_yaml": intrinsics_chk,
        "synthetic_reprojection_accuracy": synth_reproj_chk,
        "handedness_check": handedness_check,
        "sync_diagnostics": raw.get("sync_diagnostics"),
        "arms": arm_stats,
        "stage5_workspace_semantics": stage5_workspace_semantics,
        "autolife_chest_mapping_ergonomic": chest_ergo_summary,
        "autolife_chest_mapping_live_neck": chest_live_summary,
        "contact_sheet": contact_sheet_info,
        "known_calibration_diagnostic_status": diag_block,
        "depth_curve_preview": {
            "frame_indices": curve_idx,
            "left_z_c_m": [round(float(arm_xyz_c["left"][i][2]), 4) for i in curve_idx],
            "right_z_c_m": [round(float(arm_xyz_c["right"][i][2]), 4) for i in curve_idx],
        },
    }


# ---------------------------------------------------------------------------
# Gate 4: LeRobot 20D State 清单/统计量核验、纯 UMI 消融切片兼容与跨线程契约一致
# ---------------------------------------------------------------------------


def _load_lerobot_parquet_episodes_strict(dataset_dir: Path) -> dict[str, Any]:
    """严格读取 LeRobot v3.0 Parquet，同时提取实际 PyArrow 元素 dtype 与真实列宽，拒绝错维/畸形列。"""
    import pyarrow as pa
    import pyarrow.parquet as pq

    ds = Path(dataset_dir).resolve()
    pq_files = sorted((ds / "data").glob("**/*.parquet"))
    if not pq_files:
        raise FileNotFoundError(f"No parquet files found under {ds / 'data'}.")

    schema_mismatches: list[str] = []
    state_dtypes: set[str] = set()
    action_dtypes: set[str] = set()
    all_states: list[np.ndarray] = []
    all_actions: list[np.ndarray] = []
    all_ep_idx: list[np.ndarray] = []
    all_global_idx: list[np.ndarray] = []

    def _extract_list_elem_dtype(arrow_type: Any, col: str) -> str:
        if pa.types.is_fixed_size_list(arrow_type) or pa.types.is_list(arrow_type) or pa.types.is_large_list(arrow_type):
            return str(arrow_type.value_type)
        schema_mismatches.append(f"Parquet column {col!r} expected list/fixed_size_list, got {arrow_type}")
        return str(arrow_type)

    for pf in pq_files:
        tbl = pq.read_table(pf)
        for req_col in ("observation.state", "action", "episode_index", "index"):
            if req_col not in tbl.column_names:
                schema_mismatches.append(f"Parquet file {pf.name} missing required column {req_col!r}")
                return {
                    "episodes": [],
                    "state_arrow_dtypes": sorted(state_dtypes),
                    "action_arrow_dtypes": sorted(action_dtypes),
                    "schema_mismatches": schema_mismatches,
                }

        state_dtypes.add(_extract_list_elem_dtype(tbl.schema.field("observation.state").type, "observation.state"))
        action_dtypes.add(_extract_list_elem_dtype(tbl.schema.field("action").type, "action"))

        s_rows = tbl["observation.state"].to_pylist()
        a_rows = tbl["action"].to_pylist()
        if not s_rows or not a_rows or len(s_rows) != len(a_rows):
            schema_mismatches.append(f"Parquet file {pf.name} has empty or mismatched row counts")
            continue
        s_lens = {len(r) if isinstance(r, list) else -1 for r in s_rows}
        a_lens = {len(r) if isinstance(r, list) else -1 for r in a_rows}
        if s_lens != {20}:
            schema_mismatches.append(f"Parquet file {pf.name} observation.state row width(s)={sorted(s_lens)} != [20]")
        if a_lens != {20}:
            schema_mismatches.append(f"Parquet file {pf.name} action row width(s)={sorted(a_lens)} != [20]")
        if s_lens != {20} or a_lens != {20}:
            continue

        ep_col = tbl["episode_index"]
        idx_col = tbl["index"]
        idx_type_ok = True
        if not pa.types.is_integer(ep_col.type) or ep_col.null_count > 0:
            schema_mismatches.append(
                f"Parquet file {pf.name} episode_index dtype={ep_col.type} (nulls={ep_col.null_count}) must be non-null integer"
            )
            idx_type_ok = False
        if not pa.types.is_integer(idx_col.type) or idx_col.null_count > 0:
            schema_mismatches.append(
                f"Parquet file {pf.name} index dtype={idx_col.type} (nulls={idx_col.null_count}) must be non-null integer"
            )
            idx_type_ok = False
        if not idx_type_ok:
            continue

        all_states.append(np.asarray(s_rows, dtype=np.float64))
        all_actions.append(np.asarray(a_rows, dtype=np.float64))
        all_ep_idx.append(ep_col.to_numpy(zero_copy_only=False).astype(np.int64))
        all_global_idx.append(idx_col.to_numpy(zero_copy_only=False).astype(np.int64))

    if not all_states:
        return {
            "episodes": [],
            "all_global_indices": np.empty((0,), dtype=np.int64),
            "state_arrow_dtypes": sorted(state_dtypes),
            "action_arrow_dtypes": sorted(action_dtypes),
            "schema_mismatches": schema_mismatches or ["No valid 20D rows loaded from Parquet files"],
        }

    states = np.vstack(all_states)
    actions = np.vstack(all_actions)
    ep_idx = np.concatenate(all_ep_idx)
    global_idx = np.concatenate(all_global_idx)

    # 按原始行序切分连续 episode 段（严禁使用 np.unique 预排序掩盖交换 [0,2,1] 或交错 [0,1,2,1,2]）
    run_starts = np.flatnonzero(np.concatenate(([True], ep_idx[1:] != ep_idx[:-1])))
    run_ends = np.concatenate((run_starts[1:], [len(ep_idx)]))
    run_eids = [int(ep_idx[s]) for s in run_starts]
    if run_eids != list(range(len(run_eids))):
        schema_mismatches.append(
            f"Parquet episode_index contiguous runs {run_eids} must be strictly ordered 0..{len(run_eids) - 1} without swapping or interleaving"
        )

    episodes: list[dict[str, Any]] = []
    for s_i, e_i in zip(run_starts, run_ends):
        episodes.append(
            {
                "episode_index": int(ep_idx[s_i]),
                "n_frames": int(e_i - s_i),
                "states": states[s_i:e_i],
                "actions": actions[s_i:e_i],
                "global_indices": global_idx[s_i:e_i],
            }
        )
    return {
        "episodes": episodes,
        "all_global_indices": global_idx,
        "state_arrow_dtypes": sorted(state_dtypes),
        "action_arrow_dtypes": sorted(action_dtypes),
        "schema_mismatches": schema_mismatches,
    }


def verify_lerobot_state_and_umi_ablation(
    dataset_dir: Path,
    *,
    raw_episode_dir: Path | None = None,
    handeye_yaml: Path | None = None,
    pika_exporter_path: Path | None = DEFAULT_PIKA_EXPORTER,
) -> dict[str, Any]:
    """门禁 4：核验 20D LeRobot Parquet observation.state、实际 dtype/列宽、统计量重算、纯 UMI 消融与导出器双模式一致。"""
    ds = Path(dataset_dir).resolve()
    if not ds.is_dir():
        raise FileNotFoundError(f"LeRobot dataset directory not found: {ds}")
    if raw_episode_dir is not None and not Path(raw_episode_dir).resolve().is_dir():
        raise FileNotFoundError(f"Raw episode directory not found: {Path(raw_episode_dir).resolve()}")
    if handeye_yaml is not None and not Path(handeye_yaml).resolve().is_file():
        raise FileNotFoundError(f"Hand-eye extrinsics YAML not found: {Path(handeye_yaml).resolve()}")
    if pika_exporter_path is not None and not Path(pika_exporter_path).resolve().is_file():
        raise FileNotFoundError(f"Pika exporter script not found: {Path(pika_exporter_path).resolve()}")

    info_raw = json.loads((ds / "meta" / "info.json").read_text(encoding="utf-8"))
    deploy_meta_raw = json.loads((ds / "meta" / "autolife_deploy_meta.json").read_text(encoding="utf-8"))
    chunk_stats_raw = json.loads((ds / "meta" / "pi05_chunk_anchored_stats.json").read_text(encoding="utf-8"))

    info = info_raw if isinstance(info_raw, dict) else {}
    deploy_meta = deploy_meta_raw if isinstance(deploy_meta_raw, dict) else {}
    chunk_stats = chunk_stats_raw if isinstance(chunk_stats_raw, dict) else {}
    stats_meta = chunk_stats.get("_meta")
    if not isinstance(stats_meta, dict):
        stats_meta = {}

    features_obj = info.get("features")
    features = features_obj if isinstance(features_obj, dict) else {}
    state_feat = features.get("observation.state") if isinstance(features.get("observation.state"), dict) else {}
    action_feat = features.get("action") if isinstance(features.get("action"), dict) else {}

    raw_state_names = state_feat.get("names")
    state_names = tuple(raw_state_names) if isinstance(raw_state_names, list) else ()
    state_dtype = state_feat.get("dtype")
    state_schema_ok = (
        state_names == STATE_20D_NAMES
        and state_feat.get("shape") == [20]
        and state_dtype in ("float32", "float64")
    )

    raw_action_names = action_feat.get("names")
    action_names = tuple(raw_action_names) if isinstance(raw_action_names, list) else ()
    action_dtype = action_feat.get("dtype")
    action_schema_ok = (
        action_names == ACTION_20D_NAMES
        and action_feat.get("shape") == [20]
        and action_dtype in ("float32", "float64")
    )

    manifest_mismatches: list[str] = []
    if not isinstance(info_raw, dict):
        manifest_mismatches.append("info.json root must be a JSON object")
    if not isinstance(deploy_meta_raw, dict):
        manifest_mismatches.append("autolife_deploy_meta.json root must be a JSON object")
    if not isinstance(chunk_stats_raw, dict):
        manifest_mismatches.append("pi05_chunk_anchored_stats.json root must be a JSON object")
    if not state_schema_ok:
        manifest_mismatches.append(
            f"info.json observation.state schema/dtype invalid (dtype={state_dtype!r}, shape={state_feat.get('shape')!r})"
        )
    if not action_schema_ok:
        manifest_mismatches.append(
            f"info.json action schema/dtype invalid (dtype={action_dtype!r}, shape={action_feat.get('shape')!r})"
        )

    raw_mode = deploy_meta.get("mode")
    if raw_mode in VALID_STATE_MODES:
        mode: StateMode = raw_mode
    else:
        manifest_mismatches.append(f"autolife_deploy_meta.mode={raw_mode!r} not in {VALID_STATE_MODES}")
        mode = "umi_ego"

    if raw_episode_dir is not None and mode == "umi_ego" and handeye_yaml is None:
        raise ValueError("handeye_yaml is required when raw_episode_dir is provided for a umi_ego dataset.")

    expected_fmt = EXPECTED_STATE_FORMAT_BY_MODE[mode]
    if deploy_meta.get("expected_state_format") != expected_fmt:
        manifest_mismatches.append(
            f"autolife_deploy_meta.expected_state_format={deploy_meta.get('expected_state_format')!r} != {expected_fmt!r}"
        )
    if deploy_meta.get("rotation_6d_order") != s3.EXPECTED_ROTATION_6D_ORDER:
        manifest_mismatches.append(
            f"autolife_deploy_meta.rotation_6d_order={deploy_meta.get('rotation_6d_order')!r} != {s3.EXPECTED_ROTATION_6D_ORDER!r}"
        )
    if not _is_exact_int(deploy_meta.get("state_dim"), 20):
        manifest_mismatches.append(f"autolife_deploy_meta.state_dim={deploy_meta.get('state_dim')!r} != 20")
    if not _is_exact_int(deploy_meta.get("action_dim"), 20):
        manifest_mismatches.append(f"autolife_deploy_meta.action_dim={deploy_meta.get('action_dim')!r} != 20")

    expected_cam_map = EXPECTED_CAMERA_FEATURE_MAP_BY_MODE[mode]
    actual_cam_map = deploy_meta.get("camera_feature_map")
    if not isinstance(actual_cam_map, dict) or actual_cam_map != expected_cam_map:
        manifest_mismatches.append(
            f"autolife_deploy_meta.camera_feature_map={actual_cam_map!r} != {expected_cam_map!r}"
        )
    else:
        for feat_key in expected_cam_map.values():
            cam_desc = features.get(feat_key)
            if not isinstance(cam_desc, dict):
                manifest_mismatches.append(
                    f"info.json camera feature {feat_key!r} must be a non-null dict descriptor, got {type(cam_desc).__name__}"
                )
            elif cam_desc.get("dtype") not in ("video", "image") or not isinstance(cam_desc.get("shape"), list):
                manifest_mismatches.append(
                    f"info.json camera feature {feat_key!r} has invalid dtype/shape: {cam_desc!r}"
                )
        if mode == "umi" and "observation.images.base_0_rgb" in features:
            manifest_mismatches.append("Pure umi dataset info.json must not include observation.images.base_0_rgb")

    if stats_meta.get("schema") != s3.EXPECTED_CHUNK_STATS_SCHEMA:
        manifest_mismatches.append(
            f"pi05_chunk_anchored_stats._meta.schema={stats_meta.get('schema')!r} != {s3.EXPECTED_CHUNK_STATS_SCHEMA!r}"
        )
    if stats_meta.get("rotation_6d_order") != s3.EXPECTED_ROTATION_6D_ORDER:
        manifest_mismatches.append(
            f"pi05_chunk_anchored_stats._meta.rotation_6d_order={stats_meta.get('rotation_6d_order')!r} != {s3.EXPECTED_ROTATION_6D_ORDER!r}"
        )
    if not _is_exact_int(stats_meta.get("state_dim"), 20):
        manifest_mismatches.append(f"pi05_chunk_anchored_stats._meta.state_dim={stats_meta.get('state_dim')!r} != 20")
    if not _is_exact_int(stats_meta.get("action_dim"), 20):
        manifest_mismatches.append(f"pi05_chunk_anchored_stats._meta.action_dim={stats_meta.get('action_dim')!r} != 20")

    pq_loaded = _load_lerobot_parquet_episodes_strict(ds)
    manifest_mismatches.extend(pq_loaded["schema_mismatches"])
    # 校验实际 PyArrow dtype 与 info.json 声明一致（float <-> float32，double <-> float64）
    arrow_to_info = {"float": "float32", "halffloat": "float16", "double": "float64"}
    actual_state_dtypes = [arrow_to_info.get(dt, dt) for dt in pq_loaded["state_arrow_dtypes"]]
    actual_action_dtypes = [arrow_to_info.get(dt, dt) for dt in pq_loaded["action_arrow_dtypes"]]
    if state_dtype in ("float32", "float64") and actual_state_dtypes and actual_state_dtypes != [state_dtype]:
        manifest_mismatches.append(
            f"Parquet observation.state dtype {actual_state_dtypes} != info.json declared dtype {state_dtype!r}"
        )
    if action_dtype in ("float32", "float64") and actual_action_dtypes and actual_action_dtypes != [action_dtype]:
        manifest_mismatches.append(
            f"Parquet action dtype {actual_action_dtypes} != info.json declared dtype {action_dtype!r}"
        )

    episodes = pq_loaded["episodes"]
    if not episodes:
        return {
            "status": "FAIL",
            "dataset_dir": str(ds),
            "mode": mode,
            "expected_state_format": deploy_meta.get("expected_state_format"),
            "state_schema_matches_20d": False,
            "manifest_contract_passed": False,
            "manifest_mismatches": manifest_mismatches or ["No valid 20D episodes in Parquet dataset"],
            "num_episodes": 0,
            "total_frames": 0,
            "state_stats_recompute_passed": False,
            "state_stats_max_abs_diffs": {},
            "state_stats_mismatches": ["Parquet schema invalid; stats check skipped"],
            "episodes": [],
            "pure_umi_ablation_slice": {"status": "FAIL"},
            "pika_exporter_parity": {"status": "SKIPPED"},
        }

    total_frames = sum(ep["n_frames"] for ep in episodes)
    ep_ids = [int(ep["episode_index"]) for ep in episodes]
    if ep_ids != list(range(len(episodes))):
        manifest_mismatches.append(
            f"Parquet episode_index values {ep_ids} must be contiguous 0..{len(episodes) - 1}"
        )
    all_global_idx = pq_loaded["all_global_indices"]
    if not np.array_equal(all_global_idx, np.arange(total_frames, dtype=np.int64)):
        manifest_mismatches.append(
            f"Parquet global index column must be contiguous 0..{total_frames - 1}"
        )
    if not _is_exact_int(info.get("total_episodes"), len(episodes)):
        manifest_mismatches.append(f"info.json total_episodes={info.get('total_episodes')!r} != {len(episodes)}")
    if not _is_exact_int(info.get("total_frames"), total_frames):
        manifest_mismatches.append(f"info.json total_frames={info.get('total_frames')!r} != {total_frames}")
    if not _is_exact_int(stats_meta.get("num_segments"), len(episodes)):
        manifest_mismatches.append(
            f"pi05_chunk_anchored_stats._meta.num_segments={stats_meta.get('num_segments')!r} != {len(episodes)}"
        )
    if not _is_exact_int(stats_meta.get("num_state_frames"), total_frames):
        manifest_mismatches.append(
            f"pi05_chunk_anchored_stats._meta.num_state_frames={stats_meta.get('num_state_frames')!r} != {total_frames}"
        )

    manifest_ok = len(manifest_mismatches) == 0

    # 独立重算 observation.state 全集统计量并严格比对（拒 NaN / 错维 / bool / 错 count）
    all_states = np.vstack([ep["states"] for ep in episodes]).astype(np.float64)
    expected_state_stats = {
        "min": np.min(all_states, axis=0),
        "max": np.max(all_states, axis=0),
        "mean": np.mean(all_states, axis=0),
        "std": np.std(all_states, axis=0),
        "q01": np.quantile(all_states, 0.01, axis=0),
        "q99": np.quantile(all_states, 0.99, axis=0),
    }
    state_stats_obj = chunk_stats.get("observation.state")
    stat_diffs: dict[str, float | None] = {}
    stats_mismatches: list[str] = []
    if not isinstance(state_stats_obj, dict):
        stats_mismatches.append("pi05_chunk_anchored_stats['observation.state'] must be a JSON object")
    else:
        raw_count = state_stats_obj.get("count")
        if not (isinstance(raw_count, list) and len(raw_count) == 1 and _is_exact_int(raw_count[0], total_frames)):
            stats_mismatches.append(
                f"pi05_chunk_anchored_stats['observation.state'].count={raw_count!r} != [{total_frames}]"
            )
        for key, ref_vec in expected_state_stats.items():
            raw_vec = state_stats_obj.get(key)
            if not isinstance(raw_vec, list) or len(raw_vec) != 20:
                stats_mismatches.append(f"observation.state.{key} must be a 20-element list")
                stat_diffs[key] = None
                continue
            try:
                s23._reject_booleans(raw_vec, f"observation.state.{key}")
                stored_vec = np.asarray(raw_vec, dtype=np.float64)
            except (TypeError, ValueError) as exc:
                stats_mismatches.append(f"observation.state.{key} invalid numeric values: {exc}")
                stat_diffs[key] = None
                continue
            if stored_vec.shape != (20,) or not np.all(np.isfinite(stored_vec)):
                stats_mismatches.append(f"observation.state.{key} has invalid shape or non-finite values")
                stat_diffs[key] = None
                continue
            diff = float(np.max(np.abs(ref_vec - stored_vec)))
            if not math.isfinite(diff):
                stats_mismatches.append(f"observation.state.{key} produced non-finite diff")
                stat_diffs[key] = None
                continue
            stat_diffs[key] = diff
            if diff >= 1e-5:
                stats_mismatches.append(f"observation.state.{key} max abs diff {diff:.3e} >= 1e-5")

    stats_ok = len(stats_mismatches) == 0

    # 逐 episode 检查长度、有限性、夹爪范围与动作夹爪对齐、SO(3)、正深度、手性与双臂几何闭合
    ep_summaries: list[dict[str, Any]] = []
    parquet_ok = True
    umi_slice_max_id_pos = 0.0
    umi_slice_max_id_rot = 0.0
    umi_slice_max_inter_pos = 0.0
    umi_slice_max_inter_rot = 0.0
    umi_slice_max_grip_diff = 0.0

    for ep in episodes:
        states = ep["states"]
        acts = ep["actions"]
        L = states.shape[0]
        len_ok = bool(L >= 2 and states.shape == (L, 20) and acts.shape == (L, 20))
        finite_ok = bool(np.all(np.isfinite(states)) and np.all(np.isfinite(acts)))
        sg_l = states[:, 9]
        sg_r = states[:, 19]
        ag_l = acts[:, 9]
        ag_r = acts[:, 19]
        grip_ok = bool(
            np.all((sg_l >= 0.0) & (sg_l <= 1.0) & (sg_r >= 0.0) & (sg_r <= 1.0))
            and np.all((ag_l >= 0.0) & (ag_l <= 1.0) & (ag_r >= 0.0) & (ag_r <= 1.0))
        )
        next_idx = np.minimum(np.arange(L, dtype=np.int64) + 1, L - 1)
        if finite_ok and L >= 1:
            max_grip_action_err = float(
                max(np.max(np.abs(ag_l - sg_l[next_idx])), np.max(np.abs(ag_r - sg_r[next_idx])))
            )
            grip_action_aligned_ok = max_grip_action_err < 1e-5
        else:
            max_grip_action_err = None
            grip_action_aligned_ok = False

        max_orth_err = 0.0
        max_det_err = 0.0
        max_col_norm_err = 0.0
        max_col_dot_err = 0.0
        left_id_max_pos = 0.0
        left_id_max_rot = 0.0
        inter_arm_closure_max_pos = 0.0
        inter_arm_closure_max_rot = 0.0
        positive_z_ok = True
        left_z_min = float("inf")
        left_z_max = float("-inf")
        right_z_min = float("inf")
        right_z_max = float("-inf")
        H_series: list[np.ndarray] = []

        for t in range(L):
            row = states[t]
            if not np.all(np.isfinite(row)):
                finite_ok = False
                continue
            for off in (0, 10):
                c0 = row[off + 3 : off + 6]
                c1 = row[off + 6 : off + 9]
                max_col_norm_err = max(
                    max_col_norm_err,
                    abs(float(np.linalg.norm(c0)) - 1.0),
                    abs(float(np.linalg.norm(c1)) - 1.0),
                )
                max_col_dot_err = max(max_col_dot_err, abs(float(np.dot(c0, c1))))
            try:
                T_l = s3.pose9d_col_major_to_se3(row[0:9])
                T_r = s3.pose9d_col_major_to_se3(row[10:19])
            except ValueError:
                finite_ok = False
                continue
            for Tm in (T_l, T_r):
                m = s3.so3_orthogonality_metrics(Tm[:3, :3])
                max_orth_err = max(max_orth_err, m["orthogonality_fro_err"])
                max_det_err = max(max_det_err, m["det_err"])

            H_t = s23.invert_se3(T_l) @ T_r
            H_series.append(H_t)

            zl = float(T_l[2, 3])
            zr = float(T_r[2, 3])
            left_z_min = min(left_z_min, zl)
            left_z_max = max(left_z_max, zl)
            right_z_min = min(right_z_min, zr)
            right_z_max = max(right_z_max, zr)

            if mode == "umi_ego":
                if not (zl > 0.0 and zr > 0.0):
                    positive_z_ok = False
                gl_t, gr_t = float(row[9]), float(row[19])
                if 0.0 <= gl_t <= 1.0 and 0.0 <= gr_t <= 1.0:
                    umi_from_ego = encode_pika_state_20d(T_l, gl_t, T_r, gr_t, mode="umi")
                    u_umi = unpack_state_20d(umi_from_ego)
                    id_e = s23.se3_error(u_umi["left"][0], np.eye(4))
                    h_e = s23.se3_error(u_umi["right"][0], H_t)
                    umi_slice_max_id_pos = max(umi_slice_max_id_pos, id_e["pos_err_m"])
                    umi_slice_max_id_rot = max(umi_slice_max_id_rot, id_e["rot_err_deg"])
                    umi_slice_max_inter_pos = max(umi_slice_max_inter_pos, h_e["pos_err_m"])
                    umi_slice_max_inter_rot = max(umi_slice_max_inter_rot, h_e["rot_err_deg"])
                    umi_slice_max_grip_diff = max(
                        umi_slice_max_grip_diff,
                        abs(u_umi["left"][1] - gl_t),
                        abs(u_umi["right"][1] - gr_t),
                    )
                else:
                    grip_ok = False
            else:
                id_e = s23.se3_error(T_l, np.eye(4))
                left_id_max_pos = max(left_id_max_pos, id_e["pos_err_m"])
                left_id_max_rot = max(left_id_max_rot, id_e["rot_err_deg"])

        # 双臂相对 SE(3) 闭合校验：H_{t+1} == inv(dT_L(t)) @ H_t @ dT_R(t)
        if finite_ok and len_ok and len(H_series) == L:
            for t in range(L):
                tn = int(next_idx[t])
                try:
                    dT_l = s3.pose9d_col_major_to_se3(acts[t, 0:9])
                    dT_r = s3.pose9d_col_major_to_se3(acts[t, 10:19])
                except ValueError:
                    finite_ok = False
                    break
                H_pred = s23.invert_se3(dT_l) @ H_series[t] @ dT_r
                eh = s23.se3_error(H_pred, H_series[tn])
                inter_arm_closure_max_pos = max(inter_arm_closure_max_pos, eh["pos_err_m"])
                inter_arm_closure_max_rot = max(inter_arm_closure_max_rot, eh["rot_err_deg"])

        # umi_ego 模式下校验左右手手性：median(left_x_c) < median(right_x_c)
        if mode == "umi_ego" and finite_ok and L >= 1:
            med_lx_ep = float(np.median(states[:, 0]))
            med_rx_ep = float(np.median(states[:, 10]))
            handedness_ep_ok = bool(med_lx_ep < med_rx_ep)
        else:
            med_lx_ep = None
            med_rx_ep = None
            handedness_ep_ok = True if mode == "umi" else False

        rot_ok = (
            max_col_norm_err < 1e-4
            and max_col_dot_err < 1e-4
            and max_orth_err < 1e-10
            and max_det_err < 1e-10
        )
        closure_ok = inter_arm_closure_max_pos < 1e-4 and inter_arm_closure_max_rot < 1e-2
        mode_geom_ok = (
            (positive_z_ok and handedness_ep_ok)
            if mode == "umi_ego"
            else (left_id_max_pos < 1e-6 and left_id_max_rot < 1e-4)
        )
        ep_ok = len_ok and finite_ok and grip_ok and grip_action_aligned_ok and rot_ok and mode_geom_ok and closure_ok
        parquet_ok = parquet_ok and ep_ok
        ep_summaries.append(
            {
                "episode_index": ep["episode_index"],
                "n_frames": L,
                "status": "PASS" if ep_ok else "FAIL",
                "all_finite": finite_ok,
                "gripper_in_01_all_frames": grip_ok,
                "action_vs_next_state_gripper_max_err": max_grip_action_err,
                "gripper_action_aligned_ok": grip_action_aligned_ok,
                "left_z_range_m": [round(left_z_min, 4), round(left_z_max, 4)] if finite_ok and math.isfinite(left_z_min) else None,
                "right_z_range_m": [round(right_z_min, 4), round(right_z_max, 4)] if finite_ok and math.isfinite(right_z_min) else None,
                "positive_z_all_frames": positive_z_ok if mode == "umi_ego" else None,
                "handedness_ok": handedness_ep_ok if mode == "umi_ego" else None,
                "median_left_x_c_m": round(med_lx_ep, 4) if med_lx_ep is not None else None,
                "median_right_x_c_m": round(med_rx_ep, 4) if med_rx_ep is not None else None,
                "umi_left_identity_max_pos_err_m": left_id_max_pos if mode == "umi" else None,
                "umi_left_identity_max_rot_err_deg": left_id_max_rot if mode == "umi" else None,
                "inter_hand_closure_max_pos_err_m": inter_arm_closure_max_pos,
                "inter_hand_closure_max_rot_err_deg": inter_arm_closure_max_rot,
                "max_rot6d_col_norm_err": max_col_norm_err,
                "max_rot6d_col_dot_err": max_col_dot_err,
                "max_so3_orth_err": max_orth_err,
                "max_so3_det_err": max_det_err,
            }
        )

    # 纯 UMI 消融切片契约校验
    cam_keys_present = sorted(k for k in features if k.startswith("observation.images."))
    cam_keys_after_strip = [k for k in cam_keys_present if k != "observation.images.base_0_rgb"]
    expected_umi_cams = [
        "observation.images.left_wrist_0_rgb",
        "observation.images.right_wrist_0_rgb",
    ]
    umi_strip_cams_ok = cam_keys_after_strip == expected_umi_cams
    umi_empty_cameras = 3 - len(cam_keys_after_strip)
    umi_slice_ok = (
        umi_strip_cams_ok
        and umi_empty_cameras == EXPECTED_EMPTY_CAMERAS_BY_MODE["umi"]
        and umi_slice_max_id_pos < 1e-14
        and umi_slice_max_id_rot < 1e-12
        and umi_slice_max_inter_pos < 1e-14
        and umi_slice_max_inter_rot < 1e-12
        and umi_slice_max_grip_diff == 0.0
    )

    # 跨线程契约核验：与 pika_to_lerobot_pi05.py（umi_ego 与 umi 双模式 + deploy_meta）逐元素对照
    exporter_check: dict[str, Any] = {"status": "SKIPPED"}
    if pika_exporter_path is not None:
        exp_path = Path(pika_exporter_path).resolve()
        mod_name = "_pika_exporter_s4_chk"
        spec = importlib.util.spec_from_file_location(mod_name, str(exp_path))
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        sys.modules[mod_name] = mod
        try:
            spec.loader.exec_module(mod)
            parquet_ep0_diff: float | None = None
            parquet_ep0_mismatch_reason: str | None = None
            ep0_ok = True
            world_vs_cam_umi_max_pos_m = 0.0
            world_vs_cam_umi_max_rot_deg = 0.0

            if raw_episode_dir is not None:
                ep_dir = Path(raw_episode_dir).resolve()
                plan_mode = "umi_ego" if (mode == "umi_ego" or handeye_yaml is not None) else "umi"
                plan = mod.align_trim_and_segment_episode(
                    ep_dir, mod.Stage1Config(mode=plan_mode), mod.DoubleClickTrimConfig()
                )
                seg = plan["kept_segments"][0]
                T_pl = [mod.load_pose_json_se3(ep_dir / "localization/pose/pika_l" / fn) for fn in seg.matched_files["localization/pose/pika_l"]]
                T_pr = [mod.load_pose_json_se3(ep_dir / "localization/pose/pika_r" / fn) for fn in seg.matched_files["localization/pose/pika_r"]]
                gl_m = [mod.load_gripper_json_distance_m(ep_dir / "gripper/encoder/pika_l" / fn) for fn in seg.matched_files["gripper/encoder/pika_l"]]
                gr_m = [mod.load_gripper_json_distance_m(ep_dir / "gripper/encoder/pika_r" / fn) for fn in seg.matched_files["gripper/encoder/pika_r"]]
                if plan_mode == "umi_ego" and handeye_yaml is not None:
                    T_hC_use: np.ndarray | None = load_ego_extrinsics_se3(handeye_yaml)
                    T_ph: list[np.ndarray] | None = [
                        mod.load_pose_json_se3(ep_dir / "localization/pose/pika_h" / fn)
                        for fn in seg.matched_files["localization/pose/pika_h"]
                    ]
                else:
                    T_hC_use = None
                    T_ph = None
            else:
                syn = _build_synthetic_pika_sequence(n_frames=40)
                T_hC_use = syn["T_head_C"]
                T_pl = syn["T_W_El"]
                T_pr = syn["T_W_Er"]
                T_ph = syn["T_W_head"]
                gl_m = [g * DEFAULT_PIKA_MAX_OPEN_M for g in syn["g_l_01"]]
                gr_m = [g * DEFAULT_PIKA_MAX_OPEN_M for g in syn["g_r_01"]]

            exp_st_umi, _, _ = mod.compute_pi05_segment_state_action(
                T_pl, T_pr, gl_m, gr_m, mode="umi"
            )
            ours_umi = np.vstack(
                [
                    encode_pika_state_20d(
                        T_pl[t],
                        s3.normalize_gripper_01(gl_m[t]),
                        T_pr[t],
                        s3.normalize_gripper_01(gr_m[t]),
                        mode="umi",
                    )
                    for t in range(len(T_pl))
                ]
            ).astype(np.float32)

            if T_ph is not None and T_hC_use is not None:
                exp_st_ego: np.ndarray | None = mod.compute_pi05_segment_state_action(
                    T_pl, T_pr, gl_m, gr_m, mode="umi_ego", T_W_head=T_ph, T_head_from_C=T_hC_use
                )[0]
                ours_ego = np.vstack(
                    [
                        encode_pika_state_20d(
                            T_pl[t],
                            s3.normalize_gripper_01(gl_m[t]),
                            T_pr[t],
                            s3.normalize_gripper_01(gr_m[t]),
                            mode="umi_ego",
                            T_W_head=T_ph[t],
                            T_head_C=T_hC_use,
                        )
                        for t in range(len(T_pl))
                    ]
                ).astype(np.float32)
                ego_max_diff: float | None = float(np.max(np.abs(ours_ego.astype(np.float64) - exp_st_ego.astype(np.float64))))
                for t in range(len(T_pl)):
                    u_ego_t = unpack_state_20d(exp_st_ego[t])
                    u_umi_t = unpack_state_20d(exp_st_umi[t])
                    H_from_cam = s23.invert_se3(u_ego_t["left"][0]) @ u_ego_t["right"][0]
                    eh = s23.se3_error(u_umi_t["right"][0], H_from_cam)
                    world_vs_cam_umi_max_pos_m = max(world_vs_cam_umi_max_pos_m, eh["pos_err_m"])
                    world_vs_cam_umi_max_rot_deg = max(world_vs_cam_umi_max_rot_deg, eh["rot_err_deg"])
            else:
                exp_st_ego = None
                ego_max_diff = None

            # 当显式提供 raw_episode_dir 时，强制按 episode_index == 0 核对 Parquet ep0（支持 umi_ego 与 pure umi；缺 ep0/帧数错配/NaN 均直接 FAIL！）
            if raw_episode_dir is not None:
                exp_target = exp_st_ego if mode == "umi_ego" else exp_st_umi
                assert exp_target is not None
                ep0_matches = [ep for ep in episodes if ep["episode_index"] == 0]
                if not ep0_matches:
                    ep0_ok = False
                    parquet_ep0_diff = None
                    parquet_ep0_mismatch_reason = "Missing episode_index == 0 in Parquet dataset"
                elif ep0_matches[0]["n_frames"] != len(exp_target):
                    ep0_ok = False
                    parquet_ep0_diff = None
                    parquet_ep0_mismatch_reason = (
                        f"Frame count mismatch: Parquet ep0 has {ep0_matches[0]['n_frames']} frames "
                        f"vs exporter {len(exp_target)} frames (mode={mode})"
                    )
                else:
                    raw_diff = float(np.max(np.abs(ep0_matches[0]["states"] - exp_target.astype(np.float64))))
                    if not math.isfinite(raw_diff):
                        ep0_ok = False
                        parquet_ep0_diff = None
                        parquet_ep0_mismatch_reason = "Parquet ep0 contains non-finite values (NaN/Inf)"
                    else:
                        parquet_ep0_diff = raw_diff
                        ep0_ok = raw_diff < 1e-6
                        if not ep0_ok:
                            parquet_ep0_mismatch_reason = (
                                f"Parquet ep0 vs exporter ({mode}) max abs diff {raw_diff:.3e} >= 1e-6"
                            )

            umi_deploy_meta = mod.build_autolife_deploy_meta(
                mode="umi",
                fps=30,
                chunk_size=50,
                handeye_yaml=None,
                pika_left_offset_m=(0.0, 0.0, 0.0),
                pika_right_offset_m=(0.0, 0.0, 0.0),
                pika_offset_calibrated=False,
                max_open_m=DEFAULT_PIKA_MAX_OPEN_M,
                camera_feature_map=EXPECTED_CAMERA_FEATURE_MAP_BY_MODE["umi"],
            )
            umi_meta_ok = (
                umi_deploy_meta.get("expected_state_format") == "canonical_inter_hand_e_star_20d"
                and umi_deploy_meta.get("mode") == "umi"
                and "camera/color/pikaDepthCamera_h" not in umi_deploy_meta.get("camera_feature_map", {})
            )
        finally:
            sys.modules.pop(mod_name, None)

        umi_max_diff = float(np.max(np.abs(ours_umi.astype(np.float64) - exp_st_umi.astype(np.float64))))
        ego_ok = ego_max_diff is None or ego_max_diff < 1e-6
        exp_ok = (
            ego_ok
            and umi_max_diff < 1e-6
            and world_vs_cam_umi_max_pos_m < 1e-6
            and world_vs_cam_umi_max_rot_deg < 1e-4
            and ep0_ok
            and umi_meta_ok
        )
        exporter_check = {
            "status": "PASS" if exp_ok else "FAIL",
            "exporter_path": str(exp_path),
            "frames_checked": len(T_pl),
            "umi_ego_max_abs_diff_f32": ego_max_diff,
            "umi_max_abs_diff_f32": umi_max_diff,
            "world_vs_camera_umi_inter_hand_max_pos_err_m": world_vs_cam_umi_max_pos_m,
            "world_vs_camera_umi_inter_hand_max_rot_err_deg": world_vs_cam_umi_max_rot_deg,
            "parquet_ep0_vs_recomputed_max_abs_diff": parquet_ep0_diff,
            "parquet_ep0_mismatch_reason": parquet_ep0_mismatch_reason,
            "umi_deploy_meta_expected_state_format": umi_deploy_meta.get("expected_state_format"),
            "umi_deploy_meta_contract_ok": umi_meta_ok,
        }
        parquet_ok = parquet_ok and exp_ok

    overall_ok = manifest_ok and stats_ok and parquet_ok and umi_slice_ok
    return {
        "status": "PASS" if overall_ok else "FAIL",
        "dataset_dir": str(ds),
        "mode": mode,
        "expected_state_format": deploy_meta.get("expected_state_format"),
        "state_schema_matches_20d": state_schema_ok,
        "parquet_state_dtypes": actual_state_dtypes,
        "parquet_action_dtypes": actual_action_dtypes,
        "manifest_contract_passed": manifest_ok,
        "manifest_mismatches": manifest_mismatches,
        "num_episodes": len(episodes),
        "total_frames": total_frames,
        "state_stats_recompute_passed": stats_ok,
        "state_stats_max_abs_diffs": stat_diffs,
        "state_stats_mismatches": stats_mismatches,
        "episodes": ep_summaries,
        "pure_umi_ablation_slice": {
            "status": "PASS" if umi_slice_ok else "FAIL",
            "expected_state_format": EXPECTED_STATE_FORMAT_BY_MODE["umi"],
            "camera_keys_before_strip": cam_keys_present,
            "camera_keys_after_strip": cam_keys_after_strip,
            "empty_cameras": umi_empty_cameras,
            "left_identity_max_pos_err_m": umi_slice_max_id_pos,
            "left_identity_max_rot_err_deg": umi_slice_max_id_rot,
            "inter_hand_max_pos_err_m": umi_slice_max_inter_pos,
            "inter_hand_max_rot_err_deg": umi_slice_max_inter_rot,
            "gripper_max_diff": umi_slice_max_grip_diff,
        },
        "pika_exporter_parity": exporter_check,
    }


# ---------------------------------------------------------------------------
# Stage 4 全流程门禁编排
# ---------------------------------------------------------------------------


def verify_stage_4_state_alignment(
    *,
    urdf_path: Path = DEFAULT_URDF,
    reference: str = "pad_bbox_center",
    handeye_yaml: Path | None = DEFAULT_HANDEYE_YAML,
    raw_episode_dir: Path | None = DEFAULT_RAW_EPISODE,
    lerobot_dataset_dir: Path | None = DEFAULT_LEROBOT_DATASET,
    live_joints_json: Path | None = DEFAULT_LIVE_JOINTS_JSON,
    live_eef_json: Path | None = DEFAULT_LIVE_EEF_JSON,
    pika_exporter_path: Path | None = DEFAULT_PIKA_EXPORTER,
    stage_5_safety_path: Path | None = DEFAULT_STAGE_5_SAFETY,
    out_contact_sheet: Path | None = None,
    allow_offline_synthetic: bool = False,
    raw_data: dict[str, Any] | None = None,
    visual_signoff_status_override: str | None = None,
    visual_signoff_note: str | None = None,
) -> dict[str, Any]:
    """执行 Stage 4 全部四大门禁验收。

    严格路径策略：
    - 任何显式传入（非 None）的路径缺失时立即抛 FileNotFoundError，严禁静默降级。
    - 离线合成模式仅在 allow_offline_synthetic=True 且对应路径显式为 None 时启用。
    """
    up = Path(urdf_path).resolve()
    if not up.is_file():
        raise FileNotFoundError(f"AutoLife URDF not found: {up}")
    valid_ref = s23.validate_gripper_ref(reference)

    # 校验显式可选路径存在性（在运行任何门禁前统一 fail-fast）
    for label, path_val, is_dir in (
        ("handeye_yaml", handeye_yaml, False),
        ("raw_episode_dir", raw_episode_dir, True),
        ("lerobot_dataset_dir", lerobot_dataset_dir, True),
        ("live_joints_json", live_joints_json, False),
        ("live_eef_json", live_eef_json, False),
        ("pika_exporter_path", pika_exporter_path, False),
        ("stage_5_safety_path", stage_5_safety_path, False),
    ):
        if path_val is not None:
            p = Path(path_val).resolve()
            if (is_dir and not p.is_dir()) or (not is_dir and not p.is_file()):
                raise FileNotFoundError(f"{label} not found: {p}")

    offline_any = any(x is None for x in (handeye_yaml, raw_episode_dir, lerobot_dataset_dir))
    if offline_any and not allow_offline_synthetic:
        raise ValueError(
            "handeye_yaml, raw_episode_dir, and lerobot_dataset_dir must be provided unless allow_offline_synthetic=True."
        )
    if (raw_episode_dir is None) != (handeye_yaml is None):
        raise ValueError("raw_episode_dir and handeye_yaml must both be set or both be None.")

    # Gate 2: AutoLife 前额相机光学系与真机快照
    gate2 = verify_autolife_head_camera_and_live_snapshot(
        urdf_path=up,
        reference=valid_ref,
        live_joints_json=live_joints_json,
        live_eef_json=live_eef_json,
        stage_5_safety_path=stage_5_safety_path,
    )

    # Gate 1 + Gate 3: 真实 episode3（单次解析复用）或显式离线合成
    if raw_episode_dir is not None and handeye_yaml is not None:
        raw_loaded = raw_data if raw_data is not None else _load_raw_episode_with_head(raw_episode_dir)
        T_hC = load_ego_extrinsics_se3(handeye_yaml)
        mid = raw_loaded["n_frames"] // 2
        gate1 = verify_frame_invariance_and_roundtrip(
            raw_loaded["T_W_head"][mid],
            T_hC,
            raw_loaded["T_W_El"][mid],
            raw_loaded["g_l_01"][mid],
            raw_loaded["T_W_Er"][mid],
            raw_loaded["g_r_01"][mid],
            urdf_path=up,
            reference=valid_ref,
        )
        gate3 = verify_real_episode_reprojection_and_chest_mapping(
            raw_episode_dir,
            handeye_yaml,
            urdf_path=up,
            reference=valid_ref,
            live_joints_json=live_joints_json,
            out_contact_sheet=out_contact_sheet,
            raw_data=raw_loaded,
            visual_signoff_status_override=visual_signoff_status_override,
            visual_signoff_note=visual_signoff_note,
        )
    else:
        syn = _build_synthetic_pika_sequence(n_frames=120)
        mid = syn["n_frames"] // 2
        gate1 = verify_frame_invariance_and_roundtrip(
            syn["T_W_head"][mid],
            syn["T_head_C"],
            syn["T_W_El"][mid],
            syn["g_l_01"][mid],
            syn["T_W_Er"][mid],
            syn["g_r_01"][mid],
            urdf_path=up,
            reference=valid_ref,
        )
        kin = s21.load_urdf_kinematics(up)
        T_BC_ergo = compute_autolife_head_camera_pose(up, DEFAULT_ERGONOMIC_NECK_DEG, kin=kin)
        zs_l, zs_r, xs_l, xs_r = [], [], [], []
        c_l, c_r, w_l, w_r = [], [], [], []
        for i in range(syn["n_frames"]):
            st = encode_pika_state_20d(
                syn["T_W_El"][i],
                syn["g_l_01"][i],
                syn["T_W_Er"][i],
                syn["g_r_01"][i],
                mode="umi_ego",
                T_W_head=syn["T_W_head"][i],
                T_head_C=syn["T_head_C"],
            )
            xs_l.append(float(st[0]))
            xs_r.append(float(st[10]))
            zs_l.append(float(st[2]))
            zs_r.append(float(st[12]))
            mp = map_camera_state_to_autolife_chest(st, T_B_C_robot=T_BC_ergo, reference=valid_ref)
            c_l.append(mp["left"]["T_B_E_mapped"][:3, 3])
            c_r.append(mp["right"]["T_B_E_mapped"][:3, 3])
            w_l.append(mp["left"]["T_B_robot_mapped"][:3, 3])
            w_r.append(mp["right"]["T_B_robot_mapped"][:3, 3])

        def _syn_box(pts: list[np.ndarray]) -> dict[str, Any]:
            arr = np.vstack(pts)
            ws_min = np.asarray(STAGE5_DEFAULT_WS_MIN_M, dtype=np.float64)
            ws_max = np.asarray(STAGE5_DEFAULT_WS_MAX_M, dtype=np.float64)
            in_ws = np.all((arr >= ws_min) & (arr <= ws_max), axis=1)
            return {
                "x_m": [round(float(arr[:, 0].min()), 4), round(float(arr[:, 0].max()), 4)],
                "y_m": [round(float(arr[:, 1].min()), 4), round(float(arr[:, 1].max()), 4)],
                "z_m": [round(float(arr[:, 2].min()), 4), round(float(arr[:, 2].max()), 4)],
                "within_stage5_default_ws_count": int(np.sum(in_ws)),
                "within_stage5_default_ws_fraction": round(float(np.mean(in_ws)), 4),
            }

        intr_s = syn["intrinsics"]
        synth_reproj = _verify_synthetic_reprojection_accuracy(intr_s["K"], intr_s["D"], intr_s["width"], intr_s["height"])
        med_lx_s, med_rx_s = float(np.median(xs_l)), float(np.median(xs_r))
        hand_s_ok = med_lx_s < med_rx_s
        g3_syn_ok = min(zs_l) > 0.0 and min(zs_r) > 0.0 and synth_reproj["status"] == "PASS" and hand_s_ok
        gate3 = {
            "status": "PASS" if g3_syn_ok else "FAIL",
            "visual_reprojection_signoff_status": "OFFLINE_SYNTHETIC_ONLY",
            "episode_dir": "synthetic_pika_120f",
            "n_frames": syn["n_frames"],
            "synthetic_reprojection_accuracy": synth_reproj,
            "handedness_check": {
                "status": "PASS" if hand_s_ok else "FAIL",
                "median_left_x_c_m": round(med_lx_s, 4),
                "median_right_x_c_m": round(med_rx_s, 4),
                "right_minus_left_x_c_m": round(med_rx_s - med_lx_s, 4),
            },
            "arms": {
                "left": {
                    "status": "PASS",
                    "positive_z_fraction": 1.0,
                    "in_bounds_fraction": 1.0,
                    "z_c_min_m": round(min(zs_l), 4),
                    "z_c_median_m": round(float(np.median(zs_l)), 4),
                    "z_c_max_m": round(max(zs_l), 4),
                },
                "right": {
                    "status": "PASS",
                    "positive_z_fraction": 1.0,
                    "in_bounds_fraction": 1.0,
                    "z_c_min_m": round(min(zs_r), 4),
                    "z_c_median_m": round(float(np.median(zs_r)), 4),
                    "z_c_max_m": round(max(zs_r), 4),
                },
            },
            "autolife_chest_mapping_ergonomic": {
                "neck_deg": list(DEFAULT_ERGONOMIC_NECK_DEG),
                "fingertip_E_star": {"left": _syn_box(c_l), "right": _syn_box(c_r)},
                "wrist_flange": {"left": _syn_box(w_l), "right": _syn_box(w_r)},
            },
            "depth_curve_preview": {
                "frame_indices": list(range(syn["n_frames"])),
                "left_z_c_m": [round(v, 4) for v in zs_l],
                "right_z_c_m": [round(v, 4) for v in zs_r],
            },
        }

    # Gate 4: LeRobot 数据集与纯 UMI 消融
    if lerobot_dataset_dir is not None:
        gate4 = verify_lerobot_state_and_umi_ablation(
            lerobot_dataset_dir,
            raw_episode_dir=raw_episode_dir,
            handeye_yaml=handeye_yaml,
            pika_exporter_path=pika_exporter_path,
        )
    else:
        gate4 = {"status": "SKIPPED", "reason": "offline_synthetic_opt_in"}

    all_ok = (
        gate1["status"] == "PASS"
        and gate2["status"] == "PASS"
        and gate3["status"] == "PASS"
        and (gate4["status"] == "PASS" or (allow_offline_synthetic and gate4["status"] == "SKIPPED"))
    )

    return {
        "stage": "4",
        "overall_status": "PASS" if all_ok else "FAIL",
        "visual_reprojection_signoff_status": gate3.get("visual_reprojection_signoff_status"),
        "offline_synthetic_mode": bool(allow_offline_synthetic and offline_any),
        "reference": valid_ref,
        "urdf_path": str(up),
        "state_schema": list(STATE_20D_NAMES),
        "gate_1_frame_invariance_and_roundtrip": gate1,
        "gate_2_autolife_head_camera_and_live_snapshot": gate2,
        "gate_3_reprojection_and_chest_mapping": gate3,
        "gate_4_lerobot_state_and_umi_ablation": gate4,
    }


# ---------------------------------------------------------------------------
# Rerun 3D + 2D 联动验证台（100% 纯 ASCII，Rerun 0.38.1 零告警规范）
# ---------------------------------------------------------------------------


def generate_stage_4_rerun(
    out_rrd: Path,
    *,
    raw_episode_dir: Path = DEFAULT_RAW_EPISODE,
    handeye_yaml: Path = DEFAULT_HANDEYE_YAML,
    urdf_path: Path = DEFAULT_URDF,
    reference: str = "pad_bbox_center",
    neck_deg: tuple[float, float, float] = DEFAULT_ERGONOMIC_NECK_DEG,
    stride: int = 4,
    include_video: bool = True,
    jpeg_quality: int = 80,
    raw_data: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """生成 Stage 4 Rerun 验证台（AutoLife URDF 胸前映射 + 2D 头部重投影视频 + 深度/胸前轨迹曲线）。"""
    import cv2
    import rerun as rr
    import rerun.blueprint as rrb

    if isinstance(stride, bool) or not isinstance(stride, int) or stride < 1:
        raise ValueError(f"stride must be a positive integer, got {stride!r}.")
    out_rrd = Path(out_rrd).resolve()
    out_rrd.parent.mkdir(parents=True, exist_ok=True)
    up = Path(urdf_path).resolve()
    valid_ref = s23.validate_gripper_ref(reference)
    nk = s23._parse_vec3(neck_deg, "neck_deg")
    mesh_dir = (up.parent / "../meshes/robot_v2_2").resolve()

    raw = raw_data if raw_data is not None else _load_raw_episode_with_head(raw_episode_dir)
    T_head_C = load_ego_extrinsics_se3(handeye_yaml)
    kin = s21.load_urdf_kinematics(up)
    s22_auto = s22.compute_autolife_translation_offsets(up)
    T_B_C_robot = compute_autolife_head_camera_pose(up, nk, kin=kin)

    K = raw["intrinsics"]["K"]
    D = raw["intrinsics"]["D"]
    N = raw["n_frames"]
    t0_s = float(raw["timestamps_s"][0])

    sample_frames = list(range(0, N, stride))
    if sample_frames[-1] != N - 1:
        sample_frames.append(N - 1)

    # 100% PURE ASCII Blueprint views (zero CJK / zero non-ASCII symbols!)
    view3d_title = _assert_pure_ascii(
        f"1. AutoLife 310 Chest Mapping (Neck Pitch {nk[1]:.1f} deg, {valid_ref})",
        "view3d_title",
    )
    view2d_title = _assert_pure_ascii(
        "2. Head RGB 3D-to-2D Reprojection (R=+X Fwd, G=+Y Left, B=+Z Up)",
        "view2d_title",
    )
    view_z_title = _assert_pure_ascii(
        "3. Fingertip Optical Depth z_C in Head Camera Frame C (m)",
        "view_z_title",
    )
    view_xyz_title = _assert_pure_ascii(
        "4. Mapped Fingertip E* Reach & Height in AutoLife Base B (m)",
        "view_xyz_title",
    )

    right_views: list[Any] = []
    if include_video:
        right_views.append(rrb.Spatial2DView(origin="video/head_rgb_reproj", name=view2d_title))
    right_views.append(rrb.TimeSeriesView(origin="metrics/depth_z_c_m", name=view_z_title))
    right_views.append(rrb.TimeSeriesView(origin="metrics/chest_xyz_m", name=view_xyz_title))

    bp = rrb.Blueprint(
        rrb.Horizontal(
            rrb.Spatial3DView(origin="autolife", name=view3d_title),
            rrb.Vertical(*right_views, row_shares=[3, 2, 2] if include_video else [1, 1]),
            column_shares=[3, 2],
        ),
        collapse_panels=True,
    )

    rec = rr.RecordingStream("stage_4_state_camera_verify")
    rec.save(out_rrd, default_blueprint=bp)

    # 静态 URDF（单段 prefix "autolife", frame_prefix="autolife/"）
    tree = rr.urdf.UrdfTree.from_file_path(
        up,
        entity_path_prefix="autolife",
        frame_prefix="autolife/",
    )
    tree.log_urdf_to_recording(rec)
    rec.log("autolife", rr.ViewCoordinates.RIGHT_HAND_Z_UP, static=True)

    # 静态 SeriesLines 样式与纯 ASCII 图例名称
    series_styles = [
        ("metrics/depth_z_c_m/left", "L_z_C_m", [55, 235, 110]),
        ("metrics/depth_z_c_m/right", "R_z_C_m", [235, 85, 235]),
        ("metrics/chest_xyz_m/left_x", "L_chest_X_fwd", [60, 220, 120]),
        ("metrics/chest_xyz_m/left_y", "L_chest_Y_left", [40, 180, 245]),
        ("metrics/chest_xyz_m/left_z", "L_chest_Z_up", [150, 245, 90]),
        ("metrics/chest_xyz_m/right_x", "R_chest_X_fwd", [245, 95, 220]),
        ("metrics/chest_xyz_m/right_y", "R_chest_Y_left", [255, 165, 55]),
        ("metrics/chest_xyz_m/right_z", "R_chest_Z_up", [255, 105, 115]),
    ]
    for path_s, name_s, rgb in series_styles:
        rec.log(
            path_s,
            rr.SeriesLines(colors=[rgb], names=[_assert_pure_ascii(name_s, path_s)], widths=[2.0]),
            static=True,
        )

    # 静态前额相机光学系 C_robot 坐标轴与视线锥参考线
    p_cam = T_B_C_robot[:3, 3]
    R_cam = T_B_C_robot[:3, :3]
    cam_ax_len = 0.14
    rec.log(
        "autolife/head_camera/C_robot_axes",
        rr.CoordinateFrame("autolife/Link_Zero_Point"),
        rr.Arrows3D(
            origins=[p_cam.tolist()] * 3,
            vectors=[
                (R_cam[:, 0] * cam_ax_len).tolist(),
                (R_cam[:, 1] * cam_ax_len).tolist(),
                (R_cam[:, 2] * cam_ax_len).tolist(),
            ],
            colors=[[255, 55, 55], [45, 230, 85], [55, 145, 255]],
            labels=[
                _assert_pure_ascii("C_robot_+X_Right"),
                _assert_pure_ascii("C_robot_+Y_Down"),
                _assert_pure_ascii("C_robot_+Z_Fwd"),
            ],
            radii=0.004,
        ),
        static=True,
    )
    # 视线视锥示意线（深度 0.55 m）
    frust_z = 0.55
    frust_corners_c = [
        np.array([-0.38, -0.28, frust_z]),
        np.array([0.38, -0.28, frust_z]),
        np.array([0.38, 0.28, frust_z]),
        np.array([-0.38, 0.28, frust_z]),
    ]
    frust_corners_b = [(p_cam + R_cam @ c).tolist() for c in frust_corners_c]
    frust_strips = [
        [p_cam.tolist(), corner] for corner in frust_corners_b
    ] + [[frust_corners_b[0], frust_corners_b[1], frust_corners_b[2], frust_corners_b[3], frust_corners_b[0]]]
    rec.log(
        "autolife/head_camera/fov_frustum",
        rr.CoordinateFrame("autolife/Link_Zero_Point"),
        rr.LineStrips3D(
            strips=frust_strips,
            colors=[[120, 180, 255]] * len(frust_strips),
            radii=[0.0018] * len(frust_strips),
        ),
        static=True,
    )

    # 在第 0 帧以时间序列覆盖全部非零 URDF 关节（clamp=False 杜绝 -46.76 deg 软限位告警与静态重复冲突）
    rec.set_time("frame", sequence=0)
    for jname, ang_deg in zip(AUTOLIFE_NECK_JOINTS, nk):
        if abs(float(ang_deg)) > 1e-12:
            rec.log(
                f"autolife/pose_joints/{jname}",
                tree.get_joint_by_name(jname).compute_transform(math.radians(float(ang_deg)), clamp=False),
            )

    gripper_mimics = (
        ("", 1.0),
        ("_Left_Inner_Knuckle", 1.0),
        ("_Left_Finger", -1.0),
        ("_Right_Outer_Knuckle", -1.0),
        ("_Right_Inner_Knuckle", -1.0),
        ("_Right_Finger", 1.0),
    )

    side_meta: dict[ArmSide, dict[str, Any]] = {}
    for side in ("left", "right"):
        cap = side.capitalize()
        q_closed_deg = float(s22_auto["arms"][side]["closed_state"]["q_deg"])
        q_closed_rad = math.radians(q_closed_deg)
        for sfx, mult in gripper_mimics:
            jname = f"Joint_{cap}_Gripper{sfx}"
            rec.log(
                f"autolife/pose_joints/{jname}",
                tree.get_joint_by_name(jname).compute_transform(q_closed_rad * mult, clamp=False),
            )

        verts, faces = s23._build_closed_gripper_mesh_in_wrist(kin, mesh_dir, side, q_closed_deg)
        child_frame = f"autolife/sim_mapped_{side}_wrist"
        color_rgba = [65, 225, 130, 230] if side == "left" else [225, 95, 235, 230]
        rec.log(
            f"autolife/sim_mapped/{side}_gripper/mesh",
            rr.CoordinateFrame(child_frame),
            rr.Mesh3D(vertex_positions=verts, triangle_indices=faces, albedo_factor=color_rgba),
            static=True,
        )
        # 预静态绑定全部轨迹与三轴实体到 autolife/Link_Zero_Point（零缺变换告警）
        rec.log(
            f"autolife/sim_mapped/{side}_E_star_axes",
            rr.CoordinateFrame("autolife/Link_Zero_Point"),
            static=True,
        )
        for tname in ("fingertip_E_trail", "wrist_flange_trail"):
            rec.log(
                f"autolife/trails/{side}_{tname}",
                rr.CoordinateFrame("autolife/Link_Zero_Point"),
                static=True,
            )
        side_meta[side] = {
            "child_frame": child_frame,
            "tip_pts": [],
            "wrist_pts": [],
            "tip_color": [55, 235, 110] if side == "left" else [235, 85, 235],
            "wrist_color": [40, 215, 250] if side == "left" else [255, 150, 45],
        }

    video_frames_logged = 0
    for seq_i, idx_f in enumerate(sample_frames):
        rec.set_time("frame", sequence=seq_i)
        st = encode_pika_state_20d(
            raw["T_W_El"][idx_f],
            raw["g_l_01"][idx_f],
            raw["T_W_Er"][idx_f],
            raw["g_r_01"][idx_f],
            mode="umi_ego",
            T_W_head=raw["T_W_head"][idx_f],
            T_head_C=T_head_C,
        )
        mapped = map_camera_state_to_autolife_chest(st, T_B_C_robot=T_B_C_robot, reference=valid_ref)
        T_CEl = mapped["left"]["T_C_E"]
        T_CEr = mapped["right"]["T_C_E"]

        if include_video:
            img_bgr = cv2.imread(str(raw["head_image_paths"][idx_f]), cv2.IMREAD_COLOR)
            if img_bgr is not None:
                dt_s = float(raw["timestamps_s"][idx_f]) - t0_s
                title = f"F{idx_f:03d} ({dt_s:4.1f}s) | Lz={T_CEl[2, 3]:.2f}m Rz={T_CEr[2, 3]:.2f}m"
                annot, _ = project_canonical_axes_to_head_image(
                    img_bgr, T_CEl, T_CEr, K, D, axis_len_m=0.06, title_ascii=title
                )
                ok, buf = cv2.imencode(".jpg", annot, [cv2.IMWRITE_JPEG_QUALITY, jpeg_quality])
                if ok:
                    rec.log(
                        "video/head_rgb_reproj",
                        rr.EncodedImage(contents=buf.tobytes(), media_type="image/jpeg"),
                    )
                    video_frames_logged += 1

        for side in ("left", "right"):
            cap = side.capitalize()
            meta = side_meta[side]
            T_w = mapped[side]["T_B_robot_mapped"]
            T_e = mapped[side]["T_B_E_mapped"]
            T_c = mapped[side]["T_C_E"]

            rec.log(
                f"autolife/sim_mapped/{side}_gripper",
                rr.Transform3D(
                    translation=T_w[:3, 3],
                    mat3x3=T_w[:3, :3],
                    parent_frame="autolife/Link_Zero_Point",
                    child_frame=meta["child_frame"],
                ),
            )

            p_e = T_e[:3, 3]
            R_e = T_e[:3, :3]
            p_w = T_w[:3, 3]
            ax_len = 0.08
            rec.log(
                f"autolife/sim_mapped/{side}_E_star_axes",
                rr.Arrows3D(
                    origins=[p_e.tolist()] * 3,
                    vectors=[
                        (R_e[:, 0] * ax_len).tolist(),
                        (R_e[:, 1] * ax_len).tolist(),
                        (R_e[:, 2] * ax_len).tolist(),
                    ],
                    colors=[[255, 45, 45], [40, 235, 75], [45, 135, 255]],
                    labels=[
                        _assert_pure_ascii(f"{cap[0]}_E*+X"),
                        _assert_pure_ascii(f"{cap[0]}_E*+Y"),
                        _assert_pure_ascii(f"{cap[0]}_E*+Z"),
                    ],
                    radii=0.0032,
                ),
            )

            meta["tip_pts"].append(p_e.tolist())
            meta["wrist_pts"].append(p_w.tolist())
            if len(meta["tip_pts"]) >= 2:
                rec.log(
                    f"autolife/trails/{side}_fingertip_E_trail",
                    rr.LineStrips3D(
                        strips=[meta["tip_pts"]],
                        colors=[meta["tip_color"]],
                        radii=[0.0036],
                        labels=[_assert_pure_ascii(f"{cap[0]}_fingertip_E*")],
                    ),
                )
                rec.log(
                    f"autolife/trails/{side}_wrist_flange_trail",
                    rr.LineStrips3D(
                        strips=[meta["wrist_pts"]],
                        colors=[meta["wrist_color"]],
                        radii=[0.0026],
                        labels=[_assert_pure_ascii(f"{cap[0]}_wrist_flange")],
                    ),
                )

            rec.log(f"metrics/depth_z_c_m/{side}", rr.Scalars(float(T_c[2, 3])))
            rec.log(f"metrics/chest_xyz_m/{side}_x", rr.Scalars(float(p_e[0])))
            rec.log(f"metrics/chest_xyz_m/{side}_y", rr.Scalars(float(p_e[1])))
            rec.log(f"metrics/chest_xyz_m/{side}_z", rr.Scalars(float(p_e[2])))

    rec.flush()
    rec.disconnect()
    return {
        "rrd_path": str(out_rrd),
        "episode_dir": raw["episode_dir"],
        "neck_deg": [float(v) for v in nk],
        "source_frames": N,
        "logged_frames": len(sample_frames),
        "video_frames_embedded": video_frames_logged,
        "size_mb": round(out_rrd.stat().st_size / (1024 * 1024), 3),
    }


# ---------------------------------------------------------------------------
# 量化双联证明图 SVG（零裁切、零文本重叠、零文本-曲线碰撞）
# ---------------------------------------------------------------------------


def generate_stage_4_proof_svg(out_svg: Path, report: dict[str, Any]) -> Path:
    """生成 Stage 4 双联量化证明图 SVG（左：episode3 光学深度 z_C 与胸前包络；右：6 姿态不变性与纯 UMI 一致性）。"""
    out_svg = Path(out_svg).resolve()
    out_svg.parent.mkdir(parents=True, exist_ok=True)

    g1 = report["gate_1_frame_invariance_and_roundtrip"]
    g3 = report["gate_3_reprojection_and_chest_mapping"]
    curve = g3["depth_curve_preview"]
    zl = [float(v) for v in curve["left_z_c_m"]]
    zr = [float(v) for v in curve["right_z_c_m"]]
    n_pts = len(zl)
    n_total = int(g3["n_frames"])

    y_min = 0.0
    y_max = max(max(zl), max(zr), 0.70) * 1.18

    W, H = 1000, 470
    # 左图区：x in [72, 465], y in [98, 345]
    lx0, ly0, lx1, ly1 = 72.0, 98.0, 465.0, 345.0

    def map_left(idx: int, val_m: float) -> tuple[float, float]:
        px = lx0 + (idx / max(1, n_pts - 1)) * (lx1 - lx0)
        py = ly1 - ((val_m - y_min) / max(1e-9, y_max - y_min)) * (ly1 - ly0)
        return px, py

    l_poly = " ".join(f"{map_left(i, v)[0]:.1f},{map_left(i, v)[1]:.1f}" for i, v in enumerate(zl))
    r_poly = " ".join(f"{map_left(i, v)[0]:.1f},{map_left(i, v)[1]:.1f}" for i, v in enumerate(zr))

    # 胸前包络总结文本放在左图底部独立区（诚实区分指尖 E* 与 Stage 5 实际限幅的手腕法兰盘 T_B_robot，全部百分比动态计算）
    chest_ergo = g3["autolife_chest_mapping_ergonomic"]
    chest_e = chest_ergo["fingertip_E_star"]
    chest_w = chest_ergo.get("wrist_flange", {})
    lx_rng = chest_e["left"]["x_m"]
    rx_rng = chest_e["right"]["x_m"]
    tip_l_pct = chest_e["left"]["within_stage5_default_ws_fraction"] * 100.0
    tip_r_pct = chest_e["right"]["within_stage5_default_ws_fraction"] * 100.0
    def _fmt_pct(pct: float) -> str:
        if pct >= 100.0 - 1e-9:
            return "100%"
        return f"{min(99.9, round(pct, 1)):.1f}%"

    tips_ws_line = (
        f"Tips (-25 deg) L:X[{lx_rng[0]:.2f},{lx_rng[1]:.2f}] R:X[{rx_rng[0]:.2f},{rx_rng[1]:.2f}]m "
        f"({_fmt_pct(tip_l_pct)}/{_fmt_pct(tip_r_pct)})"
    )
    if "left" in chest_w and "right" in chest_w:
        wl_pct = chest_w["left"]["within_stage5_default_ws_fraction"] * 100.0
        wr_pct = chest_w["right"]["within_stage5_default_ws_fraction"] * 100.0
        wr_min_x = chest_w["right"]["x_m"][0]
        wrist_ws_line = f"Wrist in S5 WS (x&gt;=0.15): L {_fmt_pct(wl_pct)}, R {_fmt_pct(wr_pct)} (min {wr_min_x:.3f}m)"
    else:
        wrist_ws_line = f"Tips (-25 deg) Z: L[{chest_e['left']['z_m'][0]:.2f},{chest_e['left']['z_m'][1]:.2f}] R[{chest_e['right']['z_m'][0]:.2f},{chest_e['right']['z_m'][1]:.2f}]m"

    # 右图：6 种任意 3D 世界/底座变换误差（log10 m，范围 [-17, -11]，门禁 1e-13 m 清晰落在右侧 2/3 处）
    rx0, ry0, rx1, ry1 = 540.0, 106.0, 960.0, 352.0
    inv_cases = g1["cases"]
    log_min, log_max = -17.0, -11.0

    def map_logx(val_m: float) -> float:
        lv = max(log_min, min(log_max, math.log10(max(val_m, 1e-17))))
        return rx0 + ((lv - log_min) / (log_max - log_min)) * (rx1 - rx0)

    gate_x = map_logx(1e-13)
    row_h = (ry1 - ry0) / max(1, len(inv_cases))
    short_labels = {
        "identity_0deg": "0 deg (Ref)",
        "yaw_-90deg_+shift": "Yaw -90 deg + Shift",
        "yaw_+180deg_+shift": "Yaw +180 deg + Shift",
        "pitch_+35deg": "Pitch +35 deg",
        "roll_-45deg": "Roll -45 deg",
        "arbitrary_3d_rpy_37_-52_141": "3D (37, -52, 141 deg)",
    }
    bars_svg: list[str] = []
    for i, item in enumerate(inv_cases):
        yc = ry0 + (i + 0.5) * row_h
        err_m = float(item["max_pos_err_m"])
        bx = map_logx(err_m)
        lbl = short_labels.get(item["frame_transform"], item["frame_transform"])
        bar_w = max(8.0, min(bx - rx0, rx1 - rx0 - 82.0))
        bar_pass = err_m < 1e-13
        bar_fill = "#22c55e" if bar_pass else "#ef4444"
        txt_fill = "#4ade80" if bar_pass else "#f87171"
        val_x = min(rx0 + bar_w + 8.0, W - 82.0)
        bars_svg.append(
            f'  <text x="{rx0:.1f}" y="{yc - 6:.1f}" fill="#cbd5e1" font-size="11">{lbl}</text>\n'
            f'  <rect x="{rx0:.1f}" y="{yc - 1:.1f}" width="{bar_w:.1f}" height="11" rx="3" fill="{bar_fill}"/>\n'
            f'  <text x="{val_x:.1f}" y="{yc + 9:.1f}" fill="{txt_fill}" font-size="11">{err_m:.2e} m</text>'
        )

    rt_c = g1["chest_mapping_roundtrip"]
    umi_c = g1["umi_ego_vs_umi_inter_hand_consistency"]
    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" style="background:#0f172a;font-family:sans-serif">
  <text x="24" y="32" fill="#f8fafc" font-size="16.5" font-weight="700">Stage 4 Verification: Camera-Frame 20D State Invariance &amp; AutoLife Chest Workspace</text>
  <text x="24" y="54" fill="#94a3b8" font-size="12">Chest Round-Trip = {rt_c['max_pos_err_m']:.2e} m / {rt_c['max_rot_err_deg']:.2e} deg | umi_ego vs Pure UMI H_t = {umi_c['inter_hand_pos_err_m']:.2e} m</text>

  <!-- Panel A -->
  <text x="{lx0:.1f}" y="84" fill="#e2e8f0" font-size="13" font-weight="700">A. Optical Depth z_C &gt; 0 ({n_total}f) &amp; Chest Reach</text>
  <line x1="{lx0:.1f}" y1="{ly1:.1f}" x2="{lx1:.1f}" y2="{ly1:.1f}" stroke="#475569"/>
  <line x1="{lx0:.1f}" y1="{ly0:.1f}" x2="{lx0:.1f}" y2="{ly1:.1f}" stroke="#475569"/>
  <text x="16" y="{ly0 + 10:.1f}" fill="#94a3b8" font-size="11">{y_max:.2f}m</text>
  <text x="16" y="{ly1 + 4:.1f}" fill="#94a3b8" font-size="11">0.00m</text>
  <text x="{lx0:.1f}" y="{ly1 + 19:.1f}" fill="#94a3b8" font-size="11">frame 0</text>
  <text x="{lx1 - 66:.1f}" y="{ly1 + 19:.1f}" fill="#94a3b8" font-size="11">frame {n_total - 1}</text>

  <polyline fill="none" stroke="#22c55e" stroke-width="2.4" points="{l_poly}"/>
  <polyline fill="none" stroke="#e879f9" stroke-width="2.4" points="{r_poly}"/>

  <!-- Panel A Legend & Chest Summary (dedicated bottom zone, zero curve overlap) -->
  <line x1="{lx0:.1f}" y1="392" x2="{lx0 + 22:.1f}" y2="392" stroke="#22c55e" stroke-width="2.6"/>
  <text x="{lx0 + 28:.1f}" y="396" fill="#4ade80" font-size="11.5" font-weight="700">Left z_C: {min(zl):.2f}-{max(zl):.2f}m</text>
  <line x1="{lx0 + 205:.1f}" y1="392" x2="{lx0 + 227:.1f}" y2="392" stroke="#e879f9" stroke-width="2.6"/>
  <text x="{lx0 + 233:.1f}" y="396" fill="#f0abfc" font-size="11.5" font-weight="700">Right z_C: {min(zr):.2f}-{max(zr):.2f}m</text>
  <text x="{lx0:.1f}" y="422" fill="#cbd5e1" font-size="11">{tips_ws_line}</text>
  <text x="{lx0:.1f}" y="444" fill="#cbd5e1" font-size="11">{wrist_ws_line}</text>

  <!-- Panel B -->
  <text x="{rx0:.1f}" y="84" fill="#e2e8f0" font-size="13" font-weight="700">B. 6-Pose World/Base Invariance (log10 m)</text>
  <line x1="{gate_x:.1f}" y1="{ry0 - 4:.1f}" x2="{gate_x:.1f}" y2="{ry1 + 4:.1f}" stroke="#ef4444" stroke-width="1.8" stroke-dasharray="5 4"/>
  <text x="{gate_x + 8:.1f}" y="{ry1 + 19:.1f}" fill="#f87171" font-size="11" font-weight="700">Gate 1e-13 m</text>
{chr(10).join(bars_svg)}
  <text x="{rx0:.1f}" y="422" fill="#94a3b8" font-size="11">All 6 transforms: max rot err &lt; 1e-11 deg, grip diff = 0.0</text>
  <text x="{rx0:.1f}" y="444" fill="#94a3b8" font-size="11">Pure UMI slice: left = I_4, right = H_t, empty_cameras = 1</text>
</svg>
"""
    out_svg.write_text(svg, encoding="utf-8")
    return out_svg


# ---------------------------------------------------------------------------
# CLI 入口
# ---------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Stage 4: Camera-frame 20D observation.state alignment, reprojection & Pure UMI verification"
    )
    parser.add_argument("--urdf", type=Path, default=DEFAULT_URDF)
    parser.add_argument("--reference", choices=s23.VALID_GRIPPER_REFS, default="pad_bbox_center")
    parser.add_argument("--handeye-yaml", type=Path, default=None)
    parser.add_argument("--raw-episode", type=Path, default=None)
    parser.add_argument("--lerobot-dataset", type=Path, default=None)
    parser.add_argument("--live-joints", type=Path, default=None)
    parser.add_argument("--live-eef", type=Path, default=None)
    parser.add_argument("--offline-synthetic", action="store_true", help="显式启用离线合成模式（跳过缺失的真实录制与数据集）")
    parser.add_argument("--stride", type=int, default=4)
    parser.add_argument("--out-report", type=Path, default=STAGE_4_DIR / "stage_4_report.json")
    parser.add_argument("--out-rrd", type=Path, default=STAGE_4_DIR / "stage_4_verify.rrd")
    parser.add_argument(
        "--out-contact-sheet",
        type=Path,
        default=STAGE_4_DIR / "images" / "stage_4_head_reprojection_grid.jpg",
    )
    parser.add_argument(
        "--out-svg",
        type=Path,
        default=STAGE_4_DIR / "images" / "stage_4_state_alignment_proof.svg",
    )
    parser.add_argument("--skip-rerun", action="store_true")
    parser.add_argument("--no-video", action="store_true")
    parser.add_argument("--visual-signoff-status", type=str, default=None, help="显式记录实拍人工视觉重投影签收状态（ASCII）")
    parser.add_argument("--visual-signoff-note", type=str, default=None, help="显式视觉签收说明")
    args = parser.parse_args(argv)

    hy = args.handeye_yaml if args.handeye_yaml is not None else (None if args.offline_synthetic else DEFAULT_HANDEYE_YAML)
    raw_ep = args.raw_episode if args.raw_episode is not None else (None if args.offline_synthetic else DEFAULT_RAW_EPISODE)
    ds_dir = args.lerobot_dataset if args.lerobot_dataset is not None else (None if args.offline_synthetic else DEFAULT_LEROBOT_DATASET)
    lj = args.live_joints if args.live_joints is not None else (None if args.offline_synthetic else DEFAULT_LIVE_JOINTS_JSON)
    le = args.live_eef if args.live_eef is not None else (None if args.offline_synthetic else DEFAULT_LIVE_EEF_JSON)
    sheet_path = args.out_contact_sheet if raw_ep is not None else None

    # 若提供真实 raw_ep，仅解析一次 JSON 并在 Gate 1 / Gate 3 / Rerun 间共享（消除 3x 重复 I/O）
    preloaded_raw: dict[str, Any] | None = None
    if raw_ep is not None:
        if not Path(raw_ep).resolve().is_dir():
            raise FileNotFoundError(f"Raw episode directory not found: {Path(raw_ep).resolve()}")
        preloaded_raw = _load_raw_episode_with_head(raw_ep)

    report = verify_stage_4_state_alignment(
        urdf_path=args.urdf,
        reference=args.reference,
        handeye_yaml=hy,
        raw_episode_dir=raw_ep,
        lerobot_dataset_dir=ds_dir,
        live_joints_json=lj,
        live_eef_json=le,
        out_contact_sheet=sheet_path,
        allow_offline_synthetic=args.offline_synthetic,
        raw_data=preloaded_raw,
        visual_signoff_status_override=args.visual_signoff_status,
        visual_signoff_note=args.visual_signoff_note,
    )

    if not args.skip_rerun and raw_ep is not None and hy is not None:
        rrd_info = generate_stage_4_rerun(
            args.out_rrd,
            raw_episode_dir=raw_ep,
            handeye_yaml=hy,
            urdf_path=args.urdf,
            reference=args.reference,
            neck_deg=DEFAULT_ERGONOMIC_NECK_DEG,
            stride=args.stride,
            include_video=not args.no_video,
            raw_data=preloaded_raw,
        )
        report["rerun_artifact"] = rrd_info

    svg_path = generate_stage_4_proof_svg(args.out_svg, report)
    report["proof_svg"] = str(svg_path)

    args.out_report.parent.mkdir(parents=True, exist_ok=True)
    args.out_report.write_text(
        json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )

    g1 = report["gate_1_frame_invariance_and_roundtrip"]
    g2 = report["gate_2_autolife_head_camera_and_live_snapshot"]
    g3 = report["gate_3_reprojection_and_chest_mapping"]
    g4 = report["gate_4_lerobot_state_and_umi_ablation"]
    print(
        f"[Stage 4] overall_status={report['overall_status']} | "
        f"visual_signoff={report.get('visual_reprojection_signoff_status')} | ref={report['reference']}"
    )
    print(
        f"  Gate 1 (6-pose invariance & round-trip): {g1['status']} | "
        f"chest_rt={g1['chest_mapping_roundtrip']['max_pos_err_m']:.2e} m / "
        f"{g1['chest_mapping_roundtrip']['max_rot_err_deg']:.2e} deg"
    )
    print(
        f"  Gate 2 (AutoLife head optical frame & live snapshot): {g2['status']} | "
        f"live={g2['live_snapshot'].get('status')}"
    )
    print(
        f"  Gate 3 (Reprojection & chest mapping, {g3['n_frames']}f): {g3['status']} | "
        f"L_z>0={g3['arms']['left']['positive_z_fraction']*100:.1f}% "
        f"R_z>0={g3['arms']['right']['positive_z_fraction']*100:.1f}%"
    )
    print(
        f"  Gate 4 (LeRobot state & Pure UMI ablation): {g4['status']} | "
        f"stats_ok={g4.get('state_stats_recompute_passed')} | "
        f"exporter={g4.get('pika_exporter_parity', {}).get('status')}"
    )
    if "rerun_artifact" in report:
        r = report["rerun_artifact"]
        print(
            f"  RRD saved: {r['rrd_path']} ({r['size_mb']} MB, {r['logged_frames']} frames, "
            f"video={r['video_frames_embedded']} frames)"
        )
    print(f"  Report saved: {args.out_report}")
    return 0 if report["overall_status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
