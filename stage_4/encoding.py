"""Stage 4 编码核心：手眼外参/内参加载、20D 状态编解码、AutoLife 额头相机 FK 与 2D 重投影。

本模块只承载纯几何/状态编码原语与 Stage 4 共享常量（复用 ``common/`` 单一真源）：
- 外参与内参严格加载：``load_ego_extrinsics_se3``、``load_camera_intrinsics``；
- 20D 状态编解码：``encode_pika_state_20d``、``unpack_state_20d``、``encode_autolife_state_20d``、
  ``encode_robot_observation_state_20d``；
- AutoLife 前额光学系 FK 与跨本体胸前映射：``compute_autolife_head_camera_pose``、
  ``map_camera_state_to_autolife_chest``；
- 针孔 + 畸变 3D→2D 视觉重投影：``project_canonical_axes_to_head_image``。
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from common.action import parse_gripper_01
from common.autolife import AUTOLIFE_R_LINK_FROM_OPTICAL
from common.contract import (
    ACTION_20D_NAMES,
    EXPECTED_CAMERA_FEATURE_MAP_BY_MODE,
    EXPECTED_CHUNK_STATS_SCHEMA,
    EXPECTED_EMPTY_CAMERAS_BY_MODE,
    EXPECTED_ROTATION_6D_ORDER,
    EXPECTED_STATE_FORMAT_BY_MODE,
    STATE_20D_NAMES,
    StateMode,
    VALID_STATE_MODES,
)
from common.geometry import (
    as_float_array,
    geodesic_angle_deg,
    quat_xyzw_to_rotmat,
    reject_booleans,
)
from common.paths import (
    EXP_ROOT,
    HANDEYE_YAML,
    LIVE_SNAPSHOT_EEF_JSON,
    LIVE_SNAPSHOT_JOINTS_JSON,
    artifacts_dir,
)
from stage_2 import orientation as s21
from stage_2 import se3_alignment as s23
from stage_3 import action_delta as s3

# ---------------------------------------------------------------------------
# Stage 4 共享路径与物理常量（复用 common/ 单一真源）
# ---------------------------------------------------------------------------

ARTIFACTS_DIR = artifacts_dir("stage_4")
STAGE_4_DIR = Path(__file__).resolve().parent
STAGE_2_DIR = EXP_ROOT / "stage_2"
STAGE_3_DIR = EXP_ROOT / "stage_3"

ArmSide = s21.ArmSide

DEFAULT_URDF = s23.DEFAULT_URDF
DEFAULT_PIKA_MAX_OPEN_M = s3.DEFAULT_PIKA_MAX_OPEN_M
DEFAULT_RAW_EPISODE = s3.DEFAULT_RAW_EPISODE
DEFAULT_LEROBOT_DATASET = s3.DEFAULT_LEROBOT_DATASET
DEFAULT_PIKA_EXPORTER = s3.DEFAULT_PIKA_EXPORTER
DEFAULT_STAGE_5_SAFETY = s3.DEFAULT_STAGE_5_SAFETY
DEFAULT_HANDEYE_YAML = HANDEYE_YAML
DEFAULT_LIVE_JOINTS_JSON = LIVE_SNAPSHOT_JOINTS_JSON
DEFAULT_LIVE_EEF_JSON = LIVE_SNAPSHOT_EEF_JSON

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
R_LINK_FROM_OPTICAL: np.ndarray = AUTOLIFE_R_LINK_FROM_OPTICAL

# Stage 5 SafetyConfig 默认安全工作空间边界（Link_Zero_Point, 米）
STAGE5_DEFAULT_WS_MIN_M: tuple[float, float, float] = (0.15, -0.60, 0.45)
STAGE5_DEFAULT_WS_MAX_M: tuple[float, float, float] = (0.70, 0.60, 1.30)


# ---------------------------------------------------------------------------
# 内部基础校验与打包工具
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
        raise ValueError(
            f"{name} must be pure ASCII for Rerun/OpenCV rendering; found non-ASCII chars {bad!r} in {text!r}."
        )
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
    gl, _ = parse_gripper_01(g_l_01, "g_l_01", clip=clip_gripper)
    gr, _ = parse_gripper_01(g_r_01, "g_r_01", clip=clip_gripper)
    out = np.empty(20, dtype=np.float64)
    out[0:9] = p_l
    out[9] = gl
    out[10:19] = p_r
    out[19] = gr
    return out


# ---------------------------------------------------------------------------
# 手眼外参与相机内参严格加载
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
        reject_booleans(entry["quaternion_xyzw"], f"{key}.quaternion_xyzw")
        R_q = quat_xyzw_to_rotmat(entry["quaternion_xyzw"])
        r_diff = float(geodesic_angle_deg(R_q, T[:3, :3]))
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
    reject_booleans(K_raw, "K")
    reject_booleans(D_raw, "D")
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


# ---------------------------------------------------------------------------
# 双端 20D State 编解码、AutoLife 额头相机 FK 与胸前映射
# ---------------------------------------------------------------------------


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
    arr = as_float_array(state_20d, (20,), "state_20d")
    T_l = s3.pose9d_col_major_to_se3(arr[0:9], eps=eps)
    g_l, _ = parse_gripper_01(arr[9], "left_gripper", clip=clip_gripper)
    T_r = s3.pose9d_col_major_to_se3(arr[10:19], eps=eps)
    g_r, _ = parse_gripper_01(arr[19], "right_gripper", clip=clip_gripper)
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
    T_B_wl = s23.make_se3(quat_xyzw_to_rotmat(obs.left_quat_xyzw), obs.left_pos)
    T_B_wr = s23.make_se3(quat_xyzw_to_rotmat(obs.right_quat_xyzw), obs.right_pos)
    g_l, _ = parse_gripper_01(obs.left_gripper_01, "obs.left_gripper_01", clip=clip_gripper)
    g_r, _ = parse_gripper_01(obs.right_gripper_01, "obs.right_gripper_01", clip=clip_gripper)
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


# ---------------------------------------------------------------------------
# 针孔 + 畸变 3D→2D 头部图像重投影
# ---------------------------------------------------------------------------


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

    Km = as_float_array(K, (3, 3), "K")
    reject_booleans(D, "D")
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


__all__ = [
    "ACTION_20D_NAMES",
    "ARTIFACTS_DIR",
    "AUTOLIFE_NECK_JOINTS",
    "ArmSide",
    "DEFAULT_BASE_LINK",
    "DEFAULT_CAMERA_LINK",
    "DEFAULT_ERGONOMIC_NECK_DEG",
    "DEFAULT_HANDEYE_YAML",
    "DEFAULT_LEROBOT_DATASET",
    "DEFAULT_LIVE_EEF_JSON",
    "DEFAULT_LIVE_JOINTS_JSON",
    "DEFAULT_PIKA_EXPORTER",
    "DEFAULT_PIKA_MAX_OPEN_M",
    "DEFAULT_RAW_EPISODE",
    "DEFAULT_STAGE_5_SAFETY",
    "DEFAULT_URDF",
    "EXPECTED_CAMERA_FEATURE_MAP_BY_MODE",
    "EXPECTED_CHUNK_STATS_SCHEMA",
    "EXPECTED_EMPTY_CAMERAS_BY_MODE",
    "EXPECTED_ROTATION_6D_ORDER",
    "EXPECTED_STATE_FORMAT_BY_MODE",
    "R_LINK_FROM_OPTICAL",
    "STAGE5_DEFAULT_WS_MAX_M",
    "STAGE5_DEFAULT_WS_MIN_M",
    "STAGE_2_DIR",
    "STAGE_3_DIR",
    "STAGE_4_DIR",
    "STATE_20D_NAMES",
    "StateMode",
    "VALID_STATE_MODES",
    "compute_autolife_head_camera_pose",
    "encode_autolife_state_20d",
    "encode_pika_state_20d",
    "encode_robot_observation_state_20d",
    "load_camera_intrinsics",
    "load_ego_extrinsics_se3",
    "map_camera_state_to_autolife_chest",
    "project_canonical_axes_to_head_image",
    "unpack_state_20d",
]
