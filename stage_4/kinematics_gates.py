"""Stage 4 运动学与参考系门禁：原始/合成序列加载、Gate 1 参考系不变性与 Gate 2 真机快照 FK 核验。

- 序列加载：``_load_raw_episode_with_head``（按头摄 30Hz 时间轴最近邻对齐）、``_build_synthetic_pika_sequence``；
- Gate 1：``verify_frame_invariance_and_roundtrip``（6 姿态刚体变换不变性 + 胸前映射往返 + 纯 UMI 相对位姿一致）；
- Gate 2：``verify_autolife_head_camera_and_live_snapshot``（前额相机 ``R_z(+90 deg)``、免软限位 ``-46.763 deg`` FK、
  独立 ``head_pose`` 核验及 Stage 5 ``RobotObservation`` 逐字段对齐）。
"""

from __future__ import annotations

import contextlib
import importlib
import json
import math
from pathlib import Path
import sys
from typing import Any, Iterator

import numpy as np

from common.geometry import (
    geodesic_angle_deg,
    quat_xyzw_to_rotmat,
    rpy_to_rotmat,
    so3_orthogonality_metrics,
)
from common.paths import EXP_ROOT
from stage_2 import orientation as s21
from stage_2 import se3_alignment as s23
from stage_3 import action_delta as s3
from stage_4 import encoding as enc

# ---------------------------------------------------------------------------
# 原始录制与合成序列加载
# ---------------------------------------------------------------------------


def _load_raw_episode_with_head(
    episode_dir: Path,
    *,
    T_pika_l_E: np.ndarray | None = None,
    T_pika_r_E: np.ndarray | None = None,
    max_open_m: float = enc.DEFAULT_PIKA_MAX_OPEN_M,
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

    intr = enc.load_camera_intrinsics(ep_dir / "camera/color/pikaDepthCamera_h/config.json")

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
        R_h = rpy_to_rotmat(0.05 * math.sin(t), 0.08 * math.cos(t), 0.12 * math.sin(0.5 * t))
        T_Wh = s23.make_se3(R_h, [0.05 * math.sin(t), 0.03 * math.cos(t), 1.50])
        T_WC = T_Wh @ T_head_C
        # 直接在相机前方合理深度（0.45~0.60 m）生成平滑双手 E* 位姿，再转回世界系
        p_c_l = np.array([-0.14 + 0.06 * math.sin(t), 0.06 + 0.04 * math.cos(t), 0.52 + 0.06 * math.sin(1.5 * t)])
        p_c_r = np.array([0.14 - 0.06 * math.cos(t), 0.09 + 0.04 * math.sin(t), 0.49 + 0.05 * math.cos(1.5 * t)])
        R_c_l = rpy_to_rotmat(0.2 * math.sin(t), 0.3 * math.cos(t), 0.4 * math.sin(0.7 * t))
        R_c_r = rpy_to_rotmat(-0.2 * math.cos(t), 0.25 * math.sin(t), -0.35 * math.cos(0.7 * t))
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
    urdf_path: Path = enc.DEFAULT_URDF,
    reference: str = "pad_bbox_center",
) -> dict[str, Any]:
    """门禁 1：验证 6 组任意 3D 外部参考系变换下 umi_ego 与 umi 20D state 严格不变，且胸前映射往返精确。"""
    valid_ref = s23.validate_gripper_ref(reference)
    kin = s21.load_urdf_kinematics(Path(urdf_path).resolve())
    T_B_C_ergo = enc.compute_autolife_head_camera_pose(urdf_path, enc.DEFAULT_ERGONOMIC_NECK_DEG, kin=kin)

    base_ego = enc.encode_pika_state_20d(
        T_W_El, g_l_01, T_W_Er, g_r_01, mode="umi_ego", T_W_head=T_W_head, T_head_C=T_head_C
    )
    base_umi = enc.encode_pika_state_20d(T_W_El, g_l_01, T_W_Er, g_r_01, mode="umi")

    # 1a. state_20d <-> SE(3) 往返误差
    un_ego = enc.unpack_state_20d(base_ego)
    un_umi = enc.unpack_state_20d(base_umi)
    T_W_C = s23.validate_se3(T_W_head @ T_head_C)
    inv_T_W_C = s23.invert_se3(T_W_C)
    rt_l = s23.se3_error(un_ego["left"][0], inv_T_W_C @ T_W_El)
    rt_r = s23.se3_error(un_ego["right"][0], inv_T_W_C @ T_W_Er)
    rt_state_pos_m = max(rt_l["pos_err_m"], rt_r["pos_err_m"])
    rt_state_rot_deg = max(rt_l["rot_err_deg"], rt_r["rot_err_deg"])
    rt_state_grip = max(abs(un_ego["left"][1] - g_l_01), abs(un_ego["right"][1] - g_r_01))

    # 1b. 胸前映射往返：同时校验返回 T_B_E_mapped 与 T_B_robot_mapped 的直接几何一致性
    mapped = enc.map_camera_state_to_autolife_chest(base_ego, T_B_C_robot=T_B_C_ergo, reference=valid_ref)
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

    re_ego = enc.encode_autolife_state_20d(
        mapped["left"]["T_B_robot_mapped"],
        mapped["left"]["gripper_01"],
        mapped["right"]["T_B_robot_mapped"],
        mapped["right"]["gripper_01"],
        mode="umi_ego",
        T_B_C_robot=T_B_C_ergo,
        reference=valid_ref,
    )
    un_re = enc.unpack_state_20d(re_ego)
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

    def _state_pair_err(s_test: np.ndarray, s_ref: np.ndarray) -> tuple[float, float, float, float]:
        u_t = enc.unpack_state_20d(s_test)
        u_r = enc.unpack_state_20d(s_ref)
        el = s23.se3_error(u_t["left"][0], u_r["left"][0])
        er = s23.se3_error(u_t["right"][0], u_r["right"][0])
        return (
            max(el["pos_err_m"], er["pos_err_m"]),
            max(el["rot_err_deg"], er["rot_err_deg"]),
            max(abs(u_t["left"][1] - u_r["left"][1]), abs(u_t["right"][1] - u_r["right"][1])),
            float(np.max(np.abs(s_test - s_ref))),
        )

    cases: list[dict[str, Any]] = []
    all_cases_ok = True
    for name, rpy_deg, shift_m in world_transforms:
        T_shift = s23.make_se3(rpy_to_rotmat(*(math.radians(a) for a in rpy_deg)), shift_m)
        s_pika_ego = enc.encode_pika_state_20d(
            T_shift @ T_W_El,
            g_l_01,
            T_shift @ T_W_Er,
            g_r_01,
            mode="umi_ego",
            T_W_head=T_shift @ T_W_head,
            T_head_C=T_head_C,
        )
        s_pika_umi = enc.encode_pika_state_20d(
            T_shift @ T_W_El,
            g_l_01,
            T_shift @ T_W_Er,
            g_r_01,
            mode="umi",
        )
        s_auto_ego = enc.encode_autolife_state_20d(
            T_shift @ mapped["left"]["T_B_robot_mapped"],
            g_l_01,
            T_shift @ mapped["right"]["T_B_robot_mapped"],
            g_r_01,
            mode="umi_ego",
            T_B_C_robot=T_shift @ T_B_C_ergo,
            reference=valid_ref,
        )
        s_auto_umi = enc.encode_autolife_state_20d(
            T_shift @ mapped["left"]["T_B_robot_mapped"],
            g_l_01,
            T_shift @ mapped["right"]["T_B_robot_mapped"],
            g_r_01,
            mode="umi",
            reference=valid_ref,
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
            "ergonomic_neck_deg": list(enc.DEFAULT_ERGONOMIC_NECK_DEG),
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


def _validate_stage5_safety_path(stage_5_safety_path: Path, submodule: str = "ros2_bridge") -> tuple[Path, Path, Path]:
    """校验 stage_5_safety_path 指向合法 stage_5 包内的 safety_interface.py，返回 (s5_path, s5_pkg_dir, expected_target)。"""
    s5_path = Path(stage_5_safety_path).resolve()
    if not s5_path.is_file():
        raise FileNotFoundError(f"Stage 5 safety interface not found: {s5_path}")
    s5_pkg_dir = s5_path.parent
    expected_target = (s5_pkg_dir / f"{submodule}.py").resolve()
    if (
        s5_path.suffix != ".py"
        or s5_path.name != "safety_interface.py"
        or s5_pkg_dir.name != "stage_5"
        or not (s5_pkg_dir / "__init__.py").is_file()
        or not (s5_pkg_dir / "ros2_bridge.py").is_file()
        or not expected_target.is_file()
    ):
        raise ValueError(
            f"Invalid stage_5_safety_path {s5_path}: expected a valid 'stage_5/safety_interface.py' "
            "inside a stage_5 package directory containing '__init__.py' and 'ros2_bridge.py'."
        )
    return s5_path, s5_pkg_dir, expected_target


@contextlib.contextmanager
def _load_stage5_submodule(stage_5_safety_path: Path, submodule: str) -> Iterator[tuple[Any, Path]]:
    """按目标路径加载 stage_5 子模块（外部副本临时隔离并在 finally 还原 sys.modules/sys.path）。"""
    _s5_path, s5_pkg_dir, expected_target = _validate_stage5_safety_path(stage_5_safety_path, submodule)
    local_s5_dir = (EXP_ROOT / "stage_5").resolve()
    if s5_pkg_dir == local_s5_dir:
        mod = importlib.import_module(f"stage_5.{submodule}")
        mod_file = Path(getattr(mod, "__file__", "") or "").resolve()
        if mod_file != expected_target:
            raise ValueError(f"Resolved stage_5.{submodule} file {mod_file} does not match {expected_target}.")
        yield mod, mod_file
        return

    pkg_root = s5_pkg_dir.parent.resolve()
    exp_root_resolved = EXP_ROOT.resolve()

    def _is_isolated_pkg(mod_name: str) -> bool:
        return (
            mod_name == "stage_5"
            or mod_name.startswith("stage_5.")
            or mod_name == "common"
            or mod_name.startswith("common.")
        )

    def _path_resolves_to(entry: str, target: Path) -> bool:
        try:
            return Path(entry or ".").resolve() == target
        except OSError:
            return False

    saved_modules = {k: v for k, v in sys.modules.items() if _is_isolated_pkg(k)}
    saved_path = list(sys.path)
    try:
        for k in list(saved_modules.keys()):
            sys.modules.pop(k, None)
        sys.path[:] = [str(pkg_root)] + [
            p
            for p in saved_path
            if not _path_resolves_to(p, exp_root_resolved) and not _path_resolves_to(p, pkg_root)
        ]
        importlib.invalidate_caches()
        mod = importlib.import_module(f"stage_5.{submodule}")
        mod_file = Path(getattr(mod, "__file__", "") or "").resolve()
        if mod_file.parent != s5_pkg_dir or mod_file != expected_target:
            raise ValueError(f"External stage_5.{submodule} resolved to {mod_file}, expected {expected_target}.")
        for dep_name in [k for k in sys.modules if _is_isolated_pkg(k)]:
            dep_mod = sys.modules[dep_name]
            dep_file = getattr(dep_mod, "__file__", None)
            if dep_file:
                resolved_dep = Path(dep_file).resolve()
                if not resolved_dep.is_relative_to(pkg_root):
                    raise ImportError(
                        f"External dependency {dep_name!r} resolved to {resolved_dep}, outside {pkg_root}."
                    )
            else:
                dep_paths = list(getattr(dep_mod, "__path__", ()) or ())
                if not dep_paths or not all(Path(p).resolve().is_relative_to(pkg_root) for p in dep_paths):
                    raise ImportError(
                        f"External dependency {dep_name!r} resolved outside {pkg_root}: {dep_paths!r}."
                    )
        yield mod, mod_file
    finally:
        for k in [k for k in sys.modules if _is_isolated_pkg(k)]:
            sys.modules.pop(k, None)
        sys.modules.update(saved_modules)
        sys.path[:] = saved_path
        importlib.invalidate_caches()


def _check_stage5_observation_bridge(
    *,
    eef_payload: dict[str, Any],
    joints_payload: dict[str, Any],
    T_B_wl: np.ndarray,
    T_B_wr: np.ndarray,
    T_BC_neck_only_ref: np.ndarray,
    neck_live_deg: tuple[float, ...],
    urdf_path: Path,
    valid_ref: str,
    kin: s21.UrdfKinematics,
    stage_5_safety_path: Path,
) -> tuple[bool, dict[str, Any]]:
    """逐字段核对 stage_5.ros2_bridge.combine_feedback_to_observation 与原始真机 JSON。"""
    s5_path = Path(stage_5_safety_path).resolve()
    with _load_stage5_submodule(s5_path, "ros2_bridge") as (s5_bridge, resolved_mod_file):
        obs = s5_bridge.combine_feedback_to_observation(eef_payload, joints_payload)
        s_obs_ego = enc.encode_robot_observation_state_20d(
            obs, mode="umi_ego", urdf_path=urdf_path, reference=valid_ref, kin=kin
        )
        s_obs_umi = enc.encode_robot_observation_state_20d(
            obs, mode="umi", urdf_path=urdf_path, reference=valid_ref, kin=kin
        )
    # 独立 4 点分段线性 AutoLife 夹爪标定（0->9.00, 150->5.25, 250->2.25, 360->0.00 cm）
    knot_deg = np.array([0.0, 150.0, 250.0, 360.0], dtype=np.float64)
    knot_gap = np.array([9.00, 5.25, 2.25, 0.00], dtype=np.float64)
    raw_gl_deg = float(joints_payload["left_gripper_state"]["position"][0])
    raw_gr_deg = float(joints_payload["right_gripper_state"]["position"][0])
    exp_gl_01 = float(np.interp(max(0.0, min(360.0, raw_gl_deg)), knot_deg, knot_gap) / 9.0)
    exp_gr_01 = float(np.interp(max(0.0, min(360.0, raw_gr_deg)), knot_deg, knot_gap) / 9.0)

    s_raw_ref_ego = enc.encode_autolife_state_20d(
        T_B_wl,
        exp_gl_01,
        T_B_wr,
        exp_gr_01,
        mode="umi_ego",
        T_B_C_robot=T_BC_neck_only_ref,
        reference=valid_ref,
    )
    s_raw_ref_umi = enc.encode_autolife_state_20d(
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
    obs_l_rot_err = float(geodesic_angle_deg(quat_xyzw_to_rotmat(obs.left_quat_xyzw), T_B_wl[:3, :3]))
    obs_r_rot_err = float(geodesic_angle_deg(quat_xyzw_to_rotmat(obs.right_quat_xyzw), T_B_wr[:3, :3]))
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
    return s5_ok, {
        "status": "PASS" if s5_ok else "FAIL",
        "safety_interface_path": str(s5_path),
        "resolved_module_file": str(resolved_mod_file),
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


def verify_autolife_head_camera_and_live_snapshot(
    *,
    urdf_path: Path = enc.DEFAULT_URDF,
    reference: str = "pad_bbox_center",
    live_joints_json: Path | None = enc.DEFAULT_LIVE_JOINTS_JSON,
    live_eef_json: Path | None = enc.DEFAULT_LIVE_EEF_JSON,
    stage_5_safety_path: Path | None = enc.DEFAULT_STAGE_5_SAFETY,
) -> dict[str, Any]:
    """门禁 2：验证 AutoLife 310 前额相机光学系 R_LINK_FROM_OPTICAL=R_z(+90 deg)、零截断 FK 与真机快照。"""
    up = Path(urdf_path).resolve()
    if not up.is_file():
        raise FileNotFoundError(f"AutoLife URDF not found: {up}")
    if stage_5_safety_path is not None:
        _validate_stage5_safety_path(stage_5_safety_path, "ros2_bridge")
    valid_ref = s23.validate_gripper_ref(reference)
    kin = s21.load_urdf_kinematics(up)

    R_opt = enc.R_LINK_FROM_OPTICAL
    orth = so3_orthogonality_metrics(R_opt)
    R_z90_ref = rpy_to_rotmat(0.0, 0.0, math.radians(90.0))
    r_z90_diff = float(geodesic_angle_deg(R_opt, R_z90_ref))

    # 1. q_zero（对照独立 URDF FK + R_z(+90 deg)）
    T_link_opt_ref = s23.make_se3(R_z90_ref, (0.0, 0.0, 0.0))
    T_Blink_0 = kin.fk(enc.DEFAULT_CAMERA_LINK, {}, base_link=enc.DEFAULT_BASE_LINK)
    T_BC_0_ref = s23.validate_se3(T_Blink_0 @ T_link_opt_ref)
    T_BC_0 = enc.compute_autolife_head_camera_pose(up, (0.0, 0.0, 0.0), kin=kin)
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
    q_ergo_map = {j: v for j, v in zip(enc.AUTOLIFE_NECK_JOINTS, enc.DEFAULT_ERGONOMIC_NECK_DEG)}
    T_Blink_ergo = kin.fk(enc.DEFAULT_CAMERA_LINK, q_ergo_map, base_link=enc.DEFAULT_BASE_LINK)
    T_BC_ergo_ref = s23.validate_se3(T_Blink_ergo @ T_link_opt_ref)
    T_BC_ergo = enc.compute_autolife_head_camera_pose(up, enc.DEFAULT_ERGONOMIC_NECK_DEG, kin=kin)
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
        T_B_head_fk = kin.fk("Link_Neck_Yaw_to_Head", q_live, base_link=enc.DEFAULT_BASE_LINK)
        head_pose = eef_payload["head_pose"]
        T_B_head_live = s23.make_se3(quat_xyzw_to_rotmat(head_pose["rotation"]), head_pose["position"])
        head_fk_err = s23.se3_error(T_B_head_fk, T_B_head_live)

        # 独立参考 1：由真机 head_pose @ 固定前额相机安装外参 @ R_z(+90 deg) 推导实时 T_{B <- C_robot}
        T_head_to_cam_fixed = kin.fk(enc.DEFAULT_CAMERA_LINK, {}, base_link="Link_Neck_Yaw_to_Head")
        T_BC_from_live_head = s23.validate_se3(T_B_head_live @ T_head_to_cam_fixed @ T_link_opt_ref)
        # 独立参考 2：由独立 URDF neck-only FK 推导 T_{B <- C_robot}
        q_neck_live_map = {j: v for j, v in zip(enc.AUTOLIFE_NECK_JOINTS, neck_live_deg)}
        T_BC_neck_only_ref = s23.validate_se3(
            kin.fk(enc.DEFAULT_CAMERA_LINK, q_neck_live_map, base_link=enc.DEFAULT_BASE_LINK) @ T_link_opt_ref
        )

        T_Blink_live = kin.fk(enc.DEFAULT_CAMERA_LINK, q_live, base_link=enc.DEFAULT_BASE_LINK)
        T_BC_live_full = enc.compute_autolife_head_camera_pose(up, neck_live_deg, extra_joints_deg=q_live, kin=kin)
        T_BC_live_neck_only = enc.compute_autolife_head_camera_pose(up, neck_live_deg, kin=kin)
        live_cam_vs_head_pose_err = s23.se3_error(T_BC_live_full, T_BC_from_live_head)
        live_cam_neck_only_vs_fk_err = s23.se3_error(T_BC_live_neck_only, T_BC_neck_only_ref)
        neck_only_vs_full_err = s23.se3_error(T_BC_live_neck_only, T_BC_live_full)
        T_BC_clamped_45 = enc.compute_autolife_head_camera_pose(
            up, (neck_live_deg[0], -45.0, neck_live_deg[2]), kin=kin
        )
        clamp_diff_deg = float(geodesic_angle_deg(T_BC_live_neck_only[:3, :3], T_BC_clamped_45[:3, :3]))

        # 真机双手腕 -> 规范指尖系 -> C_robot
        T_B_wl = s23.make_se3(
            quat_xyzw_to_rotmat(eef_payload["left_eef_pose"]["rotation"]),
            eef_payload["left_eef_pose"]["position"],
        )
        T_B_wr = s23.make_se3(
            quat_xyzw_to_rotmat(eef_payload["right_eef_pose"]["rotation"]),
            eef_payload["right_eef_pose"]["position"],
        )
        state_live_ego = enc.encode_autolife_state_20d(
            T_B_wl,
            0.5,
            T_B_wr,
            0.5,
            mode="umi_ego",
            T_B_C_robot=T_BC_live_full,
            reference=valid_ref,
        )
        un_live = enc.unpack_state_20d(state_live_ego)
        p_c_l = un_live["left"][0][:3, 3]
        p_c_r = un_live["right"][0][:3, 3]

        s5_obs_check: dict[str, Any] = {"status": "SKIPPED"}
        s5_ok = True
        if stage_5_safety_path is not None:
            s5_ok, s5_obs_check = _check_stage5_observation_bridge(
                eef_payload=eef_payload,
                joints_payload=joints_payload,
                T_B_wl=T_B_wl,
                T_B_wr=T_B_wr,
                T_BC_neck_only_ref=T_BC_neck_only_ref,
                neck_live_deg=neck_live_deg,
                urdf_path=up,
                valid_ref=valid_ref,
                kin=kin,
                stage_5_safety_path=stage_5_safety_path,
            )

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
        "camera_link": enc.DEFAULT_CAMERA_LINK,
        "R_link_from_optical_matrix": R_opt.tolist(),
        "R_link_from_optical_orth_err": orth["orthogonality_fro_err"],
        "R_link_from_optical_det_err": orth["det_err"],
        "R_link_from_optical_vs_Rz_plus90_deg": r_z90_diff,
        "q_zero": {"status": "PASS" if q0_ok else "FAIL", **q0_info},
        "ergonomic_tabletop_neck_minus25deg": {
            "status": "PASS" if ergo_ok else "FAIL",
            "neck_deg": list(enc.DEFAULT_ERGONOMIC_NECK_DEG),
            **ergo_info,
        },
        "live_snapshot": live_info,
    }


__all__ = [
    "_build_synthetic_pika_sequence",
    "_load_raw_episode_with_head",
    "verify_autolife_head_camera_and_live_snapshot",
    "verify_frame_invariance_and_roundtrip",
]
