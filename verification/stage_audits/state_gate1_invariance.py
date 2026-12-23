"""Stage 4 Gate 1：世界/底座 6 姿态刚体变换不变性、胸前映射往返与纯 UMI 一致性核验。"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np

from relative_pose import (
    DEFAULT_ERGONOMIC_NECK_DEG,
    autolife_wrist_to_canonical,
    encode_autolife_state_20d,
    encode_pika_state_20d,
    map_camera_state_to_autolife_chest as _map_camera_state_to_autolife_chest,
    unpack_state_20d,
    validate_gripper_ref,
)
from rigid_body.urdf_loader import (
    compute_urdf_head_camera_pose as _compute_urdf_head_camera_pose,
    load_urdf_kinematics,
)
from se3_math import invert_se3, make_validated_se3 as make_se3, rpy_to_rotmat, se3_error, validate_se3
from verification.paths import URDF_PATH

# 保留模块级符号，便于负向变异测试通过 monkeypatch 注入故障
map_camera_state_to_autolife_chest = _map_camera_state_to_autolife_chest
compute_urdf_head_camera_pose = _compute_urdf_head_camera_pose


def verify_frame_invariance_and_roundtrip(
    T_W_head: np.ndarray,
    T_head_C: np.ndarray,
    T_W_El: np.ndarray,
    g_l_01: float,
    T_W_Er: np.ndarray,
    g_r_01: float,
    *,
    urdf_path: Path = URDF_PATH,
    reference: str = "pad_bbox_center",
) -> dict[str, Any]:
    """门禁 1：验证 6 组任意 3D 外部参考系变换下 ``umi_ego`` 与 ``umi`` 20D state 严格不变，且胸前映射往返精确。"""
    valid_ref = validate_gripper_ref(reference)
    kin = load_urdf_kinematics(Path(urdf_path).resolve())
    T_B_C_ergo = compute_urdf_head_camera_pose(urdf_path, DEFAULT_ERGONOMIC_NECK_DEG, kin=kin)

    base_ego = encode_pika_state_20d(
        T_W_El, g_l_01, T_W_Er, g_r_01, mode="umi_ego", T_W_head=T_W_head, T_head_C=T_head_C
    )
    base_umi = encode_pika_state_20d(T_W_El, g_l_01, T_W_Er, g_r_01, mode="umi")

    un_ego = unpack_state_20d(base_ego)
    un_umi = unpack_state_20d(base_umi)
    T_W_C = validate_se3(T_W_head @ T_head_C)
    inv_T_W_C = invert_se3(T_W_C)
    rt_l = se3_error(un_ego["left"][0], inv_T_W_C @ T_W_El)
    rt_r = se3_error(un_ego["right"][0], inv_T_W_C @ T_W_Er)
    rt_state_pos_m = max(rt_l["pos_err_m"], rt_r["pos_err_m"])
    rt_state_rot_deg = max(rt_l["rot_err_deg"], rt_r["rot_err_deg"])
    rt_state_grip = max(abs(un_ego["left"][1] - g_l_01), abs(un_ego["right"][1] - g_r_01))

    mapped = map_camera_state_to_autolife_chest(base_ego, T_B_C_robot=T_B_C_ergo, reference=valid_ref)
    mapped_tip_pos_m = 0.0
    mapped_tip_rot_deg = 0.0
    for side in ("left", "right"):
        T_B_E_expected = validate_se3(T_B_C_ergo @ un_ego[side][0])
        T_B_E_from_wrist = autolife_wrist_to_canonical(mapped[side]["T_B_robot_mapped"], side, reference=valid_ref)
        for ref_T in (T_B_E_expected, T_B_E_from_wrist):
            err_tip = se3_error(mapped[side]["T_B_E_mapped"], ref_T)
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
    chest_rt_l = se3_error(un_re["left"][0], un_ego["left"][0])
    chest_rt_r = se3_error(un_re["right"][0], un_ego["right"][0])
    chest_rt_pos_m = max(chest_rt_l["pos_err_m"], chest_rt_r["pos_err_m"])
    chest_rt_rot_deg = max(chest_rt_l["rot_err_deg"], chest_rt_r["rot_err_deg"])
    chest_rt_vec_max = float(np.max(np.abs(re_ego - base_ego)))
    chest_rt_grip = max(abs(un_re["left"][1] - g_l_01), abs(un_re["right"][1] - g_r_01))

    H_from_ego = invert_se3(un_ego["left"][0]) @ un_ego["right"][0]
    umi_left_id_err = se3_error(un_umi["left"][0], np.eye(4))
    umi_inter_err = se3_error(un_umi["right"][0], H_from_ego)

    world_transforms: list[tuple[str, tuple[float, float, float], tuple[float, float, float]]] = [
        ("identity_0deg", (0.0, 0.0, 0.0), (0.0, 0.0, 0.0)),
        ("yaw_-90deg_+shift", (0.0, 0.0, -90.0), (1.25, -0.80, 0.35)),
        ("yaw_+180deg_+shift", (0.0, 0.0, 180.0), (-2.40, 1.35, -0.55)),
        ("pitch_+35deg", (0.0, 35.0, 0.0), (0.45, 0.72, -0.25)),
        ("roll_-45deg", (-45.0, 0.0, 0.0), (-0.65, -1.10, 0.90)),
        ("arbitrary_3d_rpy_37_-52_141", (37.0, -52.0, 141.0), (1.70, -2.30, 0.65)),
    ]

    def _state_pair_err(s_test: np.ndarray, s_ref: np.ndarray) -> tuple[float, float, float, float]:
        u_t = unpack_state_20d(s_test)
        u_r = unpack_state_20d(s_ref)
        el = se3_error(u_t["left"][0], u_r["left"][0])
        er = se3_error(u_t["right"][0], u_r["right"][0])
        return (
            max(el["pos_err_m"], er["pos_err_m"]),
            max(el["rot_err_deg"], er["rot_err_deg"]),
            max(abs(u_t["left"][1] - u_r["left"][1]), abs(u_t["right"][1] - u_r["right"][1])),
            float(np.max(np.abs(s_test - s_ref))),
        )

    cases: list[dict[str, Any]] = []
    all_cases_ok = True
    for name, rpy_deg, shift_m in world_transforms:
        T_shift = make_se3(rpy_to_rotmat(*(math.radians(a) for a in rpy_deg)), shift_m)
        s_pika_ego = encode_pika_state_20d(
            T_shift @ T_W_El, g_l_01, T_shift @ T_W_Er, g_r_01,
            mode="umi_ego", T_W_head=T_shift @ T_W_head, T_head_C=T_head_C,
        )
        s_pika_umi = encode_pika_state_20d(
            T_shift @ T_W_El, g_l_01, T_shift @ T_W_Er, g_r_01, mode="umi",
        )
        s_auto_ego = encode_autolife_state_20d(
            T_shift @ mapped["left"]["T_B_robot_mapped"], g_l_01,
            T_shift @ mapped["right"]["T_B_robot_mapped"], g_r_01,
            mode="umi_ego", T_B_C_robot=T_shift @ T_B_C_ergo, reference=valid_ref,
        )
        s_auto_umi = encode_autolife_state_20d(
            T_shift @ mapped["left"]["T_B_robot_mapped"], g_l_01,
            T_shift @ mapped["right"]["T_B_robot_mapped"], g_r_01,
            mode="umi", reference=valid_ref,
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


__all__ = [
    "compute_urdf_head_camera_pose",
    "map_camera_state_to_autolife_chest",
    "verify_frame_invariance_and_roundtrip",
]
