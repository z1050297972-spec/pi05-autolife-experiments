#!/usr/bin/env python3
"""Stage 2.1 末端三轴朝向对齐模块单元测试（含非循环 AX=XB 误差注入与边界契约回归）。"""

from __future__ import annotations

import json
import math
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
from common.paths import HANDEYE_YAML, LIVE_SNAPSHOT_EEF_JSON, LIVE_SNAPSHOT_JOINTS_JSON, STAGE_1_FILTER_PLAN_JSON, URDF_PATH

STAGE_2_DIR = Path(__file__).resolve().parents[1]

from stage_2 import orientation as s21
from stage_2.axxb_handeye import _slerp_rotmat
from stage_2.canonical_frames import _rotmat_to_rotvec

EPISODE_DIR = Path("/home/shawn/pika_datasets/test/episode0")
requires_episode = pytest.mark.skipif(not EPISODE_DIR.is_dir(), reason=f"real sample episode missing: {EPISODE_DIR}")
FILTER_PLAN = STAGE_1_FILTER_PLAN_JSON
EXTRINSICS_YAML = HANDEYE_YAML


def test_canonical_rotation_constants_are_proper_so3_and_immutable() -> None:
    for side in ("left", "right"):
        R_pika = s21.get_pika_canonical_rotation(side)
        R_auto = s21.get_autolife_canonical_rotation(side)
        s21.validate_rotation_matrix(R_pika, atol=1e-12)
        s21.validate_rotation_matrix(R_auto, atol=1e-12)
        assert np.allclose(R_pika, np.eye(3), atol=1e-12)
        assert np.allclose(R_auto, s21.rpy_to_rotmat(math.pi / 2.0, 0.0, 0.0), atol=1e-12)
        R_auto[0, 0] = 999.0
        assert np.allclose(s21.get_autolife_canonical_rotation(side), s21.R_AUTOLIFE_FROM_CANONICAL)


def test_quaternion_and_rotmat_roundtrip_including_180deg_branches() -> None:
    s2 = math.sqrt(0.5)
    assert np.allclose(s21.quat_xyzw_to_rotmat([s2, 0.0, 0.0, s2]), s21.R_AUTOLIFE_FROM_CANONICAL, atol=1e-12)
    q_rx90 = s21.rotmat_to_quat_xyzw(s21.R_AUTOLIFE_FROM_CANONICAL)
    assert np.allclose(q_rx90, [s2, 0.0, 0.0, s2], atol=1e-12) or np.allclose(q_rx90, [-s2, 0.0, 0.0, -s2], atol=1e-12)

    test_rots = [
        np.eye(3),
        s21.rpy_to_rotmat(math.pi, 0.0, 0.0),
        s21.rpy_to_rotmat(0.0, math.pi, 0.0),
        s21.rpy_to_rotmat(0.0, 0.0, math.pi),
        s21.R_AUTOLIFE_FROM_CANONICAL,
        s21.rpy_to_rotmat(0.37, -1.12, 2.41),
        s21.axis_angle_to_rotmat((1.0, -2.0, 0.5), math.radians(179.99)),
    ]
    for R in test_rots:
        q = s21.rotmat_to_quat_xyzw(R)
        assert q.shape == (4,)
        assert abs(float(np.linalg.norm(q)) - 1.0) < 1e-12
        R_back = s21.quat_xyzw_to_rotmat(q)
        assert s21.geodesic_angle_deg(R, R_back) < 1e-12

    # P1-03 回归：Stage 2 rotmat_to_quat_xyzw 必须保留参数名 R 并拦截非法矩阵（全零/反射/非正交缩放）
    q_kw = s21.rotmat_to_quat_xyzw(R=np.eye(3))
    assert np.allclose(q_kw, [0.0, 0.0, 0.0, 1.0], atol=1e-12)
    for bad_R in (
        np.zeros((3, 3), dtype=np.float64),
        np.diag([1.0, 1.0, -1.0]),
        np.diag([1.0, 2.0, 3.0]),
    ):
        with pytest.raises(ValueError):
            s21.rotmat_to_quat_xyzw(bad_R)

    # P2-01 回归：180° 混合符号旋转轴保持与基线一致的非规范化列选轴插值方向，及四元数精确欧氏范数零阈值边界
    R_pi_mixed = np.array([[-0.6, -0.8, 0.0], [-0.8, 0.6, 0.0], [0.0, 0.0, -1.0]], dtype=np.float64)
    expected_axis = np.array([-1.0, 2.0, 0.0], dtype=np.float64) / math.sqrt(5.0)
    assert np.allclose(_rotmat_to_rotvec(R_pi_mixed), math.pi * expected_axis, atol=1e-12)
    R_half = _slerp_rotmat(np.eye(3), R_pi_mixed, 0.5)
    R_half_expected = s21.axis_angle_to_rotmat(expected_axis, math.pi / 2.0)
    assert np.allclose(R_half, R_half_expected, atol=1e-12)
    assert np.allclose(R_half @ R_half, R_pi_mixed, atol=1e-12)

    with pytest.raises(ValueError):
        s21.quat_xyzw_to_rotmat([1e-12, 0.0, 0.0, 0.0])
    R_small_ok = s21.quat_xyzw_to_rotmat([6e-13, 6e-13, 6e-13, 6e-13])
    assert np.allclose(R_small_ok, s21.quat_xyzw_to_rotmat([0.5, 0.5, 0.5, 0.5]), atol=1e-12)


def test_canonical_roundtrip_and_similarity_transform_at_arbitrary_poses() -> None:
    rng = np.random.default_rng(42)
    for side in ("left", "right"):
        for _ in range(20):
            R_br = s21.rpy_to_rotmat(*rng.uniform(-math.pi, math.pi, size=3))
            R_be = s21.autolife_rot_to_canonical(R_br, side=side)
            assert s21.geodesic_angle_deg(s21.canonical_rot_to_autolife(R_be, side=side), R_br) < 1e-12
            dR = s21.rpy_to_rotmat(*rng.uniform(-math.pi, math.pi, size=3))
            R_br_cmd = s21.apply_canonical_delta_rotation(R_br, dR, side=side)
            R_be_cmd = s21.autolife_rot_to_canonical(R_br_cmd, side=side)
            assert s21.geodesic_angle_deg(R_be_cmd, R_be @ dR) < 1e-12


def test_similarity_transform_physical_meaning_at_forward_reach() -> None:
    R_br_reach = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]], dtype=np.float64)
    assert s21.geodesic_angle_deg(s21.autolife_rot_to_canonical(R_br_reach, "left"), np.eye(3)) < 1e-12

    dR_yaw_left_90 = s21.axis_angle_to_rotmat((0.0, 0.0, 1.0), math.pi / 2.0)
    R_br_cmd = s21.apply_canonical_delta_rotation(R_br_reach, dR_yaw_left_90, side="left")
    R_be_cmd = s21.autolife_rot_to_canonical(R_br_cmd, side="left")
    assert np.allclose(R_be_cmd[:, 0], [0.0, 1.0, 0.0], atol=1e-12)
    assert np.allclose(R_be_cmd[:, 1], [-1.0, 0.0, 0.0], atol=1e-12)
    assert np.allclose(R_be_cmd[:, 2], [0.0, 0.0, 1.0], atol=1e-12)


def test_invalid_inputs_fail_fast(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        s21.get_autolife_canonical_rotation("middle")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        s21.validate_rotation_matrix(np.diag([1.0, 1.0, -1.0]))
    with pytest.raises(ValueError):
        s21.validate_rotation_matrix(2.0 * np.eye(3))
    bad = np.eye(3)
    bad[0, 0] = np.nan
    with pytest.raises(ValueError):
        s21.validate_rotation_matrix(bad)
    with pytest.raises(ValueError):
        s21.quat_xyzw_to_rotmat([0.0, 0.0, 0.0, 0.0])
    with pytest.raises(ValueError):
        s21.axis_angle_to_rotmat((0.0, 0.0, 0.0), 0.5)
    with pytest.raises(ValueError):
        s21.verify_pika_static_axes(EPISODE_DIR, FILTER_PLAN, max_rot_drift_deg=float("nan"))

    # 不匹配的 episode 计划与空分段计划必须报错，不能静默接受或输出 NaN
    bad_plan = tmp_path / "mismatched.json"
    bad_plan.write_text(
        json.dumps({"episodes": [{"episode_dir": "/nonexistent/episode99", "segment_matched_files": []}]}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError):
        s21.verify_pika_static_axes(EPISODE_DIR, bad_plan)

    # 同名不同目录（basename 相同但真实路径不同）的 episode 计划必须拒绝，禁止 basename 模糊回退
    other_dir_plan = tmp_path / "same_basename.json"
    other_dir_plan.write_text(
        json.dumps({"episodes": [{"episode_dir": "/other/dataset/episode0", "segment_matched_files": [{"localization/pose/pika_l": ["a.json"]}]}]}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError):
        s21.verify_pika_static_axes(EPISODE_DIR, other_dir_plan)

    empty_seg_plan = tmp_path / "empty_seg.json"
    empty_seg_plan.write_text(
        json.dumps({"episodes": [{"episode_dir": str(EPISODE_DIR), "segment_matched_files": [], "kept_segments": []}]}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError):
        s21.verify_pika_static_axes(EPISODE_DIR, empty_seg_plan)


def test_urdf_mimic_joint_propagation() -> None:
    kin = s21.load_urdf_kinematics(URDF_PATH)
    # 当主动关节 Joint_Left_Gripper 转动 +15° 时，从动手指必须随 mimic 平行联动（指尖位置变化 ~14.9 mm，姿态保持平行）
    T0 = kin.fk("Link_Left_Gripper_Left_Finger", {"Joint_Left_Gripper": 0.0}, base_link="Link_Left_Wrist_Lower_to_Gripper")
    T15 = kin.fk("Link_Left_Gripper_Left_Finger", {"Joint_Left_Gripper": 15.0}, base_link="Link_Left_Wrist_Lower_to_Gripper")
    dp_mm = float(np.linalg.norm(T15[:3, 3] - T0[:3, 3]) * 1000.0)
    drot_deg = s21.geodesic_angle_deg(T0[:3, :3], T15[:3, :3])
    # 平行四连杆机构：multiplier=+1 (内连杆) 与 multiplier=-1 (手指) 抵消旋转，手指保持平行且平移 ~14.92 mm
    assert abs(dp_mm - 14.92) < 0.2
    assert drot_deg < 1e-10


def test_real_autolife_urdf_orientation_and_eef_feedback_verifier() -> None:
    res = s21.verify_autolife_urdf_orientation(URDF_PATH)
    for side in ("left", "right"):
        arm = res["arms"][side]
        assert arm["q_reach_canonical_vs_base_I_deg"] < 0.05
        assert arm["geom_derived_vs_Rx90_deg"] < 0.05
        f_lr = arm["finger_left_minus_right_in_canonical_m"]
        assert f_lr[1] > 0.070
        assert abs(f_lr[0]) < 1e-3 and abs(f_lr[2]) < 1e-3

    # 构造一组与 URDF 肘部 90° 平伸一致的模拟 ROS 2 真机反馈快照，验证真机核对函数闭环无误
    kin = s21.load_urdf_kinematics(URDF_PATH)
    q_reach = {"Joint_Left_Elbow": 90.0, "Joint_Right_Elbow": -90.0}
    Tl = kin.fk("Link_Left_Wrist_Lower_to_Gripper", q_reach, base_link="Link_Zero_Point")
    Tr = kin.fk("Link_Right_Wrist_Lower_to_Gripper", q_reach, base_link="Link_Zero_Point")
    eef_snap = {
        "timestamp": 1000.000,
        "left_eef_pose": {"position": Tl[:3, 3].tolist(), "rotation": s21.rotmat_to_quat_xyzw(Tl[:3, :3]).tolist()},
        "right_eef_pose": {"position": Tr[:3, 3].tolist(), "rotation": s21.rotmat_to_quat_xyzw(Tr[:3, :3]).tolist()},
    }
    joints_snap = {
        "timestamp": 1000.002,
        "leg_waist_joint_state": {"position": [0.0, 0.0, 0.0, 0.0]},
        "left_arm_joint_state": {"position": [0.0, 0.0, 0.0, 90.0, 0.0, 0.0, 0.0]},
        "right_arm_joint_state": {"position": [0.0, 0.0, 0.0, -90.0, 0.0, 0.0, 0.0]},
    }
    fb = s21.verify_autolife_eef_feedback(eef_snap, urdf_path=URDF_PATH, joints_payload=joints_snap)
    assert fb["overall_status"] == "PASS"
    assert fb["physical_axes_status"] == "UNVERIFIED"
    for side in ("left", "right"):
        assert fb["arms"][side]["flat_reach_ok"]
        assert fb["arms"][side]["fk_status"] == "PASS"
        assert fb["arms"][side]["urdf_fk_rot_err_deg"] < 1e-9
        assert fb["arms"][side]["urdf_fk_pos_err_mm"] < 1e-6

    # 仅传 EEF 不传关节时不得冒充 FK PASS
    fb_only = s21.verify_autolife_eef_feedback(eef_snap)
    assert fb_only["overall_status"] == "ORIENTATION_ONLY_UNVERIFIED_VS_FK"
    assert fb_only["arms"]["left"]["fk_status"] == "UNVERIFIED"

    # 缺失必备关节组或传入字符串 "0000" / null 必须直接报错（禁止静默补 0 或字符拆解）
    with pytest.raises(ValueError):
        s21.verify_autolife_eef_feedback(
            eef_snap,
            urdf_path=URDF_PATH,
            joints_payload={"left_arm_joint_state": joints_snap["left_arm_joint_state"]},
        )
    with pytest.raises(ValueError):
        s21.parse_autolife_joints_status(
            {
                "leg_waist_joint_state": {"position": "0000"},
                "left_arm_joint_state": joints_snap["left_arm_joint_state"],
                "right_arm_joint_state": joints_snap["right_arm_joint_state"],
            }
        )
    with pytest.raises(ValueError):
        s21.parse_autolife_joints_status(None)  # type: ignore[arg-type]

    # 关节与 EEF 存在 90° FK 冲突时，总状态与单臂 fk_status 必须为 FAIL（即使 EEF 本身平伸）
    bad_joints = {
        "leg_waist_joint_state": {"position": [0.0, 0.0, 0.0, 0.0]},
        "left_arm_joint_state": {"position": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]},
        "right_arm_joint_state": {"position": [0.0, 0.0, 0.0, -90.0, 0.0, 0.0, 0.0]},
    }
    fb_bad = s21.verify_autolife_eef_feedback(eef_snap, urdf_path=URDF_PATH, joints_payload=bad_joints)
    assert fb_bad["overall_status"] == "FAIL"
    assert fb_bad["arms"]["left"]["fk_status"] == "FAIL"
    assert fb_bad["arms"]["left"]["urdf_fk_rot_err_deg"] > 89.0


def test_axxb_solver_two_axis_observability_and_noisy_rejection() -> None:
    X_true = s21.R_CANONICAL_FROM_WRIST_OPTICAL
    # 1) 仅 2 根正交旋转轴（6 组无噪精确旋转）：满足 Park-Martin 可观测定理，应判 PASS（杜绝过度防御）
    pairs_2axis = []
    for axis in ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0)):
        for deg in (15.0, 30.0, 45.0):
            RB = s21.axis_angle_to_rotmat(axis, math.radians(deg))
            RA = X_true @ RB @ X_true.T
            pairs_2axis.append((RA, RB))
    res_2ax = s21.solve_axxb_rotation_pairs(pairs_2axis)
    assert res_2ax["observable_2axis"] and res_2ax["status"] == "PASS"
    assert res_2ax["candidate_error_deg"] < 1e-9
    assert res_2ax["pair_residual_median_deg"] < 1e-9

    # 2) 6 组存在 ~12° 严重不一致噪声的伪造旋转对：必须被拟合残差门禁拦截，绝不能假 PASS
    rng = np.random.default_rng(7)
    noisy_pairs = []
    for axis in ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)):
        for deg in (20.0, 35.0):
            RB = s21.axis_angle_to_rotmat(axis, math.radians(deg))
            noise = s21.axis_angle_to_rotmat(rng.normal(size=3), math.radians(13.0))
            RA = noise @ (X_true @ RB @ X_true.T)
            noisy_pairs.append((RA, RB))
    res_noisy = s21.solve_axxb_rotation_pairs(noisy_pairs)
    assert not res_noisy["fit_quality_ok"]
    assert res_noisy["status"] == "FAIL"

    # 3) 100 组仅单轴定位器旋转 (WA 1D, sv_A[1]≈0) + 相机抖动 (sv_B[1] >= 0.20)：必须因 WA 不可观测而 FAIL
    rng_1d = np.random.default_rng(13)
    one_axis_pairs = []
    for deg in np.linspace(15.0, 40.0, 100):
        RA = s21.axis_angle_to_rotmat((0.0, 1.0, 1.0), math.radians(float(deg)))
        RB_exact = X_true.T @ RA @ X_true
        jitter = s21.axis_angle_to_rotmat(rng_1d.normal(size=3), math.radians(2.0))
        one_axis_pairs.append((RA, jitter @ RB_exact))
    res_1d = s21.solve_axxb_rotation_pairs(one_axis_pairs)
    assert res_1d["rotation_excitation_singular_values_B"][1] >= 0.20
    assert res_1d["rotation_excitation_singular_values_A"][1] < 1e-6
    assert not res_1d["observable_2axis"]
    assert res_1d["status"] == "FAIL"

    # 4) 8 组存在 10° 前后时序系统漂移的旋转对（奇偶差≈0° 但前后时序差≈10°）：必须被时序拆半抓出
    X_shifted = s21.axis_angle_to_rotmat((0.0, 0.0, 1.0), math.radians(10.0)) @ X_true
    drift_pairs = []
    for X_cur in (X_true, X_shifted):
        for axis in ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0)):
            for deg in (20.0, 25.0):
                RB = s21.axis_angle_to_rotmat(axis, math.radians(deg))
                drift_pairs.append((X_cur @ RB @ X_cur.T, RB))
    res_drift = s21.solve_axxb_rotation_pairs(drift_pairs)
    assert res_drift["split_half_even_odd_deg"] is not None and res_drift["split_half_even_odd_deg"] < 1.0
    assert res_drift["split_half_chronological_deg"] is not None and res_drift["split_half_chronological_deg"] > 9.0
    assert not res_drift["stability_ok"]
    assert res_drift["status"] != "PASS"


@requires_episode
def test_non_circular_pika_wrist_handeye_axxb_and_injected_error_rejection() -> None:
    # 1) 标称 I_3：左臂独立 PnP+SLERP AX=XB 误差 < 3°、残差 < 1.5°、拆半 < 2°，+X,+Y,+Z 唯一胜出
    res_nom = s21.verify_pika_wrist_handeye_axxb(EPISODE_DIR, FILTER_PLAN)
    left = res_nom["arms"]["left"]
    right = res_nom["arms"]["right"]
    assert left["observable_2axis"] and left["fit_quality_ok"] and left["stability_ok"]
    assert left["status"] == "PASS"
    assert left["candidate_error_deg"] < 3.0
    assert left["best_signed_axis_perm"] == "+X,+Y,+Z"
    assert left["margin_to_second_perm_deg"] > 75.0
    # 右臂粗轴向同样唯一为 +X,+Y,+Z（裕度 >70°），低残差且诚实暴露细粒度偏差
    assert right["observable_2axis"] and right["fit_quality_ok"]
    assert right["best_signed_axis_perm"] == "+X,+Y,+Z"
    assert right["margin_to_second_perm_deg"] > 70.0

    # 2) 反循环回归测试：人为注入 +15° pitch 误差，独立 AX=XB 验证必须明确抓出并拒绝 PASS
    R_bad_pitch = s21.rpy_to_rotmat(0.0, math.radians(15.0), 0.0)
    res_bad = s21.verify_pika_wrist_handeye_axxb(
        EPISODE_DIR, FILTER_PLAN, candidate_R_pika_from_canonical=R_bad_pitch
    )
    assert res_bad["arms"]["left"]["status"] != "PASS"
    assert res_bad["arms"]["left"]["candidate_error_deg"] > 12.0


def test_verify_autolife_flat_pose_cli_exit_codes_and_contracts(tmp_path: Path) -> None:
    cli = STAGE_2_DIR / "flat_pose_check.py"
    kin = s21.load_urdf_kinematics(URDF_PATH)
    q_reach = {"Joint_Left_Elbow": 90.0, "Joint_Right_Elbow": -90.0}
    Tl = kin.fk("Link_Left_Wrist_Lower_to_Gripper", q_reach, base_link="Link_Zero_Point")
    Tr = kin.fk("Link_Right_Wrist_Lower_to_Gripper", q_reach, base_link="Link_Zero_Point")
    eef_p = tmp_path / "eef.json"
    ok_j = tmp_path / "joints_ok.json"
    bad_j = tmp_path / "joints_bad.json"
    eef_p.write_text(
        json.dumps(
            {
                "timestamp": 1000.000,
                "left_eef_pose": {"position": Tl[:3, 3].tolist(), "rotation": s21.rotmat_to_quat_xyzw(Tl[:3, :3]).tolist()},
                "right_eef_pose": {"position": Tr[:3, 3].tolist(), "rotation": s21.rotmat_to_quat_xyzw(Tr[:3, :3]).tolist()},
            }
        ),
        encoding="utf-8",
    )
    ok_j.write_text(
        json.dumps(
            {
                "timestamp": 1000.002,
                "leg_waist_joint_state": {"position": [0.0, 0.0, 0.0, 0.0]},
                "left_arm_joint_state": {"position": [0.0, 0.0, 0.0, 90.0, 0.0, 0.0, 0.0]},
                "right_arm_joint_state": {"position": [0.0, 0.0, 0.0, -90.0, 0.0, 0.0, 0.0]},
            }
        ),
        encoding="utf-8",
    )
    bad_j.write_text(
        json.dumps(
            {
                "leg_waist_joint_state": {"position": [0.0, 0.0, 0.0, 0.0]},
                "left_arm_joint_state": {"position": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]},
                "right_arm_joint_state": {"position": [0.0, 0.0, 0.0, -90.0, 0.0, 0.0, 0.0]},
            }
        ),
        encoding="utf-8",
    )

    r_ok = subprocess.run([sys.executable, str(cli), "--eef-json", str(eef_p), "--joints-json", str(ok_j)], capture_output=True, text=True, check=False)
    assert r_ok.returncode == 0 and "[总状态: PASS]" in r_ok.stdout

    r_bad = subprocess.run([sys.executable, str(cli), "--eef-json", str(eef_p), "--joints-json", str(bad_j)], capture_output=True, text=True, check=False)
    assert r_bad.returncode == 1 and "[总状态: FAIL]" in r_bad.stdout

    r_only = subprocess.run([sys.executable, str(cli), "--eef-json", str(eef_p)], capture_output=True, text=True, check=False)
    assert r_only.returncode == 3 and "ORIENTATION_ONLY_UNVERIFIED_VS_FK" in r_only.stdout

    live = subprocess.run(
        [sys.executable, str(cli), "--eef-json", str(LIVE_SNAPSHOT_EEF_JSON),
         "--joints-json", str(LIVE_SNAPSHOT_JOINTS_JSON)],
        capture_output=True, text=True, check=False,
    )
    assert live.returncode == 3 and "PENDING_FLAT_POSE" in live.stdout
    assert "UNVERIFIED" in live.stdout and "NON_FLAT_POSE" in live.stdout

    r_no_urdf = subprocess.run(
        [sys.executable, str(cli), "--eef-json", str(eef_p), "--joints-json", str(ok_j), "--urdf", str(tmp_path / "missing.urdf")],
        capture_output=True,
        text=True,
    )
    assert r_no_urdf.returncode != 0

    # JSON null 作为 --joints-json 或 --eef-json 必须报错退出（禁止静默降级为 UNVERIFIED）
    null_p = tmp_path / "null.json"
    null_p.write_text("null", encoding="utf-8")
    r_null_j = subprocess.run([sys.executable, str(cli), "--eef-json", str(eef_p), "--joints-json", str(null_p)], capture_output=True, text=True, check=False)
    assert r_null_j.returncode != 0
    r_null_e = subprocess.run([sys.executable, str(cli), "--eef-json", str(null_p)], capture_output=True, text=True, check=False)
    assert r_null_e.returncode != 0


@requires_episode
def test_pika_static_axes_diagnostic_and_upstream_warnings(tmp_path: Path) -> None:
    res = s21.verify_pika_static_axes(EPISODE_DIR, FILTER_PLAN)
    assert res["window_step_intervals"] == 15 and res["window_sample_count"] == 16
    assert res["arms"]["left"]["best_motion_windows"]["+X"]["cosine"] > 0.90
    assert res["arms"]["left"]["best_motion_windows"]["-Z"]["cosine"] > 0.90

    warn = s21.collect_upstream_uncertainty_warnings(EPISODE_DIR, FILTER_PLAN, EXTRINSICS_YAML)
    assert warn["stage1_verdict"] == "WARN"
    assert warn["stage1_raw_pose_jump_counts"]["localization/pose/pika_h"] == 19
    assert warn["stage1_retained_residual_jump_counts"]["localization/pose/pika_h"] == 19
    assert warn["handeye_reproj_rmse_px"] > 8.0

    # 当 Stage 1 已对 head 跳变切段隔离 (applied_split=True) 时，保留片段内残留跳变必须为 0 而非 19
    split_plan = json.loads(FILTER_PLAN.read_text(encoding="utf-8"))
    for b in split_plan["episodes"][0]["pose_jump_breaks"]:
        if b["channel"] == "localization/pose/pika_h":
            b["applied_split"] = True
    split_plan_p = tmp_path / "split_plan.json"
    split_plan_p.write_text(json.dumps(split_plan), encoding="utf-8")
    warn_split = s21.collect_upstream_uncertainty_warnings(EPISODE_DIR, split_plan_p, EXTRINSICS_YAML)
    assert warn_split["stage1_raw_pose_jump_counts"]["localization/pose/pika_h"] == 19
    assert warn_split["stage1_retained_residual_jump_counts"]["localization/pose/pika_h"] == 0


def test_autolife_live_hardware_snapshot_matches_urdf_fk() -> None:
    eef_live = json.loads((LIVE_SNAPSHOT_EEF_JSON).read_text(encoding="utf-8"))
    joints_live = json.loads((LIVE_SNAPSHOT_JOINTS_JSON).read_text(encoding="utf-8"))
    res = s21.verify_autolife_eef_feedback(eef_live, urdf_path=URDF_PATH, joints_payload=joints_live)
    assert res["overall_status"] == "PENDING_FLAT_POSE"
    assert res["physical_axes_status"] == "UNVERIFIED"
    assert res["sync_status"] == "PASS"
    for side in ("left", "right"):
        arm = res["arms"][side]
        assert arm["fk_status"] == "PASS"
        assert arm["geometry_status"] == "PASS"
        assert arm["flat_reach_status"] == "NON_FLAT_POSE"
        assert arm["urdf_fk_rot_err_deg"] < 1e-3
        assert arm["urdf_fk_pos_err_mm"] < 1e-2


def test_autolife_position_and_gripper_sign_are_separate_checks(monkeypatch: pytest.MonkeyPatch) -> None:
    eef = json.loads((LIVE_SNAPSHOT_EEF_JSON).read_text())
    joints = json.loads((LIVE_SNAPSHOT_JOINTS_JSON).read_text())
    x = eef["right_eef_pose"]["position"][0]
    eef["right_eef_pose"]["position"][0] = x + 0.1
    shifted = s21.verify_autolife_eef_feedback(eef, urdf_path=URDF_PATH, joints_payload=joints)
    right = shifted["arms"]["right"]
    assert right["urdf_fk_pos_err_mm"] == pytest.approx(100.0)
    assert shifted["overall_status"] == right["fk_status"] == "FAIL"
    assert right["urdf_fk_rot_ok"] and not right["urdf_fk_pos_ok"]
    eef["right_eef_pose"]["position"][0] = x
    monkeypatch.setattr(s21, "R_AUTOLIFE_FROM_CANONICAL", s21.R_AUTOLIFE_FROM_CANONICAL.T)
    flipped = s21.verify_autolife_eef_feedback(eef, urdf_path=URDF_PATH, joints_payload=joints)
    assert flipped["overall_status"] == "FAIL"
    for arm in flipped["arms"].values():
        assert arm["fk_status"] == "PASS"
        assert arm["geometry_status"] == "FAIL" and arm["geometry_err_deg"] > 179.9


def test_autolife_bad_pair_is_not_validated_as_same_instant() -> None:
    eef = json.loads((LIVE_SNAPSHOT_EEF_JSON).read_text())
    joints = json.loads((LIVE_SNAPSHOT_JOINTS_JSON).read_text())
    joints["timestamp"] = eef["timestamp"] + 0.100
    result = s21.verify_autolife_eef_feedback(eef, urdf_path=URDF_PATH, joints_payload=joints)
    assert result["overall_status"] == result["sync_status"] == "FAIL"
    del joints["timestamp"]
    result = s21.verify_autolife_eef_feedback(eef, urdf_path=URDF_PATH, joints_payload=joints)
    assert result["sync_status"] == "UNVERIFIED" and result["overall_status"] != "PASS"


def test_310_feedback_distinguishes_angle_units_and_quaternion_order() -> None:
    """同一对实测快照，分别注入错误的角度单位和四元数顺序。"""
    import copy

    eef = json.loads((LIVE_SNAPSHOT_EEF_JSON).read_text())
    joints = json.loads((LIVE_SNAPSHOT_JOINTS_JSON).read_text())
    wrong_units = copy.deepcopy(joints)
    wrong_order = copy.deepcopy(eef)
    for group in s21.AUTOLIFE_JOINT_GROUPS:
        wrong_units[group]["position"] = np.degrees(joints[group]["position"]).tolist()
    for side in ("left", "right"):
        field = side + "_eef_pose"
        wrong_order[field]["rotation"] = np.roll(eef[field]["rotation"], -1).tolist()
    rad = s21.verify_autolife_eef_feedback(eef, urdf_path=URDF_PATH, joints_payload=wrong_units)
    wxyz = s21.verify_autolife_eef_feedback(wrong_order, urdf_path=URDF_PATH, joints_payload=joints)
    assert rad["overall_status"] == wxyz["overall_status"] == "FAIL"
    for side in ("left", "right"):
        assert rad["arms"][side]["urdf_fk_pos_err_mm"] > 600
        assert wxyz["arms"][side]["urdf_fk_rot_err_deg"] > 150
