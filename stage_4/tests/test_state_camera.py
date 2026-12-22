#!/usr/bin/env python3
"""Stage 4 自动化单元测试与变异回归测试（纯 NumPy 用例兼容系统 pytest，Parquet/Rerun 用例在 lerobot 环境全量执行）。"""

from __future__ import annotations

import json
import math
from pathlib import Path
import shutil
import sys
import xml.etree.ElementTree as ET

import numpy as np
import pytest
from common.contract import (
    EXPECTED_ACTION_CHUNK_REPRESENTATION,
    EXPECTED_ACTION_SEMANTICS,
    EXPECTED_CHUNK_STATS_SCHEMA,
    EXPECTED_PARQUET_ACTION_STORAGE,
    EXPECTED_ROTATION_6D_ORDER,
)
from common.geometry import so3_orthogonality_metrics
from common.paths import EXP_ROOT

STAGE_4_DIR = Path(__file__).resolve().parents[1]

from stage_2 import orientation as s21
from stage_2 import se3_alignment as s23
from stage_3 import action_delta as s3
from stage_4 import encoding as s4_enc
from stage_4 import kinematics_gates as s4_kg
from stage_4 import reprojection_gate as s4_rg
from stage_4 import state_camera as s4


# ---------------------------------------------------------------------------
# 1. AutoLife 前额相机光学系 R_LINK_FROM_OPTICAL 与真机快照零截断验证
# ---------------------------------------------------------------------------


def test_autolife_head_camera_optical_axes_and_live_snapshot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 校验 R_LINK_FROM_OPTICAL 严格等于 R_z(+90 deg) 且为合法 SO(3)
    R_z90 = s21.rpy_to_rotmat(0.0, 0.0, math.radians(90.0))
    assert s21.geodesic_angle_deg(s4.R_LINK_FROM_OPTICAL, R_z90) < 1e-12
    orth = so3_orthogonality_metrics(s4.R_LINK_FROM_OPTICAL)
    assert orth["orthogonality_fro_err"] < 1e-14
    assert orth["det_err"] < 1e-14

    # 校验 q_zero、人体工学 (-25 deg) 及真机快照（-46.763 deg 零截断）
    res = s4.verify_autolife_head_camera_and_live_snapshot()
    assert res["status"] == "PASS"
    assert res["q_zero"]["dot_x_c_with_base_right"] > 0.9999
    assert res["q_zero"]["dot_y_c_with_base_down"] > 0.92
    assert res["q_zero"]["dot_z_c_with_base_forward"] > 0.92
    assert abs(res["q_zero"]["optical_axis_pitch_deg"] - (-22.0)) < 0.2
    assert abs(res["ergonomic_tabletop_neck_minus25deg"]["optical_axis_pitch_deg"] - (-47.0)) < 0.2

    live = res["live_snapshot"]
    assert live["status"] == "PASS"
    assert live["neck_pitch_exceeds_urdf_minus45_limit"] is True
    assert abs(live["neck_deg"][1] - (-46.762921)) < 1e-4
    assert live["unclamped_vs_minus45_clamped_rot_diff_deg"] > 1.5
    assert live["head_link_fk_vs_live_eef_pos_err_m"] < 1e-12
    assert live["head_link_fk_vs_live_eef_rot_err_deg"] < 1e-10
    assert live["live_cam_vs_head_pose_pos_err_m"] < 1e-12
    assert live["live_cam_vs_head_pose_rot_err_deg"] < 1e-10
    assert live["live_cam_neck_only_vs_fk_pos_err_m"] < 1e-14
    assert live["both_hands_positive_z_c"] is True
    assert live["left_hand_left_of_optical_axis"] is True
    assert live["right_hand_right_of_optical_axis"] is True
    assert live["stage5_robot_observation_compat"]["status"] == "PASS"
    assert live["stage5_robot_observation_compat"]["mismatches"] == []

    # 负向变异 1：将 R_LINK_FROM_OPTICAL 篡改为错误旋转 R_z(-90 deg) 或 I_3，必须立刻判 FAIL
    orig_R = s4_enc.R_LINK_FROM_OPTICAL
    for wrong_R in (s21.rpy_to_rotmat(0.0, 0.0, math.radians(-90.0)), np.eye(3, dtype=np.float64)):
        monkeypatch.setattr(s4_enc, "R_LINK_FROM_OPTICAL", wrong_R)
        bad_res = s4.verify_autolife_head_camera_and_live_snapshot()
        assert bad_res["status"] == "FAIL"
        assert bad_res["q_zero"]["status"] == "FAIL"
    monkeypatch.setattr(s4_enc, "R_LINK_FROM_OPTICAL", orig_R)

    # 负向变异 2：篡改 compute_autolife_head_camera_pose 把 -46.763 deg 替换成 -55 deg，独立 head_pose 核验必须判 FAIL
    orig_cam_fn = s4_enc.compute_autolife_head_camera_pose

    def _buggy_minus55_cam(urdf_path=s4.DEFAULT_URDF, neck_deg=(0.0, 0.0, 0.0), **kw):
        nk = list(neck_deg)
        if nk[1] < -45.0:
            nk[1] = -55.0
        return orig_cam_fn(urdf_path, tuple(nk), **kw)

    monkeypatch.setattr(s4_enc, "compute_autolife_head_camera_pose", _buggy_minus55_cam)
    bad_fk = s4.verify_autolife_head_camera_and_live_snapshot()
    assert bad_fk["status"] == "FAIL"
    assert bad_fk["live_snapshot"]["status"] == "FAIL"
    assert bad_fk["live_snapshot"]["live_cam_vs_head_pose_rot_err_deg"] > 5.0
    monkeypatch.setattr(s4_enc, "compute_autolife_head_camera_pose", orig_cam_fn)

    # 负向变异 3：篡改 Stage 5 bridge（返回 -25 deg 颈角或 0.0 左夹爪），Gate 2 必须立刻判 FAIL
    from stage_5 import ros2_bridge as s5_bridge
    orig_combine = s5_bridge.combine_feedback_to_observation

    def _buggy_neck_bridge(eef_p, jnt_p, **kw):
        obs = orig_combine(eef_p, jnt_p, **kw)
        obs.neck_deg = np.array([0.0, -25.0, 0.0], dtype=np.float64)
        return obs

    monkeypatch.setattr(s5_bridge, "combine_feedback_to_observation", _buggy_neck_bridge)
    bad_b1 = s4.verify_autolife_head_camera_and_live_snapshot()
    assert bad_b1["status"] == "FAIL"
    assert bad_b1["live_snapshot"]["stage5_robot_observation_compat"]["status"] == "FAIL"

    def _buggy_grip_bridge(eef_p, jnt_p, **kw):
        obs = orig_combine(eef_p, jnt_p, **kw)
        obs.left_gripper_01 = 0.0
        return obs

    monkeypatch.setattr(s5_bridge, "combine_feedback_to_observation", _buggy_grip_bridge)
    bad_b2 = s4.verify_autolife_head_camera_and_live_snapshot()
    assert bad_b2["status"] == "FAIL"
    assert bad_b2["live_snapshot"]["stage5_robot_observation_compat"]["status"] == "FAIL"
    monkeypatch.setattr(s5_bridge, "combine_feedback_to_observation", orig_combine)
    # P2-2 回归：物理自洽的 -45.0005 deg 真机快照（与 URDF FK 机器精度吻合）必须平稳通过 Gate 2，不得被武断的 clamp_diff 阈值误杀
    joints_base = json.loads(s4.DEFAULT_LIVE_JOINTS_JSON.read_text(encoding="utf-8"))
    eef_base = json.loads(s4.DEFAULT_LIVE_EEF_JSON.read_text(encoding="utf-8"))
    joints_base["neck_joint_state"]["position"][1] = -45.0005
    q_edge = s21.parse_autolife_joints_status(joints_base)
    kin = s21.load_urdf_kinematics(s4.DEFAULT_URDF)
    T_head_edge = kin.fk("Link_Neck_Yaw_to_Head", q_edge, base_link=s4.DEFAULT_BASE_LINK)
    eef_base["head_pose"]["position"] = T_head_edge[:3, 3].tolist()
    eef_base["head_pose"]["rotation"] = s21.rotmat_to_quat_xyzw(T_head_edge[:3, :3]).tolist()
    jp_edge = tmp_path / "live_joints_minus45_0005.json"
    ep_edge = tmp_path / "live_eef_minus45_0005.json"
    jp_edge.write_text(json.dumps(joints_base), encoding="utf-8")
    ep_edge.write_text(json.dumps(eef_base), encoding="utf-8")
    res_edge = s4.verify_autolife_head_camera_and_live_snapshot(
        live_joints_json=jp_edge, live_eef_json=ep_edge
    )
    assert res_edge["status"] == "PASS"
    assert res_edge["live_snapshot"]["status"] == "PASS"
    assert res_edge["live_snapshot"]["neck_pitch_exceeds_urdf_minus45_limit"] is True


# ---------------------------------------------------------------------------
# 2. 手眼外参 YAML 与相机内参 JSON 严格校验
# ---------------------------------------------------------------------------


def test_load_ego_extrinsics_and_intrinsics_rejections(tmp_path: Path) -> None:
    if s4.DEFAULT_HANDEYE_YAML.is_file():
        T = s4.load_ego_extrinsics_se3(s4.DEFAULT_HANDEYE_YAML)
        assert T.shape == (4, 4)
        s23.validate_se3(T)

    with pytest.raises(FileNotFoundError):
        s4.load_ego_extrinsics_se3(tmp_path / "missing.yaml")

    bad_yaml_contents = [
        "just_a_string\n",
        "other_key: {}\n",
        "T_tracker_to_camera_h_color_optical:\n  translation_xyz_m: [0, 0, 0]\n",
        # 非正交矩阵 / det=-1
        (
            "T_tracker_to_camera_h_color_optical:\n"
            "  matrix_4x4:\n"
            "    - [-1.0, 0.0, 0.0, 0.0]\n"
            "    - [0.0, 1.0, 0.0, 0.0]\n"
            "    - [0.0, 0.0, 1.0, 0.0]\n"
            "    - [0.0, 0.0, 0.0, 1.0]\n"
        ),
        # 布尔值混入
        (
            "T_tracker_to_camera_h_color_optical:\n"
            "  matrix_4x4:\n"
            "    - [true, 0.0, 0.0, 0.0]\n"
            "    - [0.0, 1.0, 0.0, 0.0]\n"
            "    - [0.0, 0.0, 1.0, 0.0]\n"
            "    - [0.0, 0.0, 0.0, 1.0]\n"
        ),
        # 平移字段与 matrix_4x4 冲突
        (
            "T_tracker_to_camera_h_color_optical:\n"
            "  translation_xyz_m: [0.5, 0.0, 0.0]\n"
            "  matrix_4x4:\n"
            "    - [1.0, 0.0, 0.0, 0.0]\n"
            "    - [0.0, 1.0, 0.0, 0.0]\n"
            "    - [0.0, 0.0, 1.0, 0.0]\n"
            "    - [0.0, 0.0, 0.0, 1.0]\n"
        ),
    ]
    for i, text in enumerate(bad_yaml_contents):
        p = tmp_path / f"bad_{i}.yaml"
        p.write_text(text, encoding="utf-8")
        with pytest.raises(ValueError):
            s4.load_ego_extrinsics_se3(p)

    # 非法相机内参校验
    with pytest.raises(FileNotFoundError):
        s4.load_camera_intrinsics(tmp_path / "missing_cam.json")
    bad_cam = tmp_path / "bad_cam.json"
    bad_cam.write_text(json.dumps({"K": [0, 0, 320, 0, 400, 240, 0, 0, 1], "D": [0, 0, 0, 0, 0], "width": 640, "height": 480}), encoding="utf-8")
    with pytest.raises(ValueError):
        s4.load_camera_intrinsics(bad_cam)


# ---------------------------------------------------------------------------
# 3. 20D State 编码、6 姿态不变性、胸前映射往返与负向变异测试
# ---------------------------------------------------------------------------


def test_state_20d_invariance_chest_roundtrip_and_mutations(monkeypatch: pytest.MonkeyPatch) -> None:
    syn = s4_kg._build_synthetic_pika_sequence(n_frames=20)
    T_Wh = syn["T_W_head"][10]
    T_hC = syn["T_head_C"]
    T_WEl = syn["T_W_El"][10]
    T_WEr = syn["T_W_Er"][10]
    gl, gr = syn["g_l_01"][10], syn["g_r_01"][10]

    # Gate 1 正常通过
    g1 = s4.verify_frame_invariance_and_roundtrip(T_Wh, T_hC, T_WEl, gl, T_WEr, gr)
    assert g1["status"] == "PASS"
    assert g1["num_world_base_transforms"] == 6
    assert g1["state_roundtrip"]["max_pos_err_m"] < 1e-14
    assert g1["state_roundtrip"]["max_rot_err_deg"] < 1e-12
    assert g1["chest_mapping_roundtrip"]["max_pos_err_m"] < 1e-14
    assert g1["chest_mapping_roundtrip"]["max_rot_err_deg"] < 1e-12
    assert g1["umi_ego_vs_umi_inter_hand_consistency"]["inter_hand_pos_err_m"] < 1e-14
    for c in g1["cases"]:
        assert c["status"] == "PASS"
        assert c["max_pos_err_m"] < 1e-13
        assert c["max_rot_err_deg"] < 1e-11
        assert c["max_grip_err"] == 0.0

    # 参数边界、布尔夹爪与冲突拒绝
    with pytest.raises(ValueError):
        s4.encode_pika_state_20d(T_WEl, gl, T_WEr, gr, mode="invalid_mode")
    with pytest.raises(ValueError):
        s4.encode_pika_state_20d(T_WEl, gl, T_WEr, gr, mode="umi_ego", T_W_head=None, T_head_C=T_hC)
    with pytest.raises(ValueError):
        s4.encode_pika_state_20d(T_WEl, 1.2, T_WEr, gr, mode="umi")
    with pytest.raises(ValueError):
        s4.encode_pika_state_20d(T_WEl, True, T_WEr, gr, mode="umi")  # type: ignore[arg-type]
    clipped = s4.encode_pika_state_20d(T_WEl, 1.2, T_WEr, -0.3, mode="umi", clip_gripper=True)
    assert clipped[9] == 1.0 and clipped[19] == 0.0

    T_BC = s4.compute_autolife_head_camera_pose(s4.DEFAULT_URDF, s4.DEFAULT_ERGONOMIC_NECK_DEG)
    with pytest.raises(ValueError):
        s4.encode_autolife_state_20d(np.eye(4), 0.5, np.eye(4), 0.5, mode="umi_ego")
    with pytest.raises(ValueError):
        s4.encode_autolife_state_20d(
            np.eye(4), 0.5, np.eye(4), 0.5, mode="umi_ego", T_B_C_robot=T_BC, neck_deg=(0.0, -25.0, 0.0)
        )
    with pytest.raises(ValueError):
        s4.encode_autolife_state_20d(np.eye(4), False, np.eye(4), 0.5, mode="umi")  # type: ignore[arg-type]

    # encode_robot_observation_state_20d 同样必须拒绝布尔夹爪
    from types import SimpleNamespace

    bad_bool_obs = SimpleNamespace(
        left_pos=np.zeros(3),
        left_quat_xyzw=np.array([0.0, 0.0, 0.0, 1.0]),
        right_pos=np.array([0.0, -0.2, 0.0]),
        right_quat_xyzw=np.array([0.0, 0.0, 0.0, 1.0]),
        left_gripper_01=True,
        right_gripper_01=0.5,
        neck_deg=np.array([0.0, -25.0, 0.0]),
    )
    with pytest.raises(ValueError):
        s4.encode_robot_observation_state_20d(bad_bool_obs, mode="umi_ego")

    # 负向变异 1：交换左右臂后，Gate 1 胸前往返与不变性必须判 FAIL
    orig_map = s4_enc.map_camera_state_to_autolife_chest

    def _buggy_swapped_arms_map(state_20d: object, *, T_B_C_robot: object, reference: str = "pad_bbox_center", clip_gripper: bool = False):
        out = orig_map(state_20d, T_B_C_robot=T_B_C_robot, reference=reference, clip_gripper=clip_gripper)
        return {"left": out["right"], "right": out["left"]}

    monkeypatch.setattr(s4_enc, "map_camera_state_to_autolife_chest", _buggy_swapped_arms_map)
    g1_swap = s4.verify_frame_invariance_and_roundtrip(T_Wh, T_hC, T_WEl, gl, T_WEr, gr)
    assert g1_swap["status"] == "FAIL"
    assert g1_swap["chest_mapping_roundtrip"]["max_pos_err_m"] > 0.05
    monkeypatch.setattr(s4_enc, "map_camera_state_to_autolife_chest", orig_map)

    # 负向变异 2：仅交换 T_B_E_mapped 左右臂（保留 T_B_robot_mapped 不动），Gate 1 仍必须立即判 FAIL
    def _buggy_swapped_tip_only_map(state_20d: object, *, T_B_C_robot: object, reference: str = "pad_bbox_center", clip_gripper: bool = False):
        out = orig_map(state_20d, T_B_C_robot=T_B_C_robot, reference=reference, clip_gripper=clip_gripper)
        out["left"]["T_B_E_mapped"], out["right"]["T_B_E_mapped"] = (
            out["right"]["T_B_E_mapped"],
            out["left"]["T_B_E_mapped"],
        )
        return out

    monkeypatch.setattr(s4_enc, "map_camera_state_to_autolife_chest", _buggy_swapped_tip_only_map)
    g1_tip_swap = s4.verify_frame_invariance_and_roundtrip(T_Wh, T_hC, T_WEl, gl, T_WEr, gr)
    assert g1_tip_swap["status"] == "FAIL"
    assert g1_tip_swap["chest_mapping_roundtrip"]["mapped_tip_consistency_pos_err_m"] > 0.05
    monkeypatch.setattr(s4_enc, "map_camera_state_to_autolife_chest", orig_map)


# ---------------------------------------------------------------------------
# 4. 3D-to-2D 视觉重投影测试（含深度反号负向变异与纯 ASCII 标题门禁）
# ---------------------------------------------------------------------------


def test_project_canonical_axes_pinhole_accuracy_negative_z_and_ascii_guard() -> None:
    cv2 = pytest.importorskip("cv2")
    assert cv2 is not None

    img = np.zeros((480, 640, 3), dtype=np.uint8)
    K = np.array([[400.0, 0.0, 320.0], [0.0, 400.0, 240.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    D = np.zeros(5, dtype=np.float64)

    T_l = s23.make_se3(np.eye(3), [-0.10, 0.05, 0.50])  # u = 320 - 80 = 240, v = 240 + 40 = 280
    T_r = s23.make_se3(np.eye(3), [0.15, -0.05, 0.50])  # u = 320 + 120 = 440, v = 240 - 40 = 200
    annotated, diag = s4.project_canonical_axes_to_head_image(
        img, T_l, T_r, K, D, axis_len_m=0.05, title_ascii="Frame 0 | Lz=0.50m Rz=0.50m"
    )
    assert annotated.shape == img.shape
    assert diag["arms"]["left"]["positive_z"] is True
    assert diag["arms"]["left"]["in_bounds"] is True
    assert diag["arms"]["left"]["uv_px"] == pytest.approx([240.0, 280.0], abs=1e-6)
    assert diag["arms"]["right"]["uv_px"] == pytest.approx([440.0, 200.0], abs=1e-6)
    assert int(np.sum(annotated)) > 0

    # 深度反号负向变异：z_C < 0 必须标记 positive_z=False, in_bounds=False, uv_px=None
    T_neg = s23.make_se3(np.eye(3), [-0.10, 0.05, -0.50])
    _, diag_neg = s4.project_canonical_axes_to_head_image(img, T_neg, T_r, K, D)
    assert diag_neg["arms"]["left"]["positive_z"] is False
    assert diag_neg["arms"]["left"]["in_bounds"] is False
    assert diag_neg["arms"]["left"]["uv_px"] is None

    # 原点在相机前方 (z=0.04m) 但某一轴尖在相机后方 (z=-0.06m) 时，原点圆点仍须正常绘制且不崩溃
    R_z_back = s21.rpy_to_rotmat(0.0, math.radians(180.0), 0.0)  # +Z 指向 -Z_C（后方）
    T_near = s23.make_se3(R_z_back, [0.0, 0.0, 0.04])
    canvas_near, diag_near = s4.project_canonical_axes_to_head_image(img, T_near, T_r, K, D, axis_len_m=0.10)
    assert diag_near["arms"]["left"]["positive_z"] is True
    assert diag_near["arms"]["left"]["in_bounds"] is True
    assert diag_near["arms"]["left"]["all_axes_positive_z"] is False
    assert int(np.sum(canvas_near[235:246, 315:326])) > 0

    # 非 ASCII 标题必须拒绝
    with pytest.raises(ValueError):
        s4.project_canonical_axes_to_head_image(img, T_l, T_r, K, D, title_ascii="头部重投影 45°")

    # 合成重投影精度验证函数本身必须达到 < 1e-9 px
    syn_acc = s4_rg._verify_synthetic_reprojection_accuracy(K, D, 640, 480)
    assert syn_acc["status"] == "PASS"
    assert syn_acc["analytic_zero_dist_max_err_px"] < 1e-9
    assert syn_acc["distorted_cv2_max_err_px"] < 1e-9


# ---------------------------------------------------------------------------
# 5. 严格路径门禁、显式 --offline-synthetic 与 SVG 零重叠/零裁切校验
# ---------------------------------------------------------------------------


def test_strict_paths_offline_opt_in_and_svg_clearance(tmp_path: Path) -> None:
    # 缺失显式路径必须立刻抛 FileNotFoundError，严禁静默降级
    with pytest.raises(FileNotFoundError):
        s4.verify_stage_4_state_alignment(
            raw_episode_dir=tmp_path / "missing_ep",
            handeye_yaml=None,
            lerobot_dataset_dir=None,
            allow_offline_synthetic=True,
        )
    with pytest.raises(FileNotFoundError):
        s4.verify_stage_4_state_alignment(
            raw_episode_dir=None,
            handeye_yaml=tmp_path / "missing_hy.yaml",
            lerobot_dataset_dir=None,
            allow_offline_synthetic=True,
        )
    with pytest.raises(FileNotFoundError):
        s4.verify_stage_4_state_alignment(
            raw_episode_dir=None,
            handeye_yaml=None,
            lerobot_dataset_dir=tmp_path / "missing_ds",
            allow_offline_synthetic=True,
        )
    with pytest.raises(FileNotFoundError):
        s4.verify_stage_4_state_alignment(
            urdf_path=tmp_path / "missing.urdf",
            raw_episode_dir=None,
            handeye_yaml=None,
            lerobot_dataset_dir=None,
            allow_offline_synthetic=True,
        )
    with pytest.raises(FileNotFoundError):
        s4.verify_stage_4_state_alignment(
            raw_episode_dir=None,
            handeye_yaml=None,
            lerobot_dataset_dir=None,
            pika_exporter_path=tmp_path / "missing_exporter.py",
            allow_offline_synthetic=True,
        )
    with pytest.raises(FileNotFoundError):
        s4.verify_stage_4_state_alignment(
            raw_episode_dir=None,
            handeye_yaml=None,
            lerobot_dataset_dir=None,
            stage_5_safety_path=tmp_path / "missing_safety.py",
            allow_offline_synthetic=True,
        )

    # P1-02 回归：传入非 stage_5 文件（如 README.md）必须抛 ValueError，绝不假绿；外部 stage_5 副本须真实隔离加载并还原
    with pytest.raises(ValueError, match="Invalid stage_5_safety_path"):
        s4.verify_autolife_head_camera_and_live_snapshot(
            live_joints_json=s4.DEFAULT_LIVE_JOINTS_JSON if s4.DEFAULT_LIVE_JOINTS_JSON.is_file() else None,
            live_eef_json=s4.DEFAULT_LIVE_EEF_JSON if s4.DEFAULT_LIVE_EEF_JSON.is_file() else None,
            stage_5_safety_path=EXP_ROOT / "README.md",
        )
    with pytest.raises(ValueError, match="Invalid stage_5_safety_path"):
        s4.verify_stage_4_state_alignment(
            raw_episode_dir=None,
            handeye_yaml=None,
            lerobot_dataset_dir=None,
            live_joints_json=None,
            live_eef_json=None,
            stage_5_safety_path=EXP_ROOT / "README.md",
            allow_offline_synthetic=True,
        )
    if s4.DEFAULT_LIVE_JOINTS_JSON.is_file() and s4.DEFAULT_LIVE_EEF_JSON.is_file():
        orig_s5_mod = sys.modules.get("stage_5")
        orig_common_mod = sys.modules.get("common")
        orig_sys_path = list(sys.path)

        # ① 外部副本完整包含 common/ + stage_5/ 时隔离加载通过并还原 sys.modules / sys.path
        ext_full_root = tmp_path / "ext_s4_repo_full"
        shutil.copytree(EXP_ROOT / "common", ext_full_root / "common", ignore=shutil.ignore_patterns("__pycache__"))
        shutil.copytree(
            EXP_ROOT / "stage_5",
            ext_full_root / "stage_5",
            ignore=shutil.ignore_patterns("__pycache__", "tests", "artifacts"),
        )
        g2_ext = s4.verify_autolife_head_camera_and_live_snapshot(
            live_joints_json=s4.DEFAULT_LIVE_JOINTS_JSON,
            live_eef_json=s4.DEFAULT_LIVE_EEF_JSON,
            stage_5_safety_path=ext_full_root / "stage_5" / "safety_interface.py",
        )
        assert g2_ext["status"] == "PASS"
        assert g2_ext["live_snapshot"]["stage5_robot_observation_compat"]["resolved_module_file"] == str(
            (ext_full_root / "stage_5" / "ros2_bridge.py").resolve()
        )
        assert sys.modules.get("stage_5") is orig_s5_mod
        assert sys.modules.get("common") is orig_common_mod
        assert sys.path == orig_sys_path

        # ② 外部副本缺失 common/ 时必须真实抛 ModuleNotFoundError，绝不借用本仓 common 假绿
        ext_no_common = tmp_path / "ext_s4_repo_no_common"
        shutil.copytree(
            EXP_ROOT / "stage_5",
            ext_no_common / "stage_5",
            ignore=shutil.ignore_patterns("__pycache__", "tests", "artifacts"),
        )
        with pytest.raises(ModuleNotFoundError, match="common"):
            s4.verify_autolife_head_camera_and_live_snapshot(
                live_joints_json=s4.DEFAULT_LIVE_JOINTS_JSON,
                live_eef_json=s4.DEFAULT_LIVE_EEF_JSON,
                stage_5_safety_path=ext_no_common / "stage_5" / "safety_interface.py",
            )
        assert sys.modules.get("stage_5") is orig_s5_mod
        assert sys.modules.get("common") is orig_common_mod
        assert sys.path == orig_sys_path

        # ③ 外部副本配套不兼容 common/ 时必须真实抛 ImportError，绝不假绿
        ext_bad_common = tmp_path / "ext_s4_repo_bad_common"
        (ext_bad_common / "common").mkdir(parents=True)
        (ext_bad_common / "common" / "__init__.py").write_text("", encoding="utf-8")
        (ext_bad_common / "common" / "geometry.py").write_text("# incompatible stub\n", encoding="utf-8")
        shutil.copytree(
            EXP_ROOT / "stage_5",
            ext_bad_common / "stage_5",
            ignore=shutil.ignore_patterns("__pycache__", "tests", "artifacts"),
        )
        with pytest.raises(ImportError):
            s4.verify_autolife_head_camera_and_live_snapshot(
                live_joints_json=s4.DEFAULT_LIVE_JOINTS_JSON,
                live_eef_json=s4.DEFAULT_LIVE_EEF_JSON,
                stage_5_safety_path=ext_bad_common / "stage_5" / "safety_interface.py",
            )
        assert sys.modules.get("stage_5") is orig_s5_mod
        assert sys.modules.get("common") is orig_common_mod
        assert sys.path == orig_sys_path

    # 未显式传 allow_offline_synthetic=True 时传 None 必须抛 ValueError
    with pytest.raises(ValueError):
        s4.verify_stage_4_state_alignment(
            raw_episode_dir=None,
            handeye_yaml=None,
            lerobot_dataset_dir=None,
        )

    # CLI 传不存在路径必须直接抛错
    with pytest.raises(FileNotFoundError):
        s4.main(["--raw-episode", str(tmp_path / "no_ep"), "--skip-rerun", "--out-report", str(tmp_path / "r.json")])
    with pytest.raises(FileNotFoundError):
        s4.main(["--lerobot-dataset", str(tmp_path / "no_ds"), "--skip-rerun", "--out-report", str(tmp_path / "r.json")])

    # 显式开启 --offline-synthetic 必须正常通过且产出合法无 NaN JSON + 零碰撞 SVG
    rep = s4.verify_stage_4_state_alignment(
        raw_episode_dir=None,
        handeye_yaml=None,
        lerobot_dataset_dir=None,
        live_joints_json=None,
        live_eef_json=None,
        allow_offline_synthetic=True,
    )
    assert rep["overall_status"] == "PASS"
    assert rep["offline_synthetic_mode"] is True
    json.dumps(rep, allow_nan=False)

    rc = s4.main(
        [
            "--offline-synthetic",
            "--skip-rerun",
            "--out-report",
            str(tmp_path / "offline_s4_report.json"),
            "--out-svg",
            str(tmp_path / "offline_s4_proof.svg"),
        ]
    )
    assert rc == 0
    cli_rep = json.loads((tmp_path / "offline_s4_report.json").read_text(encoding="utf-8"))
    assert cli_rep["offline_synthetic_mode"] is True

    svg_path = tmp_path / "offline_s4_proof.svg"
    assert svg_path.is_file()
    svg_text = svg_path.read_text(encoding="utf-8")
    assert "100% S5 WS" not in svg_text
    root = ET.fromstring(svg_text)
    assert root.tag.endswith("svg")
    svg_w = float(root.attrib["width"])
    svg_h = float(root.attrib["height"])

    # 验证动态指尖入盒率（<100% 时 SVG 绝不硬编码 100%！）
    dyn_rep = json.loads(json.dumps(cli_rep))
    dyn_rep["gate_3_reprojection_and_chest_mapping"]["autolife_chest_mapping_ergonomic"]["fingertip_E_star"]["left"]["within_stage5_default_ws_fraction"] = 0.85
    dyn_rep["gate_3_reprojection_and_chest_mapping"]["autolife_chest_mapping_ergonomic"]["fingertip_E_star"]["right"]["within_stage5_default_ws_fraction"] = 0.62
    dyn_svg_text = s4.generate_stage_4_proof_svg(tmp_path / "dyn_proof.svg", dyn_rep).read_text(encoding="utf-8")
    assert "(85.0%/62.0%)" in dyn_svg_text
    assert "100% in box" not in dyn_svg_text

    # 验证异常大误差场景下 SVG 柱状条标红且文本绝不越出画布右界
    bad_rep = json.loads(json.dumps(cli_rep))
    bad_rep["gate_1_frame_invariance_and_roundtrip"]["cases"][0]["max_pos_err_m"] = 0.25
    bad_svg_path = s4.generate_stage_4_proof_svg(tmp_path / "bad_proof.svg", bad_rep)
    bad_svg_text = bad_svg_path.read_text(encoding="utf-8")
    assert "#ef4444" in bad_svg_text
    bad_root = ET.fromstring(bad_svg_text)
    for elem in bad_root.iter():
        if elem.tag.endswith("text") and "x" in elem.attrib:
            tx = float(elem.attrib["x"])
            fs = float(elem.attrib.get("font-size", "12"))
            txt = elem.text or ""
            est_w = sum(fs if ord(ch) > 127 else 0.58 * fs for ch in txt)
            assert tx + est_w <= float(bad_root.attrib["width"]), f"Overflow in failure SVG: {txt!r}"

    poly_pts: list[tuple[float, float]] = []
    for elem in root.iter():
        if elem.tag.endswith("polyline") and "points" in elem.attrib:
            for tok in elem.attrib["points"].split():
                px, py = tok.split(",")
                poly_pts.append((float(px), float(py)))

    text_boxes: list[tuple[float, float, float, float, str]] = []
    for elem in root.iter():
        if elem.tag.endswith("text") and "x" in elem.attrib and "y" in elem.attrib:
            tx = float(elem.attrib["x"])
            ty = float(elem.attrib["y"])
            fs = float(elem.attrib.get("font-size", "12"))
            txt = elem.text or ""
            est_w = sum(fs if ord(ch) > 127 else 0.58 * fs for ch in txt)
            x0, y0, x1, y1 = tx, ty - fs, tx + est_w, ty + 3.0
            assert x0 >= 0.0 and x1 <= svg_w and y0 >= 0.0 and y1 <= svg_h, f"Clipped SVG label: {txt!r}"
            text_boxes.append((x0, y0, x1, y1, txt))

    for i in range(len(text_boxes)):
        ax0, ay0, ax1, ay1, at = text_boxes[i]
        for j in range(i + 1, len(text_boxes)):
            bx0, by0, bx1, by1, bt = text_boxes[j]
            assert not ((ax0 < bx1) and (ax1 > bx0) and (ay0 < by1) and (ay1 > by0)), (
                f"Overlapping SVG labels: {at!r} vs {bt!r}"
            )
        if ay0 >= 70.0:
            for px, py in poly_pts:
                assert not ((ax0 - 2.0 <= px <= ax1 + 2.0) and (ay0 - 2.0 <= py <= ay1 + 2.0)), (
                    f"SVG label intersects curve: {at!r} @ ({px:.1f},{py:.1f})"
                )


# ---------------------------------------------------------------------------
# 6. 合成 Parquet 数据集测试（umi_ego / pure umi 合法与全套变异拦截）
# ---------------------------------------------------------------------------


def _write_synthetic_stage4_dataset(
    ds_dir: Path,
    *,
    mode: str = "umi_ego",
    ep_len: int = 30,
    info_overrides: dict[str, object] | None = None,
    state_feat_overrides: dict[str, object] | None = None,
    action_feat_overrides: dict[str, object] | None = None,
    extra_features: dict[str, object] | None = None,
    deploy_meta_overrides: dict[str, object] | None = None,
    stats_meta_overrides: dict[str, object] | None = None,
    state_stats_overrides: dict[str, object] | None = None,
    mutate_states: object | None = None,
    mutate_actions: object | None = None,
    action_dim_override: int | None = None,
    episode_indices_override: list[int] | None = None,
    global_indices_override: list[int] | None = None,
) -> Path:
    import pyarrow as pa
    import pyarrow.parquet as pq

    syn = s4_kg._build_synthetic_pika_sequence(n_frames=max(ep_len, 2))
    states = np.empty((ep_len, 20), dtype=np.float32)
    for t in range(ep_len):
        st = s4.encode_pika_state_20d(
            syn["T_W_El"][t],
            syn["g_l_01"][t],
            syn["T_W_Er"][t],
            syn["g_r_01"][t],
            mode=mode,
            T_W_head=syn["T_W_head"][t] if mode == "umi_ego" else None,
            T_head_C=syn["T_head_C"] if mode == "umi_ego" else None,
        )
        states[t] = st.astype(np.float32)
    if ep_len >= 2:
        actions = s3.encode_trajectory_step_actions_20d(
            syn["T_W_El"][:ep_len], syn["g_l_01"][:ep_len], syn["T_W_Er"][:ep_len], syn["g_r_01"][:ep_len]
        ).astype(np.float32)
    else:
        actions = np.zeros((1, 20), dtype=np.float32)
        actions[0, 3:9] = [1, 0, 0, 0, 1, 0]
        actions[0, 9] = states[0, 9]
        actions[0, 13:19] = [1, 0, 0, 0, 1, 0]
        actions[0, 19] = states[0, 19]

    if callable(mutate_states):
        states = mutate_states(states.copy())
    if callable(mutate_actions):
        actions = mutate_actions(actions.copy())

    act_width = int(action_dim_override) if action_dim_override is not None else 20
    if act_width != 20:
        if act_width < 20:
            actions_write = actions[:, :act_width]
        else:
            actions_write = np.hstack([actions, np.zeros((ep_len, act_width - 20), dtype=np.float32)])
    else:
        actions_write = actions

    ep_col = list(episode_indices_override) if episode_indices_override is not None else ([0] * ep_len)
    idx_col = list(global_indices_override) if global_indices_override is not None else list(range(ep_len))
    n_unique_eps = len(set(ep_col))

    states_f64 = states.astype(np.float64)
    (ds_dir / "data" / "chunk-000").mkdir(parents=True, exist_ok=True)
    (ds_dir / "meta").mkdir(parents=True, exist_ok=True)
    tbl = pa.table(
        {
            "observation.state": pa.array([row.tolist() for row in states], type=pa.list_(pa.float32(), 20)),
            "action": pa.array([row.tolist() for row in actions_write], type=pa.list_(pa.float32(), act_width)),
            "episode_index": pa.array(ep_col, type=pa.int64()),
            "index": pa.array(idx_col, type=pa.int64()),
        }
    )
    pq.write_table(tbl, ds_dir / "data" / "chunk-000" / "file-000.parquet")

    state_feat: dict[str, object] = {
        "dtype": "float32",
        "shape": [20],
        "names": list(s4.STATE_20D_NAMES),
    }
    if state_feat_overrides:
        state_feat.update(state_feat_overrides)
    action_feat: dict[str, object] = {
        "dtype": "float32",
        "shape": [20],
        "names": list(s4.ACTION_20D_NAMES),
    }
    if action_feat_overrides:
        action_feat.update(action_feat_overrides)

    cam_map = dict(s4.EXPECTED_CAMERA_FEATURE_MAP_BY_MODE["umi_ego" if mode == "umi_ego" else "umi"])
    features: dict[str, object] = {
        "observation.state": state_feat,
        "action": action_feat,
    }
    for feat_key in cam_map.values():
        features[feat_key] = {"dtype": "video", "shape": [3, 480, 640], "names": ["channels", "height", "width"]}
    if extra_features:
        features.update(extra_features)

    info: dict[str, object] = {
        "codebase_version": "v3.0",
        "fps": 30,
        "total_episodes": n_unique_eps,
        "total_frames": ep_len,
        "features": features,
    }
    if info_overrides:
        info.update(info_overrides)

    deploy_meta: dict[str, object] = {
        "schema_version": "1.0",
        "action_semantics": EXPECTED_ACTION_SEMANTICS,
        "action_chunk_representation": EXPECTED_ACTION_CHUNK_REPRESENTATION,
        "parquet_action_storage": EXPECTED_PARQUET_ACTION_STORAGE,
        "expected_state_format": s4.EXPECTED_STATE_FORMAT_BY_MODE["umi_ego" if mode == "umi_ego" else "umi"],
        "mode": mode,
        "state_dim": 20,
        "action_dim": 20,
        "rotation_6d_order": EXPECTED_ROTATION_6D_ORDER,
        "chunk_size": 50,
        "camera_feature_map": cam_map,
    }
    if deploy_meta_overrides:
        deploy_meta.update(deploy_meta_overrides)

    stats_meta: dict[str, object] = {
        "schema": EXPECTED_CHUNK_STATS_SCHEMA,
        "chunk_size": 50,
        "action_chunk_representation": EXPECTED_ACTION_CHUNK_REPRESENTATION,
        "state_dim": 20,
        "action_dim": 20,
        "rotation_6d_order": EXPECTED_ROTATION_6D_ORDER,
        "num_segments": n_unique_eps,
        "num_state_frames": ep_len,
        "num_chunk_action_samples": ep_len * 50,
    }
    if stats_meta_overrides:
        stats_meta.update(stats_meta_overrides)

    state_stats: dict[str, object] = {
        "min": np.min(states_f64, axis=0).tolist(),
        "max": np.max(states_f64, axis=0).tolist(),
        "mean": np.mean(states_f64, axis=0).tolist(),
        "std": np.std(states_f64, axis=0).tolist(),
        "count": [ep_len],
        "q01": np.quantile(states_f64, 0.01, axis=0).tolist(),
        "q99": np.quantile(states_f64, 0.99, axis=0).tolist(),
    }
    if state_stats_overrides:
        state_stats.update(state_stats_overrides)

    chunk_stats = {
        "observation.state": state_stats,
        "_meta": stats_meta,
    }
    (ds_dir / "meta" / "info.json").write_text(json.dumps(info), encoding="utf-8")
    (ds_dir / "meta" / "autolife_deploy_meta.json").write_text(json.dumps(deploy_meta), encoding="utf-8")
    (ds_dir / "meta" / "pi05_chunk_anchored_stats.json").write_text(json.dumps(chunk_stats), encoding="utf-8")
    return ds_dir


def test_synthetic_parquet_umi_ego_umi_and_mutations(tmp_path: Path) -> None:
    pytest.importorskip("pyarrow")

    # 1. 合法 umi_ego 与合法纯 umi 数据集均须通过（含导出器双模式比对）
    ds_ego = _write_synthetic_stage4_dataset(tmp_path / "valid_ego", mode="umi_ego", ep_len=30)
    res_ego = s4.verify_lerobot_state_and_umi_ablation(ds_ego)
    assert res_ego["status"] == "PASS", f"Valid umi_ego failed: {res_ego}"
    assert res_ego["pure_umi_ablation_slice"]["empty_cameras"] == 1
    assert res_ego["pika_exporter_parity"]["status"] == "PASS"

    ds_umi = _write_synthetic_stage4_dataset(tmp_path / "valid_umi", mode="umi", ep_len=30)
    res_umi = s4.verify_lerobot_state_and_umi_ablation(ds_umi)
    assert res_umi["status"] == "PASS", f"Valid pure umi failed: {res_umi}"
    assert res_umi["expected_state_format"] == "canonical_inter_hand_e_star_20d"
    assert res_umi["pure_umi_ablation_slice"]["empty_cameras"] == 1
    assert res_umi["episodes"][0]["umi_left_identity_max_pos_err_m"] < 1e-6

    # 2. 清单元数据与实际 Parquet schema 变异必须判 FAIL 且输出合法无 NaN JSON
    bad_manifest_cases: list[tuple[str, str, dict[str, object]]] = [
        ("bad_state_fmt", "umi_ego", {"deploy_meta_overrides": {"expected_state_format": "raw_world_20d"}}),
        ("bad_mode", "umi_ego", {"deploy_meta_overrides": {"mode": "unknown_mode"}}),
        ("bad_deploy_state_dim", "umi_ego", {"deploy_meta_overrides": {"state_dim": 19}}),
        ("bad_deploy_rot6d_order", "umi_ego", {"deploy_meta_overrides": {"rotation_6d_order": "row_major"}}),
        ("bad_state_dtype", "umi_ego", {"state_feat_overrides": {"dtype": "int64"}}),
        ("float64_over_float32_pq", "umi_ego", {"state_feat_overrides": {"dtype": "float64"}}),
        ("bad_total_frames", "umi_ego", {"info_overrides": {"total_frames": 999}}),
        ("null_state_names", "umi_ego", {"state_feat_overrides": {"names": None}}),
        ("null_action_names", "umi_ego", {"action_feat_overrides": {"names": None}}),
        ("bad_cam_map", "umi_ego", {"deploy_meta_overrides": {"camera_feature_map": {"x": "y"}}}),
        ("null_cam_desc", "umi_ego", {"extra_features": {"observation.images.base_0_rgb": None}}),
        ("action_dim_19", "umi_ego", {"action_dim_override": 19}),
        ("action_dim_21", "umi_ego", {"action_dim_override": 21}),
        ("shifted_episode_ids", "umi_ego", {"episode_indices_override": [1] * 8 + [2] * 8 + [3] * 8}),
        ("all_zero_global_index", "umi_ego", {"global_indices_override": [0] * 24}),
        (
            "umi_with_head_cam_leak",
            "umi",
            {"extra_features": {"observation.images.base_0_rgb": {"dtype": "video", "shape": [3, 480, 640]}}},
        ),
    ]
    for tag, m, kwargs in bad_manifest_cases:
        ds_bad = _write_synthetic_stage4_dataset(tmp_path / tag, mode=m, ep_len=24, **kwargs)  # type: ignore[arg-type]
        res_bad = s4.verify_lerobot_state_and_umi_ablation(ds_bad, pika_exporter_path=None)
        assert res_bad["status"] == "FAIL", f"Manifest mutation {tag} unexpectedly passed!"
        assert res_bad["manifest_contract_passed"] is False
        assert len(res_bad["manifest_mismatches"]) >= 1
        json.dumps(res_bad, allow_nan=False)

    # 2b. 单帧 episode (L=1) 必须判 FAIL 且不崩溃
    ds_len1 = _write_synthetic_stage4_dataset(tmp_path / "len1_ep", mode="umi_ego", ep_len=1)
    res_len1 = s4.verify_lerobot_state_and_umi_ablation(ds_len1, pika_exporter_path=None)
    assert res_len1["status"] == "FAIL"
    assert res_len1["episodes"][0]["status"] == "FAIL"
    json.dumps(res_len1, allow_nan=False)

    # 2c. 直接调用 Gate 4 传入不存在的 raw_episode_dir 或 handeye_yaml 必须报 FileNotFoundError（严禁静默降级）
    with pytest.raises(FileNotFoundError):
        s4.verify_lerobot_state_and_umi_ablation(ds_ego, raw_episode_dir=tmp_path / "missing_raw_ep")
    with pytest.raises(FileNotFoundError):
        s4.verify_lerobot_state_and_umi_ablation(ds_ego, handeye_yaml=tmp_path / "missing_hy.yaml")

    # 2d. 索引列类型与原始行序负向变异：浮点 +0.5 截断、交换 episode 1<->2、交错穿插 1,2,1,2 均必须判 FAIL
    import pyarrow as pa
    import pyarrow.parquet as pq

    for float_tag, ep_add, idx_add in (("float_ep_idx", 0.5, 0.0), ("float_global_idx", 0.0, 0.5)):
        ds_flt = _write_synthetic_stage4_dataset(tmp_path / float_tag, mode="umi_ego", ep_len=24)
        pf_flt = ds_flt / "data" / "chunk-000" / "file-000.parquet"
        t_orig = pq.read_table(pf_flt)
        cols = {name: t_orig[name] for name in t_orig.column_names}
        if ep_add:
            cols["episode_index"] = pa.array([float(v) + ep_add for v in t_orig["episode_index"].to_pylist()], type=pa.float64())
        if idx_add:
            cols["index"] = pa.array([float(v) + idx_add for v in t_orig["index"].to_pylist()], type=pa.float64())
        pq.write_table(pa.table(cols), pf_flt)
        res_flt = s4.verify_lerobot_state_and_umi_ablation(ds_flt, pika_exporter_path=None)
        assert res_flt["status"] == "FAIL", f"{float_tag} unexpectedly passed!"
        assert res_flt["manifest_contract_passed"] is False
        json.dumps(res_flt, allow_nan=False)

    # 3-episode 顺序交换 [0, 2, 1] 与交错穿插 [0, 1, 2, 1, 2] 均必须被原始行序门禁拦住
    def _make_3ep_order_ds(tag: str, ep_seq: list[int]) -> Path:
        ds_base = _write_synthetic_stage4_dataset(tmp_path / tag, mode="umi_ego", ep_len=12)
        pf = ds_base / "data" / "chunk-000" / "file-000.parquet"
        t1 = pq.read_table(pf)
        s_one = t1["observation.state"].to_pylist()
        a_one = t1["action"].to_pylist()
        if len(ep_seq) == 3:
            s_all = s_one * 3
            a_all = a_one * 3
            e_all = [ep_seq[0]] * 12 + [ep_seq[1]] * 12 + [ep_seq[2]] * 12
        else:
            # 交错穿插：ep0 (12 帧) 后，ep1 与 ep2 逐帧交替 24 帧
            s_all = s_one + s_one + s_one
            a_all = a_one + a_one + a_one
            e_all = [0] * 12 + [1 if i % 2 == 0 else 2 for i in range(24)]
        n_tot = len(s_all)
        pq.write_table(
            pa.table(
                {
                    "observation.state": pa.array(s_all, type=pa.list_(pa.float32(), 20)),
                    "action": pa.array(a_all, type=pa.list_(pa.float32(), 20)),
                    "episode_index": pa.array(e_all, type=pa.int64()),
                    "index": pa.array(list(range(n_tot)), type=pa.int64()),
                }
            ),
            pf,
        )
        info_p = ds_base / "meta" / "info.json"
        info_j = json.loads(info_p.read_text(encoding="utf-8"))
        info_j["total_episodes"] = 3
        info_j["total_frames"] = n_tot
        info_p.write_text(json.dumps(info_j), encoding="utf-8")
        st_p = ds_base / "meta" / "pi05_chunk_anchored_stats.json"
        st_j = json.loads(st_p.read_text(encoding="utf-8"))
        st_j["observation.state"]["count"] = [n_tot]
        st_j["_meta"]["num_segments"] = 3
        st_j["_meta"]["num_state_frames"] = n_tot
        st_p.write_text(json.dumps(st_j), encoding="utf-8")
        return ds_base

    for ord_tag, ep_seq in (("swapped_ep_0_2_1", [0, 2, 1]), ("interleaved_ep_1_2", [0, 1, 2, 1])):
        ds_ord = _make_3ep_order_ds(ord_tag, ep_seq)
        res_ord = s4.verify_lerobot_state_and_umi_ablation(ds_ord, pika_exporter_path=None)
        assert res_ord["status"] == "FAIL", f"{ord_tag} unexpectedly passed!"
        assert res_ord["manifest_contract_passed"] is False
        assert any("contiguous runs" in m for m in res_ord["manifest_mismatches"])
        json.dumps(res_ord, allow_nan=False)

    # 3. 统计量变异（NaN、19 维错长、错误 count、偏移均值、偏移 q01/q99、布尔值）必须判 FAIL 且严格无 NaN JSON
    bad_stats_cases: list[tuple[str, dict[str, object]]] = [
        ("nan_std", {"state_stats_overrides": {"std": [float("nan")] + [0.01] * 19}}),
        ("short_mean_19", {"state_stats_overrides": {"mean": [0.0] * 19}}),
        ("bad_count", {"state_stats_overrides": {"count": [1234]}}),
        ("perturbed_mean", {"state_stats_overrides": {"mean": [0.9] * 20}}),
        ("perturbed_q01", {"state_stats_overrides": {"q01": [0.9] * 20}}),
        ("perturbed_q99", {"state_stats_overrides": {"q99": [-0.9] * 20}}),
        ("bool_in_min", {"state_stats_overrides": {"min": [True] + [0.0] * 19}}),
    ]
    for tag, kwargs in bad_stats_cases:
        ds_bs = _write_synthetic_stage4_dataset(tmp_path / tag, mode="umi_ego", ep_len=24, **kwargs)  # type: ignore[arg-type]
        res_bs = s4.verify_lerobot_state_and_umi_ablation(ds_bs, pika_exporter_path=None)
        assert res_bs["status"] == "FAIL", f"Stats mutation {tag} unexpectedly passed!"
        assert res_bs["state_stats_recompute_passed"] is False
        assert len(res_bs["state_stats_mismatches"]) >= 1
        json.dumps(res_bs, allow_nan=False)

    # 3b. 隔离布尔统计量变异：在纯 umi 下 left_x 恒为 0.0，把 min[0] 从 0.0 改为 False（数值上 0.0 == False，仅靠显式拒布尔捕获！）
    ds_umi_bool_stat = _write_synthetic_stage4_dataset(tmp_path / "umi_bool_zero_min", mode="umi", ep_len=24)
    st_path = ds_umi_bool_stat / "meta" / "pi05_chunk_anchored_stats.json"
    st_json = json.loads(st_path.read_text(encoding="utf-8"))
    assert st_json["observation.state"]["min"][0] == 0.0
    st_json["observation.state"]["min"][0] = False
    st_path.write_text(json.dumps(st_json), encoding="utf-8")
    res_bool_stat = s4.verify_lerobot_state_and_umi_ablation(ds_umi_bool_stat, pika_exporter_path=None)
    assert res_bool_stat["status"] == "FAIL"
    assert res_bool_stat["state_stats_recompute_passed"] is False
    assert any("bool" in msg.lower() for msg in res_bool_stat["state_stats_mismatches"])
    json.dumps(res_bool_stat, allow_nan=False)

    # 4. 隔离负深度变异 z_C <= 0：双臂同步减去 1.0 m（严格保持双手相对位姿 H_t 闭合、手性与统计量全部 PASS，仅靠正深度门禁拦住！）
    def _shift_both_z_negative(st: np.ndarray) -> np.ndarray:
        st[:, 2] -= 1.0
        st[:, 12] -= 1.0
        return st

    ds_negz = _write_synthetic_stage4_dataset(
        tmp_path / "neg_z", mode="umi_ego", ep_len=24, mutate_states=_shift_both_z_negative
    )
    res_negz = s4.verify_lerobot_state_and_umi_ablation(ds_negz, pika_exporter_path=None)
    assert res_negz["status"] == "FAIL"
    assert res_negz["episodes"][0]["positive_z_all_frames"] is False
    assert res_negz["episodes"][0]["handedness_ok"] is True
    assert res_negz["episodes"][0]["inter_hand_closure_max_pos_err_m"] < 1e-4
    json.dumps(res_negz, allow_nan=False)

    # 4e. 隔离旋转列归一化变异：将左臂 rot6d 首列乘以 2.0（Gram-Schmidt 还原出完全相同 SO(3) 与 H_t 闭合，仅靠列范数门禁拦住！）
    def _scale_rot6d_col0(st: np.ndarray) -> np.ndarray:
        st[:, 3:6] *= 2.0
        return st

    ds_bad_norm = _write_synthetic_stage4_dataset(
        tmp_path / "rot6d_double_col0", mode="umi_ego", ep_len=24, mutate_states=_scale_rot6d_col0
    )
    res_bad_norm = s4.verify_lerobot_state_and_umi_ablation(ds_bad_norm, pika_exporter_path=None)
    assert res_bad_norm["status"] == "FAIL"
    assert res_bad_norm["episodes"][0]["max_rot6d_col_norm_err"] > 0.5
    assert res_bad_norm["episodes"][0]["inter_hand_closure_max_pos_err_m"] < 1e-4
    json.dumps(res_bad_norm, allow_nan=False)

    # 4b. 越界夹爪 (>1.0) 必须返回结构化 FAIL 而绝不抛未捕获异常
    def _oob_gripper(st: np.ndarray) -> np.ndarray:
        st[3, 9] = 1.35
        return st

    ds_oob_g = _write_synthetic_stage4_dataset(tmp_path / "oob_grip", mode="umi_ego", ep_len=24, mutate_states=_oob_gripper)
    res_oob_g = s4.verify_lerobot_state_and_umi_ablation(ds_oob_g, pika_exporter_path=None)
    assert res_oob_g["status"] == "FAIL"
    assert res_oob_g["episodes"][0]["gripper_in_01_all_frames"] is False
    json.dumps(res_oob_g, allow_nan=False)

    # 4c. 互换 state 两帧左夹爪导致与 action 下一帧夹爪失配，必须判 FAIL
    def _swap_state_grip(st: np.ndarray) -> np.ndarray:
        st[4, 9], st[16, 9] = st[16, 9], st[4, 9]
        return st

    ds_sg = _write_synthetic_stage4_dataset(tmp_path / "swap_state_grip", mode="umi_ego", ep_len=24, mutate_states=_swap_state_grip)
    res_sg = s4.verify_lerobot_state_and_umi_ablation(ds_sg, pika_exporter_path=None)
    assert res_sg["status"] == "FAIL"
    assert res_sg["episodes"][0]["gripper_action_aligned_ok"] is False
    assert res_sg["episodes"][0]["action_vs_next_state_gripper_max_err"] > 0.05
    json.dumps(res_sg, allow_nan=False)

    # 4d. 同步互换 states 与 actions 左右臂 0:10 <-> 10:20（闭合与夹爪仍自洽，靠手性门禁 median(L_x) < median(R_x) 必须拦住！）
    def _swap_lr_10(arr: np.ndarray) -> np.ndarray:
        arr[:, 0:10], arr[:, 10:20] = arr[:, 10:20].copy(), arr[:, 0:10].copy()
        return arr

    ds_lr_swap = _write_synthetic_stage4_dataset(
        tmp_path / "lr_swap_handedness",
        mode="umi_ego",
        ep_len=24,
        mutate_states=_swap_lr_10,
        mutate_actions=_swap_lr_10,
    )
    res_lr_swap = s4.verify_lerobot_state_and_umi_ablation(ds_lr_swap, pika_exporter_path=None)
    assert res_lr_swap["status"] == "FAIL"
    assert res_lr_swap["episodes"][0]["handedness_ok"] is False
    json.dumps(res_lr_swap, allow_nan=False)

    # 5. 纯 UMI 双手间相对位姿错配（扰动单帧 right_xyz 破坏 H_t 几何闭合，即使重算统计量也必须判 FAIL）
    def _corrupt_umi_inter_hand(st: np.ndarray) -> np.ndarray:
        st[8, 10] += 0.08
        return st

    ds_umi_bad_h = _write_synthetic_stage4_dataset(
        tmp_path / "umi_bad_inter_hand", mode="umi", ep_len=24, mutate_states=_corrupt_umi_inter_hand
    )
    res_umi_bad_h = s4.verify_lerobot_state_and_umi_ablation(ds_umi_bad_h, pika_exporter_path=None)
    assert res_umi_bad_h["status"] == "FAIL"
    assert res_umi_bad_h["episodes"][0]["inter_hand_closure_max_pos_err_m"] > 0.05
    json.dumps(res_umi_bad_h, allow_nan=False)

    # 6. 隔离纯 UMI 左臂偏离单位阵 I_4：双臂同步平移 X += 0.02 m（精确保持 H_t 闭合与统计量 PASS，仅靠左臂单位阵门禁拦住！）
    def _corrupt_umi_left_id_preserve_H(st: np.ndarray) -> np.ndarray:
        st[:, 0] += 0.02
        st[:, 10] += 0.02
        return st

    ds_umi_bad_l = _write_synthetic_stage4_dataset(
        tmp_path / "umi_bad_left_id", mode="umi", ep_len=24, mutate_states=_corrupt_umi_left_id_preserve_H
    )
    res_umi_bad_l = s4.verify_lerobot_state_and_umi_ablation(ds_umi_bad_l, pika_exporter_path=None)
    assert res_umi_bad_l["status"] == "FAIL"
    assert res_umi_bad_l["episodes"][0]["umi_left_identity_max_pos_err_m"] > 0.01
    assert res_umi_bad_l["episodes"][0]["inter_hand_closure_max_pos_err_m"] < 1e-4
    json.dumps(res_umi_bad_l, allow_nan=False)


# ---------------------------------------------------------------------------
# 7. 真实 episode3、真实 LeRobot 数据集、内参/外参变异与 Rerun .rrd 测试
# ---------------------------------------------------------------------------


def test_real_lerobot_dataset_exporter_parity_and_episode3_reprojection(tmp_path: Path) -> None:
    pytest.importorskip("pyarrow")
    yaml = pytest.importorskip("yaml")
    if not (s4.DEFAULT_LEROBOT_DATASET.is_dir() and s4.DEFAULT_RAW_EPISODE.is_dir() and s4.DEFAULT_HANDEYE_YAML.is_file()):
        pytest.skip("Real episode3 / handeye / exported LeRobot dataset not present")

    raw_once = s4._load_raw_episode_with_head(s4.DEFAULT_RAW_EPISODE)
    g3 = s4.verify_real_episode_reprojection_and_chest_mapping(
        s4.DEFAULT_RAW_EPISODE,
        s4.DEFAULT_HANDEYE_YAML,
        out_contact_sheet=tmp_path / "reproj_grid.jpg",
        raw_data=raw_once,
    )
    assert g3["status"] == "PASS"
    assert g3["visual_reprojection_signoff_status"] == "PENDING_DUAL_LH_RECAL"
    assert g3["intrinsics_vs_handeye_yaml"]["status"] == "PASS"
    assert g3["synthetic_reprojection_accuracy"]["status"] == "PASS"
    assert g3["handedness_check"]["status"] == "PASS"
    assert g3["arms"]["left"]["positive_z_fraction"] == 1.0
    assert g3["arms"]["right"]["positive_z_fraction"] == 1.0
    assert g3["stage5_workspace_semantics"]["stage5_ws_enforced_on"] == "wrist_flange_T_B_robot"
    assert g3["autolife_chest_mapping_ergonomic"]["wrist_flange"]["right"]["within_stage5_default_ws_fraction"] < 0.85
    assert Path(g3["contact_sheet"]["path"]).is_file()
    assert g3["contact_sheet"]["banner_fits_without_clip"] is True
    assert g3["contact_sheet"]["all_selected_margin_clean"] is True
    assert g3["known_calibration_diagnostic_status"]["date"] == "2026-12-19"

    # Gate 3 负向变异 A：篡改内参 cy + 80 px（模拟鱼眼/错误内参），内参交叉门禁必须判 FAIL
    raw_bad_k = dict(raw_once)
    bad_intr = {**raw_once["intrinsics"], "K": raw_once["intrinsics"]["K"].copy()}
    bad_intr["K"][1, 2] += 80.0
    raw_bad_k["intrinsics"] = bad_intr
    g3_bad_k = s4.verify_real_episode_reprojection_and_chest_mapping(
        s4.DEFAULT_RAW_EPISODE,
        s4.DEFAULT_HANDEYE_YAML,
        raw_data=raw_bad_k,
    )
    assert g3_bad_k["status"] == "FAIL"
    assert g3_bad_k["intrinsics_vs_handeye_yaml"]["status"] == "FAIL"

    # Gate 3 负向变异 B：给手眼外参右乘 R_z(180 deg)（倒置头摄，z_C 仍 > 0 但左右翻转），手性门禁必须判 FAIL
    ext_payload = yaml.safe_load(s4.DEFAULT_HANDEYE_YAML.read_text(encoding="utf-8"))
    T_orig = np.asarray(ext_payload["T_tracker_to_camera_h_color_optical"]["matrix_4x4"], dtype=np.float64)
    T_flip = T_orig @ s23.make_se3(s21.rpy_to_rotmat(0.0, 0.0, math.radians(180.0)), (0.0, 0.0, 0.0))
    ext_payload["T_tracker_to_camera_h_color_optical"]["matrix_4x4"] = T_flip.tolist()
    ext_payload["T_tracker_to_camera_h_color_optical"]["quaternion_xyzw"] = s21.rotmat_to_quat_xyzw(T_flip[:3, :3]).tolist()
    hy_flip = tmp_path / "flipped_handeye.yaml"
    hy_flip.write_text(yaml.safe_dump(ext_payload), encoding="utf-8")
    g3_flip = s4.verify_real_episode_reprojection_and_chest_mapping(
        s4.DEFAULT_RAW_EPISODE,
        hy_flip,
        raw_data=raw_once,
    )
    assert g3_flip["status"] == "FAIL"
    assert g3_flip["handedness_check"]["status"] == "FAIL"

    # Gate 3 负向变异 C：YAML 缺少 d405_intrinsics 块，必须判 FAIL（绝不能当作 NOT_PRESENT 放行！）
    ext_no_intr = yaml.safe_load(s4.DEFAULT_HANDEYE_YAML.read_text(encoding="utf-8"))
    ext_no_intr.pop("d405_intrinsics", None)
    hy_no_intr = tmp_path / "no_d405_intrinsics.yaml"
    hy_no_intr.write_text(yaml.safe_dump(ext_no_intr), encoding="utf-8")
    g3_no_intr = s4.verify_real_episode_reprojection_and_chest_mapping(
        s4.DEFAULT_RAW_EPISODE,
        hy_no_intr,
        raw_data=raw_once,
    )
    assert g3_no_intr["status"] == "FAIL"
    assert g3_no_intr["intrinsics_vs_handeye_yaml"]["status"] == "FAIL"

    # Gate 3 动态指尖入盒率（含单帧 748/749 = 99.9% 边界）：报告文案与 SVG 均须保留小数精度 99.9%，严禁四舍五入显示成 100%！
    raw_one_off = dict(raw_once)
    T_hC_real = s4.load_ego_extrinsics_se3(s4.DEFAULT_HANDEYE_YAML)
    T_el_one = [T.copy() for T in raw_once["T_W_El"]]
    T_el_one[176][:3, 3] = T_el_one[176][:3, 3] + 0.35 * (raw_once["T_W_head"][176] @ T_hC_real)[:3, 2]
    raw_one_off["T_W_El"] = T_el_one
    g3_one = s4.verify_real_episode_reprojection_and_chest_mapping(
        s4.DEFAULT_RAW_EPISODE, s4.DEFAULT_HANDEYE_YAML, raw_data=raw_one_off
    )
    assert "L 99.9%" in g3_one["stage5_workspace_semantics"]["note"]
    rep_one = s4.verify_stage_4_state_alignment(
        handeye_yaml=None,
        raw_episode_dir=None,
        lerobot_dataset_dir=None,
        live_joints_json=None,
        live_eef_json=None,
        allow_offline_synthetic=True,
    )
    rep_one["gate_3_reprojection_and_chest_mapping"] = g3_one
    svg_one = s4.generate_stage_4_proof_svg(tmp_path / "proof_999.svg", rep_one)
    svg_one_txt = svg_one.read_text(encoding="utf-8")
    assert "(99.9%/100%)" in svg_one_txt
    assert "(100%/100%)" not in svg_one_txt

    # Gate 4 真实数据集全检
    g4 = s4.verify_lerobot_state_and_umi_ablation(
        s4.DEFAULT_LEROBOT_DATASET,
        raw_episode_dir=s4.DEFAULT_RAW_EPISODE,
        handeye_yaml=s4.DEFAULT_HANDEYE_YAML,
    )
    assert g4["status"] == "PASS"
    assert g4["total_frames"] == 1885
    assert g4["manifest_contract_passed"] is True
    assert g4["state_stats_recompute_passed"] is True
    assert g4["pure_umi_ablation_slice"]["status"] == "PASS"
    assert g4["pure_umi_ablation_slice"]["empty_cameras"] == 1
    assert g4["pika_exporter_parity"]["status"] == "PASS"
    assert g4["pika_exporter_parity"]["parquet_ep0_vs_recomputed_max_abs_diff"] < 1e-6

    # Gate 4 负向变异：截断 727 帧数据集对照真实 episode3（导出器 728 帧），严禁静默跳过，必须判 FAIL！
    ds_727 = _write_synthetic_stage4_dataset(tmp_path / "trunc_727", mode="umi_ego", ep_len=727)
    g4_727 = s4.verify_lerobot_state_and_umi_ablation(
        ds_727,
        raw_episode_dir=s4.DEFAULT_RAW_EPISODE,
        handeye_yaml=s4.DEFAULT_HANDEYE_YAML,
    )
    assert g4_727["status"] == "FAIL"
    assert g4_727["pika_exporter_parity"]["status"] == "FAIL"
    assert "727" in str(g4_727["pika_exporter_parity"]["parquet_ep0_mismatch_reason"])

    # Gate 4 负向变异：ep0 含 NaN 夹爪对照真实 episode3（728 帧），必须判 FAIL 且保持 strict JSON allow_nan=False 零崩溃！
    def _inject_nan_grip(st: np.ndarray) -> np.ndarray:
        st[10, 9] = np.nan
        return st

    ds_nan_728 = _write_synthetic_stage4_dataset(
        tmp_path / "nan_728", mode="umi_ego", ep_len=728, mutate_states=_inject_nan_grip
    )
    g4_nan_728 = s4.verify_lerobot_state_and_umi_ablation(
        ds_nan_728,
        raw_episode_dir=s4.DEFAULT_RAW_EPISODE,
        handeye_yaml=s4.DEFAULT_HANDEYE_YAML,
    )
    assert g4_nan_728["status"] == "FAIL"
    assert g4_nan_728["pika_exporter_parity"]["status"] == "FAIL"
    assert g4_nan_728["pika_exporter_parity"]["parquet_ep0_vs_recomputed_max_abs_diff"] is None
    json.dumps(g4_nan_728, allow_nan=False)

    # Gate 4 负向变异：无关 728 帧纯 UMI 数据集对照真实 episode3，必须逐帧比对并判 FAIL！
    ds_umi_728 = _write_synthetic_stage4_dataset(tmp_path / "unrelated_umi_728", mode="umi", ep_len=728)
    g4_umi_728 = s4.verify_lerobot_state_and_umi_ablation(
        ds_umi_728,
        raw_episode_dir=s4.DEFAULT_RAW_EPISODE,
    )
    assert g4_umi_728["status"] == "FAIL"
    assert g4_umi_728["pika_exporter_parity"]["status"] == "FAIL"
    assert g4_umi_728["pika_exporter_parity"]["parquet_ep0_vs_recomputed_max_abs_diff"] > 1e-3


def test_generate_stage_4_rerun_when_installed(tmp_path: Path) -> None:
    pytest.importorskip("rerun")
    pytest.importorskip("cv2")
    if not (s4.DEFAULT_RAW_EPISODE.is_dir() and s4.DEFAULT_HANDEYE_YAML.is_file()):
        pytest.skip("Real episode3 / handeye YAML not present")
    info = s4.generate_stage_4_rerun(
        tmp_path / "mini_s4.rrd",
        raw_episode_dir=s4.DEFAULT_RAW_EPISODE,
        handeye_yaml=s4.DEFAULT_HANDEYE_YAML,
        stride=60,
        include_video=False,
    )
    assert Path(info["rrd_path"]).is_file()
    assert info["logged_frames"] >= 10
