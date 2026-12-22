#!/usr/bin/env python3
"""Stage 1 -> Stage 5 端到端闭环、四组曲线对比与 AutoLife 310 Rerun 操作回放自动化回归测试。"""

from __future__ import annotations

import json
import math
import re
import shutil
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from unittest import mock

import numpy as np
import pytest

from common.geometry import (
    axis_angle_to_rotmat,
    quat_xyzw_to_rotmat,
    rotmat_to_quat_xyzw,
    rotmat_to_rotvec,
)
import e2e as e2e_pkg
from e2e import dataset_loader, kinematics, playback as e2e, svg_report, validation
from stage_2 import orientation as s21
from stage_2 import se3_alignment as s23
from stage_2 import translation as s22
from stage_3 import action_delta as s3
from stage_4 import state_camera as s4
import stage_5
from stage_5 import (
    DEFAULT_GRIPPER_MAPPER,
    ExecutionMode,
    SafeMotionExecutor,
    SafetyConfig,
)


def _has_module(name: str) -> bool:
    try:
        __import__(name)
        return True
    except Exception:
        return False


HAS_PYARROW = _has_module("pyarrow")
HAS_RERUN = _has_module("rerun") and _has_module("cv2")
HAS_REAL_DATA = e2e.DEFAULT_RAW_EPISODE.is_dir() and e2e.DEFAULT_LEROBOT_DATASET.is_dir()


def _segment_intersects_box(
    x1: float, y1: float, x2: float, y2: float, bx0: float, by0: float, bx1: float, by1: float
) -> bool:
    """Liang-Barsky 精确线段-矩形碰撞检测（覆盖整条线段，而非仅端点）。"""
    dx, dy = x2 - x1, y2 - y1
    t0, t1 = 0.0, 1.0
    for p, q in ((-dx, x1 - bx0), (dx, bx1 - x1), (-dy, y1 - by0), (dy, by1 - y1)):
        if abs(p) < 1e-12:
            if q < 0.0:
                return False
        else:
            r = q / p
            if p < 0.0:
                if r > t1:
                    return False
                t0 = max(t0, r)
            else:
                if r < t0:
                    return False
                t1 = min(t1, r)
    return t0 <= t1


def _assert_svg_geometry_clean(svg_path: Path) -> None:
    root = ET.parse(svg_path).getroot()
    W = float(root.attrib["width"])
    H = float(root.attrib["height"])
    ns = "{http://www.w3.org/2000/svg}"
    font_sizes = {"title": 20.0, "sub": 13.0, "ptitle": 14.0, "tick": 11.0, "leg": 11.0, "badge": 12.0}
    text_boxes: list[tuple[str, float, float, float, float]] = []
    for el in root.findall(f".//{ns}text"):
        txt = (el.text or "").strip()
        if not txt:
            continue
        fs = font_sizes.get(el.attrib.get("class", "tick"), 12.0)
        x, y = float(el.attrib["x"]), float(el.attrib["y"])
        est_w = len(txt) * fs * 0.56
        anchor = el.attrib.get("text-anchor", "start")
        if anchor == "middle":
            x0, x1 = x - 0.5 * est_w, x + 0.5 * est_w
        elif anchor == "end":
            x0, x1 = x - est_w, x
        else:
            x0, x1 = x, x + est_w
        y0, y1 = y - fs * 0.85, y + fs * 0.25
        assert 0.0 <= x0 and x1 <= W and 0.0 <= y0 and y1 <= H, f"Clipped text {txt!r}: {(x0, y0, x1, y1)}"
        text_boxes.append((txt, x0, y0, x1, y1))

    for i in range(len(text_boxes)):
        t1, ax0, ay0, ax1, ay1 = text_boxes[i]
        for j in range(i + 1, len(text_boxes)):
            t2, bx0, by0, bx1, by1 = text_boxes[j]
            assert not (min(ax1, bx1) - max(ax0, bx0) > 1.0 and min(ay1, by1) - max(ay0, by0) > 1.0), (
                f"Text overlap {t1!r} vs {t2!r}"
            )

    for pl in root.findall(f".//{ns}polyline"):
        pts_raw = (pl.attrib.get("points") or "").strip().split()
        pts = [tuple(map(float, p.split(","))) for p in pts_raw]
        for k in range(len(pts) - 1):
            x1, y1 = pts[k]
            x2, y2 = pts[k + 1]
            for txt, bx0, by0, bx1, by1 in text_boxes:
                assert not _segment_intersects_box(x1, y1, x2, y2, bx0, by0, bx1, by1), (
                    f"Segment ({x1},{y1})->({x2},{y2}) intersects text {txt!r}"
                )


def test_7dof_fk_jacobian_ik_and_strict_inputs() -> None:
    """验证 7-DOF FK、解析雅可比、IK 精度及布尔/非有限/标量输入严格拦截。"""
    ik = e2e.Autolife7DofArmIK(e2e.DEFAULT_URDF, neck_deg=(0.0, -25.0, 0.0))
    kin21 = s21.load_urdf_kinematics(e2e.DEFAULT_URDF)

    for side in ("left", "right"):
        cap = side.capitalize()
        lo, hi = ik.joint_limits_rad(side)
        q_test = np.radians(
            np.array([-22.0, -18.0, 14.0, 82.0, -12.0, 8.0, 18.0])
            if side == "left"
            else np.array([18.0, 14.0, -16.0, -88.0, 15.0, -9.0, 22.0])
        )
        T_ours, J_ana = ik.fk_and_jacobian(side, q_test)
        jmap = {"Joint_Neck_Roll": 0.0, "Joint_Neck_Pitch": -25.0, "Joint_Neck_Yaw": 0.0}
        for jn, qv in zip(ik.arm_joint_names(side), q_test):
            jmap[jn] = math.degrees(float(qv))
        T_s21 = kin21.fk(f"Link_{cap}_Wrist_Lower_to_Gripper", jmap, base_link="Link_Zero_Point")
        assert float(np.max(np.abs(T_ours - T_s21))) < 1e-12

        eps = 1e-6
        J_fd = np.zeros((6, 7), dtype=np.float64)
        for k in range(7):
            qp, qm = q_test.copy(), q_test.copy()
            qp[k] += eps
            qm[k] -= eps
            Tp, Tm = ik.fk(side, qp), ik.fk(side, qm)
            J_fd[:3, k] = (Tp[:3, 3] - Tm[:3, 3]) / (2.0 * eps)
            J_fd[3:, k] = rotmat_to_rotvec(Tp[:3, :3] @ Tm[:3, :3].T) / (2.0 * eps)
        assert float(np.max(np.abs(J_ana - J_fd))) < 1e-5

        q_sol, T_ach, pe_mm, re_deg = ik.solve_initial(side, T_ours)
        assert pe_mm < 0.05 and re_deg < 0.01
        assert np.all(q_sol >= lo) and np.all(q_sol <= hi)
        assert float(np.linalg.norm(T_ach[:3, 3] - T_ours[:3, 3])) * 1000.0 < 0.05

    # 严格边界校验（6.3 Ultra P2-2 + Round 2 np.array(True) & tol_pos_m=True/inf）
    with pytest.raises(ValueError):
        ik.fk("left", np.array([True, False, False, False, False, False, False]))
    with pytest.raises(ValueError):
        ik.solve_ik("left", np.eye(4), np.array([math.inf] * 7))
    with pytest.raises(ValueError):
        ik.solve_ik("left", np.eye(4), 0.0)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        ik.solve_ik("left", np.eye(4), np.zeros(7), tol_pos_m=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        ik.solve_ik("left", np.eye(4), np.zeros(7), tol_pos_m=math.inf)
    with pytest.raises(ValueError):
        e2e.AutolifeGripperKinematics.expand_mimic_joints_rad("left", float("nan"))
    with pytest.raises(ValueError):
        e2e.AutolifeGripperKinematics.expand_mimic_joints_rad("left", np.array(True))  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        e2e.VirtualClock().sleep(float("nan"))
    with pytest.raises(ValueError):
        e2e.VirtualClock().sleep(np.array(True))  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        e2e.VirtualClock().sleep(-0.01)


def test_4bar_gripper_361pt_monotonicity_and_backend_atomicity() -> None:
    """验证 361 点全量单调检验（含中间点反转拦截）与后端原子提交/夹爪同步。"""
    s22_off = s22.compute_autolife_translation_offsets(e2e.DEFAULT_URDF)
    gkin = e2e.AutolifeGripperKinematics(s22_off, gripper_mapper=DEFAULT_GRIPPER_MAPPER)
    for side in ("left", "right"):
        res = gkin.verify_full_361_monotonicity(side)
        assert res["status"] == "PASS" and res["points_checked"] == 361

    # 篡改中间档位使曲线非单调，必须被构造函数与 361 点校验拦截
    bad_off = json.loads(json.dumps(s22_off))
    bad_off["arms"]["left"]["opening_curve"][4]["q_deg"] = bad_off["arms"]["left"]["opening_curve"][2]["q_deg"] - 2.0
    with pytest.raises(ValueError, match="strictly increasing"):
        e2e.AutolifeGripperKinematics(bad_off)

    # 后端布尔初值拦截 + 原子发布回滚（6.3 Ultra P2-1/P2-2 & Neon P2-3）
    ik = e2e.Autolife7DofArmIK(e2e.DEFAULT_URDF, neck_deg=e2e.DEFAULT_NECK_DEG)
    T_l0 = ik.fk("left", np.radians([-20.0, -15.0, 10.0, 90.0, 0.0, 0.0, 0.0]))
    T_r0 = ik.fk("right", np.radians([20.0, 15.0, -10.0, -90.0, 0.0, 0.0, 0.0]))
    with pytest.raises(ValueError):
        e2e.AutolifeUrdfSimBackend(
            ik, gkin, initial_T_wrist={"left": T_l0, "right": T_r0}, initial_gripper_01={"left": True, "right": 0.5}  # type: ignore[dict-item]
        )

    clk = e2e.VirtualClock()
    bk = e2e.AutolifeUrdfSimBackend(
        ik, gkin, initial_T_wrist={"left": T_l0, "right": T_r0}, initial_gripper_01={"left": 0.8, "right": 0.8}, clock=clk
    )
    # 首次 EEF 之前调用 publish_gripper 须与 frame_states[0] 同步
    bk.publish_gripper({"left_gripper_target_joints_position": [180.0]})
    assert abs(bk.read_observation().left_gripper_01 - bk.frame_states[0]["left"]["gripper_01"]) < 1e-12

    # 注入右臂 IK 异常，验证左臂状态、已发布命令数与 frame_states 全部原子回滚
    orig_solve = ik.solve_ik
    snap_l_pos = bk.read_observation().left_pos.copy()
    snap_n_eef = len(bk.published_eef_commands)
    snap_n_fs = len(bk.frame_states)

    def _fail_right(side, *args, **kwargs):
        if side == "right":
            raise RuntimeError("injected_right_ik_fail")
        return orig_solve(side, *args, **kwargs)

    with mock.patch.object(ik, "solve_ik", side_effect=_fail_right):
        with pytest.raises(RuntimeError, match="injected_right_ik_fail"):
            bk.publish_eef_pose(
                {
                    "pos_left_in_robot": (T_l0[:3, 3] + np.array([0.002, 0.0, 0.0])).tolist(),
                    "quat_left_in_robot": s21.rotmat_to_quat_xyzw(T_l0[:3, :3]).tolist(),
                    "pos_right_in_robot": T_r0[:3, 3].tolist(),
                    "quat_right_in_robot": s21.rotmat_to_quat_xyzw(T_r0[:3, :3]).tolist(),
                }
            )
    assert np.allclose(bk.read_observation().left_pos, snap_l_pos)
    assert len(bk.published_eef_commands) == snap_n_eef
    assert len(bk.frame_states) == snap_n_fs


def test_offline_synthetic_e2e_fuses_and_adversarial_mutations(tmp_path: Path) -> None:
    """验证离线合成全链路、四组曲线、chunk 边界节拍、三道熔断、以及多类对抗变异拒收。"""
    # 1) 严格路径与参数拦截
    with pytest.raises(ValueError):
        e2e.run_stage_1_to_5_e2e(raw_episode_dir=None, lerobot_dataset_dir=None, allow_offline_synthetic=False)
    with pytest.raises(FileNotFoundError):
        e2e.run_stage_1_to_5_e2e(raw_episode_dir=tmp_path / "missing_raw", lerobot_dataset_dir=None, allow_offline_synthetic=True)
    with pytest.raises(ValueError):
        e2e.run_stage_1_to_5_e2e(raw_episode_dir=None, lerobot_dataset_dir=None, allow_offline_synthetic=True, synthetic_frames=1)
    with pytest.raises(ValueError):
        e2e.run_stage_1_to_5_e2e(raw_episode_dir=None, lerobot_dataset_dir=None, allow_offline_synthetic=True, episode_index=False)  # type: ignore[arg-type]

    # 2) 正常离线合成 PASS（含多 chunk 边界、四组曲线量化对比）
    rep, trace = e2e.run_stage_1_to_5_e2e(
        raw_episode_dir=None,
        lerobot_dataset_dir=None,
        start_offset_m=(0.0, 0.0, 0.0),
        chunk_size=20,
        k_exec=10,
        control_hz=8.0,
        allow_offline_synthetic=True,
        synthetic_frames=36,
    )
    assert rep["overall_status"] == "PASS"
    s5 = rep["stage_5_safe_motion_and_7dof_ik"]
    assert s5["published_steps"] == 35 and s5["backend_eef_commands_recorded"] == 35 and s5["backend_gripper_commands_recorded"] == 35
    assert s5["ik_7dof_kinematics"]["urdf_velocity_limits_ok"] is True
    fc_m = rep["four_curve_stage2_to_4_proof"]
    assert fc_m["right"]["raw_world_vs_base_max_pos_gap_m"] > 0.5
    assert fc_m["right"]["proc_estar_step_max_pos_diff_mm"] < 0.05
    assert fc_m["right"]["raw_gripper_pearson_corr"] < -0.95
    assert fc_m["right"]["proc_gripper_pearson_corr"] > 0.9999
    assert fc_m["inter_hand_H_t_max_pos_diff_mm"] < 0.05

    # 3) 0-step 越界拒收（含单 chunk synthetic_frames=10, k_exec=10）必须使 Stage 4 & Stage 5 全部 FAIL
    for syn_n in (10, 20):
        rep_fail, trace_fail = e2e.run_stage_1_to_5_e2e(
            raw_episode_dir=None,
            lerobot_dataset_dir=None,
            start_offset_m=(0.0, 0.0, 0.25),
            k_exec=10,
            allow_offline_synthetic=True,
            synthetic_frames=syn_n,
        )
        assert rep_fail["overall_status"] == "FAIL"
        assert rep_fail["stage_4_head_camera_and_state_loop"]["status"] == "FAIL"
        assert rep_fail["stage_5_safe_motion_and_7dof_ik"]["status"] == "FAIL"
        assert rep_fail["stage_5_safe_motion_and_7dof_ik"]["quaternion_continuity"]["status"] == "FAIL"
        assert rep_fail["stage_5_safe_motion_and_7dof_ik"]["ik_7dof_kinematics"]["status"] == "FAIL"
    fail_svg = tmp_path / "fail_zero_steps.svg"
    e2e.generate_stage_1_to_5_svg(fail_svg, rep_fail, trace_fail)
    assert "No published ROS2 EEF commands (0 steps)" in fail_svg.read_text(encoding="utf-8")
    _assert_svg_geometry_clean(fail_svg)

    # 4) 篡改 T_B_C_robot (+30mm) 必须被独立 URDF FK 交叉核验拦截（6.3 Ultra P1-4）
    orig_cam = s4.compute_autolife_head_camera_pose

    def _corrupt_cam(*args, **kwargs):
        T = orig_cam(*args, **kwargs).copy()
        T[0, 3] += 0.03
        return T

    with mock.patch.object(s4, "compute_autolife_head_camera_pose", side_effect=_corrupt_cam):
        rep_cam, _ = e2e.run_stage_1_to_5_e2e(
            raw_episode_dir=None,
            lerobot_dataset_dir=None,
            start_offset_m=(0.0, 0.0, 0.0),
            allow_offline_synthetic=True,
            synthetic_frames=20,
        )
    assert rep_cam["stage_4_head_camera_and_state_loop"]["status"] == "FAIL"
    assert rep_cam["overall_status"] == "FAIL"

    # 5) 篡改 action 夹爪或注入 +20mm 共模平移必须被 Stage 3 拦截（6.3 Ultra P1-3 & Neon P1-1）
    orig_syn = dataset_loader.build_synthetic_e2e_episode

    def _mut_grip(*args, **kwargs):
        d = orig_syn(*args, **kwargs)
        d["actions"][:, 9], d["actions"][:, 19] = d["actions"][:, 19].copy(), d["actions"][:, 9].copy()
        return d

    with mock.patch.object(dataset_loader, "build_synthetic_e2e_episode", side_effect=_mut_grip):
        rep_mg, _ = e2e.run_stage_1_to_5_e2e(
            raw_episode_dir=None, lerobot_dataset_dir=None, start_offset_m=(0.0, 0.0, 0.0), allow_offline_synthetic=True, synthetic_frames=20
        )
    assert rep_mg["stage_3_action_chunks"]["status"] == "FAIL" and rep_mg["overall_status"] == "FAIL"

    def _mut_common_shift(*args, **kwargs):
        d = orig_syn(*args, **kwargs)
        d["actions"][0, 0] += 0.02
        d["actions"][0, 10] += 0.02
        return d

    with mock.patch.object(dataset_loader, "build_synthetic_e2e_episode", side_effect=_mut_common_shift):
        rep_cs, _ = e2e.run_stage_1_to_5_e2e(
            raw_episode_dir=None, lerobot_dataset_dir=None, start_offset_m=(0.0, 0.0, 0.0), allow_offline_synthetic=True, synthetic_frames=20
        )
    assert rep_cs["stage_3_action_chunks"]["status"] == "FAIL" and rep_cs["overall_status"] == "FAIL"

    # 5b) 后端漏发指令拦截（6.3 Ultra P1-5）：模拟丢弃最后一条 EEF/夹爪发布必须 FAIL
    orig_pub_grip = e2e.AutolifeUrdfSimBackend.publish_gripper
    call_cnt = [0]

    def _drop_last_grip(self, payload):
        call_cnt[0] += 1
        if call_cnt[0] == 19:
            return
        return orig_pub_grip(self, payload)

    with mock.patch.object(e2e.AutolifeUrdfSimBackend, "publish_gripper", autospec=True, side_effect=_drop_last_grip):
        rep_drop, _ = e2e.run_stage_1_to_5_e2e(
            raw_episode_dir=None, lerobot_dataset_dir=None, start_offset_m=(0.0, 0.0, 0.0), allow_offline_synthetic=True, synthetic_frames=20
        )
    assert rep_drop["stage_5_safe_motion_and_7dof_ik"]["backend_gripper_commands_recorded"] == 18
    assert rep_drop["stage_5_safe_motion_and_7dof_ik"]["status"] == "FAIL"
    assert rep_drop["overall_status"] == "FAIL"

    # 6) 负向物理熔断验证：在 AutolifeUrdfSimBackend 上分别触发甩肘与超速急停
    ik = e2e.Autolife7DofArmIK(e2e.DEFAULT_URDF, neck_deg=e2e.DEFAULT_NECK_DEG)
    gkin = e2e.AutolifeGripperKinematics(s22.compute_autolife_translation_offsets(e2e.DEFAULT_URDF))
    clk = e2e.VirtualClock()
    fs0 = trace["frame_states"][0]
    bk = e2e.AutolifeUrdfSimBackend(
        ik, gkin,
        initial_T_wrist={"left": fs0["left"]["T_wrist"], "right": fs0["right"]["T_wrist"]},
        initial_gripper_01={"left": fs0["left"]["gripper_01"], "right": fs0["right"]["gripper_01"]},
        clock=clk,
    )
    cfg = SafetyConfig(mode=ExecutionMode.CLOSED_LOOP_SAFE, active_arms=("left", "right"), install_signal_handlers=False, enable_runtime_kinematic_fuses=True)
    with SafeMotionExecutor(cfg, backend=bk, monotonic_ns_fn=clk.monotonic_ns, wall_ns_fn=clk.wall_ns_now, sleep_fn=clk.sleep) as ex:
        _ = ex.read_observation()
        clk.sleep(0.05)
        bk._q_rad["left"][3] += math.radians(28.0)
        with pytest.raises(RuntimeError, match="Joint Whip E-Stop"):
            ex.read_observation()
        assert ex.is_estopped is True


@pytest.mark.skipif(not HAS_PYARROW, reason="pyarrow not installed in system python")
def test_lerobot_manifest_and_parquet_strict_mutations(tmp_path: Path) -> None:
    """验证 manifest total_frames/total_episodes、uint8 回绕、1 帧 episode、浮点/空值/交错/乱序均被拦截。"""
    import pyarrow as pa
    import pyarrow.parquet as pq

    def _write_ds(ds_dir: Path, *, deploy_ov=None, info_ov=None, ep_col=None, fr_col=None, gl_col=None) -> None:
        (ds_dir / "meta").mkdir(parents=True, exist_ok=True)
        (ds_dir / "data/chunk-000").mkdir(parents=True, exist_ok=True)
        deploy = {
            "action_semantics": "canonical_e_star_20d",
            "action_chunk_representation": "chunk_anchored_se3",
            "parquet_action_storage": "step_delta_e_star_20d_composable_to_chunk_anchored",
            "expected_state_format": "canonical_c_e_star_20d",
            "rotation_6d_order": "column_major_r00_r10_r20_r01_r11_r21",
            "state_dim": 20,
            "action_dim": 20,
            "control_hz": 30.0,
            "chunk_size": 50,
            "recommended_bringup_k_exec": 10,
        }
        if deploy_ov:
            deploy.update(deploy_ov)
        info = {
            "fps": 30,
            "total_frames": 6,
            "total_episodes": 2,
            "features": {
                "observation.state": {"dtype": "float32", "shape": [20]},
                "action": {"dtype": "float32", "shape": [20]},
            },
        }
        if info_ov:
            info.update(info_ov)
        (ds_dir / "meta/autolife_deploy_meta.json").write_text(json.dumps(deploy), encoding="utf-8")
        (ds_dir / "meta/info.json").write_text(json.dumps(info), encoding="utf-8")
        id_row = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.5] * 2
        n = len(ep_col) if ep_col is not None else 6
        tbl = pa.table(
            {
                "episode_index": ep_col if ep_col is not None else pa.array([0, 0, 0, 1, 1, 1], type=pa.int64()),
                "frame_index": fr_col if fr_col is not None else pa.array([0, 1, 2, 0, 1, 2], type=pa.int64()),
                "index": gl_col if gl_col is not None else pa.array([0, 1, 2, 3, 4, 5], type=pa.int64()),
                "observation.state": pa.array([id_row] * n),
                "action": pa.array([id_row] * n),
            }
        )
        pq.write_table(tbl, ds_dir / "data/chunk-000/file-000.parquet")

    good = tmp_path / "good"
    _write_ds(good)
    assert dataset_loader.load_lerobot_episode_strict(good, episode_index=0)["manifest_mismatches"] == []

    # total_frames mismatch / total_episodes mismatch
    bad_tot = tmp_path / "bad_tot"
    _write_ds(bad_tot, info_ov={"total_frames": 99, "total_episodes": 5})
    mm = dataset_loader.load_lerobot_episode_strict(bad_tot)["manifest_mismatches"]
    assert any("total_frames" in m for m in mm) and any("total_episodes" in m for m in mm)

    # 1-frame episode rejected (BOTH selected and unselected!)
    bad_1f = tmp_path / "bad_1f"
    _write_ds(
        bad_1f,
        info_ov={"total_frames": 4, "total_episodes": 2},
        ep_col=pa.array([0, 1, 1, 1], type=pa.int64()),
        fr_col=pa.array([0, 0, 1, 2], type=pa.int64()),
        gl_col=pa.array([0, 1, 2, 3], type=pa.int64()),
    )
    with pytest.raises(ValueError, match="fewer than 2 frames"):
        dataset_loader.load_lerobot_episode_strict(bad_1f, episode_index=0)
    bad_unsel_1f = tmp_path / "bad_unsel_1f"
    _write_ds(
        bad_unsel_1f,
        info_ov={"total_frames": 4, "total_episodes": 2},
        ep_col=pa.array([0, 0, 0, 1], type=pa.int64()),
        fr_col=pa.array([0, 1, 2, 0], type=pa.int64()),
        gl_col=pa.array([0, 1, 2, 3], type=pa.int64()),
    )
    assert any("fewer than 2 frames" in m for m in dataset_loader.load_lerobot_episode_strict(bad_unsel_1f, episode_index=0)["manifest_mismatches"])

    # Extra multi-file file-001.parquet scanned & flagged when manifest disagrees (6.3 R2 P1-1)
    bad_multi = tmp_path / "bad_multi"
    _write_ds(bad_multi)
    id_row = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.5] * 2
    extra_tbl = pa.table(
        {
            "episode_index": pa.array([2, 2], type=pa.int64()),
            "frame_index": pa.array([0, 1], type=pa.int64()),
            "index": pa.array([6, 7], type=pa.int64()),
            "observation.state": pa.array([id_row] * 2),
            "action": pa.array([id_row] * 2),
        }
    )
    pq.write_table(extra_tbl, bad_multi / "data/chunk-000/file-001.parquet")
    mm_multi = dataset_loader.load_lerobot_episode_strict(bad_multi, episode_index=0)["manifest_mismatches"]
    assert any("total_frames" in m for m in mm_multi) and any("total_episodes" in m for m in mm_multi)

    # uint8 wrap-around detected (256 rows wrapping 255->0)
    bad_u8 = tmp_path / "bad_u8"
    n_u8 = 260
    _write_ds(
        bad_u8,
        info_ov={"total_frames": n_u8, "total_episodes": 1},
        ep_col=pa.array([0] * n_u8, type=pa.uint8()),
        fr_col=pa.array([i % 256 for i in range(n_u8)], type=pa.uint8()),
        gl_col=pa.array([i % 256 for i in range(n_u8)], type=pa.uint8()),
    )
    mm_u8 = dataset_loader.load_lerobot_episode_strict(bad_u8, episode_index=0)["manifest_mismatches"]
    assert any("global index" in m for m in mm_u8) and any("frame_index" in m for m in mm_u8)

    # float/null/interleaved/out-of-order
    bad_float = tmp_path / "bad_float"
    _write_ds(bad_float, ep_col=pa.array([0.0, 0.5, 0.0, 1.0, 1.0, 1.0], type=pa.float64()))
    with pytest.raises(ValueError, match="must be integer"):
        dataset_loader.load_lerobot_episode_strict(bad_float)

    bad_null = tmp_path / "bad_null"
    _write_ds(bad_null, gl_col=pa.array([0, None, 2, 3, 4, 5], type=pa.int64()))
    with pytest.raises(ValueError, match="nulls"):
        dataset_loader.load_lerobot_episode_strict(bad_null)


def test_svg_precision_scale_and_dynamic_banner(tmp_path: Path) -> None:
    """验证 fmt_pct 绝不将 2047/2048 圆整为 100%，SVG 线段-文本框零碰撞且动态展示 FAIL/E-Stop/Flip。"""
    assert svg_report.fmt_pct(1.0) == "100%"
    assert svg_report.fmt_pct(748.0 / 749.0) == "99.9%"
    assert svg_report.fmt_pct(2047.0 / 2048.0) == "99.95%"
    assert "100" not in svg_report.fmt_pct(math.nextafter(1.0, 0.0))

    rep, trace = e2e.run_stage_1_to_5_e2e(
        raw_episode_dir=None, lerobot_dataset_dir=None, start_offset_m=(0.0, 0.0, 0.0), allow_offline_synthetic=True, synthetic_frames=24
    )
    svg_p = tmp_path / "syn.svg"
    e2e.generate_stage_1_to_5_svg(svg_p, rep, trace)
    _assert_svg_geometry_clean(svg_p)

    # 验证 FAIL 报告下绝不硬编码 "0 E-Stops, 0 Flips"
    mut_rep = json.loads(json.dumps(rep))
    mut_rep["overall_status"] = "FAIL"
    mut_rep["stage_5_safe_motion_and_7dof_ik"]["estop_triggered"] = True
    mut_rep["stage_5_safe_motion_and_7dof_ik"]["quaternion_continuity"]["left"]["sign_flips"] = 3
    mut_rep["stage_5_safe_motion_and_7dof_ik"]["quaternion_continuity"]["right"]["sign_flips"] = 2
    svg_fail = tmp_path / "mut_fail.svg"
    e2e.generate_stage_1_to_5_svg(svg_fail, mut_rep, trace)
    txt_fail = svg_fail.read_text(encoding="utf-8")
    assert "1 E-Stops, 5 Flips" in txt_fail
    assert "0 E-Stops, 0 Flips" not in txt_fail
    _assert_svg_geometry_clean(svg_fail)

    if e2e.DEFAULT_OUT_SVG.is_file():
        _assert_svg_geometry_clean(e2e.DEFAULT_OUT_SVG)


@pytest.mark.skipif(not (HAS_PYARROW and HAS_REAL_DATA), reason="requires pyarrow and real bottle_transfer dataset")
def test_real_bottle_transfer_e2e_source_identity_and_report_parity() -> None:
    """验证真实 bottle_transfer_3camera_1 全链路 PASS、跨 episode 错配被拒收、以及落盘报告完全一致。"""
    rep, _ = e2e.run_stage_1_to_5_e2e()
    assert rep["overall_status"] == "PASS"
    assert rep["stage_3_action_chunks"]["source_identity_verification"]["status"] == "PASS"
    s4_r = rep["stage_4_head_camera_and_state_loop"]
    assert s4_r["init_pose_json"] == str(e2e.DEFAULT_INIT_POSE_JSON.resolve())
    assert s4_r["init_pose_live_fk_max_err_mm"] < 0.01
    assert s4_r["init_pose_live_fk_max_rot_err_deg"] < 0.01
    assert s4_r["init_pose_live_head_fk_max_err_mm"] < 0.05
    assert s4_r["init_pose_live_head_fk_max_rot_err_deg"] < 0.05
    assert s4_r["preroll_from_init_pose"]["enabled"] is True
    assert s4_r["preroll_from_init_pose"]["status"] == "PASS"
    assert s4_r["preroll_from_init_pose"]["preroll_steps"] == e2e.DEFAULT_PREROLL_STEPS
    assert s4_r["preroll_from_init_pose"]["frame0_arm_joint_max_err_deg"] < 1e-5
    assert s4_r["preroll_from_init_pose"]["frame0_gripper_max_err"] < 1e-6
    assert s4_r["preroll_from_init_pose"]["arrival_at_ep0_max_pos_err_mm"] < 0.01
    assert set(s4_r["extra_body_joints_deg"].keys()) == set(e2e.AUTOLIFE_LEG_WAIST_JOINTS)
    s5 = rep["stage_5_safe_motion_and_7dof_ik"]
    assert s5["preroll_steps"] == e2e.DEFAULT_PREROLL_STEPS
    assert s5["task_transitions"] == 727
    assert s5["published_steps"] == 727 + e2e.DEFAULT_PREROLL_STEPS
    assert s5["backend_eef_commands_recorded"] == 727 + e2e.DEFAULT_PREROLL_STEPS
    assert s5["backend_gripper_commands_recorded"] == 727 + e2e.DEFAULT_PREROLL_STEPS
    assert s5["clamped_steps"] == 0 and s5["estop_triggered"] is False
    assert s5["ik_7dof_kinematics"]["urdf_velocity_limits_ok"] is True
    assert s5["quaternion_continuity"]["left"]["sign_flips"] == 0
    assert s5["quaternion_continuity"]["right"]["sign_flips"] == 0

    fc_m = rep["four_curve_stage2_to_4_proof"]
    assert fc_m["right"]["raw_local_step_max_pos_diff_mm"] > 1.0
    assert fc_m["right"]["proc_estar_step_max_pos_diff_mm"] < 0.02
    assert fc_m["right"]["raw_gripper_pearson_corr"] < -0.98
    assert fc_m["right"]["proc_gripper_pearson_corr"] > 0.9999
    assert fc_m["inter_hand_H_t_max_pos_diff_mm"] < 0.02

    # 跨源错配检验（6.3 Ultra P1-1）：用 episode5 配 ep0（来自 episode3）必须 FAIL
    ep5 = e2e.DEFAULT_RAW_EPISODE.parent / "episode5"
    if ep5.is_dir():
        rep_mis, _ = e2e.run_stage_1_to_5_e2e(raw_episode_dir=ep5, lerobot_dataset_dir=e2e.DEFAULT_LEROBOT_DATASET)
        assert rep_mis["stage_3_action_chunks"]["source_identity_verification"]["status"] == "FAIL"
        assert rep_mis["overall_status"] == "FAIL"

    # 验证 --no-init-pose（直立零位退回模式）与 --preroll-steps 0 均完整 PASS
    rep_upright, _ = e2e.run_stage_1_to_5_e2e(init_pose_json=None)
    assert rep_upright["overall_status"] == "PASS"
    assert rep_upright["stage_4_head_camera_and_state_loop"]["init_pose_json"] is None
    assert rep_upright["stage_4_head_camera_and_state_loop"]["preroll_from_init_pose"]["enabled"] is False
    assert rep_upright["stage_4_head_camera_and_state_loop"]["extra_body_joints_deg"] == {}
    assert rep_upright["stage_5_safe_motion_and_7dof_ik"]["published_steps"] == 727

    rep_no_pre, _ = e2e.run_stage_1_to_5_e2e(preroll_steps=0)
    assert rep_no_pre["overall_status"] == "PASS"
    assert rep_no_pre["stage_4_head_camera_and_state_loop"]["preroll_from_init_pose"]["enabled"] is False
    assert rep_no_pre["stage_5_safe_motion_and_7dof_ik"]["published_steps"] == 727

    if e2e.DEFAULT_OUT_JSON.is_file():
        saved = json.loads(e2e.DEFAULT_OUT_JSON.read_text(encoding="utf-8"))
        for sec in (
            "overall_status",
            "stage_1_data_filter",
            "stage_2_se3_and_gripper",
            "stage_3_action_chunks",
            "stage_4_head_camera_and_state_loop",
            "stage_5_safe_motion_and_7dof_ik",
            "four_curve_stage2_to_4_proof",
        ):
            assert saved[sec] == rep[sec]


@pytest.mark.skipif(not (HAS_RERUN and HAS_REAL_DATA), reason="requires rerun/cv2 and real bottle_transfer dataset")
def test_rerun_rrd_verify_pure_ascii_4curves_and_decode(tmp_path: Path) -> None:
    """验证 `.rrd` 零告警、100% 纯 ASCII、4 组曲线完整存在、0 颈角兼容及视频/参数边界校验。"""
    import cv2

    rerun_bin = shutil.which("rerun") or str(Path(sys.executable).parent / "rerun")
    assert Path(rerun_bin).is_file()

    rep, trace = e2e.run_stage_1_to_5_e2e(
        raw_episode_dir=None, lerobot_dataset_dir=None, neck_deg=(0.0, 0.0, 0.0), start_offset_m=(0.0, 0.0, 0.0),
        allow_offline_synthetic=True, synthetic_frames=16,
    )
    assert rep["overall_status"] == "PASS"
    with pytest.raises(ValueError):
        e2e.generate_stage_1_to_5_rerun(tmp_path / "bad_q.rrd", trace, jpeg_quality=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        e2e.generate_stage_1_to_5_rerun(tmp_path / "bad_q2.rrd", trace, jpeg_quality=150)
    bad_trace = dict(trace)
    bad_trace["extra_joints_deg"] = {"Joint_Ground_Vehicle_X": 90.0}
    sentinel_rrd = tmp_path / "existing_keep.rrd"
    sentinel_bytes = b"ORIGINAL_RRD_SENTINEL_BYTES"
    sentinel_rrd.write_bytes(sentinel_bytes)
    with pytest.raises(ValueError):
        e2e.generate_stage_1_to_5_rerun(sentinel_rrd, bad_trace, stride=2, include_video=False)
    assert sentinel_rrd.read_bytes() == sentinel_bytes
    bad_prep_trace = dict(trace)
    bad_prep_trace["preroll_steps"] = len(trace["frame_states"])
    with pytest.raises(ValueError):
        e2e.generate_stage_1_to_5_rerun(sentinel_rrd, bad_prep_trace, stride=2, include_video=False)
    assert sentinel_rrd.read_bytes() == sentinel_bytes
    for bad_ab in ("false", -1, 1):
        bad_ab_trace = dict(bad_prep_trace)
        bad_ab_trace["preroll_aborted"] = bad_ab
        with pytest.raises(TypeError, match="preroll_aborted"):
            e2e.generate_stage_1_to_5_rerun(sentinel_rrd, bad_ab_trace, stride=2, include_video=False)
        assert sentinel_rrd.read_bytes() == sentinel_bytes

    syn_rrd = tmp_path / "syn_e2e.rrd"
    meta = e2e.generate_stage_1_to_5_rerun(syn_rrd, trace, stride=2, include_video=False)
    assert meta["animated_urdf_joints_count"] == 26  # 14 arm + 12 gripper (neck=0)

    targets = [syn_rrd]
    if e2e.DEFAULT_OUT_RRD.is_file():
        targets.append(e2e.DEFAULT_OUT_RRD)

    non_ascii_ui = re.compile(r"[^\x00-\x7f\u2500-\u257f\u2026]")
    for rrd_file in targets:
        chk = subprocess.run([rerun_bin, "rrd", "verify", str(rrd_file)], capture_output=True, text=True, check=False)
        assert chk.returncode == 0, f"rerun rrd verify failed on {rrd_file}: {chk.stderr}"
        pr = subprocess.run([rerun_bin, "rrd", "print", "-vvv", str(rrd_file)], capture_output=True, text=True, check=False)
        assert pr.returncode == 0
        for line in pr.stdout.splitlines():
            if "pi0.5微调实验记录" in line:
                continue
            assert not non_ascii_ui.search(line), f"Non-ASCII UI text found in {rrd_file.name}: {line!r}"
        for ent in (
            "autolife/anim_joints/Joint_Left_Elbow",
            "autolife/anim_joints/Joint_Right_Elbow",
            "autolife/anim_joints/Joint_Left_Gripper_Left_Finger",
            "autolife/stage5_safety_box",
            "curves/tab1_raw_xyz/1_raw_pika_R_x",
            "curves/tab1_raw_xyz/2_raw_auto_R_x",
            "curves/tab1_proc_estar_dp/3_proc_pika_R_dx",
            "curves/tab1_proc_estar_dp/4_proc_auto_R_dx",
            "curves/tab1_raw_gripper/1_raw_pika_R_mm",
            "curves/tab1_raw_gripper/2_raw_auto_R_deg",
            "curves/tab1_proc_gripper/3_proc_pika_R_g01",
            "curves/tab1_proc_gripper/4_proc_auto_R_g01",
            "curves/tab3_proc_cam_xyz/3_proc_pika_R_x",
            "curves/tab3_proc_cam_xyz/3_proc_pika_R_y",
            "curves/tab3_proc_cam_xyz/3_proc_pika_R_z",
            "curves/tab3_proc_cam_xyz/4_proc_auto_R_x",
            "curves/tab3_proc_cam_xyz/4_proc_auto_R_y",
            "curves/tab3_proc_cam_xyz/4_proc_auto_R_z",
            "curves/tab3_proc_inter_hand/4_proc_auto_H_x",
            "metrics/quat_left/qx",
        ):
            assert ent in pr.stdout, f"Missing expected entity {ent!r} in {rrd_file.name}"
        if rrd_file == e2e.DEFAULT_OUT_RRD:
            for pose_j in (*e2e.AUTOLIFE_LEG_WAIST_JOINTS, *s4.AUTOLIFE_NECK_JOINTS):
                assert f"autolife/anim_joints/{pose_j}" in pr.stdout, f"Missing synced body/neck joint {pose_j!r}"
    # 实际解析落盘 RRD chunk：校验全部 365x3 张 JPEG 解码、33 关节 26x365+7=9497 行、三时间轴精确落点及首尾帧全身 FK 一致性
    if e2e.DEFAULT_OUT_RRD.is_file():
        import rerun as rr

        def _q_to_R(q: np.ndarray) -> np.ndarray:
            x, y, z, w = [float(v) for v in q]
            return np.array(
                [
                    [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
                    [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
                    [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
                ],
                dtype=np.float64,
            )

        def _dur_ns(v: object) -> int:
            if hasattr(v, "value"):
                return int(getattr(v, "value"))
            if hasattr(v, "total_seconds"):
                return int(round(float(v.total_seconds()) * 1e9))  # type: ignore[union-attr]
            return int(v)  # type: ignore[arg-type]

        reader = rr.chunk.RrdReader(str(e2e.DEFAULT_OUT_RRD))
        n_head = n_lw = n_rw = n_anim = 0
        e_star_by_frame: dict[str, dict[int, np.ndarray]] = {"left": {}, "right": {}}
        cam_origin_rrd: np.ndarray | None = None
        tf_static: dict[tuple[str, str], np.ndarray] = {}
        # 按 (parent, child) 存储每条时间轴记录 (frame, ds_ns, sim_ns, T)
        tf_timeline: dict[tuple[str, str], list[tuple[int, int, int, np.ndarray]]] = {}
        joint_timeline_rows: dict[str, list[tuple[int, int, int]]] = {}
        for ch in reader.stream():
            ep = ch.entity_path
            rb = ch.to_record_batch()
            cols = set(rb.schema.names)
            if ep == "/video/head_rgb":
                for row in rb.column("EncodedImage:blob").to_pylist():
                    if row:
                        img = cv2.imdecode(np.frombuffer(bytes(row[0]), np.uint8), cv2.IMREAD_COLOR)
                        assert img is not None and img.shape == (480, 640, 3)
                        n_head += 1
            elif ep == "/video/left_wrist_rgb":
                for row in rb.column("EncodedImage:blob").to_pylist():
                    if row:
                        img = cv2.imdecode(np.frombuffer(bytes(row[0]), np.uint8), cv2.IMREAD_COLOR)
                        assert img is not None and img.shape == (240, 320, 3)
                        n_lw += 1
            elif ep == "/video/right_wrist_rgb":
                for row in rb.column("EncodedImage:blob").to_pylist():
                    if row:
                        img = cv2.imdecode(np.frombuffer(bytes(row[0]), np.uint8), cv2.IMREAD_COLOR)
                        assert img is not None and img.shape == (240, 320, 3)
                        n_rw += 1
            elif ep.startswith("/autolife/anim_joints/"):
                n_anim += ch.num_rows
            elif ep == "/autolife/head_camera/C_robot_axes" and "Arrows3D:origins" in cols:
                cam_origin_rrd = np.asarray(rb.column("Arrows3D:origins").to_pylist()[0][0], dtype=np.float64)
            elif ep in ("/autolife/e_star/left_axes", "/autolife/e_star/right_axes") and "Arrows3D:origins" in cols:
                side = "left" if "left" in ep else "right"
                frames_col = rb.column("frame").to_pylist()
                orig_col = rb.column("Arrows3D:origins").to_pylist()
                for fr_v, orig_v in zip(frames_col, orig_col):
                    if orig_v and orig_v[0] is not None:
                        e_star_by_frame[side][int(fr_v)] = np.asarray(orig_v[0], dtype=np.float64)
            if {"Transform3D:parent_frame", "Transform3D:child_frame"} <= cols:
                pf = rb.column("Transform3D:parent_frame").to_pylist()
                cf = rb.column("Transform3D:child_frame").to_pylist()
                tr = rb.column("Transform3D:translation").to_pylist() if "Transform3D:translation" in cols else [None] * len(pf)
                qr = rb.column("Transform3D:quaternion").to_pylist() if "Transform3D:quaternion" in cols else [None] * len(pf)
                is_anim = ep.startswith("/autolife/anim_joints/")
                if is_anim:
                    assert {"frame", "dataset_time_s", "sim_time_s"} <= cols
                    fr_list = [int(v) for v in rb.column("frame").to_pylist()]
                    ds_list = [_dur_ns(v) for v in rb.column("dataset_time_s").to_pylist()]
                    sm_list = [_dur_ns(v) for v in rb.column("sim_time_s").to_pylist()]
                    j_short = ep.rsplit("/", 1)[-1]
                    joint_timeline_rows.setdefault(j_short, []).extend(zip(fr_list, ds_list, sm_list))
                for i in range(len(pf)):
                    if not pf[i] or not cf[i]:
                        continue
                    p_name, c_name = pf[i][0], cf[i][0]
                    T = np.eye(4, dtype=np.float64)
                    if tr[i] and tr[i][0] is not None:
                        T[:3, 3] = np.asarray(tr[i][0], dtype=np.float64)
                    if qr[i] and qr[i][0] is not None:
                        T[:3, :3] = _q_to_R(np.asarray(qr[i][0], dtype=np.float64))
                    if is_anim:
                        tf_timeline.setdefault((p_name, c_name), []).append((fr_list[i], ds_list[i], sm_list[i], T))
                    else:
                        tf_static[(p_name, c_name)] = T
        expected_frames = (e2e.DEFAULT_PREROLL_STEPS // 2) + 365
        assert n_head == expected_frames and n_lw == expected_frames and n_rw == expected_frames
        assert n_anim == 26 * expected_frames + 7
        assert len(tf_timeline) == 33
        assert cam_origin_rrd is not None
        prep_end_fr = e2e.DEFAULT_PREROLL_STEPS // 2
        last_fr = expected_frames - 1
        for check_fr in (0, prep_end_fr, last_fr):
            assert check_fr in e_star_by_frame["left"] and check_fr in e_star_by_frame["right"]

        # 严格校验 7 个机身/颈部姿态关节恰好记录 1 行且三条时间轴均精确锚定首帧（pre-roll ds=-3.0s, sim=0），
        # 同时校验全部 26 个臂/爪运动关节在三条时间轴上逐帧严格单调递增（拦截任意中间帧如 13-14 重复时间戳）
        init_ds_ns = -int(round((float(e2e.DEFAULT_PREROLL_STEPS) / e2e.DEFAULT_CONTROL_HZ) * 1e9))
        static_body_joints = set((*e2e.AUTOLIFE_LEG_WAIST_JOINTS, *s4.AUTOLIFE_NECK_JOINTS))
        for jn in static_body_joints:
            rows_j = joint_timeline_rows.get(jn, [])
            assert rows_j == [(0, init_ds_ns, 0)], f"Joint {jn} must be anchored at (0, {init_ds_ns}, 0), got {rows_j}"
        anim_only_joints = set(joint_timeline_rows.keys()) - static_body_joints
        assert len(anim_only_joints) == 26
        for jn in sorted(anim_only_joints):
            rows_j = joint_timeline_rows[jn]
            assert len(rows_j) == expected_frames, f"Joint {jn} expected {expected_frames} rows, got {len(rows_j)}"
            for tl_idx in (0, 1, 2):
                vals_tl = [r[tl_idx] for r in rows_j]
                assert all(vals_tl[i] < vals_tl[i + 1] for i in range(len(vals_tl) - 1)), (
                    f"Joint {jn} timeline[{tl_idx}] not strictly increasing"
                )

        # 在 frame=0（真机初姿）、frame=12（平滑到达 ep0 起手位）与末帧分别对三条时间轴【各自独立】执行 latest-at 复算，
        # 并与独立计算的真机/episode3 真值位姿比对（严禁仅与同文件内部箭头自比）
        def _fk_rrd_on_timeline(target_frame: str, tl_idx: int, q_val: int) -> np.ndarray:
            merged_tf = dict(tf_static)
            for key_edge, recs in tf_timeline.items():
                eligible = [r for r in recs if r[tl_idx] <= q_val]
                assert eligible, f"No transform available for {key_edge} on timeline[{tl_idx}] <= {q_val}"
                best_t = max(r[tl_idx] for r in eligible)
                latest = [r for r in eligible if r[tl_idx] == best_t]
                assert len(latest) == 1, f"Duplicate timestamp {best_t} for {key_edge} on timeline[{tl_idx}]"
                merged_tf[key_edge] = latest[0][3]
            by_child = {c: (p, T) for (p, c), T in merged_tf.items()}
            chain: list[np.ndarray] = []
            cur = target_frame
            while cur in by_child:
                p, T = by_child[cur]
                chain.append(T)
                cur = p
            T_tot = np.eye(4, dtype=np.float64)
            for T in reversed(chain):
                T_tot = T_tot @ T
            return T_tot

        init_data_rrd = e2e.load_rollout_init_pose_json(e2e.DEFAULT_INIT_POSE_JSON)
        ep_gt = dataset_loader.load_lerobot_episode_strict(e2e.DEFAULT_LEROBOT_DATASET, episode_index=0)
        ik_gt = e2e.Autolife7DofArmIK(
            e2e.DEFAULT_URDF,
            neck_deg=init_data_rrd["neck_deg"],
            extra_joints_deg=init_data_rrd["leg_waist_deg"],
            arm_rest_deg=init_data_rrd["arm_rest_deg"],
        )
        T_BC_gt = ik_gt.compute_independent_head_camera_optical_pose()
        m0_gt = s4.map_camera_state_to_autolife_chest(ep_gt["states"][0], T_B_C_robot=T_BC_gt, reference="pad_bbox_center")
        expected_E_gt: dict[int, dict[str, np.ndarray]] = {0: {}, prep_end_fr: {}, last_fr: {}}
        for side in ("left", "right"):
            expected_E_gt[0][side] = s23.autolife_wrist_to_canonical(
                init_data_rrd["measured_T_wrist"][side], side, reference="pad_bbox_center"
            )
            T_e_cur = m0_gt[side]["T_B_E_mapped"].copy()
            T_e_cur[:3, 3] += np.asarray(e2e.DEFAULT_READY_OFFSET_M, dtype=np.float64)
            expected_E_gt[prep_end_fr][side] = T_e_cur.copy()
            for t_k in range(ep_gt["n_frames"] - 1):
                T_e_cur = T_e_cur @ s3.unpack_bimanual_action_20d(ep_gt["actions"][t_k])[side][0]
            expected_E_gt[last_fr][side] = T_e_cur.copy()

        arr_sim_ns = int(round((float(e2e.DEFAULT_PREROLL_STEPS) / e2e.DEFAULT_CONTROL_HZ) * 1e9))
        end_ds_ns = int(round((727.0 / e2e.DATASET_NATIVE_FPS) * 1e9))
        end_sim_ns = int(round((float(727 + e2e.DEFAULT_PREROLL_STEPS) / e2e.DEFAULT_CONTROL_HZ) * 1e9))
        timeline_queries = (
            (0, ((0, 0), (1, init_ds_ns), (2, 0))),
            (prep_end_fr, ((0, prep_end_fr), (1, 0), (2, arr_sim_ns))),
            (last_fr, ((0, last_fr), (1, end_ds_ns), (2, end_sim_ns))),
        )
        for q_fr, tl_specs in timeline_queries:
            for tl_idx, q_val in tl_specs:
                T_cam_rrd = _fk_rrd_on_timeline("autolife/Link_Camera_Head_Forehead", tl_idx, q_val)
                assert float(np.linalg.norm(T_cam_rrd[:3, 3] - cam_origin_rrd) * 1000.0) < 0.01
                for side in ("left", "right"):
                    T_w_rrd = _fk_rrd_on_timeline(f"autolife/Link_{side.capitalize()}_Wrist_Lower_to_Gripper", tl_idx, q_val)
                    T_e_rrd = s23.autolife_wrist_to_canonical(T_w_rrd, side, reference="pad_bbox_center")
                    pe_gt, re_gt = validation.se3_error(expected_E_gt[q_fr][side], T_e_rrd)
                    assert pe_gt < 0.01 and re_gt < 0.01, f"Frame {q_fr} tl={tl_idx} {side} GT err: {pe_gt}mm / {re_gt}deg"
                    assert float(np.linalg.norm(T_e_rrd[:3, 3] - e_star_by_frame[side][q_fr]) * 1000.0) < 0.01

        # 验证前置过渡限幅/中断时：立即在首个限幅步停机，且 RRD 绝不误标 task 帧、0 条曲线、dataset_time_s 严格为负
        rep_ab, tr_ab = e2e.run_stage_1_to_5_e2e(
            raw_episode_dir=None, lerobot_dataset_dir=None, init_pose_json=e2e.DEFAULT_INIT_POSE_JSON,
            start_offset_m=(0.60, 0.0, 0.0), preroll_steps=24, allow_offline_synthetic=True, synthetic_frames=12,
        )
        assert rep_ab["overall_status"] == "FAIL" and tr_ab["preroll_aborted"] is True
        assert rep_ab["stage_5_safe_motion_and_7dof_ik"]["clamped_steps"] <= 1
        assert rep_ab["four_curve_stage2_to_4_proof"]["n_frames"] == 0
        ab_rrd = tmp_path / "aborted_preroll.rrd"
        ab_meta = e2e.generate_stage_1_to_5_rerun(ab_rrd, tr_ab, stride=2, include_video=False)
        assert ab_meta["task_frames_logged"] == 0 and ab_meta["frames_logged"] >= 1
        chk_ab = subprocess.run([rerun_bin, "rrd", "verify", str(ab_rrd)], capture_output=True, text=True, check=False)
        assert chk_ab.returncode == 0, f"Aborted preroll RRD failed verify: {chk_ab.stderr}"
        ab_reader = rr.chunk.RrdReader(str(ab_rrd))
        for ch_ab in ab_reader.stream():
            rb_ab = ch_ab.to_record_batch()
            if ch_ab.entity_path.startswith("/curves/"):
                assert "Scalars:scalars" not in rb_ab.schema.names and "frame" not in rb_ab.schema.names, (
                    f"Aborted preroll logged curve scalar data: {ch_ab.entity_path}"
                )
            if "dataset_time_s" in rb_ab.schema.names:
                for dv in rb_ab.column("dataset_time_s").to_pylist():
                    assert _dur_ns(dv) < 0, f"Aborted preroll must have strictly negative dataset_time_s, got {dv}"


def test_rollout_init_pose_json_sync_and_adversarial_mutations(tmp_path: Path) -> None:
    """验证实机 rollout_init_pose.json 解析、全身 FK 精度以及篡改/通信掉线/非法底盘关节/CLI 参数拒收。"""
    # 1) 真实 rollout_init_pose.json 解析与实机腕/头 FK 双校验（位置 + 姿态）
    assert e2e.DEFAULT_INIT_POSE_JSON.is_file()
    data = e2e.load_rollout_init_pose_json(e2e.DEFAULT_INIT_POSE_JSON)
    ik = e2e.Autolife7DofArmIK(
        e2e.DEFAULT_URDF,
        neck_deg=data["neck_deg"],
        extra_joints_deg=data["leg_waist_deg"],
        arm_rest_deg=data["arm_rest_deg"],
    )
    for side in ("left", "right"):
        T_fk = ik.fk(side, np.radians(data["arm_rest_deg"][side]))
        pe_mm, re_deg = validation.se3_error(data["measured_T_wrist"][side], T_fk)
        assert pe_mm < 0.01 and re_deg < 0.01
        pe_r, re_r = validation.se3_error(data["raw_T_wrist"][side], T_fk)
        assert pe_r < 0.01 and re_r < 0.01
    pe_h, re_h = validation.se3_error(data["measured_T_head"], ik.compute_independent_head_link_pose())
    assert pe_h < 0.05 and re_h < 0.05

    # 2) 非法/缺失/布尔/非单位四元数/通信掉线/半编辑冲突 JSON 均被严格拒收
    with pytest.raises(FileNotFoundError):
        e2e.load_rollout_init_pose_json(tmp_path / "missing_init_pose.json")

    bad_json = tmp_path / "bad_syntax.json"
    bad_json.write_text("{not valid json", encoding="utf-8")
    with pytest.raises(ValueError):
        e2e.load_rollout_init_pose_json(bad_json)

    base_raw = json.loads(e2e.DEFAULT_INIT_POSE_JSON.read_text(encoding="utf-8"))

    # 布尔关节值拦截
    m_bool = json.loads(json.dumps(base_raw))
    m_bool["raw_joints_msg"]["leg_waist_joint_state"]["position"][0] = False
    p_bool = tmp_path / "bool_lw.json"
    p_bool.write_text(json.dumps(m_bool), encoding="utf-8")
    with pytest.raises(ValueError):
        e2e.load_rollout_init_pose_json(p_bool)

    # 非单位四元数拦截（含 norm=0 及 norm=1.009 严格门禁）
    for bad_q in ([0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.009]):
        m_q0 = json.loads(json.dumps(base_raw))
        m_q0["stage5_observation"]["left_quat_xyzw"] = bad_q
        p_q0 = tmp_path / f"bad_quat_{bad_q[-1]}.json"
        p_q0.write_text(json.dumps(m_q0), encoding="utf-8")
        with pytest.raises(ValueError):
            e2e.load_rollout_init_pose_json(p_q0)

    # communication_lost=True 与畸形标志数组均被拦截
    m_comm = json.loads(json.dumps(base_raw))
    m_comm["raw_joints_msg"]["leg_waist_joint_state"]["communication_lost"][1] = True
    p_comm = tmp_path / "comm_lost.json"
    p_comm.write_text(json.dumps(m_comm), encoding="utf-8")
    with pytest.raises(ValueError, match="communication_lost"):
        e2e.load_rollout_init_pose_json(p_comm)

    m_comm_bad = json.loads(json.dumps(base_raw))
    m_comm_bad["raw_joints_msg"]["neck_joint_state"]["communication_lost"] = [0, 0, 0]
    p_comm_bad = tmp_path / "comm_malformed.json"
    p_comm_bad.write_text(json.dumps(m_comm_bad), encoding="utf-8")
    with pytest.raises(ValueError, match="communication_lost"):
        e2e.load_rollout_init_pose_json(p_comm_bad)

    # stage5_observation.neck_deg 与 raw_joints_msg 冲突拦截；夹爪镜像冲突拦截
    m_mis = json.loads(json.dumps(base_raw))
    m_mis["stage5_observation"]["neck_deg"][1] += 5.0
    p_mis = tmp_path / "neck_mismatch.json"
    p_mis.write_text(json.dumps(m_mis), encoding="utf-8")
    with pytest.raises(ValueError):
        e2e.load_rollout_init_pose_json(p_mis)

    m_gmis = json.loads(json.dumps(base_raw))
    m_gmis["stage5_observation"]["left_gripper_01"] = 0.90
    p_gmis = tmp_path / "grip_mismatch.json"
    p_gmis.write_text(json.dumps(m_gmis), encoding="utf-8")
    with pytest.raises(ValueError, match="left_gripper_01"):
        e2e.load_rollout_init_pose_json(p_gmis)

    # 缺失或 null 的 raw_joints_msg.left_gripper_state 必须被拒收（防绕过夹爪交叉校验）
    m_gnull = json.loads(json.dumps(base_raw))
    m_gnull["raw_joints_msg"]["left_gripper_state"] = None
    p_gnull = tmp_path / "grip_null.json"
    p_gnull.write_text(json.dumps(m_gnull), encoding="utf-8")
    with pytest.raises(ValueError, match="left_gripper_state"):
        e2e.load_rollout_init_pose_json(p_gnull)

    # AutolifeUrdfSimBackend：initial_q_rad 偏离、缺臂/非映射、NaN 腕部目标均须拒收
    gkin = e2e.AutolifeGripperKinematics(s22.compute_autolife_translation_offsets(e2e.DEFAULT_URDF))
    bad_q = {"left": np.radians(data["arm_rest_deg"]["left"] + np.array([5.0, 0, 0, 0, 0, 0, 0])), "right": np.radians(data["arm_rest_deg"]["right"])}
    with pytest.raises(ValueError, match="diverges"):
        e2e.AutolifeUrdfSimBackend(
            ik, gkin,
            initial_T_wrist=data["measured_T_wrist"],
            initial_gripper_01=data["initial_gripper_01"],
            initial_q_rad=bad_q,
        )
    for bad_partial in ({"left": np.radians(data["arm_rest_deg"]["left"])}, [1, 2, 3]):
        with pytest.raises(ValueError, match="initial_q_rad"):
            e2e.AutolifeUrdfSimBackend(
                ik, gkin,
                initial_T_wrist=data["measured_T_wrist"],
                initial_gripper_01=data["initial_gripper_01"],
                initial_q_rad=bad_partial,  # type: ignore[arg-type]
            )
    nan_T = {"left": data["measured_T_wrist"]["left"].copy(), "right": data["measured_T_wrist"]["right"].copy()}
    nan_T["left"][0, 3] = float("nan")
    with pytest.raises(ValueError, match="non-finite"):
        e2e.AutolifeUrdfSimBackend(
            ik, gkin,
            initial_T_wrist=nan_T,
            initial_gripper_01=data["initial_gripper_01"],
            initial_q_rad={s: np.radians(data["arm_rest_deg"][s]) for s in ("left", "right")},
        )
    # 混杂布尔与浮点数的嵌套列表 SE(3) 矩阵必须被拒收（防 NumPy 隐式强转）
    mixed_bool_T = {
        "left": [[True, 0.0, 0.0, 0.25], [0.0, 1.0, 0.0, 0.2], [0.0, 0.0, 1.0, 0.98], [0.0, 0.0, 0.0, 1.0]],
        "right": data["measured_T_wrist"]["right"].tolist(),
    }
    with pytest.raises(ValueError, match="bool"):
        e2e.AutolifeUrdfSimBackend(
            ik, gkin,
            initial_T_wrist=mixed_bool_T,  # type: ignore[arg-type]
            initial_gripper_01=data["initial_gripper_01"],
        )

    # preroll_steps > 0 无 init_pose_json 拒收；过短前置步数触发限幅须在首个限幅步立即中止且零任务帧
    with pytest.raises(ValueError, match="preroll_steps"):
        e2e.run_stage_1_to_5_e2e(
            raw_episode_dir=None, lerobot_dataset_dir=None, init_pose_json=None,
            preroll_steps=10, allow_offline_synthetic=True, synthetic_frames=12,
        )
    rep_fast_prep, tr_fast_prep = e2e.run_stage_1_to_5_e2e(
        raw_episode_dir=None, lerobot_dataset_dir=None, init_pose_json=e2e.DEFAULT_INIT_POSE_JSON,
        start_offset_m=(0.0, 0.0, -0.05), preroll_steps=2, allow_offline_synthetic=True, synthetic_frames=12,
    )
    assert rep_fast_prep["stage_4_head_camera_and_state_loop"]["preroll_from_init_pose"]["status"] == "FAIL"
    assert rep_fast_prep["stage_4_head_camera_and_state_loop"]["chunk_boundaries_verified"] == 0
    assert rep_fast_prep["four_curve_stage2_to_4_proof"]["n_frames"] == 0
    assert rep_fast_prep["stage_5_safe_motion_and_7dof_ik"]["clamped_steps"] == 1
    assert rep_fast_prep["stage_5_safe_motion_and_7dof_ik"]["published_steps"] == 1
    assert rep_fast_prep["overall_status"] == "FAIL"
    svg_fast = tmp_path / "fast_prep_fail.svg"
    e2e.generate_stage_1_to_5_svg(svg_fast, rep_fast_prep, tr_fast_prep)
    _assert_svg_geometry_clean(svg_fast)

    # 前置过渡分块验证：preroll_steps=30 @ 8 Hz 与 preroll_steps=24 @ 5 Hz 均绝不触发 3s 锚点过期
    for p_steps, p_hz in ((30, 8.0), (24, 5.0)):
        rep_long, _ = e2e.run_stage_1_to_5_e2e(
            raw_episode_dir=None, lerobot_dataset_dir=None, init_pose_json=e2e.DEFAULT_INIT_POSE_JSON,
            start_offset_m=(0.0, 0.0, -0.05), preroll_steps=p_steps, control_hz=p_hz,
            allow_offline_synthetic=True, synthetic_frames=12,
        )
        assert rep_long["overall_status"] == "PASS"
        assert rep_long["stage_5_safe_motion_and_7dof_ik"]["published_steps"] == p_steps + 11

    # 覆盖 Joint_Waist_Yaw=5° 与 init_pose_json 联用时，必须如实暴露 ~31mm/5° 实机初姿偏差并 Stage 4 FAIL
    rep_yaw_ovr, _ = e2e.run_stage_1_to_5_e2e(
        raw_episode_dir=None, lerobot_dataset_dir=None, init_pose_json=e2e.DEFAULT_INIT_POSE_JSON,
        extra_joints_deg={"Joint_Waist_Yaw": 5.0}, start_offset_m=(0.0, 0.0, -0.05),
        allow_offline_synthetic=True, synthetic_frames=12,
    )
    assert rep_yaw_ovr["stage_4_head_camera_and_state_loop"]["init_pose_live_fk_max_err_mm"] > 25.0
    assert rep_yaw_ovr["stage_4_head_camera_and_state_loop"]["init_pose_live_fk_max_rot_err_deg"] > 4.5
    assert rep_yaw_ovr["stage_4_head_camera_and_state_loop"]["status"] == "FAIL"
    assert rep_yaw_ovr["overall_status"] == "FAIL"

    # 前置过渡中断时 CLI 仍安全落盘 JSON 与 SVG 并返回 rc=1（不崩溃）
    ab_json = tmp_path / "aborted_cli.json"
    ab_svg = tmp_path / "aborted_cli.svg"
    rc_ab = e2e.main([
        "--offline-synthetic",
        "--init-pose-json", str(e2e.DEFAULT_INIT_POSE_JSON),
        "--ready-offset-x-m", "0.60",
        "--preroll-steps", "24",
        "--skip-rrd",
        "--out-json", str(ab_json),
        "--out-svg", str(ab_svg),
    ])
    assert rc_ab == 1 and ab_json.is_file() and ab_svg.is_file()
    assert json.loads(ab_json.read_text(encoding="utf-8"))["overall_status"] == "FAIL"
    _assert_svg_geometry_clean(ab_svg)

    # 3) Autolife7DofArmIK 非法 extra_joints_deg（含底盘 prismatic/base 关节、冲突关节、超限位）拦截
    for bad_extra in (
        {"Joint_NonExistent": 10.0},
        {"Joint_Ground_Vehicle_X": 90.0},
        {"Joint_Ground_Vehicle_Y": 1.0},
        {"Joint_Ground_Vehicle_Z": 30.0},
        {"Joint_Neck_Pitch": -10.0},
        {"Joint_Left_Elbow": 30.0},
        {"Joint_Left_Gripper": 10.0},
        {"Joint_Ankle": 120.0},
    ):
        with pytest.raises(ValueError):
            e2e.Autolife7DofArmIK(e2e.DEFAULT_URDF, extra_joints_deg=bad_extra)
    with pytest.raises(ValueError):
        e2e.Autolife7DofArmIK(e2e.DEFAULT_URDF, neck_deg=(0.0, -90.0, 0.0))

    # 4) 严格门禁篡改验证：0.20 mm 位置误差、0.06 deg 姿态误差、raw_eef_msg 200mm 偏移、双镜像 neck_yaw 归零均须 Stage 4 FAIL
    m_pos = json.loads(json.dumps(base_raw))
    m_pos["stage5_observation"]["left_pos"][0] += 0.0002
    p_pos = tmp_path / "tampered_pos_0p2mm.json"
    p_pos.write_text(json.dumps(m_pos), encoding="utf-8")
    rep_tp, _ = e2e.run_stage_1_to_5_e2e(
        raw_episode_dir=None, lerobot_dataset_dir=None, init_pose_json=p_pos,
        start_offset_m=(0.0, 0.0, 0.0), allow_offline_synthetic=True, synthetic_frames=12,
    )
    assert rep_tp["stage_4_head_camera_and_state_loop"]["init_pose_live_fk_max_err_mm"] > 0.15
    assert rep_tp["stage_4_head_camera_and_state_loop"]["status"] == "FAIL" and rep_tp["overall_status"] == "FAIL"

    m_rot = json.loads(json.dumps(base_raw))
    R_orig = quat_xyzw_to_rotmat(m_rot["stage5_observation"]["left_quat_xyzw"])
    R_pert = R_orig @ axis_angle_to_rotmat(np.array([0.0, 0.0, 1.0]), math.radians(0.06))
    m_rot["stage5_observation"]["left_quat_xyzw"] = rotmat_to_quat_xyzw(R_pert).tolist()
    p_rot = tmp_path / "tampered_rot_0p06deg.json"
    p_rot.write_text(json.dumps(m_rot), encoding="utf-8")
    rep_tr, _ = e2e.run_stage_1_to_5_e2e(
        raw_episode_dir=None, lerobot_dataset_dir=None, init_pose_json=p_rot,
        start_offset_m=(0.0, 0.0, 0.0), allow_offline_synthetic=True, synthetic_frames=12,
    )
    assert rep_tr["stage_4_head_camera_and_state_loop"]["init_pose_live_fk_max_err_mm"] < 0.01
    assert rep_tr["stage_4_head_camera_and_state_loop"]["init_pose_live_fk_max_rot_err_deg"] > 0.055
    assert rep_tr["stage_4_head_camera_and_state_loop"]["status"] == "FAIL" and rep_tr["overall_status"] == "FAIL"

    m_raweef = json.loads(json.dumps(base_raw))
    m_raweef["raw_eef_msg"]["left_eef_pose"]["position"][0] += 0.20
    p_raweef = tmp_path / "tampered_raweef.json"
    p_raweef.write_text(json.dumps(m_raweef), encoding="utf-8")
    rep_re, _ = e2e.run_stage_1_to_5_e2e(
        raw_episode_dir=None, lerobot_dataset_dir=None, init_pose_json=p_raweef,
        start_offset_m=(0.0, 0.0, 0.0), allow_offline_synthetic=True, synthetic_frames=12,
    )
    assert rep_re["stage_4_head_camera_and_state_loop"]["init_pose_live_fk_max_err_mm"] > 190.0
    assert rep_re["stage_4_head_camera_and_state_loop"]["status"] == "FAIL" and rep_re["overall_status"] == "FAIL"

    m_nyaw = json.loads(json.dumps(base_raw))
    m_nyaw["raw_joints_msg"]["neck_joint_state"]["position"][2] = 0.0
    m_nyaw["stage5_observation"]["neck_deg"][2] = 0.0
    p_nyaw = tmp_path / "tampered_neck_yaw.json"
    p_nyaw.write_text(json.dumps(m_nyaw), encoding="utf-8")
    rep_ny, _ = e2e.run_stage_1_to_5_e2e(
        raw_episode_dir=None, lerobot_dataset_dir=None, init_pose_json=p_nyaw,
        start_offset_m=(0.0, 0.0, 0.0), allow_offline_synthetic=True, synthetic_frames=12,
    )
    assert rep_ny["stage_4_head_camera_and_state_loop"]["init_pose_live_head_fk_max_rot_err_deg"] > 4.0
    assert rep_ny["stage_4_head_camera_and_state_loop"]["status"] == "FAIL" and rep_ny["overall_status"] == "FAIL"

    # 5) 显式传入 DEFAULT_INIT_POSE_JSON 与离线 CLI 参数边界（不静默忽略、--neck-pitch-deg 保留 roll/yaw、冲突参数报错）
    rep_explicit_def, _ = e2e.run_stage_1_to_5_e2e(
        raw_episode_dir=None,
        lerobot_dataset_dir=None,
        init_pose_json=e2e.DEFAULT_INIT_POSE_JSON,
        start_offset_m=(0.0, 0.0, -0.05),
        allow_offline_synthetic=True,
        synthetic_frames=12,
    )
    assert rep_explicit_def["overall_status"] == "PASS"
    assert rep_explicit_def["stage_4_head_camera_and_state_loop"]["preroll_from_init_pose"]["status"] == "PASS"
    assert rep_explicit_def["stage_4_head_camera_and_state_loop"]["preroll_from_init_pose"]["frame0_arm_joint_max_err_deg"] == 0.0
    assert rep_explicit_def["stage_4_head_camera_and_state_loop"]["init_pose_json"] == str(e2e.DEFAULT_INIT_POSE_JSON.resolve())
    assert set(rep_explicit_def["stage_4_head_camera_and_state_loop"]["extra_body_joints_deg"].keys()) == set(
        e2e.AUTOLIFE_LEG_WAIST_JOINTS
    )

    with pytest.raises(FileNotFoundError):
        e2e.main([
            "--offline-synthetic",
            "--init-pose-json", str(tmp_path / "nonexistent_cli.json"),
            "--skip-rrd", "--skip-svg", "--out-json", str(tmp_path / "unused.json"),
        ])
    with pytest.raises(SystemExit) as exc_conflict:
        e2e.main([
            "--no-init-pose",
            "--init-pose-json", str(e2e.DEFAULT_INIT_POSE_JSON),
            "--skip-rrd", "--skip-svg",
        ])
    assert exc_conflict.value.code == 2

    out_cli_json = tmp_path / "cli_neck_pitch.json"
    live_pitch = float(data["neck_deg"][1])
    rc_cli = e2e.main([
        "--offline-synthetic",
        "--init-pose-json", str(e2e.DEFAULT_INIT_POSE_JSON),
        "--neck-pitch-deg", f"{live_pitch:.9f}",
        "--ready-offset-x-m", "0.0",
        "--skip-rrd", "--skip-svg",
        "--out-json", str(out_cli_json),
    ])
    assert rc_cli == 0
    cli_rep = json.loads(out_cli_json.read_text(encoding="utf-8"))
    nk_cli = cli_rep["stage_4_head_camera_and_state_loop"]["neck_deg"]
    assert abs(nk_cli[0] - round(float(data["neck_deg"][0]), 3)) < 1e-6
    assert abs(nk_cli[1] - round(live_pitch, 3)) < 1e-6
    assert abs(nk_cli[2] - round(float(data["neck_deg"][2]), 3)) < 1e-6

    # 6) 离线合成模式叠加自定义下肢微屈 extra_joints_deg 时，Stage 4/5 闭环仍正常 PASS
    rep_syn_crouch, _ = e2e.run_stage_1_to_5_e2e(
        raw_episode_dir=None,
        lerobot_dataset_dir=None,
        neck_deg=(0.0, -25.0, 0.0),
        extra_joints_deg={"Joint_Ankle": 10.0, "Joint_Knee": 20.0, "Joint_Waist_Pitch": 10.0},
        start_offset_m=(0.0, 0.0, -0.05),
        allow_offline_synthetic=True,
        synthetic_frames=16,
    )
    assert rep_syn_crouch["overall_status"] == "PASS"
    assert rep_syn_crouch["stage_4_head_camera_and_state_loop"]["extra_body_joints_deg"]["Joint_Knee"] == 20.0


def test_stage5_c1_exports_intact() -> None:
    """确认 Stage 5 契约 C1 全部 65 个公开导出符号完整可用。"""
    assert len(stage_5.__all__) == 65
    for sym in stage_5.__all__:
        assert hasattr(stage_5, sym), f"Missing C1 symbol {sym!r}"


def test_validate_se3_matrix_rejects_strings_masked_and_complex() -> None:
    """P2-02 回归：validate_se3_matrix 必须拒绝字符串、MaskedArray 与复数 4x4 单位阵。"""
    assert np.allclose(validation.validate_se3_matrix(np.eye(4), "T_ok"), np.eye(4), atol=1e-12)
    bad_matrices: tuple[object, ...] = (
        np.eye(4).astype(str),
        [
            ["1", "0", "0", "0"],
            ["0", "1", "0", "0"],
            ["0", "0", "1", "0"],
            ["0", "0", "0", "1"],
        ],
        np.ma.masked_array(np.eye(4), mask=np.zeros((4, 4), dtype=bool)),
        np.eye(4, dtype=np.complex128) + 1j * np.eye(4),
        [
            [1 + 1j, 0, 0, 0],
            [0, 1, 0, 0],
            [0, 0, 1, 0],
            [0, 0, 0, 1],
        ],
    )
    for bad_T in bad_matrices:
        with pytest.raises(ValueError):
            validation.validate_se3_matrix(bad_T, "T_bad")


def test_e2e_package_exports_and_offline_rerun_smoke(tmp_path: Path) -> None:
    """验证 e2e.kinematics / e2e / e2e.playback 公共导出一致（供 pika_studio 复用），并做离线 RRD 冒烟验收。"""
    shared_kin_syms = (
        "AUTOLIFE_LEG_WAIST_JOINTS",
        "Autolife7DofArmIK",
        "AutolifeGripperKinematics",
        "load_rollout_init_pose_json",
    )
    for sym in shared_kin_syms:
        obj = getattr(kinematics, sym)
        assert getattr(e2e_pkg, sym) is obj
        assert getattr(e2e, sym) is obj

    if not HAS_RERUN:
        return
    rep, trace = e2e.run_stage_1_to_5_e2e(
        raw_episode_dir=None,
        lerobot_dataset_dir=None,
        neck_deg=(0.0, 0.0, 0.0),
        start_offset_m=(0.0, 0.0, 0.0),
        allow_offline_synthetic=True,
        synthetic_frames=16,
    )
    assert rep["overall_status"] == "PASS"
    syn_rrd = tmp_path / "offline_smoke.rrd"
    meta = e2e.generate_stage_1_to_5_rerun(syn_rrd, trace, stride=2, include_video=False)
    assert meta["animated_urdf_joints_count"] == 26
    rerun_bin = shutil.which("rerun") or str(Path(sys.executable).parent / "rerun")
    if Path(rerun_bin).is_file():
        chk = subprocess.run([rerun_bin, "rrd", "verify", str(syn_rrd)], capture_output=True, text=True, check=False)
        assert chk.returncode == 0, f"rerun rrd verify failed: {chk.stderr}"
