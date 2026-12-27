#!/usr/bin/env python3
"""``data_pipeline`` 数据探测器、输出路径持久化、``log.json`` 与交互启动器单元测试。"""

from __future__ import annotations

import ast
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import zlib

import pytest

from tests.table_fixture import write_synthetic_table_calibration

from data_pipeline import dataset_inspector as inspector
from data_pipeline import interactive_cli as cli
from data_pipeline import launcher_state as state
from data_pipeline import pi05_export
import embodiment_specs


def _make_minimal_png(width: int = 640, height: int = 480) -> bytes:
    """构造仅含合法 PNG IHDR/IEND 的最小字节流，用于分辨率探测测试。"""
    sig = b"\x89PNG\r\n\x1a\n"
    ihdr_data = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    ihdr_crc = zlib.crc32(b"IHDR" + ihdr_data) & 0xFFFFFFFF
    ihdr = struct.pack(">I", len(ihdr_data)) + b"IHDR" + ihdr_data + struct.pack(">I", ihdr_crc)
    iend_crc = zlib.crc32(b"IEND") & 0xFFFFFFFF
    iend = struct.pack(">I", 0) + b"IEND" + struct.pack(">I", iend_crc)
    return sig + ihdr + iend


def _write_raw_episode(ep_dir: Path, *, n_frames: int = 35, include_head: bool = True, task: str = "") -> None:
    t0 = 1_700_000_000.0
    dt = 1.0 / 30.0
    png_bytes = _make_minimal_png(640, 480)
    cams = ["camera/color/pikaDepthCamera_l", "camera/color/pikaDepthCamera_r"]
    if include_head:
        cams.insert(0, "camera/color/pikaDepthCamera_h")
    for ch in cams:
        d = ep_dir / ch
        d.mkdir(parents=True, exist_ok=True)
        for i in range(n_frames):
            (d / f"{t0 + i * dt:.6f}.png").write_bytes(png_bytes)

    high_ts = [t0 - 0.01 + i * (dt / 4.0) for i in range(n_frames * 4 + 8)]
    poses = ["localization/pose/pika_l", "localization/pose/pika_r"]
    if include_head:
        poses.insert(0, "localization/pose/pika_h")
    for ch in poses:
        d = ep_dir / ch
        d.mkdir(parents=True, exist_ok=True)
        for idx, ts in enumerate(high_ts):
            (d / f"{ts:.6f}.json").write_text(
                json.dumps({"x": 0.001 * idx, "y": 0.0, "z": 0.5, "roll": 0.0, "pitch": 0.0, "yaw": 0.0}),
                encoding="utf-8",
            )
    for ch in ("gripper/encoder/pika_l", "gripper/encoder/pika_r"):
        d = ep_dir / ch
        d.mkdir(parents=True, exist_ok=True)
        for ts in high_ts:
            (d / f"{ts:.6f}.json").write_text('{"angle": 0.5, "distance": 0.06}\n', encoding="utf-8")

    inst = {"full-instructions": [task] if task else ["null"], "segment-instructions": []}
    (ep_dir / "instructions.json").write_text(json.dumps(inst), encoding="utf-8")


def test_no_hardcoded_local_paths_in_new_modules() -> None:
    repo_root = Path(__file__).resolve().parents[3]
    pkg_dir = repo_root / "policy" / "data_pipeline"
    for py_path in sorted(pkg_dir.rglob("*.py")):
        rel = py_path.relative_to(repo_root)
        src = py_path.read_text(encoding="utf-8")
        assert "/home/shawn" not in src, f"Hardcoded home path found in {rel}"
        assert "pika_datasets" not in src, f"Hardcoded pika_datasets path found in {rel}"
        assert "pika_studio" not in src, f"Hardcoded pika_studio path found in {rel}"


def test_data_pipeline_architecture_and_ast_dependency_boundary() -> None:
    """AST 依赖边界与单一真源门禁：禁止反向导入同层/上层包、禁止退役旧子模块、禁止双写通道名与私写重复辅助函数。"""
    repo_root = Path(__file__).resolve().parents[3]
    pkg_dir = repo_root / "policy" / "data_pipeline"
    py_files = sorted(pkg_dir.rglob("*.py"))
    assert py_files, "No Python files found under data_pipeline/"

    stdlib_tops = set(sys.stdlib_module_names) | set(sys.builtin_module_names)
    allowed_third_party_tops = {"numpy", "pyarrow", "cv2", "torch", "lerobot"}
    allowed_repo_tops = {
        "data_pipeline",
        "se3_math",
        "rigid_body",
        "relative_pose",
        "spatial_calibration",
        "embodiment_specs",
        "virtual_camera",
        "gripper_mapping",
        "policy_contract",
    }
    allowed_tops = stdlib_tops | allowed_third_party_tops | allowed_repo_tops

    forbidden_repo_tops = {
        "robot_safety",
        "robot_posture",
        "device_connect",
        "robot_kinematics",
        "train",
        "inference",
        "verification",
        "studio",
    }
    retired_module_prefixes = (
        "relative_pose.contract_20d",
        "relative_pose.camera_relative_state",
        "relative_pose.initial_anchored_state",
        "relative_pose.local_action_delta",
        "relative_pose.inter_hand_state",
        "relative_pose.gripper_norm",
        "relative_pose.canonical_frame",
        "rigid_body.pika_extrinsics",
    )
    forbidden_func_defs = {
        "_strict_bool",
        "_req_finite_float",
        "_frozen_vec",
        "_bound",
        "_load_pose_json_se3",
        "clamp_pika_gripper_m",
        "quat_xyzw_to_rotmat_euclidean",
    }
    core_pika_channels = {
        embodiment_specs.HEAD_RAW_CHANNEL,
        embodiment_specs.LEFT_RAW_CHANNEL,
        embodiment_specs.RIGHT_RAW_CHANNEL,
        embodiment_specs.HEAD_POSE_CHANNEL,
        embodiment_specs.LEFT_POSE_CHANNEL,
        embodiment_specs.RIGHT_POSE_CHANNEL,
        embodiment_specs.LEFT_GRIPPER_CHANNEL,
        embodiment_specs.RIGHT_GRIPPER_CHANNEL,
    }

    for py_path in py_files:
        rel = py_path.relative_to(repo_root).as_posix()
        src = py_path.read_text(encoding="utf-8")
        assert "quat_xyzw_to_rotmat_euclidean" not in src, f"Retired quaternion helper leaked in {rel}"
        assert "clamp_pika_gripper_m" not in src, f"Redundant clamp_pika_gripper_m alias leaked in {rel}"
        tree = ast.parse(src, filename=str(py_path))

        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    full = alias.name
                    top = full.split(".")[0]
                    assert top not in forbidden_repo_tops, f"Forbidden import {full!r} in {rel}"
                    assert not full.startswith(retired_module_prefixes), f"Retired module {full!r} in {rel}"
                    assert top in allowed_tops, f"Unapproved dependency {full!r} in {rel}"
            elif isinstance(node, ast.ImportFrom) and node.module:
                full = node.module
                top = full.split(".")[0]
                assert top not in forbidden_repo_tops, f"Forbidden from-import {full!r} in {rel}"
                assert not full.startswith(retired_module_prefixes), f"Retired module {full!r} in {rel}"
                assert top in allowed_tops, f"Unapproved dependency {full!r} in {rel}"
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                assert node.name not in forbidden_func_defs, f"Forbidden duplicate helper {node.name!r} in {rel}"
            elif isinstance(node, ast.Constant) and isinstance(node.value, str):
                assert node.value not in core_pika_channels, (
                    f"Hardcoded Pika channel literal {node.value!r} in {rel}; import from embodiment_specs instead."
                )

    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(
        str(repo_root / s) if s else str(repo_root)
        for s in ("", "core", "embodiment", "policy", "robot_ops")
    )
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    probe_code = (
        "import sys\n"
        "import data_pipeline\n"
        "for bad in (\n"
        "    'torch', 'lerobot', 'cv2', 'scipy', 'rerun', 'rclpy', 'yaml',\n"
        "    'robot_safety', 'robot_posture', 'device_connect', 'robot_kinematics',\n"
        "    'train', 'inference', 'verification', 'studio',\n"
        "):\n"
        "    assert bad not in sys.modules, f'Forbidden module loaded at import time: {bad}'\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", probe_code],
        cwd=str(repo_root),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Top-level import isolation probe failed:\n{proc.stderr}\n{proc.stdout}"


def test_inspector_classifies_and_summarizes_raw_dataset_and_collection(tmp_path: Path) -> None:
    ds_dir = tmp_path / "sample_raw_batch"
    _write_raw_episode(ds_dir / "episode0", n_frames=35, task="pick bottle")
    _write_raw_episode(ds_dir / "episode2", n_frames=40, task="pick bottle")
    _write_raw_episode(ds_dir / "episode10", n_frames=45, task="pick bottle")

    assert inspector.classify_path(tmp_path) == "collection_root"
    assert inspector.classify_path(ds_dir) == "raw_dataset"
    assert inspector.classify_path(ds_dir / "episode0") == "raw_single_episode"

    entries = inspector.scan_collection_root(tmp_path)
    assert len(entries) == 1
    assert entries[0].kind == "raw_pika"
    assert entries[0].episodes == 3
    assert entries[0].frames == 120

    summary = inspector.inspect_raw_dataset(ds_dir)
    assert summary.inferred_mode == "umi_ego"
    assert summary.total_episodes == 3
    assert summary.total_frames == 120
    assert [e.name for e in summary.episodes] == ["episode0", "episode2", "episode10"]
    assert summary.conversion_ready is True
    assert summary.missing_for_conversion == ()
    assert summary.task_prompts == ("pick bottle",)

    cam_map = {c.channel: c for c in summary.camera_channels}
    assert cam_map["camera/color/pikaDepthCamera_h"].resolution == (640, 480)
    assert cam_map["camera/color/pikaDepthCamera_l"].total_frames == 120

    rendered = inspector.format_raw_summary(summary)
    assert "3 条" in rendered
    assert "120" in rendered
    assert "pikaDepthCamera_h" in rendered
    assert "640x480" in rendered


def test_output_root_persistence_and_log_json_append(tmp_path: Path) -> None:
    cfg_file = tmp_path / "cfg" / "launcher_config.json"
    assert state.load_launcher_config(cfg_file)["output_root"] is None

    out_dir_1 = tmp_path / "out_first"
    saved_path = state.save_output_root(out_dir_1, cfg_file)
    assert saved_path == cfg_file
    assert state.load_launcher_config(cfg_file)["output_root"] == str(out_dir_1.resolve())

    # 修改为新路径后应覆盖保存
    out_dir_2 = tmp_path / "out_second"
    state.save_output_root(out_dir_2, cfg_file)
    assert state.load_launcher_config(cfg_file)["output_root"] == str(out_dir_2.resolve())

    # 追加写入 log.json，目标目录不存在时自动创建
    log_path = state.append_conversion_log(
        out_dir_2,
        {"operation": "pika_raw_to_lerobot_v3", "status": "success", "summary": {"total_exported_frames": 100}},
    )
    assert log_path == out_dir_2 / "log.json"
    assert log_path.is_file()
    state.append_conversion_log(
        out_dir_2,
        {"operation": "umi_strip", "status": "success", "summary": {"total_frames": 100}},
    )
    log_data = json.loads(log_path.read_text(encoding="utf-8"))
    assert log_data["total_records"] == 2
    assert [r["operation"] for r in log_data["records"]] == ["pika_raw_to_lerobot_v3", "umi_strip"]


def test_interactive_session_prompt_persistence_and_conversion_hook(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    raw_dir = tmp_path / "raw_task"
    _write_raw_episode(raw_dir / "episode0", n_frames=35)
    out_root_a = tmp_path / "out_a"
    out_root_b = tmp_path / "out_b"
    cfg_file = tmp_path / "config.json"

    calls: list[dict] = []

    def _fake_export(**kwargs):
        calls.append(kwargs)
        tdir = Path(kwargs["target_dir"])
        tdir.mkdir(parents=True, exist_ok=True)
        return {
            "mode": kwargs["mode"],
            "expected_state_format": "canonical_table_e_star_20d",
            "virtual_camera_mode": kwargs["virtual_camera_mode"],
            "task_prompt_override": kwargs["task_prompt"] or None,
            "trim_double_click_enabled": True,
            "alignment_policy": "causal_zoh_single_frame_bridge",
            "total_source_episodes": 1,
            "total_exported_episodes": 1,
            "total_exported_frames": 35,
            "total_double_click_trimmed_frames": 0,
            "total_bridged_camera_frames": 0,
            "fps": 30,
            "chunk_size": 50,
            "camera_feature_map": {
                "camera/color/pikaDepthCamera_h": "observation.images.base_0_rgb",
                "camera/color/pikaDepthCamera_l": "observation.images.left_wrist_0_rgb",
                "camera/color/pikaDepthCamera_r": "observation.images.right_wrist_0_rgb",
            },
            "calibration_fingerprint": "fakefp123456",
        }

    monkeypatch.setattr(cli, "export_dataset_to_pi05_lerobot", _fake_export)

    # 第一次会话：首次无默认路径，空输入必须被拒并重输，确认后保存 out_root_a，写出 log.json
    answers_1 = iter(
        [
            str(raw_dir),  # 输入原始数据路径
            "1",  # 选择转换
            "",  # 首次未保存路径时直接回车 -> 应提示不能为空
            str(out_root_a),  # 手填输出根目录
            "y",  # 确认保存输出根目录
            "demo_v3",  # 输出子目录名
            "pick bottle",  # task_prompt
            "y",  # 确认开始转换
            "n",  # 暂不续接 umi_strip
            "0",  # 退出
        ]
    )
    out_lines_1: list[str] = []
    calibration = write_synthetic_table_calibration(tmp_path)
    rc1 = cli.run_interactive_session(
        table_calibration=calibration,
        config_path=cfg_file,
        input_fn=lambda _prompt: next(answers_1),
        output_fn=out_lines_1.append,
    )
    assert rc1 == 0
    assert any("不能为空" in line for line in out_lines_1)
    assert state.load_launcher_config(cfg_file)["output_root"] == str(out_root_a.resolve())
    assert len(calls) == 1
    assert calls[0]["virtual_camera_mode"] == "legacy_close_head_leveled"
    assert calls[0]["target_dir"] == (out_root_a / "demo_v3").resolve()
    assert calls[0]["overwrite"] is False
    log_a = json.loads((out_root_a / "log.json").read_text(encoding="utf-8"))
    assert log_a["total_records"] == 1
    assert log_a["records"][0]["status"] == "success"

    # 第二次会话：直接回车复用 out_root_a，然后再修改为 out_root_b 并验证新路径被保存
    answers_2 = iter(
        [
            str(raw_dir),  # 输入原始数据路径
            "1",  # 选择转换
            "",  # 直接回车复用上次保存的 out_root_a
            "demo_v3_run2",  # 输出子目录名
            "",  # 自动推导 task_prompt
            "y",  # 确认开始转换
            "n",  # 暂不续接 umi_strip
            "4",  # 查看 / 更改已保存的输出根目录
            str(out_root_b),  # 输入新输出根目录
            "y",  # 确认保存新路径
            "0",  # 退出
        ]
    )
    rc2 = cli.run_interactive_session(
        table_calibration=calibration,
        config_path=cfg_file,
        input_fn=lambda _prompt: next(answers_2),
        output_fn=lambda _msg: None,
    )
    assert rc2 == 0
    assert len(calls) == 2
    assert all(call["table_calibration"] == calibration for call in calls)
    assert calls[1]["target_dir"] == (out_root_a / "demo_v3_run2").resolve()
    assert state.load_launcher_config(cfg_file)["output_root"] == str(out_root_b.resolve())
    log_a_after = json.loads((out_root_a / "log.json").read_text(encoding="utf-8"))
    assert log_a_after["total_records"] == 2


def test_conversion_menu_requires_table_before_output_prompts(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    _write_raw_episode(raw_dir / "episode0")
    answers = iter([str(raw_dir), "1", "0"])
    messages = []
    cli.run_interactive_session(
        config_path=tmp_path / "config.json", input_fn=lambda _: next(answers), output_fn=messages.append
    )
    assert any("请先" in line and "桌面标定" in line for line in messages)


def test_pi05_export_dry_run_self_contained(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw_ds"
    _write_raw_episode(raw_dir / "episode0", n_frames=40, task="test task")
    target_dir = tmp_path / "out_ds"
    rep = pi05_export.export_dataset_to_pi05_lerobot(
        raw_dir=raw_dir,
        target_dir=target_dir,
        dataset_name="test_ds", table_calibration=write_synthetic_table_calibration(tmp_path),
        mode="umi_ego",
        virtual_camera_mode="legacy_close_head_leveled",
        dry_run=True,
    )
    assert rep["expected_state_format"] == "canonical_table_e_star_20d"
    assert rep["virtual_camera_mode"] == "legacy_close_head_leveled"
    assert rep["total_exported_episodes"] == 1
    assert rep["total_exported_frames"] > 0


def test_custom_double_click_window_reaches_detector(tmp_path: Path) -> None:
    from data_pipeline.pi05_export.exporter import DoubleClickTrimConfig, Stage1Config

    _write_raw_episode(tmp_path, n_frames=60)
    samples = sorted((tmp_path / "gripper/encoder/pika_l").glob("*.json"))
    for path in samples[-45:-35] + samples[-22:-12]:
        path.write_text('{"distance": 0.01, "angle": 0.2}')
    cfg = Stage1Config(mode="umi")
    default = pi05_export.align_trim_and_segment_episode(tmp_path, cfg)["plan"]
    short = pi05_export.align_trim_and_segment_episode(tmp_path, cfg, DoubleClickTrimConfig(tail_search_s=0.001))["plan"]
    assert default.trimmed_ref_frames > 0
    assert short.trimmed_ref_frames == 0
    assert short.kept_frames > default.kept_frames


def test_staged_dataset_pins_parent_before_conversion(tmp_path: Path) -> None:
    from data_pipeline.umi_strip.parquet_io import staged_dataset

    alias, chosen, raw = (tmp_path / name for name in ("alias", "chosen", "raw"))
    chosen.mkdir()
    raw.mkdir()
    alias.symlink_to(chosen)
    pending = staged_dataset(alias / "export", overwrite=False)
    alias.unlink()
    alias.symlink_to(raw)
    with pending as stage:
        stage.mkdir()
        (stage / "new").touch()
    assert (chosen / "export/new").is_file()
    assert not list(raw.iterdir())


def test_staged_dataset_preserves_concurrent_replacement(tmp_path: Path) -> None:
    from data_pipeline.umi_strip.parquet_io import staged_dataset

    dst = tmp_path / "dst"
    dst.mkdir()
    with pytest.raises(FileExistsError), staged_dataset(dst, overwrite=True) as stage:
        stage.mkdir()
        dst.rename(tmp_path / "original")
        dst.mkdir()
        (dst / "new").write_bytes(b"other writer")
    assert (dst / "new").read_bytes() == b"other writer"
    assert (tmp_path / "original").is_dir()


def test_staged_dataset_reports_cleanup_failure_after_commit(tmp_path: Path, monkeypatch, caplog) -> None:
    import shutil

    from data_pipeline.umi_strip.parquet_io import staged_dataset

    dst = tmp_path / "dst"
    dst.mkdir()
    (dst / "old").touch()
    rmtree = shutil.rmtree

    def fail_backup_cleanup(path, *args, **kwargs):
        if (Path(path) / "old").exists():
            raise PermissionError("read-only backup")
        rmtree(path, *args, **kwargs)

    monkeypatch.setattr(shutil, "rmtree", fail_backup_cleanup)
    with staged_dataset(dst, overwrite=True) as stage:
        stage.mkdir()
        (stage / "new").touch()
    assert (dst / "new").is_file()
    backup = next(p for p in tmp_path.iterdir() if p != dst)
    assert (backup / "old").is_file()
    assert str(backup) in caplog.text


def test_dataset_writers_reject_symlink_destination(tmp_path: Path) -> None:
    from data_pipeline.umi_strip import strip_umi_ego_dataset_to_umi

    raw, link, other = (tmp_path / name for name in ("raw", "link", "other"))
    _write_raw_episode(raw / "episode0")
    other.mkdir()
    (other / "keep").touch()
    link.symlink_to(other)
    with pytest.raises(NotADirectoryError):
        pi05_export.export_dataset_to_pi05_lerobot(
            raw_dir=raw, target_dir=link, dataset_name="unsafe", dry_run=True, virtual_camera_mode="none",
        )
    with pytest.raises(NotADirectoryError):
        strip_umi_ego_dataset_to_umi(raw, link, overwrite=True)
    assert link.is_symlink() and (other / "keep").is_file()


def test_staged_dataset_rejects_files_and_rolls_back_failed_install(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from data_pipeline.umi_strip.parquet_io import staged_dataset

    dst = tmp_path / "output"
    dst.write_bytes(b"unrelated")
    with pytest.raises(NotADirectoryError), staged_dataset(dst, overwrite=True):
        pytest.fail("existing file must not be replaced")
    assert dst.read_bytes() == b"unrelated"

    target = tmp_path / "old_dataset"
    target.mkdir()
    (target / "state").write_bytes(b"old")
    rename = Path.rename

    def fail_install(source, dest):
        if dest == target and source.name == "dataset":
            raise OSError("install failed")
        return rename(source, dest)

    monkeypatch.setattr(Path, "rename", fail_install)
    with pytest.raises(OSError, match="install failed"), staged_dataset(target, overwrite=True) as stage:
        stage.mkdir()
        (stage / "state").write_bytes(b"new")
    assert (target / "state").read_bytes() == b"old"
    assert set(tmp_path.iterdir()) == {dst, target}


def test_failed_export_keeps_existing_dataset(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from unittest.mock import Mock

    import cv2
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    raw, dst = tmp_path / "raw", tmp_path / "dataset"
    _write_raw_episode(raw / "episode0")
    dst.mkdir()
    sentinel = dst / "old"
    sentinel.write_bytes(b"intact")
    writer = Mock()
    monkeypatch.setattr(LeRobotDataset, "create", Mock(return_value=writer))
    monkeypatch.setattr(cv2, "imread", lambda *_: None)
    with pytest.raises(FileNotFoundError, match="camera frame"):
        pi05_export.export_dataset_to_pi05_lerobot(
            raw_dir=raw, target_dir=dst, dataset_name="broken", virtual_camera_mode="none",
            table_calibration=write_synthetic_table_calibration(raw),
        )
    assert sentinel.read_bytes() == b"intact"
    writer.finalize.assert_called_once()
    assert set(tmp_path.iterdir()) == {raw, dst}
