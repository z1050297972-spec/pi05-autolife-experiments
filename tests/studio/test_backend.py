"""Hermetic unit & API tests for π0.5 AutoLife Studio backend.

Zero dependency on gitignored `artifacts/` or external `/home/shawn/pika_datasets`
so `bash scripts/run_tests.sh studio` passes on any clean checkout.
"""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

import pytest
from aiohttp.test_utils import TestClient, TestServer

from studio.backend import job_runner, repo_scanner
from studio.backend.job_runner import JobManager, JobRecord, JobValidationError, build_action_command
from studio.backend.repo_scanner import (
    get_configs_summary,
    get_overview_payload,
    parse_training_log,
    safe_resolve_artifact,
)
from studio.backend.server import create_app


@pytest.fixture()
def synthetic_workspace(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Path]:
    """Create a hermetic non-ASCII workspace with synthetic artifacts, checkpoints, datasets, and rollouts."""
    ws_root = tmp_path / "pi0.5微调实验_fixture"
    artifacts = ws_root / "artifacts"
    datasets_root = tmp_path / "pika_datasets_fixture"

    # 1) Verification Stage 1 (nested episodes[0]), Stage 5 (boolean overall_pass), E2E
    s1_dir = artifacts / "verification" / "stage_1"
    s1_dir.mkdir(parents=True)
    (s1_dir / "stage_1_episode0_filter_plan.json").write_text(
        json.dumps(
            {
                "episodes": [
                    {
                        "verdict": "WARN",
                        "kept_ratio": 0.9318,
                        "kept_segments": [[0, 200], [205, 697]],
                        "verdict_reasons": ["切分为 2 段有效序列"],
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    s5_dir = artifacts / "verification" / "stage_5"
    s5_dir.mkdir(parents=True)
    (s5_dir / "stage_5_dry_run_report.json").write_text(
        json.dumps({"overall_pass": False, "mode": "mock"}), encoding="utf-8"
    )
    e2e_dir = artifacts / "verification" / "e2e"
    e2e_dir.mkdir(parents=True)
    e2e_report = e2e_dir / "stage_1_to_5_e2e_report.json"
    e2e_report.write_text(json.dumps({"overall_status": "PASS"}), encoding="utf-8")

    # 2) Training run & checkpoint under non-ASCII directory
    ckpt_pm = artifacts / "train" / "pi05_b3_rec_30ep_scheme_b_vc_3k" / "checkpoints" / "003000" / "pretrained_model"
    ckpt_pm.mkdir(parents=True)
    (ckpt_pm / "autolife_deploy_meta.json").write_text(
        json.dumps(
            {
                "expected_state_format": "canonical_inter_hand_e_star_20d",
                "chunk_size": 50,
                "gripper_unit": "m",
            }
        ),
        encoding="utf-8",
    )

    # 3) LeRobot dataset with 20D chunk-anchored stats
    ds_dir = datasets_root / "3camera_demo_lerobot_pi05"
    meta_dir = ds_dir / "meta"
    meta_dir.mkdir(parents=True)
    (meta_dir / "info.json").write_text(
        json.dumps({"total_episodes": 10, "total_frames": 3000, "fps": 30, "features": {"observation.images.base_0_rgb": {}}}),
        encoding="utf-8",
    )
    (meta_dir / "autolife_deploy_meta.json").write_text(
        json.dumps(
            {
                "expected_state_format": "canonical_inter_hand_e_star_20d",
                "mode": "umi_ego",
                "chunk_size": 50,
                "gripper_unit": "m",
            }
        ),
        encoding="utf-8",
    )
    vec20 = [0.0] * 20
    (meta_dir / "pi05_chunk_anchored_stats.json").write_text(
        json.dumps(
            {
                "observation.state": {"min": vec20, "q01": vec20, "q50": vec20, "q99": vec20, "max": vec20},
                "action": {"min": vec20, "q01": vec20, "q50": vec20, "q99": vec20, "max": vec20},
            }
        ),
        encoding="utf-8",
    )

    # 4) Rollout with >300 lines in session.jsonl & wrist-only UMI frames
    roll_dir = artifacts / "rollouts" / "20261224_umi_rollout"
    (roll_dir / "frames").mkdir(parents=True)
    (roll_dir / "frames" / "step_000001_left_wrist.jpg").write_bytes(b"\xff\xd8\xff\xd9")
    jsonl_lines = [json.dumps({"event": "session_start", "mode": "dry_run", "hz": 10.0})]
    for seq in range(1, 325):
        jsonl_lines.append(
            json.dumps({"event": "step", "frame_seq": seq, "payload_bytes": 20480, "timing_ms": {"rtt_ms": 12.5}})
        )
    jsonl_lines.append(
        json.dumps({"event": "session_end", "steps_completed": 324, "rtt_ms_mean": 12.5, "total_clipped_steps": 2})
    )
    (roll_dir / "session.jsonl").write_text("\n".join(jsonl_lines), encoding="utf-8")

    # 5) AutoLife 310 live hardware posture snapshot
    snap_dir = ws_root / "assets" / "autolife_310"
    snap_dir.mkdir(parents=True)
    (snap_dir / "rollout_init_pose.json").write_text(
        json.dumps(
            {
                "captured_at_wall_s": 1798192425.72,
                "node_id": "0_310",
                "stage5_observation": {
                    "left_pos": [0.3167, 0.1920, 0.8931],
                    "left_quat_xyzw": [-0.6454, 0.1508, -0.0863, 0.7438],
                    "right_pos": [0.2964, -0.1339, 0.8858],
                    "right_quat_xyzw": [-0.7438, -0.0864, 0.1506, 0.6454],
                    "head_pos": [0.0050, 0.0010, 1.3922],
                    "head_quat_xyzw": [0.9750, 0.0056, -0.2221, 0.0033],
                    "left_gripper_01": 0.4839,
                    "right_gripper_01": 0.4854,
                    "neck_deg": [0.58, -26.30, 0.80],
                    "leg_waist_deg": [33.51, 65.63, 31.49, 0.0],
                    "left_arm_deg": [-15.17, -12.97, 40.92, 83.40, -13.47, -17.91, 6.09],
                    "right_arm_deg": [15.17, 12.97, -40.92, -83.40, 13.47, 17.91, 6.11],
                    "source_eef_ts_s": 1798192419.1777089,
                    "source_joints_ts_s": 1798192419.1784585,
                },
            }
        ),
        encoding="utf-8",
    )

    allowed = (
        artifacts / "verification",
        artifacts / "rollouts",
        artifacts / "embodiment_prep",
        artifacts / "train",
    )
    train_scripts = ws_root / "scripts" / "train"
    train_scripts.mkdir(parents=True)
    (train_scripts / "run_demo.sh").write_text("#!/usr/bin/env bash\n# Demo train script\n", encoding="utf-8")

    monkeypatch.setattr(repo_scanner, "REPO_ROOT", ws_root)
    monkeypatch.setattr(repo_scanner, "ARTIFACTS", artifacts)
    monkeypatch.setattr(repo_scanner, "TRAIN_SCRIPTS", train_scripts)
    monkeypatch.setattr(repo_scanner, "ALLOWED_ARTIFACT_DIRS", allowed)
    monkeypatch.setattr(repo_scanner, "DATASETS_ROOT", datasets_root)
    monkeypatch.setattr(job_runner, "ARTIFACTS", artifacts)
    monkeypatch.setattr(job_runner, "TRAIN_SCRIPTS", train_scripts)
    monkeypatch.setattr(job_runner, "DATASETS_ROOT", datasets_root)

    return {"ws_root": ws_root, "artifacts": artifacts, "datasets_root": datasets_root, "dataset": ds_dir, "ckpt": ckpt_pm}


def test_safe_resolve_artifact_blocks_traversal(synthetic_workspace: dict[str, Path]) -> None:
    assert safe_resolve_artifact("../../etc/passwd") is None
    assert safe_resolve_artifact("pyproject.toml") is None
    assert safe_resolve_artifact("studio/backend/server.py") is None
    valid = safe_resolve_artifact("artifacts/verification/e2e/stage_1_to_5_e2e_report.json")
    assert valid is not None and valid.is_file()


def test_log_readers_ignore_named_pipes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import os

    pipe = tmp_path / "pipe"
    os.mkfifo(pipe)
    monkeypatch.setattr(Path, "open", lambda *a, **kw: pytest.fail("opening a FIFO can block the overview"))
    assert parse_training_log(pipe) == parse_training_log(tmp_path / "missing")
    assert repo_scanner._parse_session_jsonl(pipe) == {"start": {}, "end": {}, "steps": {}}


def test_parse_training_log_handles_tqdm_and_truncated_floats(tmp_path: Path) -> None:
    sample = (
        "Training:  50%|█████     | 1500/3000 [30:00<30:00,  1.20s/step]"
        "INFO 2026-12-23 11:30:00 ot_train.py:769 step:1.5K smpl:24K ep:50 epch:1.60 "
        "loss:0.042 grdn:0.310 lr:1.5e-05 data_s:0.004 prep_s:0.002 updt_s:1.19 step_s:1.20 smp/s:13 mem_gb:13.4\n"
        # Non-TTY step far from stale tqdm 1500 must NOT stay pinned at 1500
        "INFO 2026-12-23 11:45:00 ot_train.py:769 step:2.5K smpl:40K ep:80 epch:2.60 "
        "loss:0.031 grdn:0.250 lr:1.0e-05\n"
        # Truncated scientific notation & Infinity at end of partial flush must NOT raise ValueError
        "INFO 2026-12-23 11:46:00 ot_train.py:769 step:2.6K loss:0.030 grdn:0.240 lr:1.5e-\n"
        "INFO 2026-12-23 11:47:00 ot_train.py:769 step:2.7K loss:1e500 grdn:0.240 lr:1.0e-05\n"
    )
    lf = tmp_path / "sample.train.log"
    lf.write_text(sample, encoding="utf-8")
    res = parse_training_log(lf)
    assert res["latest_step"] == 1500
    assert len(res["points"]) == 2
    assert res["points"][0]["step"] == 1500
    assert res["points"][1]["step"] == 2500
    assert res["points"][1]["loss"] == pytest.approx(0.031)


def test_dangerous_actions_and_umi_strip_root_guard(synthetic_workspace: dict[str, Path]) -> None:
    with pytest.raises(JobValidationError):
        build_action_command("sync_310_live", {}, confirmed=False)
    with pytest.raises(JobValidationError):
        build_action_command("robot_client_dry_run", {"mode": "closed_loop_safe"}, confirmed=False)
    # Reject DATASETS_ROOT itself as --dst
    with pytest.raises(JobValidationError):
        build_action_command(
            "umi_strip",
            {"src": str(synthetic_workspace["dataset"]), "dst": str(synthetic_workspace["datasets_root"])},
            confirmed=True,
        )
    title, argv, _, dangerous = build_action_command("sync_310_dry_run", {}, confirmed=False)
    assert not dangerous
    assert "--dry-run" in argv
    assert "310" in title


def test_studio_job_reports_agree_with_scanner(synthetic_workspace: dict[str, Path]) -> None:
    for stage, action in [("stage_2_1", "stage_audit"), ("stage_5", "robot_safety_mock")]:
        _, argv, _, dangerous = build_action_command(action, {"stage": stage}, confirmed=False)
        assert not dangerous
        dest = Path(argv[argv.index("--out-json") + 1])
        assert dest.is_relative_to(synthetic_workspace["artifacts"])
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text('{"details": "no verdict"}', encoding="utf-8")
        row = next(item for item in repo_scanner.get_verification_summary()["stages"] if item["id"] == stage)
        assert row["report_path"] == str(dest.relative_to(synthetic_workspace["ws_root"]))
        assert row["status"] == "UNKNOWN"


def test_real_repo_yaml_configs_loadable() -> None:
    cfg = get_configs_summary()
    assert "workstation" in cfg and "robot" in cfg and "embodiment" in cfg


def test_posture_jobs_only_verify_robot_snapshot_or_simulate() -> None:
    _, solve, _, dangerous = build_action_command("embodiment_prepare_solve", {}, confirmed=False)
    assert not dangerous and solve[solve.index("--ros2-mode") + 1] == "none"
    snapshot = Path(solve[solve.index("--init-pose") + 1])
    assert snapshot.is_file() and snapshot.name == "rollout_init_pose.json"
    _, mock, _, dangerous = build_action_command("embodiment_prepare_mock", {}, confirmed=False)
    assert not dangerous and mock[mock.index("--ros2-mode") + 1] == "mock"
    assert "--init-pose" not in mock


def test_unicode_checkpoint_and_cli_flags(synthetic_workspace: dict[str, Path]) -> None:
    ckpt_str = str(synthetic_workspace["ckpt"])
    _, argv_gpu, env_gpu, _ = build_action_command(
        "workstation_server_start",
        {"device": "cuda:0", "port": 8080, "num_inference_steps": 8, "checkpoint": ckpt_str},
        confirmed=True,
    )
    assert "--checkpoint" in argv_gpu and ckpt_str in argv_gpu
    assert env_gpu.get("PI05_INFER_TOKEN")

    _, argv_cpu, _, _ = build_action_command(
        "workstation_server_start",
        {"device": "cpu", "port": 8081, "num_inference_steps": 6},
        confirmed=True,
    )
    assert "--mock-model" in argv_cpu

    _, argv_cli, env_cli, _ = build_action_command(
        "robot_client_dry_run",
        {
            "mode": "dry_run",
            "steps": 5,
            "k_exec": 8,
            "hz": 12.0,
            "state_format": "canonical_inter_hand_e_star_20d",
            "port": 8081,
        },
        confirmed=False,
    )
    assert "--k-exec" in argv_cli and "8" in argv_cli
    assert "--hz" in argv_cli and "12.0" in argv_cli
    assert "--server-url" in argv_cli and "http://127.0.0.1:8081" in argv_cli
    assert "--mock-camera" in argv_cli and "--mock-robot" in argv_cli and "--no-strict-init-state" in argv_cli
    assert env_cli.get("PI05_INFER_TOKEN")
    assert (synthetic_workspace["artifacts"] / "rollouts").is_dir()

    _, argv_step, _, _ = build_action_command(
        "robot_client_dry_run",
        {"mode": "step_confirm", "steps": 3, "k_exec": 8, "hz": 0.5},
        confirmed=True,
    )
    assert "--hz" in argv_step and "0.5" in argv_step


def test_stage1_stage5_rollout_tail_and_20d_stats(synthetic_workspace: dict[str, Path]) -> None:
    ov = get_overview_payload()
    stages = {s["id"]: s for s in ov["verification"]["stages"]}
    assert stages["stage_1"]["status"] == "WARN"
    assert any(p["k"] == "保留帧率" and p["v"] == "93.2%" for p in stages["stage_1"]["summary"])
    assert stages["stage_5"]["status"] == "FAIL"

    assert len(ov["rollouts"]) == 1
    r0 = ov["rollouts"][0]
    assert r0["frame_count"] == 1
    assert r0["frames"][0]["left_wrist"] != ""
    assert r0["summary"]["steps_completed"] == 324
    assert r0["summary"]["rtt_ms_mean"] == pytest.approx(12.5)

    snap = ov["autolife_snapshot"]
    assert snap is not None
    assert snap["node_id"] == "0_310"
    assert snap["sync_delta_ms"] == pytest.approx(0.75, abs=1e-2)
    assert snap["bimanual_wrist_sep_mm"] > 320.0

    async def _run() -> None:
        app = create_app()
        async with TestClient(TestServer(app)) as client:
            res = await client.get("/api/dataset-stats", params={"path": str(synthetic_workspace["dataset"])})
            assert res.status == 200
            body = await res.json()
            assert len(body["stats"]["action"]["q01"]) == 20

            bad = await client.get("/api/dataset-stats", params={"path": "/etc"})
            assert bad.status == 404

            bad_num = await client.post("/api/jobs", json={"action": "robot_safety_mock", "params": {"steps": "abc"}})
            assert bad_num.status == 400
            assert "error" in await bad_num.json()

    asyncio.run(_run())


def test_chunked_cr_progress_exceeding_64kb_never_deadlocks() -> None:
    """Verify >64 KiB pure \\r progress output without \\n never hits StreamReader LimitOverrunError."""
    async def _run() -> None:
        mgr = JobManager()
        proc = await asyncio.create_subprocess_exec(
            sys.executable,
            "-c",
            "import sys; chunk = 'Training: 50% | ' + ('#' * 200) + '\\r'; "
            "[sys.stdout.write(chunk) for _ in range(450)]; sys.stdout.flush()",
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.STDOUT,
        )
        rec = JobRecord(id="cr64k", action="pytest", title="cr_test", argv=["python"], _proc=proc)
        await mgr._pump_output(rec, proc)
        assert rec.status == "passed"
        assert rec.exit_code == 0
        assert len(rec.lines) > 100

    asyncio.run(_run())


def test_sse_queue_full_never_drops_done_event() -> None:
    rec = JobRecord(id="j1", action="pytest", title="t", argv=["echo"])
    q: asyncio.Queue[dict] = asyncio.Queue(maxsize=2)
    rec._subscribers.append(q)
    rec.publish({"type": "log", "line": "l1"})
    rec.publish({"type": "log", "line": "l2"})
    rec.publish({"type": "log", "line": "l3"})
    rec.publish({"type": "done", "job": {"id": "j1", "status": "passed"}})
    items = [q.get_nowait(), q.get_nowait()]
    assert items[-1]["type"] == "done"


def test_studio_17_module_alignment_and_sync_to_310_local_staging(tmp_path: Path) -> None:
    import os
    import subprocess

    expected_17_modules = [
        "se3_math",
        "rigid_body",
        "relative_pose",
        "robot_kinematics",
        "embodiment_specs",
        "device_connect",
        "virtual_camera",
        "gripper_mapping",
        "spatial_calibration",
        "policy_contract",
        "robot_safety",
        "robot_posture",
        "data_pipeline",
        "train",
        "inference",
        "verification",
        "studio",
    ]
    ov = get_overview_payload()
    assert ov["test_modules"] == expected_17_modules
    assert len(ov["test_modules"]) == 17
    assert job_runner.VALID_MODULES == {"all", *expected_17_modules}

    for mod in ("robot_kinematics", "spatial_calibration", "embodiment_specs", "policy_contract", "device_connect"):
        title, argv, _, dangerous = build_action_command("pytest", {"module": mod}, confirmed=False)
        assert not dangerous
        assert mod in title
        assert argv[-1] == mod

    real_repo_root = Path(__file__).resolve().parents[2]
    sync_script = real_repo_root / "scripts" / "sync_to_310.sh"
    staging = tmp_path / "studio_310_staging"
    proc = subprocess.run(
        ["bash", str(sync_script), "--local-dest", str(staging)],
        cwd=str(real_repo_root),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout

    probe_code = (
        "import pathlib, sys\n"
        f"exp_root = pathlib.Path({str(real_repo_root)!r}).resolve()\n"
        f"staging_root = pathlib.Path({str(staging)!r}).resolve()\n"
        "sys.path = [str(staging_root)] + [\n"
        "    p for p in sys.path if p and pathlib.Path(p).resolve() != exp_root\n"
        "]\n"
        "import se3_math, rigid_body, relative_pose, embodiment_specs, policy_contract, "
        "virtual_camera, gripper_mapping, device_connect, robot_safety, inference.robot.client\n"
        "banned = [m for m in ('torch', 'lerobot', 'aiohttp', 'rclpy', 'scipy', 'cv2', 'rerun', 'yaml', "
        "'robot_kinematics', 'spatial_calibration') if m in sys.modules]\n"
        "assert not banned, banned\n"
    )
    clean_env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    clean_env["PYTHONDONTWRITEBYTECODE"] = "1"
    imp_proc = subprocess.run(
        [sys.executable, "-c", probe_code],
        cwd=str(staging),
        env=clean_env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert imp_proc.returncode == 0, imp_proc.stderr or imp_proc.stdout
