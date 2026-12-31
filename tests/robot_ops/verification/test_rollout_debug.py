"""标准回传与离线复盘，双端使用真实日志格式，无机器人或网络。"""

from __future__ import annotations

import csv
import json
import shutil
import subprocess
import sys
from pathlib import Path
from zipfile import ZipFile

import httpx
import numpy as np
import pytest
from inference.robot.client import ClientConfig, SyncInferenceClient
from inference.robot.mock_camera import MockCameraRig
from inference.robot.safety_adapter import (
    load_safety_api,
    register_calibrated_canonical_adapter,
)
from inference.shared.protocol import (
    HealthResponse,
    InferResponse,
    decode_infer_request,
    encode_infer_response,
)
from policy_contract import CANONICAL_TABLE_STATE_FORMAT, EXPECTED_ACTION_SEMANTICS
from robot_posture.rollout_init_pose import (
    DEFAULT_INIT_POSE_JSON,
    load_rollout_observation,
)
from robot_safety import ExecutionMode, SafeMotionExecutor, SafetyConfig


def record(folder, *, dynamic=True, mode="closed_loop_safe", steps=1, rtc=False, gap=0.087):
    api = load_safety_api(allow_fallback=False)
    cfg = SafetyConfig(
        mode=ExecutionMode(mode),
        active_arms=("left", "right"),
        dynamic_e=dynamic,
        install_signal_handlers=False,
    )
    executor = SafeMotionExecutor.from_mock(cfg, initial_obs=load_rollout_observation(DEFAULT_INIT_POSE_JSON))
    register_calibrated_canonical_adapter(executor, api)
    server = HealthResponse(
        status="ok",
        ready=True,
        busy=False,
        model_id="test",
        checkpoint="offline",
        device="cpu",
        dtype="float32",
        chunk_size=5,
        action_dim=20,
        expected_state_dim=20,
        has_norm_stats=True,
        action_semantics=EXPECTED_ACTION_SEMANTICS,
        expected_state_format=CANONICAL_TABLE_STATE_FORMAT,
        server_generation_id="one",
        warmup_done=True,
        requests_served=0,
        server_ts_ns=1,
        rtc_enabled=rtc,
    )

    def policy(request):
        if request.url.path == "/health":
            return httpx.Response(200, json=server.to_dict())
        frame = decode_infer_request(request.content)
        chunk = np.tile([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, gap] * 2, (5, 1)).astype(np.float32)
        chunk[:, 0] = np.arange(1, 6) * 0.001
        chunk[3:, 19] = 0.04
        model = folder / "model"
        model.mkdir(exist_ok=True)
        np.savez(
            model / f"step_{frame.frame_seq:06d}.npz",
            request_id=frame.request_id,
            client_ts_ns=frame.client_ts_ns,
            frame_seq=frame.frame_seq,
            chunk=chunk,
            policy_output=chunk[None] * 2,
            **{
                "input.state": frame.state,
                "input.task": frame.task,
                "pre.observation.state": frame.state[None] * 2,
            },
        )
        res = InferResponse(
            frame_seq=frame.frame_seq,
            request_id=frame.request_id,
            chunk=chunk,
            model_id="test",
            infer_ms=1.0,
            decode_ms=0.0,
            server_ts_ns=1,
            has_norm_stats=True,
            action_semantics=EXPECTED_ACTION_SEMANTICS,
            server_generation_id="one",
            rtc_applied=frame.rtc_prefix is not None,
        )
        return httpx.Response(200, content=encode_infer_response(res))

    config = ClientConfig(
        mode=mode,
        active_arms=cfg.active_arms,
        steps=steps,
        hz=20,
        k_exec=3,
        post_chunk_settle_s=0.0,
        server_url="http://test",
        token="test-not-logged",
        T_base_from_table=np.eye(4),
        rtc_enabled=rtc,
        adaptive_substeps=True,
        install_signal_handlers=False,
        save_frames=True,
        video_fps=0,
        virtual_camera=False,
        session_id=folder.name,
        log_dir=folder,
    )
    with httpx.Client(transport=httpx.MockTransport(policy)) as http:
        summary = SyncInferenceClient(
            config, camera_rig=MockCameraRig(), executor=executor, safety_api=api, http_client=http
        ).run()
    assert summary.steps_completed == steps, summary.stop_reason


def test_collect_builds_portable_module_debug_outputs(tmp_path):
    remote = tmp_path / "sample"
    remote.mkdir()
    record(remote)
    local = tmp_path / "collected" / remote.name
    local.mkdir(parents=True)
    shutil.copytree(remote / "model", local / "model")
    for name in ("dirname", "rsync", "mkdir"):
        (tmp_path / name).symlink_to(shutil.which(name))
    ssh = tmp_path / "ssh"
    ssh.write_text(
        '#!/bin/sh\nwhile [ "$#" -gt 0 ] && [ "$1" != rsync ]; do shift; done\n'
        '[ "$1" = rsync ] || exit 10\nexec "$@"\n'
    )
    ssh.chmod(0o700)
    result = subprocess.run(
        [
            shutil.which("bash"),
            "scripts/launch_real_rollout.sh",
            "collect",
            remote.name,
            "--log-dir",
            str(remote),
            "--robot-host",
            "stub",
        ],
        env={
            "HOME": str(tmp_path),
            "PATH": str(tmp_path),
            "LOCAL_PYTHON": sys.executable,
            "PI05_LOCAL_ROLLOUT_DIR": str(local.parent),
            "OPENBLAS_NUM_THREADS": "1",
        },
        text=True,
        check=False,
        capture_output=True,
        timeout=25,
        cwd=Path(__file__).resolve().parents[3],
    )
    assert result.returncode == 0, result.stderr
    assert (local / "session.jsonl").read_bytes() == (remote / "session.jsonl").read_bytes()
    report = json.loads((local / "index.json").read_text())
    assert "module_io" in report, result.stdout
    detail = report["module_io"]
    assert detail["dynamic_e"] is True
    assert (detail["predictions"], detail["published"]) == (5, 3)
    assert "module-io" in (local / "index.html").read_text()
    folder = local / "module-io"
    from PIL import Image

    with Image.open(folder / "rollout-debug.jpg") as im:
        im.verify()
    assert "E(g)" in (folder / "rollout-io.html").read_text()
    with (folder / "rounds-xyz.csv").open(encoding="utf-8-sig") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 2
    with ZipFile(folder / "rollout-io-data.zip") as z:
        assert z.testzip() is None
        assert "model/step_000001.npz" in z.namelist()
        assert len(z.read("predictions.csv").splitlines()) == 6
        assert len(z.read("controls.csv").splitlines()) == 7
        assert b"test-not-logged" not in z.read("module-io.jsonl")


def _trace(tmp_path):
    from verification.rollout_debug import build_report

    report = build_report(tmp_path)
    assert "module_io" in report, report["issues"]
    with ZipFile(tmp_path / "module-io/rollout-io-data.zip") as z:
        return report, [json.loads(row) for row in z.read("module-io.jsonl").splitlines()]


def test_dynamic_geometry_source_mapping_and_camera_roundtrip(tmp_path):
    from PIL import Image

    record(tmp_path, gap=0.085)
    for cam in ("head", "left_wrist", "right_wrist"):
        Image.new("RGB", (224, 224), (235, 16, 51)).save(tmp_path / "model" / f"step_000001_{cam}.png")
    report, records = _trace(tmp_path)
    assert report["module_io"]["planned"] == 4
    r = records[0]["round"]
    assert [t["source"] for t in r["ticks"]] == [1, 1, 2, 3]
    assert r["pred"][2]["anchor_delta"]["left"]["D"]["local"][0] == pytest.approx(3.0, abs=1e-5)
    assert r["ticks"][-1]["control"]["left"]["anchor_to_sent"]["D"]["local"][0] == pytest.approx(3.0, abs=1e-5)
    anchor = records[0]["readings"][str(r["read"])]
    assert np.allclose(anchor["left"]["pose"]["D"]["T"][:3], np.array(r["state"][:3]) * 1000)
    assert not np.allclose(anchor["left"]["pose"]["E"]["T"][:3], anchor["left"]["pose"]["D"]["T"][:3])
    assert r["ticks"][-1]["control"]["next"] is None
    with Image.open(tmp_path / "module-io/rollout-debug.jpg") as image:
        assert np.count_nonzero(np.asarray(image)[:, :, 0] > 220) > 0
        pixels = np.asarray(image)
        assert (
            np.count_nonzero((pixels[:, :, 0] > 210) & (pixels[:, :, 1] < 38) & (pixels[:, :, 2] < 80)) > 25000
        )


def test_interrupted_control_preserves_plan_and_last_read(tmp_path):
    record(tmp_path, dynamic=False)
    path = tmp_path / "session.jsonl"
    events = [json.loads(x) for x in path.read_text().splitlines()]
    before = next(i for i, e in enumerate(events) if e["event"] == "control" and e["step_index"] == 1)
    kept = events[:before] + [
        {"event": "estop", "frame_seq": 1, "reason": "signal:SIGINT"},
        dict(events[-1], steps_completed=0, estopped=True, stop_reason="signal:SIGINT"),
    ]
    path.write_text("\n".join(map(json.dumps, kept)) + "\n")
    report, trace = _trace(tmp_path)
    assert report["summary"]["steps_completed"] == 0
    assert report["module_io"]["dynamic_e"] is False
    assert report["module_io"]["published"] == 1
    r = trace[0]["round"]
    assert not r["step_summary"]
    assert r["ticks"][0]["control"]["next"] is None
    assert [x["control"] for x in r["ticks"][1:]] == [None, None]
    assert r["pred"][0]["anchor_delta"]["left"]["E"]["local"][0] == pytest.approx(1.0, abs=1e-5)
    assert "D" not in r["pred"][0]["anchor_delta"]["left"]
    with ZipFile(tmp_path / "module-io/rollout-io-data.zip") as z:
        rows = list(csv.DictReader(z.read("controls.csv").decode("utf-8-sig").splitlines()))
    assert len(rows) == 6
    assert all(r["sent_W_B_x_mm"] == "" for r in rows[2:])


def test_shadow_results_do_not_claim_publication(tmp_path):
    record(tmp_path, mode="dry_run")
    info, trace = _trace(tmp_path)
    assert info["module_io"]["published"] == 0
    for t in trace[0]["round"]["ticks"]:
        c = t["control"]
        assert "safe" in c["left"] and "sent" not in c["left"]
        assert trace[0]["readings"][str(c["read"])]["shadow"] is True
        assert c["next"] is None
    assert trace[0]["round"]["delta_last"] == {}
    assert trace[0]["round"]["last_read"] is None


def test_rtc_offset_maps_the_right_prediction_to_each_substep(tmp_path):
    record(tmp_path, steps=2, rtc=True)
    _, trace = _trace(tmp_path)
    first, second = trace
    assert second["round"]["offset"] > 0
    assert second["round"]["ticks"][0]["source"] == second["round"]["offset"] + 1
    assert sum(t["control"]["next"] == second["round"]["read"] for t in first["round"]["ticks"]) == 1
    assert first["round"]["ticks"][-1]["control"]["next"] != second["round"]["read"]


def test_capture_only_retains_geometry_without_faking_an_action(tmp_path):
    record(tmp_path)
    path = tmp_path / "session.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    path.write_text(
        "\n".join(
            map(
                json.dumps,
                [rows[0], rows[1], {"event": "estop", "reason": "initial_state_ood", "frame_seq": 1}],
            )
        )
        + "\n"
    )
    (tmp_path / "model").rename(tmp_path / "not_collected")
    info, trace = _trace(tmp_path)
    assert info["module_io"]["rounds"] == 1 and info["module_io"]["predictions"] == 0
    assert trace[0]["round"]["ticks"] == []
    assert trace[0]["round"]["model"] == {}
    assert "D" in trace[0]["readings"]["0"]["left"]["pose"]
    assert "Missing session_end" in info["issues"]


def test_bad_model_is_omitted_and_missing_step_uses_control_events(tmp_path):
    record(tmp_path)
    model = tmp_path / "model/step_000001.npz"
    with np.load(model, allow_pickle=False) as z:
        params = dict(z)
    np.savez(model, **{**params, "input.state": params["input.state"] + 1.0})
    log = tmp_path / "session.jsonl"
    rows = [json.loads(line) for line in log.read_text().splitlines()]
    log.write_text("\n".join(json.dumps(r) for r in rows if r["event"] not in ("step", "session_end")) + "\n")
    report, records = _trace(tmp_path)
    assert report["frames"][0]["published"] == 3
    assert not records[0]["round"]["model"]
    assert any("输入状态" in x for x in report["issues"])
    with ZipFile(tmp_path / "module-io/rollout-io-data.zip") as z:
        assert "model/step_000001.npz" not in z.namelist()
        assert "session-sanitized.jsonl" in z.namelist()
        assert b"http://test" not in z.read("session-sanitized.jsonl")
    assert (tmp_path / "module-io/module-io.jsonl").is_file()
    assert (tmp_path / "module-io/calibration.json").is_file()


def test_no_report_artifacts_are_trusted_after_detail_error(tmp_path):
    from verification.rollout_debug import build_report

    record(tmp_path)
    other = tmp_path / "elsewhere"
    other.mkdir()
    (tmp_path / "module-io").symlink_to(other, target_is_directory=True)
    report = build_report(tmp_path)
    assert not list(other.iterdir())
    assert "module_io" not in report
    assert any("逐模块复盘失败" in w for w in report["issues"])
    assert (tmp_path / "index.html").is_file()


def test_detail_index_write_failure_preserves_base_report(tmp_path, monkeypatch):
    from verification.rollout_debug import build_report

    record(tmp_path)
    write = Path.write_text

    def fail_detail_html(path, data, *args, **kwargs):
        if path.name == "index.html" and '"module_io":' in data:
            write(path, "partial", encoding="utf-8")
            raise OSError("disk full")
        return write(path, data, *args, **kwargs)

    monkeypatch.setattr(Path, "write_text", fail_detail_html)
    report = build_report(tmp_path)
    assert any("disk full" in issue for issue in report["issues"])
    base = json.loads((tmp_path / "index.json").read_text())
    assert base["frames"] and "module_io" not in base
    assert base["session_id"] in (tmp_path / "index.html").read_text()


def test_preprocessor_and_decoded_rgb_are_audited(tmp_path):
    record(tmp_path)
    from PIL import Image

    model = tmp_path / "model/step_000001.npz"
    with np.load(model, allow_pickle=False) as z:
        arrays = dict(z)
    for cam, key in [
        ("head", "base_0_rgb"),
        ("left_wrist", "left_wrist_0_rgb"),
        ("right_wrist", "right_wrist_0_rgb"),
    ]:
        img = np.zeros((224, 224, 3), np.uint8)
        Image.fromarray(img).save(tmp_path / f"model/step_000001_{cam}.png")
        if cam == "right_wrist":
            img[0, 0] = 255
        arrays["pre.observation.images." + key] = img.transpose(2, 0, 1)[None].astype(np.float32) / 255
    np.savez(model, **arrays)
    report, trace = _trace(tmp_path)
    check = trace[0]["round"]["image_checks"]
    assert check["head"]["tensor_max_error"] == 0
    assert check["right_wrist"]["tensor_max_error"] == 1
    assert any("right_wrist" in s and "张量" in s for s in report["issues"])


@pytest.mark.parametrize(("dynamic", "key"), [(True, "D"), (False, "E")])
def test_exported_cumulative_and_step_deltas_are_populated(tmp_path, dynamic, key):
    record(tmp_path, dynamic=dynamic)
    _trace(tmp_path)
    folder = tmp_path / "module-io"
    with (folder / "rounds-xyz.csv").open(encoding="utf-8-sig") as f:
        left, right = csv.DictReader(f)
    assert float(left["预测增量_局部_dx_mm"]) == pytest.approx(3.0)
    assert float(right["预测增量_局部_dx_mm"]) == pytest.approx(0.0, abs=1e-6)
    with ZipFile(folder / "rollout-io-data.zip") as archive:
        rows = list(csv.DictReader(archive.read("predictions.csv").decode("utf-8-sig").splitlines()))
    assert [float(row[f"left_{key}_anchor_delta_local_dx_mm"]) for row in rows] == pytest.approx(
        [1, 2, 3, 4, 5]
    )
    assert [float(row[f"left_{key}_step_delta_local_dx_mm"]) for row in rows] == pytest.approx([1] * 5)
    assert all(row["right_W_anchor_delta_B_dz_mm"] != "" for row in rows)


@pytest.mark.parametrize("kind,rc", [("dry", 0), ("step", 0), ("run", 130)])
def test_standard_launcher_automatically_collects_after_exit(tmp_path, kind, rc):
    # 只有本地替身可见，ssh 只会运行工作目录中的 rsync 或写入模拟机载日志。
    for name in ("dirname", "rsync", "mkdir", "cat"):
        (tmp_path / name).symlink_to(shutil.which(name))
    (tmp_path / "curl").write_text("""#!/bin/sh
printf '%s\\n' '{"ready":true,"status":"ok"}'
""")
    (tmp_path / "ssh").write_text("""#!/bin/sh
case "$*" in
  *"inference/robot/client.py"*)
    session=${*#*--session-id }
    session=${session%% *}
    printf '{"event":"session_start","session_id":"%s"}\\n' "$session" > "$HOME/source/session.jsonl"
    printf '{"event":"capture","frame_seq":1,"client_ts_ns":1,"monotonic_ns":1,"request_id":"%s-000001"}\\n' "$session" >> "$HOME/source/session.jsonl"
    printf '{"event":"session_end","steps_completed":0}\\n' >> "$HOME/source/session.jsonl"
    exit "$SIM_RC" ;;
  *".session_token"*) cat >/dev/null ;;
  *) while [ "$#" -gt 0 ] && [ "$1" != rsync ];do shift;done
     [ "$1" = rsync ] || exit 90
     exec "$@" ;;
esac
""")
    for name in ("ssh", "curl"):
        (tmp_path / name).chmod(0o700)
    src = tmp_path / "source"
    src.mkdir()
    local = tmp_path / "local"
    proc = subprocess.run(
        [
            shutil.which("bash"),
            "scripts/launch_real_rollout.sh",
            kind,
            "--yes",
            "--robot-host",
            "offline",
            "--log-dir",
            str(src),
        ],
        cwd=Path(__file__).resolve().parents[3],
        check=False,
        env={
            "PATH": str(tmp_path),
            "HOME": str(tmp_path),
            "SIM_RC": str(rc),
            "PI05_INFER_TOKEN": "offline",
            "LOCAL_PYTHON": sys.executable,
            "PI05_LOCAL_ROLLOUT_DIR": str(local),
            "OPENBLAS_NUM_THREADS": "1",
        },
        text=True,
        capture_output=True,
        timeout=20,
    )
    assert proc.returncode == rc, proc.stderr
    assert "[MODULE IO]" in proc.stdout, proc.stderr
    [session] = local.iterdir()
    assert (session / "module-io/rollout-io.html").is_file()
    assert (session / "module-io/rollout-debug.jpg").is_file()
    assert (session / "index.html").is_file()
