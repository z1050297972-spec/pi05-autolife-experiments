"""Whitelisted async subprocess job runner with live SSE streaming and safety gates."""

from __future__ import annotations

import asyncio
import codecs
import os
import re
import secrets
import signal
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .repo_scanner import (
    ARTIFACTS,
    AUTOLIFE_SNAPSHOT,
    DATASETS_ROOT,
    PYTHON_BIN,
    REPO_ROOT,
    TEST_MODULES,
    TRAIN_SCRIPTS,
    VERIFICATION_STAGES,
)

# Ephemeral session Bearer token shared between Studio-spawned inference server & local dry-run client
STUDIO_INFER_TOKEN = os.environ.get("PI05_INFER_TOKEN") or secrets.token_urlsafe(24)

VALID_MODULES = {"all", *TEST_MODULES}

STAGE_AUDIT_SCRIPTS = {
    "stage_2_1": "verification/stage_audits/orientation_cli.py",
    "stage_2_2": "verification/stage_audits/translation_cli.py",
    "stage_2_3": "verification/stage_audits/se3_arc_cli.py",
    "stage_3": "verification/stage_audits/action_delta_cli.py",
    "stage_4": "verification/stage_audits/state_camera_cli.py",
}

HOST_RE = re.compile(r"^[a-zA-Z0-9._@-]{2,128}$")
_BAD_PATH_CHARS_RE = re.compile(r"[\x00-\x1f\x7f;|&$`<>\"'\\]")
_ANSI_ESCAPE_RE = re.compile(r"\x1b\[[0-9;?]*[a-zA-Z]")
VALID_STATE_FORMATS = {
    "canonical_inter_hand_e_star_20d",
    "canonical_init_e_star_20d",
    "canonical_c_e_star_20d",
}


def _check_safe_path_str(raw: str, label: str = "路径") -> str:
    s = raw.strip()
    if len(s) < 2 or len(s) > 512 or _BAD_PATH_CHARS_RE.search(s):
        raise JobValidationError(f"无效的{label}")
    return s


def _parse_int_param(
    params: dict[str, Any], key: str, default: int, lo: int, hi: int
) -> int:
    val = params.get(key, default)
    if val is None or isinstance(val, bool):
        raise JobValidationError(f"参数 {key} 必须为整数")
    try:
        parsed = int(val)
    except (TypeError, ValueError) as exc:
        raise JobValidationError(f"参数 {key} 格式非法: {val!r}") from exc
    if not (lo <= parsed <= hi):
        raise JobValidationError(f"参数 {key} 超出允许范围 [{lo}, {hi}]")
    return parsed


def _parse_float_param(
    params: dict[str, Any], key: str, default: float, lo: float, hi: float
) -> float:
    val = params.get(key, default)
    if val is None or isinstance(val, bool):
        raise JobValidationError(f"参数 {key} 必须为数字")
    try:
        parsed = float(val)
    except (TypeError, ValueError) as exc:
        raise JobValidationError(f"参数 {key} 格式非法: {val!r}") from exc
    if not (lo <= parsed <= hi):
        raise JobValidationError(f"参数 {key} 超出允许范围 [{lo}, {hi}]")
    return parsed


@dataclass
class JobRecord:
    id: str
    action: str
    title: str
    argv: list[str]
    status: str = "running"  # running | passed | failed | cancelled
    started_at: float = field(default_factory=time.time)
    ended_at: float | None = None
    exit_code: int | None = None
    lines: list[str] = field(default_factory=list)
    dangerous: bool = False
    cancel_requested: bool = False
    _proc: asyncio.subprocess.Process | None = field(default=None, repr=False)
    _subscribers: list[asyncio.Queue[dict[str, Any]]] = field(default_factory=list, repr=False)

    def to_summary(self, include_lines: bool = False) -> dict[str, Any]:
        duration = (self.ended_at or time.time()) - self.started_at
        data: dict[str, Any] = {
            "id": self.id,
            "action": self.action,
            "title": self.title,
            "command": " ".join(self.argv),
            "status": self.status,
            "started_at": self.started_at,
            "ended_at": self.ended_at,
            "duration_s": round(duration, 2),
            "exit_code": self.exit_code,
            "dangerous": self.dangerous,
            "line_count": len(self.lines),
        }
        if include_lines:
            data["lines"] = self.lines[-400:]
        return data

    def publish(self, event: dict[str, Any]) -> None:
        is_terminal = event.get("type") == "done"
        for q in list(self._subscribers):
            try:
                q.put_nowait(event)
            except asyncio.QueueFull:
                if is_terminal:
                    try:
                        q.get_nowait()
                    except asyncio.QueueEmpty:
                        pass
                    try:
                        q.put_nowait(event)
                    except asyncio.QueueFull:
                        pass


class JobValidationError(ValueError):
    pass


def _validate_dataset_path(raw: str) -> str:
    clean = _check_safe_path_str(raw, "数据集路径")
    p = Path(clean).resolve()
    allowed_roots = [DATASETS_ROOT.resolve(), REPO_ROOT.resolve()]
    if not any(p == root or p.is_relative_to(root) for root in allowed_roots):
        raise JobValidationError(f"数据集路径必须位于 {DATASETS_ROOT} 或仓库目录内")
    if not p.exists():
        raise JobValidationError(f"路径不存在: {p}")
    return str(p)


def _validate_checkpoint_path(raw: str) -> str:
    clean = _check_safe_path_str(raw, "Checkpoint 路径")
    p = Path(clean).expanduser().resolve()
    allowed_roots = [
        REPO_ROOT.resolve(),
        ARTIFACTS.resolve(),
        (Path.home() / ".cache" / "huggingface").resolve(),
    ]
    if not any(p == root or p.is_relative_to(root) for root in allowed_roots):
        raise JobValidationError("Checkpoint 路径必须位于仓库、artifacts 或本地 HuggingFace 缓存内")
    if not p.exists():
        raise JobValidationError(f"Checkpoint 路径不存在: {p}")
    return str(p)


def build_action_command(
    action: str, params: dict[str, Any], confirmed: bool
) -> tuple[str, list[str], dict[str, str], bool]:
    """Build a strictly whitelisted (title, argv, extra_env, dangerous) tuple."""
    env: dict[str, str] = {
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1",
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
    }

    if action == "pytest":
        module = str(params.get("module", "all"))
        if module not in VALID_MODULES:
            raise JobValidationError(f"不支持的测试模块: {module}")
        argv = ["bash", str(REPO_ROOT / "scripts" / "run_tests.sh")]
        if module != "all":
            argv.append(module)
        title = f"自动化回归测试 ({'全仓' if module == 'all' else module})"
        return title, argv, env, False

    if action == "train_dry_run":
        ds = _validate_dataset_path(str(params.get("dataset_root", "")))
        argv = [
            PYTHON_BIN,
            str(REPO_ROOT / "train" / "train_pi05_scheme_a.py"),
            "--dry-run-check",
            "--dataset-root",
            ds,
        ]
        if params.get("domain_adapt"):
            preset = str(params.get("da_preset", "v2_vis_servo"))
            if preset not in {"v1", "v2_vis_servo", "v3_virtual_cam"}:
                raise JobValidationError(f"不支持的域适应预设: {preset}")
            argv.extend(["--autolife-domain-adapt", "--autolife-da-preset", preset])
        env["CUDA_VISIBLE_DEVICES"] = ""
        return f"零 GPU 端到端预检 ({Path(ds).name})", argv, env, False

    if action in ("sync_310_dry_run", "sync_310_live"):
        live = action == "sync_310_live"
        if live and not confirmed:
            raise JobValidationError("正式同步至 AutoLife 310 需要二次安全确认")
        argv = ["bash", str(REPO_ROOT / "scripts" / "sync_to_310.sh")]
        if not live:
            argv.append("--dry-run")
        host = str(params.get("host", "")).strip()
        if host:
            if not HOST_RE.fullmatch(host) or host.startswith("-"):
                raise JobValidationError("非法的 SSH 主机格式")
            argv.extend(["--host", host])
        label = "正式同步" if live else "同步预演 (--dry-run)"
        return f"AutoLife 310 机载白名单{label}", argv, env, live

    if action == "e2e_playback":
        argv = [PYTHON_BIN, str(REPO_ROOT / "verification" / "e2e_sim" / "playback.py")]
        return "Stage 1→5 端到端闭环仿真回放", argv, env, False

    if action == "stage_audit":
        stage = str(params.get("stage", "stage_2_1"))
        if stage not in STAGE_AUDIT_SCRIPTS:
            raise JobValidationError(f"未知门禁阶段: {stage}")
        argv = [PYTHON_BIN, str(REPO_ROOT / STAGE_AUDIT_SCRIPTS[stage])]
        if stage == "stage_2_1":
            argv.extend(["--out-json", str(ARTIFACTS / "verification" / VERIFICATION_STAGES[stage][1])])
        return f"离线门禁审计 ({stage})", argv, env, False

    if action == "robot_safety_mock":
        steps = _parse_int_param(params, "steps", 20, 5, 200)
        argv = [
            PYTHON_BIN,
            str(REPO_ROOT / "robot_safety" / "dry_run_cli.py"),
            "--mode",
            "mock",
            "--steps",
            str(steps),
            "--out-json",
            str(ARTIFACTS / "verification" / VERIFICATION_STAGES["stage_5"][1]),
        ]
        return f"C1 机载安全围栏 Mock 7 项验收 ({steps} steps)", argv, env, False

    if action == "raw_sync_filter":
        ep_path = _validate_dataset_path(str(params.get("target_path", "")))
        argv = [
            PYTHON_BIN,
            str(REPO_ROOT / "data_pipeline" / "raw_sync" / "filter_cli.py"),
            ep_path,
        ]
        return f"原始采集纳秒同步体检 ({Path(ep_path).name})", argv, env, False

    if action == "umi_strip":
        if not confirmed:
            raise JobValidationError("执行 UMI 无损剥离写入磁盘需要二次确认")
        src = _validate_dataset_path(str(params.get("src", "")))
        dst_raw = _check_safe_path_str(str(params.get("dst", "")), "输出目录路径")
        dst = Path(dst_raw).resolve()
        ds_root_resolved = DATASETS_ROOT.resolve()
        if dst == ds_root_resolved or not dst.is_relative_to(ds_root_resolved):
            raise JobValidationError(f"输出目录必须为 {DATASETS_ROOT} 下的子目录")
        video_mode = str(params.get("video_mode", "copy"))
        if video_mode not in {"copy", "hardlink"}:
            raise JobValidationError("video_mode 仅支持 copy 或 hardlink")
        argv = [
            PYTHON_BIN,
            str(REPO_ROOT / "data_pipeline" / "umi_strip" / "strip_cli.py"),
            "--src",
            src,
            "--dst",
            str(dst),
            "--video-mode",
            video_mode,
            "--verify",
        ]
        return f"三路 umi_ego → 纯双腕 umi 无损剥离 ({dst.name})", argv, env, True

    if action == "embodiment_prepare_mock":
        argv = [
            PYTHON_BIN,
            "-m",
            "robot_posture.ros2_prepare_cli",
            "--ros2-mode",
            "mock",
        ]
        return "固定双腕安全执行器 Mock 验证", argv, env, False

    if action == "embodiment_prepare_solve":
        argv = [
            PYTHON_BIN,
            "-m",
            "robot_posture.ros2_prepare_cli",
            "--ros2-mode",
            "none",
            "--init-pose",
            str(REPO_ROOT / AUTOLIFE_SNAPSHOT),
        ]
        return "离线核验 AutoLife 快照的双腕可达性与桌面净空", argv, env, False

    if action == "embodiment_probe_eye_dry":
        argv = [
            PYTHON_BIN,
            "-m",
            "robot_posture.live_probe_cli",
            "--check",
            "eye_ar",
            "--exec-mode",
            "mock",
        ]
        return "第 1 关 眼对账探针 (eye_ar · 本地 mock)", argv, env, False

    if action == "train_launch_script":
        if not confirmed:
            raise JobValidationError("启动 GPU 方案 A/B 微调需要二次确认（注意检查当前 RTX 3090 显存占用）")
        script_name = str(params.get("script_name", ""))
        script_path = (TRAIN_SCRIPTS / script_name).resolve()
        if (
            not script_name.startswith("run_")
            or not script_name.endswith(".sh")
            or not script_path.is_file()
            or not script_path.is_relative_to(TRAIN_SCRIPTS.resolve())
        ):
            raise JobValidationError(f"非法的训练脚本: {script_name}")
        return f"启动微调训练 ({script_name})", ["bash", str(script_path)], env, True

    if action == "workstation_server_start":
        if not confirmed:
            raise JobValidationError("启动 RTX 3090 推理服务需要二次确认")
        device = str(params.get("device", "cuda:0"))
        if device not in {"cuda:0", "cuda:1", "cpu"}:
            raise JobValidationError("device 仅支持 cuda:0 / cuda:1 / cpu")
        port = _parse_int_param(params, "port", 8080, 1024, 65535)
        steps = _parse_int_param(params, "num_inference_steps", 10, 1, 100)
        env["PI05_INFER_TOKEN"] = STUDIO_INFER_TOKEN
        argv = [
            PYTHON_BIN,
            str(REPO_ROOT / "inference" / "workstation" / "server.py"),
            "--config",
            str(REPO_ROOT / "config" / "workstation_pi05.yaml"),
            "--device",
            device,
            "--port",
            str(port),
            "--num-inference-steps",
            str(steps),
        ]
        if device == "cpu":
            argv.append("--mock-model")
        else:
            ckpt = str(params.get("checkpoint", "")).strip()
            if ckpt:
                argv.extend(["--checkpoint", _validate_checkpoint_path(ckpt)])
        mode_tag = "mock" if device == "cpu" else device
        return f"启动工作站推理服务 ({mode_tag}:{port})", argv, env, True

    if action == "robot_client_dry_run":
        mode = str(params.get("mode", "dry_run"))
        if mode not in {"dry_run", "step_confirm", "closed_loop_safe"}:
            raise JobValidationError(f"非法的推理执行模式: {mode}")
        if mode != "dry_run" and not confirmed:
            raise JobValidationError(f"切换到 {mode} 真机控制模式必须通过安全确认门禁")
        steps = _parse_int_param(params, "steps", 5, 1, 500)
        k_exec = _parse_int_param(params, "k_exec", 10, 1, 50)
        hz = _parse_float_param(params, "hz", 10.0, 0.5, 20.0)
        state_format = str(params.get("state_format", "canonical_inter_hand_e_star_20d"))
        if state_format not in VALID_STATE_FORMATS:
            raise JobValidationError(f"不支持的状态格式: {state_format}")
        port = _parse_int_param(params, "port", 8080, 1024, 65535) if "port" in params and params["port"] is not None else None
        env["PI05_INFER_TOKEN"] = STUDIO_INFER_TOKEN
        argv = [
            PYTHON_BIN,
            str(REPO_ROOT / "inference" / "robot" / "client.py"),
            "--config",
            str(REPO_ROOT / "config" / "robot_autolife_umi_ego.yaml"),
            "--mode",
            mode,
            "--steps",
            str(steps),
            "--k-exec",
            str(k_exec),
            "--hz",
            f"{hz:.1f}",
            "--state-format",
            state_format,
        ]
        if port is not None:
            argv.extend(["--server-url", f"http://127.0.0.1:{port}"])
        log_dir = params.get("log_dir")
        if isinstance(log_dir, str) and log_dir.strip():
            clean_ld = _check_safe_path_str(log_dir, "日志目录")
            cand_ld = Path(clean_ld)
            resolved_ld = (cand_ld if cand_ld.is_absolute() else (REPO_ROOT / cand_ld)).resolve()
            allowed_ld_roots = [REPO_ROOT.resolve(), ARTIFACTS.resolve(), Path("/tmp").resolve()]
            if not any(resolved_ld == r or resolved_ld.is_relative_to(r) for r in allowed_ld_roots):
                raise JobValidationError("日志目录必须位于仓库、artifacts 或 /tmp 内")
            argv.extend(["--log-dir", str(resolved_ld)])
        else:
            # Ensure target of inference/rollouts -> ../artifacts/rollouts exists so RolloutLogger never hits FileExistsError on a dangling symlink
            (ARTIFACTS / "rollouts").mkdir(parents=True, exist_ok=True)
        if mode == "dry_run":
            argv.extend(["--mock-camera", "--mock-robot", "--no-strict-init-state"])
        return f"AutoLife 310 推理客户端 ({mode}, {steps} chunks, {hz:.0f}Hz)", argv, env, mode != "dry_run"

    raise JobValidationError(f"未知操作类型: {action}")


class JobManager:
    def __init__(self) -> None:
        self.jobs: dict[str, JobRecord] = {}
        self.order: list[str] = []

    def list_jobs(self) -> list[dict[str, Any]]:
        return [self.jobs[jid].to_summary(include_lines=False) for jid in reversed(self.order[-30:])]

    def get_job(self, job_id: str) -> JobRecord | None:
        return self.jobs.get(job_id)

    def active_inference_port(self) -> int | None:
        for jid in reversed(self.order):
            rec = self.jobs.get(jid)
            if rec and rec.action == "workstation_server_start" and rec.status == "running":
                if "--port" in rec.argv:
                    idx = rec.argv.index("--port")
                    if idx + 1 < len(rec.argv):
                        try:
                            return int(rec.argv[idx + 1])
                        except ValueError:
                            pass
        return None

    async def start_job(
        self, action: str, params: dict[str, Any], confirmed: bool = False
    ) -> JobRecord:
        # Prevent duplicate singleton collisions (e.g. binding same server port twice or double-clicking sync)
        SingletonActions = {"sync_310_live", "train_launch_script", "e2e_playback"}
        for jid in self.order:
            running_rec = self.jobs.get(jid)
            if not running_rec or running_rec.status != "running":
                continue
            if action in SingletonActions and running_rec.action == action:
                raise JobValidationError(f"已有同类任务正在运行：{running_rec.title}")
            if action == "workstation_server_start" and running_rec.action == "workstation_server_start":
                req_port = str(_parse_int_param(params, "port", 8080, 1024, 65535))
                if "--port" in running_rec.argv:
                    p_idx = running_rec.argv.index("--port")
                    if p_idx + 1 < len(running_rec.argv) and running_rec.argv[p_idx + 1] == req_port:
                        raise JobValidationError(f"端口 {req_port} 上已有运行中的工作站推理服务")

        title, argv, extra_env, dangerous = build_action_command(action, params, confirmed)
        run_env = os.environ.copy()
        run_env.update(extra_env)
        run_env.setdefault("PYTHONUNBUFFERED", "1")

        try:
            proc = await asyncio.create_subprocess_exec(
                *argv,
                cwd=str(REPO_ROOT),
                env=run_env,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.STDOUT,
                start_new_session=True,
            )
        except OSError as exc:
            raise JobValidationError(f"启动子进程失败: {exc}") from exc

        job_id = uuid.uuid4().hex[:10]
        record = JobRecord(
            id=job_id,
            action=action,
            title=title,
            argv=argv,
            dangerous=dangerous,
            _proc=proc,
        )
        self.jobs[job_id] = record
        self.order.append(job_id)
        asyncio.create_task(self._pump_output(record, proc))
        return record

    async def _pump_output(
        self, record: JobRecord, proc: asyncio.subprocess.Process
    ) -> None:
        assert proc.stdout is not None
        decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
        buf = ""

        def _emit_line(raw_seg: str) -> None:
            line = _ANSI_ESCAPE_RE.sub("", raw_seg).rstrip()
            if not line:
                return
            record.lines.append(line)
            if len(record.lines) > 2000:
                record.lines = record.lines[-1500:]
            record.publish({"type": "log", "line": line})

        try:
            while True:
                chunk = await proc.stdout.read(4096)
                if not chunk:
                    tail = buf + decoder.decode(b"", final=True)
                    for seg in re.split(r"[\r\n]+", tail):
                        _emit_line(seg)
                    break
                buf += decoder.decode(chunk, final=False)
                parts = re.split(r"[\r\n]", buf)
                buf = parts[-1]
                for seg in parts[:-1]:
                    _emit_line(seg)
                # Cap single unterminated segment to 16 KB so memory stays bounded
                if len(buf) > 16384:
                    _emit_line(buf[:16384])
                    buf = buf[16384:]

            rc = await proc.wait()
            record.exit_code = rc
            if record.cancel_requested:
                record.status = "cancelled"
            else:
                record.status = "passed" if rc == 0 else "failed"
        except Exception as exc:
            record.lines.append(f"[studio-runner error] {exc}")
            record.status = "failed"
            record.exit_code = -1
        finally:
            if proc.returncode is None:
                try:
                    await proc.wait()
                except Exception:
                    pass
            record.ended_at = time.time()
            record.publish({"type": "done", "job": record.to_summary(include_lines=False)})

    async def cancel_job(self, job_id: str) -> bool:
        rec = self.jobs.get(job_id)
        if not rec or not rec._proc or rec.status != "running":
            return False
        rec.cancel_requested = True
        try:
            os.killpg(os.getpgid(rec._proc.pid), signal.SIGINT)
        except ProcessLookupError:
            pass
        except OSError:
            rec._proc.terminate()
        rec.lines.append("[studio] 已发送 SIGINT 停止信号，等待进程安全退出...")
        rec.publish({"type": "log", "line": "[studio] 已发送 SIGINT 停止信号，等待进程安全退出..."})

        async def _escalate(proc: asyncio.subprocess.Process) -> None:
            await asyncio.sleep(5.0)
            if proc.returncode is None:
                try:
                    os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
                except OSError:
                    pass

        asyncio.create_task(_escalate(rec._proc))
        return True

    def delete_job(self, job_id: str) -> bool:
        rec = self.jobs.get(job_id)
        if not rec or rec.status == "running":
            return False
        del self.jobs[job_id]
        self.order = [j for j in self.order if j != job_id]
        return True

    def clear_finished(self) -> int:
        to_remove = [jid for jid, rec in self.jobs.items() if rec.status != "running"]
        for jid in to_remove:
            del self.jobs[jid]
        self.order = [j for j in self.order if j in self.jobs]
        return len(to_remove)

    def subscribe(self, job_id: str) -> asyncio.Queue[dict[str, Any]] | None:
        rec = self.jobs.get(job_id)
        if not rec:
            return None
        q: asyncio.Queue[dict[str, Any]] = asyncio.Queue(maxsize=256)
        rec._subscribers.append(q)
        return q

    def unsubscribe(self, job_id: str, q: asyncio.Queue[dict[str, Any]]) -> None:
        rec = self.jobs.get(job_id)
        if rec and q in rec._subscribers:
            rec._subscribers.remove(q)
