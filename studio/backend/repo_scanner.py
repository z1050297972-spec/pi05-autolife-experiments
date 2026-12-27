"""Real-time workspace scanner for π0.5 AutoLife Studio.

Reads real GPU telemetry, training logs/PIDs/checkpoints, LeRobot & raw datasets,
YAML configs, Stage 1-5 verification artifacts, and inference rollout frames.
Zero external dependencies beyond stdlib + PyYAML (already in lerobot env).
"""

from __future__ import annotations

from collections import deque
from itertools import islice
import json
import math
import os
import re
import socket
import subprocess
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
DATASETS_ROOT = Path(os.environ.get("PI05_DATASETS_ROOT", "/home/shawn/pika_datasets"))
PYTHON_BIN = os.environ.get(
    "PI05_PYTHON_BIN", "/home/shawn/miniconda3/envs/lerobot/bin/python"
)

AUTOLIFE_SNAPSHOT = Path("assets/autolife_310/rollout_init_pose.json")
ARTIFACTS = REPO_ROOT / "artifacts"
TRAIN_SCRIPTS = REPO_ROOT / "scripts" / "train"
TEST_MODULES = (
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
)

VERIFICATION_STAGES = {
    "stage_1": ("Stage 1 · 原始同步与切段", "stage_1/stage_1_episode0_filter_plan.json"),
    "stage_2_1": ("Stage 2.1 · 手眼 AX=XB 与朝向", "stage_2/stage_2_1_report.json"),
    "stage_2_2": ("Stage 2.2 · 四连杆杠杆臂平移", "stage_2/stage_2_2_report.json"),
    "stage_2_3": ("Stage 2.3 · SE(3) 指尖圆弧闭环", "stage_2/stage_2_3_report.json"),
    "stage_3": ("Stage 3 · 20D 动作编解码", "stage_3/stage_3_report.json"),
    "stage_4": ("Stage 4 · 头摄相对状态与重投影", "stage_4/stage_4_report.json"),
    "stage_5": ("Stage 5 · 机载安全围栏 Dry-Run", "stage_5/stage_5_dry_run_report.json"),
    "e2e": ("E2E · Stage 1→5 7-DOF 闭环仿真", "e2e/stage_1_to_5_e2e_report.json"),
}

ALLOWED_ARTIFACT_DIRS = (
    ARTIFACTS / "verification",
    ARTIFACTS / "rollouts",
    ARTIFACTS / "embodiment_prep",
    ARTIFACTS / "train",
    REPO_ROOT / "inference" / "rollouts",
)
ALLOWED_ARTIFACT_EXTS = {
    ".json",
    ".svg",
    ".jpg",
    ".jpeg",
    ".png",
    ".yaml",
    ".yml",
    ".log",
    ".txt",
}

_TQDM_RE = re.compile(
    r"Training:\s*(\d+)%\|[^|]*\|\s*(\d+)/(\d+)\s*\[([^<\]]+)<([^,\]]+),\s*([0-9.]+)s/step\]"
)
_INFO_RE = re.compile(
    r"INFO\s+(\d{4}-\d{2}-\d{2}\s+\d{2}:\d{2}:\d{2}).*?"
    r"step:([0-9.]+[KkMm]?)\s+.*?loss:([0-9.eE+-]+)\s+grdn:([0-9.eE+-]+)\s+lr:([0-9.eE+-]+)"
    r"(?:.*?step_s:([0-9.]+))?(?:.*?mem_gb:([0-9.]+))?"
)


def _parse_human_step(token: str) -> int:
    t = token.strip().upper()
    if t.endswith("K"):
        return int(round(float(t[:-1]) * 1000))
    if t.endswith("M"):
        return int(round(float(t[:-1]) * 1_000_000))
    return int(round(float(t)))


def _is_pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False


def safe_resolve_artifact(rel_path: str) -> Path | None:
    """Resolve a repository-relative path strictly inside whitelisted artifact dirs."""
    try:
        candidate = (REPO_ROOT / rel_path).resolve()
    except (OSError, ValueError):
        return None
    if not candidate.is_file():
        return None
    if candidate.suffix.lower() not in ALLOWED_ARTIFACT_EXTS:
        return None
    for allowed_root in ALLOWED_ARTIFACT_DIRS:
        try:
            if candidate.is_relative_to(allowed_root.resolve()):
                return candidate
        except OSError:
            continue
    return None


def get_git_summary() -> dict[str, Any]:
    branch = "main"
    commit = ""
    dirty_count = 0
    try:
        branch = (
            subprocess.check_output(
                ["git", "rev-parse", "--abbrev-ref", "HEAD"],
                cwd=REPO_ROOT,
                stderr=subprocess.DEVNULL,
                timeout=2,
            )
            .decode("utf-8", errors="replace")
            .strip()
        )
        commit = (
            subprocess.check_output(
                ["git", "rev-parse", "--short", "HEAD"],
                cwd=REPO_ROOT,
                stderr=subprocess.DEVNULL,
                timeout=2,
            )
            .decode("utf-8", errors="replace")
            .strip()
        )
        status = subprocess.check_output(
            ["git", "status", "--porcelain"],
            cwd=REPO_ROOT,
            stderr=subprocess.DEVNULL,
            timeout=2,
        ).decode("utf-8", errors="replace")
        dirty_count = sum(1 for line in status.splitlines() if line.strip())
    except Exception:
        pass
    return {
        "repo_name": REPO_ROOT.name,
        "repo_root": str(REPO_ROOT),
        "branch": branch,
        "commit": commit,
        "dirty_files": dirty_count,
    }


def get_gpu_telemetry() -> list[dict[str, Any]]:
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=index,name,memory.used,memory.total,utilization.gpu,temperature.gpu",
                "--format=csv,noheader,nounits",
            ],
            stderr=subprocess.DEVNULL,
            timeout=2,
        ).decode("utf-8", errors="replace")
    except Exception:
        return []
    gpus: list[dict[str, Any]] = []
    for line in out.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 6:
            continue
        try:
            mem_used = float(parts[2])
            mem_total = float(parts[3])
            gpus.append(
                {
                    "index": int(parts[0]),
                    "name": parts[1],
                    "memory_used_mb": int(mem_used),
                    "memory_total_mb": int(mem_total),
                    "memory_used_gb": round(mem_used / 1024.0, 1),
                    "memory_total_gb": round(mem_total / 1024.0, 1),
                    "utilization_pct": int(float(parts[4])),
                    "temperature_c": int(float(parts[5])),
                }
            )
        except ValueError:
            continue
    return gpus


def _read_mapping(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    try:
        with path.open("r", encoding="utf-8") as fh:
            data = yaml.safe_load(fh) if path.suffix in (".yaml", ".yml") else json.load(fh)
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError, yaml.YAMLError):
        return {}


def _deep_merge_dicts(*maps: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for m in maps:
        for k, v in m.items():
            if isinstance(v, dict) and isinstance(out.get(k), dict):
                out[k] = _deep_merge_dicts(out[k], v)
            else:
                out[k] = v
    return out


def get_configs_summary() -> dict[str, Any]:
    names = {
        "workstation": "workstation_pi05",
        "robot": "robot_autolife_umi_ego",
        "virtual_camera": "virtual_camera",
        "gripper_mapping": "gripper_mapping",
        "robot_posture": "robot_posture",
    }
    configs = {}
    for key, stem in names.items():
        path = f"config/{stem}.yaml"
        configs[key] = {"path": path, "data": _read_mapping(REPO_ROOT / path)}
    domains = ("virtual_camera", "gripper_mapping", "robot_posture")
    configs["embodiment"] = {
        "path": "config/{" + ",".join(domains) + "}.yaml",
        "data": _deep_merge_dicts(*(configs[key]["data"] for key in domains)),
    }
    return configs


def parse_training_log(log_path: Path) -> dict[str, Any]:
    """Parse real lerobot / scheme_a training log (handles tqdm \\r lines + INFO metric lines)."""
    points: list[dict[str, Any]] = []
    latest_step = 0
    total_steps = 0
    progress_pct = 0
    elapsed = ""
    eta = ""
    sec_per_step: float | None = None
    text = ""
    try:
        if log_path.is_file():
            with log_path.open("rb") as fh:
                fh.seek(max(0, os.fstat(fh.fileno()).st_size - 2 * 1024 * 1024))
                text = fh.read().decode("utf-8", errors="replace")
    except OSError:
        pass

    # Split on both \r and \n to extract tqdm updates and INFO lines cleanly
    segments = re.split(r"[\r\n]+", text)
    last_exact_step = 0
    clean_lines: list[str] = []
    for seg in segments:
        s = seg.strip()
        if not s:
            continue
        tm = _TQDM_RE.search(s)
        if tm:
            progress_pct = int(tm.group(1))
            latest_step = int(tm.group(2))
            total_steps = int(tm.group(3))
            elapsed = tm.group(4).strip()
            eta = tm.group(5).strip()
            try:
                sec_per_step = float(tm.group(6))
            except ValueError:
                pass
            last_exact_step = latest_step

        im = _INFO_RE.search(s)
        if im:
            try:
                step_approx = _parse_human_step(im.group(2))
                loss_v = float(im.group(3))
                grdn_v = float(im.group(4))
                lr_v = float(im.group(5))
                step_s_v = float(im.group(6)) if im.group(6) else sec_per_step
                mem_v = float(im.group(7)) if im.group(7) else None
            except ValueError:
                continue
            if not (math.isfinite(loss_v) and math.isfinite(grdn_v) and math.isfinite(lr_v)):
                continue
            if step_s_v is not None and not math.isfinite(step_s_v):
                step_s_v = None
            if mem_v is not None and not math.isfinite(mem_v):
                mem_v = None
            use_exact = (
                last_exact_step > 0
                and abs(last_exact_step - step_approx) <= max(100, int(step_approx * 0.06))
            )
            exact = last_exact_step if use_exact else step_approx
            point = {
                "timestamp": im.group(1),
                "step": exact,
                "step_label": im.group(2),
                "loss": loss_v,
                "grad_norm": grdn_v,
                "lr": lr_v,
                "step_s": step_s_v,
                "mem_gb": mem_v,
            }
            points.append(point)
            clean_lines.append(s[im.start() :])
        elif not tm and not s.startswith("Training:"):
            clean_lines.append(s)

    # Deduplicate/order by step if restarts happened, keeping latest sequence
    if points and latest_step == 0:
        latest_step = points[-1]["step"]
    if total_steps == 0 and latest_step > 0:
        total_steps = latest_step
        progress_pct = 100

    # Downsample chart points gracefully if >120
    if len(points) > 120:
        stride = max(1, len(points) // 120)
        sampled = points[::stride]
        if sampled[-1] != points[-1]:
            sampled.append(points[-1])
        points = sampled

    tail_lines = clean_lines[-30:]
    if latest_step and total_steps:
        tail_lines.append(
            f"[tqdm] {progress_pct}% | step {latest_step}/{total_steps} | elapsed {elapsed} | eta {eta} | {sec_per_step or 0:.2f}s/step"
        )

    return {
        "points": points,
        "latest_step": latest_step,
        "total_steps": total_steps,
        "progress_pct": progress_pct,
        "elapsed": elapsed,
        "eta": eta,
        "sec_per_step": sec_per_step,
        "tail_lines": tail_lines,
    }


def _scan_checkpoints(run_dir: Path) -> list[dict[str, Any]]:
    checkpoints: list[dict[str, Any]] = []
    ckpt_dir = run_dir / "checkpoints"
    if not ckpt_dir.is_dir():
        return checkpoints
    for c in sorted(ckpt_dir.iterdir()):
        if not c.is_dir():
            continue
        pm = c / "pretrained_model"
        ema = c / "pretrained_model_ema"
        deploy_meta = _read_mapping(pm / "autolife_deploy_meta.json")
        scheme_meta = _read_mapping(pm / "scheme_a_training_meta.json")
        checkpoints.append(
            {
                "name": c.name,
                "run_dir": run_dir.name,
                "path": str(pm if pm.is_dir() else c),
                "has_pretrained": pm.is_dir(),
                "has_ema": ema.is_dir(),
                "has_deploy_meta": bool(deploy_meta),
                "state_format": deploy_meta.get("expected_state_format")
                or deploy_meta.get("state_format")
                or scheme_meta.get("expected_state_format")
                or scheme_meta.get("state_format"),
                "chunk_size": deploy_meta.get("chunk_size")
                or scheme_meta.get("chunk_size"),
                "calibration_fingerprint": deploy_meta.get("calibration_fingerprint"),
                "virtual_camera_enabled": deploy_meta.get("virtual_camera_enabled"),
            }
        )
    return checkpoints


def _match_run_dir(stem: str, candidate_dirs: list[Path]) -> Path | None:
    exact = next((d for d in candidate_dirs if d.name == stem), None)
    if exact is not None:
        return exact
    stem_tokens = {
        t
        for t in re.split(r"[^a-z0-9]+", stem.lower())
        if len(t) >= 2 and t not in {"run", "run1", "run2", "train", "pi05", "log"}
    }
    best_dir: Path | None = None
    best_score = 0
    for d in candidate_dirs:
        dir_tokens = {
            t
            for t in re.split(r"[^a-z0-9]+", d.name.lower())
            if len(t) >= 2 and t not in {"pi05"}
        }
        overlap = len(stem_tokens & dir_tokens)
        if overlap > best_score and overlap >= 2:
            best_score = overlap
            best_dir = d
    return best_dir


def list_training_runs() -> dict[str, Any]:
    out_root = ARTIFACTS / "train"
    scripts_root = TRAIN_SCRIPTS
    runs: list[dict[str, Any]] = []
    all_checkpoints: list[dict[str, Any]] = []

    if out_root.is_dir():
        candidate_dirs = sorted([p for p in out_root.iterdir() if p.is_dir()])
        checkpoints_by_dir = {d: _scan_checkpoints(d) for d in candidate_dirs}
        all_checkpoints = [ckpt for group in checkpoints_by_dir.values() for ckpt in group]

        log_files = sorted(
            out_root.glob("*.log"),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        for lf in log_files:
            if lf.name == "run_queue.log":
                continue
            stem = lf.name.replace(".train.log", "").replace(".log", "")
            pid_file = out_root / f"{stem}.pid"
            pid: int | None = None
            alive = False
            if pid_file.is_file():
                try:
                    pid = int(pid_file.read_text(encoding="utf-8").strip())
                    alive = _is_pid_alive(pid)
                except ValueError:
                    pass
            run_dir = _match_run_dir(stem, candidate_dirs)
            checkpoints = checkpoints_by_dir.get(run_dir, []) if run_dir is not None else []

            parsed = parse_training_log(lf)
            mtime = lf.stat().st_mtime
            if not alive and (time.time() - mtime) < 120 and parsed["latest_step"] < parsed["total_steps"]:
                alive = True

            latest_pt = parsed["points"][-1] if parsed["points"] else None
            runs.append(
                {
                    "id": stem,
                    "log_file": str(lf.relative_to(REPO_ROOT)),
                    "output_dir": str(run_dir.relative_to(REPO_ROOT)) if run_dir is not None else None,
                    "pid": pid,
                    "status": "running" if alive else "completed",
                    "updated_at": mtime,
                    **parsed,
                    "latest_loss": latest_pt["loss"] if latest_pt else None,
                    "latest_lr": latest_pt["lr"] if latest_pt else None,
                    "latest_grad_norm": latest_pt["grad_norm"] if latest_pt else None,
                    "latest_mem_gb": latest_pt["mem_gb"] if latest_pt else None,
                    "checkpoints": checkpoints,
                }
            )

    scripts: list[dict[str, str]] = []
    if scripts_root.is_dir():
        for sf in sorted(scripts_root.glob("run_*.sh")):
            desc = ""
            try:
                for line in sf.read_text(encoding="utf-8", errors="replace").splitlines()[:6]:
                    if line.startswith("#") and not line.startswith("#!") and not line.startswith("# =="):
                        desc = line.lstrip("# ").strip()
                        break
            except OSError:
                pass
            scripts.append(
                {
                    "name": sf.name,
                    "path": str(sf.relative_to(REPO_ROOT)),
                    "description": desc,
                }
            )

    return {"runs": runs, "scripts": scripts, "all_checkpoints": all_checkpoints}


def list_datasets() -> list[dict[str, Any]]:
    datasets: list[dict[str, Any]] = []
    if not DATASETS_ROOT.is_dir():
        return datasets
    for entry in sorted(DATASETS_ROOT.iterdir()):
        if not entry.is_dir():
            continue
        meta_dir = entry / "meta"
        info = _read_mapping(meta_dir / "info.json")
        deploy_meta = _read_mapping(meta_dir / "autolife_deploy_meta.json")
        has_chunk_stats = (meta_dir / "pi05_chunk_anchored_stats.json").is_file()
        is_lerobot = bool(info)
        features = info.get("features", {}) if isinstance(info.get("features"), dict) else {}
        cameras = [k for k in features if "images" in k]
        mode = deploy_meta.get("mode") or (
            "umi" if len(cameras) == 2 else ("umi_ego" if len(cameras) >= 3 else "raw")
        )
        ep_count = info.get("total_episodes")
        episode_dirs: list[str] = []
        if not is_lerobot:
            try:
                eps = sorted(
                    sub.name
                    for sub in entry.iterdir()
                    if sub.is_dir() and sub.name.startswith("episode")
                )
                ep_count = len(eps)
                episode_dirs = eps[:24]
            except PermissionError:
                ep_count = None
        datasets.append(
            {
                "name": entry.name,
                "path": str(entry),
                "kind": "lerobot_pi05" if is_lerobot else "raw_pika",
                "mode": mode,
                "episodes": ep_count,
                "episode_dirs": episode_dirs,
                "frames": info.get("total_frames"),
                "fps": info.get("fps"),
                "cameras": cameras,
                "has_chunk_stats": has_chunk_stats,
                "has_deploy_meta": bool(deploy_meta),
                "state_format": deploy_meta.get("expected_state_format")
                or deploy_meta.get("state_format"),
                "chunk_size": deploy_meta.get("chunk_size") or info.get("chunks_size"),
                "virtual_camera": deploy_meta.get("virtual_camera_enabled"),
                "virtual_camera_mode": deploy_meta.get("virtual_camera_mode"),
                "calibration_fingerprint": deploy_meta.get("calibration_fingerprint"),
            }
        )
    return datasets


def get_verification_summary() -> dict[str, Any]:
    art_root = ARTIFACTS / "verification"
    stages: list[dict[str, Any]] = []
    for sid, (title, rel) in VERIFICATION_STAGES.items():
        fp = art_root / rel
        report = _read_mapping(fp)
        ep0 = (
            report.get("episodes", [{}])[0]
            if sid == "stage_1"
            and isinstance(report.get("episodes"), list)
            and report.get("episodes")
            and isinstance(report["episodes"][0], dict)
            else None
        )
        if sid == "stage_5" and "overall_pass" in report:
            status = "PASS" if report["overall_pass"] is True else "FAIL"
        elif ep0 is not None:
            status = str(ep0.get("verdict") or "UNKNOWN")
        else:
            status = (
                report.get("overall_status")
                or report.get("verdict")
                or report.get("status")
                or ("UNKNOWN" if fp.is_file() else "MISSING")
            )
        summary_pairs: list[dict[str, Any]] = []
        if sid == "stage_1" and report:
            src_s1 = ep0 if ep0 is not None else report
            kept_ratio = src_s1.get("kept_ratio")
            segs = src_s1.get("kept_segments")
            n_segs = len(segs) if isinstance(segs, list) else src_s1.get("n_kept_segments", "-")
            summary_pairs = [
                {
                    "k": "保留帧率",
                    "v": f"{round(float(kept_ratio) * 100, 1)}%" if kept_ratio is not None else "—",
                },
                {"k": "有效片段", "v": str(n_segs)},
                {"k": "判定结论", "v": str(src_s1.get("verdict", status))},
            ]
        elif sid == "stage_5" and report:
            summary_pairs = [
                {"k": "overall_pass", "v": str(report.get("overall_pass"))},
                {"k": "执行模式", "v": str(report.get("mode", "mock"))},
            ]
        elif sid == "e2e" and report:
            s3 = report.get("stage_3_action_chunks") if isinstance(report.get("stage_3_action_chunks"), dict) else {}
            s4 = (
                report.get("stage_4_head_camera_and_state_loop")
                if isinstance(report.get("stage_4_head_camera_and_state_loop"), dict)
                else {}
            )
            summary_pairs = [
                {"k": "块锚定误差", "v": f"{s3.get('chunk_composition_max_pos_err_mm', 0)} mm"},
                {"k": "初姿 FK 误差", "v": f"{s4.get('init_pose_live_fk_max_err_mm', 0)} mm"},
                {"k": "回放步数", "v": f"{s3.get('n_frames', 0)} 帧 / {s3.get('n_chunks', 0)} chunks"},
            ]
        stages.append(
            {
                "id": sid,
                "title": title,
                "status": str(status).upper(),
                "report_path": str(fp.relative_to(REPO_ROOT)) if fp.is_file() else None,
                "updated_at": fp.stat().st_mtime if fp.is_file() else None,
                "summary": summary_pairs,
                "report": ep0 if ep0 is not None else report,
            }
        )

    media: list[dict[str, Any]] = []
    if art_root.is_dir():
        for f in sorted(art_root.rglob("*")):
            if f.is_file() and f.suffix.lower() in {".svg", ".jpg", ".jpeg", ".png"}:
                rel = str(f.relative_to(REPO_ROOT))
                media.append(
                    {
                        "name": f.name,
                        "stage": f.relative_to(art_root).parts[0],
                        "rel_path": rel,
                        "url": f"/api/artifact?path={urllib.parse.quote(rel, safe='/')}",
                        "ext": f.suffix.lower(),
                    }
                )

    rrds: list[dict[str, Any]] = []
    if art_root.is_dir():
        for f in sorted(art_root.rglob("*.rrd")):
            if f.is_file():
                rrds.append(
                    {
                        "name": f.name,
                        "rel_path": str(f.relative_to(REPO_ROOT)),
                        "size_mb": round(f.stat().st_size / (1024 * 1024), 2),
                    }
                )

    return {"stages": stages, "media": media, "rrds": rrds}


def get_dataset_20d_stats(dataset_path: str) -> dict[str, Any] | None:
    """Safely read 20D chunk-anchored stats and deploy metadata for a whitelisted dataset."""
    if not dataset_path:
        return None
    try:
        p = Path(dataset_path).resolve()
    except (OSError, ValueError):
        return None
    allowed = [DATASETS_ROOT.resolve(), REPO_ROOT.resolve()]
    if not any(p == root or p.is_relative_to(root) for root in allowed):
        return None
    meta_dir = p / "meta"
    if not meta_dir.is_dir():
        return None
    chunk_stats = _read_mapping(meta_dir / "pi05_chunk_anchored_stats.json")
    raw_stats = _read_mapping(meta_dir / "stats.json")
    deploy_meta = _read_mapping(meta_dir / "autolife_deploy_meta.json")
    stats_src = chunk_stats if chunk_stats else raw_stats
    if not stats_src:
        return None
    return {
        "dataset_name": p.name,
        "dataset_path": str(p),
        "is_chunk_anchored": bool(chunk_stats),
        "state_format": deploy_meta.get("expected_state_format")
        or deploy_meta.get("state_format"),
        "mode": deploy_meta.get("mode"),
        "chunk_size": deploy_meta.get("chunk_size", 50),
        "calibration_fingerprint": deploy_meta.get("calibration_fingerprint"),
        "virtual_camera_enabled": deploy_meta.get("virtual_camera_enabled"),
        "virtual_camera_mode": deploy_meta.get("virtual_camera_mode"),
        "meta": stats_src.get("_meta", {}),
        "observation_state": stats_src.get("observation.state", {}),
        "action": stats_src.get("action", {}),
    }


def _parse_session_jsonl(jsonl_path: Path) -> dict[str, Any]:
    start_info: dict[str, Any] = {}
    end_info: dict[str, Any] = {}
    steps_by_seq: dict[int, dict[str, Any]] = {}
    selected_lines = []
    try:
        if jsonl_path.is_file():
            with jsonl_path.open(encoding="utf-8", errors="replace") as stream:
                selected_lines = list(islice(stream, 260))
                selected_lines.extend(deque(stream, maxlen=40))
    except OSError:
        pass

    for line in selected_lines:
        s = line.strip()
        if not s:
            continue
        try:
            obj = json.loads(s)
        except ValueError:
            continue
        if not isinstance(obj, dict):
            continue
        ev = obj.get("event")
        if ev == "session_start":
            start_info = {
                "mode": obj.get("mode"),
                "model_id": obj.get("model_id"),
                "device": obj.get("device"),
                "image_encoding": obj.get("image_encoding"),
                "state_format": obj.get("state_format"),
                "task": obj.get("task"),
                "k_exec": obj.get("k_exec"),
                "hz": obj.get("hz"),
            }
        elif ev == "step":
            try:
                seq = int(obj.get("frame_seq", 0))
            except (TypeError, ValueError):
                continue
            timing = obj.get("timing_ms") if isinstance(obj.get("timing_ms"), dict) else {}
            srep = (
                obj.get("safety_report")
                if isinstance(obj.get("safety_report"), dict)
                else (obj.get("stage5_report") if isinstance(obj.get("stage5_report"), dict) else {})
            )
            try:
                payload_kb = round(float(obj.get("payload_bytes", 0)) / 1024.0, 1)
            except (TypeError, ValueError):
                payload_kb = 0.0
            steps_by_seq[seq] = {
                "frame_seq": seq,
                "payload_kb": payload_kb,
                "rtt_ms": timing.get("rtt_ms") or timing.get("total_ms"),
                "infer_ms": timing.get("infer_ms") or timing.get("server_infer_ms"),
                "clipped_steps": srep.get("clipped_steps", 0),
                "rejected_steps": srep.get("rejected_steps", 0),
            }
        elif ev == "session_end":
            end_info = {
                "steps_completed": obj.get("steps_completed"),
                "estopped": obj.get("estopped"),
                "stop_reason": obj.get("stop_reason"),
                "total_clipped_steps": obj.get("total_clipped_steps", 0),
                "total_rejected_steps": obj.get("total_rejected_steps", 0),
                "rtt_ms_mean": obj.get("rtt_ms_mean"),
                "rtt_ms_p95": obj.get("rtt_ms_p95"),
                "infer_ms_mean": obj.get("infer_ms_mean"),
                "infer_ms_p95": obj.get("infer_ms_p95"),
            }
    return {"start": start_info, "end": end_info, "steps": steps_by_seq}


def list_rollouts() -> list[dict[str, Any]]:
    roots: list[Path] = []
    seen_real: set[Path] = set()
    for candidate in (ARTIFACTS / "rollouts", REPO_ROOT / "inference" / "rollouts"):
        if candidate.is_dir():
            real = candidate.resolve()
            if real not in seen_real:
                seen_real.add(real)
                roots.append(candidate)

    sessions: list[dict[str, Any]] = []
    seen_names: set[str] = set()
    for roll_root in roots:
        for d in sorted(roll_root.iterdir(), reverse=True):
            if not d.is_dir() or d.name in seen_names:
                continue
            seen_names.add(d.name)
            parsed_jsonl = _parse_session_jsonl(d / "session.jsonl")
            steps_map: dict[int, dict[str, Any]] = parsed_jsonl["steps"]
            frames_dir = d / "frames"
            frame_sets: list[dict[str, Any]] = []
            if frames_dir.is_dir():
                cameras = ("head", "left_wrist", "right_wrist")
                prefixes = {
                    image.name.removesuffix(f"_{camera}.jpg")
                    for camera in cameras for image in frames_dir.glob(f"*_{camera}.jpg")
                }
                for prefix in sorted(prefixes)[:24]:
                    seq_match = re.search(r"(\d+)$", prefix)
                    seq_num = int(seq_match.group(1)) if seq_match else 0
                    frame = {"step": prefix, "seq": seq_num, "telemetry": steps_map.get(seq_num)}
                    for camera in cameras:
                        path = frames_dir / f"{prefix}_{camera}.jpg"
                        rel = urllib.parse.quote(str(path.relative_to(REPO_ROOT)), safe="/")
                        frame[camera] = f"/api/artifact?path={rel}" if path.is_file() else ""
                    frame_sets.append(frame)
            summary = _read_mapping(d / "session_summary.json")
            if not summary and (parsed_jsonl["start"] or parsed_jsonl["end"]):
                summary = {**parsed_jsonl["start"], **parsed_jsonl["end"]}
            sessions.append(
                {
                    "name": d.name,
                    "rel_path": str(d.relative_to(REPO_ROOT)),
                    "frame_count": len(frame_sets),
                    "frames": frame_sets,
                    "summary": summary,
                }
            )
    return sessions


def probe_workstation_inference(port: int = 8080, token: str | None = None) -> dict[str, Any]:
    """Quick localhost probe for workstation pi0.5 inference server (handles Bearer 401)."""
    url = f"http://127.0.0.1:{port}/health"
    t0 = time.perf_counter()
    headers: dict[str, str] = {}
    tok = (token or os.environ.get("PI05_INFER_TOKEN") or "").strip()
    if tok:
        headers["Authorization"] = f"Bearer {tok}"
    try:
        req = urllib.request.Request(url, headers=headers, method="GET")
        with urllib.request.urlopen(req, timeout=0.25) as resp:
            raw = resp.read(4096).decode("utf-8", errors="replace")
            dt_ms = round((time.perf_counter() - t0) * 1000.0, 1)
            try:
                payload = json.loads(raw)
            except json.JSONDecodeError:
                payload = {"raw": raw[:200]}
            return {
                "online": resp.status == 200,
                "auth_required": False,
                "port": port,
                "latency_ms": dt_ms,
                "health": payload,
            }
    except urllib.error.HTTPError as exc:
        dt_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        if exc.code in (401, 403):
            return {
                "online": True,
                "auth_required": True,
                "port": port,
                "latency_ms": dt_ms,
                "health": None,
            }
        return {"online": False, "auth_required": False, "port": port, "latency_ms": None, "health": None}
    except (OSError, socket.timeout, ValueError):
        return {"online": False, "auth_required": False, "port": port, "latency_ms": None, "health": None}


def _finite_float(val: Any) -> float | None:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        return None
    f = float(val)
    return f if math.isfinite(f) else None


def _finite_vec(raw: Any, length: int) -> list[float] | None:
    if not isinstance(raw, list) or len(raw) < length:
        return None
    out: list[float] = []
    for item in raw[:length]:
        f = _finite_float(item)
        if f is None:
            return None
        out.append(f)
    return out


def get_autolife_snapshot() -> dict[str, Any] | None:
    """Read real AutoLife 310 hardware reset snapshot from assets/autolife_310/."""
    init_path = REPO_ROOT / AUTOLIFE_SNAPSHOT
    eef_path = REPO_ROOT / "assets" / "autolife_310" / "live_snapshot_eef.json"
    if init_path.is_file():
        raw = _read_mapping(init_path)
        obs = raw.get("stage5_observation") if isinstance(raw.get("stage5_observation"), dict) else {}
        left_pos = _finite_vec(obs.get("left_pos"), 3)
        right_pos = _finite_vec(obs.get("right_pos"), 3)
        if left_pos and right_pos:
            e_ts = _finite_float(obs.get("source_eef_ts_s"))
            j_ts = _finite_float(obs.get("source_joints_ts_s"))
            sync_ms = round(abs(j_ts - e_ts) * 1000.0, 3) if (e_ts is not None and j_ts is not None) else None
            sep_mm = round(
                math.sqrt(sum((left_pos[i] - right_pos[i]) ** 2 for i in range(3))) * 1000.0,
                1,
            )
            return {
                "path": str(init_path.relative_to(REPO_ROOT)),
                "node_id": str(raw.get("node_id") or "0_310"),
                "captured_at_wall_s": _finite_float(raw.get("captured_at_wall_s")),
                "sync_delta_ms": sync_ms,
                "left_pos_m": left_pos,
                "left_quat_xyzw": _finite_vec(obs.get("left_quat_xyzw"), 4),
                "right_pos_m": right_pos,
                "right_quat_xyzw": _finite_vec(obs.get("right_quat_xyzw"), 4),
                "head_pos_m": _finite_vec(obs.get("head_pos"), 3),
                "head_quat_xyzw": _finite_vec(obs.get("head_quat_xyzw"), 4),
                "left_gripper_01": _finite_float(obs.get("left_gripper_01")),
                "right_gripper_01": _finite_float(obs.get("right_gripper_01")),
                "neck_deg": _finite_vec(obs.get("neck_deg"), 3),
                "leg_waist_deg": _finite_vec(obs.get("leg_waist_deg"), 4),
                "left_arm_deg": _finite_vec(obs.get("left_arm_deg"), 7),
                "right_arm_deg": _finite_vec(obs.get("right_arm_deg"), 7),
                "bimanual_wrist_sep_mm": sep_mm,
            }
    if eef_path.is_file():
        raw = _read_mapping(eef_path)
        l_eef = raw.get("left_eef_pose") if isinstance(raw.get("left_eef_pose"), dict) else {}
        r_eef = raw.get("right_eef_pose") if isinstance(raw.get("right_eef_pose"), dict) else {}
        h_eef = raw.get("head_pose") if isinstance(raw.get("head_pose"), dict) else {}
        left_pos = _finite_vec(l_eef.get("position"), 3)
        right_pos = _finite_vec(r_eef.get("position"), 3)
        if not left_pos or not right_pos:
            return None
        sep_mm = round(
            math.sqrt(sum((left_pos[i] - right_pos[i]) ** 2 for i in range(3))) * 1000.0,
            1,
        )
        return {
            "path": str(eef_path.relative_to(REPO_ROOT)),
            "node_id": "0_310",
            "captured_at_wall_s": _finite_float(raw.get("timestamp")),
            "sync_delta_ms": None,
            "left_pos_m": left_pos,
            "left_quat_xyzw": _finite_vec(l_eef.get("rotation"), 4),
            "right_pos_m": right_pos,
            "right_quat_xyzw": _finite_vec(r_eef.get("rotation"), 4),
            "head_pos_m": _finite_vec(h_eef.get("position"), 3),
            "head_quat_xyzw": _finite_vec(h_eef.get("rotation"), 4),
            "left_gripper_01": None,
            "right_gripper_01": None,
            "neck_deg": None,
            "leg_waist_deg": None,
            "left_arm_deg": None,
            "right_arm_deg": None,
            "bimanual_wrist_sep_mm": sep_mm,
        }
    return None


def get_overview_payload(
    inference_port: int | None = None, inference_token: str | None = None
) -> dict[str, Any]:
    configs = get_configs_summary()
    ws_data = configs.get("workstation", {}).get("data")
    ws_server = ws_data.get("server") if isinstance(ws_data, dict) and isinstance(ws_data.get("server"), dict) else {}
    raw_port = ws_server.get("port", 8080)
    try:
        cfg_port = int(raw_port) if raw_port is not None and not isinstance(raw_port, bool) else 8080
    except (TypeError, ValueError):
        cfg_port = 8080
    ws_port = inference_port if inference_port is not None else cfg_port
    return {
        "timestamp": time.time(),
        "git": get_git_summary(),
        "gpus": get_gpu_telemetry(),
        "services": {
            "workstation_inference": probe_workstation_inference(ws_port, inference_token),
        },
        "configs": configs,
        "autolife_snapshot": get_autolife_snapshot(),
        "training": list_training_runs(),
        "datasets": list_datasets(),
        "verification": get_verification_summary(),
        "rollouts": list_rollouts(),
        "test_modules": list(TEST_MODULES),
    }
