"""交互启动器输出路径持久化配置与 ``log.json`` 转换结果日志读写（零硬编码本机路径）。"""

from __future__ import annotations

from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import tempfile
from typing import Any
import uuid

CONFIG_ENV_VAR = "PI05_DATA_PIPELINE_CONFIG"


def get_default_config_path() -> Path:
    """返回用户级配置文件路径（优先读取环境变量，其次 XDG_CONFIG_HOME，默认 ~/.config）。"""
    env_override = os.environ.get(CONFIG_ENV_VAR, "").strip()
    if env_override:
        return Path(env_override).expanduser().resolve()
    xdg_home = os.environ.get("XDG_CONFIG_HOME", "").strip()
    base = Path(xdg_home).expanduser() if xdg_home else (Path.home() / ".config")
    return base / "pi05_data_pipeline" / "launcher_config.json"


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        tmp_path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        os.replace(tmp_path, path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


def load_launcher_config(config_path: Path | None = None) -> dict[str, Any]:
    """读取已保存的启动器配置；若不存在或损坏则返回空配置（绝不注入硬编码默认路径）。"""
    cfg_path = config_path if config_path is not None else get_default_config_path()
    if not cfg_path.is_file():
        return {"schema_version": "1.0", "output_root": None, "updated_at_utc": None}
    try:
        data = json.loads(cfg_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {"schema_version": "1.0", "output_root": None, "updated_at_utc": None}
    if not isinstance(data, dict):
        return {"schema_version": "1.0", "output_root": None, "updated_at_utc": None}
    out_root = data.get("output_root")
    if not isinstance(out_root, str) or not out_root.strip():
        out_root = None
    return {
        "schema_version": str(data.get("schema_version", "1.0")),
        "output_root": out_root,
        "updated_at_utc": data.get("updated_at_utc"),
    }


def save_output_root(output_root: Path | str, config_path: Path | None = None) -> Path:
    """持久化保存用户确认的输出根目录，下次启动直接复用。"""
    resolved = Path(output_root).expanduser().resolve()
    cfg_path = config_path if config_path is not None else get_default_config_path()
    payload = {
        "schema_version": "1.0",
        "output_root": str(resolved),
        "updated_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    _write_json_atomic(cfg_path, payload)
    return cfg_path


def append_conversion_log(output_root: Path | str, record: dict[str, Any]) -> Path:
    """在 ``<output_root>/log.json`` 追加写入一次转换/剥离/体检结果记录（原子落盘）。"""
    out_dir = Path(output_root).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "log.json"

    now_utc = datetime.now(timezone.utc)
    now_local = datetime.now().astimezone()
    enriched = {
        "record_id": uuid.uuid4().hex[:12],
        "timestamp_utc": now_utc.isoformat(),
        "timestamp_local": now_local.isoformat(),
        **record,
    }

    records: list[dict[str, Any]] = []
    if log_path.is_file():
        try:
            existing = json.loads(log_path.read_text(encoding="utf-8"))
            if isinstance(existing, dict) and isinstance(existing.get("records"), list):
                records = list(existing["records"])
            elif isinstance(existing, list):
                records = list(existing)
            else:
                shutil.copy2(log_path, out_dir / f"log.json.bak.{int(now_utc.timestamp())}")
        except (OSError, ValueError):
            shutil.copy2(log_path, out_dir / f"log.json.bak.{int(now_utc.timestamp())}")

    records.append(enriched)
    payload = {
        "schema_version": "1.0",
        "output_root": str(out_dir),
        "updated_at_utc": now_utc.isoformat(),
        "total_records": len(records),
        "records": records,
    }
    _write_json_atomic(log_path, payload)
    return log_path


__all__ = [
    "CONFIG_ENV_VAR",
    "append_conversion_log",
    "get_default_config_path",
    "load_launcher_config",
    "save_output_root",
]
