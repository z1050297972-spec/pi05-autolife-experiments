"""工作站收尾。复盘失败不会使原始归档或基础索引丢失。"""

import logging
import tempfile
from pathlib import Path

from inference.workstation import rollout_report


def build_report(directory: Path, *, session_id: str | None = None) -> dict:
    directory = Path(directory)
    report = rollout_report.build_report(directory, session_id=session_id)
    if not report["frames"]:
        return report
    try:
        from .export import export
        from .records import Session
        from .sheet import save_sheets

        session = Session(directory, report)
        destination = directory / "module-io"
        if destination.is_symlink():
            raise ValueError("module-io 必须是会话内的实际目录")
        destination.mkdir(mode=0o700, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=destination) as temp:
            work = Path(temp)
            info, frames = export(session, work)
            try:
                for name, label in save_sheets(session, frames, info, work):
                    info["files"][name] = label
            except (OSError, ValueError, RuntimeError) as exc:
                report["issues"].append(f"调试图未完整生成: {exc}")
            for name in info["files"]:
                (work / name).replace(destination / name)
            report["module_io"] = info
        print(
            f"[MODULE IO] {destination} | {info['rounds']} rounds, {info['predictions']} predictions, "
            f"{info['published']}/{info['planned']} published"
        )
    except Exception as exc:
        logging.getLogger(__name__).exception("逐模块复盘失败，原始数据已保留")
        report["issues"].append(f"逐模块复盘失败: {type(exc).__name__}: {exc}")
    try:
        rollout_report.write_index(directory, report)
    except (OSError, ValueError) as exc:
        logging.getLogger(__name__).warning("更新复盘索引失败: %s", exc)
        report["issues"].append(f"更新复盘索引失败: {exc}")
    return report
