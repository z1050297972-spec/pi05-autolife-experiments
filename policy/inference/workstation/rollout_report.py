"""归档后对齐两端请求，并按机载单调时钟生成可变帧率 MP4。"""

from __future__ import annotations

import argparse
import json
import subprocess
import tempfile
import time
from fractions import Fraction
from pathlib import Path
from zipfile import BadZipFile

import numpy as np

from inference.shared.frame_header import CAMERA_NAMES


def _collect(directory: Path, remote: str, session_id: str) -> None:
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    rsync = ["rsync", "-rts", "-e", "ssh -o BatchMode=yes -o ConnectTimeout=10"]
    source = remote.rstrip("/")
    # 自定义远端目录可能属于另一轮实验。先在临时目录核验两端会话，再更新已有文件。
    with tempfile.TemporaryDirectory(dir=directory) as tmp:
        incoming, current = Path(tmp) / "session.jsonl", directory / "session.jsonl"
        subprocess.run([*rsync, "--", f"{source}/session.jsonl", tmp], check=True)
        for log in (incoming, current) if current.exists() else (incoming,):
            with log.open("rb") as fh:
                first = json.loads(fh.readline())
            if first.get("event") != "session_start" or first.get("session_id") != session_id:
                raise ValueError(f"Unexpected session in {log}, expected {session_id}")
        subprocess.run([*rsync, "--include=/native/***", "--include=/frames/***", "--include=/videos/***",
                        "--exclude=*", "--", f"{source}/", f"{directory}/"], check=True)
        incoming.replace(current)


def _records(path: Path, issues: list[str]):
    with path.open("rb") as source:
        for number, line in enumerate(source, 1):
            try:
                yield json.loads(line)
            except (json.JSONDecodeError, UnicodeDecodeError):
                issue = f"{path.name}: unreadable record on line {number}"
                if issue not in issues:
                    issues.append(issue)


def _export_video(folder: Path, name: str, fps: float, issues: list[str]) -> tuple[Path, int]:
    import av
    import cv2

    target = folder / f"{name}.mp4"
    temp = target.with_suffix(".part.mp4")
    with (
        (folder / f"{name}.mjpg").open("rb") as packets,
        av.open(str(temp), "w", options={"movflags": "+faststart"}) as output,
    ):
        start = stream = None
        for row in _records(folder / "timeline.jsonl", issues):
            if start is None:
                start = row["monotonic_ns"]
            frame = row["frames"].get(name)
            if not frame:
                continue
            packets.seek(frame["offset"])
            data = packets.read(frame["size"])
            if len(data) != frame["size"]:
                issues.append(f"Truncated {name} video at {frame['offset']}")
                break
            bgr = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
            if bgr is None:
                issues.append(f"Invalid {name} JPEG at {frame['offset']}")
                continue
            if stream is None:
                stream = output.add_stream("libx264", rate=Fraction(str(fps)).limit_denominator(1000))
                stream.height, stream.width = bgr.shape[:2]
                stream.pix_fmt = "yuv420p" if all(n % 2 == 0 for n in bgr.shape[:2]) else "yuv444p"
                stream.codec_context.time_base = Fraction(1, 1_000_000)
                stream.options = {"crf": "19", "preset": "veryfast"}
            video_frame = av.VideoFrame.from_ndarray(bgr, format="bgr24")
            video_frame.time_base = stream.codec_context.time_base
            video_frame.pts = (row["monotonic_ns"] - start) // 1000
            for packet in stream.encode(video_frame):
                output.mux(packet)
        if stream is None:
            raise ValueError(f"No video frames recorded for {name}")
        for packet in stream.encode():
            output.mux(packet)
    temp.replace(target)
    return target, start


def _attach_model(directory: Path, item: dict, chunk: np.ndarray | None, issues: list[str]) -> None:
    seq = item["frame_seq"]
    path = directory / "model" / f"step_{seq:06d}.npz"
    if not path.is_file():
        return
    try:
        with np.load(path, allow_pickle=False) as data:
            if (data["request_id"].item() != item["request_id"] or int(data["frame_seq"].item()) != seq
                    or ("client_ts_ns" in item and int(data["client_ts_ns"].item()) != item["client_ts_ns"])
                    or (chunk is not None and not np.array_equal(data["chunk"], chunk))):
                issues.append(f"{seq}: model log mismatch")
                return
    except (OSError, ValueError, EOFError, KeyError, BadZipFile, TypeError) as exc:
        issues.append(f"{seq}: invalid model log ({exc})")
        return
    item["model"] = str(path.relative_to(directory))
    item["model_frames"] = {cam: f"model/{path.stem}_{cam}.png" for cam in CAMERA_NAMES}
    if not all((directory / f).is_file() for f in item["model_frames"].values()):
        issues.append(f"{seq}: missing model input images")
    if chunk is None:
        issues.append(f"{seq}: model log exists without a robot response")


def build_report(directory: Path, *, session_id: str | None = None) -> dict:
    frames: dict[int, dict] = {}
    chunks = {}
    issues = []
    start = end = {}
    for row in _records(directory / "session.jsonl", issues):
        event = row["event"]
        if event == "session_start":
            start = row
            if session_id is not None and session_id != row["session_id"]:
                raise ValueError(f"Expected session {session_id}, got {row['session_id']}")
        elif event == "session_end":
            end = row
        elif event == "frame_error":
            issues.append(f"{row['frame_seq']}: {row['reason']}")
        elif event in ("request", "rtc_request") and row["frame_seq"] in frames:
            frames[row["frame_seq"]]["requested"] = True
        elif event == "estop" and row["frame_seq"] in frames:
            if row["reason"].startswith(("network_timeout_or_disconnect", "rtc_prefetch_failed")):
                frames[row["frame_seq"]]["requested"] = True
        elif event in ("capture", "prediction", "step"):
            seq = int(row["frame_seq"])
            item = frames.setdefault(seq, {"frame_seq": seq, "request_id": row["request_id"]})
            if event == "prediction":
                chunks[seq] = np.asarray(row["chunk"], dtype=np.float32)
                item["predicted"] = True
                item["infer_ms"] = row["infer_ms"]
                item["rtc_offset"] = row["rtc_offset"]
            if event == "step":
                safety = row.get("safety_report") or {}
                item.update(executed=safety.get("executed_steps"), published=safety.get("published_steps"),
                            clipped=safety.get("clipped_steps"), rejected=safety.get("rejected_steps"))
            if event == "capture" or (event == "step" and "client_ts_ns" not in item):
                item.update(client_ts_ns=row["client_ts_ns"], monotonic_ns=row.get("monotonic_ns"))
                for key in ("native_frames", "saved_frames"):
                    if key in row:
                        item[key] = row[key]
                    if start.get("save_frames") and not all(
                        (directory / row.get(key, {}).get(cam, "")).is_file() for cam in CAMERA_NAMES
                    ):
                        issues.append(f"{seq}: missing {key}")
        elif event == "rtc_discard" and row["frame_seq"] in frames:
            frames[row["frame_seq"]]["discard"] = row["reason"]
    if not end:
        issues.append("Missing session_end")
    if end.get("log_error"):
        issues.append(end["log_error"])
    videos = {}
    video = end.get("video") or {}
    if video.get("error"):
        issues.append(f"video: {video['error']}")
    if video.get("errors") or video.get("missed"):
        issues.append(f"video: {video.get('errors', 0)} capture errors, {video.get('missed', 0)} missed sampling periods")
    if start.get("video_fps") and (video or (directory / "videos").exists()):
        for name in CAMERA_NAMES:
            try:
                path, origin = _export_video(directory / "videos", name, start["video_fps"], issues)
                videos[name] = str(path.relative_to(directory))
            except (OSError, ValueError) as exc:
                issues.append(str(exc))
        if videos:
            for item in frames.values():
                if item.get("monotonic_ns") is not None:
                    item["video_time_s"] = max(0., (item["monotonic_ns"] - origin) / 1e9)
    # HTTP 响应可能先于工作站写线程完成。所有请求共用收尾时限，结束后可重新 collect。
    expected = {seq for seq, item in frames.items() if item.get("requested") or item.get("predicted")}
    pending = expected.copy()
    deadline = time.monotonic() + 3
    while pending:
        pending = {seq for seq in pending if not (directory / "model" / f"step_{seq:06d}.npz").is_file()}
        if not pending or time.monotonic() >= deadline:
            break
        time.sleep(.05)
    for seq, item in frames.items():
        _attach_model(directory, item, chunks.get(seq), issues)
    missing = sorted(seq for seq in expected if "model" not in frames[seq])
    report = {"session_id": start.get("session_id"), "mode": start.get("mode"), "summary": end,
              "cameras": CAMERA_NAMES, "videos": videos, "frames": list(frames.values()),
              "missing_model_frames": missing, "issues": issues}
    write_index(directory, report)
    return report


def write_index(directory: Path, report: dict) -> None:
    data = json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2)
    template = Path(__file__).with_name("rollout_viewer.html").read_text(encoding="utf-8")
    html = template.replace("__SESSION_JSON__", data.replace("<", r"\u003c"))
    # 二次生成详细索引时，写满磁盘不能截断已有的基础报告。
    with tempfile.TemporaryDirectory(dir=directory) as tmp:
        work = Path(tmp)
        (work / "index.json").write_text(data, encoding="utf-8")
        (work / "index.html").write_text(html, encoding="utf-8")
        for name in ("index.json", "index.html"):
            (work / name).replace(directory / name)


def main(report_builder=build_report) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--session-id")
    parser.add_argument("--remote", help="SSH host and directory to collect after the robot client exits")
    args = parser.parse_args()
    if args.remote:
        if not args.session_id:
            parser.error("--remote requires --session-id")
        _collect(args.directory, args.remote, args.session_id)
    result = report_builder(args.directory, session_id=args.session_id)
    print(f"[ROLLOUT] {args.directory} | captures={len(result['frames'])} videos={len(result['videos'])} "
          f"missing_model_frames={result['missing_model_frames']} issues={result['issues']}")


if __name__ == "__main__":
    main()
