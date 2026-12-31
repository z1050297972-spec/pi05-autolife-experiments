"""可移植的数值明细、每手每轮速查表及自包含的离线页面。"""

import base64
import csv
import gzip
import io
import json
from contextlib import ExitStack
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from inference.shared.frame_header import CAMERA_NAMES
from PIL import Image
from policy_contract import ACTION_20D_NAMES, STATE_20D_NAMES

from verification import sanitize_finite_json

from .geometry import SIDES

HERE = Path(__file__).parent
POSE = ("x_mm", "y_mm", "z_mm", "roll_deg", "pitch_deg", "yaw_deg", "qx", "qy", "qz", "qw")
MOTION = ("dx_mm", "dy_mm", "dz_mm", "rx_deg", "ry_deg", "rz_deg")


def dumps(data):
    return json.dumps(
        data, ensure_ascii=False, allow_nan=False, default=sanitize_finite_json, separators=(",", ":")
    )


def compressed(data):
    return base64.b64encode(gzip.compress(dumps(data).encode(), compresslevel=3, mtime=0)).decode()


def picture(folder, frame, kind, cam):
    # 归档来自远端；图像路径只接受当前帧的固定命名。
    path = folder / kind / f"step_{frame['n']:06d}_{cam}.png"
    if (kind == "model" and not frame.get("npz")) or not path.is_file():
        return None
    try:
        with Image.open(path) as src:
            thumb = src.convert("RGB")
            thumb.thumbnail((256, 192) if kind == "native" else (192, 192))
            return thumb
    except (OSError, ValueError):
        return None


def thumbnails(session, frame):
    images = []
    for kind in ("native", "model"):
        for name in CAMERA_NAMES:
            photo = picture(session.directory, frame, kind, name)
            encoded = None
            if photo:
                data = io.BytesIO()
                photo.save(data, format="JPEG", quality=79)
                encoded = base64.b64encode(data.getvalue()).decode()
            images.append(encoded)
    return images


def vector(row, prefix, keys, values):
    for name, v in zip(keys, values if values is not None else [None] * len(keys), strict=True):
        row[prefix + "_" + name] = v


def poses(row, name, p):
    for ref in ["B", "T"]:
        vector(row, name + "_" + ref, POSE, p and p[ref])


def motions(row, name, m):
    for ref in ["local", "B", "T"]:
        vector(row, name + "_" + ref, MOTION, m and m[ref])


def terminal_tick(frame):
    return next(
        (t for t in reversed(frame["ticks"]) if t["control"] and t["control"]["result"].get("published")), None
    )


def public_row(frame, session, s):
    g = session.geometry
    obs = session.reads[frame["read"]] if frame["read"] is not None else {}
    hand = obs.get(s, {})
    tick = terminal_tick(frame)
    command = tick["control"].get(s, {}) if tick else {}
    src = tick["source"] if tick else None
    pred = frame["pred"][src - 1] if src and src <= len(frame["pred"]) else {}
    change = frame.get("delta_next", {}) or frame.get("delta_last", {})
    row = {
        "轮": frame["n"],
        "时间_s": frame["t"],
        "手": "左" if s == "left" else "右",
        "动态E": session.start.get("dynamic_e"),
        "完整轮": frame["step_summary"],
        "计划拍": len(frame["ticks"]),
        "整拍发布": frame["published"],
        "限幅": frame["clipped"],
        "末发源步": src,
        "观测终点": "下一轮采集" if frame.get("delta_next") else ("末拍前" if change else None),
        "开度_mm": hand.get("g"),
        "模型开度_mm": pred.get(s, {}).get("g"),
        "发布开度_mm": command.get("sent", {}).get("g"),
        "下轮开度_mm": session.anchors.get(frame["n"] + 1, {}).get(s, {}).get("g"),
    }
    for key, name in [("W", "腕"), ("E", "固定E星"), ("D", "指间E")]:
        for ref, rname in [("B", "基座"), ("T", "桌面")]:
            vals = hand.get("pose", {}).get(key, {}).get(ref)
            vector(row, name + rname, POSE[:6], vals[:6] if vals else None)
        vector(row, "观测增量_" + name + "桌面", MOTION, change.get(s, {}).get(key, {}).get("T"))
        vector(
            row, "发布增量_" + name + "桌面", MOTION, command.get("anchor_to_sent", {}).get(key, {}).get("T")
        )
    vector(
        row,
        "预测增量_局部",
        MOTION,
        pred.get("anchor_delta", {}).get(s, {}).get(g.active, {}).get("local") if g else None,
    )
    return {k: round(v, 5) if isinstance(v, float) else v for k, v in row.items()}


def numeric_tables(write, session, f):
    n = f["n"]
    for s in SIDES:
        write("rounds-xyz", public_row(f, session, s))
    state = {
        "round": n,
        "video_s": f["t"],
        "model_matched": "npz" in f,
        "frame_age_ms": f["camera"].get("max_age_ms"),
        "skew_ms": f["camera"].get("skew_ms"),
    }
    for name in (
        "capture_ms",
        "rtt_ms",
        "decode_ms",
        "preprocess_ms",
        "infer_ms",
        "postprocess_ms",
        "exec_ms",
        "loop_total_ms",
    ):
        state[name] = f["timing"].get(name)
    pre = f["model"].get("pre.observation.state")
    vector(state, "input", STATE_20D_NAMES, f["state"] if len(f["state"] or []) == 20 else None)
    vector(state, "normalized", STATE_20D_NAMES, pre[0] if pre and len(pre[0]) == 20 else None)
    write("state", state)
    raw = f["model"].get("policy_output")
    for k, action in enumerate(f["chunk"], 1):
        mapped = [t for t in f["ticks"] if t["source"] == k]
        point = {
            "round": n,
            "step": k,
            "rtc_prefix": k <= f["offset"],
            "planned_ticks": len(mapped),
            "published_ticks": sum(bool(t["control"] and t["control"]["result"]["published"]) for t in mapped),
        }
        vector(
            point,
            "policy",
            ACTION_20D_NAMES,
            raw[0][k - 1] if raw and len(raw) == 1 and len(raw[0]) >= k and len(raw[0][k - 1]) == 20 else None,
        )
        vector(point, "chunk", ACTION_20D_NAMES, action if len(action) == 20 else None)
        for s in SIDES:
            p = f["pred"][k - 1] if f["pred"] else {}
            for key in ("W", "E", "D"):
                poses(point, s + "_" + key, p.get(s, {}).get("pose", {}).get(key))
                for origin in ("anchor_delta", "step_delta"):
                    motions(point, s + "_" + key + "_" + origin, p.get(origin, {}).get(s, {}).get(key))
        write("predictions", point)
    for t in f["ticks"]:
        c = t["control"] or {}
        result = c.get("result", {})
        for i, s in enumerate(SIDES):
            h = c.get(s, {})
            item = result.get(s) or {}
            row = {
                "round": n,
                "tick": t["tick"],
                "side": s,
                "source_step": t["source"],
                "substep": t["part"],
                "substeps": t["parts"],
                "control_line": c.get("line"),
                "observation": c.get("read"),
                "next_read": c.get("next"),
                "shadow": session.dry,
                "accepted": result.get("accepted"),
                "published": bool(result.get("published")),
                "eef_published": result.get("eef_published"),
                "gripper_published": result.get("gripper_published"),
                "partial_publish": result.get("partial_publish"),
                "rejected": result.get("accepted") is False,
                "clamped": result.get("clamped"),
                "coupled_scale": ((c.get("diagnostics") or {}).get(s) or {}).get("coupled_scale"),
                "next_eef_lag_ms": c.get("eef_ts_lag_ms"),
                "next_joints_lag_ms": c.get("joint_ts_lag_ms"),
                "motor_cmd_deg": item.get("target_gripper_deg") if result.get("gripper_published") else None,
            }
            for flag in ("pos_step_clamped", "rot_step_clamped", "gripper_step_clamped", "ws_clamped"):
                row[flag] = item.get(flag)
            vector(
                row,
                "plan",
                [k.removeprefix(s + "_") for k in ACTION_20D_NAMES[10 * i : 10 * i + 10]],
                t["plan"][10 * i : 10 * i + 10] if t["plan"] and len(t["plan"]) == 20 else None,
            )
            for phase in ("raw", "adapter", "safe", "sent"):
                row[phase + "_g_mm"] = h.get(phase, {}).get("g")
                for key in ("W", "E", "D"):
                    poses(row, phase + "_" + key, h.get(phase, {}).get("pose", {}).get(key))
            for phase in (
                "observed_to_raw",
                "raw_to_adapter",
                "adapter_to_safe",
                "anchor_to_sent",
                "before_to_sent",
                "previous_to_sent",
                "before_to_next",
                "sent_to_next",
            ):
                for key in ("W", "E", "D"):
                    motions(row, phase + "_" + key, h.get(phase, {}).get(key))
            write("controls", row)


def readout_tables(write, session):
    for idx, read in enumerate(session.reads):
        stamp = {
            "index": idx,
            "round": read["n"],
            "before_tick": read["tick"],
            "shadow": read["shadow"],
            "t_s": read["t"],
            "eef_ts": read["eef_ts"],
            "joint_ts": read["joint_ts"],
        }
        body = stamp.copy()
        for name, joints in session.calibration["joints"].items():
            vector(body, "deg", joints, read["q"][name])
        for k in (
            "ankle",
            "knee",
            "waist",
            "head",
            "left_shoulder",
            "left_elbow",
            "right_shoulder",
            "right_elbow",
        ):
            poses(body, k, read["body"].get(k))
        for k, v in read["inter"].items():
            vector(body, "right_in_left_" + k, POSE, v)
        write("body", body)
        for s in SIDES:
            arm = read[s]
            item = dict(stamp, side=s, g_mm=arm["g"], dynamic_offset_mm=arm["offset_mm"])
            for k in ("W", "E", "D"):
                poses(item, k, arm["pose"][k])
            poses(item, "wrist_fk", arm.get("fk"))
            write("endpoints", item)


def export(session, work):
    info = {
        "dynamic_e": session.start.get("dynamic_e"),
        "rounds": len(session.items),
        "predictions": 0,
        "planned": 0,
        "published": 0,
        "clipped": 0,
        "rejected": 0,
        "partial": 0,
        "files": {},
    }
    meta = {
        "session": session.header,
        "summary": session.report["summary"],
        "calibration": session.calibration,
        "issues": session.warnings,
        "stop": session.stop,
        "missing_model_frames": session.report["missing_model_frames"],
    }
    actual = [r for r in session.reads if not r["shadow"]]
    if actual:
        meta["total"] = session.geometry.changes(actual[0], actual[-1])
    pages = []
    with ExitStack() as stack:
        writers = {}
        csv_files = []

        def write(name, row):
            if name not in writers:
                file = stack.enter_context((work / (name + ".csv")).open("w", encoding="utf-8-sig", newline=""))
                csv_files.append(file)
                writers[name] = csv.DictWriter(file, fieldnames=list(row))
                writers[name].writeheader()
            writers[name].writerow(row)

        readout_tables(write, session)
        log = stack.enter_context((work / "module-io.jsonl").open("w", encoding="utf8"))
        archive = stack.enter_context(
            ZipFile(work / "rollout-io-data.zip", "w", compression=ZIP_DEFLATED, compresslevel=4)
        )
        encoded = []
        for f in session.rounds():
            results = [t["control"]["result"] for t in f["ticks"] if t["control"]]
            f.update(
                published=sum(r["published"] for r in results),
                clipped=sum(r["clamped"] for r in results),
                rejected=sum(not r["accepted"] for r in results),
                partial=sum(bool(r.get("partial_publish")) for r in results),
            )
            for key in ("published", "clipped", "rejected", "partial"):
                info[key] += f[key]
            info["predictions"] += len(f["chunk"])
            info["planned"] += len(f["ticks"])
            numeric_tables(write, session, f)
            if f.get("npz"):
                archive.write(session.directory / f["npz"], f["npz"])
            indices = {f.get("read"), f.get("next")}
            for t in f["ticks"]:
                if t["control"]:
                    indices.update((t["control"]["read"], t["control"]["next"]))
            log.write(
                dumps({"round": f, "readings": {i: session.reads[i] for i in sorted(indices - {None})}}) + "\n"
            )
            encoded.append(
                {"n": f["n"], "t": f["t"], "values": compressed(f), "images": thumbnails(session, f)}
            )
            last = terminal_tick(f)
            step = last["source"] if last else None
            evaluated = next((t for t in reversed(f["ticks"]) if t["control"]), None)
            display = step or (evaluated["source"] if evaluated else None) or (1 if f["chunk"] else None)
            pages.append(
                {
                    "n": f["n"],
                    "t": f["t"],
                    "npz": f.get("npz"),
                    "published": f["published"],
                    "planned": len(f["ticks"]),
                    "clipped": f["clipped"],
                    "complete": f["step_summary"],
                    "timing": f["timing"],
                    "state": f["state"],
                    "model": f["model"],
                    "source": step,
                    "display": display,
                    "evaluated": evaluated,
                    "display_chunk": f["chunk"][display - 1]
                    if display and display <= len(f["chunk"])
                    else None,
                    "camera": f["camera"],
                    "read": f["read"],
                    "delta": f.get("delta_next") or f.get("delta_last"),
                    "pred": f["pred"][step - 1] if step and step <= len(f["pred"]) else None,
                    "chunk": f["chunk"][step - 1] if step and step <= len(f["chunk"]) else None,
                    "last": last,
                    "offset": f["offset"],
                }
            )
        log.close()
        for file in csv_files:
            file.close()
        archive.write(work / "module-io.jsonl", "module-io.jsonl")
        calibration = work / "calibration.json"
        calibration.write_text(dumps(meta), encoding="utf8")
        archive.write(calibration, calibration.name)
        with (
            (session.directory / "session.jsonl").open("rb") as original,
            archive.open("session-sanitized.jsonl", "w") as redacted,
        ):
            for line in original:
                try:
                    event = json.loads(line)
                except (ValueError, UnicodeDecodeError):
                    event = {"event": "unreadable"}
                if event.get("event") == "session_start":
                    event = session.header
                redacted.write((dumps(event) + "\n").encode())
        archive.write(HERE / "README.md", "README.md")
        for name in writers:
            archive.write(work / (name + ".csv"), name + ".csv")
    info["files"]["module-io.jsonl"] = "逐轮 JSONL"
    info["files"]["calibration.json"] = "标定与配置"
    info["files"]["rollout-io-data.zip"] = "完整数据 ZIP"
    info["files"]["rounds-xyz.csv"] = "逐轮坐标 CSV"
    page = (HERE / "viewer.html").read_text(encoding="utf-8")
    data = dumps({"base": compressed(dict(meta, reads=session.reads, info=info)), "frames": encoded})
    (work / "rollout-io.html").write_text(
        page.replace("__DATA__", data.replace("<", r"\u003c")), encoding="utf8"
    )
    info["files"]["rollout-io.html"] = "逐拍查询"
    return info, pages
