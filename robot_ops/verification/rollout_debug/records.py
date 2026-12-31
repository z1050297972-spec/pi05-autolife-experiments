"""按请求号合并双端记录。只用 control 事件判定发布，保留没有 step 的中断轮。"""

import json
from bisect import bisect_right
from collections import defaultdict
from zipfile import BadZipFile

import cv2
import numpy as np
from inference.robot.camera_image import bgr_to_rgb224
from inference.robot.state_encoder import evaluate_state_distribution
from inference.shared.frame_header import CAMERA_NAMES
from inference.shared.log_writer import request_id_for_frame
from inference.shared.request_codec import (
    InferRequest,
    decode_infer_request,
    encode_infer_request,
)
from inference.workstation.checkpoint_validator import resolve_camera_feature_map
from policy_contract import (
    CANONICAL_TABLE_STATE_FORMAT,
    EXPECTED_ACTION_SEMANTICS,
    unpack_state_20d,
)
from se3_math import pose_to_se3, se3_error
from virtual_camera import build_virtual_camera_rig, load_virtual_camera_config

from .geometry import SIDES, Geometry, transform


def _cameras(path, npz, rig, encoding):
    keys = [key.removeprefix("pre.") for key in npz.files if key.startswith("pre.observation.images.")]
    if not keys:
        return {}
    features = resolve_camera_feature_map(keys)
    rebuilt = {}
    originals = {cam: path.parent.parent / "native" / f"{path.stem}_{cam}.png" for cam in CAMERA_NAMES}
    if rig and all(p.is_file() for p in originals.values()):
        remapped = rig.remap_all({cam: cv2.imread(str(p)) for cam, p in originals.items()})
        req = InferRequest(
            request_id=str(npz["request_id"].item()),
            frame_seq=int(npz["frame_seq"].item()),
            client_ts_ns=int(npz["client_ts_ns"].item()),
            image_encoding=encoding,
            task=str(npz["input.task"].item()),
            state=npz["input.state"],
            images={k: bgr_to_rgb224(v) for k, v in remapped.items()},
        )
        rebuilt = decode_infer_request(encode_infer_request(req)).images
    out = {}
    for name, key in features.items():
        rgb = path.with_name(path.stem + "_" + name + ".png")
        if not rgb.is_file():
            continue
        decoded = cv2.imread(str(rgb))
        if decoded is None:
            continue
        batch = npz["pre." + key]
        metrics = out[name] = {"feature": key}
        if batch.shape == (1, 3, *decoded.shape[:2]):
            tensor = batch[0].transpose(1, 2, 0)
            target = cv2.cvtColor(decoded, cv2.COLOR_BGR2RGB).astype(np.float32) / 255
            metrics["tensor_max_error"] = float(np.max(np.abs(tensor - target)))
        if encoding == "jpeg_q90":
            saved = path.parent.parent / "frames" / (rgb.stem + ".jpg")
            if saved.is_file():
                jpg = cv2.imread(str(saved))
                if jpg is not None:
                    metrics["saved_max_error"] = int(cv2.absdiff(jpg, decoded).max())
        if name in rebuilt:
            metrics["remap_max_error"] = int(
                cv2.absdiff(cv2.cvtColor(rebuilt[name], cv2.COLOR_RGB2BGR), decoded).max()
            )
    return out


def _inputs(path, state, rig, encoding, warnings):
    with np.load(path, allow_pickle=False) as npz:
        if state is not None and not np.array_equal(state, npz["input.state"]):
            raise ValueError("模型输入状态与机载状态不一致")
        keep = {}
        for key in npz.files:
            if key.startswith("pre.observation.images."):
                im = npz[key]
                keep[key] = {"shape": im.shape, "dtype": str(im.dtype), "range": [im.min(), im.max()]}
            elif key not in ("chunk", "input.state", "request_id", "client_ts_ns", "frame_seq"):
                keep[key] = npz[key].tolist()
        try:
            checks = _cameras(path, npz, rig, encoding)
        except (ValueError, KeyError, OSError, cv2.error) as exc:
            warnings.append(f"{path.name}: 相机核对不可用: {exc}")
            checks = {}
        for name, result in checks.items():
            if result.get("tensor_max_error", 0) > 0.5 / 255:
                warnings.append(f"{path.name}/{name}: 模型张量与解码图不一致")
            if result.get("saved_max_error") or result.get("remap_max_error"):
                warnings.append(f"{path.name}/{name}: 工作站复算或存档 JPEG 与解码图不一致")
        return keep, checks


class Session:
    def __init__(self, directory, report):
        self.directory = directory
        self.report = report
        self.warnings = report["issues"]
        self.groups = defaultdict(dict)
        self.samples = []
        self.anchors = {}
        self.start = {}

        self.stop = []
        self.previous = {}
        with (directory / "session.jsonl").open("rb") as stream:
            for line, raw in enumerate(stream, 1):
                try:
                    event = json.loads(raw)
                except (json.JSONDecodeError, UnicodeDecodeError):
                    continue
                kind = event["event"]
                if kind == "session_start":
                    self.start = event
                    continue
                if kind == "estop":
                    self.stop.append(event)
                n = event.get("frame_seq")
                if not n:
                    continue
                expected = request_id_for_frame(report["session_id"], n)
                if event.get("request_id", expected) != expected:
                    self.warnings.append(f"{n}: 忽略请求号不一致的 {kind} 行 {line}")
                    continue
                event["line"] = line
                group = self.groups[n]
                if kind == "control":
                    group.setdefault("controls", {})[event["step_index"]] = event
                else:
                    group[kind] = event
                if kind in ("capture", "control") and (event.get("anchor_obs") or event.get("observation")):
                    self.samples.append(event)
        self.header = {k: v for k, v in self.start.items() if k not in ("server_url", "token", "checkpoint")}
        self.header["checkpoint"] = "/".join(
            str(self.start.get("checkpoint") or "").rstrip("/").rsplit("/", 2)[-2:]
        )
        self.dry = self.start.get("mode") == "dry_run"
        self.geometry = None
        self.items = {f["frame_seq"]: f for f in report["frames"]}
        for n, item in self.items.items():
            if item["request_id"] != request_id_for_frame(self.header["session_id"], n):
                self.warnings.append(f"{n}: 未匹配当前会话，跳过模型文件")
                item.pop("model", None)
                item.pop("model_frames", None)
        if (
            self.start.get("state_format") == CANONICAL_TABLE_STATE_FORMAT
            and self.start.get("action_semantics") == EXPECTED_ACTION_SEMANTICS
            and self.start.get("T_base_from_table") is not None
        ):
            try:
                self.geometry = Geometry(self.start)
            except (ValueError, TypeError, KeyError, OSError) as exc:
                self.warnings.append(f"几何配置不可用: {exc}")
        if self.geometry is None:
            self.warnings.append("缺少桌面系 20D 契约或标定，不计算几何。")
        self.calibration = self.geometry.calibration() if self.geometry else {}
        self.rig = None
        if self.start.get("virtual_camera"):
            try:
                vc = load_virtual_camera_config()
                self.rig = build_virtual_camera_rig(vc, profile="autolife_real")
                self.calibration["local_virtual_camera"] = self.rig.summary_dict()
                self.calibration["local_optical"] = {
                    name: extr.T_parent_from_optical
                    for name, extr in vc.active_autolife_real_extrinsics.items()
                }
            except (ValueError, OSError, KeyError) as exc:
                self.warnings.append(f"本地虚拟相机对照不可用: {exc}")
        self.reads = []
        self.times = []
        self.samples.sort(key=lambda e: e["monotonic_ns"])
        self.origin = next(
            (
                int(f["monotonic_ns"] - f["video_time_s"] * 1e9)
                for f in report["frames"]
                if f.get("video_time_s") is not None
            ),
            self.samples[0]["monotonic_ns"] if self.samples else 0,
        )
        self._observe()

    def _observe(self):
        if self.geometry is None:
            return
        geo = self.geometry
        for e in self.samples:
            n = e["frame_seq"]
            anchor = e["event"] == "capture"
            data = e["anchor_obs"] if anchor else e["observation"]
            try:
                o = geo.observation(data, anchor=anchor)
                if anchor and e.get("state_f32") is not None:
                    active = unpack_state_20d(e["state_f32"])
                    for s in SIDES:
                        error = se3_error(active[s][0], transform(o[s]["pose"][geo.active]["T"]))
                        o[s]["state_error"] = error
                        if (
                            error["pos_err_mm"] > 0.01
                            or error["rot_err_deg"] > 0.01
                            or abs(active[s][1] * 1e3 - o[s]["g"]) > 0.01
                        ):
                            self.warnings.append(f"{n}/{s}: 本机几何或开度与采集的 20D 状态不符，请核对标定")
                o.update(
                    n=n,
                    tick=None if anchor else e["step_index"] + 1,
                    shadow=self.dry and not anchor,
                    t=(e["monotonic_ns"] - self.origin) / 1e9,
                )
                e["read"] = len(self.reads)
                if anchor:
                    self.anchors[n] = o
                self.times.append(e["monotonic_ns"])
                self.reads.append(o)
            except (KeyError, ValueError, TypeError, IndexError, OSError) as exc:
                self.warnings.append(f"{n}: 观测行 {e['line']} 无法复算: {exc}")

    def control(self, e, anchor, plan):
        result = e["result"]
        rid = e.get("read")
        before = self.reads[rid] if rid is not None else None
        # RTC 的下一轮采集可能夹在本轮控制拍之间，必须按时钟关联。
        next_id = bisect_right(self.times, e["monotonic_ns"])
        after = self.reads[next_id] if not self.dry and next_id < len(self.times) else None
        output = {
            "line": e["line"],
            "t": (e["monotonic_ns"] - self.origin) / 1e9,
            "read": rid,
            "next": next_id if after else None,
            "result": result,
            "diagnostics": e.get("diagnostics"),
            "targets": e.get("targets"),
        }
        if after:
            for k in ("eef_ts", "joint_ts"):
                if after[k] is not None:
                    output[k + "_lag_ms"] = (after[k] - e["ts_ns"] / 1e9) * 1000.0
        if self.geometry is None:
            return output
        geo = self.geometry
        for i, s in enumerate(SIDES):
            item = result.get(s)
            diag = (e.get("diagnostics") or {}).get(s)
            target = (e.get("targets") or {}).get(s)
            if not item or not item.get("active"):
                continue
            arm = output[s] = {}
            get_gap = geo.gm.gripper_01_to_opening_mm
            if target:
                arm["adapter"] = geo.hand(
                    s, pose_to_se3(target["pos"], target["quat_xyzw"]), get_gap(target["gripper_01"])
                )
            if diag and target:
                # 动态模式的原始腕目标已经使用逐拍限速后的目标开度。
                g = arm["adapter"]["g"] if geo.dynamic or plan is None else float(plan[i * 10 + 9]) * 1e3
                if not 0 <= g <= geo.gm.max_open_mm:
                    g = None
                arm["raw"] = geo.hand(s, pose_to_se3(diag["raw_target_pos"], diag["raw_target_quat_xyzw"]), g)
            final = geo.hand(
                s, pose_to_se3(item["target_pos"], item["target_quat_xyzw"]), get_gap(item["target_gripper_01"])
            )
            arm["safe"] = final
            if result.get("eef_published"):
                arm["sent"] = (
                    final
                    if result.get("gripper_published")
                    else {"g": None, "pose": {k: final["pose"][k] for k in ("W", "E")}}
                )
            for key, a, b in (
                ("observed_to_raw", before and before[s], arm.get("raw")),
                ("raw_to_adapter", arm.get("raw"), arm.get("adapter")),
                ("adapter_to_safe", arm.get("adapter"), final),
                ("anchor_to_sent", anchor and anchor[s], arm.get("sent")),
                ("before_to_sent", before and before[s], arm.get("sent")),
                ("previous_to_sent", self.previous.get(s), arm.get("sent")),
                ("before_to_next", before and before[s], after and after[s]),
                ("sent_to_next", arm.get("sent"), after and after[s]),
            ):
                if a and b:
                    arm[key] = {k: geo.delta(v, b["pose"][k]) for k, v in a["pose"].items() if k in b["pose"]}
            if "sent" in arm:
                self.previous[s] = arm["sent"]
        return output

    def _round(self, n, group, following):
        item = self.items[n]
        cap = group.get("capture", {})
        request = group.get("rtc_request", group.get("request", {}))
        plan = group.get("plan", {})
        prediction = group.get("prediction", {})
        controls = group.get("controls", {})
        if controls and "step" not in group:
            results = [e["result"] for e in controls.values()]
            item.update(
                executed=sum(r["accepted"] for r in results),
                published=sum(r["published"] for r in results),
                clipped=sum(r["clamped"] for r in results),
                rejected=sum(not r["accepted"] for r in results),
                incomplete=True,
            )
        obs = self.anchors.get(n)
        step = group.get("step", {})
        state = cap.get("state_f32", step.get("state"))
        timing = step.get("timing_ms") or {
            k: prediction.get(k) for k in ("rtt_ms", "infer_ms", "server_total_ms")
        }
        current = {
            "n": n,
            "id": item["request_id"],
            "t": item.get("video_time_s", (cap.get("monotonic_ns", self.origin) - self.origin) / 1e9),
            "state": state,
            "timing": timing,
            "camera": {k: cap.get(k) for k in ("capture_ms", "max_age_ms", "skew_ms", "camera_timestamps_ns")},
            "lines": {k: d["line"] for k, d in group.items() if k != "controls"},
            "request": request,
            "response": {k: v for k, v in prediction.items() if k != "chunk"},
            "read": cap.get("read"),
            "next": following.get("read") if following else None,
            "discard": group.get("rtc_discard", {}).get("reason"),
            "step_summary": bool(step),
            "image_checks": {},
            "model": {},
            "chunk": prediction.get("chunk", []),
            "pred": [],
            "ticks": [],
        }
        if state is not None and self.start.get("state_q01") and self.start.get("state_q99"):
            current["distribution"] = evaluate_state_distribution(
                state,
                self.start["state_q01"],
                self.start["state_q99"],
                ood_norm_limit=self.start.get("init_state_ood_limit", 1.15),
            )
        if item.get("model"):
            try:
                current["model"], current["image_checks"] = _inputs(
                    self.directory / item["model"],
                    cap.get("state_f32"),
                    self.rig,
                    self.start.get("image_encoding"),
                    self.warnings,
                )
                current["npz"] = item["model"]
            except (ValueError, OSError, KeyError, BadZipFile, EOFError) as exc:
                self.warnings.append(f"{n}: 跳过模型输入输出: {exc}")
                item.pop("model", None)
                item.pop("model_frames", None)
                if n not in self.report["missing_model_frames"]:
                    self.report["missing_model_frames"].append(n)
        if obs:
            geo = self.geometry
            end = None if self.dry else next(
                (e["read"] for _, e in sorted(controls.items(), reverse=True) if "read" in e), None
            )
            current["last_read"] = end
            current["delta_next"] = geo.changes(obs, self.anchors.get(n + 1))
            current["delta_last"] = geo.changes(obs, self.reads[end] if end is not None else None)
            try:
                current["pred"] = geo.predict(obs, current["chunk"])
            except (TypeError, IndexError, ValueError) as exc:
                self.warnings.append(f"{n}: 预测位姿无法展开: {exc}")
        offset = plan.get("rtc_offset", prediction.get("rtc_offset", 0))
        bounds = plan.get("source_ticks", [])
        points = plan.get("execution_chunk", [])
        current.update(offset=offset, source_ticks=bounds)
        for j in sorted(set(range(len(points))) | controls.keys()):
            row = points[j] if 0 <= j < len(points) else None
            source = bisect_right(bounds, j)
            mapped = row is not None and 0 < source < len(bounds)
            tick = {
                "tick": j + 1,
                "source": source + offset if mapped else None,
                "part": j - bounds[source - 1] + 1 if mapped else None,
                "parts": bounds[source] - bounds[source - 1] if mapped else None,
                "plan": row,
                "control": None,
            }
            if j in controls:
                tick["control"] = self.control(controls[j], obs, row)
            current["ticks"].append(tick)
        return current

    def rounds(self):
        for n in sorted(self.items):
            yield self._round(n, self.groups[n], self.groups.get(n + 1, {}).get("capture"))
