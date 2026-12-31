"""带等比例坐标图、关键轮和逐轮读数的远程复盘长图。"""

import io
import json
import math
from functools import lru_cache

import numpy as np
from inference.shared.frame_header import CAMERA_NAMES
from PIL import Image, ImageDraw, ImageFont
from se3_math import quat_xyzw_to_rotmat

from .export import picture
from .geometry import SIDES, pose

WIDTH, MARGIN = 3600, 55
END = WIDTH - MARGIN
ROWS, HEIGHT = 75, 201
NAVY, INK, TEXT, PAPER, GRID = "#11293b", "#102d3b", "#405965", "#f6f9fa", "#c9d9df"
WHITE, MINT, GOLD, ALERT = "#ffffff", "#87ecdc", "#ffd28d", "#922f1a"
HANDS = {"left": ("左", "#006f69"), "right": ("右", "#a84713")}


@lru_cache(maxsize=96)
def _font(size, bold=False):
    return ImageFont.truetype("NotoSansCJK-Bold.ttc" if bold else "NotoSansCJK-Regular.ttc", size, index=2)


def fmt(value, p=2):
    if value is None:
        return "—"
    return f"{value:.{p}f}"


def values(a, p=2):
    if a is None:
        return "—"
    return "  ".join(fmt(x, p) for x in a)


def six(a):
    return (values(a[:3]) + "  /  " + values(a[3:6])) if a is not None else "—"


def _end_frames(directory):
    video = directory / "videos"
    timeline = video / "timeline.jsonl"
    if not timeline.is_file():
        return {}
    with timeline.open("rb") as stream:
        line = None
        for record in stream:
            if record.strip():
                line = record
    result = {}
    for cam in CAMERA_NAMES:
        try:
            frame = json.loads(line)["frames"][cam]
            with (video / (cam + ".mjpg")).open("rb") as fd:
                fd.seek(frame["offset"])
                src = Image.open(io.BytesIO(fd.read(frame["size"])))
                result[cam] = src.convert("RGB")
        except (OSError, ValueError, KeyError, TypeError):
            continue
    return result


class Sheet:
    def __init__(self, session, frames, info):
        self.session = session
        self.frames = frames
        self.info = info
        self.geo = session.geometry
        self.last = _end_frames(session.directory)
        # 影子执行没有新的硬件读数，不能加入反馈轨迹。
        self.feedback = [x for x in session.reads if not x["shadow"]]
        self.dynamic = info["dynamic_e"]
        self.active = "D" if self.dynamic else "E"
        self.hands = "动态 E(g)" if self.dynamic else "固定 E*"
        self.count = math.ceil(len(frames) / ROWS)
        available = [f for f in frames if f["read"] is not None]
        self.key = max(available, key=self._priority, default=frames[0])
        self.focus = self.anchor(self.key)
        self.im = None

    def anchor(self, f):
        return self.session.reads[f["read"]] if f["read"] is not None else None

    def _priority(self, f):
        next_obs = self.session.anchors.get(f["n"] + 1)
        gap = max(abs(self.anchor(f)[s]["g"] - next_obs[s]["g"]) for s in SIDES) if next_obs else 0.0
        return gap, f["clipped"], f["n"]

    def text(self, x, y, msg, size=32, col=INK, bold=False, width=None, right=False):
        face = _font(size, bold)
        if width:
            width = min(width, x - MARGIN if right else END - x)
            length = face.getlength(msg)
            if length > width:
                face = _font(max(12, math.floor(size * width / length)), bold)
        self.draw.text((x, y), msg, font=face, anchor="rm" if right else "lm", fill=col)

    def line(self, x0, y0, x1, y1, color=GRID, w=2):
        self.draw.line((x0, y0, x1, y1), fill=color, width=w)

    def bar(self, y, title, extra):
        self.draw.rectangle((0, y, WIDTH, y + 84), fill=NAVY)
        self.text(MARGIN, y + 40, title, 42, WHITE, True, 1660)
        self.text(END, y + 40, extra, 32, MINT, False, 1720, True)

    def plot(self, x, y, ref, ydim, *, body=False):
        title = "本体骨架" if body else ("桌面 T" if ref == "T" else "本体基座 B")
        self.text(x, y, title + "    /    X" + "XYZ"[ydim] + "     mm", 40, INK, True)
        if not self.focus:
            self.text(x, y + 220, "无可核对的位姿观测", 33, TEXT)
            return
        points = []
        traces = []
        for s in SIDES:
            if body:
                o = self.focus
                keys = ("waist", s + "_shoulder", s + "_elbow")
                p = [o["body"][k][ref] for k in keys if k in o["body"]]
                p += [o[s]["pose"][k][ref] for k in ("W", self.active)]
                traces.append((s, "body", p))
                points += p
            else:
                for k in ("W", "D", "E"):
                    p = [o[s]["pose"][k][ref] for o in self.feedback]
                    traces.append((s, k, p))
                    points += p
        if body:
            mid = [self.session.calibration["T_table_from_base"][:3, 3] * 1000] + [
                self.focus["body"][k][ref]
                for k in ("ankle", "knee", "waist", "head")
                if k in self.focus["body"]
            ]
            points += mid
            traces.append((None, "body", mid))
        if ref == "T" and ydim == 2:
            points.append([0, 0, 0])
        xy = np.array([[p[0], p[ydim]] for p in points])
        low, high = xy.min(0) - 42, xy.max(0) + 42
        dx, dy = high - low
        scale = min(947 / dx, 720 / dy)
        mid = (low + high) / 2
        low, high = mid - np.array([473.5, 360]) / scale, mid + np.array([473.5, 360]) / scale
        ax = x + 103
        ay = y + 104

        def point(p):
            return round(ax + (p[0] - low[0]) * scale), round(ay + (high[1] - p[ydim]) * scale)

        grid = next((v for v in (1, 2, 5, 10, 20, 25, 50, 100, 200, 250, 500, 1000) if v * scale >= 87), 1000)
        self.draw.rectangle((ax, ay, ax + 947, ay + 720), fill=WHITE)
        self.text(ax, ay - 37, "XYZ"[ydim] + " (mm)", 26, TEXT, True)
        self.text(ax + 947, ay - 37, f"每格 {grid} mm", 26, TEXT, False, right=True)
        self.text(ax + 947, ay + 786, "X (mm)", 26, TEXT, True, right=True)
        for dim in [0, 1]:
            for v in range(math.ceil(low[dim] / grid) * grid, math.floor(high[dim]) + 1, grid):
                c = GRID if v else "#718e9b"
                if dim:
                    z = round(ay + (high[1] - v) * scale)
                    self.line(ax, z, ax + 947, z, c, 2 if v else 4)
                    self.text(ax - 12, z, str(v), 25, TEXT, width=90, right=True)
                else:
                    z = round(ax + (v - low[0]) * scale)
                    self.line(z, ay, z, ay + 720, c, 2 if v else 4)
                    self.text(z + 15, ay + 749, str(v), 25, TEXT, right=True)
        for s, key, pts in traces:
            color = HANDS[s][1] if s else TEXT
            path = [point(p) for p in pts]
            if len(path) > 1:
                if key == "body" or key == self.active:
                    self.draw.line(path, fill=color, width=7, joint="curve")
                else:
                    stride = 5 if key == "W" else 2
                    self.draw.line(path, fill=color, width=2)
                    for u, v in path[::stride]:
                        if key == "W":
                            self.draw.rectangle((u - 3, v - 3, u + 3, v + 3), fill=color)
                        else:
                            self.draw.ellipse((u - 2, v - 2, u + 2, v + 2), fill=color)
            if key == "body":
                for u, v in path:
                    self.draw.ellipse((u - 9, v - 9, u + 9, v + 9), fill=WHITE, outline=color, width=5)
            else:
                u, v = path[0]
                self.draw.ellipse((u - 10, v - 10, u + 10, v + 10), fill=WHITE, outline=color, width=4)
                u, v = path[-1]
                self.draw.polygon([(u, v - 12), (u + 12, v), (u, v + 12), (u - 12, v)], fill=color)
        for i, (s, (name, color)) in enumerate(HANDS.items()):
            p = self.focus[s]["pose"][self.active][ref]
            u, v = point(p)
            for col, vec in zip(("#cf3148", "#148441", "#335ad5"), quat_xyzw_to_rotmat(p[6:]).T):
                a, b = point(np.asarray(p[:3]) + 32 * vec)
                self.line(u, v, a, b, col, 5)
                self.draw.ellipse((a - 5, b - 5, a + 5, b + 5), fill=col)
            self.draw.rectangle((u - 7, v - 7, u + 7, v + 7), fill=color)
            self.text(
                x + 30, ay + 846 + i * 46, f"K  {name}    " + values(p[:3]) + " mm", 32, color, True, width=1087
            )

    def overview(self):
        self.draw.rectangle((0, 0, WIDTH, 312), fill=NAVY)
        st = self.session.header
        info = self.info
        self.text(MARGIN, 59, "双臂推理复盘    /    " + st["session_id"], 43, MINT, True, 2280)
        self.text(END, 59, str(st.get("mode")) + "     ·     " + self.hands, 40, WHITE, True, 1070, True)
        self.text(
            MARGIN,
            156,
            f"{len(self.frames)} 轮采集     {info['predictions']} 个预测点     {info['published']} / {info['planned']} 拍整拍发布",
            67,
            WHITE,
            True,
            2520,
        )
        self.text(
            END,
            153,
            f"限幅 {info['clipped']} 拍   ·   拒绝 {info['rejected']} 拍   ·   部分发布 {info['partial']} 拍",
            39,
            GOLD,
            True,
            1050,
            True,
        )
        stop = self.session.report["summary"].get("stop_reason") or (
            "有结束记录" if self.session.report["summary"] else "缺少结束记录"
        )
        self.text(
            MARGIN, 253, "任务    " + str(st.get("task") or "—").replace("\n", " "), 34, WHITE, width=2420
        )
        self.text(END, 253, "收尾    " + str(stop).replace("\n", " "), 34, GOLD, width=1030, right=True)
        for i, (ref, dim) in enumerate([("T", 1), ("T", 2), ("B", 1)]):
            self.plot(MARGIN + 1175 * i, 389, ref, dim)
        self.text(
            MARGIN,
            1447,
            "青色左手，橙色右手。粗线为本次策略参考点，方点细线为腕，圆点细线为另一指尖参考点。空心圆为起点，菱形为末次可用回读。",
            35,
            INK,
            True,
            width=3430,
        )
        self.text(
            MARGIN,
            1512,
            f"K 为第 {self.key['n']} 轮采集，优先选择开度变化较大的轮次。局部 X 红、Y 绿、Z 蓝，轴长 32 mm。各图按同一图内的实际比例投影。",
            33,
            TEXT,
            width=3430,
        )
        self.bar(
            1566,
            "本体姿态与标定    /    T 桌面系",
            "W 为腕，E* 为固定参考，E(g) 为按开度修正的指间点。XYZ 用 mm，角度用 °。",
        )
        if not self.focus:
            self.text(MARGIN, 1788, "本次缺少可还原的桌面位姿，详见索引告警。", 36, ALERT)
            return
        self.plot(MARGIN, 1725, "T", 2, body=True)
        x = 1235
        self.text(
            x,
            1720,
            "B = Link_Zero_Point    /    T 轴依次向桌内、向左、向上    /    " + self.geo.ref,
            37,
            INK,
            True,
            2250,
        )
        self.text(x, 1795, "B ← T   原始标定矩阵，末列 m", 32, TEXT, True)
        for i, z in enumerate(self.geo.table):
            self.text(x, 1856 + 48 * i, "[   " + values(z, 7) + "   ]", 31, INK, width=1025)
        self.text(x + 1140, 1795, "W ← E*   XYZ / RPY", 32, TEXT, True)
        for i, s in enumerate(SIDES):
            a = self.focus[s]
            self.text(
                x + 1140,
                1856 + i * 99,
                HANDS[s][0] + "   " + six(pose(self.geo.tools[s][self.geo.ref])),
                32,
                HANDS[s][1],
                True,
                1150,
            )
            self.text(
                x + 1140,
                1903 + i * 99,
                f"g = {a['g']:.2f} mm      指间点沿局部 X 偏移 {a['offset_mm']:+.2f} mm",
                31,
                INK,
            )
        self.text(
            x, 2085, "T ← 末端 = (B ← T)^(-1) · (B ← W) · (W ← 末端)。姿态增量为旋转向量。", 34, INK, True, 2285
        )
        for k, key in enumerate(("leg_waist", "neck", "left_arm", "right_arm")):
            label = ["踝 / 膝 / 腰俯仰 / 腰偏航", "颈部滚转 / 俯仰 / 偏航", "左臂 7 轴", "右臂 7 轴"][k]
            self.text(x, 2160 + 56 * k, "K    " + label, 30, TEXT, width=580)
            self.text(x + 600, 2160 + 56 * k, values(self.focus["q"].get(key), 3), 32, INK, width=1590)
        self.text(
            x,
            2407,
            "臂关节按肩内、肩外、上臂、肘、前臂、腕上、腕下排序。骨架为关节正解与反馈参考点连线。",
            30,
            TEXT,
            width=2265,
        )
        self.text(x, 2489, "当前轮    /    桌面系 XYZ 与 RPY", 35, INK, True)
        for j, key in enumerate(("W", "E", "D")):
            for i, s in enumerate(SIDES):
                tag = ["腕 W", "固定 E*", "指间 E(g)"][j]
                self.text(
                    x + i * 1150,
                    2556 + j * 58,
                    HANDS[s][0] + tag + "    " + six(self.focus[s]["pose"][key]["T"]),
                    31,
                    HANDS[s][1],
                    True,
                    1135,
                )
        self.text(
            MARGIN,
            2790,
            "桌面与基座的换系采用会话标定，关节正解及指间几何按工作站规格复算。夹爪参考点高度不直接等于物体或实体指垫的净空。",
            33,
            TEXT,
            width=3460,
        )

    def evidence(self):
        f = self.key
        self.bar(
            2848,
            f"从模型输入到安全发布    /    第 {f['n']} 轮",
            "每手 10 维，位置与开度用 m。模型原始值无量纲，旋转为列优先 rot6d。",
        )
        model = f["model"]
        last = f["last"]
        k = f["source"]
        display = f["display"]
        pre = model.get("pre.observation.state")
        raw = model.get("policy_output")
        row = raw[0][display - 1] if display and raw and len(raw) == 1 and display <= len(raw[0]) else None
        for i, s in enumerate(SIDES):
            x = MARGIN + 1750 * i
            name, col = HANDS[s]
            self.text(
                x,
                2999,
                name
                + "手    "
                + (
                    f"末次发布对应预测步 #{k}"
                    if k
                    else (f"未整拍发布 · 预测 #{display}" if display else "无预测")
                ),
                37,
                col,
                True,
            )
            for n, (label, v) in enumerate(
                [
                    ("输入状态", f["state"]),
                    ("预处理", pre[0] if pre else None),
                    ("原始输出", row),
                    ("后处理", f["display_chunk"]),
                ]
            ):
                self.text(x, 3070 + 61 * n, label, 32, TEXT)
                self.text(
                    x + 185,
                    3070 + 61 * n,
                    values(v[i * 10 : i * 10 + 10] if isinstance(v, list) and len(v) == 20 else None, 5),
                    31,
                    INK,
                    width=1518,
                )
            if last or f["evaluated"]:
                ctrl = (last or f["evaluated"])["control"]
                arm = ctrl.get(s, {})
                self.line(x, 3306, x + 1693, 3306)
                self.text(
                    x,
                    3353,
                    "末次整拍发布    XYZ / RPY · B" if last else "末次控制计算    XYZ / RPY · B（无整拍发布）",
                    32,
                    col,
                    True,
                )
                for n, (stage, label) in enumerate(
                    [("raw", "解码腕部"), ("adapter", "适配腕部"), ("safe", "安全计算"), ("sent", "实际发布")]
                ):
                    value = arm.get(stage, {})
                    self.text(x, 3420 + 56 * n, label, 32, TEXT)
                    self.text(
                        x + 195,
                        3420 + 56 * n,
                        six(value.get("pose", {}).get("W", {}).get("B")),
                        32,
                        INK,
                        width=1040,
                    )
                    self.text(x + 1250, 3420 + n * 56, "g   " + fmt(value.get("g")) + " mm", 31, INK)
        if not last and not f["evaluated"]:
            self.text(MARGIN, 3376, "没有可用的控制拍。", 47, ALERT, True)
            reason = next(
                (v.get("detail") or v.get("reason") for v in self.session.stop if v.get("frame_seq") == f["n"]),
                None,
            )
            if reason:
                self.text(MARGIN, 3494, str(reason).replace("\n", " ")[:190], 34, TEXT, width=3450)
        timing = f["timing"]
        self.text(
            MARGIN,
            3685,
            f"本轮    采集 {fmt(f['camera'].get('capture_ms'))} ms     推理 {fmt(timing.get('infer_ms'))} ms     往返 {fmt(timing.get('rtt_ms'))} ms     执行 {fmt(timing.get('exec_ms'))} ms      计划 {f['planned']} 拍     发布 {f['published']} 拍     限幅 {f['clipped']} 拍",
            37,
            INK,
            True,
            3450,
        )
        self.text(
            MARGIN,
            3760,
            "XYZ 后的姿态按 RPY 排列，角度单位 °。局部预测以各手本轮活动末端为锚点，右乘后恢复腕目标。源步编号从 1 开始，包含 RTC 偏移。",
            32,
            TEXT,
            width=3440,
        )
        self.text(
            MARGIN,
            3822,
            "逐轮图中，发为末拍发布目标相对轮首，观为轮首到下轮采集，没有下轮时只到末拍发布前。干跑的控制拍属于模拟推进，不是实机到位反馈。",
            32,
            TEXT,
            width=3440,
        )
        self.text(
            MARGIN,
            3885,
            "每行的开度顺序为采集、模型、计划、实际发布（mm）。预处理与原始输出按左右手分别列出。三路顺序均为头部、左腕、右腕。",
            32,
            TEXT,
            width=3440,
        )

    def summary(self):
        self.bar(
            3950,
            "实测轨迹    /    首次采集至末次可用回读",
            "位姿为 XYZ (mm) / RPY (°)，净变化为 XYZ 位移 (mm) / 旋转向量 (°)。",
        )
        if not self.feedback:
            self.text(MARGIN, 4140, "无有效几何回读，请查看索引中的具体原因。", 34, ALERT)
            return
        start, end = self.feedback[0], self.feedback[-1]
        x = (MARGIN, 380, 1175, 1970, 2765)
        for pos, label in zip(x, ["手与参考系", "起点", "末次可用回读", "净变化", "末拍发布目标"]):
            self.text(pos, 4090, label, 35, TEXT, True)
        last = next((f["last"] for f in reversed(self.frames) if f["last"]), None)
        for i, s in enumerate(SIDES):
            name, color = HANDS[s]
            for line, (k, ref, label) in enumerate(
                [("W", "B", "腕"), ("W", "T", "腕"), ("E", "B", "E*"), ("E", "T", "E*"), ("D", "T", "E(g)")]
            ):
                y = 4160 + (i * 5 + line) * 56
                a = start[s]["pose"][k]
                b = end[s]["pose"][k]
                sent = (
                    last["control"].get(s, {}).get("sent", {}).get("pose", {}).get(k, {}).get(ref)
                    if last
                    else None
                )
                self.text(x[0], y, name + "    " + ref + " / " + label, 32, color, True)
                vals = [a[ref], b[ref], self.geo.delta(a, b)[ref], sent]
                for n, p in enumerate(vals, 1):
                    self.text(x[n], y, six(p), 31, color if n == 3 else INK, n == 3, 760)
                self.line(MARGIN, y + 28, END, y + 28)
        self.text(
            MARGIN,
            4743,
            "回读为控制拍发布前或采集时的反馈。启用 RTC 时，下一轮采集可能早于本轮末拍，不能当作本轮执行完毕的反馈。",
            33,
            TEXT,
            width=3450,
        )
        self.text(
            MARGIN,
            4800,
            "末拍目标来自最后一次成功整拍发布，晚于它的回读缺失时，不推断已到位。详细模型动作与安全限制请打开逐拍查询。",
            33,
            TEXT,
            width=3450,
        )

    def row(self, f, y, i):
        if i % 2:
            self.draw.rectangle((0, y, WIDTH, y + HEIGHT - 1), fill="#eaf0f3")
        if f is self.key:
            self.draw.rectangle((0, y, WIDTH, y + HEIGHT - 1), fill="#d6ede8")
        if not f["complete"]:
            self.draw.rectangle((0, y, WIDTH, y + HEIGHT - 1), fill="#ffefdd")
        msg = f"第 {f['n']:02d} 轮    {fmt(f['t'])} s     推理 {fmt(f['timing'].get('infer_ms'), 1)} ms    源步 {f['source'] or '—'}    发布 {f['published']}/{f['planned']}    限幅 {f['clipped']}"
        self.text(MARGIN, y + 16, msg, 24, ALERT if f["clipped"] or not f["complete"] else INK, True, 900)
        for h, kind in enumerate(("native", "model")):
            for j, c in enumerate(CAMERA_NAMES):
                thumb = picture(self.session.directory, f, kind, c)
                x = MARGIN + 518 * h + j * (167 if not h else 128)
                if thumb is None:
                    self.text(x, y + 96, "未记录", 23, TEXT)
                else:
                    self.im.paste(
                        thumb.resize((164 if not h else 123, 123), Image.Resampling.LANCZOS), (x, y + 35)
                    )
        self.text(
            MARGIN,
            y + 178,
            "原图   /   工作站解码图      三路时差 "
            + fmt(f["camera"].get("skew_ms"))
            + " ms     "
            + ("已汇总" if f["complete"] else "无整轮汇总"),
            23,
            TEXT,
            width=907,
        )
        for idx, s in enumerate(SIDES):
            x = 1015 + 1295 * idx
            name, c = HANDS[s]
            self.line(x - 14, y + 6, x - 14, y + HEIGHT - 6)
            obs = self.anchor(f)
            if not obs:
                self.text(x, y + 60, "缺少位姿，请查看原始记录", 30, TEXT)
                continue
            p = obs[s]["pose"]
            t = f["last"]
            a = t["control"].get(s, {}) if t else {}
            pred = f["pred"] or {}
            send = a.get("anchor_to_sent", {})
            change = (f["delta"] or {}).get(s, {})
            g = [
                obs[s]["g"],
                pred.get(s, {}).get("g"),
                t["plan"][idx * 10 + 9] * 1000 if t and t["plan"] else None,
                a.get("sent", {}).get("g"),
            ]
            data = [
                (name + " W/B", p["W"]["B"], "E*/B", p["E"]["B"]),
                ("W/T", p["W"]["T"], "E*/T", p["E"]["T"]),
                ("E(g)/T", p["D"]["T"], "发 ΔW/B", send.get("W", {}).get("B")),
                (
                    "预测 Δ局部",
                    pred.get("anchor_delta", {}).get(s, {}).get(self.active, {}).get("local"),
                    "发 Δ末端/T",
                    send.get(self.active, {}).get("T"),
                ),
                ("观 ΔW/T", change.get("W", {}).get("T"), "观 ΔE*/T", change.get("E", {}).get("T")),
                ("观 ΔE(g)/T", change.get("D", {}).get("T"), "开度 g", values(g)),
            ]
            for l, group in enumerate(data):
                for k in range(2):
                    xx = x + 640 * k
                    yy = y + 14 + l * 24
                    self.text(xx, yy, group[2 * k], 20, c, True, width=135)
                    v = group[2 * k + 1]
                    self.text(xx + 138, yy, v if isinstance(v, str) else six(v), 20, INK, width=485)
            raw = f["model"].get("policy_output")
            pre = f["model"].get("pre.observation.state")
            k = f["display"]
            vals = raw[0][k - 1] if raw and k and len(raw) == 1 and k <= len(raw[0]) else None
            for n, (title, v) in enumerate([("预处理", pre[0] if pre else None), ("原始输出", vals)]):
                self.text(x, y + 159 + 25 * n, title, 20, c, True)
                self.text(
                    x + 138,
                    y + 159 + 25 * n,
                    values(v[idx * 10 : idx * 10 + 10] if isinstance(v, list) else None, 4),
                    20,
                    TEXT,
                    width=1120,
                )
        self.line(MARGIN, y + HEIGHT - 1, END, y + HEIGHT - 1)

    def save(self, folder, index):
        frames = self.frames[index * ROWS : (index + 1) * ROWS]
        y = 4920 if index == 0 else 90
        h = y + len(frames) * HEIGHT + 624
        self.im = Image.new("RGB", (WIDTH, h), PAPER)
        self.draw = ImageDraw.Draw(self.im)
        if index == 0:
            self.overview()
            self.evidence()
            self.summary()
        self.bar(
            y - 86,
            f"第 {frames[0]['n']}–{frames[-1]['n']} 轮    /    绝对位姿与增量    ·    {index + 1}/{self.count}",
            "B 基座    T 桌面    W 腕部    末端 " + self.hands + "    ·    XYZ mm / 角度 °",
        )
        for i, f in enumerate(frames):
            self.row(f, y, i)
            y += HEIGHT
        self.draw.rectangle((0, y, WIDTH, h), fill=NAVY)
        self.text(MARGIN, y + 55, "会话录像末帧    /    头部、左腕、右腕", 37, WHITE, True)
        for i, cam in enumerate(CAMERA_NAMES):
            x = MARGIN + i * 664
            if cam in self.last:
                self.im.paste(self.last[cam].resize((640, 480)), (x, y + 107))
            else:
                self.text(x, y + 289, "无录像末帧", 31, TEXT)
        self.text(2110, y + 125, "最后一个可用反馈    /    桌面系 T", 39, MINT, True)
        if self.feedback:
            for i, s in enumerate(SIDES):
                arm = self.feedback[-1][s]
                p = arm["pose"][self.active]["T"]
                self.text(
                    2110,
                    y + 215 + i * 72,
                    f"{HANDS[s][0]}   {six(p)}      g = {arm['g']:.2f} mm",
                    34,
                    WHITE,
                    width=1400,
                )
        self.text(
            2110, y + 400, "发布标志只表示控制后端报告已发布，末拍后缺失的反馈留空。", 31, GOLD, width=1360
        )
        self.text(
            2110, y + 477, "完整预测、反馈、控制报文与标定见本会话的离线查询页及 ZIP。", 31, WHITE, width=1360
        )
        path = folder / ("rollout-debug.jpg" if index == 0 else f"rollout-debug-{index + 1}.jpg")
        self.im.save(path, quality=86, progressive=True)
        self.im.close()
        return path.name, "坐标长图" if self.count == 1 else f"坐标图 {index + 1}/{self.count}"


def save_sheets(session, frames, info, folder):
    sheet = Sheet(session, frames, info)
    for index in range(sheet.count):
        yield sheet.save(folder, index)
