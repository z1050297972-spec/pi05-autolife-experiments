"""按仿真控制拍渲染，原始图像与桌面系轨迹在录制端点同步切换。"""

from __future__ import annotations

from fractions import Fraction
from functools import lru_cache
from pathlib import Path

import av
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from policy_contract import (
    ARM_OFFSETS,
    HEAD_CAM_KEY,
    LEFT_WRIST_CAM_KEY,
    RIGHT_WRIST_CAM_KEY,
)

from .episode import Episode, video_frames
from .scene import Scene
from .simulation import Simulation

INK = "#142F42"
MUTED = "#486272"
RED = "#AE3824"
HANDS = (("left", "左", "#007973"), ("right", "右", "#C75316"))


@lru_cache(maxsize=16)
def _font(size: int, bold: bool):
    name = "NotoSansCJK-Bold.ttc" if bold else "NotoSansCJK-Regular.ttc"
    return ImageFont.truetype(name, size, index=2)


def _text(draw, x, y, value, size=18, color=INK, bold=False, right=False):
    draw.text((x, y), value, font=_font(size, bold), fill=color, anchor="rm" if right else "lm")


def _thumbnail(image, frames, key, x, y, width):
    height = width * 3 // 4
    if key not in frames:
        draw = ImageDraw.Draw(image)
        draw.rectangle((x, y, x+width, y+height), "#EDF2F4")
        _text(draw, x+16, y+height//2, "无此路录制画面", 17, MUTED)
        return
    resized = cv2.resize(frames[key], (width, height), interpolation=cv2.INTER_AREA)
    image.paste(Image.fromarray(resized[:, :, ::-1]), (x, y))


def _plot(draw, x, title, unit, paths, i):
    draw.rounded_rectangle((x, 640, x+504, 828), 12, fill="white")
    _text(draw, x+17, 668, title, 19, bold=True)
    _text(draw, x+487, 668, unit, 15, MUTED, right=True)
    for (_, _, color), points in zip(HANDS, paths, strict=True):
        draw.line(points, "#D6E0E5", width=3)
        if i:
            draw.line(points[:i+1], color, width=3)
        u, v = points[i]
        draw.ellipse((u-6, v-6, u+6, v+6), color, "white", width=2)


def _recorded_plots(ep: Episode):
    # 俯视图使用相同的横纵比例，桌内为上，操作者左侧为左。
    xy = np.stack([ep.states[:, [j+1, j]] for j in ARM_OFFSETS])
    lo, hi = xy.min(axis=(0, 1)), xy.max(axis=(0, 1))
    scale = np.min([452, 116] / np.maximum(hi-lo, 0.001))
    top = [np.rint([276, 753] - (p - (hi+lo)/2) * scale).tolist() for p in xy]
    result = [(24, "录制 E* 俯视", "桌内 ↑   左侧 ←", top)]
    for x, column, title in ((548, 2, "录制 E* 高度"), (1072, 9, "录制夹爪开度")):
        values = np.stack([ep.states[:, j+column] * 1000 for j in ARM_OFFSETS])
        lower, upper = min(0., np.floor(values.min())), max(1., np.ceil(values.max()))
        u = np.linspace(x+23, x+481, len(ep.states))
        lines = [np.rint(np.column_stack((u, 812 - 115*(v-lower)/(upper-lower)))).tolist() for v in values]
        result.append((x, title, f"{lower:.0f}–{upper:.0f} mm    /    时间 →", lines))
    return result


def _timeline(ep: Episode, run: Simulation):
    # 只在下一个原始目标完成后切换录制画面。若中途停止，播完已执行的子步再续播原片。
    tick = 0
    for index, frames in enumerate(video_frames(ep)):
        if index + 1 < len(run.source_ticks):
            end = run.source_ticks[index + 1]
        elif index == len(run.source_ticks) - 1:
            end = len(run.frames)
        else:
            end = tick + 1
        while tick < end:
            yield tick, index, frames
            tick += 1


def write_video(
    path: Path, ep: Episode, run: Simulation, initial: dict, table: np.ndarray | None, hz: float,
) -> None:
    scene = Scene(initial, table, ep.origin_from_left_mm)
    plots = _recorded_plots(ep)
    table_label = "实测桌面位姿" if scene.table is not None else "未绘制桌面"
    if initial.get("table_pairing") == "unverified":
        table_label = "起手与标定配套未核实"
    steps = len(run.frames)-1
    total = len(ep.states)-1
    with av.open(str(path), mode="w", options={"movflags": "+faststart"}) as container:
        stream = container.add_stream("libx264", rate=Fraction(str(hz)).limit_denominator(1000))
        stream.width, stream.height, stream.pix_fmt = 1600, 900, "yuv420p"
        stream.options = {"crf": "18", "preset": "fast"}
        for tick, i, frames in _timeline(ep, run):
            image = Image.new("RGB", (1600, 900), "#E4EBEF")
            draw = ImageDraw.Draw(image)
            draw.rectangle((0, 0, 1600, 74), fill=INK)
            _text(draw, 28, 36, "AutoLife    /    录制轨迹回放", 28, "white", True)
            _text(draw, 540, 36, f"EP {ep.index:03d}    ·    原始 {ep.source}", 21, "#A9E9DF")
            _text(draw, 1570, 36, f"回放  {tick/hz:05.2f} s     录制帧 {i+1:03d} / {total+1}", 21, "white", right=True)
            draw.rounded_rectangle((24, 92, 828, 622), 12, fill="white")
            draw.rounded_rectangle((848, 92, 1576, 622), 12, fill="white")
            _text(draw, 44, 121, f"AutoLife 三维仿真   ·   {hz:g} Hz", 22, bold=True)
            stopped = run.stop_reason and tick >= steps
            status = "保护停止" if stopped else "仿真执行"
            _text(draw, 808, 121, f"{status}    {min(tick, steps)} / {steps} 拍", 20,
                  RED if stopped else HANDS[0][2], True, True)
            if tick <= steps:
                still = Image.fromarray(scene.render(run.frames[tick], 804, 392))
            image.paste(still, (24, 148))
            for j, (side, label, color) in enumerate(HANDS):
                gap = 10 * run.frames[min(tick, steps)][side]["gap_cm"]
                _text(draw, 44+196*j, 563, f"{label}爪    {gap:.1f} mm", 19, color, True)
            _text(draw, 808, 563, "保持停止时的姿态" if stopped else table_label, 17, MUTED, right=True)
            if stopped:
                reason = run.stop_reason.replace("Joint Whip E-Stop (left)", "左臂关节保护").replace(
                    "Joint Whip E-Stop (right)", "右臂关节保护")
                _text(draw, 44, 598, reason[:74], 17, RED)
            else:
                _text(draw, 44, 598, "统一起手  ·  双爪全开起步  ·  按原始动作顺序执行", 17, MUTED)
            _text(draw, 869, 121, f"Pika 录制画面   ·   {ep.fps:g} Hz", 22, bold=True)
            _text(draw, 1556, 121, f"录制时刻   {i/ep.fps:.2f} s", 18, MUTED, right=True)
            _thumbnail(image, frames, HEAD_CAM_KEY, 866, 149, 460)
            for j, key in enumerate((LEFT_WRIST_CAM_KEY, RIGHT_WRIST_CAM_KEY)):
                _thumbnail(image, frames, key, 1342, 149+190*j, 216)
                _text(draw, 1344, 326+190*j, HANDS[j][1]+"腕", 16, MUTED)
            _text(draw, 869, 518, "头摄", 16, MUTED)
            _text(draw, 869, 557, "桌面系 E*     /     X、Y、Z 与开度（mm）", 17, MUTED)
            for j, (offset, (_, label, color)) in enumerate(zip(ARM_OFFSETS, HANDS, strict=True)):
                numbers = ep.states[i, [offset, offset+1, offset+2, offset+9]] * 1000
                values = "    ".join(f"{v:.1f}" for v in numbers)
                _text(draw, 869+350*j, 594, f"{label}    {values}", 17, color, True)
            for plot in plots:
                _plot(draw, *plot, i)
            draw.rectangle((24, 846, 1576, 852), fill="#C2D0D7")
            draw.rectangle((24, 846, 24 + round(1552*i/total), 852), fill=HANDS[0][2])
            if run.stop_reason:
                mark = 24 + round(1552*(len(run.source_ticks)-1)/total)
                draw.line((mark, 841, mark, 857), RED, width=4)
            _text(draw, 26, 876, "下方为原始录制轨迹。保护停止后，录制画面和曲线继续播放，仿真不再运动。"
                  if run.stop_reason else "下方为原始录制轨迹。子步之间保留最近的录制画面，仿真不模拟物体接触。", 17, MUTED)
            for j, (_, label, color) in enumerate(HANDS):
                _text(draw, 1380+102*j, 877, "●  "+label+"手", 17, color, True)
            for packet in stream.encode(av.VideoFrame.from_image(image)):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
