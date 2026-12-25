"""Render paired geometric and optical crossing decisions on raw wrist frames."""

import subprocess
from collections.abc import Iterator
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from geometry import Camera

if TYPE_CHECKING:
    from mark_replay import Profile


@lru_cache(maxsize=32)
def _font(size: int, bold: bool) -> ImageFont.FreeTypeFont:
    weight = "Bold" if bold else "Regular"
    return ImageFont.truetype(f"/usr/share/fonts/opentype/noto/NotoSansCJK-{weight}.ttc", size, index=2)


def _text(draw: ImageDraw.ImageDraw, position: tuple, label: str, size: int,
          color: str = "#ffffff", bold: bool = False, anchor: str = "lm") -> None:
    draw.text(position, label, fill=color, font=_font(size, bold), anchor=anchor)


def _panel(image: np.ndarray, camera: Camera, cup: "Profile", pose: np.ndarray,
           row: dict, summary: dict, optical: bool) -> Image.Image:
    reached = row["reached" if optical else "geometry_reached"]
    method = "ink" if optical else "geometry"
    trigger = summary["confirmed"][method]
    delta = row["gap_px"] if optical else row["height_mm"] - row["target_mm"]
    known = np.isfinite(delta)
    background = "#096048" if reached else "#9F2536" if known else "#475568"
    accent = (121, 251, 74) if reached else (56, 52, 255)
    block = Image.new("RGB", (688, 776), background)
    draw = ImageDraw.Draw(block)
    title = "实拍黑线  /  近壁比较" if optical else "几何刻度  /  分段杯型"
    _text(draw, (24, 38), title, 25, bold=True)
    status = "已确认到线" if reached else "未确认到线" if known else "暂缺读数"
    _text(draw, (664, 38), status, 28, bold=True, anchor="rm")
    view = cv2.resize(image, (640, 640), interpolation=cv2.INTER_CUBIC)
    scale = 640 / 512
    if row["valid"] and np.isfinite(row["height_mm"]):
        liquid = np.rint(cup.ring(camera, pose, row["height_mm"]) * scale).astype(np.int32)
        overlay = view.copy()
        cv2.fillPoly(overlay, [liquid], accent, cv2.LINE_AA)
        cv2.addWeighted(overlay, .31, view, .69, 0, view)
        cv2.polylines(view, [liquid], True, accent, 3, cv2.LINE_AA)
    gold = (45, 223, 255)
    if optical:
        if np.isfinite(row["constant"]):
            left, right, _ = summary["search"]
            columns = np.arange(left, right)
            heights = np.polyval([row["quadratic"], row["linear"], row["constant"]], columns)
            stroke = np.rint(np.column_stack((columns, heights)) * scale).astype(np.int32)
            cv2.polylines(view, [stroke], False, (23, 26, 30), 5, cv2.LINE_AA)
            cv2.polylines(view, [stroke], False, gold, 2, cv2.LINE_AA)
    elif row["valid"]:
        target = np.rint(cup.ring(camera, pose, row["target_mm"]) * scale).astype(np.int32)
        for start in range(0, 160, 8):
            cv2.polylines(view, [target[start:start + 5]], False, (30, 30, 30), 4, cv2.LINE_AA)
            cv2.polylines(view, [target[start:start + 5]], False, gold, 2, cv2.LINE_AA)
    if row["valid"]:
        point = tuple(round(row[key] * scale) for key in ("point_x", "point_y"))
        cv2.circle(view, point, 7, (26, 29, 40), -1, cv2.LINE_AA)
        cv2.circle(view, point, 5, (255, 255, 255), -1, cv2.LINE_AA)
    block.paste(Image.fromarray(cv2.cvtColor(view, cv2.COLOR_BGR2RGB)), (24, 74))
    if known:
        metric = f"液面相对实线  {delta:+.1f} px" if optical else f"液高  {row['height_mm']:.1f} mm   /   差值  {delta:+.1f} mm"
    else:
        metric = "无有效液面读数"
    _text(draw, (24, 744), metric, 21)
    note = f"确认帧  {trigger}" if reached else "连续确认中" if delta >= 0 else "尚未确认"
    _text(draw, (664, 744), note, 20, anchor="rm")
    return block


def render(destination: Path, frames: Iterator[np.ndarray], camera: Camera, cup: "Profile",
           rows: list[dict], poses: list[dict], summary: dict) -> None:
    """Encode one 30 fps comparison and a final frame with latched event states."""
    args = ["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-s", "1440x960",
            "-pix_fmt", "rgb24", "-r", "30", "-i", "-", "-c:v", "libx264", "-threads", "3",
            "-pix_fmt", "yuv420p", "-crf", "17", "-movflags", "+faststart",
            str(destination.with_suffix(".mp4"))]
    canvas = Image.new("RGB", (1440, 960), "#101D2B")
    draw = ImageDraw.Draw(canvas)
    _text(draw, (24, 47), f"{summary['task']}    {cup.name}", 34, bold=True)
    _text(draw, (528, 47), f"自下第 {cup.target} 条   ·   离底 {cup.heights[cup.target]:.3f} mm   ·   直径 {2 * cup.radii[cup.target]:.3f} mm",
          23, "#FFD45D", True)
    _text(draw, (24, 901), "黄色：目标刻度     白点：液面前缘     彩色环：液面投影     正值表示高于目标", 22)
    _text(draw, (24, 938), f"连续 {summary['confirmation_frames']} 帧达到后保持绿色，表示曾到线；灰色为缺点。两侧独立判定，不代表实际加入量。", 20, "#BDCADA")
    with subprocess.Popen(args, stdin=subprocess.PIPE) as encoder:
        for frame, row, candidate in zip(frames, rows, poses, strict=True):
            pose = np.array([float(candidate[key]) for key in ("bottom_x", "bottom_y", "bottom_z", "axis_x", "axis_z")])
            draw.rectangle((1190, 12, 1438, 78), "#101D2B")
            _text(draw, (1414, 47), f"原帧  {row['frame']:04d}", 24, anchor="rm")
            for optical, offset in ((False, 24), (True, 728)):
                canvas.paste(_panel(frame, camera, cup, pose, row, summary, optical), (offset, 88))
            encoder.stdin.write(canvas.tobytes())
        encoder.stdin.close()
    if encoder.returncode:
        raise RuntimeError("Encoding failed")
    canvas.save(destination.with_suffix(".jpg"), quality=95)
