"""Draw a dimensioned cup profile from JSON with python dimensions.py cup.json dimensions.png."""

import argparse
import json
import math
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


FONT_DIR = Path("/usr/share/fonts/opentype/noto")
INK = "#16334B"
MUTED = "#526F82"
GUIDE = "#96AFBF"
RULE = "#DCE7ED"
TEAL = "#007B73"
ORANGE = "#C65009"
CENTER = 1120
ROW_GAP = 134


@dataclass(frozen=True)
class Section:
    """A horizontal section with its diameter and height above the base in mm."""

    name: str
    diameter: float
    height: float

    target: str = ""


def _mm(record: dict, key: str, location: str, allow_zero: bool = False) -> float:
    value = record.get(key)
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError(f"{location}.{key} must be a finite number in mm")
    if value < 0 or (value == 0 and not allow_zero):
        raise ValueError(f"Invalid dimension {location}.{key} = {value} mm")
    return value


def _sections(path: Path) -> list[Section]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not isinstance(data.get("marks"), list):
        raise ValueError("Expected a cup object with a marks array")
    height = _mm(data, "height_mm", "cup")
    base = Section("杯底", _mm(data, "bottom_diameter_mm", "cup"), 0)
    rim = Section("杯口", _mm(data, "top_diameter_mm", "cup"), height)
    marks = []
    for index, mark in enumerate(data["marks"]):
        location = f"marks[{index}]"
        if not isinstance(mark, dict) or not isinstance(mark.get("id"), (str, int)):
            raise ValueError(f"{location} requires a string or integer id")
        name = str(mark["id"]).strip()
        if not name:
            raise ValueError(f"{location}.id must not be empty")
        level = _mm(mark, "height_mm", location, allow_zero=True)
        if level > height:
            raise ValueError(f"{location}.height_mm exceeds cup height {height} mm")
        target = next((item["name"].split("（")[0].removeprefix("倒")
                       for item in data["targets"].values() if item["mark_id"] == mark["id"]), "")
        marks.append(Section(f"第 {name} 条", _mm(mark, "diameter_mm", location), level, target))
    return [base, *sorted(marks, key=lambda section: section.height), rim]


@lru_cache(maxsize=32)
def _font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    weight = "Bold" if bold else "Regular"
    return ImageFont.truetype(str(FONT_DIR / f"NotoSansCJK-{weight}.ttc"), size, index=2)


def _number(value: float) -> str:
    return format(value, ".12g")


def _dimension(draw: ImageDraw.ImageDraw, radius: int, level: int, section: Section,
               direction: int) -> None:
    left = CENTER - radius
    right = CENTER + radius
    baseline = level + direction * 100
    for edge, inward in ((left, 1), (right, -1)):
        draw.line((edge, level + direction * 16, edge, baseline + direction * 20), GUIDE, 3)
        tip = edge + inward * min(32, radius)
        draw.polygon([(edge, baseline), (tip, baseline - 10), (tip, baseline + 10)], MUTED)
    draw.line((left, baseline, right, baseline), MUTED, 4)
    label = f"{section.name}直径  {_number(section.diameter)}"
    draw.text((CENTER, baseline + direction * 62), label, INK, _font(48, True), anchor="mm")


def _height_dimension(draw: ImageDraw.ImageDraw, top: int, bottom: int,
                      radii: list[int], height: float) -> None:
    axis = 215
    for level, radius, inward in ((top, radii[-1], 1), (bottom, radii[0], -1)):
        draw.line((axis - 20, level, CENTER - radius - 16, level), GUIDE, 3)
        tip = level + inward * 32
        draw.polygon([(axis, level), (axis - 10, tip), (axis + 10, tip)], MUTED)
    middle = (top + bottom) // 2
    draw.line((axis, top, axis, middle - 86), MUTED, 4)
    draw.line((axis, middle + 86, axis, bottom), MUTED, 4)
    draw.text((axis, middle - 36), "总高", MUTED, _font(40), anchor="mm")
    draw.text((axis, middle + 28), _number(height), INK, _font(54, True), anchor="mm")


def _label_rows(levels: list[int], upper: int, lower: int) -> list[int]:
    rows = []
    limit = lower
    for level in levels:
        rows.append(min(level, limit))
        limit = rows[-1] - ROW_GAP
    limit = upper
    for index in reversed(range(len(rows))):
        rows[index] = max(rows[index], limit)
        limit = rows[index] + ROW_GAP
    return rows


def _label(section: Section) -> str:
    if not section.target:
        return section.name
    return f"{section.name}   ·   {section.target}目标"


def _annotation(draw: ImageDraw.ImageDraw, section: Section, edge: int, level: int,
                row: int, color: str) -> None:
    highlighted = bool(section.target)
    if highlighted:
        fill = "#FFF0E3" if color == ORANGE else "#E0F5F1"
        draw.rounded_rectangle((2110, row - 57, 3110, row + 57), 20, fill)
    else:
        draw.line((2110, row + 60, 3110, row + 60), RULE, 2)
    leader = color if highlighted else GUIDE
    draw.line([(edge, level), (1900, level), (2050, row), (2110, row)],
              leader, 5 if highlighted else 3)
    draw.ellipse((edge - 10, level - 10, edge + 10, level + 10), leader)
    label = _label(section)
    font = _font(42, highlighted)
    width = draw.textlength(label, font=font)
    if width > 450:
        font = _font(max(1, int(42 * 450 / width)), highlighted)
    draw.text((2140, row), label, color, font, anchor="lm")
    for column, value in ((2810, section.diameter), (3070, section.height)):
        draw.text((column, row), _number(value), color, _font(46, True), anchor="rm")


def render(source: Path, output: Path) -> None:
    """Write a Chinese PNG drawing with equal horizontal and vertical scales.

    Args:
        source: UTF-8 JSON containing cup dimensions and marks in millimeters.
        output: Destination PNG path.

    Raises:
        ValueError: A dimension or mark is invalid.
        OSError: The input, fonts or output cannot be accessed.
    """
    sections = _sections(source)
    height = sections[-1].height
    span = max(1740, (len(sections) - 1) * ROW_GAP)
    scale = min(span / height, 1420 / max(section.diameter for section in sections))
    upper = 540
    lower = upper + span
    bottom = round(upper + (span + height * scale) / 2)
    levels = [bottom - round(section.height * scale) for section in sections]
    radii = [round(section.diameter * scale / 2) for section in sections]
    left = [(CENTER - radius, level) for radius, level in zip(radii, levels)]
    right = [(CENTER + radius, level) for radius, level in zip(radii, levels)]
    rows = _label_rows(levels, upper, lower)

    canvas = Image.new("RGB", (3200, lower + 300), "white")
    draw = ImageDraw.Draw(canvas)
    draw.rectangle((100, 88, 114, 178), TEAL)
    draw.text((155, 126), "杯体剖面与目标液位", INK, _font(82, True), anchor="lm")
    draw.text((3100, 138), "尺寸单位  mm", MUTED, _font(46), anchor="rm")
    draw.line((100, 246, 3100, 246), INK, 5)
    draw.text((2140, 374), "截面", MUTED, _font(40, True), anchor="lm")
    draw.text((2810, 374), "直径", MUTED, _font(40, True), anchor="rm")
    draw.text((3070, 374), "离底高度", MUTED, _font(40, True), anchor="rm")
    draw.line((2110, 448, 3110, 448), GUIDE, 3)

    draw.polygon(left + right[::-1], "#F2F7FA")
    for level in range(levels[-1] - 38, bottom + 38, 54):
        draw.line((CENTER, level, CENTER, level + 28), GUIDE, 3)
        draw.line((CENTER, level + 38, CENTER, level + 42), GUIDE, 3)
    for index, section in enumerate(sections):
        if section.target:
            color = ORANGE if section.target == "橙汁" else TEAL
            draw.line([left[index], right[index]], color, 10)
            edge, level = left[index]
            draw.polygon([(edge, level), (edge - 32, level - 17), (edge - 32, level + 17)], color)
        elif index in (0, len(sections) - 1):
            color = INK
            draw.line([left[index], right[index]], INK, 8)
        else:
            color = MUTED
            draw.line([left[index], right[index]], GUIDE, 3)
        _annotation(draw, section, right[index][0], levels[index], rows[index], color)
    for wall in (left, right):
        draw.line(wall, INK, 9, joint="curve")
    _dimension(draw, radii[-1], levels[-1], sections[-1], -1)
    _dimension(draw, radii[0], bottom, sections[0], 1)
    _height_dimension(draw, levels[-1], bottom, radii, height)
    image = canvas.resize((canvas.width // 2, canvas.height // 2), Image.Resampling.LANCZOS)
    image.save(output, format="PNG")


def main() -> None:
    """Parse the input JSON and output PNG paths and render the drawing."""
    parser = argparse.ArgumentParser(description="绘制杯体截面尺寸与目标液位")
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    try:
        render(args.source, args.output)
    except (ValueError, OSError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
