# SPDX-License-Identifier: GPL-3.0-only
# MathText normalization and layout adapted from CVHub520/X-AnyLabeling.
# See ../../UPSTREAM-LICENSE in the source plugin directory.
"""Render the PPOCR MathText preview protocol, without importing a Qt binding.

Behavior baseline: X-AnyLabeling 52017c623014d5c8f23bce90761d9f1df9a8a9e1,
anylabeling/views/labeling/ppocr/editors.py. Input is JSON on stdin; output is
a transparent PNG on stdout. Formula input is parsed by MathText, never eval.
"""

from io import BytesIO
import json
import re
import sys


def normalized(source):
    source = source.strip()
    for left, right in (("$$", "$$"), (r"\[", r"\]"), (r"\(", r"\)"), ("$",
                                                                       "$")):
        if source.startswith(left) and source.endswith(right):
            return source[len(left):-len(right)].strip()
    return source


def group(source, start, left, right):
    if start >= len(source) or source[start] != left:
        return None
    depth, cursor = 0, start
    while cursor < len(source):
        char = source[cursor]
        if char == "\\" and cursor + 1 < len(source):
            cursor += 2
            continue
        if char == left:
            depth += 1
        elif char == right:
            depth -= 1
            if depth == 0:
                return source[start + 1:cursor], cursor + 1
        cursor += 1
    return None


def sanitized(source):
    arrows = ((r"\xrightarrow", r"\rightarrow"),
              (r"\xleftarrow", r"\leftarrow"), (r"\xlongequal", "="))
    parts, index = [], 0
    while index < len(source):
        arrow = next(((name, value)
                      for name, value in arrows
                      if source.startswith(name, index)), None)
        cursor = index + len(arrow[0]) if arrow else index
        while cursor < len(source) and source[cursor].isspace():
            cursor += 1
        below = ""
        if arrow and cursor < len(source) and source[cursor] == "[":
            value = group(source, cursor, "[", "]")
            if value:
                below, cursor = value
                while cursor < len(source) and source[cursor].isspace():
                    cursor += 1
            else:
                arrow = None
        above = group(source, cursor, "{", "}") if arrow else None
        if above:
            text, cursor = above
            value = arrow[1]
            if text.strip():
                value = rf"\overset{{{text.strip()}}}{{{value}}}"
            if below.strip():
                value = rf"\underset{{{below.strip()}}}{{{value}}}"
            parts.append(value)
            index = cursor
        else:
            parts.append(source[index])
            index += 1
    source = "".join(parts)
    source = re.sub(r"\\(?:big|Big|bigg|Bigg)(?:l|r|m)?", "", source)
    source = re.sub(r"\\(?:left|right)(?![A-Za-z])\s*\.", "", source)
    source = re.sub(r"\\(?:left|right)(?![A-Za-z])\s*", "", source)
    return re.sub(r"\\(?:display)?limits", "", source)


def line_specs(source):
    environment = re.fullmatch(
        r"\\begin\{(?P<env>aligned\*?|align\*?|gathered\*?|gather\*?)\}"
        r"(?P<body>.*)\\end\{(?P=env)\}", source, re.DOTALL)
    if not environment:
        environment = re.fullmatch(
            r"\\begin\{(?P<env>array\*?)\}(?:\{[^{}]*\})?"
            r"(?P<body>.*)\\end\{(?P=env)\}", source, re.DOTALL)
    if environment:
        result = []
        for number, line in enumerate(
                re.split(r"\\\\\s*", environment["body"].strip()), 1):
            if environment["env"].startswith("array"):
                line = re.sub(
                    r"\\(?:hline|toprule|midrule|bottomrule|cline\{[^{}]*\})",
                    "", line)
            line = re.sub(r"\s*&\s*", "", line).strip()
            if line:
                result.append((number, line, 0))
        return result
    result, blanks = [], 0
    for number, line in enumerate(source.splitlines(), 1):
        line = normalized(line)
        if line:
            result.append((number, line, blanks))
            blanks = 0
        else:
            blanks += 1
    return result


def render(source, color):
    from matplotlib import font_manager, rcParams
    from matplotlib.font_manager import FontProperties
    from matplotlib.ft2font import FT2Font
    from matplotlib.mathtext import math_to_image
    from PIL import Image, ImageChops, ImageColor

    source = normalized(source)
    specs = line_specs(source)
    if not specs:
        raise ValueError("Enter LaTeX source to preview.")
    foreground = ImageColor.getrgb(color)

    def single(expression):
        rcParams["mathtext.fontset"] = "stix"
        rcParams["mathtext.default"] = "it"
        rcParams["font.family"] = "serif"
        chars = {
            ord(char) for char in expression if "\u3400" <= char <= "\u9fff"
        }
        for candidate in ("Microsoft YaHei", "SimHei", "SimSun",
                          "Noto Sans CJK SC", "Noto Sans CJK JP",
                          "Arial Unicode MS"):
            selected = False
            for entry in font_manager.fontManager.ttflist if chars else ():
                if entry.name != candidate:
                    continue
                try:
                    selected = chars.issubset(
                        FT2Font(entry.fname).get_charmap())
                except Exception:
                    continue
                if selected:
                    break
            if selected:
                rcParams["mathtext.fontset"] = "custom"
                rcParams["mathtext.fallback"] = "stix"
                rcParams["mathtext.rm"] = candidate
                rcParams["mathtext.sf"] = candidate
                rcParams["font.family"] = candidate
                rcParams["font.sans-serif"] = [candidate, "DejaVu Sans"]
                break
        output = BytesIO()
        math_to_image(f"${sanitized(normalized(expression))}$",
                      output,
                      prop=FontProperties(size=12),
                      dpi=110,
                      format="png",
                      color=color)
        image = Image.open(BytesIO(output.getvalue())).convert("RGBA")
        background = image.getpixel((0, 0))[:3]
        bbox = ImageChops.difference(image.convert("RGB"),
                                     Image.new("RGB", image.size,
                                               background)).getbbox()
        if bbox is None:
            return image
        image = image.crop(
            (max(0, bbox[0] - 8), max(0, bbox[1] - 8),
             min(image.width, bbox[2] + 8), min(image.height, bbox[3] + 8)))
        pixels = image.load()
        for y in range(image.height):
            for x in range(image.width):
                red, green, blue, alpha = pixels[x, y]
                rgb = (red, green, blue)
                if rgb == background:
                    pixels[x, y] = (*rgb, 0)
                elif alpha:
                    coverage = [
                        (bg - value) / (bg - fg)
                        for value, bg, fg in zip(rgb, background, foreground)
                        if bg != fg
                    ]
                    if coverage:
                        pixels[x, y] = (*foreground,
                                        int(
                                            round(
                                                max(0, min(1, max(coverage))) *
                                                alpha)))
        return image

    if len(specs) > 1 and r"\begin{" not in source:
        try:
            return single(source)
        except ValueError:
            pass
    if len(specs) == 1 and specs[0][2] == 0:
        return single(specs[0][1])
    rendered = []
    for index, (number, text, blank_before) in enumerate(specs):
        try:
            image = single(text)
        except Exception as exc:
            raise ValueError(f"Line {number}: {exc}") from exc
        rendered.append((image, 16 + blank_before * 12 if index else 0))
    image = Image.new("RGBA",
                      (max(item.width for item, _ in rendered),
                       sum(item.height + gap for item, gap in rendered)))
    offset = 0
    for item, gap in rendered:
        offset += gap
        image.paste(item, (0, offset))
        offset += item.height
    return image


if __name__ == "__main__":
    try:
        payload = json.load(sys.stdin)
        image = render(payload["source"], payload["color"])
        image.save(sys.stdout.buffer, format="PNG")
    except Exception as exc:
        sys.stderr.write(str(exc))
        sys.exit(3 if isinstance(exc, ImportError) else 2)
