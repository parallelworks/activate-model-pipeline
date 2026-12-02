#!/usr/bin/env python3
"""Build the figures in this directory.

  python3 docs/figures/build.py

Each *.dot file is rendered to an SVG of the same name with Graphviz (the dot command). Each entry
of charts.json is drawn as an SVG bar chart by this script. The SVG files are committed, so a
reader of the documentation needs neither tool. The script uses the standard library only.

Chart colors are fixed here. The three series colors were checked for separation under simulated
color vision deficiency; the third is below 3:1 contrast on the surface, so every bar carries its
value and each chart has its table in the page that shows it.
"""
import json
import shutil
import subprocess
import sys
from html import escape
from pathlib import Path

HERE = Path(__file__).resolve().parent

SURFACE, INK, INK2, MUTED, GRID, BASE = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
SERIES = ["#2a78d6", "#eb6834", "#1baf7a"]
FONT = "system-ui, -apple-system, 'Segoe UI', Helvetica, Arial, sans-serif"
WIDTH, LEFT, RIGHT = 760, 250, 130


def text(x, y, s, size=12, fill=INK, anchor="start", weight="400"):
    return (f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" fill="{fill}" text-anchor="{anchor}" '
            f'font-weight="{weight}">{escape(s)}</text>')


def bar(x, y, w, h, fill, tip):
    """A bar that is square at the baseline and rounded at the data end."""
    r = min(4.0, w / 2, h / 2)
    d = f"M{x:.1f},{y:.1f} h{w - r:.1f} a{r},{r} 0 0 1 {r},{r} v{h - 2 * r:.1f} a{r},{r} 0 0 1 -{r},{r} h-{w - r:.1f} z"
    return f'<path d="{d}" fill="{fill}"><title>{escape(tip)}</title></path>'


def frame(spec, height, body):
    head = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {WIDTH} {height}" width="{WIDTH}" height="{height}" '
        f'font-family="{FONT}" role="img" aria-label="{escape(spec["title"])}">',
        f'<rect width="{WIDTH}" height="{height}" fill="{SURFACE}"/>',
        text(20, 28, spec["title"], 14, INK, weight="600"),
        text(20, 46, spec["subtitle"], 12, INK2),
    ]
    foot = [text(20, height - 12, "Source: " + spec["source"], 10, MUTED), "</svg>"]
    return "\n".join(head + body + foot) + "\n"


def axis(ticks, top, bottom, scale, suffix=""):
    out = []
    for t in ticks:
        x = LEFT + t * scale
        out.append(f'<line x1="{x:.1f}" y1="{top}" x2="{x:.1f}" y2="{bottom}" stroke="{BASE if t == 0 else GRID}" stroke-width="1"/>')
        out.append(text(x, bottom + 16, f"{t}{suffix}", 11, MUTED, "middle"))
    return out


def bars(spec):
    rows, pitch, h, top = spec["rows"], 30, 14, 66
    bottom = top + pitch * len(rows)
    scale = (WIDTH - LEFT - RIGHT) / spec["ticks"][-1]
    body = axis(spec["ticks"], top, bottom, scale)
    for i, row in enumerate(rows):
        y = top + i * pitch + (pitch - h) / 2
        w = max(row["value"] * scale, 1.0)
        body.append(text(LEFT - 10, y + h - 3, row["label"], 12, INK, "end"))
        body.append(bar(LEFT, y, w, h, SERIES[0], f'{row["label"]}: {row["tip"]}'))
        body.append(text(LEFT + w + 8, y + h - 3, row["tip"], 11, INK2))
    return frame(spec, bottom + 46, body)


def groups(spec):
    names, h, gap, pad, top = spec["series"], 10, 2, 22, 92
    block = len(names) * h + (len(names) - 1) * gap
    bottom = top + len(spec["groups"]) * (block + pad)
    scale = (WIDTH - LEFT - RIGHT) / spec["ticks"][-1]
    body, x = [], 20
    for i, name in enumerate(names):
        body.append(f'<rect x="{x}" y="60" width="10" height="10" rx="2" fill="{SERIES[i]}"/>')
        body.append(text(x + 16, 69, name, 12, INK2))
        x += 16 + 7 * len(name) + 22
    body += axis(spec["ticks"], top - 6, bottom - pad + 6, scale, spec.get("suffix", "%"))
    for g, group in enumerate(spec["groups"]):
        y0 = top + g * (block + pad)
        body.append(text(LEFT - 10, y0 + 13, group["label"], 12, INK, "end"))
        if group.get("note"):
            body.append(text(LEFT - 10, y0 + 28, group["note"], 10, MUTED, "end"))
        # A group gives counts out of a total, drawn as shares, or values on the axis with a label each.
        shares = "counts" in group
        for i, value in enumerate(group["counts"] if shares else group["values"]):
            y = y0 + i * (h + gap)
            w = (100.0 * value / group["of"] if shares else value) * scale
            label = f'{value}/{group["of"]}' if shares else group["tips"][i]
            if w >= 1:
                body.append(bar(LEFT, y, w, h, SERIES[i], f'{group["label"]}, {names[i]}: {label}'))
            body.append(text(LEFT + max(w, 0) + 8, y + h - 1, label, 10, INK2))
    return frame(spec, bottom + 26, body)


def main():
    dot = shutil.which("dot")
    for src in sorted(HERE.glob("*.dot")):
        if not dot:
            sys.exit("the dot command (Graphviz) is needed to render " + src.name)
        subprocess.run([dot, "-Tsvg", str(src), "-o", str(src.with_suffix(".svg"))], check=True)
        print("wrote", src.with_suffix(".svg").name)
    charts = json.loads((HERE / "charts.json").read_text())
    for name, spec in charts.items():
        (HERE / f"{name}.svg").write_text({"bars": bars, "groups": groups}[spec["kind"]](spec))
        print("wrote", f"{name}.svg")


if __name__ == "__main__":
    main()
