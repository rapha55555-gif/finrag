"""Draw the benchmark chart for the README, in a light and a dark version.

Usage: uv run python scripts/plot_benchmark.py
       (results/benchmark/*/summary.json -> docs/benchmark.svg, docs/benchmark-dark.svg)

Plain SVG, no plotting library: two panels on separate axes (quality in %, latency in
seconds), never one dual-axis plot. Every bar carries its value, so the chart reads
without a tooltip; the README table under it holds the same numbers.
"""

from __future__ import annotations

import argparse
import json
import math
from html import escape
from pathlib import Path

THEMES = {
    "light": {
        "surface": "#ffffff",
        "border": "rgba(11,11,11,0.10)",
        "ink": "#191919",
        "ink2": "#666666",
        "grid": "#e7e7e7",
        "axis": "#c2c2c2",
        "series": ["#257de0", "#f47230"],
    },
    "dark": {
        "surface": "#191919",
        "border": "rgba(255,255,255,0.10)",
        "ink": "#efefef",
        "ink2": "#9c9c9c",
        "grid": "#303030",
        "axis": "#474747",
        "series": ["#338ced", "#e76624"],
    },
}
NAMES = {  # model id -> legend label
    "gpt-oss:20b": "gpt-oss 20B (OpenAI, open weights)",
    "mistral-small3.2": "Mistral Small 3.2 24B (Mistral AI, open weights)",
}
QUALITY = [  # summary key, row label, direction
    ("accuracy", "Accuracy", "higher is better"),
    ("citation_accuracy", "Citation accuracy", "higher is better"),
    ("hallucination_rate", "Hallucination rate", "lower is better"),
    ("false_abstention_rate", "False abstention", "lower is better"),
]
FONT = 'system-ui, -apple-system, "Segoe UI", Helvetica, Arial, sans-serif'
BAR, BAR_GAP, ROW_GAP = 14, 4, 26  # bar thickness, gap between a row's bars, between rows


def bar(x0: float, y: float, length: float, color: str) -> str:
    """Horizontal bar from the baseline: square at x0, 4px rounded data end."""
    if length <= 0:
        return ""
    r = min(4.0, length, BAR / 2)
    x1 = x0 + length
    return (
        f'<path d="M{x0:.1f},{y:.1f} H{x1 - r:.1f} A{r},{r} 0 0 1 {x1:.1f},{y + r:.1f} '
        f'V{y + BAR - r:.1f} A{r},{r} 0 0 1 {x1 - r:.1f},{y + BAR:.1f} H{x0:.1f} Z" '
        f'fill="{color}"/>'
    )


def text(x, y, s, size=12, color="#191919", weight=400, anchor="start") -> str:
    return (
        f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" font-weight="{weight}" '
        f'fill="{color}" text-anchor="{anchor}">{escape(s)}</text>'
    )


def panel(x, y, width, title, rows, series, ticks, fmt, theme) -> tuple[list[str], float]:
    """Rows of grouped horizontal bars on one shared x axis. Returns SVG parts and height."""
    t = theme
    label_w = 172
    plot_x, plot_w = x + label_w, width - label_w - 56  # room for the value at the tip
    top = y + 26
    group_h = len(series) * BAR + (len(series) - 1) * BAR_GAP
    height = 26 + len(rows) * group_h + (len(rows) - 1) * ROW_GAP + 34
    bottom = top + len(rows) * group_h + (len(rows) - 1) * ROW_GAP
    scale = plot_w / ticks[-1]
    parts = [text(x, y + 12, title, 13, t["ink"], 600)]
    for tick in ticks:  # hairline grid and tick labels
        gx = plot_x + tick * scale
        color = t["axis"] if tick == 0 else t["grid"]
        parts.append(
            f'<line x1="{gx:.1f}" y1="{top - 6}" x2="{gx:.1f}" y2="{bottom + 6}" '
            f'stroke="{color}" stroke-width="1"/>'
        )
        parts.append(text(gx, bottom + 22, fmt(tick, axis=True), 11, t["ink2"], anchor="middle"))
    for i, (label, note, values) in enumerate(rows):
        gy = top + i * (group_h + ROW_GAP)
        parts.append(text(x, gy + group_h / 2 - 2, label, 12, t["ink"], 500))
        parts.append(text(x, gy + group_h / 2 + 13, note, 11, t["ink2"]))
        for j, value in enumerate(values):
            by = gy + j * (BAR + BAR_GAP)
            length = value * scale
            parts.append(bar(plot_x, by, length, series[j]))
            parts.append(text(plot_x + length + 6, by + BAR - 3, fmt(value), 11, t["ink"]))
    return parts, height


def nice_ticks(value: float) -> list[float]:
    """Round axis ticks, at most five, the last one above the largest value."""
    for step in (1, 2, 5, 10, 20, 50, 100, 200, 500):
        if value / step <= 4:
            return [step * i for i in range(max(1, math.ceil(value / step)) + 1)]
    raise ValueError(f"value too large for this axis: {value}")


def pct(value: float, axis: bool = False) -> str:
    return f"{value:.0%}"


def secs(value: float, axis: bool = False) -> str:
    return f"{value:.0f} s" if axis else f"{value:.1f} s"


def draw(summaries: list[dict], questions: int, traps: int, theme_name: str) -> str:
    t = THEMES[theme_name]
    series = t["series"][: len(summaries)]
    width = 880
    title = "finrag: two open models on real annual reports"
    parts: list[str] = [
        f"<title>{escape(title)}</title>",
        text(28, 40, title, 18, t["ink"], 600),
        text(
            28,
            62,
            f"{questions} hand-checked questions on five CAC 40 annual reports, "
            f"{traps} of them traps whose answer is not in the report.",
            12,
            t["ink2"],
        ),
        text(
            28,
            80,
            "Hybrid search (keywords + bge-m3 embeddings) with neighbouring excerpts. "
            "Run locally with Ollama on an Apple M4 Pro, at no cost.",
            12,
            t["ink2"],
        ),
    ]
    lx = 28  # legend: swatch + name, before any reading of the bars
    for color, summary in zip(series, summaries, strict=True):
        name = NAMES.get(summary["models"][0], summary["models"][0])
        parts.append(f'<rect x="{lx}" y="100" width="12" height="12" rx="3" fill="{color}"/>')
        parts.append(text(lx + 18, 110.5, name, 12, t["ink"]))
        lx += 18 + 6.2 * len(name) + 28  # rough text width at 12px

    # Two panels stacked on separate axes: a share in % and a time in seconds never share one.
    panel_w = width - 2 * 28
    rows = [(label, note, [s[key] or 0.0 for s in summaries]) for key, label, note in QUALITY]
    ticks = [0, 0.25, 0.5, 0.75, 1]
    quality, h1 = panel(28, 136, panel_w, "Answer quality", rows, series, ticks, pct, t)
    latencies = [s["median_latency_s"] for s in summaries]
    lat_rows = [("Median time per answer", "lower is better", latencies)]
    y2 = 136 + h1 + 20
    lat_ticks = nice_ticks(max(latencies))
    latency, h2 = panel(28, y2, panel_w, "Speed", lat_rows, series, lat_ticks, secs, t)
    parts += quality + latency
    height = y2 + h2 + 12
    body = "\n  ".join(p for p in parts if p)
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height:.0f}" '
        f'viewBox="0 0 {width} {height:.0f}" font-family=\'{FONT}\' role="img">\n'
        f'  <rect x="0.5" y="0.5" width="{width - 1}" height="{height - 1:.0f}" rx="12" '
        f'fill="{t["surface"]}" stroke="{t["border"]}"/>\n  {body}\n</svg>\n'
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", type=Path, default=Path("results/benchmark"))
    parser.add_argument("--out", type=Path, default=Path("docs/benchmark.svg"))
    args = parser.parse_args()

    paths = sorted(args.benchmark.glob("*/summary.json"))
    if not paths:
        raise SystemExit(f"No summary.json under {args.benchmark}: run `finrag compare` first")
    summaries = [json.loads(p.read_text(encoding="utf-8")) for p in paths]
    order = list(NAMES)  # fixed order, so a model keeps its color from run to run
    summaries.sort(key=lambda s: order.index(s["models"][0]) if s["models"][0] in order else 99)
    if len(summaries) > len(THEMES["light"]["series"]):
        raise SystemExit("This chart is drawn for at most two models")
    questions = summaries[0]["questions"]
    if any(s["questions"] != questions for s in summaries):
        raise SystemExit("The models were not run on the same questions: rerun `finrag compare`")
    results = paths[0].with_name("results.jsonl").read_text(encoding="utf-8").splitlines()
    traps = sum(json.loads(line)["unanswerable"] for line in results if line.strip())

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(draw(summaries, questions, traps, "light"), encoding="utf-8")
    dark = args.out.with_name(f"{args.out.stem}-dark{args.out.suffix}")
    dark.write_text(draw(summaries, questions, traps, "dark"), encoding="utf-8")
    print(f"Wrote {args.out} and {dark}")


if __name__ == "__main__":
    main()
