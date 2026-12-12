#!/usr/bin/env python3
# /// script
# requires-python = ">=3.10"
# dependencies = ["matplotlib"]
# ///
"""Draw the README speedup chart from `python_compare.py` results.

Takes the raw JSON results of a float32 and an int8 run, both with
`--threads 1,all`, and writes `assets/images/speedup.png`. Model load is the
median over every process launch of a run, across both thread settings.

Usage (from the repository root):

    uv run scripts/python_compare.py --no-python-multiprocessing --out f32.json
    uv run scripts/python_compare.py --no-python-multiprocessing --quantize int8 --out int8.json
    uv run scripts/speedup_chart.py f32.json int8.json
"""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

import matplotlib.pyplot as plt

REPO = Path(__file__).resolve().parent.parent
SURFACE, INK, MUTED, RULE = "#f2efe7", "#1f2420", "#76756d", "#cbc6b4"
GREEN, LIGHT_GREEN = "#237a5a", "#9cc3ad"
SANS, MONO = "Avenir Next", "JetBrains Mono"
GROUPS = ["Single thread", "All cores", "Model load"]


def fmt_rate(x: float) -> str:
    return f"{x / 1e6:.2f}M/s" if x >= 1e6 else f"{x / 1e3:.0f}K/s"


def speedups(path: Path) -> tuple[dict, list[float], list[str]]:
    data = json.loads(path.read_text())
    results = data["results"]
    values, notes = [], []
    for threads in ("1", "all"):
        rate = results[threads]["median_texts_per_second"]
        values.append(rate["rust"] / rate["python"])
        notes.append(f"{fmt_rate(rate['rust'])} vs {fmt_rate(rate['python'])}")
    load = {side: statistics.median(results["1"][side]["load"] + results["all"][side]["load"]) for side in ("rust", "python")}
    values.append(load["python"] / load["rust"])
    notes.append(f"{load['rust'] * 1e3:.0f} ms vs {load['python'] * 1e3:.0f} ms")
    return data["meta"], values, notes


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("float32", type=Path, help="python_compare.py results without --quantize")
    p.add_argument("int8", type=Path, help="python_compare.py results with --quantize int8")
    p.add_argument("--hardware", default="Apple M3 Pro")
    p.add_argument("--out", type=Path, default=REPO / "assets" / "images" / "speedup.png")
    a = p.parse_args()

    series = [("float32", GREEN, *speedups(a.float32)), ("int8", LIGHT_GREEN, *speedups(a.int8))]
    meta = series[0][2]

    plt.rcParams.update({"font.family": [SANS, "Helvetica", "DejaVu Sans"], "font.size": 12})
    fig, ax = plt.subplots(figsize=(10, 5.8), dpi=200)
    fig.patch.set_facecolor(SURFACE)
    ax.set_facecolor(SURFACE)
    height, gap = 0.36, 0.06
    for i, (name, color, _, values, notes) in enumerate(series):
        for g, (value, note) in enumerate(zip(values, notes)):
            y = g + (i - 0.5) * (height + gap)
            ax.barh(y, value, height=height, color=color)
            label = ax.annotate(
                f"{value:.1f}×", (value, y), xytext=(8, 0), textcoords="offset points",
                va="center", fontsize=13, fontfamily=MONO, fontweight="bold", color=GREEN if i == 0 else INK,
            )
            ax.annotate(
                f"{name}  {note}", (1, 0.5), xycoords=label, xytext=(10, 0), textcoords="offset points",
                va="center", fontsize=10.5, color=MUTED,
            )
    ax.set_yticks(range(len(GROUPS)), GROUPS, fontsize=14, fontfamily=MONO, color=INK)
    ax.invert_yaxis()
    top = max(v for *_, values, _ in series for v in values)
    ax.set_xlim(0, top * 1.55)
    ax.set_xticks([])
    ax.tick_params(axis="y", length=0, pad=12)
    for side in ("top", "right", "bottom", "left"):
        ax.spines[side].set_visible(False)

    model = meta["model"].split("/")[-1]
    corpus = Path(meta["corpus"]).stem
    words = corpus.removeprefix("wiki-en-")
    size = f" ({int(words) / 1e6:g}M words)" if words.isdigit() else ""
    fig.text(0.05, 0.86, "model2vec-rs speedup over Python model2vec", fontsize=24, fontweight="bold", color=INK)
    fig.text(
        0.05,
        0.80,
        f"{model}, {meta['texts']:,} Wikipedia paragraphs{size}, {a.hardware}. Higher is better.",
        fontsize=12,
        color=MUTED,
    )
    fig.add_artist(plt.Line2D([0.05, 0.95], [0.75, 0.75], color=RULE, linewidth=1.5))
    fig.subplots_adjust(left=0.2, right=0.95, top=0.71, bottom=0.04)
    fig.savefig(a.out, facecolor=SURFACE)
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
