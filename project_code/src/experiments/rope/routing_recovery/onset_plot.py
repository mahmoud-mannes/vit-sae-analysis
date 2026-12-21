"""Draw the switch-point sweep and a worked example. Run inside the results folder."""

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

from onset_design import SWEEP

INK = "#162C40"
MUTED = "#516575"
LINE = "#D8E1E7"
MODELS = (("base", "ViT-B", "#006C72", "o"), ("small", "ViT-S", "#B04C22", "s"))


def draw(folder):
    with (folder / "onset_scores.csv").open(encoding="utf-8", newline="") as stream:
        data = {(r["model"], r["arm"]): r for r in csv.DictReader(stream)}
    with (folder / "onset_subsets.csv").open(encoding="utf-8", newline="") as stream:
        bounds = {
            (r["model"], r["arm"]): [float(r["low"]), float(r["high"])]
            for r in csv.DictReader(stream)
            if r["subset"] == "all" and r["readout"] == "miou"
        }

    fig = plt.figure(figsize=(13.5, 7.5), facecolor="white")

    def label(x, y, text, color=INK, size=12, weight="normal", align="left"):
        fig.text(
            x, y, text, color=color, fontsize=size, weight=weight, ha=align, va="center"
        )

    def divider(y):
        fig.add_artist(Line2D([0.032, 0.968], [y, y], color=LINE, linewidth=1))

    label(0.032, 0.944, "What changes when RoPE comes back?", size=22, weight="bold")
    label(
        0.032,
        0.89,
        "Each point changes the first block with RoPE. Every later block keeps it on.",
        MUTED,
        12,
    )
    handles = [
        Line2D([], [], color=c, lw=2.5, marker=m, ms=7, label=n)
        for _, n, c, m in MODELS
    ]
    fig.legend(
        handles=handles,
        loc="upper right",
        bbox_to_anchor=(0.976, 0.977),
        ncols=2,
        frameon=False,
        fontsize=12,
        labelcolor=INK,
    )
    xs = np.arange(len(SWEEP))
    ticks = ["All", *map(str, range(1, 11)), "Off"]
    titles = [
        ("miou", "Pet segmentation", "mIoU  ·  3,669 test images"),
        ("ssdc", "Spatial similarity", "SSDC  ·  1,024 shuffled images"),
    ]
    for col, (measure, title, sub) in enumerate(titles):
        start = 0.070 + col * 0.499
        label(start, 0.809, title, size=15, weight="bold")
        label(start, 0.769, sub, MUTED, 11)
        ax = fig.add_axes((start, 0.382, 0.391, 0.353))
        ax.axvspan(4.58, 6.42, color="#ECF1F5", zorder=-3)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color=LINE, lw=0.8)
        for key, _, color, marker in MODELS:
            y = np.array([float(data[key, k][measure]) for k in SWEEP])
            if measure == "miou":
                lo, hi = np.array([bounds[key, k] for k in SWEEP]).T
                ax.fill_between(xs, lo, hi, color=color, alpha=0.14, linewidth=0)
            ax.plot(
                xs, y, marker=marker, ms=6.8, mec="white", mew=0.85, lw=2.4, color=color
            )
        if measure == "miou":
            low = min(bounds[m, k][0] for m, *_ in MODELS for k in SWEEP)
            ax.set_ylim(np.floor((low - 1) / 5) * 5, 100)
        else:
            ax.set_ylim(-0.05, 0.85)
            ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8])
        ax.set_xlim(-0.45, 11.45)
        ax.set_xticks(xs, ticks)
        ax.tick_params(length=0, pad=6, labelsize=10.5, colors=MUTED)
        for spine in ax.spines.values():
            spine.set_visible(False)
        for idx in (5, 6):
            ax.get_xticklabels()[idx].set_fontweight("bold")
            ax.get_xticklabels()[idx].set_color(INK)
        for i, (model, name, color, _) in enumerate(MODELS):
            y = 0.217 - 0.05 * i
            label(start, y, name, color, 11.5, "bold")
            for j, (arm, caption) in enumerate(
                [
                    ("normal", "All on"),
                    ("from_5", "From 5"),
                    ("from_6", "From 6"),
                    ("off", "All off"),
                ]
            ):
                x = start + 0.110 + j * 0.085
                if i == 0:
                    label(x, 0.27, caption, MUTED, 10.5, "bold", "center")
                v = float(data[model, arm][measure])
                label(
                    x,
                    y,
                    format(v, ".2f" if measure == "miou" else ".3f"),
                    INK,
                    11.5,
                    "normal",
                    "center",
                )
    divider(0.247)
    divider(0.125)
    label(
        0.032,
        0.080,
        "Blocks are numbered 0–11. The patch readout comes just before block 11. The gray band marks starts 5 and 6.",
        MUTED,
        10.5,
    )
    label(
        0.032,
        0.041,
        "One frozen binary head per model. Shading around mIoU shows 95% image bootstrap intervals. All inputs are 224 × 224.",
        MUTED,
        10.5,
    )
    fig.savefig(folder / "onset.png", dpi=170, facecolor="white")
    plt.close(fig)


def worked_example(folder):
    """Illustrative probabilities only. Every row sums to 100 percent."""
    fig = plt.figure(figsize=(14.2, 8.2), facecolor="white")
    ax = fig.add_axes((0, 0, 1, 1), xlim=(0, 1760), ylim=(1030, 0))
    ax.set_axis_off()

    def label(x, y, words, size=14, bold=False, color=INK, align="left"):
        ax.text(
            x,
            y,
            words,
            ha=align,
            va="center",
            color=color,
            fontsize=size,
            fontweight="bold" if bold else "normal",
        )

    colors = ("#AE4F24", "#006C72", "#455991")
    label(66, 67, "What does a patch read from CLS?", 26, True)
    label(
        68,
        139,
        "One patch is the query. Its attention adds up to 100% across CLS and the patches it reads.",
        15,
        color=MUTED,
    )
    label(
        68,
        197,
        "Illustrative weights for two patch keys. The actual model has 196 patch keys.",
        13,
        color=MUTED,
    )
    for y in (248, 590, 889):
        ax.hlines(y, 68, 1692, color=LINE, linewidth=1)
    label(68, 296, "Calculation", 13, True)
    for x, name, color in zip((522, 752, 1016), ("CLS", "Patch A", "Patch B"), colors):
        ax.add_patch(Rectangle((x, 285), 22, 22, color=color))
        label(x + 38, 295, name, 13, True)
    label(1577, 296, "A / B split", 13, True, align="center")
    rows = [
        (385, "Row RoPE on", "Usual attention", 0.20, 0.60),
        (509, "Row RoPE off", "Column RoPE stays on", 0.05, 0.30),
        (678, "Restore patch choice", "Keep the smaller CLS share", 0.05, 0.60),
        (802, "Restore CLS weight", "Keep the changed patch split", 0.20, 0.30),
    ]
    for y, title, sub, cls, a in rows:
        label(68, y - 19, title, 15, True)
        label(68, y + 24, sub, 12, color=MUTED)
        x = 521
        for p, color in zip([cls, (1 - cls) * a, (1 - cls) * (1 - a)], colors):
            width = p * 907
            ax.add_patch(
                Rectangle((x, y - 38), width, 76, facecolor=color, edgecolor="white")
            )
            label(
                x + width / 2,
                y,
                f"{100 * p:g}%",
                10 if p < 0.1 else 14,
                True,
                "white",
                "center",
            )
            x += width
        assert abs(x - 1428) < 1e-8
        label(1577, y, f"{100 * a:.0f} / {100 * (1 - a):.0f}", 15, True, align="center")
    label(
        68,
        943,
        "The edit changes what the patch reads. CLS keeps its own attention row at this step.",
        15,
        True,
    )
    label(
        68,
        990,
        "Both calculations use the same incoming tokens and the same value vectors.",
        13,
        color=MUTED,
    )
    fig.savefig(folder / "attention_example.png", dpi=145, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    draw(Path.cwd())
    worked_example(Path.cwd())
