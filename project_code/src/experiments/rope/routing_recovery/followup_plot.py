"""Regenerate the final holdout figure from gate_effects.csv with Matplotlib."""

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.lines import Line2D

INK = "#162C40"
MUTED = "#4C6172"
MIX = "#006D73"
GATE = "#B54C1D"
ROWS = [
    ("m", "Patch mixing (M)", MIX, "o"),
    ("cz", "CLS weight (C + Z)", GATE, "o"),
    ("fixed", "Fixed offset in M", MIX, "D"),
    ("frame", "Grid profile in Z", GATE, "D"),
]
COLS = [
    ("miou", "Pet mIoU", "768 images  ·  points", (-1.5, 9), (0, 4, 8)),
    ("top1", "ImageNet top-1", "5,000 images  ·  pp", (-2, 15), (0, 6, 12)),
    ("row", "Row accuracy", "1,024 shuffled  ·  pp", (-1.5, 11), (0, 5, 10)),
    ("ssdc", "SSDC", "1,024 shuffled  ·  ρ", (-0.035, 0.15), (0, 0.06, 0.12)),
]


def draw(folder):
    with (folder / "gate_effects.csv").open(encoding="utf-8", newline="") as f:
        data = {(r["model"], r["metric"], r["contrast"]): r for r in csv.DictReader(f)}
    fig = plt.figure(figsize=(14.8, 7.35), facecolor="white")
    fig.text(
        0.025,
        0.925,
        "Task recovery and row decoding favor different edits",
        color=INK,
        size=22,
        weight="bold",
    )
    fig.text(
        0.026,
        0.87,
        "Change from the row-disabled baseline in six RB-7 heads"
        "    /    Naver ViTs at 224 px    /    RoPE withheld in blocks 0–5",
        color=MUTED,
        size=12,
    )
    top, bottom = 0.736, 0.188
    for y in (0.82, (top + bottom) / 2, 0.095):
        fig.add_artist(Line2D([0.025, 0.975], [y, y], color="#BBCCD5", linewidth=1))
    for j, (key, title, sub, limits, ticks) in enumerate(COLS):
        start, width = 0.232 + j * 0.19, 0.131
        ax = fig.add_axes([start, bottom, width, top - bottom])
        ax.set_xlim(limits)
        ax.set_ylim(-0.6, 8.6)
        ax.set_yticks([])
        ax.set_xticks(ticks)
        ax.tick_params(axis="x", length=0, pad=6, labelsize=10, colors=MUTED)
        ax.spines[:].set_visible(False)
        for x in ticks:
            ax.axvline(x, color="#99AFBC" if x == 0 else "#E3EBEF", lw=1, zorder=0)
        fig.text(start, 0.777, title, fontsize=13, color=INK, weight="bold")
        fig.text(start, 0.745, sub, fontsize=10, color=MUTED)
        for group, (model, label) in enumerate([("small", "ViT-S"), ("base", "ViT-B")]):
            for i, (arm, name, color, marker) in enumerate(ROWS):
                y = 8 - i - 5 * group
                row = data[(model, key, arm + "_minus_none")]
                value = float(row["estimate"])
                if row["low"]:
                    lo, hi = float(row["low"]), float(row["high"])
                    assert limits[0] <= lo <= hi <= limits[1], (key, model, arm, lo, hi)
                    ax.hlines(y, lo, hi, color=color, lw=2.3, zorder=2)
                    ax.vlines((lo, hi), y - 0.08, y + 0.08, color=color, lw=1.25)
                assert limits[0] < value < limits[1]
                ax.hlines(y, 0, value, color=color, alpha=0.24, lw=1.5)
                ax.plot(value, y, marker=marker, color=color, ms=7 if i < 2 else 6)
                s = format(value, "+.3f" if key == "ssdc" else "+.2f")
                ax.text(
                    1.355,
                    y,
                    s.replace("-", "−"),
                    transform=ax.get_yaxis_transform(),
                    color=color,
                    size=11,
                    va="center",
                    ha="right",
                    weight="bold",
                )
                if j == 0:
                    ax.text(
                        -0.96,
                        y,
                        name,
                        transform=ax.get_yaxis_transform(),
                        color=color,
                        size=12,
                        va="center",
                    )
                    if i == 0:
                        ax.text(
                            -1.58,
                            y,
                            label,
                            transform=ax.get_yaxis_transform(),
                            color=INK,
                            weight="bold",
                            va="center",
                            size=13,
                        )
    fig.text(
        0.025,
        0.050,
        "Whiskers show paired 95% image bootstrap intervals. SSDC is a single aggregate. "
        "The probe averages three fits. Classification uses the ImageNet repack.",
        color=MUTED,
        fontsize=10.5,
    )
    fig.savefig(folder / "four_metrics.png", dpi=175, facecolor="white")
    plt.close(fig)


def profiles(folder):
    with (folder / "bias_terms.csv").open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    heads = list(dict.fromkeys((r["model"], r["block"], r["head"]) for r in rows))
    assert len(heads) == 12
    fig = plt.figure(figsize=(13.4, 6.6), facecolor="white")
    fig.text(
        0.035,
        0.918,
        "A relative offset produces a row signal on a finite grid",
        color=INK,
        size=21,
        weight="bold",
    )
    fig.text(
        0.036,
        0.86,
        "Each head uses the same offset table for every image. "
        "The set of available offsets changes with the query row.",
        color=MUTED,
        size=12,
    )
    cmap = LinearSegmentedColormap.from_list("bias", ["#0F5184", "#F6F7F5", "#B44317"])
    panels = [
        (
            "offset",
            0.151,
            0.48,
            "Bias added to patch logits",
            "Query row − key row",
            [-8.5, 0, 4],
            [-8, -4, 0, 2, 4],
        ),
        (
            "frame",
            0.687,
            0.273,
            "Centered log normalizer",
            "Query row",
            [-2.5, 0, 1],
            [-2, -1, 0, 0.5, 1],
        ),
    ]
    for key, start, width, title, xlabel, limits, marks in panels:
        ax = fig.add_axes([start, 0.265, width, 0.488])
        data = np.array([float(r["logit"]) for r in rows if r["term"] == key]).reshape(
            12, -1
        )
        norm = TwoSlopeNorm(vmin=limits[0], vcenter=0, vmax=limits[2])
        view = ax.imshow(
            data, aspect="auto", cmap=cmap, norm=norm, interpolation="nearest"
        )
        ax.axhline(5.5, color="white", lw=4)
        ax.set_yticks([])
        if key == "offset":
            ax.set_yticks(range(12), [f"b{b}h{h}" for _, b, h in heads])
            for row, name in [(0, "ViT-S"), (6, "ViT-B")]:
                ax.text(
                    -0.24,
                    row,
                    name,
                    transform=ax.get_yaxis_transform(),
                    weight="bold",
                    color=INK,
                    size=12,
                    va="center",
                )
            ax.set_xticks(
                [0, 4, 8, 12, 13, 14, 18, 22, 26], [-13, -9, -5, -1, 0, 1, 5, 9, 13]
            )
        else:
            ax.set_xticks(range(14))
        ax.tick_params(axis="both", length=0, pad=7, labelsize=10, colors=MUTED)
        ax.set_title(title, loc="left", size=14, color=INK, pad=12, weight="bold")
        ax.spines[:].set_visible(False)
        ax.set_xlabel(xlabel, color=INK, size=11, labelpad=7)
        cax = fig.add_axes([start, 0.121, width, 0.018])
        bar = fig.colorbar(view, cax=cax, orientation="horizontal", ticks=marks)
        bar.outline.set_visible(False)
        cax.tick_params(labelsize=10, colors=MUTED, length=0)
    fig.text(
        0.036,
        0.029,
        "Head indices start at zero. Color scales are in logit units and differ between panels. "
        "The right panel sums exponentiated biases over key rows, takes the log and centers each head.",
        color=MUTED,
        fontsize=9.5,
    )
    fig.savefig(folder / "bias_profiles.png", dpi=165, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    draw(Path("."))
    profiles(Path("."))
