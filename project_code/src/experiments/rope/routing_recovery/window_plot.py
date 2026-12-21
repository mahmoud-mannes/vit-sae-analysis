"""Visualize the two-axis factorial experiment. Run next to window_scores.csv."""

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

INK = "#162C40"
MUTED = "#4E6171"
LINE = "#DAE2E9"
ON = "#006C72"
OFF = "#B04C22"
ORDER = ("mgr", "mr", "mg", "m", "gr", "r", "g", "off")
MODELS = (("base", "ViT-B"), ("small", "ViT-S"))


def draw():
    with Path("window_scores.csv").open(encoding="utf-8", newline="") as f:
        data = {
            (r["model"], r["condition"]): float(r["miou"]) for r in csv.DictReader(f)
        }
    with Path("onset_scores.csv").open(encoding="utf-8", newline="") as f:
        floor = {
            r["model"]: float(r["miou"]) for r in csv.DictReader(f) if r["arm"] == "off"
        }
    fig = plt.figure(figsize=(13.6, 7.6), facecolor="white")

    def label(x, y, title, size=12, color=INK, weight="normal", ha="left"):
        fig.text(x, y, title, ha=ha, va="center", size=size, color=color, weight=weight)

    label(
        0.034,
        0.941,
        "Which parts of attention need RoPE for segmentation to recover?",
        20,
        weight="bold",
    )
    label(
        0.034,
        0.883,
        "Both axes, every head in blocks 6–8. RoPE stays off in blocks 0–5 and on in 9–11.",
        13,
        MUTED,
    )
    label(0.034, 0.793, "Where RoPE is active", 14, weight="bold")
    for x, title in zip(
        (0.11, 0.242, 0.362), ("Patch choice", "Patch → CLS", "CLS query"), strict=True
    ):
        label(x, 0.741, title, 11, MUTED, ha="center")
    for j, (name, title) in enumerate(MODELS):
        left = 0.446 + j * 0.278
        label(left, 0.793, title, 14, weight="bold")
        label(left, 0.741, "mIoU   ·   frozen head", 11, MUTED)
        ax = fig.add_axes([left, 0.208, 0.238, 0.49])
        ax.set_ylim(7.5, -0.5)
        ax.set_xlim(57, 100)
        ax.set_xticks([60, 70, 80, 90, 100])
        ax.set_yticks([])
        ax.tick_params(axis="x", length=0, pad=8, labelsize=10, colors=MUTED)
        ax.grid(axis="x", color=LINE, lw=0.7)
        ax.spines[:].set_visible(False)
        ax.axvline(floor[name], color=MUTED, lw=1.4, ls=(0, (3, 3)))
        for i, arm in enumerate(ORDER):
            value = data[name, arm]
            color = ON if "m" in arm else OFF
            ax.scatter(value, i, s=60, color=color, zorder=4)
            ax.text(
                value + (1.4 if "m" in arm else -1.4),
                i,
                f"{value:.2f}",
                ha="left" if "m" in arm else "right",
                va="center",
                fontsize=11,
                color=color,
                weight="bold",
            )
    for i, arm in enumerate(ORDER):
        y = 0.698 - (i + 0.5) * 0.49 / 8
        for x, key in zip((0.11, 0.242, 0.362), "mgr", strict=True):
            active = key in arm
            label(
                x,
                y,
                "On" if active else "Off",
                12,
                (ON if active else OFF) if key == "m" else INK,
                "bold" if key == "m" else "normal",
                "center",
            )
    for y in (0.701, 0.453, 0.205):
        fig.add_artist(
            Line2D(
                [0.034, 0.969], [y, y], transform=fig.transFigure, lw=0.9, color=LINE
            )
        )
    label(
        0.034,
        0.112,
        "Dashed lines show RoPE off in all 12 blocks. The last row switches it back on at block 9.",
        11,
        MUTED,
    )
    label(
        0.034,
        0.066,
        "Patch choice controls the relative weights among patch keys. Switching off RoPE leaves attention to and from CLS available.",
        10.5,
        MUTED,
    )
    fig.savefig("window.png", dpi=155)
    plt.close(fig)


if __name__ == "__main__":
    draw()
