"""Plot the signed-offset controls from the replayed classification tables."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROWS = (
    ("baseline", "Intact model"),
    ("floor", "RoPE off everywhere"),
    ("window", "Ordinary recovery"),
    ("none", "No offsets"),
    ("row", "Row only"),
    ("col", "Column only"),
    ("scrambled", "Scrambled distances"),
    ("flipped", "Signs reversed"),
    ("symmetric", "Symmetric offsets"),
    ("both", "Both signed axes"),
)
MODELS = (("naver", "Naver ViT-B"), ("small", "Naver ViT-S"), ("reg1_gap", "Reg1-gap"))
INK = "#192f44"
MUTED = "#4a6479"
TEAL = "#006961"
RUST = "#a2431a"


def plot(folder):
    with (folder / "top1.csv").open() as f:
        scores = {
            (r["model"], r["arm"]): float(r["top1_pct"]) for r in csv.DictReader(f)
        }
    decision = json.loads((folder / "verdict.json").read_text())["models"]
    fig = plt.figure(figsize=(14, 8.7), facecolor="white")

    def label(x, y, s, size=12, color=INK, bold=False):
        fig.text(
            x,
            y,
            s,
            fontsize=size,
            color=color,
            weight="bold" if bold else "normal",
            va="center",
        )

    label(
        0.035,
        0.942,
        "How much ImageNet accuracy do fixed patch offsets restore?",
        21,
        bold=True,
    )
    label(
        0.035,
        0.888,
        "Top-1 accuracy on 5,000 validation images at 224 px. Recovery turns RoPE back on at block 6.",
        13,
        MUTED,
    )
    bottom, height = 0.243, 0.507
    for j, (name, title) in enumerate(MODELS):
        left = 0.247 + j * 0.248
        label(left, 0.81, title, 14, bold=True)
        ax = fig.add_axes([left, bottom, 0.222, height])
        ax.set_ylim(9.5, -0.5)
        ax.set_xlim(0, 106)
        ax.set_xticks(
            [0, 20, 40, 60, 80, 100], labels=["0", "20", "40", "60", "80", "100%"]
        )
        ax.set_yticks([])
        ax.tick_params(axis="x", length=0, pad=7, colors=MUTED, labelsize=10)
        ax.spines[:].set_visible(False)
        ax.grid(axis="x", lw=0.7, color="#dfe7ed")
        ax.axhspan(8.5, 9.5, color="#e4f5f1", zorder=-1)
        ax.axhline(2.5, color="#a2b5c4", lw=1)
        for i, (arm, display) in enumerate(ROWS):
            if j == 0:
                label(
                    0.035,
                    bottom + height * (1 - (i + 0.5) / len(ROWS)),
                    display,
                    12,
                    TEAL if arm == "both" else INK,
                    arm in ("both", "window"),
                )
            val = scores[name, arm]
            color = (
                TEAL
                if arm == "both"
                else RUST
                if arm in ("flipped", "scrambled")
                else INK
                if arm == "window"
                else MUTED
            )
            ax.plot(
                [0, val],
                [i, i],
                lw=3.8,
                solid_capstyle="round",
                color=color,
                alpha=0.32,
            )
            ax.plot(val, i, marker="o", color=color, ms=6)
            ax.annotate(
                f"{val:.2f}",
                (val, i),
                xytext=(7, 0),
                textcoords="offset points",
                va="center",
                color=color,
                weight="bold",
                fontsize=11,
            )
        fraction = decision[name]["fraction"]
        label(
            left,
            0.151,
            "Undefined" if fraction is None else f"{fraction:.1%}",
            17,
            TEAL,
            True,
        )
    label(0.035, 0.151, "Loss recovered", 13, TEAL, True)
    label(
        0.035,
        0.09,
        "The edits change patch choice in blocks 6–8. Attention to and from the prefix token follows the original rule.",
        11,
        MUTED,
    )
    label(
        0.035,
        0.048,
        "Loss recovered is the gain from both signed axes divided by the gap between ordinary recovery and no offsets.",
        11,
        MUTED,
    )
    fig.savefig(folder / "top1.png", dpi=155)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    plot(parser.parse_args().folder)
