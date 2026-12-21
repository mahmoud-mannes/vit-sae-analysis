"""Plot the held-out virtual-reference check from frame_conflict.csv."""

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

DARK = "#162C40"
MUTED = "#455E73"
TEAL = "#006E71"
RUST = "#B04420"
LIGHT = "#D6E2E7"
TERMS = ("aligned", "key", "query", "opposed")


def draw():
    with Path("frame_conflict.csv").open(encoding="utf8") as f:
        obs = {
            (r["model"], r["readout"], r["term"]): [
                float(r[k]) for k in ("estimate", "low", "high")
            ]
            for r in csv.DictReader(f)
            if r["fit"] == "frozen"
            and r["metric"] == "movement_pct"
            and r["axis"] == "both"
        }
    fig = plt.figure(figsize=(13.5, 7.4), facecolor="white")

    def text(x, y, s, size=12, color=DARK, bold=False):
        fig.text(
            x,
            y,
            s,
            fontsize=size,
            va="center",
            color=color,
            weight="bold" if bold else "normal",
        )

    text(
        0.032,
        0.942,
        "Which direction does the model think the image moved?",
        21,
        bold=True,
    )
    text(
        0.032,
        0.874,
        "One thumbnail moves across the grid. A shift in the CLS reference suggests the opposite movement.",
        13,
        MUTED,
    )
    text(
        0.032,
        0.793,
        "Predicted displacement as a percentage of the true move",
        12,
        bold=True,
    )
    for x, col, label in ((0.64, TEAL, "Mean of patches"), (0.84, RUST, "CLS token")):
        fig.add_artist(
            Line2D(
                [x, x + 0.018],
                [0.793, 0.793],
                transform=fig.transFigure,
                color=col,
                lw=3,
            )
        )
        text(x + 0.027, 0.793, label, 11, col, True)
    y0, ht = 0.236, 0.43
    text(0.032, 0.712, "Shift applied to", 13, bold=True)
    for i, label in enumerate(
        (
            "Neither direction",
            "Patch reading CLS",
            "CLS reading patches",
            "Both directions",
        )
    ):
        text(0.032, y0 + ht * (1 - (i + 0.5) / 4), label, 12, DARK, i in (0, 3))
    for j, (model, display) in enumerate((("base", "ViT-B"), ("small", "ViT-S"))):
        left = 0.265 + 0.36 * j
        text(left, 0.712, display, 14, bold=True)
        ax = fig.add_axes([left, y0, 0.323, ht])
        ax.set_xlim(-21, 24)
        ax.set_ylim(3.5, -0.5)
        ax.set_yticks([])
        ax.set_xticks([-20, -10, 0, 10, 20])
        ax.spines[:].set_visible(False)
        ax.grid(axis="x", color=LIGHT, lw=0.7)
        ax.tick_params(axis="x", labelsize=10, length=0, pad=6, colors=MUTED)
        ax.axvline(0, color=MUTED, lw=1.1)
        for i, key in enumerate(TERMS):
            for head, col, offset, marker in (
                ("mean", TEAL, -0.145, "o"),
                ("cls", RUST, 0.145, "s"),
            ):
                v, lo, hi = obs[model, head, key]
                ax.errorbar(
                    v,
                    i + offset,
                    xerr=[[v - lo], [hi - v]],
                    fmt=marker,
                    color=col,
                    lw=1.6,
                    ms=6,
                    capsize=3,
                )
                ax.text(
                    (hi + 1.0 if v >= 0 else lo - 1.0),
                    i + offset,
                    f"{v:+.1f}",
                    va="center",
                    ha="left" if v >= 0 else "right",
                    fontsize=11,
                    color=col,
                    weight="bold",
                )
    for y in (0.67, 0.56, 0.451, 0.344, 0.231):
        fig.add_artist(
            Line2D(
                [0.032, 0.961], [y, y], transform=fig.transFigure, color=LIGHT, lw=0.8
            )
        )
    text(
        0.032,
        0.13,
        "Positive follows the image. Negative follows the conflicting CLS reference. Zero means no predicted movement on average.",
        11,
        DARK,
        True,
    )
    text(
        0.032,
        0.076,
        "384 held-out sources per model, averaged across both axes. Frozen linear readouts. Whiskers show paired 95% bootstrap intervals.",
        10.5,
        MUTED,
    )
    fig.savefig("frame.png", dpi=155)
    plt.close(fig)


if __name__ == "__main__":
    draw()
