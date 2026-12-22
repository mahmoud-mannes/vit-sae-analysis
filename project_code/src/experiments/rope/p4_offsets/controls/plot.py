"""Render a paired comparison of the two original Pets readouts and SSDC."""

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ARMS = (
    ("none", "No offsets"),
    ("scrambled", "Scrambled distances"),
    ("flipped", "Signs reversed"),
    ("symmetric", "Symmetric offsets"),
    ("both", "Both signed tables"),
    ("window", "Ordinary recovery"),
)
DARK = "#172f43"
MUTED = "#4a6378"
COLORS = ("#006e70", "#ae461b")


def plot(folder):
    with (folder / "scores.csv").open() as f:
        scores = {(r["model"], r["arm"]): r for r in csv.DictReader(f)}
    fig = plt.figure(figsize=(14, 7.5), facecolor="white")

    def label(x, y, s, size=12, bold=False, color=DARK):
        fig.text(
            x,
            y,
            s,
            ha="left",
            va="center",
            color=color,
            fontsize=size,
            weight="bold" if bold else "normal",
        )

    label(
        0.035, 0.937, "What changes when patches choose neighbors by offset?", 21, True
    )
    label(
        0.035,
        0.866,
        "RoPE is off in blocks 0–5. Only patch choice changes in 6–8. The two prefix interactions keep RoPE.",
        13,
        False,
        MUTED,
    )
    label(0.035, 0.798, "●  ViT-B", 12, True, COLORS[0])
    label(0.14, 0.798, "■  ViT-S", 12, True, COLORS[1])
    y0, height = 0.202, 0.495
    for j, (key, title, left, lim, ticks, digits) in enumerate(
        (
            ("pet_miou", "Pet mIoU", 0.26, (47, 105), [50, 60, 70, 80, 90, 100], 2),
            ("ssdc_image", "SSDC", 0.519, (0.15, 0.94), [0.2, 0.4, 0.6, 0.8], 3),
            ("row", "Row accuracy (%)", 0.77, (9.5, 15.1), [10, 11, 12, 13, 14], 2),
        )
    ):
        label(left, 0.741, title, 14, True)
        ax = fig.add_axes([left, y0, 0.207, height])
        ax.set_xlim(*lim)
        ax.set_ylim(5.5, -0.5)
        ax.set_xticks(ticks)
        ax.set_yticks([])
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, colors=MUTED, labelsize=10, pad=6)
        ax.grid(axis="x", color="#dbe3e9", lw=0.8)
        ax.axhspan(3.52, 4.48, color="#eaf5f3", zorder=-2)
        for i, (arm, name) in enumerate(ARMS):
            if j == 0:
                label(
                    0.035,
                    y0 + height * (1 - (i + 0.5) / 6),
                    name,
                    12,
                    arm in ("both", "window"),
                )
            if i:
                ax.axhline(i - 0.5, color="#ebeff2", lw=0.8)
            for idx, model in enumerate(("naver", "small")):
                val = float(scores[model, arm][key])
                pos = i + (-0.18 if idx == 0 else 0.18)
                ax.plot(val, pos, marker="os"[idx], ms=6, color=COLORS[idx])
                ax.annotate(
                    f"{val:.{digits}f}",
                    (val, pos),
                    xytext=(7, 0),
                    textcoords="offset points",
                    va="center",
                    ha="left",
                    fontsize=10.5,
                    color=COLORS[idx],
                    weight="bold",
                )
    label(
        0.035,
        0.108,
        "3,669 unshuffled Pets images for segmentation. 1,000 independently shuffled images for SSDC and frozen row accuracy.",
        11,
        False,
        MUTED,
    )
    label(
        0.035,
        0.054,
        "Each model uses the same intact-trained readouts across all conditions. Row chance is 7.14%.",
        11,
        False,
        MUTED,
    )
    fig.savefig(folder / "controls.png", dpi=155)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    plot(parser.parse_args().folder)
