"""Render the intact-model comparison using the replayed CSV only."""
import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def render(folder):
    with (folder / "scores.csv").open(encoding="utf8") as f:
        scores = {(int(r["size"]), int(r["head"]), r["axis"], r["scaling"]): float(r["tracking"])
                  for r in csv.DictReader(f) if r["state"] == "intact" and r["readout"] == "pooled"}
    ink, muted, teal, ochre = "#142F48", "#4F6377", "#006F6A", "#AA4414"
    fig, axs = plt.subplots(1, 2, figsize=(11.4, 4.95))
    fig.subplots_adjust(left=.145, right=.957, bottom=.23, top=.69, wspace=.22)
    fig.text(.034, .909, "How RoPE scaling changes tracking at 448 px", fontsize=17,
             fontweight="bold", color=ink)
    fig.text(.034, .829, "Naver ViT-B   /   same 1,000 images and features for both heads   /   100% follows the full move",
             color=muted, fontsize=10.7)
    for ax, a, title in zip(axs, "yx", ("Vertical movement", "Horizontal movement")):
        modes = ("native", "row", "col", "both")
        y = np.arange(3, -1, -1)
        ax.set_title(title, loc="left", color=ink, pad=12, weight="bold", fontsize=12)
        ax.set(ylim=(-.48, 3.48), xlim=(-2, 106), xticks=range(0, 101, 20))
        ax.set_yticks(y, ["Native", "Rows halved", "Columns halved", "Both halved"]
                      if a == "y" else [""]*4)
        ax.tick_params(axis="both", colors=ink, length=0, labelsize=10, pad=5)
        ax.spines[:].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis="x", color="#E1E8EC", lw=.8)
        base = scores[224, 224, a, "native"]
        ax.axvline(base, color=muted, ls=(0, (3, 3)), lw=1.1, label="224 px reference")
        for h, color, marker, dy in [(224, teal, "o", .117), (448, ochre, "s", -.117)]:
            vals = [scores[448, h, a, mode] for mode in modes]
            ax.hlines(y + dy, 0, vals, lw=2.8, color=color, alpha=.25)
            ax.scatter(vals, y + dy, marker=marker, color=color, s=37, label=f"Frozen {h} head")
            for x, yy in zip(vals, y+dy):
                ax.text(x+2.4, yy, f"{x:.1f}", va="center", color=color, fontsize=9.5, weight="bold")
        ax.set_xlabel("Displacement tracked (%)", color=muted, fontsize=10, labelpad=6)
    handles, labels = axs[0].get_legend_handles_labels()
    fig.legend([handles[i] for i in (1, 2, 0)], [labels[i] for i in (1, 2, 0)],
               loc="lower center", bbox_to_anchor=(.5, .016), ncol=3, frameon=False, labelcolor=ink)
    fig.savefig(folder / "tracking.png", dpi=180, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    render(p.parse_args().folder)
