"""Render the restored-patches comparison from the NumPy replay tables."""
import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def render(folder):
    def read(name):
        with (folder / name).open(encoding="utf-8") as f:
            return [r for r in csv.DictReader(f) if r["phase"] == "off" and r["source"] == "patches"]

    fixed = {row["metric"]: float(row["points"]) for row in read("summary.csv")
             if row["group"] == "fixed"}
    seeds = read("seeds.csv")
    ink, grey, teal, red = "#132F43", "#485F6D", "#00756B", "#AA3B14"
    fig, ax = plt.subplots(figsize=(10, 4.3))
    fig.subplots_adjust(left=.21, right=.96, bottom=.26, top=.74)
    fig.text(.04, .90, "Late CLS reads on restored ViT-B patches", fontsize=17, weight="bold", color=ink)
    fig.text(.04, .814, "ImageNet top-1 (%)    /    5,000 images    /    no rotation on the patch keys read by CLS",
             fontsize=10.5, color=grey)
    for y, target, random, control in [(1, "target", "random", "means_only"),
                                       (0, "within", "within_random", "original")]:
        dots = [float(r["points"]) for r in seeds if r["metric"] == random]
        assert len(dots) == 6
        ax.hlines(y, fixed[target], fixed[control], color="#D2DEE4", lw=2)
        ax.scatter(dots, y + np.linspace(-.16, .16, 6), s=39, color=teal, edgecolors="white",
                   linewidths=.65, zorder=4, label="Random projection, six seeds" if y else None)
        for k, color, symbol, desc in [(target, red, "D", "Targeted projection"),
                                        (control, ink, "s", "No projection")]:
            ax.scatter(fixed[k], y, s=58, marker=symbol, color=color, zorder=4, label=desc if y else None)
            ax.text(fixed[k], y+.17, f"{fixed[k]:.2f}", color=color, ha="center", weight="bold")
        ax.text(np.mean(dots), y+.27, f"{np.mean(dots):.2f} avg", ha="center", color=teal, weight="bold")
    ax.set_yticks([0, 1], ["Slot means kept", "Slot means removed"])
    ax.set(xlim=(62.4, 70.7), ylim=(-.4, 1.52))
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=7, colors=ink)
    ax.grid(axis="x", color="#E4EBED")
    ax.set_axisbelow(True)
    handles, labels = ax.get_legend_handles_labels()
    fig.legend([handles[i] for i in (1, 0, 2)], [labels[i] for i in (1, 0, 2)],
               loc="lower center", bbox_to_anchor=(.5, .018), ncol=3, frameon=False, labelcolor=ink)
    fig.savefig(folder / "projection.png", dpi=170, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    render(parser.parse_args().folder)
