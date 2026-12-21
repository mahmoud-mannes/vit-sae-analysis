"""Draw the revised isolation and placement results from effects.csv."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle


def render(folder):
    with (folder / "effects.csv").open() as f:
        rows = {(r["stage"], r["metric"], r["arm"], r["model"]): r
                for r in csv.DictReader(f)}
    ink, sub, rule = "#162f42", "#405e71", "#d3dee5"
    teal = "#00695f"
    names = ("naver", "small", "reg1_gap")
    labels = ("ViT-B", "ViT-S", "reg1-gap")
    xs = (.51, .69, .87)
    fig = plt.figure(figsize=(12.5, 9.5), facecolor="white")
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.axis("off")

    def text(x, y, s, size=13, color=ink, bold=False, align="left"):
        ax.text(x, y, s, ha=align, va="center", fontsize=size, color=color,
                weight="bold" if bold else "normal")

    def line(y, color=rule, h=.0015):
        ax.add_patch(Rectangle((.04, y), .92, h, fc=color))

    def header(y, label):
        text(.05, y, label, 12, sub, True)
        for label, x in zip(labels, xs):
            text(x, y, label, 12, sub, True, "center")
        line(y - .021)

    def row(y, title, key, signed=False, focus=False):
        if focus:
            line(y - .021, "#e6f4f2", .042)
        text(.05, y, title, 13, teal if focus else ink, focus)
        for model, x in zip(names, xs):
            data = rows[(*key, model)]
            mean, se = (float(data[k]) for k in ("mean", "se"))
            value = f"{mean:+.2f} ± {se:.2f}" if signed else f"{mean:.2f}%"
            text(x, y, value.replace("-", "−"), 13, teal if focus else ink, True, "center")

    text(.04, .95, "Can the model read a row, and does it use the edge?", 22, ink, True)
    text(.04, .904, "224 px   /   Fixed signed patch offsets   /   No rotations in either direction of prefix attention", 13, sub)
    line(.869, teal, .003)
    text(.04, .826, "1    Can a new linear probe decode the row?", 16, ink, True)
    text(.04, .784, "1,000 held-out images, each shuffled independently. Chance is 7.14%.", 12, sub)
    header(.739, "Row accuracy")
    for i, (label, stage, arm) in enumerate([
        ("All offsets removed", "refit", "floor"),
        ("Column offsets only", "refit", "column"),
        ("Both offsets, probe fit in this condition", "refit", "tables"),
        ("Both offsets, frozen intact probe", "frozen", "tables"),
    ]):
        row(.688 - .045 * i, label, (stage, "row", arm), focus=i == 2)
    line(.515)
    text(.04, .472, "2    Does editing the outer rows hurt vertical tracking more?", 16, ink, True)
    text(.04, .431, "768 Pets images. Each edit changes 28 blank patches in blocks 6–8. The placement head stays frozen.", 12, sub)
    header(.385, "Points of movement tracked ± 1 SE")
    for i, (label, arm) in enumerate([
        ("Before the edit", "clean"),
        ("Extra cost of outer vs middle flip", "edge_minus_middle_cost"),
        ("Gain from copying outer rows back", "rescue_gain"),
        ("Outer copy vs middle copy", "rescue_over_middle"),
        ("Outer copy vs opposite placement", "rescue_over_opposite"),
    ]):
        row(.334 - .045 * i, label, ("tables", "pool_contrast", arm), True)
    line(.113)
    text(.04, .080, "100 points means full tracking. Negative movement means the predicted location moved the wrong way.", 12, sub)
    text(.04, .046, "The functional claim requires a real impairment, a rescue and all three planned contrasts above 3 paired SE.", 12, sub)
    fig.savefig(folder / "middle.png", dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    render(parser.parse_args().folder)
