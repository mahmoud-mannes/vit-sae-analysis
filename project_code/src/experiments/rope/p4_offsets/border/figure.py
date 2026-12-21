"""Create the summary from effects.csv, without torch or access to the GPU."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

INK, SUB, RULE = "#132d42", "#445f74", "#d8e1ea"
TEAL, RED = "#006963", "#a23f28"
MODELS = ("naver", "small", "reg1_gap")
NAMES = ("ViT-B", "ViT-S", "reg1-gap")


def render(folder):
    with (folder / "effects.csv").open() as f:
        data = {(r["stage"], r["metric"], r["arm"], r["model"]): r
                for r in csv.DictReader(f)}

    fig = plt.figure(figsize=(12, 9), facecolor="white")
    canvas = fig.add_axes([0, 0, 1, 1])
    canvas.set(xlim=(0, 1), ylim=(0, 1))
    canvas.axis("off")

    def label(x, y, s, size=13, color=INK, bold=False, align="left"):
        canvas.text(x, y, s, fontsize=size, color=color, ha=align, va="center",
                    weight="bold" if bold else "normal")

    def bar(y, h=.0015, color=RULE):
        canvas.add_patch(Rectangle((.045, y), .91, h, fc=color))

    def header(y):
        for x, title in zip((.53, .70, .87), NAMES):
            label(x, y, title, 12, SUB, True, "center")
        bar(y-.021)

    def line(y, title, key, field, text, color=INK, highlight=False):
        if highlight:
            bar(y-.022, .044, "#e8f4f1")
        label(.055, y, title, 13, color, highlight)
        for x, model in zip((.53, .70, .87), MODELS):
            record = data[(*key, model)]
            values = [float(record[k]) for k in field]
            label(x, y, text.format(*values).replace("-", "−"), 13, color, True, "center")

    label(.045, .948, "Do the outer rows help track vertical movement?", 22, INK, True)
    label(.046, .898, "224 px   /   Frozen readouts   /   Fixed signed offsets for patch choice in all 12 blocks", 13, SUB)
    bar(.863, .003, TEAL)
    label(.046, .822, "1    Boundary test", 16, INK, True)
    label(.046, .778, "A positive effect above 3 paired SE was required for each contrast. Neither passed on any model.", 12, SUB)
    header(.733)
    for i, (title, arm) in enumerate([
        ("Extra cost of flipping outer vs inner", "edge_minus_inner_cost"),
        ("Gain from restoring outer rows", "rescue_gain"),
    ]):
        line(.677-.052*i, title, ("tables", "pool_contrast", arm), ("mean", "se"),
             "{:+.2f} ± {:.2f}", RED)
    label(.046, .566, "768 Pets images. Values are points of true displacement tracked ± 1 SE. Inner rows are one row in.", 11.5, SUB)
    label(.046, .535, "The restoration compares a same-placement copy after block 8 with the global flip alone.", 11.5, SUB)
    bar(.496)
    label(.046, .455, "2    Which rotations bring back frozen row accuracy?", 16, INK, True)
    label(.046, .414, "Exploratory breakdown   /   1,000 independently shuffled images   /   Chance is 7.14%", 12, SUB)
    header(.372)
    for i, (title, arm) in enumerate([
        ("No rotations", "off"), ("Patch → prefix score only", "c"),
        ("Patch competition only", "z"), ("Prefix → patches only", "r"),
        ("Both terms in the patch → prefix gate", "cz"),
        ("All three terms", "czr"),
    ]):
        line(.316-.045*i, title, ("split", "row", arm), ("mean",), "{:.2f}%",
             TEAL if arm == "cz" else INK, arm == "cz")
    label(.046, .037, "Prefix means CLS on ViT-B and ViT-S, and the register on reg1-gap. Probe accuracy measures transfer.", 11.5, SUB)
    fig.savefig(folder / "boundary.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    render(parser.parse_args().folder)
