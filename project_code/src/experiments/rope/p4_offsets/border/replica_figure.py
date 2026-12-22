"""Plot the two replication questions with paired uncertainty."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

INK, SUB, TEAL, RED, RULE = "#142e44", "#405d72", "#046b63", "#a74025", "#d2dee6"


def draw(folder):
    with (folder / "effects.csv").open() as f:
        measures = {(r["model"], r["head"], r["group"], r["term"]): r for r in csv.DictReader(f)}
    with (folder / "rms.csv").open() as f:
        rms = list(csv.DictReader(f))
    with (folder / "signs.csv").open() as f:
        signs = next(r for r in csv.DictReader(f) if r["model"] == "naver" and r["head"] == "pool")
    fig = plt.figure(figsize=(12, 9), facecolor="white")
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, 1), ylim=(0, 1))
    ax.axis("off")

    def label(x, y, text, size=12, color=INK, bold=False, ha="left"):
        ax.text(x, y, text, fontsize=size, color=color, weight="bold" if bold else "normal",
                ha=ha, va="center")

    def line(y, h=.0014, color=RULE):
        ax.add_patch(Rectangle((.044, y), .912, h, fc=color))

    def cell(x, y, text, color=INK):
        label(x, y, text, 13, color, True, "center")

    def value(model, head, group, key):
        r = measures[model, head, group, key]
        return f"{float(r['mean']):.2f} ± {float(r['se']):.2f}".replace("-", "−")

    label(.045, .947, "What changes when the row offsets are reversed?", 22, INK, True)
    label(.045, .898, "768 Oxford Pets images disjoint from the tracking pilot    /    224 px    /    Frozen heads", 13, SUB)
    line(.86, .003, TEAL)
    label(.045, .818, "1    ViT-B with fixed tables", 16, INK, True)
    label(.045, .774, "Vertical movement tracked, in % of the actual displacement ± 1 SE. Negative means reversed.", 12, SUB)
    xs = (.465, .66, .855)
    for x, title in zip(xs, ("Original", "Flip rows", "Flip columns")):
        cell(x, .72, title, SUB)
    line(.697)
    for i, (head, title) in enumerate((("pool", "Placement head"), ("tile_box", "Translated box head"))):
        y = .664 - i * .05
        label(.05, y, title, 13)
        for x, arm in zip(xs, ("tables", "row", "col")):
            cell(x, y, value("naver", head, "movement", arm), RED if arm == "row" else INK)
    label(.046, .557, f"Of {signs['initially_positive']} initially correct pairs, {signs['reversed_row']} reversed under a row flip and {signs['reversed_col']} under a column flip.", 12, TEAL, True)
    line(.517)
    label(.045, .474, "2    Native reg1-gap with the frozen placement head", 16, INK, True)
    label(.045, .432, "Edits affect 28 blank patches. Each column uses its own reference set for matching the edit size.", 12, SUB)
    for x, title in zip((.643, .85), ("Middle", "Adjacent")):
        cell(x, .379, title, SUB)
    label(.05, .379, "Tracking points ± 1 paired SE", 12, SUB, True)
    line(.355)
    for i, (arm, title) in enumerate((
        ("extra_cost", "Extra cost of the outer edit"),
        ("copy_gain", "Gain from restoring outer features"),
        ("over_control", "Outer copy minus reference copy"),
        ("over_opposite", "Outer copy minus opposite placement"),
    )):
        y = .32 - i * .045
        label(.05, y, title, 13)
        for x, group in zip((.643, .85), ("middle", "adjacent")):
            cell(x, y, value("reg1_gap", "pool", group, arm))
    label(.05, .139, "Largest head-output RMS mismatch", 13)
    for x, group in zip((.643, .85), ("middle", "adjacent")):
        ratio = max(float(r["ratio"]) for r in rms if r["model"] == "reg1_gap" and r["control"] == group)
        cell(x, .139, f"{100*(ratio-1):.2f}%", TEAL if ratio <= 1.05 else RED)
    line(.106)
    label(.046, .071, "The middle comparison passed. The adjacent comparison missed the 3 SE and 5% matching cutoffs.", 12, INK, True)
    label(.046, .032, "The translated box head is a local check. The shared dense evaluator has not been run.", 11.5, SUB)
    fig.savefig(folder / "replication.png", dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    draw(parser.parse_args().folder)
