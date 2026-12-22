"""Print the result tables as Markdown, straight from the saved records.

    python -m dense_prediction.tables RESULTS [SSDC_RESULTS]

RESULTS is a run_baselines output folder, SSDC_RESULTS one from experiments/ssdc_rpi_rules.py.
"""

import json
import sys
from pathlib import Path

import numpy as np

from .backbones import MODELS

NAMES = {
    "naver": "RoPE-B (naver)", "small": "RoPE-S (naver)", "reg1_gap": "RoPE-B (reg1-gap)", "DINOv3": "RoPE-B (DINOv3)",
    "rope_ape": "RoPE+APE-B (naver)", "supervised": "APE-B (supervised)", "augreg": "APE-B (AugReg)",
    "sam": "APE-B (SAM)", "deit3": "APE-B (DeiT-III)", "dino": "APE-B (DINO)",
}


def records(folder):
    """The saved records in the order of MODELS."""
    found = {path.stem: json.loads(path.read_text()) for path in Path(folder).glob("*.json")}
    return [found[name] for name in MODELS if name in found]


def table(header, rows):
    lines = [header, ["---"] * len(header), *rows]
    return "\n".join("| " + " | ".join(map(str, line)) + " |" for line in lines)


def pm(pair, digits=1):
    return f"{round(pair[0], digits) + 0.0:.{digits}f} ± {pair[1]:.{digits}f}"  # + 0.0 turns -0.0 into 0.0


def segmentation(found):
    rows = []
    for r in found:
        cost = {c: pm(t["segmentation"]["miou"], 2) for c, t in r["cost"].items()}
        rows.append([NAMES[r["model"]], f"{r['results']['intact']['segmentation']['miou'][0]:.2f}",
                     cost["off"], cost.get("from_6", "")])
    return table(["Model", "Intact mIoU", "Lost without position", "Lost after recovery (off in 0-5)"], rows)


def placement(found, readout="pooled"):
    """Without position tracking is 0, which the "no movement" checks cover."""

    def cells(result):
        return [pm(result["placement"][f"tracking_{readout}_{axis}"]) if result else "" for axis in "yx"]

    rows = []
    for r in found:
        weak = [axis for axis in "yx" if not r["usable"][f"placement {readout}_{axis}"]]
        rows.append([NAMES[r["model"]] + (f" ({'/'.join(weak)} not usable)" if weak else ""),
                     *cells(r["results"]["intact"]), *cells(r["results"].get("from_6"))])
    return table(["Model", "Intact, rows", "Intact, columns", "Recovery, rows", "Recovery, columns"], rows)


def hybrid(found):
    """The RoPE+APE model with each position code switched off on its own."""
    rows = []
    for r in (r for r in found if "rope_off" in r["results"]):
        for condition, name in (("intact", "Intact"), ("ape_off", "Learned embedding off"),
                                ("rope_off", "Rotations off"), ("off", "Both off")):
            scores = r["results"][condition]
            rows.append([name, f"{scores['segmentation']['miou'][0]:.2f}",
                         *(pm(scores["placement"][f"tracking_pooled_{axis}"]) for axis in "yx")])
    return table([NAMES["rope_ape"], "mIoU", "Tracking, rows", "Tracking, columns"], rows)


def box_centre(found, readout="pooled"):
    rows = []
    for r in found:
        cells = [NAMES[r["model"]]]
        for axis in "yx":
            box = {c: r["results"][c]["box_centre"] for c in ("intact", "off", "off_refit")}
            gain = pm(box["intact"][f"gain_{readout}_{axis}"], 2)
            cells += [gain if r["usable"][f"box_centre {readout}_{axis}"] else f"{gain} (not usable)"]
            cells += [f"{box[c][f'error_{readout}_{axis}'][0]:.2f}" for c in ("intact", "off", "off_refit")]
        rows.append(cells)
    header = [f"{what}, {axis}" for axis in ("y", "x")
              for what in ("Gain over a constant", "Error intact", "Error without position", "Error after refit")]
    return table(["Model", *header], rows)


def shuffles(found):
    """Mean and range over the four seeds at block 11."""
    rows = []
    for r in found:
        cells = [NAMES[r["model"]]]
        for condition in ("intact", "off", "from_6"):
            for rule in ("batch", "image"):
                curves = r["curves"].get(condition, {}).get(rule)
                last = [curve[11] for curve in curves.values()] if curves else []
                cells.append(f"{np.mean(last):.3f} ({min(last):.3f} to {max(last):.3f})" if last else "")
        rows.append(cells)
    header = [f"{name}, per {rule}" for name in ("Intact", "No position", "Recovery") for rule in ("batch", "image")]
    return table(["Model", *header], rows)


def main():
    found = records(sys.argv[1])
    for title, text in (("Segmentation", segmentation(found)), ("Placement, tracking in %", placement(found)),
                        ("One position code at a time", hybrid(found)),
                        ("Box centre, in % of the image side", box_centre(found))):
        print(f"\n### {title}\n\n{text}")
    failed = [f"{r['model']}: {gate} ({detail})" for r in found for gate, (ok, detail) in r["gates"].items() if not ok]
    print(f"\nChecks: {sum(len(r['gates']) for r in found)} in total, failed: {failed or 'none'}")
    if len(sys.argv) > 2:
        rules = records(sys.argv[2])
        print(f"\n### SSDC at block 11\n\n{shuffles(rules)}")
        gaps = [abs(v) for r in rules for v in r["gap_to_published"].values()]
        print(f"\nPublished values: {len(gaps)}, largest gap {max(gaps):.1e}")


if __name__ == "__main__":
    main()
