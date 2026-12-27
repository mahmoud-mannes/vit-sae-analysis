"""Print the result tables as Markdown, straight from the saved records.

    python -m dense_prediction.tables FOLDER [FOLDER ...]

A folder comes from run_baselines, run_scenes or experiments/ssdc_rpi_rules.py and gets the tables that fit it.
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


def records(folder, suffix=""):
    """The records saved as <model><suffix>.json, in the order of MODELS."""
    paths = [Path(folder) / f"{name}{suffix}.json" for name in MODELS]
    return [json.loads(path.read_text()) for path in paths if path.exists()]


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


def two_heads(found, condition, readout="pooled"):
    """A larger input, scored with the frozen 224 px heads and with heads trained at that size."""
    rows = []
    for r in found:
        pair = [kind["results"].get(condition) for kind in (r["heads_224"], r)]
        if None not in pair:
            cells = [pm(t["segmentation"]["miou"]) for t in pair]
            cells += [pm(t["placement"][f"tracking_{readout}_{axis}"]) for axis in "yx" for t in pair]
            rows.append([NAMES[r["model"]], *cells])
    names = [f"{what}, {kind} heads" for what in ("mIoU", "Rows", "Columns") for kind in ("224", "own")]
    return table(["Model", *names], rows)


def refits(found, condition="from_6"):
    """What heads can do when they are trained on the edited model."""
    rows = []
    for r in found:
        scores = r["results"][f"{condition}_refit"]
        if "class_iou" in r:  # ADE20K has no coordinate tasks
            rows.append([NAMES[r["model"]], pm(scores["miou"]), "", ""])
            continue
        rows.append([NAMES[r["model"]], pm(scores["segmentation"]["miou"]),
                     *(pm(scores["placement"][f"tracking_pooled_{axis}"]) for axis in "yx")])
    return table(["Model", "mIoU", "Tracking, rows", "Tracking, columns"], rows)


def scaling(found, readout="pooled"):
    """Rows / columns, in % of the move. "Needed" is two thirds of what the 224 head follows at 224 px."""

    def pair(tasks):
        return " / ".join(f"{tasks['placement'][f'tracking_{readout}_{axis}'][0]:.1f}" for axis in "yx")

    rows = []
    for r in found:
        old, own, new = (r["results"][head] for head in ("224", "448", "rescaled"))
        needed = " / ".join(f"{r['reading'][readout][f'224_{axis}']['line']:.1f}" for axis in "yx")
        rows.append([NAMES[r["model"]], needed, pair(old["native"]), pair(old["both"]), pair(old["rows"]),
                     pair(old["columns"]), pair(new["both"]), pair(own["native"])])
    return table(["Model", "Needed", "224 head, normal", "224 head, rescaled", "224 head, rows only",
                  "224 head, columns only", "New head, rescaled", "448 head, normal"], rows)


def scaling_margins(found, readout="pooled"):
    """Tracking minus the line, paired by image."""
    rows = [[NAMES[r["model"]], *(pm(r["reading"][readout][f"{head}_{axis}"]["margin"], 2)
                                 for head in ("224", "rescaled") for axis in "yx"), r["reading"][readout]["verdict"]]
            for r in found]
    return table(["Model", "224 head, rows", "224 head, columns", "New head, rows", "New head, columns", "Reading"], rows)


def scaling_health(found, folder):
    """Does the edit hurt the model? mIoU with heads trained for each setup, and ImageNet top-1."""
    at = f"_{found[0]['size']}"
    normal = {r["model"]: r for r in records(folder, at)}
    top1 = {r["model"]: r["top1"] for r in records(folder, f"_scaling_top1{at}")}
    rows = []
    for r in found:
        name, miou = r["model"], ("segmentation", "miou")
        own, new = r["results"]["448"]["native"], r["results"]["rescaled"]["both"]
        cells = [f"{t[miou[0]][miou[1]][0]:.2f}" for t in (own, new)] + [pm(r["new_minus_native"][miou[0]][miou[1]], 2)]
        cells += [pm(normal[name]["cost"]["from_6"][miou[0]][miou[1]], 2) if name in normal else "",
                  pm(r["lost_after_recovery"]["rescaled"][miou[0]][miou[1]], 2)]
        cells += [f"{top1[name]['native'][0]:.2f}", pm(top1[name]["both_minus_native"], 2)] if name in top1 else ["", ""]
        rows.append([NAMES[name], *cells])
    return table(["Model", "mIoU, normal", "mIoU, rescaled", "Change", "Lost after recovery, normal",
                  "Lost after recovery, rescaled", "Top-1, normal", "Change in top-1"], rows)


def scene_parsing(found):
    rows = []
    for r in found:
        cost = {key: pm(metrics["miou"]) for key, metrics in r["cost"].items()}
        score = {key: pm(metrics["miou"]) for key, metrics in r["results"].items()}
        rows.append([NAMES[r["model"]], score["own/intact"], cost["own/off"], cost.get("own/from_6", ""),
                     score.get("own/off_refit", ""), score.get("224/intact", "")])
    return table(["Model", "Intact mIoU", "Lost without position", "Lost after recovery",
                  "mIoU of a head trained without position", "Intact mIoU, 224 head"], rows)


def head_scan(found, top=3):
    rows = []
    for r in found:
        whole = r["ssdc"]["from_6"]
        cost = {head.replace("_", "."): whole - v for head, v in r["ssdc"].items() if head != "from_6"}
        best = sorted(cost, key=cost.get, reverse=True)[:top]
        rows.append([NAMES[r["model"]], f"{whole:.3f}", ", ".join(f"{head} ({cost[head]:.3f})" for head in best)])
    return table(["Model", "SSDC after recovery", "Costliest single heads (block.head)"], rows)


MEASURES = {"pets_miou": "Pets mIoU", "ade_miou": "ADE20K mIoU", "rows": "Rows followed, %", "columns": "Columns followed, %"}


def _measures(found):
    return [(r, NAMES[r["model"]], key, label, r["reading"]["measures"][key]) for r in found for key, label in MEASURES.items()]


def six_heads(found):
    """The six top SSDC heads against RB-7's random sets."""
    rows = []
    for r, name, key, label, row in _measures(found):
        six = row["top6"]
        rows.append([name, label, f"{r['scores'][key]['window'][0]:.1f}", pm(six["cost"], 2), f"{six['null_mean']:.2f}",
                     f"{six['null_max']:.2f}", f"{six['sets_below']} of {six['sets']}", six["verdict"]])
    return table(["Model", "Measure", "During recovery", "Cost of the six", "Random sets, mean", "Random sets, max",
                  "Sets that cost less", "Verdict"], rows)


def _rho(test):
    within = test["within_blocks"]
    return f"{test['rho']:.2f} ({within['rho']:.2f}, p = {within['p']:.4f})"


def one_head(found):
    """Rank correlations over single heads, and where the paper's named head lands."""
    rows = []
    for _, name, _, label, row in _measures(found):
        tests, named = row["single_heads"], row["named_head"]
        tracks = {True: "yes", False: "no"}.get(row["tracks_ssdc"], row["tracks_ssdc"])
        head = named["head"].replace("s_b", "").replace("_h", ".")
        rows.append([name, label, _rho(tests["ssdc"]), tracks, _rho(tests["top1"]), f"{head}: {named['rank']} of {named['of']}"])
    return table(["Model", "Measure", "Against SSDC cost", "Tracks SSDC", "Against top-1 cost", "Named head, rank"], rows)


def head_axes(found):
    rows = []
    for r in found:
        axes = r["reading"]["axes"]
        for arm, row in axes.items() if isinstance(axes, dict) else ():
            gap, error = row["own_minus_other"]
            rows.append([NAMES[r["model"]], arm.replace("s_b", "").replace("_h", "."), {"row": "row", "col": "column"}[row["axis"]],
                         f"{100 * row['rows_lost']:.1f}%", f"{100 * row['columns_lost']:.1f}%", f"{100 * gap:.1f} ± {100 * error:.1f}",
                         "yes" if row["keeps"] else "no"])
    return table(["Model", "Head", "RB-2 label", "Row tracking lost", "Column tracking lost", "Own axis minus other", "Keeps its axis"], rows)


def head_costs_per_image(found, scans):
    """Added after the run: the SSDC comparison again, with one shuffle per image. scans: {model: head scan record}."""
    from .run_heads import spearman, within_blocks

    rows = []
    for r in found:
        ssdc = scans[r["model"]]["ssdc"]
        cost = {f"s_b{k.replace('_', '_h')}": ssdc["from_6"] - v for k, v in ssdc.items() if k != "from_6"}
        blocks = [int(a.split("_")[1][1:]) for a in cost]
        six = {f"s_b{b}_h{h}" for b, heads in r["arms"]["top6"].items() for h in heads}
        shared = len(six & set(sorted(cost, key=cost.get, reverse=True)[:6]))
        cells = []
        for key in MEASURES:
            ours = [r["costs"][key][a][0] for a in cost]
            cells.append(_rho({"rho": spearman(list(cost.values()), ours),
                               "within_blocks": within_blocks(blocks, list(cost.values()), ours)}))
        rows.append([NAMES[r["model"]], f"{shared} of 6", *cells])
    return table(["Model", "Top six shared with RB-7", *MEASURES.values()], rows)


def sections(folder, size):
    """(title, text) of everything in a folder that was measured at this size."""
    at = "" if size == 224 else f"_{size}"
    found = records(folder, at)
    pets, rules = ([r for r in found if key in r] for key in ("usable", "curves"))
    scenes = [r for r in found if "class_iou" in r]
    if pets:
        yield "Segmentation", segmentation(pets)
        yield "Placement, tracking in %", placement(pets)
        yield "One position code at a time", hybrid(pets)
        if size == 224:
            yield "Box centre, in % of the image side", box_centre(pets)
        else:
            yield "224 heads against own heads, intact", two_heads(pets, "intact")
            yield "224 heads against own heads, intact, prefix token", two_heads(pets, "intact", "prefix")
            yield "224 heads against own heads, after recovery", two_heads(pets, "from_6")
        failed = [f"{r['model']}: {g} ({detail})" for r in pets for g, (ok, detail) in r["gates"].items() if not ok]
        yield "", f"Checks: {sum(len(r['gates']) for r in pets)} in total, failed: {failed or 'none'}"
    if refit := records(folder, f"{at}_refit_from_6"):
        yield "Heads trained and tested under recovery", refits(refit)
    if edited := records(folder, f"_scaling{at}"):
        yield "Rotations rescaled, pooled head, rows / columns", scaling(edited)
        yield "Margin over the line, pooled head", scaling_margins(edited)
        yield "Rotations rescaled, prefix head, rows / columns", scaling(edited, "prefix")
        yield "Does rescaling hurt the model?", scaling_health(edited, folder)
        failed = [f"{r['model']}: {g} ({detail})" for r in edited for g, (ok, detail) in r["gates"].items() if not ok]
        yield "", f"Scaling checks: {sum(len(r['gates']) for r in edited)} in total, failed: {failed or 'none'}"
    if scenes:
        yield "Scene parsing on ADE20K", scene_parsing(scenes)
        yield "", f"Backbone unchanged: {sum(r['backbone_unchanged'] for r in scenes)} of {len(scenes)}"
    if rules:
        yield "SSDC at block 11", shuffles(rules)
    scan, rebuilding = ([r for r in records(folder, f"_heads{at}") if ("arms" in r) == kind] for kind in (False, True))
    if rebuilding:
        yield "Six rebuilding heads against random sets", six_heads(rebuilding)
        yield "Single heads", one_head(rebuilding)
        yield "Row and column heads", head_axes(rebuilding)
        failed = [f"{r['model']}: {g} ({detail})" for r in rebuilding for g, (ok, detail) in r["gates"].items() if not ok]
        yield "", f"Head checks: {sum(len(r['gates']) for r in rebuilding)} in total, failed: {failed or 'none'}"
    if scan:
        yield "Single heads, one shuffle per image", head_scan(scan)
    if gaps := [abs(v) for r in rules + scan for v in r["gap_to_published"].values()]:
        yield "", f"Published values: {len(gaps)}, largest gap {max(gaps):.1e}"


def main():
    for folder in sys.argv[1:]:
        for size in (224, 320, 448):
            for title, text in sections(folder, size):
                print(f"\n### {title} ({size} px)\n\n{text}" if title else f"\n{text}")


if __name__ == "__main__":
    main()
