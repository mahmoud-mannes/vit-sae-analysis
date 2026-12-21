"""Run the revised paired analysis on the CPU from the new raw output."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

if __package__:
    from . import report
else:
    import report


def validate_sites(parent):
    sites = json.loads((parent / "sites.json").read_text())
    expected = {
        14 * r + c for r in range(4, 10) for c in (1, 2, 11, 12)
    } | {14 * r + c for r in (3, 10) for c in (2, 11)}
    if sites["inner"] != sorted(expected) or sites["outer"] != [
        *range(14), *range(182, 196)
    ]:
        raise ValueError("Incorrect control sites")
    for mode in ("tables", "native"):
        info = json.loads((parent / mode / "manifest.json").read_text())
        if info["stage"] != "middle_" + mode:
            raise ValueError("Not a revised placement run")


def probe_rows(parent):
    folder = parent / "probe"
    if json.loads((folder / "manifest.json").read_text())["stage"] != "per_condition":
        raise ValueError("Wrong probe run")
    frozen, refit = {}, {}
    for k in report.ARMS:
        refit[k] = report.counts(folder, k)
        with np.load(folder / f"{k}.npz") as f:
            frozen[k] = f["frozen"].astype(float) * 100 / 196
            if frozen[k].shape != (1000, 3) or not np.all(
                (f["epochs"] >= 1) & (f["epochs"] <= 20)
            ):
                raise ValueError("Invalid fit")
    np.testing.assert_array_equal(refit["baseline"], frozen["baseline"])
    for j, metric in enumerate(("exact", "row", "col")):
        chance = 100 / (196 if j == 0 else 14)
        f = {k: v[:, j] for k, v in frozen.items()}
        r = {k: v[:, j] for k, v in refit.items()}
        for stage, cols in (
            ("frozen", {
                **f,
                "tables_vs_chance": f["tables"] - chance,
                "tables_vs_column": f["tables"] - f["column"],
            }),
            ("refit_minus_frozen", {k: r[k] - f[k] for k in r}),
        ):
            for arm, values in report.stats(cols).items():
                yield dict(model=parent.name, stage=stage, metric=metric, arm=arm, **values)


def relabel(obj):
    if isinstance(obj, dict):
        return {relabel(k): relabel(v) for k, v in obj.items()}
    if isinstance(obj, str):
        return obj.replace("inner", "middle").replace("center_", "rows2_11_")
    return obj


def middle_diagnostics(parent):
    """Post hoc reference to the impaired run for the middle copy, outside the gate."""
    for mode in ("tables", "native"):
        def pooled(key):
            with np.load(parent / mode / f"{key}.npz") as saved:
                return report.movement(saved["pred"])

        impaired = pooled("y_row")
        effects = report.stats({
            "middle_copy_gain": pooled("b8_inner") - impaired,
            "matched_middle_copy_gain": pooled("matched_inner") - impaired,
        })
        for arm, values in effects.items():
            yield dict(model=parent.name, stage=mode, metric="exploratory_pool",
                       arm=arm, **values)


def replay(raw, output, names=report.MODELS):
    for name in names:
        validate_sites(raw / name)
    decisions = report.replay(raw, output, names, include_split=False)
    with (output / "effects.csv").open() as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        if r["stage"] == "probe":
            r["stage"] = "refit"
    for name in names:
        rows.extend(probe_rows(raw / name))
        rows.extend(middle_diagnostics(raw / name))
        nulls = [
            r for r in rows if r["model"] == name and r["stage"] == "refit"
            and r["metric"] == "row"
            and r["arm"] in ("column_vs_chance", "floor_vs_chance")
        ]
        if len(nulls) != 2:
            raise ValueError("Missing controls")
        flags = [r["arm"] for r in nulls if abs(float(r["mean"])) > 3 * float(r["se"])]
        d = decisions[name]
        d["refit_null_warnings"] = flags
        d["row_decodable"] = d.pop("row_transfer") and not flags
        d["full_boundary_claim"] &= d["row_decodable"]
    report.save_csv(output / "effects.csv", [relabel(r) for r in rows])
    path = output / "perturbations.csv"
    path.write_bytes(relabel(path.read_text()).encode())
    decisions = relabel(decisions)
    (output / "decision.json").write_bytes(
        (json.dumps(decisions, indent=2, allow_nan=False) + "\n").encode()
    )
    return decisions


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--models", nargs="+", choices=report.MODELS, default=report.MODELS)
    args = parser.parse_args()
    print(json.dumps(replay(args.raw, args.output, args.models), indent=2))
