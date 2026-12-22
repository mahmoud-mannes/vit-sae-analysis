"""CPU-only paired replay of fixed and exploratory contrasts."""

import argparse
import csv
import json
from functools import lru_cache
from pathlib import Path

import numpy as np

MODELS = ("naver", "small", "reg1_gap")
SPLIT = ("off", "c", "z", "r", "cz", "cr", "zr", "czr")
ARMS = ("baseline", "floor", "intact_both", "zero", "column", "tables")
PRIMARY = ("edge_minus_inner_cost", "rescue_over_inner", "rescue_over_opposite")
REQUIRED = (*PRIMARY, "clean", "global_cost", "outer_cost", "rescue_gain")
SIDES = ("outer", "inner")
STAGES = ("tables", "native")


def movement(pred, axis=0, head=0):
    if pred.shape != (768, 2, 3, 2) or not np.isfinite(pred).all():
        raise ValueError("Expected a pair for each image")
    y = pred.astype(float)[:, :, head, axis]
    return 700 * (y[:, 1] - y[:, 0])


@lru_cache(maxsize=2)
def draws(n):
    return (
        np.random.default_rng(4132)
        .multinomial(n, np.full(n, 1 / n), size=4000)
        .astype(float)
        / n
    )


def stats(cols):
    a = np.column_stack(list(cols.values())).astype(float)
    if a.ndim != 2 or not np.isfinite(a).all():
        raise ValueError("Invalid inputs")
    mu = a.mean(0)
    se = a.std(0, ddof=1) / np.sqrt(len(a))
    lo, hi = np.percentile(draws(len(a)) @ a, [2.5, 97.5], axis=0)
    return {
        k: {
            "n": len(a),
            "mean": float(mu[i]),
            "se": float(se[i]),
            "lo": float(lo[i]),
            "hi": float(hi[i]),
            "above_3se": bool(mu[i] > 3 * se[i]),
        }
        for i, k in enumerate(cols)
    }


def counts(folder, arm):
    with np.load(folder / (arm + ".npz")) as f:
        x = f["counts"].astype(float)
    if x.shape != (1000, 3) or not np.all((x >= 0) & (x <= 196)):
        raise ValueError("Probe counts")
    return 100 * x / 196


def differences(row):
    base = row["y_clean"]
    outer, inner = row["y_row_outer"], row["y_row_inner"]
    out = {
        "clean": base,
        "outer_cost": base - outer,
        "inner_cost": base - inner,
        "edge_minus_inner_cost": inner - outer,
        "raw_edge_minus_inner_cost": row["raw_row_inner"] - row["raw_row_outer"],
        "wrong_axis_edge_minus_inner_cost": row["y_col_inner"] - row["y_col_outer"],
        "specificity": (inner - outer) - (row["y_col_inner"] - row["y_col_outer"]),
        "global_cost": base - row["y_row"],
        "global_row_vs_col": row["y_col"] - row["y_row"],
        "rescue_gain": row["b8_outer"] - row["y_row"],
        "rescue_over_inner": row["b8_outer"] - row["b8_inner"],
        "rescue_over_opposite": row["b8_outer"] - row["b8_opposite"],
        "matched_rescue_gain": row["matched_outer"] - row["y_row"],
        "matched_over_inner": row["matched_outer"] - row["matched_inner"],
        "matched_over_opposite": row["matched_outer"] - row["matched_opposite"],
        "horizontal_col_vs_row": row["x_row"] - row["x_col"],
    }
    for i in (6, 7):
        for arm in ("inner", "opposite"):
            out[f"b{i}_over_{arm}"] = row[f"b{i}_outer"] - row[f"b{i}_{arm}"]
    return out


def scoring(folder):
    y = {}
    diagnostics = []
    for path in sorted(folder.glob("*.npz")):
        with np.load(path) as row:
            if "pred" not in row:
                continue
            arm = path.stem
            pred = row["pred"].astype(float)
            y[arm] = pred
            if "head2_6" in row:
                for i in (6, 7, 8):
                    diagnostics.append(
                        dict(
                            arm=arm,
                            block=i,
                            **{
                                k: float(np.sqrt(row[f"{k}2_{i}"].astype(float).mean()))
                                for k in ("head", "project", "residual")
                            },
                            tv=float(row[f"tv_{i}"].astype(float).mean()),
                        )
                    )
    return y, diagnostics


def matches(diags, axis="row"):
    ratios = []
    for block in (6, 7, 8):
        vals = {d["arm"]: d["head"] for d in diags if d["block"] == block}
        outer, inner = [vals[f"y_{axis}_" + k] for k in SIDES]
        if min(outer, inner) <= 0:
            raise ValueError("No measurable head change")
        ratios.append(max(outer, inner) / min(outer, inner))
    return ratios


def decision(probe, checks, floor, ratios):
    null_ok = all(
        not probe[k]["above_3se"] for k in ("floor_vs_chance", "column_vs_chance")
    )
    signal = null_ok and all(
        probe[k]["above_3se"] for k in ("tables_vs_chance", "tables_vs_column")
    )
    matched = max(ratios) <= 1.05
    prereqs = (
        all(checks["native"][k]["above_3se"] for k in ("clean",)) and abs(floor) <= 0.01
    )
    main = checks["tables"]
    criterion = {k: main[k]["above_3se"] for k in REQUIRED}
    functional = prereqs and matched and all(criterion.values())
    return {
        "probe_nulls_ok": null_ok,
        "row_transfer": signal,
        "head_rms_matched": matched,
        "max_to_min_head_rms": ratios,
        "native_positive_and_all_off_near_zero": prereqs,
        "primary": criterion,
        "functional_tests_pass": functional,
        "full_boundary_claim": signal
        and functional
        and main["specificity"]["above_3se"],
    }


def save_csv(path, records):
    with path.open("w", encoding="utf8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=records[0], lineterminator="\n")
        w.writeheader()
        for r in records:
            w.writerow(
                {k: round(x, 9) if isinstance(x, float) else x for k, x in r.items()}
            )


def compare(arms):
    out = {k: v for k, v in arms.items()}
    # Exploratory paired contrasts, with the reverse read held unrotated.
    out["gate_gain"] = arms["cz"] - arms["off"]
    out["gate_vs_reverse"] = arms["cz"] - arms["r"]
    out["gate_interaction"] = arms["cz"] - arms["c"] - arms["z"] + arms["off"]
    for i in "czr":
        others = "".join(x for x in "czr" if x != i)
        out["add_" + i] = arms[i] - arms["off"]
        out["remove_cost_" + i] = arms["czr"] - arms[others]
    return stats(out)


def replay(raw, output, names=MODELS, include_split=True):
    output.mkdir(parents=True, exist_ok=True)
    records, raw_diagnostics = [], []
    decisions = {}
    for name in names:
        folder = raw / name

        def add(stage, metric, measures, name=name):
            for k, v in measures.items():
                records.append(dict(model=name, stage=stage, metric=metric, arm=k, **v))

        d = {k: counts(folder / "probe", k) for k in ARMS}
        for j, metric in enumerate(("exact", "row", "col")):
            chance = 100 / (196 if j == 0 else 14)
            vals = {k: v[:, j] for k, v in d.items()}
            detail = stats(
                {
                    **vals,
                    **{
                        k + "_vs_chance": vals[k] - chance
                        for k in ("tables", "floor", "column")
                    },
                    "tables_vs_column": vals["tables"] - vals["column"],
                    "tables_vs_prefix": vals["tables"] - vals["intact_both"],
                }
            )
            add("probe", metric, detail)
            if j == 1:
                probe = detail
        checks = {}
        for mode in ("floor", *STAGES):
            if not (folder / mode / "complete.json").is_file():
                raise RuntimeError(f"Missing {name} {mode}")
            preds, diagnostics = scoring(folder / mode)
            if mode != "floor":
                if len(preds) != 27:
                    raise ValueError(f"Expected 27 conditions, found {len(preds)}")
                np.testing.assert_allclose(
                    preds["b8_identity"], preds["y_row"], atol=1e-6, rtol=0
                )
                raw_diagnostics.extend(
                    dict(model=name, stage=mode, **r) for r in diagnostics
                )
                if mode == "tables":
                    ratios = matches(diagnostics)
            for h, source in enumerate(("pool", "prefix", "center")):
                ms = {}
                for metric in (
                    "movement_pct",
                    "side_pct",
                    "absolute_error_patches",
                    "cross_drift_pct",
                ):
                    vals = {}
                    for k, y in preds.items():
                        axis = int(k.startswith("x_"))
                        z = y[:, :, h, axis]
                        if metric == "movement_pct":
                            x = movement(y, axis, h)
                        elif metric == "side_pct":
                            x = 50 * ((z[:, 0] < 0.5).astype(float) + (z[:, 1] >= 0.5))
                        elif metric == "absolute_error_patches":
                            x = np.abs(14 * z - np.array([6, 8])).mean(1)
                        else:
                            x = movement(y, 1 - axis, h)
                        vals[k] = x
                    add(mode, source + "_" + metric, stats(vals))
                    if metric == "movement_pct":
                        if mode != "floor":
                            ms = stats(differences(vals))
                            add(mode, source + "_contrast", ms)
                            if h == 0:
                                checks[mode] = ms
                        elif h == 0:
                            floor = float(vals["y_clean"].mean())
        decisions[name] = decision(probe, checks, floor, ratios)
        if include_split:
            for j, metric in enumerate(("exact", "row", "col")):
                add(
                    "split",
                    metric,
                    compare({k: counts(folder / "split", k)[:, j] for k in SPLIT}),
                )
            for h, source in enumerate(("pool", "prefix", "center")):
                vals = {}
                for k in SPLIT:
                    with np.load(folder / "split" / (k + ".npz")) as f:
                        vals[k] = movement(f["pred"], head=h)
                add("split", source + "_movement_pct", compare(vals))
    save_csv(output / "effects.csv", records)
    save_csv(output / "perturbations.csv", raw_diagnostics)
    (output / "decision.json").write_bytes(
        (json.dumps(decisions, indent=2, allow_nan=False) + "\n").encode()
    )
    return decisions


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--models", nargs="+", choices=MODELS, default=MODELS)
    parser.add_argument("--no-split", action="store_true")
    args = parser.parse_args()
    print(
        json.dumps(
            replay(args.raw, args.output, args.models, not args.no_split), indent=2
        )
    )
