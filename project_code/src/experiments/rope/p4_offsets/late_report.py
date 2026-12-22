"""Offline replay of the late CLS contrasts using NumPy only."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

SOURCES = ("baseline", "window", "none", "patches")
ARMS = ("identity", "permute_pairs", "permute_phase", "no_phase", "keys", "values",
        "means", "joint", "project", "random", "project_joint", "random_joint")


def paired(z):
    return [float(z.mean() * 100), float(z.std(ddof=1) * 100 / np.sqrt(len(z)))]


def score(bits, anchors, draws=4000):
    for s in SOURCES:
        if np.shape(anchors[s]) != (5000,):
            raise ValueError("Expected 5000 reference outcomes")
        np.testing.assert_array_equal(bits[s + "_original"], anchors[s])
        for k in ("identity", "permute_pairs"):
            name = s + "_" + k
            np.testing.assert_array_equal(bits[name], anchors[s])
            if np.any(bits[name + "_mismatch"]) or not np.all(bits[name + "_maxerr"] <= .002):
                raise ValueError("Failed replay checks")
    acc = np.array([[bits[s + "_" + k] for s in SOURCES] for k in ARMS], dtype=float)
    if acc.shape != (len(ARMS), 4, 5000) or not np.isin(acc, [0, 1]).all():
        raise ValueError("Invalid outcomes")
    gap = (acc[:, 3] - acc[:, 2]).T.copy()
    if gap[:, 0].sum() <= 0:
        raise ValueError("Nonpositive original rescue")
    rng = np.random.default_rng(4132)
    samples = []
    for i in range(0, draws, 100):
        n = min(100, draws - i)
        idx = rng.integers(5000, size=(n, 5000))
        weights = np.bincount((idx + 5000 * np.arange(n)[:, None]).ravel(),
                              minlength=n * 5000).reshape(n, 5000)
        samples.append(weights @ gap)
    boot = np.concatenate(samples)
    if np.any(boot[:, 0] <= 0):
        raise ValueError("Nonpositive bootstrap denominator")
    ci = np.percentile(100 * boot / boot[:, :1], [2.5, 97.5], axis=0)
    rows = []
    for i, key in enumerate(ARMS):
        row = dict(arm=key)
        for j, s in enumerate(SOURCES):
            row[s] = acc[i, j].mean() * 100
            row[s + "_cost"], row[s + "_se"] = paired(acc[0, j] - acc[i, j])
        row["gap"], row["gap_se"] = paired(gap[:, i])
        row["loss"], row["loss_se"] = paired(gap[:, 0] - gap[:, i])
        row["retained"] = 100 * gap[:, i].sum() / gap[:, 0].sum()
        row["lo"], row["hi"] = ci[:, i]
        rows.append(row)
    checks = {"joint_lower_above_half": bool(ci[0, ARMS.index("joint")] > 50)}
    for suffix in ("", "_joint"):
        i, j = ARMS.index("random" + suffix), ARMS.index("project" + suffix)
        checks["excess_projection_cost" + suffix] = {
            **{s: paired(acc[i, h] - acc[j, h]) for h, s in enumerate(SOURCES)},
            "rescue": paired(gap[:, i] - gap[:, j])}
    return rows, checks


def probes(z):
    rows = []
    for s in SOURCES:
        for mode in ("raw", "means", "project", "random"):
            for j in (9, 10, 11):
                data = z[f"{s}_{j}_probe_{mode}"]
                if data.shape != (256, 3) or not np.all((data >= 0) & (data <= 100)):
                    raise ValueError("Invalid probe scores")
                row = dict(source=s, edit=mode, block=j)
                for k, v in zip(("exact", "row", "col"), data.astype(float).T):
                    row[k], row[k + "_se"] = v.mean(), v.std(ddof=1) / 16
                rows.append(row)
    return rows


def table(path, rows):
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        for row in rows:
            w.writerow({k: round(v, 7) if isinstance(v, (float, np.floating)) else v
                        for k, v in row.items()})


def report(inputs, results, dest):
    with np.load(results / "classification/top1.npz") as z:
        refs = dict(zip(z["arms"].tolist(), z["naver"]))
    with np.load(results / "means/paired.npz") as z:
        refs["patches"] = z["patches"]
    with np.load(inputs / "paired.npz") as z:
        rows, checks = score(dict(z), refs)
    with np.load(inputs / "probes.npz") as z:
        diagnostics = probes(z)
    checks["max_exact"] = {
        s: {m: max(r["exact"] for r in diagnostics if r["source"] == s and r["edit"] == m)
            for m in ("raw", "means", "project", "random")} for s in SOURCES}
    dest.mkdir(parents=True, exist_ok=True)
    table(dest / "scores.csv", rows)
    table(dest / "probes.csv", diagnostics)
    (dest / "checks.json").write_bytes((json.dumps(checks, indent=2) + "\n").encode())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("inputs", "results", "dest"):
        parser.add_argument(k, type=Path)
    report(**vars(parser.parse_args()))
