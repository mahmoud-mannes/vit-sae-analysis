"""Independent CPU checks for the published RoPE routing comparisons."""

import csv
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "project_code/src/experiments/rope/routing_recovery"
RUN = ROOT / "results/runs/imagenet1k_val/rope_interventions/routing_recovery"


def read_table(name):
    with (RUN / name).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def lookup(rows, **filters):
    matches = [row for row in rows if all(row[k] == v for k, v in filters.items())]
    assert len(matches) == 1
    return matches[0]


def test_paired_effects():
    # Resample images jointly. Pool counts before computing the two class IoUs.
    for dataset, n in [("pets", 768), ("imagenet", 1024)]:
        rng = np.random.default_rng(4132)
        draws = rng.multinomial(n, np.full(n, 1 / n), size=4000)
        weights = np.vstack([np.ones(n), draws])
        if dataset == "pets":
            table = read_table("dense_effects.csv")
            columns = dict(n="768", size="224", region="all")
        else:
            table = read_table("classification_effects.csv")
            columns = dict(metric="acc_pp")

        labels = None
        with np.load(RUN / "paired.npz", allow_pickle=False) as paired:
            for model in ("small", "base"):
                for window in ("recover", "intact"):
                    scores = {}
                    for arm in ("clean", "none", "cz", "m"):
                        values = paired[f"{dataset}_{model}_{window}_{arm}"]
                        if dataset == "pets":
                            assert values.shape == (n, 4)
                            totals = values.reshape(n, 2, 2).sum(axis=2)
                            if labels is None:
                                labels = totals
                            np.testing.assert_array_equal(totals, labels)
                            tn, fp, fn, tp = (weights @ values).T
                            scores[arm] = 50 * (tp / (tp + fp + fn) + tn / (tn + fp + fn))
                        else:
                            assert values.shape == (n,) and np.isin(values, [0, 1]).all()
                            scores[arm] = (weights @ values) * (100 / n)

                    for a, b in [("m", "cz"), ("m", "none"), ("cz", "none"), ("m", "clean")]:
                        contrast = a.upper() + "-" + (b.upper() if b == "cz" else b)
                        row = lookup(table, model=model, window=window, contrast=contrast, **columns)
                        diff = scores[a] - scores[b]
                        observed = [diff[0], *np.percentile(diff[1:], [2.5, 97.5])]
                        reported = [float(row[k]) for k in ("estimate", "low", "high")]
                        np.testing.assert_allclose(observed, reported, atol=1e-6, rtol=0)


def test_intervention_identities():
    # Run in the experiment's working directory to isolate standalone script imports.
    subprocess.run(
        [sys.executable, "check_attention.py"],
        cwd=SOURCE,
        check=True,
    )
