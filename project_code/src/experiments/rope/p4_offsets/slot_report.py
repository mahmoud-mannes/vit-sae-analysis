"""CPU replay of the predeclared ImageNet test. Input contains only correctness bits."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

ARMS = ("window", "none", "means", "remainder", "patches", "cls",
        "means_clean_cls", "remainder_clean_cls", "shared", "slot_only",
        "permuted_means", "other_image", "means_0", "remainder_0",
        "means_1", "remainder_1")


def decision(gap, remainder_gain, means_gain):
    if gap <= 0:
        return "undefined"
    return "pass" if 3 * remainder_gain >= 2 * gap and 10 * means_gain < gap else "fail"


def analyze(bits, draws=4000):
    if set(bits) != set(ARMS):
        raise ValueError("Missing or extra conditions")
    raw = np.column_stack([bits[k] for k in ARMS])
    if raw.shape != (5000, len(ARMS)) or not np.isin(raw, [0, 1]).all():
        raise ValueError("Expected 5000 paired binary outcomes per condition")
    n = len(raw)
    a = raw.astype(float)
    idx = ARMS.index
    gains = a - a[:, [idx("none")]]
    gap = gains[:, idx("window")]
    d = int(gap.sum())
    if d <= 0:
        raise ValueError("Undefined recovered fraction")
    rng = np.random.default_rng(4132)
    samples = []
    for start in range(0, draws, 100):
        size = min(draws - start, 100)
        ids = rng.integers(n, size=(size, n))
        weights = np.bincount((ids + n * np.arange(size)[:, None]).ravel(),
                              minlength=n * size).reshape(size, n)
        samples.append(weights @ gains)
    boot = np.concatenate(samples)
    valid = boot[:, 0] > 0
    if not valid.any():
        raise ValueError("No valid bootstrap denominators")
    frac = boot[valid] / boot[valid, :1]

    def se(x):
        return float(x.std(ddof=1) * 100 / np.sqrt(n))

    rows = []
    for j, k in enumerate(ARMS):
        low, high = np.percentile(boot[:, j] * 100 / n, [2.5, 97.5])
        lower, upper = np.percentile(frac[:, j] * 100, [2.5, 97.5])
        rows.append(dict(arm=k, hits=int(a[:, j].sum()), top1=100 * a[:, j].mean(),
                         gain_pp=gains[:, j].sum() * 100 / n, se_pp=se(gains[:, j]),
                         lo_pp=low, hi_pp=high, recovered_pct=gains[:, j].sum() * 100 / d,
                         lo_pct=lower, hi_pct=upper))
    r, m = gains[:, idx("remainder")], gains[:, idx("means")]
    comparisons = {
        "remainder_above_two_thirds": r - (2 / 3) * gap,
        "means_below_ten_percent": gap / 10 - m,
        "remainder_over_means": r - m,
        "patches_over_cls": gains[:, idx("patches")] - gains[:, idx("cls")],
        "patches_over_remainder": gains[:, idx("patches")] - r,
        "joint_patch_interaction": gains[:, idx("patches")] - r - m,
    }
    intervals = {k: {"estimate_pp": float(v.mean() * 100), "se_pp": se(v)}
                 for k, v in comparisons.items()}
    result = dict(n=n, gap_pp=100 * d / n,
                  reading=decision(d, int(r.sum()), int(m.sum())),
                  margins=intervals, draws=draws, seed=4132,
                  valid_fraction_draws=int(valid.sum()),
                  intervals_clear_rule=bool(rows[idx("remainder")]["lo_pct"] >= 200 / 3
                                            and rows[idx("means")]["hi_pct"] < 10))
    return rows, result


def replay(paired, anchor, output):
    with np.load(paired, allow_pickle=False) as archive:
        bits = dict(archive)
    with np.load(anchor, allow_pickle=False) as prior:
        ref = dict(zip(prior["arms"].tolist(), prior["naver"]))
    for k in ("none", "window"):
        np.testing.assert_array_equal(bits[k], ref[k])
    rows, summary = analyze(bits)
    output.mkdir(exist_ok=True, parents=True)
    with (output / "scores.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows({k: round(v, 8) if isinstance(v, float) else v for k, v in r.items()}
                         for r in rows)
    (output / "decision.json").write_bytes((json.dumps(summary, indent=2) + "\n").encode())
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("paired", "anchor", "output"):
        parser.add_argument(arg, type=Path)
    replay(**vars(parser.parse_args()))
