"""NumPy replay for the within-model RoPE scaling experiment on paired placements."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

CONDITIONS = {
    "s224_intact_native": (224, "intact", "native"),
    "s224_from_6_native": (224, "from_6", "native"),
    "s448_intact_native": (448, "intact", "native"),
    "s448_intact_both": (448, "intact", "both"),
    "s448_intact_row": (448, "intact", "row"),
    "s448_intact_col": (448, "intact", "col"),
    "s448_from_6_native": (448, "from_6", "native"),
    "s448_from_6_both": (448, "from_6", "both"),
}
N = 1000
SHIFT = 4/14


def movement(z, read, axis):
    """Percent of the known displacement, signed in the direction of the move."""
    if z.shape != (N, 4, 2, 2) or not np.isfinite(z).all():
        raise ValueError("Expected 1000 images, four placements and two 2D predictions")
    i = 2 * axis
    return 100 * (z[:, i+1, read, axis].astype(float) - z[:, i, read, axis]) / SHIFT


def pack(folder, dest):
    """Cross-check all rows and displacements, then share only the predictions."""
    reference = json.loads((folder / "summary.json").read_text())
    outputs = {}
    for key, (size, _, _) in CONDITIONS.items():
        with np.load(folder / (key + ".npz"), allow_pickle=False) as z:
            if not outputs:
                ids, targets = z["rows"], z["target"]
                if len(np.unique(ids)) != N or targets.shape != (N, 4, 2):
                    raise ValueError("Invalid rows or targets")
                for a in (0, 1):
                    delta = targets[:, 2*a+1] - targets[:, 2*a]
                    np.testing.assert_allclose(delta, np.broadcast_to(np.eye(2)[a]*SHIFT, delta.shape),
                                               rtol=0, atol=1e-7)
            np.testing.assert_array_equal(z["rows"], ids)
            np.testing.assert_allclose(z["target"], targets, rtol=0, atol=1e-7)
            np.testing.assert_allclose(z["shift"], SHIFT)
            for j, h in enumerate((224, 448) if size == 448 else (224,)):
                pred = z[f"pred_{j}"]
                for r, read in enumerate(("pooled", "prefix")):
                    for a, axis in enumerate("yx"):
                        y = movement(pred, r, a)
                        ref = reference[key][j][f"tracking_{read}_{axis}"]
                        np.testing.assert_allclose([y.mean(), se(y)], ref, rtol=0, atol=1e-4)
                outputs[f"{key}_h{h}"] = pred
    dest.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(dest / "predictions.npz", **outputs)
    (dest / "manifest.json").write_bytes((folder / "manifest.json").read_bytes())


def se(y):
    return float(np.std(y, ddof=1)/np.sqrt(len(y)))


def weights(draws):
    rng = np.random.default_rng(4132)
    w = np.empty((draws, N))
    for i in range(0, draws, 100):
        k = min(100, draws - i)
        idx = rng.integers(N, size=(k, N)) + N*np.arange(k)[:, None]
        w[i:i+k] = np.bincount(idx.ravel(), minlength=k*N).reshape(k, N)
    return w / N


def effect(x, w):
    lo, hi = np.percentile(w @ x, (2.5, 97.5))
    return dict(points=float(x.mean()), se=se(x), lo=float(lo), hi=float(hi))


def fraction(anchor, native, both, w):
    gap = anchor - native
    gain = both - native
    if gap.mean() <= 0:
        return None
    denom = w @ gap
    ok = denom > 0
    if not ok.any():
        raise ValueError("No positive denominators")
    lo, hi = np.percentile(100 * (w @ gain)[ok] / denom[ok], (2.5, 97.5))
    return dict(recovered_pct=float(100 * gain.mean()/gap.mean()), low=float(lo),
                high=float(hi), positive_draws=int(ok.sum()),
                majority=bool(ok.all() and lo > 50 and gain.mean() > 3*se(gain)))


def analyze(z, draws=4000):
    w = weights(draws)
    scores, comparisons, gates = [], [], {}
    for h in (224, 448):
        for r, read in enumerate(("pooled", "prefix")):
            for a, axis in enumerate("yx"):
                meta = dict(head=h, readout=read, axis=axis)
                moves = {}
                for key, (size, state, mode) in CONDITIONS.items():
                    if size < h:
                        continue
                    y = movement(z[f"{key}_h{h}"], r, a)
                    moves[size, state, mode] = y
                    direction = 50 * (1 + np.sign(np.where(np.abs(y) < 1, 0, y)))
                    scores.append(dict(**meta, size=size, state=state, scaling=mode,
                                       tracking=y.mean(), se=se(y), direction=direction.mean(),
                                       displacement_mae=np.abs(y-100).mean()))
                for state in ("intact", "from_6"):
                    native = moves[448, state, "native"]
                    both = moves[448, state, "both"]
                    def add(name, x):
                        comparisons.append(dict(**meta, state=state, contrast=name, **effect(x, w)))
                    add("both_minus_native", both-native)
                    add("reduction_in_displacement_mae", np.abs(native-100) - np.abs(both-100))
                    if h == 224:
                        anchor = moves[224, state, "native"]
                        add("native_transfer_loss", anchor-native)
                        add("reference_minus_scaled", anchor-both)
                        if read == "pooled":
                            gates[f"{state}_{axis}"] = fraction(anchor, native, both, w)
                    if state == "intact":
                        same = moves[448, state, ("row", "col")[a]]
                        opposite = moves[448, state, ("col", "row")[a]]
                        add("matching_minus_native", same-native)
                        add("other_minus_native", opposite-native)
                        add("matching_minus_other", same-opposite)
                        add("interaction", both-same-opposite+native)
                        if h == 224 and read == "pooled":
                            gates["specific_" + axis] = all(bool(t.mean() > 3*se(t))
                                                            for t in (same-native, same-opposite))
    gates["both_axes_majority"] = all(bool(gates["intact_" + a] and
                                         gates["intact_" + a]["majority"]) for a in "yx")
    gates["both_axes_specific"] = all(gates["specific_" + a] for a in "yx")
    return scores, comparisons, gates


def table(file, rows):
    with file.open("w", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: round(float(v), 7) if isinstance(v, (float, np.floating)) else v
                             for k, v in row.items()})


def run(inputs, output, from_gpu=False):
    output.mkdir(parents=True, exist_ok=True)
    if from_gpu:
        pack(inputs, output)
        inputs = output
    with np.load(inputs / "predictions.npz", allow_pickle=False) as z:
        scores, comparisons, gates = analyze(dict(z))
    table(output / "scores.csv", scores)
    table(output / "contrasts.csv", comparisons)
    (output / "decision.json").write_bytes((json.dumps(gates, indent=2) + "\n").encode())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("inputs", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--from-gpu", action="store_true")
    run(**vars(p.parse_args()))
