"""Check the intact 12-block patch-choice comparison, on CPU by default."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from .report import MODELS

P4 = Path(__file__).resolve().parents[1]
RUNS = Path("results/runs/imagenet1k_val/rope_interventions")
REFERENCE = RUNS / "p4_offsets/classification"
RESULTS = REFERENCE / "intact"
ARMS = ("baseline", "floor", "window", "intact_both", "intact_none")
PAIRS = {
    "intact_loss": ("baseline", "intact_none"),
    "restored_by_tables": ("intact_both", "intact_none"),
    "remaining_gap": ("baseline", "intact_both"),
    "no_offsets_minus_all_off": ("intact_none", "floor"),
}
N = 5000


def check_file(path, expected):
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError(f"SHA-256 mismatch for {path}")


def check_references(name, hits, original, meta):
    """Match the first four conditions to PR 10 and the first three to RB-0."""
    if hits.shape != (len(ARMS), N) or not np.isin(hits, (0, 1)).all():
        raise ValueError(f"Invalid correctness matrix for {name}")
    order = original["arms"].tolist()
    np.testing.assert_array_equal(
        hits[:-1], original[name][[order.index(k) for k in ARMS[:-1]]]
    )
    with np.load(RUNS / "rb0" / f"w8_perimage_{name}.npz", allow_pickle=False) as rb0:
        for i, arm in enumerate(ARMS[:3]):
            np.testing.assert_array_equal(hits[i], rb0[arm])
    ref = json.loads((REFERENCE / name / "manifest.json").read_text())
    if meta["validation"] != ref["validation"]:
        raise ValueError(f"{name} validation split changed")
    previous = meta["models"][name]
    for key in ("weights", "ILSVRC/imagenet-1k"):
        if previous[key] != ref[key]:
            raise ValueError(f"{name} reference changed for {key}")
    tables = P4 / "border/references" / name / "tables_intact.npz"
    check_file(tables, previous["table_sha256"])


def summarize(hits):
    """Paired image bootstrap, recomputing the ratio within each draw."""
    scores = dict(zip(ARMS, hits.astype(float), strict=True))
    pairs = {k: scores[a] - scores[b] for k, (a, b) in PAIRS.items()}
    x = np.stack(list(pairs.values()), axis=1)
    rng = np.random.default_rng(4132)
    probs = np.full(N, 1 / N)
    draws = np.concatenate([rng.multinomial(N, probs, size=100) @ x for _ in range(40)])
    by_pair = dict(zip(pairs, draws.T, strict=True))
    out = {"n": N, **{k + "_pct": 100 * v.mean() for k, v in scores.items()}}
    for key, values in pairs.items():
        out[key + "_pp"] = 100 * values.mean()
        out[key + "_se_pp"] = 100 * values.std(ddof=1) / np.sqrt(N)
        out[key + "_lo_pp"], out[key + "_hi_pp"] = np.percentile(
            100 * by_pair[key] / N, [2.5, 97.5]
        )
    # All denominators are positive in the published run. Never silently drop draws.
    loss = pairs["intact_loss"].sum()
    if loss <= 0 or (by_pair["intact_loss"] <= 0).any():
        raise ValueError("Nonpositive intact loss in the sample or a bootstrap draw")
    out["restored_pct"] = 100 * pairs["restored_by_tables"].sum() / loss
    out["restored_lo_pct"], out["restored_hi_pct"] = np.percentile(
        100 * by_pair["restored_by_tables"] / by_pair["intact_loss"], [2.5, 97.5]
    )
    return out


def replay():
    meta = json.loads((RESULTS / "manifest.json").read_text())
    check_file(RESULTS / "top1.npz", meta["top1_sha256"])
    check_file(REFERENCE / "top1.npz", meta["pr10_top1_sha256"])
    with (RESULTS / "results.csv").open(newline="") as f:
        rows = list(csv.DictReader(f))
    if [row["model"] for row in rows] != list(MODELS):
        raise ValueError("Expected one row per model in the published order")
    with (
        np.load(RESULTS / "top1.npz", allow_pickle=False) as data,
        np.load(REFERENCE / "top1.npz", allow_pickle=False) as original,
    ):
        np.testing.assert_array_equal(data["arms"], ARMS)
        for row in rows:
            name = row.pop("model")
            hits = data[name]
            check_references(name, hits, original, meta)
            expected = summarize(hits)
            if expected.keys() != row.keys():
                raise ValueError("Unexpected summary columns")
            for key, value in expected.items():
                np.testing.assert_allclose(
                    float(row[key]), value, rtol=0, atol=1e-9, err_msg=f"{name}: {key}"
                )
            print(name, f"verified {expected['restored_pct']:.2f}% restored")


def compare_gpu(inputs, name, ref, expected):
    """Optional exact check against a fresh forward pass for each condition."""
    import timm
    import torch
    from safetensors.torch import load_file

    from .. import attention, run, spatial
    from .staged import official_batches

    filename, digest = spatial.WEIGHTS[name]
    path = inputs / filename
    if digest != ref["checkpoint_sha256"] or spatial.sha(path) != digest:
        raise ValueError(f"Wrong weights for {name}")
    model = timm.create_model(
        attention.MODELS[name], pretrained=False, dynamic_img_size=True
    )
    model.load_state_dict(load_file(path), strict=True)
    model = model.eval().cuda()
    batches = official_batches(model, inputs)
    if run.digest(model.state_dict().values()) != ref["weights"]:
        raise ValueError(f"Model tensors changed for {name}")
    if run.digest(t for pair in batches for t in pair) != ref[run.OFFICIAL]:
        raise ValueError(f"Validation tensors changed for {name}")

    source = P4 / "border/references" / name / "tables_intact.npz"
    with np.load(source, allow_pickle=False) as data:
        signed = {i: torch.from_numpy(data[str(i)]) for i in attention.ALL}
    zeros = {i: torch.zeros_like(table) for i, table in signed.items()}
    with torch.no_grad():
        for arm, reference in zip(ARMS, expected, strict=True):
            # "none" alone would disable early RoPE and edit blocks 6-8 only.
            mode = "intact_both" if arm == "intact_none" else arm
            tables = {"intact_both": signed, "intact_none": zeros}.get(arm)
            with attention.intervention(model, name, mode, tables):
                hits = run.classify(model, batches)
            np.testing.assert_array_equal(hits, reference, err_msg=f"{name}: {arm}")
            print(name, arm, "matched all 5,000 correctness bits")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--inputs", type=Path, help="also repeat 15 GPU passes from staged inputs"
    )
    args = parser.parse_args()
    replay()
    if args.inputs is None:
        return

    from .. import environment
    from .staged import verify

    status = environment.inspect()
    if status["mismatches"]:
        raise RuntimeError(status["mismatches"])
    meta = json.loads((RESULTS / "manifest.json").read_text())
    if verify(args.inputs) != meta["validation"]:
        raise ValueError("Expected the ordered RB-0 validation slice")
    with np.load(RESULTS / "top1.npz", allow_pickle=False) as data:
        for name in MODELS:
            compare_gpu(args.inputs, name, meta["models"][name], data[name])


if __name__ == "__main__":
    main()
