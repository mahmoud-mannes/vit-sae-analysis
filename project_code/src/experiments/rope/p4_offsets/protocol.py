"""W8 per-image references, held-out head groups and paired comparisons."""

import numpy as np

SEED = 20260908
DRAWS = 8


def read_references(path, name):
    """Read only the arrays needed for the three anchors and the 6–8 ranking."""
    heads = 6 if name == "small" else 12
    with np.load(path / f"w8_perimage_{name}.npz", allow_pickle=False) as data:

        def hits(k):
            v = data[k]
            if v.shape != (5000,) or not np.isin(v, (0, 1)).all():
                raise ValueError(f"Invalid RB-0 correctness data for {k}")
            return v.astype(np.int8)

        anchors = {k: hits(k) for k in ("baseline", "floor", "window")}
        singles = {
            (b, h): hits(f"s_b{b}_h{h}") for b in (6, 7, 8) for h in range(heads)
        }
    return anchors, singles


def split_folds(n):
    if n <= 0 or n % 2:
        raise ValueError("Expected two equal non-empty halves")
    fold = np.zeros(n, dtype=np.int8)
    fold[np.random.default_rng(SEED).permutation(n)[: n // 2]] = 1
    return fold


def groups(window, singles, fold, held):
    """Rank on the complement of the scoring fold. Break ties by (block,head)."""
    if held not in (0, 1) or not np.array_equal(np.unique(fold), [0, 1]):
        raise ValueError("Expected two folds")
    train = fold != held

    def cost(pair):
        return int(window[train].sum()) - int(singles[pair][train].sum())

    ranked = sorted(singles, key=lambda p: (-cost(p), p))
    selected = ranked[: len(ranked) // 3]
    rng = np.random.default_rng(77183 + held)
    pools = {b: sorted(h for block, h in ranked if b == block) for b in (6, 7, 8)}
    counts = {b: sum(i == b for i, _ in selected) for b in pools}
    result = {"ranked": selected}
    for j in range(DRAWS):
        result[f"random{j}"] = [
            (b, int(h))
            for b, pool in pools.items()
            for h in rng.choice(pool, counts[b], replace=False)
        ]
    return result


def join_folds(fold, parts):
    joined = np.empty(len(fold), dtype=np.int8)
    for held in (0, 1):
        mask = fold == held
        if parts[held].shape != (int(mask.sum()),):
            raise ValueError("Incorrect number of held-out predictions")
        joined[mask] = parts[held]
    return joined


def contrasts(scores):
    """Each vector is in image order. Average random draws within each image."""
    r, f = scores["window"], scores["floor"]
    yield "total_recovery", r - f
    yield "full_choice_loss", r - scores["none"]
    for key in ("row", "col", "both", "scrambled"):
        yield f"restored_{key}", scores[key] - scores["none"]
        yield f"gap_{key}", r - scores[key]
    yield "both_vs_scrambled", scores["both"] - scores["scrambled"]
    for group in ("ranked", "random"):

        def values(arm, group=group):
            if group == "ranked":
                return scores["ranked_" + arm]
            return np.mean([scores[f"random{i}_{arm}"] for i in range(DRAWS)], axis=0)

        yield group + "_choice_loss", r - values("none")
        yield group + "_restored", values("both") - values("none")
        yield group + "_remaining", r - values("both")
    yield (
        "excess_ranked_loss",
        np.mean([scores[f"random{i}_none"] for i in range(DRAWS)], axis=0)
        - scores["ranked_none"],
    )


def summarize(scores, draws=4000):
    """Percentile intervals conditional on fitted tables and fold selections."""
    scores = {k: v.astype(float) for k, v in scores.items()}
    data = dict(contrasts(scores))
    x = np.stack(list(data.values()), axis=1) * 100
    rng = np.random.default_rng(4132)
    n = len(x)
    boot = np.concatenate(
        [
            rng.multinomial(n, np.full(n, 1 / n), size=min(100, draws - i)) @ x / n
            for i in range(0, draws, 100)
        ]
    )
    low, high = np.percentile(boot, [2.5, 97.5], axis=0)

    def ratio(numerator, denominator):
        loss = data[denominator].mean()
        return float(data[numerator].mean() / loss) if loss > 0 else None

    random_losses = [
        float(100 * (scores["window"] - scores[f"random{i}_none"]).mean())
        for i in range(DRAWS)
    ]
    return {
        "descriptive_ratios": {
            "both_over_choice_loss": ratio("restored_both", "full_choice_loss"),
            "choice_loss_over_total": ratio("full_choice_loss", "total_recovery"),
            "ranked_both_over_ranked_loss": ratio(
                "ranked_restored", "ranked_choice_loss"
            ),
            "ranked_loss_over_total": ratio("ranked_choice_loss", "total_recovery"),
        },
        "matched_random_losses_pp": random_losses,
        "top1_pct": {k: float(100 * v.mean()) for k, v in scores.items()},
        "paired_points": {
            k: {"estimate": float(v), "low": float(lo), "high": float(hi)}
            for k, v, lo, hi in zip(data, x.mean(0), low, high)
        },
    }
