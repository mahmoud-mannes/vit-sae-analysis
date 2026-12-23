"""NumPy-only paired replay of the late CLS random and within-slot controls."""
import argparse
import csv
from pathlib import Path

import numpy as np

SOURCES = ("baseline", "window", "none", "patches")
SEEDS = tuple(range(4132, 4150, 3))


def load_bits(path, prior):
    with np.load(path / "paired.npz", allow_pickle=False) as z:
        raw = dict(z)
    with np.load(prior / "paired.npz", allow_pickle=False) as old:
        refs = {"on_raw": "identity", "off_raw": "no_phase", "on_means": "means",
                "off_means": "joint", "on_drop_target": "project", "off_drop_target": "project_joint",
                "on_drop_0": "random", "off_drop_0": "random_joint"}
        for s in SOURCES:
            for key, reference in refs.items():
                np.testing.assert_array_equal(raw[s + "_" + key], old[s + "_" + reference])
    if len(raw) != 128 or any(v.shape != (5000,) or not np.isin(v, (0, 1)).all()
                              for v in raw.values()):
        raise ValueError("Expected 128 paired binary vectors of length 5000")
    return {k: v.astype(float) for k, v in raw.items()}


def contrasts(raw):
    """Make comparisons per source image before estimating any uncertainty."""
    for phase in ("off", "on"):
        for s in (*SOURCES, "rescue"):
            def arm(k):
                key = f"_{phase}_{k}"
                if s == "rescue":
                    return raw["patches" + key] - raw["none" + key]
                return raw[s + key]

            drop = arm("drop_target")
            keep = arm("keep_target")
            yield phase, s, "original", arm("raw")
            yield phase, s, "means_only", arm("means")
            yield phase, s, "target", drop
            yield phase, s, "within", keep
            yield phase, s, "within_cost", arm("raw") - keep
            yield phase, s, "target_cost", arm("raw") - drop
            yield phase, s, "restore_means", keep - drop
            yield phase, s, "projection_after_means", arm("means") - drop
            r = np.stack([arm(f"drop_{i}") for i in range(len(SEEDS))])
            w = np.stack([arm(f"keep_{i}") for i in range(len(SEEDS))])
            yield phase, s, "random", r
            yield phase, s, "within_random", w
            yield phase, s, "excess", r - drop
            yield phase, s, "within_excess", w - keep
            yield phase, s, "random_restore_means", w - r
            yield phase, s, "adjusted_restore_means", (keep - drop) - (w - r)


def summarize(raw, draws=4000):
    rows, per_seed, obs = [], [], []
    for phase, s, key, delta in contrasts(raw):
        meta = dict(phase=phase, source=s, metric=key)
        if delta.ndim == 1:
            rows.append(dict(**meta, group="fixed"))
            obs.append(delta)
            continue
        for i, col in enumerate(delta):
            per_seed.append(dict(**meta, seed_base=SEEDS[i], points=100 * col.mean(),
                                 paired_se=100 * col.std(ddof=1) / np.sqrt(len(col))))
        for name, group in (("all6", delta), ("new5", delta[1:])):
            samples = 100 * group.mean(1)
            rows.append(dict(**meta, group=name, seed_sd=samples.std(ddof=1),
                             seed_min=samples.min(), seed_max=samples.max()))
            obs.append(group.mean(0))
    a = np.stack(obs, axis=1)
    n = len(a)
    rng = np.random.default_rng(4132)
    all_draws = []
    for i in range(0, draws, 100):
        count = min(100, draws - i)
        ids = rng.integers(n, size=(count, n)) + n * np.arange(count)[:, None]
        weights = np.bincount(ids.ravel(), minlength=count*n).reshape(count, n)
        all_draws.append(weights @ a)
    ci = np.percentile(np.concatenate(all_draws) * (100/n), [2.5, 97.5], axis=0)
    for j, row in enumerate(rows):
        row.update(points=100*a[:, j].mean(), paired_se=100*a[:, j].std(ddof=1)/np.sqrt(n),
                   lo=ci[0, j], hi=ci[1, j])
    return rows, per_seed


def probe_rows(folder, prior):
    with np.load(folder / "probes.npz") as z, np.load(prior / "probes.npz") as old:
        for s in SOURCES:
            for j in range(9, 12):
                for edit in ("project", "within"):
                    k = f"{s}_{j}_probe_{edit}"
                    values = z[k].astype(float)
                    if edit == "project":
                        np.testing.assert_array_equal(values, old[k])
                    if values.shape != (256, 3) or not np.all((values >= 0) & (values <= 100)):
                        raise ValueError(k)
                    record = dict(source=s, block=j, edit=edit)
                    for label, v in zip(("exact", "row", "col"), values.T):
                        record[label] = v.mean()
                        record[label + "_se"] = v.std(ddof=1)/16
                    yield record


def table(path, rows):
    cols = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=cols, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: round(float(v), 7) if isinstance(v, (float, np.floating)) else v
                             for k, v in row.items()})


def run(folder, prior, out):
    raw = load_bits(folder, prior)
    rows, seeds = summarize(raw)
    probes = list(probe_rows(folder, prior))
    out.mkdir(exist_ok=True, parents=True)
    table(out / "summary.csv", rows)
    table(out / "seeds.csv", seeds)
    table(out / "probes.csv", probes)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("folder", "prior", "out"):
        parser.add_argument(key, type=Path)
    run(**vars(parser.parse_args()))
