"""Train linear probes separately in each condition. Never adapt a task head."""
import sys
from pathlib import Path

import numpy as np
import torch

from ..attention import intervention
from ..protocol import SEED
from ..run import checkpoint, digest, save_json
from ..spatial import features, load
from .core import Controller
from .probe import HERE, OLD, arrays, audit, main, manifest, tables
from .report import ARMS


def run(name, work, output):
    sys.path.insert(0, str(OLD))
    import coords

    ref = HERE / "references" / name
    folder = output / name / "probe"
    base = manifest(
        folder, ref, "per_condition",
        [Path(__file__), HERE / "probe.py", HERE / "REVISION.md",
         HERE / "report.py", OLD / "coords.py"],
    )
    m, test, train = load(work / "inputs", name)
    if digest(test) != base["test"] or digest(train) != base["training"]:
        raise ValueError("Probe split mismatch")
    frozen = arrays(ref / "probe_weights.npz")
    fixed = tables(ref)
    save_json(folder / "audit.json", audit(m, name, test, fixed))

    def measure(arm):
        ctx = (
            intervention(m, name, arm, fixed)
            if arm in ("baseline", "floor", "intact_both")
            else Controller(m, name, fixed, arm).active()
        )
        with ctx:
            fit = features(m, train, 917412)
            state, info = coords.train(fit, 0)
            del fit
            x = features(m, test, SEED)
            return dict(
                counts=coords.score(x, state),
                frozen=coords.score(x, frozen),
                epochs=np.array(info["epoch"]),
                validation=np.array(info["val"]),
                **{k: v.detach().cpu().numpy() for k, v in state.items()},
            )

    summary = {}
    for arm in ARMS:
        row = checkpoint(folder, arm, lambda arm=arm: measure(arm))
        if arm in ("baseline", "floor", "intact_both"):
            with np.load(ref / f"probe_{arm}.npz") as old:
                np.testing.assert_array_equal(row["frozen"], old["counts"])
        if arm == "baseline":
            np.testing.assert_array_equal(row["counts"], row["frozen"])
        summary[arm] = {}
        for key in ("counts", "frozen"):
            n = row[key]
            if n.shape != (1000, 3) or np.max(n) > 196:
                raise ValueError("Invalid counts")
            summary[arm][key] = (100 * n.mean(0) / 196).tolist()
        print(name, arm, np.round(summary[arm]["counts"], 4),
              "frozen", np.round(summary[arm]["frozen"], 4), flush=True)
    save_json(folder / "summary.json", summary)


if __name__ == "__main__":
    main(run)
