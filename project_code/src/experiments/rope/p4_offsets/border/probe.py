"""Replay 1,000 shuffled images and frozen coordinate probes with no phase cues."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

from .. import environment
from ..attention import MODELS, intervention
from ..protocol import SEED
from ..run import checkpoint, digest, lock_run, save_json
from ..spatial import features, load, sha
from .core import Controller

HERE = Path(__file__).resolve().parent
OLD = HERE.parents[1] / "routing_recovery"


def arrays(path):
    with np.load(path, allow_pickle=False) as data:
        return {k: torch.as_tensor(t, device="cuda") for k, t in data.items()}


def tables(ref):
    return {int(i): t for i, t in arrays(ref / "tables_intact.npz").items()}


def manifest(folder, ref, stage, files):
    status = environment.inspect()
    if status["mismatches"]:
        raise RuntimeError(status)
    base = json.loads((ref / "manifest.json").read_text())
    if base["env"] != status["loaded"]:
        raise RuntimeError("environment drift")
    deps = [
        *files,
        HERE / "core.py",
        HERE / "PROTOCOL.md",
        HERE / "READING.md",
        *HERE.parent.glob("*.py"),
        *ref.glob("*"),
    ]
    lock_run(
        folder,
        {
            "stage": stage,
            "name": ref.name,
            "env": status["loaded"],
            "inputs": base["inputs"],
            "hashes": {
                str(i) + "_" + p.name: sha(p) for i, p in enumerate(deps_sorted(deps))
            },
        },
    )
    return base


def deps_sorted(files):
    return sorted(set(files), key=lambda path: path.as_posix())


@torch.no_grad()
def audit(m, name, data, fixed):
    x = data[0][:4].cuda()

    def forward(mode):
        with Controller(m, name, fixed, mode).active():
            return m(x)

    normal = m(x)
    with intervention(m, name, "floor"):
        off = m(x)

    def rel(y, z):
        e = float((y - z).norm() / z.norm())
        if e >= 1e-4:
            raise RuntimeError(f"Forward mismatch: {e}")
        return e

    errors = {
        "native": rel(forward("native"), normal),
        "zero": rel(forward("zero"), off),
    }
    # Relabel patch inputs and both axes of the bias together. Readout must permute.
    z, r = m._pos_embed(m.patch_embed(x))
    z = m.norm_pre(z)
    p = torch.randperm(196, generator=torch.Generator().manual_seed(557)).cuda()
    index = torch.cat((p.new_zeros(1), p + 1))
    c = Controller(m, name, fixed, "tables")
    with c.active():

        def stack(y):
            for block in m.blocks:
                y = block(y, rope=r)
            return y

        y = stack(z)
        c.bias = {i: t[:, p][:, :, p] for i, t in c.bias.items()}
        errors["joint_permutation"] = rel(stack(z[:, index]), y[:, index])
    return errors


@torch.no_grad()
def run(name, work, output):
    sys.path.insert(0, str(OLD))
    import coords

    ref = HERE / "references" / name
    folder = output / name / "probe"
    base = manifest(folder, ref, "shuffled", [Path(__file__), OLD / "coords.py"])
    m, data, train = load(work / "inputs", name)
    del train
    if digest(data) != base["test"]:
        raise ValueError("Shuffled input mismatch")
    weights = arrays(ref / "probe_weights.npz")
    fixed = tables(ref)
    save_json(folder / "audit.json", audit(m, name, data, fixed))

    def score(arm):
        ctx = (
            intervention(m, name, arm, fixed)
            if arm in ("baseline", "floor", "intact_both")
            else Controller(m, name, fixed, arm).active()
        )
        with ctx:
            f = features(m, data, SEED)
            counts = coords.score(f, weights)
        if counts.shape != (1000, 3):
            raise ValueError("Probe shape")
        return {"counts": counts}

    rows = {}
    for arm in ("baseline", "floor", "intact_both", "zero", "column", "tables"):
        counts = checkpoint(folder, arm, lambda arm=arm: score(arm))["counts"]
        if arm in ("baseline", "floor", "intact_both"):
            with np.load(ref / ("probe_" + arm + ".npz")) as old:
                np.testing.assert_array_equal(counts, old["counts"])
        rows[arm] = (counts.mean(0) * 100 / 196).tolist()
        print(name, arm, np.round(rows[arm], 5), flush=True)
    if np.max(np.abs(np.subtract(rows["zero"], rows["floor"]))) > 0.01:
        raise RuntimeError("Zero table failed")
    save_json(folder / "summary.json", rows)


def main(fn):
    parser = argparse.ArgumentParser()
    parser.add_argument("name", choices=MODELS)
    parser.add_argument("--work", type=Path, default=Path("work"))
    parser.add_argument("--output", type=Path, default=Path("out"))
    args = parser.parse_args()
    torch.manual_seed(SEED)
    fn(**vars(args))


if __name__ == "__main__":
    main(run)
