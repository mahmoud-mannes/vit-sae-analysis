"""Fresh-process replay of seed 0 and cross-check against normal timm forward calls."""

import numpy as np
import torch
import torch.nn.functional as F

import coords
import rb7_eval
from recovery_common import ROOT, TOP, embed, images, model, save, setup
from intervene import early, edit, late


@torch.no_grad()
def check_adapter(m, x, name):
    errors = []
    for size in (224, 320, 448):
        batch = F.interpolate(
            x[:4].cuda(), size=(size, size), mode="bilinear", align_corners=False
        )
        start, rope = embed(m, batch)
        initial = m(batch)
        for window in ("recover", "intact"):
            z = early(m, start, rope, window == "recover")
            for axis in ("row", "col"):
                for key in ("clean", "none", "m", "cz", "czm"):
                    with edit(
                        m, TOP[name] if key != "clean" else {}, "keep_" + key, axis
                    ):
                        ref = late(m, z, rope)
                        ref_features = late(m, z, rope, probe=True)
                    observed = []
                    handle = m.blocks[11].norm1.register_forward_hook(
                        lambda mod, args, output: observed.append(output[:, 1:])
                    )
                    try:
                        with rb7_eval.routing(m, name, key, window, axis):
                            logits = m(batch)
                    finally:
                        handle.remove()
                    assert len(observed) == 1
                    for result, expected in [
                        (logits, ref),
                        (observed[0], ref_features),
                    ]:
                        error = float((result - expected).norm() / expected.norm())
                        assert error < 1e-5, (size, window, axis, key, error)
                        errors.append(error)
        try:
            with rb7_eval.routing(m, name, "m"):
                raise ArithmeticError("test cleanup")
        except ArithmeticError:
            pass
        assert torch.equal(m(batch), initial)
    return {"comparisons": len(errors), "max_error": max(errors)}


def run(name):
    m, tf = model(name)
    data = images(tf, 6072, 1000, 50)
    checks = {"external": check_adapter(m, data[0][0], name)}
    cache = coords.permute_cache(m, data, True, 917412)
    folder = coords.OUT / name / "recover"
    for arm in ("clean", "m", "cz"):
        x = coords.features(m, name, cache, arm)
        state, log = coords.train(x[:800], 0)
        if arm == "clean":
            clean = state
            stored = coords.load_state(folder / "weights_clean_0.npz")
            assert all(torch.equal(state[k], stored[k]) for k in state)
        with np.load(folder / (arm + ".npz")) as archive:
            for readout, probe in (("frozen", clean), ("refit", state)):
                got = coords.score(x[800:], probe)
                key = arm + "_" + readout
                checks[key] = int(np.count_nonzero(got != archive[readout][0]))
                assert checks[key] == 0
        print(name, arm, log, flush=True)
    save(ROOT / "audit_followup" / (name + ".json"), checks)
    print(name, checks, flush=True)


if __name__ == "__main__":
    setup()
    for checkpoint in ("small", "base"):
        run(checkpoint)
