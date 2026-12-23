"""Synthetic checks for projection directions, seed pairing and the rescue contrast."""
from pathlib import Path
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "project_code/src"))
from experiments.rope.p4_offsets import seed_run as gpu, seed_report as report


def test_within_preserves_slot_means_and_reuses_projected_deviations():
    x = torch.randn(37, 13, 16, generator=torch.Generator().manual_seed(2))
    e = gpu.fit_edit(x, 4132)
    for u in (e.basis, e.random):
        full, within = gpu.projected(x, e.mean, u)
        torch.testing.assert_close(within.mean(0), e.mean)
        torch.testing.assert_close(full.mean(0), e.mean.mean(0).expand_as(e.mean))
        torch.testing.assert_close(within - (e.mean - e.mean.mean(0)), full)
        torch.testing.assert_close(within - e.mean, full - e.mean.mean(0))
        assert ((within - e.mean) @ u).abs().max() < 1e-5
        # Even on new inputs, these components carry a fixed per-slot fingerprint.
        held = torch.randn(4, 13, 16, generator=torch.Generator().manual_seed(19))
        erased, kept = gpu.projected(held, e.mean, u)
        torch.testing.assert_close(kept @ u, (e.mean @ u).expand(4, -1, -1))
        torch.testing.assert_close(erased @ u, (e.mean.mean(0) @ u).expand(4, 13, -1))
    for name, basis in (("project", e.basis), ("random", e.random)):
        full, _ = gpu.projected(x, e.mean, basis)
        torch.testing.assert_close(full, e.apply(x, name), atol=0, rtol=0)


def test_six_distinct_matched_draws():
    assert report.SEEDS == gpu.SEEDS
    assert len({s+j for s in gpu.SEEDS for j in range(3)}) == 18
    e = gpu.fit_edit(torch.randn(8, 8, 16), 4132)
    bases = [gpu.basis_like(e.basis, seed) for seed in gpu.SEEDS]
    torch.testing.assert_close(bases[0], e.random, atol=0, rtol=0)
    for i, u in enumerate(bases):
        assert u.shape == e.basis.shape
        torch.testing.assert_close(u.T @ u, torch.eye(u.shape[1]))
        assert all(not torch.allclose(u @ u.T, v @ v.T) for v in bases[:i])


def test_image_pairing_seed_spread_and_mean_restoration():
    bits = {}
    n = 100
    for s in report.SOURCES:
        for phase in ("off", "on"):
            prefix = s + "_" + phase + "_"
            for key in ("raw", "means", "drop_target", "keep_target"):
                bits[prefix + key] = np.zeros(n)
            for i in range(6):
                for mode in ("drop", "keep"):
                    bits[prefix + mode + "_" + str(i)] = np.zeros(n)
    bits["patches_off_keep_target"][:2] = 1
    for i in range(6):
        bits["patches_off_drop_" + str(i)][:10+i] = 1
        bits["none_off_drop_" + str(i)][:10] = 1
        bits["patches_off_keep_" + str(i)][:10+i] = 1
    rows, per_seed = report.summarize(bits, draws=12)
    def get(name, group, source="patches"):
        return next(r for r in rows if r["phase"] == "off" and r["metric"] == name
                    and r["group"] == group and r["source"] == source)
    excess = get("excess", "all6")
    assert excess["points"] == pytest.approx(12.5)
    assert get("excess", "new5")["points"] == pytest.approx(13.)
    assert excess["seed_sd"] == pytest.approx(np.std(np.arange(6), ddof=1))
    assert get("excess", "all6", "rescue")["points"] == pytest.approx(2.5)
    assert get("restore_means", "fixed")["points"] == pytest.approx(2.)
    assert get("adjusted_restore_means", "all6")["points"] == pytest.approx(2.)
    a = np.stack([bits["patches_off_drop_" + str(i)] for i in range(6)])
    assert excess["paired_se"] == pytest.approx(a.mean(0).std(ddof=1)*10)
    assert len(per_seed) == 2*5*6*6
