"""Endpoint, reconstruction and threshold tests with no external data."""
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "project_code/src"))
from experiments.rope.p4_offsets import slot_report as report
from experiments.rope.p4_offsets import slot_swap as swap


def test_reconstruction_and_cls_direction():
    g = torch.Generator().manual_seed(5)
    a, b = torch.randn(2, 3, 197, 768, generator=g)
    shifts = torch.randn(2, 196, 768, generator=g, dtype=torch.float64)
    arms = dict(swap.edits(a, b, shifts, torch.arange(195, -1, -1)))
    assert set(arms) == set(report.ARMS)
    for k, z in arms.items():
        donor = a if k in ("cls", "window", "means_clean_cls", "remainder_clean_cls") else b
        torch.testing.assert_close(z[:, 0], donor[:, 0])
    torch.testing.assert_close(arms["means"] + arms["remainder"] - b, arms["patches"])
    torch.testing.assert_close(arms["shared"] + arms["slot_only"] - b, arms["means"])
    torch.testing.assert_close(arms["patches"][:, 1:], a[:, 1:])
    torch.testing.assert_close(arms["cls"][:, 1:], b[:, 1:])
    torch.testing.assert_close(arms["means"][:, 1:] - b[:, 1:],
                               shifts.mean(0).float().expand_as(b[:, 1:]))
    torch.testing.assert_close(arms["other_image"][:, 1:], arms["remainder"][:, 1:].roll(1, 0))


def test_strict_mean_threshold():
    assert report.decision(30, 20, 2) == "pass"
    assert report.decision(30, 20, 3) == "fail"
    assert report.decision(30, 19, -2) == "fail"
    assert report.decision(0, 0, 0) == "undefined"


def test_shared_denominator_and_pairing():
    base = np.arange(5000) < 1000
    bits = {k: base for k in report.ARMS}
    bits.update(window=np.arange(5000) < 4000, remainder=np.arange(5000) < 3000)
    rows, summary = report.analyze(bits, draws=15)
    assert summary["reading"] == "pass"
    assert summary["gap_pp"] == 60
    assert rows[3]["recovered_pct"] == pytest.approx(200/3)
    assert rows[0]["lo_pct"] == rows[0]["hi_pct"] == 100
    assert rows[2]["se_pp"] == 0
    bits["means"] = np.full(5000, 2)
    with pytest.raises(ValueError):
        report.analyze(bits, draws=10)
