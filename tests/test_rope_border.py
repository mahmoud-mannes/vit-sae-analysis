"""Synthetic CPU controls. No pretrained weights, downloads or private images."""

import sys
from pathlib import Path

import pytest
import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "project_code/src"))
from experiments.rope.p4_offsets.border import core, placement


def test_unrotated_mass_and_reverse_are_bias_independent():
    q, k, v = torch.randn(3, 2, 3, 18, 8)
    w = (q @ k.transpose(-2, -1) / 8**0.5).softmax(-1)
    start, rows, gate, _ = core.decompose(q, k, v, torch.randn(3, 17, 17) * 10)
    torch.testing.assert_close(start, w[:, :, :1] @ v)
    torch.testing.assert_close(gate, w[:, :, 1:, :1])
    no_bias = core.decompose(q, k, v, None)[1]
    torch.testing.assert_close(no_bias, (w @ v)[:, :, 1:])
    assert not torch.allclose(no_bias, rows)


def test_joint_permutation_and_constant_values():
    q, k, v = torch.randn(3, 4, 2, 12, 8)
    b = torch.randn(2, 11, 11)
    p = torch.randperm(11)
    ix = torch.cat((p.new_zeros(1), p + 1))
    cls, rows, *_ = core.decompose(q, k, v, b)
    other = core.decompose(q[:, :, ix], k[:, :, ix], v[:, :, ix], b[:, p][:, :, p])
    torch.testing.assert_close(cls, other[0])
    torch.testing.assert_close(rows[:, :, p], other[1])
    same = v[:, :, :1].expand_as(v)
    torch.testing.assert_close(core.decompose(q, k, same, b)[1], same[:, :, 1:])


@pytest.mark.parametrize("axis", [0, 1])
def test_reflection_displacement_and_zero(axis):
    t = torch.randn(2, 3, 27)
    i = torch.arange(196).view(14, 14).flip(axis).flatten()
    b = core.lookup(t, "both")
    torch.testing.assert_close(core.reflected(t, axis), b[:, i][:, :, i])
    torch.testing.assert_close(
        core.reflected(t, axis).diagonal(dim1=1, dim2=2), b.diagonal(dim1=1, dim2=2)
    )


def test_translation_bands_and_opposite_donor():
    z = placement.images(torch.randn(3, 3, 224, 224), 0)
    torch.testing.assert_close(z[::2, :, 32:160], z[1::2, :, 64:192])
    blocks = F.unfold(z, 16, stride=16)
    torch.testing.assert_close(
        blocks.sum(1).sort(-1).values[::2], blocks.sum(1).sort(-1).values[1::2]
    )
    source = torch.randn(6, 197, 8)
    hit = torch.randn_like(source)
    for k in ("inner", "outer", "opposite"):
        donor, ids = placement.donor_inputs(source, hit, k)
        assert len(ids.unique()) == 28 and not blocks[:, :, ids].any()
        changed = core.replace(hit, donor, ids)
        assert torch.equal(changed[:, 0], hit[:, 0])
        assert (changed != hit).any(-1).sum() == 28 * len(source)
        expected = source[1 if k == "opposite" else 0, ids + 1]
        torch.testing.assert_close(changed[0, ids + 1], expected)
    assert not set(core.sites("inner", "cpu").tolist()) & set(
        core.sites("outer", "cpu").tolist()
    )


def test_head_matching_attenuates_larger_arm():
    x = torch.tensor([1.0, 2.0, 0.0, 0.0])
    y = torch.tensor([0.1, 3.0, 2.0, 0.0])
    a, b = core.match(x, y)
    torch.testing.assert_close(x * a, y * b)
    assert torch.all((0 <= a) & (a <= 1) & (0 <= b) & (b <= 1))


def test_factorial_prefix_reproduces_both_endpoints():
    from experiments.rope.p4_offsets.attention import combine
    from experiments.rope.p4_offsets.border.split import mix

    torch.manual_seed(19)
    q, k, v = torch.randn(3, 2, 3, 197, 64)
    theta = torch.randn(196, 32).repeat_interleave(2, -1)
    r = torch.cat([theta.sin(), theta.cos()], -1)
    bias = torch.randn(3, 196, 196)
    prefix, patches, *_ = core.decompose(q, k, v, bias)
    torch.testing.assert_close(
        mix(q, k, v, r, bias, "off"), torch.cat([prefix, patches], 2)
    )
    torch.testing.assert_close(
        mix(q, k, v, r, bias, "czr"), combine(q, k, v, r, bias, [0, 1, 2])
    )
    z = mix(q, k, v, r, bias, "z")
    torch.testing.assert_close(z[:, :, :1], prefix)
    assert not torch.allclose(z[:, :, 1:], patches)
    rev = mix(q, k, v, r, bias, "r")
    torch.testing.assert_close(rev[:, :, 1:], patches)


def test_signed_displacement_and_no_false_rescue():
    import numpy as np
    from experiments.rope.p4_offsets.border import report

    y = np.zeros((768, 2, 3, 2))
    y[:, 1, 0, 0] = 2 / 14
    np.testing.assert_allclose(report.movement(y), 100)
    np.testing.assert_allclose(report.movement(y[:, ::-1]), -100)
    p = {
        key: {"above_3se": key.startswith("tables")}
        for key in (
            "floor_vs_chance",
            "column_vs_chance",
            "tables_vs_chance",
            "tables_vs_column",
        )
    }
    good = {k: {"above_3se": True} for k in (*report.REQUIRED, "specificity")}
    checks = {"tables": good, "native": good}
    assert report.decision(p, checks, 0, [1.01])["full_boundary_claim"]
    assert not report.decision(p, checks, 0, [1.06])["full_boundary_claim"]
    good["rescue_gain"]["above_3se"] = False
    assert not report.decision(p, checks, 0, [1.01])["functional_tests_pass"]


def test_matched_contrasts_have_expected_signs():
    from collections import defaultdict

    import numpy as np
    from experiments.rope.p4_offsets.border import report

    row = defaultdict(lambda: np.array([0.0]))
    row.update(
        y_clean=15.0,
        y_row_inner=11.0,
        y_row_outer=6.0,
        b8_outer=4.0,
        b8_inner=3.0,
        b8_opposite=1.0,
        y_row=5.0,
    )
    result = report.differences(row)
    assert result["edge_minus_inner_cost"] == 5.0
    assert result["rescue_over_inner"] == 1.0
    assert result["rescue_over_opposite"] == 3.0
    assert result["rescue_gain"] == -1.0


def test_exploratory_contrasts_pair_by_source():
    import numpy as np
    from experiments.rope.p4_offsets.border import report

    x = np.arange(10, dtype=float)
    arms = {name: x.copy() for name in report.SPLIT}
    for name, shift in (("c", 2), ("z", 3), ("r", 1), ("cz", 7)):
        arms[name] += shift
    results = report.compare(arms)
    for name, mean in (("gate_gain", 7), ("gate_vs_reverse", 6), ("gate_interaction", 2)):
        assert results[name]["mean"] == mean
        assert results[name]["se"] == 0


def test_middle_control_is_symmetric_and_blank_for_both_placements():
    from experiments.rope.p4_offsets.border.middle import validate

    groups = validate()
    coords = {divmod(k, 14) for k in groups["inner"]}
    assert len(coords) == 28
    assert all(3 <= i <= 10 and j in (1, 2, 11, 12) for i, j in coords)
    assert coords == {(13 - i, j) for i, j in coords}
    assert coords == {(i, 13 - j) for i, j in coords}
    assert groups["outer"] == [*range(14), *range(182, 196)]


def test_revised_probe_keeps_matched_images_and_intact_reference(tmp_path):
    import numpy as np
    from experiments.rope.p4_offsets.border import revised_report as r

    folder = tmp_path / "probe"
    folder.mkdir()
    (folder / "manifest.json").write_text('{"stage":"per_condition"}')
    x = np.arange(1000)[:, None] % 11 + np.ones((1000, 3), dtype=int)
    for arm in r.report.ARMS:
        counts = x + (arm == "tables")
        np.savez(folder / arm, counts=counts, frozen=x, epochs=np.ones(3))
    rows = {(v["stage"], v["arm"], v["metric"]): v for v in r.probe_rows(tmp_path)}
    gain = rows["refit_minus_frozen", "tables", "row"]
    assert gain["mean"] == pytest.approx(100 / 196)
    assert gain["se"] == pytest.approx(0, abs=1e-12)
    np.savez(folder / "baseline", counts=x + 1, frozen=x, epochs=np.ones(3))
    with pytest.raises(AssertionError):
        list(r.probe_rows(tmp_path))


def test_middle_diagnostics_use_impaired_baseline(tmp_path):
    import numpy as np
    from experiments.rope.p4_offsets.border import revised_report as r

    for stage in ("tables", "native"):
        (tmp_path / stage).mkdir()
        for arm, y in (("y_row", -3), ("b8_inner", -2), ("matched_inner", -1)):
            pred = np.zeros((768, 2, 3, 2))
            pred[:, 1, 0, 0] = y / 700
            np.savez(tmp_path / stage / f"{arm}.npz", pred=pred)
    rows = list(r.middle_diagnostics(tmp_path))
    assert [v["mean"] for v in rows] == pytest.approx([1, 2, 1, 2])
