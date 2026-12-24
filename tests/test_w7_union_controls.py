"""Small CPU tests for the W7 control correction. No models or downloads."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "project_code" / "src"))
from experiments.rope import w7_union_controls as controls
from experiments.rope import w7_union_replay as audit


def test_draw_zero_gets_two_variants_and_later_clean_draws_stay_fixed():
    # The other axis contributes 2 and 6. Shared target 4 must still be matched.
    targets = [4, 1]
    union = {1, 2, 4, 6}
    previous = [[2, 3], [3, 5], [3, 6], [7, 0], [3, 7]]
    fire = np.arange(8)

    def fake_match(pos, freq, mass):
        if len(freq) == 8:
            assert pos == targets
            return previous
        # Targets come first, then the sorted complement of the full union.
        assert pos == [0, 1]
        np.testing.assert_array_equal(freq, [4, 1, 0, 3, 5, 7])
        np.testing.assert_array_equal(mass, freq + 10)
        return [[5, 3], [2, 5], [4, 2], [5, 4], [2, 3]]

    result = controls.select_draws(fake_match, targets, union, fire, fire + 10, previous)
    assert result == [[7, 3], [3, 5], [5, 0], [7, 0], [3, 7]]
    assert previous[0] == [2, 3]
    assert list(controls.affected(previous, union, "_top96_8x")) == [
        ("rand_matched_0_top96_8x", 0, False),
        ("rand_matched_0_err_top96_8x", 0, True),
        ("rand_matched_2_top96_8x", 2, False),
    ]


def test_do_not_rescore_clean_draw_zero_or_untouched_controls():
    draws = [[3], [4], [5], [6], [7]]
    assert list(controls.affected(draws, {1, 2}, "")) == []
    assert list(controls.affected(draws, {1, 5}, "")) == [("rand_matched_2", 2, False)]


def test_refuse_unreproduced_original_draws():
    f = np.ones(12)
    with pytest.raises(ValueError, match="replay original"):
        controls.select_draws(lambda *_: [[2]] * 5, [1], {1, 2}, f, f, [[3]] * 5)


def test_paired_estimates_use_source_differences():
    old = np.array([20.0, 60.0, 10.0])
    new = old + 7
    left = (new.mean(), new)
    right = (old.mean(), old)
    assert audit.paired(left, right, "placement") == (7.0, 0.0)
    # Pooled mIoU uncertainty uses the spread of paired bootstrap draws.
    delta, se = audit.paired((82, new), (70, old), "segmentation")
    assert (delta, se) == (12, 0)


def test_cross_axis_overshoot_and_draw_pairing():
    def data(x):
        values = np.asarray(x)
        return {"placement": {"tracking_pooled_y": values, "tracking_pooled_x": values}}

    controls = [(data([80, 90]), data([110, 100]))] * 5
    (row, _), (col, costs) = audit.pooled_rows("toy", "row", "sae", controls, data([50, 70]), False)
    assert row["same_axis"] and not col["same_axis"]
    assert col["control_change"] == 20
    assert col["absolute_error_change"] == -10
    assert col["control_minus_positional"] == 45
    assert col["change_se"] == pytest.approx(10)
    assert col["positional_error_minus_control"] == 35
    np.testing.assert_array_equal(costs, [[60, 30], [40, 30]])


def test_adjusted_specificity_keeps_source_pairing_and_reverses_axis_for_columns():
    row = np.array([[10, 30, 50], [20, 40, 60]])
    effects = {"row": row, "column": row - np.array([[7], [3]])}
    rows = audit.specificity_rows({("m", "s", "draw0_err", axis): effects for axis in controls.AXES})
    vertical, horizontal = rows
    assert vertical["target_minus_other_tracking_cost"] == 7
    assert horizontal["target_minus_other_tracking_cost"] == -7
    assert vertical["target_minus_other_absolute_error_cost"] == 3
    assert horizontal["target_minus_other_absolute_error_cost"] == -3
    assert vertical["paired_se"] == horizontal["error_paired_se"] == 0


def test_original_id_replay_excludes_the_union_without_reindexing():
    stats = np.arange(60, dtype=float).reshape(30, 2)
    excluded = {1, 2, 3, 5, 12, 26, 29}
    draws = audit.masked_draws(stats, [1, 12, 29], excluded)
    assert draws == audit.masked_draws(stats, [1, 12, 29], excluded)
    assert len(draws) == 5
    assert all(len(set(draw)) == 3 and not excluded.intersection(draw) for draw in draws)


def test_frozen_inventory_from_pr18():
    replacements = plain = preserved = kept = 0
    for model in controls.MODELS:
        source = controls.sources(model)
        for tag, suffix in zip(controls.SAES, controls.SUFFIX):
            union = set(source["both"]["saes"][tag]["positional_features"])
            assert list(controls.affected(source["both"]["saes"][tag]["matched_draws"], union, suffix)) == []
            for axis in controls.AXES:
                old = source[axis]["saes"][tag]["matched_draws"]
                edited = list(controls.affected(old, union, suffix))
                assert all(name in source[axis]["conditions"] for name, _, _ in edited)
                plain += sum(not e for _, _, e in edited)
                preserved += sum(e for _, _, e in edited)
                kept += sum(not union.intersection(draw) for draw in old)
                replacements += len(edited)
    assert (replacements, plain, preserved, kept) == (233, 193, 40, 7)
