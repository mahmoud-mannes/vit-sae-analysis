"""The rebuilding-heads run on a tiny random model, and its statistics against RB-7. No downloads, CPU only."""

import json
import os
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from test_dense_prediction import data  # noqa: E402, F401
from test_scenes import scene  # noqa: E402

from dense_prediction import backbones, fit_heads, run_heads, scenes, suite, tables  # noqa: E402

MODELS = list(run_heads.NAMED)
RB7 = json.loads(next(run_heads.ROPE_RUNS.glob("rb7/rb7_all_*.json")).read_text())["analysis"]["d"]


@pytest.fixture(scope="module")
def backbone():
    """Twelve heads, twelve blocks, like naver ViT-B."""
    from timm.models.eva import Eva

    torch.manual_seed(5)
    model = Eva(img_size=224, patch_size=16, embed_dim=96, depth=12, num_heads=12, num_classes=10,
                use_rot_pos_emb=True, use_abs_pos_emb=False, dynamic_img_size=True)
    for key, weight in model.named_parameters():
        if "attn" in key and weight.dim() == 2:
            torch.nn.init.normal_(weight, std=0.1)
    return backbones.Backbone("naver", model, "timm", "rope", (0.5,) * 3, (0.5,) * 3)


@pytest.fixture(scope="module")
def ade():
    rng = np.random.default_rng(0)
    pairs = {part: [scene(rng, 224, side) for _ in range(n)] for part, n, side in (("train", 8, 224), ("val", 5, 448))}
    return scenes.Scenes(*({part: np.stack([p[i] for p in found]) for part, found in pairs.items()} for i in (0, 1)))


@pytest.fixture(scope="module")
def used(backbone, data, ade):  # noqa: F811
    return {"frozen": fit_heads(backbone, data, batch_size=8), "from_6": fit_heads(backbone, data, "from_6", 8),
            "ade": scenes.fit_head(backbone, ade, batch_size=4)}


@pytest.mark.parametrize("index, name", list(enumerate(MODELS)))
def test_arms_are_the_ones_of_rb7(index, name):
    todo, known = run_heads.arms(name), run_heads.published(name)
    singles = [a for a in todo if a.startswith("s_")]
    heads = {"naver": 12, "small": 6, "reg1_gap": 12}[name]
    assert len(singles) == 5 * heads and set(known["ssdc"]) == set(singles) and set(singles) < set(known["top1"])
    # The top six are the costliest by SSDC at block 11 (RB-2's rule).
    best = sorted(singles, key=lambda a: -known["ssdc"][a])[:6]
    assert sorted(best) == sorted(run_heads.single(b, h) for b, chosen in todo["top6"].items() for h in chosen)
    # The random sets are RB-7's draw: same seed, same number of heads per block, all different.
    rng, sets = np.random.default_rng(20261109 + index), []
    while len(sets) < 48:
        chosen = {b: sorted(rng.choice(heads, len(todo["top6"][b]), replace=False).tolist()) for b in sorted(todo["top6"])}
        if chosen != {b: todo["top6"][b] for b in chosen} and chosen not in sets:
            sets.append(chosen)
    assert [todo[f"null{i:02d}"] for i in range(48)] == sets and len(todo) == 50 + len(singles)
    assert run_heads.single(*run_heads.NAMED[name]) in singles
    assert set(known["axis"]) & set(singles) == set(known["axis"])


@pytest.mark.parametrize("name", MODELS)
def test_the_statistics_repeat_rb7_on_top1(name):
    """Give the analysis RB-7's own top-1 costs and it should return RB-7's published reading."""
    known = run_heads.published(name)
    todo = [a for a in run_heads.arms(name) if a != "window"]
    costs = {m: {a: (known["top1"][a], 0.1) for a in todo} for m in run_heads.MEASURES}
    scores = {m: {"window": (50.0, 0.1)} for m in run_heads.MEASURES}
    moves = {k: {a: np.full(4, 50.0) + np.arange(4) for a in ("window", *todo)} for k in ("rows", "columns")}
    found = run_heads.read(name, scores, costs, moves, known, {"pets_miou": (10, 0.1), "ade_miou": (10, 0.1)})
    row, theirs = found["measures"]["pets_miou"], RB7[name]
    assert row["top6"]["sets_below"] == theirs["top1"]["n_below"]
    assert row["top6"]["verdict"] == theirs["top1"]["verdict"].lower()
    assert row["top6"]["null_max"] == pytest.approx(theirs["top1"]["null_max"], abs=1e-6)
    ssdc = row["single_heads"]["ssdc"]
    assert ssdc["rho"] == pytest.approx(theirs["ssdc_vs_top1"]["pooled_rho"], abs=0.01)
    assert ssdc["within_blocks"]["rho"] == pytest.approx(theirs["ssdc_vs_top1"]["within_block_mean_rho"], abs=0.02)
    assert ssdc["within_blocks"]["p"] == pytest.approx(theirs["ssdc_vs_top1"]["within_block_p"], abs=0.01)
    assert row["single_heads"]["top1"]["rho"] == pytest.approx(1) and row["sets_against_top1"] == pytest.approx(1)
    assert row["named_head"]["rank"] == 1 and found["overall"] == "carries over"


def test_ranks_against_scipy():
    from scipy import stats

    rng = np.random.default_rng(1)
    for _ in range(5):
        x, y = rng.integers(0, 6, (2, 20))
        assert np.array_equal(run_heads._ranks(x), stats.rankdata(x))
        assert run_heads.spearman(x, y) == pytest.approx(stats.spearmanr(x, y)[0])
    blocks, x, flat = np.repeat([6, 7], 8), rng.normal(size=16), np.zeros(16)
    assert np.isnan([*run_heads.within_blocks(blocks, x, flat, 20).values()]).all()
    half = np.where(blocks == 6, x, 0)  # only block 6 says anything
    found = run_heads.within_blocks(blocks, x, half, 200)
    assert found["rho"] == pytest.approx(1) and found["p"] == pytest.approx(1 / 201)


def test_every_arm_equals_the_suite(backbone, data, ade, used):  # noqa: F811
    todo = {k: v for k, v in run_heads.arms("naver").items() if k in ("window", "top6", "null03", "s_b6_h6", "s_b10_h2")}
    heads = {k: used[k] for k in ("frozen", "from_6")}
    found = run_heads.score_pets(backbone, data, todo, heads, batch_size=8)
    scene_counts = run_heads.score_scenes(backbone, ade, todo, used["ade"], batch_size=4)
    seen = []
    for i, chosen in enumerate(todo.values()):
        edit = lambda model, chosen=chosen: backbones.heads_off(backbone, chosen)  # noqa: E731
        whole = suite.predict(backbone, data, list(heads.values()), ("segmentation", "placement"), edit, batch_size=8)
        for h, output in enumerate(whole):
            assert np.array_equal(found["confusion"][i, h], output["segmentation"]["confusion"])
            assert np.array_equal(found["segmentation_rows"], output["segmentation"]["rows"])
            mine = run_heads.placement_outputs(found, h, i)
            assert np.array_equal(mine["prediction"], output["placement"]["prediction"])
            assert np.array_equal(mine["target"], output["placement"]["target"])
            assert mine["shift"] == output["placement"]["shift"]
        assert np.array_equal(scene_counts["counts"][i], scenes.predict(backbone, ade, used["ade"], edit, batch_size=4)["counts"])
        seen.append(found["prediction"][i])
    assert all(not np.array_equal(seen[0], other) for other in seen[1:])  # every edit reaches the head
    same = suite.predict(backbone, data, used["frozen"], ("segmentation",), "from_6", batch_size=8)["segmentation"]
    assert np.array_equal(found["confusion"][0, 0], same["confusion"])


def test_reading_rules():
    known = run_heads.published("naver")
    todo = [a for a in run_heads.arms("naver") if a != "window"]
    rng = np.random.default_rng(0)

    def result(six, singles, window=50.0):
        cost = {a: (float(i) / 100, 0.1) for i, a in enumerate(a for a in todo if a.startswith("null"))}  # 0 to 0.47
        cost.update({a: (singles(a), 0.1) for a in todo if a.startswith("s_")}, top6=(six, 0.1))
        costs = {m: cost for m in run_heads.MEASURES}
        scores = {m: {"window": (window, 0.1)} for m in run_heads.MEASURES}
        moves = {k: {a: 50 + rng.normal(size=60) for a in ("window", *todo)} for k in ("rows", "columns")}
        moves["rows"]["s_b6_h6"] = 0.6 * moves["rows"]["window"]  # a row head that loses rows
        moves["rows"]["s_b6_h4"] = 0.6 * moves["rows"]["window"]  # a column head that loses rows
        return run_heads.read("naver", scores, costs, moves, known, {"pets_miou": (30, 0.1), "ade_miou": (30, 0.1)})

    strong = result(1.0, lambda a: known["ssdc"][a])
    assert strong["overall"] == "carries over"
    row = strong["measures"]["rows"]
    assert row["top6"]["verdict"] == "holds" and row["tracks_ssdc"] is True and row["named_head"]["keeps_rank"] is True
    assert strong["axes"]["s_b6_h6"]["keeps"] and not strong["axes"]["s_b6_h4"]["keeps"]
    assert strong["axes"]["s_b6_h6"]["rows_lost"] == pytest.approx(0.4)
    assert result(0.455, lambda a: 0.0)["measures"]["rows"]["top6"]["verdict"] == "holds at 95%"  # beats 46 of 48
    weak = result(0.445, lambda a: -known["ssdc"][a])  # beats 45
    assert weak["overall"] == "does not carry over"
    assert weak["measures"]["rows"]["tracks_ssdc"] is False and weak["measures"]["rows"]["named_head"]["rank"] == 60
    blind = result(1.0, lambda a: known["ssdc"][a], window=20.0)  # below 25% tracking, and mIoU below no position
    assert blind["overall"] == blind["axes"] == blind["measures"]["rows"]["top6"]["verdict"] == "not usable"


def test_runner_from_start_to_finish(backbone, data, ade, used, tmp_path, monkeypatch, capsys):  # noqa: F811
    loads = []
    monkeypatch.setattr(run_heads, "load_backbone", lambda name: loads.append(name) or backbone)
    monkeypatch.setattr(run_heads, "load_heads", lambda name: used["frozen"])
    monkeypatch.setattr(run_heads.scenes, "load_head", lambda name: used["ade"])
    monkeypatch.setattr(run_heads, "PERMUTATIONS", 50)
    monkeypatch.setattr(run_heads.pets, "load", lambda root: data)
    monkeypatch.setattr(run_heads.scenes, "load", lambda root: ade)
    real = run_heads.run
    monkeypatch.setattr(run_heads, "run", lambda *a: real(*a, batch_size=8, limit=6))
    call = ["run_heads", "--models", "naver", "--out", str(tmp_path)]
    monkeypatch.setattr(sys, "argv", call)
    run_heads.main()
    out = capsys.readouterr().out
    assert "FAIL" not in out and "PASS short path equals" in out and "pets done" in out
    path = tmp_path / "naver_heads.json"
    record = json.loads(path.read_text())
    assert len(record["arms"]) == 110 and set(run_heads.MEASURES) <= set(record["costs"])
    assert all(len(cost) == 109 for cost in record["costs"].values())
    for measure, cost in record["costs"].items():
        sign = -1 if measure.endswith("error") else 1
        gap = record["scores"][measure]["window"][0] - record["scores"][measure]["top6"][0]
        assert cost["top6"][0] == pytest.approx(sign * gap, abs=1e-4), measure
    # A finished stage is not repeated, a missing one is, and the reading can be redone alone.
    before = {p.name: p.stat().st_mtime_ns for p in (tmp_path / "parts").iterdir()}
    path.unlink()
    (tmp_path / "parts" / "naver_ade.npz").unlink()
    run_heads.main()
    after = {p.name: p.stat().st_mtime_ns for p in (tmp_path / "parts").iterdir()}
    assert after["naver_pets.npz"] == before["naver_pets.npz"] and set(after) == set(before)
    assert json.loads(path.read_text())["costs"] == record["costs"]
    monkeypatch.setattr(sys, "argv", [*call, "--read"])
    monkeypatch.setattr(run_heads, "TOLERANCE", 1e9)  # random weights cannot repeat our real scores
    run_heads.main()
    again = json.loads(path.read_text())
    assert again["costs"] == record["costs"] and "window repeats our earlier runs" in again["gates"]
    assert len(loads) == 2


@pytest.mark.parametrize("name", MODELS)
def test_earlier_records_have_every_window_score(name):
    earlier = run_heads.records(name)
    assert len(earlier["window"]) == 11 and len(earlier["from_6_heads"]) == 16
    window = {m: earlier["window"][m] for m in run_heads.MEASURES}
    flags = run_heads.usable({m: {"window": v} for m, v in window.items()}, earlier["off"])
    # Known before the run: on ViT-S no head reads columns during recovery.
    assert flags == {"pets_miou": True, "ade_miou": True, "rows": True, "columns": name != "small"}


@pytest.mark.parametrize("name", ["naver", "reg1_gap"])
def test_short_path_on_the_real_architectures(name, data):  # noqa: F811
    import timm

    torch.manual_seed(0)
    model = timm.create_model(backbones.MODELS[name][0], pretrained=False, dynamic_img_size=True)
    big = backbones.Backbone(name, model, "timm", "rope", (0.5,) * 3, (0.5,) * 3)
    x = big.normalise(data.images[:1])
    with torch.no_grad(), run_heads._branch(big, x) as features:
        for chosen in ({}, {6: [6, 1, 2], 7: [2]}):
            with backbones.heads_off(big, chosen):
                full = big.features(x)
            assert torch.equal(features(chosen), full)


RESULTS = suite.REPO / "results" / "runs" / "oxford_pets" / "rebuilding_heads"


def test_the_results_page_shows_the_saved_numbers():
    found = tables.records(RESULTS, "_heads")
    scans = {r["model"]: r for r in tables.records(suite.REPO / "results/runs/imagenet1k_val/ssdc_rpi_rules", "_heads")}
    assert {r["model"] for r in found} == set(MODELS)
    page = (RESULTS / "README.md").read_text()
    for text in (tables.six_heads(found), tables.one_head(found), tables.head_axes(found),
                 tables.head_costs_per_image(found, scans)):
        assert text in page


@pytest.mark.parametrize("name", MODELS)
def test_the_saved_verdicts_follow_from_the_saved_costs(name):
    record = json.loads((RESULTS / f"{name}_heads.json").read_text())
    assert len(record["gates"]) == 6 and all(ok for ok, _ in record["gates"].values())
    assert {a: {str(b): h for b, h in c.items()} for a, c in run_heads.arms(name).items()} == record["arms"]
    verdicts = []
    for measure in run_heads.MEASURES:
        cost = {arm: value[0] for arm, value in record["costs"][measure].items()}
        below = sum(cost[arm] < cost["top6"] for arm in cost if arm.startswith("null"))
        row = record["reading"]["measures"][measure]
        assert row["top6"]["sets_below"] == below and row["top6"]["sets"] == 48
        if row["top6"]["verdict"] != "not usable":
            verdicts.append(below >= 46)
            assert row["top6"]["verdict"] == ("holds" if below == 48 else "holds at 95%" if below >= 46 else "does not hold")
    assert any(verdicts) and not all(verdicts) and record["reading"]["overall"] == "partly carries over"
