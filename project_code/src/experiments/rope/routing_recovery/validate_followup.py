"""Cross-stage checks. Run from the replay directory with its raw outputs."""

import hashlib
import io
import itertools
import json
import zipfile
from pathlib import Path

import numpy as np

R = Path("results")


def read(path):
    return json.loads(path.read_text())


def check_data():
    import pyarrow.parquet as pq

    ids = read(R / "pets.json")["parts"]
    extra = read(R / "distance_split.json")["parts"]["distance"]
    assert [len(ids[key]) for key in ("train", "dev", "test")] == [1536, 192, 768]
    assert len(extra) == 768
    assert len(set(ids["train"] + ids["dev"] + ids["test"] + extra)) == 3264
    with (
        zipfile.ZipFile("inputs/pets.zip") as old,
        zipfile.ZipFile("inputs/distance.zip") as new,
    ):

        def fingerprints(archive, subset):
            return {hashlib.sha256(archive.read(i + ".jpg")).digest() for i in subset}

        pet_seen = fingerprints(old, ids["train"] + ids["dev"] + ids["test"])
        pet_extra = fingerprints(new, extra)
    gate = read(R / "gate_split.json")["parts"]["gate"]
    assert (
        len(gate) == 768
        and len(set(ids["train"] + ids["dev"] + ids["test"] + extra + gate)) == 4032
    )
    with zipfile.ZipFile("inputs/gate.zip") as archive:
        pet_gate = fingerprints(archive, gate)
    if (R / "extra.json").exists():
        assert set(extra + gate).isdisjoint(read(R / "extra.json")["parts"]["extra"])
    pf = pq.ParquetFile("inputs/val.parquet")
    batch = next(pf.iter_batches(batch_size=14121, columns=["image"]))
    hashes = [
        hashlib.sha256(row["image"]["bytes"]).digest() for row in batch.to_pylist()
    ]
    assert len(hashes) == 14121 and hashes[12017] == hashes[3088]
    del hashes[12017]
    assert len(set(hashes)) == 14120
    cuts = [0, 6072, 6672, 6872, 7072, 8096, 9120, 14120]
    sets = [set(hashes[a:b]) for a, b in itertools.pairwise(cuts)]
    assert len(pet_gate) == len(pet_extra) == 768
    assert pet_gate.isdisjoint(pet_seen | pet_extra)
    return {
        "pet_overlap": len(pet_seen & pet_extra),
        "pet_unique_fresh": len(pet_extra),
        "pet_unique_gate": len(pet_gate),
        "gate_replaced": [12017, 14120],
        "imagenet_overlap": [[len(a & b) for b in sets] for a in sets],
    }


def constant_errors():
    """Independently reconstruct centroid baselines from resized trimaps on CPU."""
    from PIL import Image

    constant = np.array(read(R / "localize/small/natural/fit.json")["constant"])
    with np.load(R / "localize/base/natural/recover/labels.npz") as record:
        assert len(record["y"]) == 767
    values = {}
    for group in ("distance", "gate"):
        ids = read(R / f"{group}_split.json")["parts"][group]
        errors = []
        with zipfile.ZipFile(f"inputs/{group}.zip") as archive:
            for key in ids:
                with Image.open(io.BytesIO(archive.read(key + ".png"))) as im:
                    mask = np.asarray(im.resize((224, 224), Image.Resampling.NEAREST))
                rc = np.argwhere(mask == 1)
                if len(rc):
                    errors.append(np.abs((rc.mean(0) + 0.5) / 224 - constant))
        values[group] = np.stack(errors)
        for name in ("small", "base"):
            np.testing.assert_allclose(
                read(R / "localize" / name / "natural/fit.json")["constant"],
                constant,
                atol=1e-6,
            )
            path = (
                R
                / group
                / name
                / ("recover/clean.npz" if group == "distance" else "clean.npz")
            )
            with np.load(path) as f:
                assert f["error"].shape == values[group].shape
                if group == "gate":
                    np.testing.assert_allclose(values[group], f["constant"], atol=2e-6)
    np.savez_compressed(R / "centroid_baseline.npz", **values)
    return {k: len(v) for k, v in values.items()}


def check_model(name):
    coords = R / "coords" / name / "recover"
    loc = R / "localize" / name
    dist = R / "distance" / name
    audit = read(R / "audit_followup" / (name + ".json"))
    assert audit["external"]["comparisons"] == 120
    assert audit["external"]["max_error"] < 1e-5
    assert all(v == 0 for k, v in audit.items() if k != "external")
    for arm in ("clean", "m", "cz", "none"):
        with (
            np.load(coords / (arm + ".npz")) as c,
            np.load(dist / "recover" / (arm + ".npz")) as d,
        ):
            assert np.array_equal(c["frozen_extra"][0], d["probe"])
            assert abs(float(d["ssdc"]) - read(coords / (arm + ".json"))["ssdc"]) < 1e-6
    for task in ("natural", "tiles"):
        folder = loc / task
        with (
            np.load(folder / "recover/labels.npz") as r,
            np.load(folder / "intact/labels.npz") as t,
        ):
            assert np.array_equal(r["ids"], t["ids"]) and np.array_equal(r["y"], t["y"])
            if task == "tiles":
                assert len(r["y"]) == 4 * 768
                assert np.array_equal(
                    r["ids"].reshape(-1, 4),
                    np.repeat(np.arange(768)[:, None], 4, axis=1),
                )
            else:
                assert len(r["y"]) == 767 and np.all((r["y"] > 0) & (r["y"] < 1))
    with np.load(loc / "tiles/recover/floor.npz") as f:
        assert np.ptp(f["pred"].reshape(768, 4, 2, 2), axis=1).max() < 1e-4
    with np.load(dist / "recover/clean.npz") as clean:
        truth = clean["cm"].reshape(768, 2, 2).sum(2)
    for d in (dist / "recover", dist / "intact", R / "offset" / name):
        for path in d.glob("*.npz"):
            if path.stem == "means":
                continue
            with np.load(path, allow_pickle=False) as z:
                assert np.array_equal(truth, z["cm"].reshape(768, 2, 2).sum(2))
                assert np.isin(z["correct"], [0, 1]).all()
                assert all(np.isfinite(z[k]).all() for k in z.files)
    gate = R / "gate" / name
    assert len(list(gate.glob("*.npz"))) == 18
    with np.load(gate / "clean.npz") as f:
        truth = f["cm"].reshape(768, 2, 2).sum(2)
    for path in gate.glob("*.npz"):
        with np.load(path, allow_pickle=False) as z:
            np.testing.assert_array_equal(truth, z["cm"].reshape(768, 2, 2).sum(2))
            assert np.isin(z["correct"], [0, 1]).all() and z["probe"].max() <= 196
            assert all(np.isfinite(z[k]).all() for k in z.files)
    return audit


if __name__ == "__main__":
    for stage in (
        "coords",
        "localize",
        "distance",
        "offset",
        "audit_followup",
        "gate",
        "scale_bias",
        "intact_bias",
    ):
        assert (R / (stage + ".exit")).read_text().strip() == "0"
    for name in ("small", "base"):
        print(name, check_model(name))
    overlaps = check_data()
    overlaps["valid_centroids"] = constant_errors()
    print("Exact input-byte overlaps", overlaps)
    (R / "overlap.json").write_text(json.dumps(overlaps, indent=1))
    assert overlaps["pet_overlap"] == 0
    assert all(
        c == 0
        for i, row in enumerate(overlaps["imagenet_overlap"])
        for j, c in enumerate(row)
        if i != j
    )
