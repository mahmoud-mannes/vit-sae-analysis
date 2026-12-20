"""Prepare the original Oxford fit split and the entire official test split."""

import hashlib
import json
import shutil
import zipfile
from pathlib import Path

import numpy as np

import pets

ARCHIVE = Path("inputs/onset_pets.zip")
MANIFEST = Path("results/onset_pets.json")


def digest(path):
    with path.open("rb") as stream:
        hasher = hashlib.sha256()
        for chunk in iter(lambda: stream.read(2**20), b""):
            hasher.update(chunk)
        return hasher.hexdigest()


def prepare():
    # Use the same train/test permutations and order as pets.py and gate_data.py.
    rng = np.random.default_rng(11297)
    with pets.archive(
        "annotations", 19173078, "95a8c909bbe2e81eed6a22bccdf3f68f"
    ) as tf:

        def split(key):
            with tf.extractfile(f"annotations/{key}.txt") as stream:
                lines = stream.read().decode().splitlines()
            return rng.permutation(
                sorted(s.split()[0] for s in lines if s.strip())
            ).tolist()

        train, test = split("trainval")[:1536], split("test")
        wanted = set(train + test)
        assert len(test) == 3669 and len(wanted) == len(train) + len(test)
        masks = {
            Path(e.name).stem: tf.extractfile(e).read()
            for e in tf.getmembers()
            if e.name.startswith("annotations/trimaps/") and Path(e.name).stem in wanted
        }
    with pets.archive("images", 791918971, "5c4f3ee8e5d25df40f4fd59a7f44e54c") as tf:
        images = {
            Path(e.name).stem: tf.extractfile(e).read()
            for e in tf
            if e.isfile() and e.name.endswith(".jpg") and Path(e.name).stem in wanted
        }
    assert set(images) == set(masks) == wanted
    hashes = {i: hashlib.sha256(images[i]).digest() for i in wanted}
    overlap = {hashes[i] for i in train} & {hashes[i] for i in test}
    temp = ARCHIVE.with_suffix(".part")
    with zipfile.ZipFile(temp, "w") as z:
        for i in train + test:
            assert shutil.disk_usage(".").free > 2700000000
            for suffix, raw in [(".jpg", images[i]), (".png", masks[i])]:
                z.writestr(zipfile.ZipInfo(i + suffix), raw)
    temp.replace(ARCHIVE)
    info = {
        "parts": {"train": train, "test": test},
        "sha256": digest(ARCHIVE),
        "jpeg_overlap": len(overlap),
        "unique_test": len({hashes[i] for i in test}),
    }
    tmp = MANIFEST.with_suffix(".tmp")
    tmp.write_text(json.dumps(info, indent=1))
    tmp.replace(MANIFEST)


if __name__ == "__main__":
    if not ARCHIVE.exists() or not MANIFEST.exists():
        prepare()
    record = json.loads(MANIFEST.read_text())
    assert digest(ARCHIVE) == record["sha256"]
    print("Oxford-IIIT Pet", {k: v for k, v in record.items() if k != "parts"})
