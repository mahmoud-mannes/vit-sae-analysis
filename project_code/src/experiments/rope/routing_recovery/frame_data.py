"""Original Pet train/dev, original test and a disjoint translation test."""

import functools
import hashlib
import json
import operator
import zipfile
from pathlib import Path

import numpy as np
import pets
from onset_data import digest

ZIP = Path("inputs/frame.zip")
MANIFEST = Path("results/frame_data.json")


def prepare():
    rng = np.random.default_rng(11297)
    with pets.archive(
        "annotations", 19173078, "95a8c909bbe2e81eed6a22bccdf3f68f"
    ) as tf:

        def split(key):
            with tf.extractfile(f"annotations/{key}.txt") as stream:
                ids = sorted(
                    s.split()[0]
                    for s in stream.read().decode().splitlines()
                    if s.strip()
                )
            return rng.permutation(ids).tolist()

        tr, te = split("trainval"), split("test")
        parts = {
            "train": tr[:1536], "dev": tr[1536:1728], "original": te[:768], "test": te[2688:3456]
        }
        ids = functools.reduce(operator.iadd, parts.values(), [])
        wanted = set(ids)
        assert len(ids) == len(wanted) == 3264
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
    assert len({hashlib.sha256(v).digest() for v in images.values()}) == len(ids)
    tmp = ZIP.with_suffix(".part")
    with zipfile.ZipFile(tmp, "w") as archive:
        for i in ids:
            for suffix, raw in [(".jpg", images[i]), (".png", masks[i])]:
                archive.writestr(zipfile.ZipInfo(i + suffix), raw)
    tmp.replace(ZIP)
    MANIFEST.write_text(json.dumps({"parts": parts, "sha256": digest(ZIP)}, indent=1))


if __name__ == "__main__":
    if not ZIP.exists() or not MANIFEST.exists():
        prepare()
    assert digest(ZIP) == json.loads(MANIFEST.read_text())["sha256"]
    print(ZIP.stat().st_size, digest(ZIP))
