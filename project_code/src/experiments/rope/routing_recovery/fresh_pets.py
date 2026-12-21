"""Fetch a disjoint Oxford test slice for distance interventions. No data in the repo."""
import hashlib
import json
import shutil
import zipfile
from pathlib import Path

import numpy as np

import pets

ZIP = Path("inputs/distance.zip")
MANIFEST = Path("results/distance_split.json")


def prepare():
    rng = np.random.default_rng(11297)
    with pets.archive("annotations", 19173078, "95a8c909bbe2e81eed6a22bccdf3f68f") as tf:
        def read(split):
            lines = tf.extractfile(f"annotations/{split}.txt").read().decode().splitlines()
            return rng.permutation(sorted(s.split()[0] for s in lines if s.strip())).tolist()

        train, test = read("trainval"), read("test")
        previous = json.loads(pets.manifest.read_text())["parts"]
        assert train[:1536] == previous["train"] and test[:768] == previous["test"]
        ids = test[1152:1920]
        desired = set(ids)
        assert len(desired) == 768 and desired.isdisjoint(train + test[:1152])
        masks = {Path(e.name).stem: tf.extractfile(e).read() for e in tf.getmembers()
                 if e.name.startswith("annotations/trimaps/") and Path(e.name).stem in desired}
    with pets.archive("images", 791918971, "5c4f3ee8e5d25df40f4fd59a7f44e54c") as tf:
        imgs = {Path(e.name).stem: tf.extractfile(e).read() for e in tf
                if e.isfile() and e.name.endswith(".jpg") and Path(e.name).stem in desired}
    assert set(imgs) == set(masks) == desired
    tmp = ZIP.with_suffix(".part")
    with zipfile.ZipFile(tmp, "w") as z:
        for i in ids:
            assert shutil.disk_usage(".").free > 2700000000
            for suffix, raw in [(".jpg", imgs[i]), (".png", masks[i])]:
                z.writestr(zipfile.ZipInfo(i + suffix), raw)
    tmp.replace(ZIP)
    info = dict(parts={"distance": ids}, sha256=hashlib.sha256(ZIP.read_bytes()).hexdigest())
    MANIFEST.write_text(json.dumps(info, indent=1))


if __name__ == "__main__":
    if not ZIP.exists() or not MANIFEST.exists():
        prepare()
    digest = hashlib.sha256(ZIP.read_bytes()).hexdigest()
    assert digest == json.loads(MANIFEST.read_text())["sha256"]
    print("Oxford test indices 1152-1919", ZIP.stat().st_size, digest)
