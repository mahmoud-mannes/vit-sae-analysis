"""One final disjoint Oxford subset. Reuse the verified in-memory archive reader."""
import json
import shutil
import zipfile
from pathlib import Path

import numpy as np

import pets
from recovery_common import ROOT, save, sha

ZIP = Path("inputs/gate.zip")
MANIFEST = ROOT / "gate_split.json"


def prepare():
    rng = np.random.default_rng(11297)
    with pets.archive("annotations", 19173078, "95a8c909bbe2e81eed6a22bccdf3f68f") as tf:
        def split(name):
            lines = tf.extractfile(f"annotations/{name}.txt").read().decode().splitlines()
            return rng.permutation(sorted(s.split()[0] for s in lines if s.strip())).tolist()

        train, test = split("trainval"), split("test")
        assert test[1152:1920] == json.loads((ROOT / "distance_split.json").read_text())["parts"]["distance"]
        ids = test[1920:2688]
        wanted = set(ids)
        assert len(wanted) == 768 and wanted.isdisjoint(train + test[:1920])
        masks = {Path(e.name).stem: tf.extractfile(e).read() for e in tf.getmembers()
                 if e.name.startswith("annotations/trimaps/") and Path(e.name).stem in wanted}
    with pets.archive("images", 791918971, "5c4f3ee8e5d25df40f4fd59a7f44e54c") as tf:
        images = {Path(e.name).stem: tf.extractfile(e).read() for e in tf
                  if e.isfile() and e.name.endswith(".jpg") and Path(e.name).stem in wanted}
    assert set(images) == set(masks) == wanted
    tmp = ZIP.with_suffix(".part")
    with zipfile.ZipFile(tmp, "w") as archive:
        for i in ids:
            assert shutil.disk_usage(".").free > 2700000000
            for ext, raw in [(".jpg", images[i]), (".png", masks[i])]:
                archive.writestr(zipfile.ZipInfo(i + ext), raw)
    tmp.replace(ZIP)
    save(MANIFEST, dict(parts={"gate": ids}, sha256=sha(ZIP.read_bytes())))


if __name__ == "__main__":
    if not ZIP.exists() or not MANIFEST.exists():
        prepare()
    digest = sha(ZIP.read_bytes())
    assert digest == json.loads(MANIFEST.read_text())["sha256"]
    print("Oxford test indices 1920-2687", ZIP.stat().st_size, digest)
