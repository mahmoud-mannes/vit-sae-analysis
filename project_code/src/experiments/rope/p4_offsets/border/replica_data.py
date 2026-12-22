"""Build the translation replication set in a separate work directory."""
import hashlib
import io
import json
import sys
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image

OLD = Path(__file__).resolve().parents[2] / "routing_recovery"


def prepare():
    sys.path.insert(0, str(OLD))
    import pets

    rng = np.random.default_rng(11297)
    with pets.archive("annotations", 19173078, "95a8c909bbe2e81eed6a22bccdf3f68f") as tf:
        def split(key):
            lines = tf.extractfile(f"annotations/{key}.txt").read().decode().splitlines()
            return rng.permutation(sorted(x.split()[0] for x in lines if x.strip())).tolist()

        tr, te = split("trainval"), split("test")
        parts = dict(train=tr[:768], dev=tr[1536:1728], test=te[1920:2688],
                     pilot=te[2688:3456], original=te[:768])
        wanted = set(parts["test"] + parts["train"] + parts["dev"])
        verify = wanted.union(parts["pilot"], parts["original"], tr[:1536])
        if len(verify) != 4032 or len(wanted) != 1728:
            raise RuntimeError("Overlap")
        masks = {Path(e.name).stem: tf.extractfile(e).read() for e in tf.getmembers()
                 if e.name.startswith("annotations/trimaps/") and Path(e.name).stem in wanted}
    hashes = {}
    path = Path("inputs/translation.zip")
    with pets.archive("images", 791918971, "5c4f3ee8e5d25df40f4fd59a7f44e54c") as tf:
        with zipfile.ZipFile(path.with_suffix(".tmp"), "w") as out:
            for e in tf:
                key = Path(e.name).stem
                if not e.name.endswith(".jpg") or key not in verify:
                    continue
                buf = tf.extractfile(e).read()
                with Image.open(io.BytesIO(buf)) as im:
                    hashes[key] = hashlib.sha256(im.convert("RGB").tobytes()).hexdigest()
                if key in wanted:
                    out.writestr(zipfile.ZipInfo(key + ".jpg"), buf)
                    out.writestr(zipfile.ZipInfo(key + ".png"), masks[key])
    if set(hashes) != verify or len(set(hashes.values())) != len(hashes):
        raise RuntimeError("Missing or duplicate decoded image")
    path.with_suffix(".tmp").replace(path)
    manifest = dict(parts=parts, decoded_sha256=hashes,
                    sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    Path("results/translation.json").write_text(json.dumps(manifest, indent=1, sort_keys=True))
    print("verified", len(verify), "images", manifest["sha256"])


if __name__ == "__main__":
    prepare()
