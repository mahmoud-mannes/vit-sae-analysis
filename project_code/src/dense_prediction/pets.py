"""Oxford-IIIT Pet inputs for the dense suite: pinned archives, fixed splits, uint8 arrays.

The splits repeat routing_recovery/pets.py and onset_data.py (seed 11297), so a head
trained here sees the images the P4 runs used: 1,536 training and 192 development
images from trainval, and the whole official test split of 3,669.
"""

import hashlib
import json
import os
import tarfile
import time
import urllib.request
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image

SIZE = 224  # model input, squashed to a square as in the P4 runs
THUMB = 128  # the placement task's object: 8 x 8 patches of a 14 x 14 canvas
SPLIT_SEED = 11297
N_TRAIN, N_DEV = 1536, 192
FOREGROUND, BACKGROUND, BORDER = 1, 2, 3  # trimap labels

HOSTS = (
    "https://thor.robots.ox.ac.uk/pets/",
    "https://www.robots.ox.ac.uk/~vgg/data/pets/data/",
)
ARCHIVES = {
    "annotations.tar.gz": (19173078, "95a8c909bbe2e81eed6a22bccdf3f68f"),
    "images.tar.gz": (791918971, "5c4f3ee8e5d25df40f4fd59a7f44e54c"),
}


@dataclass
class Pets:
    images: np.ndarray  # [N, 224, 224, 3] uint8
    masks: np.ndarray  # [N, 224, 224] uint8 trimap
    thumbs: np.ndarray  # [N, 128, 128, 3] uint8
    centres: np.ndarray  # [N, 2] (y, x) of the pet's box, as a fraction of the image side
    valid: np.ndarray  # [N] the mask has at least one foreground pixel
    parts: dict  # "train" / "dev" / "test" -> row indices

    def rows(self, part, limit=None, valid_only=False):
        rows = np.asarray(self.parts[part])
        if valid_only:
            rows = rows[self.valid[rows]]
        return rows[:limit]


def box_centre(mask):
    """Centre of the tight box around the foreground, (y, x) in [0, 1]. None if empty."""
    foreground = np.asarray(mask) == FOREGROUND
    if not foreground.any():
        return None
    ends = []
    for axis in (1, 0):
        hit = np.flatnonzero(foreground.any(axis))
        ends.append((hit[0] + hit[-1] + 1) / 2 / foreground.shape[1 - axis])
    return ends


def split_ids(trainval, test):
    """Fixed order of image names. The two draws share one generator, trainval first."""
    rng = np.random.default_rng(SPLIT_SEED)
    trainval = rng.permutation(sorted(trainval)).tolist()
    test = rng.permutation(sorted(test)).tolist()
    return {
        "train": trainval[:N_TRAIN],
        "dev": trainval[N_TRAIN : N_TRAIN + N_DEV],
        "test": test,
    }


def decode(jpg, png):
    image = Image.open(BytesIO(jpg)).convert("RGB")
    mask = Image.open(BytesIO(png))
    if mask.size != image.size:
        raise ValueError("image and trimap sizes differ")
    return (
        np.asarray(image.resize((SIZE, SIZE), Image.Resampling.BICUBIC)),
        np.asarray(mask.resize((SIZE, SIZE), Image.Resampling.NEAREST)),
        np.asarray(image.resize((THUMB, THUMB), Image.Resampling.BICUBIC)),
    )


def _download(name, folder):
    size, digest = ARCHIVES[name]
    path = folder / name
    errors = []
    for host in HOSTS * 2:
        if not path.exists():
            partial = path.with_suffix(".part")
            request = urllib.request.Request(host + name, headers={"User-Agent": "Mozilla/5.0"})
            try:
                with urllib.request.urlopen(request, timeout=60) as response, partial.open("wb") as out:
                    while block := response.read(2**22):
                        out.write(block)
            except OSError as error:
                errors.append(f"{host}: {error}")
                time.sleep(2)
                continue
            partial.replace(path)
        if path.stat().st_size == size and _md5(path) == digest:
            return path
        errors.append(f"{host}: wrong checksum")
        path.unlink()
    raise RuntimeError(f"could not fetch {name}: {errors}")


def _md5(path):
    digest = hashlib.md5()
    with path.open("rb") as stream:
        while block := stream.read(2**22):
            digest.update(block)
    return digest.hexdigest()


def prepare(root):
    """Download both archives and write the arrays. Safe to call again."""
    root = Path(root)
    done = root / "pets.json"
    if done.exists():
        return root
    root.mkdir(parents=True, exist_ok=True)
    with tarfile.open(_download("annotations.tar.gz", root), "r:gz") as tar:
        def names(split):
            lines = tar.extractfile(f"annotations/{split}.txt").read().decode().splitlines()
            return [line.split()[0] for line in lines if line.strip()]

        parts = split_ids(names("trainval"), names("test"))
        ids = parts["train"] + parts["dev"] + parts["test"]
        row = {name: i for i, name in enumerate(ids)}
        if len(row) != len(ids):
            raise ValueError("the splits overlap")
        trimaps = {
            Path(m.name).stem: tar.extractfile(m).read()
            for m in tar.getmembers()
            if m.name.startswith("annotations/trimaps/") and Path(m.name).stem in row
        }

    shapes = {"images": (SIZE, SIZE, 3), "masks": (SIZE, SIZE), "thumbs": (THUMB, THUMB, 3)}
    arrays = {
        key: np.lib.format.open_memmap(root / f"{key}.npy", "w+", np.uint8, (len(ids), *shape))
        for key, shape in shapes.items()
    }
    seen = set()

    def store(name, future):
        for array, value in zip(arrays.values(), future.result()):
            array[row[name]] = value
        seen.add(name)

    pending = deque()
    with tarfile.open(_download("images.tar.gz", root), "r|gz") as tar, ThreadPoolExecutor() as pool:
        for member in tar:
            name = Path(member.name).stem
            if member.isfile() and member.name.endswith(".jpg") and name in row:
                job = pool.submit(decode, tar.extractfile(member).read(), trimaps[name])
                pending.append((name, job))
            while len(pending) > 64:
                store(*pending.popleft())
        while pending:
            store(*pending.popleft())
    if seen != set(ids):
        raise RuntimeError(f"{len(ids) - len(seen)} images missing from the archive")

    found = [box_centre(mask) for mask in arrays["masks"]]
    np.savez(
        root / "boxes.npz",
        centres=np.array([c or (np.nan, np.nan) for c in found], dtype=np.float64),
        valid=np.array([c is not None for c in found]),
    )
    record = {"parts": parts, "sha256": {}}
    for key, array in arrays.items():
        array.flush()
        record["sha256"][key] = hashlib.sha256(array).hexdigest()
    partial = done.with_suffix(".part")
    partial.write_text(json.dumps(record))
    partial.replace(done)
    return root


def default_root():
    return Path(os.environ.get("DENSE_DATA", Path.home() / ".cache" / "vit-dense-pets"))


def load(root=None):
    """The prepared arrays, memory mapped. Downloads them the first time (about 810 MB)."""
    root = prepare(root or default_root())
    record = json.loads((root / "pets.json").read_text())
    parts, start = {}, 0
    for part in ("train", "dev", "test"):
        parts[part] = np.arange(start, start + len(record["parts"][part]))
        start = parts[part][-1] + 1
    arrays = {k: np.load(root / f"{k}.npy", mmap_mode="r") for k in ("images", "masks", "thumbs")}
    with np.load(root / "boxes.npz") as boxes:
        return Pets(**arrays, centres=boxes["centres"], valid=boxes["valid"], parts=parts)
