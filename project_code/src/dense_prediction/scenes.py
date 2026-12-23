"""Scene parsing on ADE20K: 150 classes, one frozen linear head per model.

Some of its classes have a fixed place in the picture (sky, floor, ceiling) and others do not, so
the cost of an intervention can be read class by class.
"""

import json
import os
import zipfile
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from . import pets
from .backbones import Backbone, load_backbone
from .suite import HEADS, _batches, applied

CLASSES = 150  # label 0 is "other": never trained on, never scored
LABEL_SIZE = 448  # validation labels keep this size for every input size, so scores can be compared
PATCHES = 196  # training patches kept per image: all of them at 224 px, a fixed random set above
EPOCHS, BATCH, RATE, DECAY = 10, 8192, 1e-3, 1e-4
SEED = 20261222

URL = "http://data.csail.mit.edu/places/ADEchallenge/ADEChallengeData2016.zip"
SHA1 = "219e1696abb36c8ba3a3afe7fb2f4b4606a897c7"
PARTS = {"train": "training", "val": "validation"}


@dataclass
class Scenes:
    images: dict  # "train" / "val" -> [N, size, size, 3] uint8
    labels: dict  # "train" -> [N, size, size], "val" -> [N, 448, 448], uint8

    @property
    def size(self):
        return self.images["train"].shape[1]


@dataclass(frozen=True)
class SceneHead:
    w: np.ndarray  # [150, D]
    b: np.ndarray  # [150]

    def save(self, path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, w=self.w, b=self.b)

    @classmethod
    def load(cls, path):
        with np.load(path) as archive:
            return cls(archive["w"], archive["b"])


def head_name(model, size=224):
    return f"{model}_scenes.npz" if size == 224 else f"{model}_scenes_{size}.npz"


def load_head(model, size=224):
    """The frozen head kept in the repo, by the input size it was trained at."""
    path = HEADS / head_name(model, size)
    if not path.exists():
        raise FileNotFoundError(f"no frozen head at {path}; train it once with fit_head()")
    return SceneHead.load(path)


def _decode(jpg, png, size, label_size):
    image, label = Image.open(BytesIO(jpg)).convert("RGB"), Image.open(BytesIO(png))
    if label.size != image.size or label.mode != "L":
        raise ValueError("unexpected label file")
    return (
        np.asarray(image.resize((size, size), Image.Resampling.BICUBIC)),
        np.asarray(label.resize((label_size, label_size), Image.Resampling.NEAREST)),
    )


def prepare(root, size=224):
    """Download the archive (about 970 MB) and write the arrays for one input size."""
    root = Path(root)
    folder = root / str(size)
    done = folder / "scenes.json"
    if done.exists():
        return folder
    folder.mkdir(parents=True, exist_ok=True)
    counts, source = {}, pets.fetch([URL], root / Path(URL).name, SHA1, "sha1")
    with zipfile.ZipFile(source) as archive, ThreadPoolExecutor() as pool:
        members = set(archive.namelist())
        for part, long in PARTS.items():
            start = f"ADEChallengeData2016/images/{long}/"
            names = sorted(Path(m).stem for m in members if m.startswith(start) and m.endswith(".jpg"))
            label_size = size if part == "train" else LABEL_SIZE
            images, labels = (
                np.lib.format.open_memmap(folder / f"{part}_{kind}.npy", "w+", np.uint8, (len(names), *shape))
                for kind, shape in (("images", (size, size, 3)), ("labels", (label_size, label_size)))
            )
            pending = deque()
            for row, name in enumerate(names):
                files = (f"{start}{name}.jpg", f"ADEChallengeData2016/annotations/{long}/{name}.png")
                pending.append((row, pool.submit(_decode, *map(archive.read, files), size, label_size)))
                while pending and (len(pending) > 64 or row == len(names) - 1):
                    at, job = pending.popleft()
                    images[at], labels[at] = job.result()
            images.flush()
            labels.flush()
            counts[part] = len(names)
    done.write_text(json.dumps(counts))
    return folder


def load(root=None, size=224):
    folder = prepare(root or os.environ.get("ADE_DATA", Path.home() / ".cache" / "vit-dense-ade"), size)
    images, labels = (
        {part: np.load(folder / f"{part}_{kind}.npy", mmap_mode="r") for part in PARTS} for kind in ("images", "labels")
    )
    return Scenes(images, labels)


def _areas(labels, side):
    """Pixels of each class in each patch: [B, S, S] to [B, side * side, 151]."""
    batch, cell = len(labels), labels.shape[-1] // side
    pixels = labels.view(batch, side, cell, side, cell).transpose(2, 3).reshape(batch, side * side, -1).long()
    counts = torch.zeros(batch, side * side, CLASSES + 1, dtype=torch.int32, device=labels.device)
    return counts.scatter_add_(2, pixels, torch.ones_like(pixels, dtype=torch.int32))


@torch.no_grad()
def _collect(backbone, data, batch_size):
    """Training tokens in half precision, and the share of each class in their patches."""
    images, labels = data.images["train"], data.labels["train"]
    side, rng, tokens, shares = data.size // pets.PATCH, np.random.default_rng(SEED), None, None
    for batch in _batches(np.arange(len(images)), batch_size):
        found = backbone.features(backbone.normalise(images[batch]))[:, backbone.n_prefix :]
        area = _areas(torch.as_tensor(labels[batch]).to(found.device), side) / (data.size // side) ** 2
        if side * side > PATCHES:
            keep = np.stack([np.sort(rng.choice(side * side, PATCHES, replace=False)) for _ in batch])
            keep = torch.as_tensor(keep, device=found.device)[..., None]
            found, area = (v.gather(1, keep.expand(-1, -1, v.shape[-1])) for v in (found, area))
        if tokens is None:
            total = len(images) * found.shape[1]
            tokens, shares = (
                torch.empty(total, v.shape[-1], dtype=torch.float16, device=found.device) for v in (found, area)
            )
        at = slice(batch[0] * found.shape[1], (batch[-1] + 1) * found.shape[1])
        tokens[at], shares[at] = found.flatten(0, 1).half(), area.flatten(0, 1).half()
    return tokens, shares[:, 1:]


def fit_head(backbone, data, intervention=None, batch_size=64):
    """Multinomial logistic regression on patch tokens. Targets are the class shares of each patch."""
    with applied(backbone, intervention):
        tokens, shares = _collect(backbone, data, batch_size)
    chunks = tokens.split(2**16)
    mean = sum(c.double().sum(0) for c in chunks) / len(tokens)
    scale = (sum((c.double() - mean).square().sum(0) for c in chunks) / len(tokens)).sqrt().clamp_min(1e-6)
    mean, scale = mean.float(), scale.float()
    w = torch.zeros(CLASSES, tokens.shape[1], device=tokens.device, requires_grad=True)
    b = torch.zeros(CLASSES, device=tokens.device, requires_grad=True)
    optimiser = torch.optim.AdamW([w, b], lr=RATE, weight_decay=DECAY)
    steps = EPOCHS * -(-len(tokens) // BATCH)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimiser, steps)
    generator = torch.Generator().manual_seed(SEED)
    for _ in range(EPOCHS):
        for rows in torch.randperm(len(tokens), generator=generator).split(BATCH):
            rows = rows.to(tokens.device)
            logits = (tokens[rows].float() - mean) / scale @ w.T + b
            share = shares[rows].float()
            loss = -(share * logits.log_softmax(-1)).sum() / share.sum().clamp_min(1e-6)
            optimiser.zero_grad()
            loss.backward()
            optimiser.step()
            schedule.step()
    with torch.no_grad():
        folded = w / scale
        return SceneHead(folded.cpu().numpy(), (b - folded @ mean).cpu().numpy())


@torch.no_grad()
def predict(backbone, data, heads, intervention=None, limit=None, batch_size=64):
    """"counts" holds pixels in common, predicted and labelled, per image and class: [N, 3, 150].

    Give a list of heads to score them all on the same features and get a list back.
    """
    several = isinstance(heads, (list, tuple))
    weights = [
        [torch.as_tensor(v).to(backbone.device) for v in (head.w, head.b)] for head in (heads if several else [heads])
    ]
    rows, side = np.arange(len(data.images["val"]))[:limit], data.size // pets.PATCH
    counts = [[] for _ in weights]
    with applied(backbone, intervention):
        for batch in _batches(rows, batch_size):
            tokens = backbone.features(backbone.normalise(data.images["val"][batch]))[:, backbone.n_prefix :]
            labels = torch.as_tensor(data.labels["val"][batch]).to(tokens.device).long()
            for (w, b), found in zip(weights, counts):
                scores = (tokens @ w.T + b).transpose(1, 2).unflatten(2, (side, side))
                # Upsampling 150 maps to 448 px takes 120 MB per image, so a few images at a time.
                found += [_count(*few).cpu().numpy() for few in zip(scores.split(4), labels.split(4))]
    outputs = [{"rows": rows, "counts": np.concatenate(found)} for found in counts]
    return outputs if several else outputs[0]


def _count(scores, labels):
    """[B, 150, side, side] scores and [B, S, S] labels to [B, 3, 150] pixel counts."""
    guess = F.interpolate(scores, size=labels.shape[-1], mode="bilinear", align_corners=False).argmax(1) + 1
    known = labels > 0
    offset = torch.arange(len(labels), device=labels.device)[:, None, None] * (CLASSES + 1)

    def per_class(value, mask):
        found = torch.bincount((offset + value)[mask], minlength=len(labels) * (CLASSES + 1))
        return found.view(len(labels), CLASSES + 1)[:, 1:]

    return torch.stack([per_class(labels, known & (guess == labels)), per_class(guess, known),
                        per_class(labels, known)], 1).int()


def class_iou(counts):
    """IoU of each class in percent from summed counts [..., 3, 150]. NaN if a class never occurs."""
    common, predicted, labelled = np.moveaxis(np.asarray(counts, dtype=np.float64), -2, 0)
    with np.errstate(invalid="ignore"):
        return 100 * common / (predicted + labelled - common)


def _scores(counts):
    counts = np.asarray(counts, dtype=np.float64)
    return {
        "miou": np.nanmean(class_iou(counts), -1),
        "pixel_accuracy": 100 * counts[..., 0, :].sum(-1) / counts[..., 2, :].sum(-1),
    }


def _resampled(tables, draws=1000, seed=0):
    """The scores of every table on the same resampled validation images."""
    n = len(tables[0])
    weights = np.random.default_rng(seed).multinomial(n, np.full(n, 1 / n), size=draws).astype(np.float64)
    return [_scores((weights @ t.reshape(n, -1)).reshape(draws, *t.shape[1:])) for t in tables]


def summarise(output):
    """{metric: (value, standard error)}, with errors from resampling validation images."""
    value, spread = _scores(output["counts"].sum(0)), _resampled([output["counts"]])[0]
    return {key: (float(value[key]), float(spread[key].std(ddof=1))) for key in value}


def compare(first, second):
    """Paired difference first - second: {metric: (difference, standard error)}."""
    if not np.array_equal(first["rows"], second["rows"]):
        raise ValueError("the two runs scored different images")
    a, b = _scores(first["counts"].sum(0)), _scores(second["counts"].sum(0))
    x, y = _resampled([first["counts"], second["counts"]])
    return {key: (float(a[key] - b[key]), float((x[key] - y[key]).std(ddof=1))) for key in a}


def do_scene_parsing(model, intervention=None, data=None, head=None, limit=None, batch_size=64, size=224):
    """Score ADE20K with the frozen head. Arguments as in suite.do_dense_prediction."""
    backbone = model if isinstance(model, Backbone) else load_backbone(model)
    data = load(size=size) if data is None else data
    head = load_head(backbone.name, data.size) if head is None else head
    output = predict(backbone, data, head, intervention, limit, batch_size)
    return {"metrics": summarise(output), "output": output}
