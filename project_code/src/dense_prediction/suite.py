"""Frozen-head dense prediction for ViTs under interventions. Start with do_dense_prediction.

Each head is linear, trained once on the unedited model and then frozen. An intervention
changes the backbone only, so a score says what the existing head can still use.
"""

import hashlib
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, fields
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from . import pets
from .backbones import CONDITIONS, Backbone, load_backbone

TASKS = ("segmentation", "box_centre", "placement")
READOUTS = ("pooled", "prefix")  # mean of the patch tokens; first prefix token (CLS or register)
AXES = ("y", "x")

PAIRS = {"y": (0, 1), "x": (2, 3)}  # rows of Layout.test_placements
NO_MOVEMENT = 1.0  # percent of the shift, 0.64 pixels at 224: a smaller predicted move counts as none
N_PLACEMENT_TEST = 1000
PLACEMENT_SEED = 20261222
PENALTIES = (0.001, 0.01, 0.1, 1.0, 10.0, 100.0)
SEGMENTATION_PENALTY = 0.01

REPO = Path(__file__).resolve().parents[3]
HEADS = REPO / "results" / "runs" / "oxford_pets" / "dense_prediction" / "heads"


# --------------------------------------------------------------------------- #
# Heads
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class Heads:
    """Linear readouts. Coordinates are (y, x) as fractions of the image side."""

    segmentation_w: np.ndarray  # [D]
    segmentation_b: np.ndarray  # []
    box_centre_w: np.ndarray  # [readout, D, axis]
    box_centre_b: np.ndarray  # [readout, axis]
    box_centre_constant: np.ndarray  # [axis] mean training target
    box_centre_penalty: np.ndarray  # [readout]
    placement_w: np.ndarray
    placement_b: np.ndarray
    placement_constant: np.ndarray
    placement_penalty: np.ndarray

    def digest(self):
        """Changes if any weight changes."""
        sha = hashlib.sha256()
        for field in fields(self):
            sha.update(np.ascontiguousarray(getattr(self, field.name)).tobytes())
        return sha.hexdigest()[:16]

    def save(self, path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, **{f.name: getattr(self, f.name) for f in fields(self)})

    @classmethod
    def load(cls, path):
        with np.load(path) as archive:
            return cls(**{f.name: archive[f.name] for f in fields(cls)})


def load_heads(name, size=pets.SIZE):
    """The frozen heads kept in the repo, by the input size they were trained at. Score with these."""
    path = HEADS / (f"{name}.npz" if size == pets.SIZE else f"{name}_{size}.npz")
    if not path.exists():
        raise FileNotFoundError(f"no frozen heads at {path}; train them once with fit_heads()")
    return Heads.load(path)


def _ridge(x, y, x_dev, y_dev):
    """Standardised ridge. The development images choose the penalty."""
    x, y, x_dev, y_dev = (v.double() for v in (x, y, x_dev, y_dev))
    mean, scale = x.mean(0), x.std(0).clamp_min(1e-6)
    z, centre = (x - mean) / scale, y.mean(0)
    gram, cross = z.T @ z / len(z), z.T @ (y - centre) / len(z)
    trials = []
    for penalty in PENALTIES:
        eye = torch.eye(len(gram), dtype=gram.dtype, device=gram.device)
        w = torch.linalg.solve(gram + penalty * eye, cross) / scale[:, None]
        b = centre - mean @ w
        trials.append((float((x_dev @ w + b - y_dev).square().mean()), penalty, w, b))
    _, penalty, w, b = min(trials, key=lambda t: t[0])
    return w.float().cpu().numpy(), b.float().cpu().numpy(), penalty


class _SegmentationFit:
    """Weighted least squares on patches, foreground minus background area (P4's dense.fit)."""

    def __init__(self):
        self.n = self.sx = self.sy = self.sxx = self.sxy = 0

    def add(self, patches, masks):
        side = int(patches.shape[1] ** 0.5)
        area = [
            F.avg_pool2d((masks == label).float(), masks.shape[-1] // side).flatten().double()
            for label in (pets.FOREGROUND, pets.BACKGROUND)
        ]
        weight, target = area[0] + area[1], area[0] - area[1]
        f = patches.flatten(0, 1).double()
        self.n += weight.sum()
        self.sx += weight @ f
        self.sy += target.sum()
        self.sxx += f.T @ (weight[:, None] * f)
        self.sxy += target @ f

    def solve(self):
        mean = self.sx / self.n
        covariance = self.sxx / self.n - torch.outer(mean, mean)
        scale = covariance.diag().clamp_min(1e-10).sqrt()
        cross = (self.sxy / self.n - mean * (self.sy / self.n)) / scale
        eye = torch.eye(len(scale), dtype=scale.dtype, device=scale.device)
        w = torch.linalg.solve(covariance / torch.outer(scale, scale) + SEGMENTATION_PENALTY * eye, cross) / scale
        b = self.sy / self.n - mean @ w
        return w.float().cpu().numpy(), b.float().cpu().numpy()


@torch.no_grad()
def fit_heads(backbone, data, intervention=None, batch_size=64):
    """Train every head once. Pass an intervention only for the refit diagnostic."""
    offsets = training_placements(len(data.valid), data.layout)
    segmentation = _SegmentationFit()
    features = {(task, part): [] for task in TASKS[1:] for part in ("train", "dev")}
    targets = {key: [] for key in features}
    with applied(backbone, intervention):
        for part in ("train", "dev"):
            for batch in _batches(data.rows(part), batch_size):
                tokens = backbone.features(backbone.normalise(data.images[batch]))
                if part == "train":
                    masks = torch.as_tensor(data.masks[batch]).to(tokens.device)
                    segmentation.add(tokens[:, backbone.n_prefix :], masks)
                valid = data.valid[batch]
                features["box_centre", part].append(_pool(backbone, tokens)[torch.as_tensor(valid)])
                targets["box_centre", part].append(data.centres[batch][valid])
            for batch in _batches(data.rows(part, valid_only=True), batch_size // 4):
                pooled, target = _placed(backbone, data, batch, offsets[batch])
                features["placement", part].append(pooled.flatten(0, 1))
                targets["placement", part].append(target.reshape(-1, 2))
    values = dict(zip(("segmentation_w", "segmentation_b"), segmentation.solve()))
    for task in TASKS[1:]:
        x, x_dev = (torch.cat(features[task, part]) for part in ("train", "dev"))
        y, y_dev = (
            torch.as_tensor(np.concatenate(targets[task, part])).to(x.device) for part in ("train", "dev")
        )
        fits = [_ridge(x[:, r], y, x_dev[:, r], y_dev) for r in range(len(READOUTS))]
        values[f"{task}_w"], values[f"{task}_b"] = (np.stack([fit[k] for fit in fits]) for k in (0, 1))
        values[f"{task}_penalty"] = np.array([fit[2] for fit in fits])
        values[f"{task}_constant"] = y.mean(0).cpu().numpy()
    return Heads(**values)


# --------------------------------------------------------------------------- #
# Inputs and readouts
# --------------------------------------------------------------------------- #


def _batches(rows, size):
    size = max(1, size)
    return [rows[i : i + size] for i in range(0, len(rows), size)]


def training_placements(n, layout):
    """Four different patch-aligned positions of the pet per training image (out of 49 at 224 px)."""
    rng = np.random.default_rng(PLACEMENT_SEED)
    slots = layout.side - layout.object + 1
    picks = np.stack([rng.choice(slots * slots, 4, replace=False) for _ in range(n)])
    return np.stack(np.divmod(picks, slots), -1)


def _pool(backbone, tokens):
    """[B, readout, D]. Neither readout sees which slot a token came from."""
    return torch.stack([tokens[:, backbone.n_prefix :].mean(1), tokens[:, 0]], 1)


def _canvases(backbone, data, rows, offsets):
    """Each image's object at offsets [B, K, 2] on a mean-colour canvas, and its box centres.

    Moves are whole patches, so every placement of an image holds the same set of patches.
    """
    objects = backbone.normalise(data.thumbs[rows])
    count, size = offsets.shape[1], objects.shape[-1]
    canvas = objects.new_zeros(len(rows), count, 3, data.size, data.size)
    for b in range(len(rows)):
        for k, (top, left) in enumerate(offsets[b] * pets.PATCH):
            canvas[b, k, :, top : top + size, left : left + size] = objects[b]
    target = (offsets * pets.PATCH + size * data.centres[rows][:, None]) / data.size
    return canvas.flatten(0, 1), target


def _placed(backbone, data, rows, offsets):
    """Pooled features and box centres for the canvases above."""
    canvas, target = _canvases(backbone, data, rows, offsets)
    pooled = _pool(backbone, backbone.features(canvas)).unflatten(0, (len(rows), offsets.shape[1]))
    return pooled, target


def confusion(patches, w, b, masks):
    """Per-image pixel counts [true -, false +, false -, true +], trimap border left out."""
    side = int(patches.shape[1] ** 0.5)
    scores = (patches @ w + b).view(-1, 1, side, side)
    predicted = F.interpolate(scores, size=masks.shape[-1], mode="bilinear", align_corners=False)[:, 0] > 0
    label = 2 * (masks == pets.FOREGROUND).long() + predicted.long()
    label[masks == pets.BORDER] = 4
    counts = torch.zeros(len(masks), 5, dtype=torch.long, device=masks.device)
    label = label.flatten(1)
    return counts.scatter_add_(1, label, torch.ones_like(label))[:, :4]


# --------------------------------------------------------------------------- #
# Scoring
# --------------------------------------------------------------------------- #


def _fingerprint(model):
    """Hooks, patched forwards, mode and a sample of every weight."""
    modules = list(model.modules())
    hooks = sum(len(m._forward_hooks) + len(m._forward_pre_hooks) for m in modules)
    patched = sum("forward" in vars(m) for m in modules)
    weights = torch.cat([p.detach().flatten()[:: max(1, p.numel() // 64)] for p in model.parameters()])
    return hooks, patched, model.training, weights.tolist()


@contextmanager
def applied(backbone, intervention):
    """Enter an intervention, and check that it leaves nothing behind."""
    if intervention in (None, "intact"):
        context = nullcontext()
    elif isinstance(intervention, str):
        context = CONDITIONS[intervention](backbone)
    else:
        context = intervention(backbone.model)
    before = _fingerprint(backbone.model)
    with context:
        if backbone.model.training:
            raise RuntimeError("the intervention put the model in training mode")
        yield
    if _fingerprint(backbone.model) != before:
        raise RuntimeError("the intervention left a hook, a patched forward or a changed weight behind")


@torch.no_grad()
def predict(backbone, data, heads, tasks=TASKS, intervention=None, limit=None, batch_size=64):
    """Per-image outputs for each task. Tasks on natural images share one forward pass.

    Give a list of heads to score them all on the same features and get a list back.
    """
    several = isinstance(heads, (list, tuple))
    unknown = set(tasks) - set(TASKS)
    if unknown:
        raise ValueError(f"unknown tasks {sorted(unknown)}; choose from {TASKS}")
    tensors = [
        {f.name: torch.as_tensor(getattr(h, f.name)).to(backbone.device) for f in fields(h)
         if f.name.endswith(("_w", "_b"))}
        for h in (heads if several else [heads])
    ]

    def coordinates(task, pooled):
        return [(torch.einsum("...rd,rda->...ra", pooled, t[f"{task}_w"]) + t[f"{task}_b"]).cpu().numpy()
                for t in tensors]

    outs = [{} for _ in tensors]
    with applied(backbone, intervention):
        natural = [t for t in tasks if t != "placement"]
        if natural:
            counts, guesses, rows = [], [], data.rows("test", limit)
            for batch in _batches(rows, batch_size):
                tokens = backbone.features(backbone.normalise(data.images[batch]))
                if "segmentation" in tasks:
                    masks = torch.as_tensor(data.masks[batch]).to(tokens.device)
                    counts.append([confusion(tokens[:, backbone.n_prefix :], t["segmentation_w"],
                                             t["segmentation_b"], masks).cpu().numpy() for t in tensors])
                if "box_centre" in tasks:
                    guesses.append(coordinates("box_centre", _pool(backbone, tokens)))
            ok = data.valid[rows]
            # The best constant guess under absolute error is the median, not the mean.
            guess = np.median(data.centres[data.rows("train", valid_only=True)], 0)
            for h, out in enumerate(outs):
                if "segmentation" in tasks:
                    out["segmentation"] = {"rows": rows, "confusion": np.concatenate([c[h] for c in counts])}
                if "box_centre" in tasks:
                    out["box_centre"] = {"rows": rows[ok], "prediction": np.concatenate([g[h] for g in guesses])[ok],
                                         "target": data.centres[rows][ok], "guess": guess}
        if "placement" in tasks:
            rows = data.rows("test", limit or N_PLACEMENT_TEST, valid_only=True)
            guesses, targets, layout = [], [], data.layout
            for batch in _batches(rows, batch_size // 4):
                offsets = np.repeat(layout.test_placements()[None], len(batch), 0)
                pooled, target = _placed(backbone, data, batch, offsets)
                guesses.append(coordinates("placement", pooled))
                targets.append(target)
            for h, out in enumerate(outs):
                out["placement"] = {"rows": rows, "prediction": np.concatenate([g[h] for g in guesses]),
                                    "target": np.concatenate(targets),
                                    "shift": np.array(layout.shift / layout.side)}
    return outs if several else outs[0]


def miou(counts):
    """Mean IoU of pet and background over all pixels, in percent."""
    tn, fp, fn, tp = np.moveaxis(np.asarray(counts, dtype=np.float64), -1, 0)
    return 50 * (tp / (tp + fp + fn) + tn / (tn + fp + fn))


def per_image(task, output, heads):
    """One value per test image for each metric, in percent.

    error      absolute error, as a share of the image side
    gain       box_centre: how much closer than always guessing the median training position
    tracking   placement: predicted move over true move, along the axis that moved
    leak       placement: predicted move along the other axis
    direction  placement: the predicted move points the right way (no move counts as 50)
    side       placement: each prediction falls on the right side of the pair's midpoint
    """
    values = {}
    if task == "segmentation":
        return values
    error = output["prediction"] - output["target"][..., None, :]
    for r, readout in enumerate(READOUTS):
        for a, axis in enumerate(AXES):
            key = f"{readout}_{axis}"
            if task == "box_centre":
                values[f"error_{key}"] = 100 * np.abs(error[:, r, a])
                values[f"gain_{key}"] = 100 * (
                    np.abs(output["target"][:, a] - output["guess"][a]) - np.abs(error[:, r, a])
                )
                continue
            low, high = PAIRS[axis]
            pair = output["prediction"][:, [low, high], r]
            middle = output["target"][:, [low, high], a].mean(1)
            moved = 100 * (pair[:, 1] - pair[:, 0]) / float(output["shift"])
            values[f"tracking_{key}"] = moved[:, a]
            values[f"leak_{key}"] = moved[:, 1 - a]
            clear = np.where(np.abs(moved[:, a]) < NO_MOVEMENT, 0, moved[:, a])
            values[f"direction_{key}"] = 50.0 * (1 + np.sign(clear))
            values[f"side_{key}"] = 25 * (2 + np.sign(middle - pair[:, 0, a]) + np.sign(pair[:, 1, a] - middle))
            values[f"error_{key}"] = 100 * np.abs(error[:, :, r, a]).mean(1)
    return values


def summarise(task, output, heads):
    """{metric: (value, standard error)}. The mIoU error comes from resampling images."""
    if task == "segmentation":
        counts = output["confusion"]
        return {"miou": (float(miou(counts.sum(0))), float(_bootstrap(counts).std(ddof=1)))}
    return {
        key: (float(v.mean()), float(v.std(ddof=1) / len(v) ** 0.5))
        for key, v in per_image(task, output, heads).items()
    }


def _bootstrap(*counts, draws=2000, seed=0):
    """mIoU of the first count table minus the second's, on the same resampled images."""
    n = len(counts[0])
    weights = np.random.default_rng(seed).multinomial(n, np.full(n, 1 / n), size=draws)
    scores = [miou(weights @ np.asarray(c, dtype=np.float64)) for c in counts]
    return scores[0] if len(scores) == 1 else scores[0] - scores[1]


def compare(task, first, second, heads):
    """Paired difference first - second: {metric: (difference, standard error)}."""
    if not np.array_equal(first["rows"], second["rows"]):
        raise ValueError("the two runs scored different images")
    if task == "segmentation":
        a, b = first["confusion"], second["confusion"]
        return {"miou": (float(miou(a.sum(0)) - miou(b.sum(0))), float(_bootstrap(a, b).std(ddof=1)))}
    a, b = per_image(task, first, heads), per_image(task, second, heads)
    return {
        key: (float((a[key] - b[key]).mean()), float((a[key] - b[key]).std(ddof=1) / len(a[key]) ** 0.5))
        for key in a
    }


def do_dense_prediction(model, task, intervention=None, data=None, heads=None, limit=None, batch_size=64,
                        size=pets.SIZE):
    """Score one dense task with its frozen head.

    model         a key of backbones.MODELS, or a Backbone.
    task          "segmentation", "box_centre" or "placement".
    intervention  None for the unedited model, a name in backbones.CONDITIONS, or a function
                  that takes the raw model and returns a context manager.
    data, heads   default to the prepared Pets arrays and the frozen heads in the repo, both at
                  this input size. Pass load_heads(name) to use the 224 px heads at another size.
    limit         use only the first images of the test order.
    size          input size in pixels: 224, 320 or 448.

    Returns {"metrics": {name: (value, standard error)}, "output": per-image arrays,
    "heads": digest}. Pass two outputs to compare() for a paired difference.
    """
    backbone = model if isinstance(model, Backbone) else load_backbone(model)
    data = pets.load(size=size) if data is None else data
    heads = load_heads(backbone.name, data.size) if heads is None else heads
    output = predict(backbone, data, heads, (task,), intervention, limit, batch_size)[task]
    return {"metrics": summarise(task, output, heads), "output": output, "heads": heads.digest()}
