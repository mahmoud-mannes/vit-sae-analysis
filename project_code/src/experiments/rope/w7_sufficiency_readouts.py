"""Streaming W7 ImageNet readouts and linear position probes."""
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from main import load_models
from main.model import permute_patches
from metrics.ssdc import SSDCAccumulator
from metrics.position_probe import LinearProbe


@contextmanager
def seeded_rpi(backbone, seed, donor_state):
    """Replay the donor's patch permutation for its paired recipient."""
    generator = torch.Generator(device="cpu").manual_seed(int(seed))
    pending = None

    def hook(_module, _inputs, output):
        nonlocal pending
        if donor_state["active"]:
            if pending is not None:
                raise RuntimeError("unconsumed donor RPI permutation")
            pending = generator.get_state()
        elif pending is not None:
            generator.set_state(pending)
            pending = None
        return permute_patches(output, generator=generator)

    handle = load_models.get_patch_embed_conv(backbone.model, backbone.source).register_forward_hook(hook)
    try:
        yield
        if pending is not None:
            raise RuntimeError("donor RPI permutation was not consumed")
    finally:
        handle.remove()


def forward(backbone, pixels):
    """Run the model with the same interpolation policy as W7."""
    x = torch.as_tensor(np.array(pixels, copy=True)).to(backbone.device)
    if backbone.source == "transformers":
        configured = backbone.model.config.image_size
        size = (configured, configured) if isinstance(configured, int) else tuple(configured)
        return backbone.model(pixel_values=x, interpolate_pos_encoding=tuple(x.shape[-2:]) != size).logits
    return backbone.model(x)


def cache_images(dataset, processor, source, count, folder, batch_size):
    """Preprocess once into a temporary float32 array, preserving stream order."""
    from main.prep_data import prep_data

    loader = prep_data(dataset, processor, source, number_images=count, batch_size=batch_size,
                       half=False, num_workers=0)
    images = None
    labels = []
    offset = 0
    for pixels, label in loader:
        if source == "transformers":
            pixels = pixels["pixel_values"]
        pixels = pixels.float().cpu().numpy()
        if images is None:
            images = np.lib.format.open_memmap(Path(folder) / "images.npy", mode="w+",
                dtype=np.float32, shape=(count, *pixels.shape[1:]))
        n = min(len(pixels), count - offset)
        images[offset:offset+n] = pixels[:n]
        labels.extend(torch.as_tensor(label)[:n].tolist())
        offset += n
        if offset == count:
            break
    if images is None or offset < count:
        raise ValueError(f"ImageNet stream supplied {offset} images, expected {count}")
    images.flush()
    return images, np.asarray(labels, dtype=np.int64)


@torch.inference_mode()
def latent_stats(backbone, sae, images, count, batch_size, layer, rpi_seed):
    state = {"active": False}
    fire = total = None
    n = 0

    def capture(_module, inputs):
        nonlocal fire, total, n
        x = inputs[0][:, backbone.n_prefix:]
        z = sae._apply_sparsity(sae.preactivation(x)).reshape(-1, sae.d_hidden).float()
        f, s = (z > 0).float().sum(0), z.sum(0)
        fire = f if fire is None else fire + f
        total = s if total is None else total + s
        n += len(z)

    handle = backbone.blocks[layer].register_forward_pre_hook(capture)
    try:
        with seeded_rpi(backbone, rpi_seed, state):
            for start in range(0, count, batch_size):
                forward(backbone, images[start:min(count, start+batch_size)])
    finally:
        handle.remove()
    if not n:
        raise RuntimeError("no SAE calibration tokens captured")
    mean = total / n
    return (fire / n).cpu(), mean.cpu(), (mean * sae.W_dec.norm(dim=1)).cpu()


@torch.inference_mode()
def collect_geometry(backbone, images, ssdc_count, probe_count, layers, batch_size,
                     rpi_seed, donor_state, folder, intervention):
    """One RPI pass for every SSDC layer and the requested probe activations."""
    from main.load_models import get_block_attention

    accumulator = SSDCAccumulator(n_prefix=backbone.n_prefix, spatial_metric="manhattan")
    files = {}
    offset = 0
    handles = []
    all_layers = range(len(backbone.blocks))

    def capture(layer):
        def hook(_module, inputs, _output):
            if donor_state["active"]:
                return
            tokens = inputs[0].detach()
            n_ss = max(0, min(len(tokens), ssdc_count - offset))
            if n_ss:
                accumulator.add(layer, tokens[:n_ss])
            n_pr = max(0, min(len(tokens), probe_count - offset))
            if n_pr and layer in layers:
                patches = tokens[:n_pr, backbone.n_prefix:].float().cpu().numpy().astype(np.float16)
                if layer not in files:
                    files[layer] = np.lib.format.open_memmap(Path(folder) / f"layer_{layer}.npy",
                        mode="w+", dtype=np.float16, shape=(probe_count, *patches.shape[1:]))
                files[layer][offset:offset+n_pr] = patches
        return hook

    try:
        for layer in all_layers:
            attention = get_block_attention(backbone.blocks[layer], backbone.source)
            handles.append(attention.register_forward_hook(capture(layer)))
        with seeded_rpi(backbone, rpi_seed, donor_state), intervention():
            for start in range(0, max(ssdc_count, probe_count), batch_size):
                offset = start
                forward(backbone, images[start:min(max(ssdc_count, probe_count), start+batch_size)])
    finally:
        for handle in handles:
            handle.remove()
    if sorted(accumulator.keys()) != list(all_layers) or sorted(files) != sorted(layers):
        raise RuntimeError("missing SSDC or probe layers")
    for f in files.values():
        f.flush()
    return [accumulator.ssdc(i, remove_prefix=True) for i in all_layers], files


def _normalisation(acts, train, chunk=16):
    d = acts.shape[-1]
    total = np.zeros(d, dtype=np.float64)
    squared = np.zeros(d, dtype=np.float64)
    n = 0
    for start in range(0, len(train), chunk):
        x = np.asarray(acts[train[start:start+chunk]], dtype=np.float64).reshape(-1, d)
        total += x.sum(0)
        squared += np.square(x).sum(0)
        n += len(x)
    mean = total / n
    variance = np.maximum((squared - total * mean) / max(1, n-1), 0)
    return mean.astype(np.float32), np.maximum(np.sqrt(variance), 1e-6).astype(np.float32)


def fit_layer_probes(acts, device, seed=0, passes=20, batch_size=512, lr=5e-3, weight_decay=0.01):
    """W7 exact/row/column linear classifiers, split by image and selected on validation."""
    n, tokens, dim = acts.shape
    side = int(round(tokens ** 0.5))
    if side * side != tokens or n < 5:
        raise ValueError(f"probes require >=5 images and a square patch grid, got {acts.shape}")
    order = torch.randperm(n, generator=torch.Generator().manual_seed(seed)).numpy()
    ntr, nva = int(.6*n), int(.2*n)
    train, val, test = order[:ntr], order[ntr:ntr+nva], order[ntr+nva:]
    mu, sd = (torch.as_tensor(x, device=device) for x in _normalisation(acts, train))
    sizes = {"exact": tokens, "row": side, "column": side}
    heads = {}
    for name, classes in sizes.items():
        torch.manual_seed(seed)
        heads[name] = LinearProbe(dim, classes).to(device)
    optimizer = torch.optim.AdamW([p for h in heads.values() for p in h.parameters()],
                                   lr=lr, weight_decay=weight_decay)
    generator = torch.Generator().manual_seed(seed)
    # Keep one layer on the GPU when there is ample room. Otherwise stream batches.
    resident = None
    device = torch.device(device)
    if device.type == "cuda":
        free, _ = torch.cuda.mem_get_info(device)
        if acts.nbytes <= min(1024**3, free // 4):
            try:
                resident = torch.as_tensor(np.asarray(acts), device=device)
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()

    def batches(rows, shuffle, size):
        count = len(rows) * tokens
        ids = torch.randperm(count, generator=generator).numpy() if shuffle else np.arange(count)
        for start in range(0, count, size):
            ix = ids[start:start+size]
            patch = ix % tokens
            p = torch.as_tensor(patch, device=device, dtype=torch.long)
            if resident is None:
                x = torch.as_tensor(np.asarray(acts[rows[ix // tokens], patch], dtype=np.float32), device=device)
            else:
                row = torch.as_tensor(rows[ix // tokens], device=device, dtype=torch.long)
                x = resident[row, p].float()
            x = (x - mu) / sd
            yield x, {"exact": p, "row": p // side, "column": p % side}

    @torch.no_grad()
    def evaluate(rows):
        correct = {name: 0 for name in heads}
        for x, labels in batches(rows, False, max(8192, batch_size)):
            for name, head in heads.items():
                correct[name] += int((head(x).argmax(-1) == labels[name]).sum())
        return {name: value / (len(rows)*tokens) for name, value in correct.items()}

    history = {name: [] for name in heads}
    best = {name: (-1., None, None) for name in heads}
    for epoch in range(passes):
        for x, labels in batches(train, True, batch_size):
            optimizer.zero_grad(set_to_none=True)
            loss = sum(F.cross_entropy(head(x), labels[name]) for name, head in heads.items())
            loss.backward()
            optimizer.step()
        scores = evaluate(val)
        for name, score in scores.items():
            history[name].append(score)
            if score > best[name][0]:
                best[name] = (score, epoch + 1, {k: v.detach().cpu().clone()
                              for k, v in heads[name].state_dict().items()})
    for name, head in heads.items():
        head.load_state_dict(best[name][2])
    test_scores = evaluate(test)
    return {name: dict(test_accuracy=test_scores[name], best_validation_accuracy=best[name][0],
                       best_epoch=best[name][1], validation_history=history[name],
                       chance=1 / sizes[name]) for name in heads}


@torch.inference_mode()
def accuracy(backbone, images, labels, count, batch_size, intervention):
    correct = []
    with intervention():
        for start in range(0, count, batch_size):
            end = min(count, start + batch_size)
            logits = forward(backbone, images[start:end])
            if logits.ndim != 2 or logits.shape[1] != 1000:
                raise ValueError(f"native classifier must return 1000 logits, got {tuple(logits.shape)}")
            correct.extend((logits.argmax(-1).cpu().numpy() == labels[start:end]).tolist())
    return np.asarray(correct, dtype=np.uint8)
