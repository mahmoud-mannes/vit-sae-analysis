"""Shared spatial feature mapping, probe fitting and confusion statistics for W7."""
import ast
from collections import Counter
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from experiments.rope import w7_sufficiency_readouts as reads
from experiments.rope import w7_controls_ape as w7
from SAE_causal.feature_ablation import load_top_selective_features_dictionary
from metrics.position_probe import LinearProbe


def feature_ids(path):
    entries = load_top_selective_features_dictionary(str(path), "APE", w7.SAE_LAYER)
    pairs = {}
    for key, value in entries.items():
        coord = ast.literal_eval(key)
        if not isinstance(coord, tuple) or len(coord) != 2 or len(value) != 2:
            raise ValueError(f"invalid selectivity entry {key}: {value}")
        pairs[tuple(map(int, coord))] = tuple(map(int, value))
    if not pairs:
        raise ValueError("empty selectivity mapping")
    return pairs


@torch.inference_mode()
def calibrate(backbone, sae, images, count, batch_size, side, seed):
    """Measure per-feature axis profiles and W7 matching statistics on RPI inputs."""
    state = {"active": False}
    row_sum = col_sum = fire = total = None
    tokens = 0
    def capture(_module, inputs):
        nonlocal row_sum, col_sum, fire, total, tokens
        x = inputs[0][:, backbone.n_prefix:]
        z = sae._apply_sparsity(sae.preactivation(x)).float()
        if z.shape[1] != side * side:
            raise ValueError("unexpected calibration grid")
        grid = z.reshape(len(z), side, side, -1)
        r, c = grid.sum((0, 2)), grid.sum((0, 1))
        f, t = (z > 0).float().sum((0, 1)), z.sum((0, 1))
        row_sum = r if row_sum is None else row_sum + r
        col_sum = c if col_sum is None else col_sum + c
        fire = f if fire is None else fire + f
        total = t if total is None else total + t
        tokens += z.shape[0] * z.shape[1]
    h = backbone.blocks[w7.SAE_LAYER].register_forward_pre_hook(capture)
    try:
        with reads.seeded_rpi(backbone, seed, state):
            for start in range(0, count, batch_size):
                reads.forward(backbone, images[start:min(count, start+batch_size)])
    finally:
        h.remove()
    mean = total / tokens
    return (row_sum / (tokens / side)).cpu(), (col_sum / (tokens / side)).cpu(), \
        (fire / tokens).cpu(), (mean * sae.W_dec.norm(dim=1)).cpu()


def assign(pairs, row_profile, col_profile):
    """One preferred axis index per unique selected latent, with ties recorded."""
    rows = sorted({p[0] for p in pairs.values()})
    cols = sorted({p[1] for p in pairs.values()})
    def records(ids, profile, axis):
        out = []
        for feature in ids:
            values = profile[:, feature].numpy()
            preferred = int(values.argmax())
            ties = np.flatnonzero(values == values[preferred]).tolist()
            out.append(dict(feature=feature, preferred=preferred, identifiable=len(ties) == 1, tied_locations=ties,
                            profile=values.tolist(),
                            source_locations=sorted({k[axis] for k, v in pairs.items() if v[axis] == feature})))
        return out
    return records(rows, row_profile, 0), records(cols, col_profile, 1)


@torch.inference_mode()
def collect(backbone, images, count, batch_size, layer, seed, state, context, path):
    from main.load_models import get_block_attention
    array = None
    offset = 0
    def capture(_module, inputs, _output):
        nonlocal array
        if state["active"]:
            return
        x = inputs[0][:, backbone.n_prefix:].float().cpu().numpy().astype(np.float16)
        if array is None:
            array = np.lib.format.open_memmap(path, mode="w+", dtype=np.float16, shape=(count, *x.shape[1:]))
        array[offset:offset+len(x)] = x
    handle = get_block_attention(backbone.blocks[layer], backbone.source).register_forward_hook(capture)
    try:
        with reads.seeded_rpi(backbone, seed, state), context():
            for start in range(0, count, batch_size):
                offset = start
                reads.forward(backbone, images[start:min(count, start+batch_size)])
    finally:
        handle.remove()
    if array is None:
        raise RuntimeError("no probe activations captured")
    array.flush()
    return array


def probe(acts, device, seed=0, passes=20, batch_size=2048, fixed=None):
    """Fit an exact-position linear probe and score it and the fixed intact probe.

    Splits are by image. Confusion rows are true patch indices, columns predictions.
    """
    n, t, d = acts.shape
    side = int(round(t**.5))
    if n < 5 or side*side != t or passes < 1 or batch_size < 1:
        raise ValueError("need >=5 images, square grid, positive passes and batch size")
    order = torch.randperm(n, generator=torch.Generator().manual_seed(seed)).numpy()
    ntr, nva = int(.6*n), int(.2*n)
    train, val, test = order[:ntr], order[ntr:ntr+nva], order[ntr+nva:]
    mu, sd = (torch.as_tensor(x, device=device) for x in reads._normalisation(acts, train))
    torch.manual_seed(seed)
    head = LinearProbe(d, t).to(device)
    opt = torch.optim.AdamW(head.parameters(), lr=5e-3, weight_decay=.01)
    generator = torch.Generator().manual_seed(seed)
    resident = None
    if torch.device(device).type == "cuda":
        free, _ = torch.cuda.mem_get_info(device)
        if acts.nbytes < min(1024**3, free//4):
            try:
                resident = torch.as_tensor(np.asarray(acts), device=device)
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
    def batches(rows, shuffle=False):
        size = len(rows)*t
        ids = torch.randperm(size, generator=generator).numpy() if shuffle else np.arange(size)
        for start in range(0, size, batch_size):
            ix = ids[start:start+batch_size]
            patch = ix % t
            row = rows[ix//t]
            if resident is None:
                x = torch.as_tensor(np.asarray(acts[row, patch], dtype=np.float32), device=device)
            else:
                x = resident[torch.as_tensor(row, device=device), torch.as_tensor(patch, device=device)].float()
            yield x, torch.as_tensor(patch, device=device, dtype=torch.long)
    @torch.no_grad()
    def evaluate(rows, h, mean, std, confusion=False):
        cm = torch.zeros((t, t), dtype=torch.long, device=device) if confusion else None
        correct = torch.zeros((), device=device)
        for x, y in batches(rows):
            pred = h((x-mean)/std).argmax(-1)
            correct += (pred == y).sum()
            if confusion:
                cm += torch.bincount(y*t+pred, minlength=t*t).reshape(t, t)
        return cm.cpu().numpy() if confusion else float(correct / (len(rows)*t))
    best, best_state, best_epoch = -1., None, 0
    for epoch in range(passes):
        for x, y in batches(train, True):
            opt.zero_grad(set_to_none=True)
            F.cross_entropy(head((x-mu)/sd), y).backward()
            opt.step()
        score = evaluate(val, head, mu, sd)
        if score > best:
            best, best_epoch = score, epoch+1
            best_state = {k: v.detach().cpu().clone() for k, v in head.state_dict().items()}
    head.load_state_dict(best_state)
    head.eval()
    refit = evaluate(test, head, mu, sd, True)
    state = dict(weights=best_state, mean=mu.cpu(), std=sd.cpu())
    if fixed is None:
        fixed_cm = refit.copy()
    else:
        fixed_head = LinearProbe(d, t).to(device).eval()
        fixed_head.load_state_dict(fixed["weights"])
        fixed_cm = evaluate(test, fixed_head, fixed["mean"].to(device), fixed["std"].to(device), True)
    return refit, fixed_cm, state, dict(best_validation_accuracy=best, best_epoch=best_epoch,
                                         train_images=len(train), validation_images=len(val), test_images=len(test))


def accuracy_map(cm):
    total = cm.sum(1)
    if np.any(total == 0):
        raise ValueError("confusion matrix lacks true positions")
    return np.diag(cm) / total


def specificity(effect, row, col):
    """Equal-weight true-location contrasts; effects are accuracy fractions."""
    g = int(round(len(effect)**.5))
    a = np.asarray(effect).reshape(g, g)
    if g < 2 or not 0 <= row < g or not 0 <= col < g:
        raise ValueError("invalid target coordinate")
    rr, cc = np.arange(g) != row, np.arange(g) != col
    same_row = a[row, cc].mean()
    same_col = a[rr, col].mean()
    other = a[np.ix_(rr, cc)].mean()
    return dict(intersection=a[row, col], row=a[row].mean(), column=a[:, col].mean(),
        intersection_vs_other=a[row, col]-other,
        intersection_beyond_axes=a[row, col]-same_row-same_col+other,
        row_specificity=a[row].mean()-a[rr].mean(),
        column_specificity=a[:, col].mean()-a[:, cc].mean())
