"""P2 pilot: top-1 cost of erasing position at every site, in steps of growing strength.

The arms and the reading rule are described in README.md. Sites, fits and measurements are
RB-9's, loaded from its notebook. New here are the projection edits, RPI with one permutation
per image, and the reading.

    P2_MODELS=deit3,naver python project_code/src/experiments/rope/p2_erasure/p2_pilot.py
"""

import hashlib
import json
import os
import subprocess  # subprocess and sys are used by the RB-9 cells
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
RUNS = HERE.parents[4] / "results/runs/imagenet1k_val/rope_interventions"
NOTEBOOK = HERE.parent / "rebuttal/Paper5_RB9_AllSites_Erasure.ipynb"
NOTEBOOK_SHA256 = "dfe3c8a8ff66d256d2f3bb298a8f15ae0aff6640520c87f88016edfaf1dfcacd"
CELLS = (2, 3, 5, 6, 8, 9, 10, 11, 13, 14, 15, 16, 17, 18, 19, 21)  # everything before the run

os.environ["RB9_MODELS"] = os.environ.get("P2_MODELS", "deit3,naver")
os.environ["RB9_TEST"] = os.environ.get("P2_TEST", "0")  # 1: tiny random models on the CPU
os.environ["RB9_OUT"] = os.environ.get("P2_OUT", "p2_output")
os.environ.setdefault("RB9_REPO", str(HERE.parents[2]))
os.environ.setdefault("RB9_RB0_DIR", str(RUNS / "rb0"))


def load_rb9():
    raw = NOTEBOOK.read_bytes()
    if hashlib.sha256(raw).hexdigest() != NOTEBOOK_SHA256:
        raise SystemExit(f"{NOTEBOOK} is not the version this script was written for")
    cells = json.loads(raw)["cells"]
    for i in CELLS:
        code = "".join(cells[i]["source"])
        if i == 8:
            code = code.split("# RB-8 results used as anchors")[0]
        exec(compile(code, f"<RB-9 cell {i}>", "exec"), globals())


load_rb9()  # gate, measure, site_stats, sites_of, AllSites, the constants, ...

RB9_DIR = Path(os.environ.get("P2_RB9_DIR", RUNS / "rb9"))
RB9_FITS = Path(os.environ.get("P2_RB9_FITS", RB9_DIR))
ALPHAS = [float(x) for x in os.environ.get("P2_ALPHAS", "0.25,0.5,0.75,1").split(",")]
ENERGIES = [float(x) for x in os.environ.get("P2_ENERGIES", "0.5,0.9,0.99,0.999").split(",")]
SLOT_TOL, SLOT_SHARE = 1e-5, 0.01  # for check_fit: of the token rms, of the fitted component

ARMS = {f"{k}_{a:g}": (k, a) for a in ALPHAS for k in ("mean", "offset")}
ARMS |= {f"{k}_{e:g}": (k, e) for e in ENERGIES for k in ("meansub", "meanrand", "within")}
PROJECTIONS = ("meansub", "meanrand", "within")
CONTROL = {f"mean_{a:g}": f"offset_{a:g}" for a in ALPHAS}
CONTROL |= {f"meansub_{e:g}": f"meanrand_{e:g}" for e in ENERGIES}
WITHIN = {f"meansub_{e:g}": f"within_{e:g}" for e in ENERGIES}
LADDER = list(CONTROL)
FULL_MEAN = "mean_1"
if FULL_MEAN not in ARMS:
    raise SystemExit("P2_ALPHAS has to include 1, the upper bound is relative to it")
# meanrand_e and within_e take their rank or directions from the fit of meansub_e
PAIR = {arm: step for step in WITHIN for arm in (CONTROL[step], WITHIN[step])}
FIT_ORDER = LADDER + [CONTROL[step] for step in WITHIN] + list(WITHIN.values())

RULES = [
    "Strength ladder, weakest first: " + ", ".join(LADDER) + ". mean_a subtracts a x c(p) at "
    "every site; meansub_e is the full mean edit followed by a projection off the top directions "
    "of c holding a share e of its energy.",
    f"Leftover position of an arm = the held-out exact probe (chance {1 / 196:.2%}), maximum over "
    "the edited sites, under RPI with one permutation per image. The erasure criterion is "
    f"leftover <= {ERASE_EXACT_X:g}x chance ({ERASE_EXACT_X / 196:.2%}).",
    "Reading, at the first ladder step whose leftover meets the criterion. F = cost of removing "
    "position entirely. Every step has two bounds on the cost that is about position, both on "
    "the same images. Upper bound U of meansub_e = its cost minus what the random subspace adds "
    "over full mean removal (meanrand_e minus mean_1); damage to content in the removed "
    "directions still counts. Lower bound L of meansub_e = its cost minus the cost of within_e, "
    "i.e. what the slot means are worth. A mean step projects nothing out, so U = L = its cost. "
    f"BARELY USED if U < {READ_SHARE:.0%} of F. USED if L >= {READ_SHARE:.0%} of F and L > "
    f"{READ_SE:.0f} paired SE (at a mean step, RB-9's rule: its cost minus the cost of offset_a "
    f"> {READ_SE:.0f} paired SE). UNDECIDED otherwise; CRITERION NOT REACHED if no step meets it.",
]
CONFIG = {
    **CFG_FP,
    "p2": {
        "alphas": ALPHAS,
        "energies": ENERGIES,
        "rpi": "one permutation per image",
        "flat_tol": [SLOT_TOL, SLOT_SHARE],
        "rb9_notebook_sha256": NOTEBOOK_SHA256,
    },
}

# the cells above have already written rb9_* files for this session
GATE_FILE = OUT_DIR / f"p2_gates_session_{RUN_STAMP}.json"
for path in OUT_DIR.glob(f"rb9_*_{RUN_STAMP}.*"):
    path.rename(path.with_name("p2" + path.name[3:]))


# RPI with the repo's predict() ("repo", one permutation per batch), or with the sweep below and
# one permutation per batch ("batch") or per image ("image")
SHUFFLE = {"mode": "repo"}
repo_predict = predict


def shuffle_patches(module, args, output):
    B, C, H, W = output.shape
    tokens = output.view(B, C, H * W)
    if SHUFFLE["mode"] == "image":
        order = torch.rand(B, H * W).argsort(1).to(output.device)
        tokens = tokens.gather(2, order[:, None].expand(B, C, -1))
    else:
        tokens = tokens[:, :, torch.randperm(H * W)]
    return tokens.view(B, C, H, W)


def shuffled_sweep(model, source, loader):
    hook = get_patch_embed_conv(model, source).register_forward_hook(shuffle_patches)
    model.eval()
    try:
        with torch.inference_mode():
            for images, _ in loader:
                try:
                    fwd(model, source, to_dev(images))
                except _StopForward:  # raised by site_stats once it has read its site
                    pass
    finally:
        hook.remove()


# RB-9's measure() and site_stats() look up these two names
def predict(model, dataloader, source, RPI=False, half=True, **kw):
    if SHUFFLE["mode"] == "repo" or not RPI:
        return repo_predict(model, dataloader, source, RPI=RPI, half=half, **kw)
    shuffled_sweep(model, source, dataloader)


def _rpi_sweep(model, source, cache, stop_at_site):
    if isinstance(cache, BlockInputs):
        cache.sweep(stop_at_site)
    else:
        shuffled_sweep(model, source, cached_loader(cache))


class BlockInputs:
    """What one block receives for every fitting image. site_stats() shuffles the same way for
    each site, so a fit can go on from here to its next site instead of from the images."""

    def __init__(self, M, images):
        self.M, self.images = M, images
        self.blocks = get_vit_blocks(M["model"], M["source"])
        self.at, self.tokens, self.extra = 0, [], []

        def record(block, args, kwargs):  # what a block is given besides the tokens
            kwargs = {k: v for k, v in kwargs.items() if k != "hidden_states"}
            self.extra.append((args[1:], kwargs))

        hooks = [b.register_forward_pre_hook(record, with_kwargs=True) for b in self.blocks]
        with torch.inference_mode():
            fwd(M["model"], M["source"], to_dev(images[0][0]))
        for hook in hooks:
            hook.remove()

    def embed(self):
        def keep(block, args, kwargs):
            self.tokens.append(_hidden(args, kwargs))
            raise _StopForward

        # first in line, so the tokens are kept without the edits
        hook = self.blocks[0].register_forward_pre_hook(keep, with_kwargs=True, prepend=True)
        try:
            shuffled_sweep(self.M["model"], self.M["source"], cached_loader(self.images))
        finally:
            hook.remove()

    def run(self, b, x):
        args, kwargs = self.extra[b]
        return run_block(self.blocks[b], x, *args, **kwargs)

    def sweep(self, site):
        if not self.tokens:
            self.embed()
        with torch.inference_mode():
            while self.at < site[1]:
                for i, x in enumerate(self.tokens):
                    self.tokens[i] = self.run(self.at, x)
                self.at += 1
            for x in self.tokens:
                try:
                    self.run(self.at, x)
                except _StopForward:
                    pass


# Edits. "mean" and "offset" are RB-9's, with the component scaled by a in edit_params.
rb9_apply_edit = apply_edit
RB9MlpEdit = MlpEdit


def apply_edit(h, kind, p):
    if kind not in PROJECTIONS:
        return rb9_apply_edit(h, kind, p)
    if kind == "within":
        return h - ((h - p["mu"]) @ p["B"]) @ p["B"].T
    h = h - p["c"]
    return h - ((h - p["mubar"]) @ p["B"]) @ p["B"].T


def edit_patches(x, kind, p, n_prefix):
    y = x.clone()
    y[:, n_prefix:] = apply_edit(x[:, n_prefix:], kind, p)
    return y


class MlpEdit(RB9MlpEdit):
    """RB-9 repeats the edit on the block's output, which is only right for a per-slot constant.
    For a projection, add the change made at the MLP input to the output."""

    def __enter__(self):
        if self.kind not in PROJECTIONS:
            return super().__enter__()
        change = []

        def before_mlp(norm, args):
            y = edit_patches(args[0], self.kind, self.prm, self.npf)
            change.append(y - args[0])
            return (y,) + args[1:]

        def after_block(block, args, out):
            if isinstance(out, tuple):
                return (out[0] + change.pop(),) + out[1:]
            return out + change.pop()

        self.handles = [
            self.nrm.register_forward_pre_hook(before_mlp),
            self.blk.register_forward_hook(after_block),
        ]
        return self


SITE_CLS["mlp"] = MlpEdit


def component(mu):
    return mu - mu.mean(0)


def energy_basis(c, e):
    """Fewest top right singular vectors of c that hold a share e of its energy."""
    _, sv, Vh = torch.linalg.svd(c, full_matrices=False)
    share = (sv**2).cumsum(0) / (sv**2).sum().clamp_min(1e-30)
    rank = min(int((share < e).sum()) + 1, len(sv))
    return Vh[:rank].T.contiguous()


def edit_params(mu, i, kind, level, pair_mu=None):
    """Parameters of an edit at the i-th site from its slot means (float64, CPU).

    pair_mu: slot means of the paired meansub arm at this site, for meanrand and within.
    """
    mu = torch.as_tensor(mu, dtype=torch.float64)
    c = component(mu)
    if kind in ("mean", "offset"):
        return {"c": level * c, "perm": torch.as_tensor(derangement(len(mu)))}
    if kind == "meansub":
        B = energy_basis(c, level)
    else:
        B = energy_basis(component(torch.as_tensor(pair_mu, dtype=torch.float64)), level)
    if kind == "meanrand":
        seed = SUBSPACE_SEED + 7919 * (i + 1) + round(level * 1000)
        g = torch.Generator().manual_seed(seed)
        B, _ = torch.linalg.qr(torch.randn(B.shape, generator=g, dtype=torch.float64))
    return {"mu": mu, "mubar": mu.mean(0), "c": c, "B": B.contiguous()}


# Checks on synthetic data (float64, CPU)
def close(a, b):
    return torch.allclose(a, torch.as_tensor(b, dtype=a.dtype).expand_as(a), rtol=0, atol=1e-9)


def rel_diff(a, b):
    return float((a - b).abs().max() / b.abs().max())


def check_shuffle():
    torch.manual_seed(3)
    x = torch.randn(5, 7, 4, 4)
    SHUFFLE["mode"] = "image"
    y = shuffle_patches(None, None, x).flatten(2)
    SHUFFLE["mode"] = "repo"
    x = x.flatten(2)
    order = (y[:, 0, :, None] == x[:, 0, None]).float().argmax(-1)
    gate("per-image RPI moves whole tokens, in a different order for every image", "checks",
         torch.equal(y, x.gather(2, order[:, None].expand(-1, 7, -1)))
         and torch.equal(order.sort(1)[0], torch.arange(16).expand(5, -1))
         and len(order.unique(dim=0)) == 5)


def check_edits():
    g = torch.Generator().manual_seed(0)
    h = 3 + 2 * torch.randn(16, 32, generator=g, dtype=torch.float64)
    h = h + torch.randn(4000, 16, 32, generator=g, dtype=torch.float64)
    mu = h.mean(0)
    c = component(mu)

    half = apply_edit(h, "mean", edit_params(mu, 4, "mean", 0.5))
    gate("mean_0.5 leaves half of the component", "checks", close(component(half.mean(0)), c / 2))
    ours, rb9 = edit_params(mu, 4, "mean", 1.0), derive_params(mu, torch.ones(16), site=4)
    gate("mean_1 and offset_1 have RB-9's parameters", "checks",
         torch.equal(ours["c"], rb9["c"]) and torch.equal(ours["perm"], rb9["perm"]))

    p = edit_params(mu, 4, "meansub", 0.9)
    B = p["B"]
    sub = apply_edit(h, "meansub", p)
    share = (c @ B).pow(2).sum(0).cumsum(0) / c.pow(2).sum()
    gate("meansub: equal slot means, nothing left along the removed directions", "checks",
         close(sub.mean(0), mu.mean(0)) and close((sub - mu.mean(0)) @ B, 0))
    gate("meansub removes the fewest directions that hold the share", "checks",
         bool(share[-1] >= 0.9 and (share[:-1] < 0.9).all()), f"{B.shape[1]} of 32")

    p = edit_params(mu, 4, "meanrand", 0.9, pair_mu=mu)
    Q = p["B"]
    gate("meanrand: orthonormal, same rank as meansub, equal slot means", "checks",
         Q.shape == B.shape and close(Q.T @ Q, torch.eye(Q.shape[1]))
         and close(apply_edit(h, "meanrand", p).mean(0), mu.mean(0)))
    gate("meanrand draws one fixed subspace per site", "checks",
         torch.equal(Q, edit_params(mu, 4, "meanrand", 0.9, pair_mu=mu)["B"])
         and not torch.equal(Q, edit_params(mu, 5, "meanrand", 0.9, pair_mu=mu)["B"]))

    p = edit_params(mu, 4, "within", 0.9, pair_mu=mu)
    within = apply_edit(h, "within", p)
    gate("within keeps the slot means and is meansub once they are removed", "checks",
         torch.equal(p["B"], B) and close(within.mean(0), mu) and close(within - c, sub))


def run_block(blk, x, *args, **kwargs):
    out = blk(x, *args, **kwargs)
    return out[0] if isinstance(out, tuple) else out


def mlp_input(blk, source, x):
    seen = []
    hook = mlp_norm(blk, source).register_forward_pre_hook(
        lambda norm, args: seen.append(args[0].clone()))
    blk(x)
    hook.remove()
    return seen[0]


@torch.no_grad()
def check_hooks():
    """The hooks on RB-9's small test blocks, against the same blocks written out by hand."""
    torch.manual_seed(5)
    mu = torch.randn(_Pm, _Dm, dtype=torch.float64)
    x = torch.randn(3, _npf + _Pm, _Dm, dtype=torch.float64)
    for name, source, make in _cands:
        blk = make().double().eval()
        stub = _stub_blocks([blk], source)
        plain, r = run_block(blk, x), mlp_input(blk, source, x)
        for kind in PROJECTIONS:
            p = edit_params(mu, 2, kind, 0.9, pair_mu=mu)
            with MlpEdit(stub, source, 0, kind, p, _npf):
                got = run_block(blk, x)
            edited = edit_patches(r, kind, p, _npf)
            diff = rel_diff(got, edited + mlp_branch(blk, source, edited))
            gate(f"{kind} at the MLP input, {name}", "checks",
                 diff < 1e-12 and torch.equal(got[:, :_npf], plain[:, :_npf])
                 and rel_diff(got, plain) > 1e-6, f"rel. diff {diff:.1e}")
        gate(f"hooks removed, {name}", "checks", torch.equal(run_block(blk, x), plain))

    blocks = [_EvaBlock(_Dm, 4, init_values=0.1).double().eval() for _ in range(3)]
    sites = [("mlp", 0), ("attn", 1), ("mlp", 1), ("attn", 2), ("mlp", 2), ("out", 2)]
    edits = {s: edit_params(torch.randn(_Pm, _Dm, dtype=torch.float64), i, "meansub", 0.9)
             for i, s in enumerate(sites)}
    got = x
    with AllSites(_stub_blocks(blocks, "timm"), "timm", sites, "meansub", edits, _npf) as ctx:
        for blk in blocks:
            got = blk(got)
        n_hooks = len(ctx.handles)
    want = x
    for b, blk in enumerate(blocks):
        if b > 0:
            want = edit_patches(want, "meansub", edits["attn", b], _npf)
        r = edit_patches(mlp_input(blk, "timm", want), "meansub", edits["mlp", b], _npf)
        want = r + mlp_branch(blk, "timm", r)
    want = edit_patches(want, "meansub", edits["out", 2], _npf)
    gate("meansub at six sites of a three-block model", "checks",
         rel_diff(got, want) < 1e-12 and n_hooks == sum(hooks_of(s) for s in sites),
         f"rel. diff {rel_diff(got, want):.1e}")


def stop_on_failure(scope):
    failed = [g["gate"] for g in GATES if g["scope"] == scope and g["status"] == "FAIL"]
    if failed and STRICT:
        raise RuntimeError("stopped, failed: " + "; ".join(failed))


# Files
def result_file(key):
    return OUT_DIR / f"p2_{key}.json"


def images_file(key):
    return OUT_DIR / f"p2_perimage_{key}.npz"


def p2_fit_file(key, tag, name):
    return OUT_DIR / f"p2_fit_{key}_{tag}_{name}.npz"


def load_npz(path):
    with np.load(path) as z:
        return dict(z)


def load_result(key):
    path = result_file(key)
    if not (RESUME and path.exists()):
        return None, {}
    R = json.loads(path.read_text())
    if R["config"] != CONFIG:
        raise SystemExit(f"{path.name} has another configuration, move it or set RB9_RESUME=0")
    P = load_npz(images_file(key)) if images_file(key).exists() else {}
    if not set(R["acc"]) <= set(P):
        raise SystemExit(f"{images_file(key).name} is incomplete, set RB9_RESUME=0")
    return R, P


def save_result(key, R, P):
    R["saved_utc"] = datetime.now(timezone.utc).isoformat()
    if P:
        tmp = images_file(key).with_suffix(".tmp.npz")
        np.savez_compressed(tmp, **P)
        tmp.replace(images_file(key))
    tmp = result_file(key).with_suffix(".tmp")
    tmp.write_text(json.dumps(R, indent=1, default=float))
    tmp.replace(result_file(key))


def load_anchor(key):
    """RB-9's result for a model, with its fit files where they are available."""
    result, images = RB9_DIR / f"rb9_{key}.json", RB9_DIR / f"rb9_perimage_{key}.npz"
    if not gate("RB-9 result files found", key, result.exists() and images.exists(), str(RB9_DIR)):
        return None
    R = json.loads(result.read_text())
    ok = gate("RB-9 result is complete, with the same configuration", key,
              bool(R.get("complete")) and R["config"] == CFG_FP)
    fits = {t: RB9_FITS / f"rb9_fit_{key}_{t}_mean.npz" for t in ("rep", "acc")}
    if all(f.exists() for f in fits.values()):
        for t, f in fits.items():
            ok &= gate(f"RB-9 fit [{t}] is the one its result used (sha256)", key,
                       sha256_file(f) == R["fit_sha256"][t])
    else:
        gate("RB-9's own edit is repeated", key, True, "no fit files, see P2_RB9_FITS", skip=True)
        fits = {}
    return {"R": R, "P": load_npz(images), "fit": fits} if ok else None


# Fits
def slot_means(path, key):
    with np.load(path) as z:
        return {s: z[f"mu_{site_name(s)}"] for s in sites_of(key)}


def site_params(key, kind, level, mu, pair=None):
    return {s: params_to(edit_params(mu[s], i, kind, level, pair and pair[s]), DEVICE)
            for i, s in enumerate(sites_of(key))}


def pair_means(key, tag, name):
    return slot_means(p2_fit_file(key, tag, PAIR[name]), key) if name in PAIR else None


def load_arm(key, tag, name):
    fit = p2_fit_file(key, tag, name.replace("offset", "mean"))  # offset_a uses mean_a's fit
    return site_params(key, *ARMS[name], slot_means(fit, key), pair_means(key, tag, name))


def edit_ctx(M, kind, edits, sites):
    return AllSites(M["model"], M["source"], sites, kind, edits, M["n_prefix"])


def fit_saved(key, R, tag, name):
    path = p2_fit_file(key, tag, name)
    return path.exists() and R["fit_sha256"].get(f"{tag}/{name}") == sha256_file(path)


def sequential_fit(M, name, images, pair=None):
    """RB-9's sequential fit: each site is read with the earlier sites already edited."""
    kind, level = ARMS[name]
    sites, inputs = sites_of(M["key"]), BlockInputs(M, images)
    edits, out = {}, {}
    for i, site in enumerate(sites):
        mu, Vp, n, cos = site_stats(M, inputs, site, edit_ctx(M, kind, edits, sites[:i]))
        if n != N_FIT_MEAN:
            raise RuntimeError(f"{name} {site_name(site)}: read {n} images")
        p = edit_params(mu, i, kind, level, pair and pair[site])
        edits[site] = params_to(p, DEVICE)
        label = site_name(site)
        out |= {f"mu_{label}": mu, f"Vp_{label}": Vp, f"cos_{label}": np.array(cos)}
        if kind in PROJECTIONS:
            out[f"r_{label}"] = np.array(p["B"].shape[1])
    return out


def fit_arm(M, R, tag, name, images):
    key, t0 = M["key"], time.time()
    out = sequential_fit(M, name, images, pair_means(key, tag, name))
    path = p2_fit_file(key, tag, name)
    tmp = path.with_suffix(".tmp.npz")
    np.savez(tmp, **out)
    tmp.replace(path)
    seconds = round(time.time() - t0, 1)
    R["fit_sha256"][f"{tag}/{name}"] = sha256_file(path)
    R["fit_seconds"].setdefault(tag, {})[name] = seconds
    R["fit_rank"].setdefault(tag, {})[name] = (
        [int(out[f"r_{site_name(s)}"]) for s in sites_of(key)]
        if ARMS[name][0] in PROJECTIONS else None)
    print(f"    fit [{tag}] {name}: {seconds:.0f}s", flush=True)


def repeat_rb9_fit(M, tag, images, path):
    SHUFFLE["mode"] = "batch"
    ours, rb9 = sequential_fit(M, FULL_MEAN, images), load_npz(path)
    SHUFFLE["mode"] = "image"
    gate(f"the fit repeats RB-9's [{tag}]", M["key"],
         set(ours) == set(rb9) and all(np.array_equal(ours[k], rb9[k]) for k in rb9),
         f"{len(rb9)} arrays")


def check_fit(M, tag, name, images):
    """Read two sites again from the images, with the edit on, and compare what is left of the
    component."""
    key, (kind, level) = M["key"], ARMS[name]
    sites, edits = sites_of(key), load_arm(key, tag, name)
    fitted = slot_means(p2_fit_file(key, tag, name), key)
    left = {"mean": 1 - level, "within": 1}.get(kind, 0)
    for site in (("mlp", SITE_MAIN), ("out", N_BLOCKS - 1)):
        ctx = edit_ctx(M, kind, edits, sites[:sites.index(site) + 1])
        mu = site_stats(M, images, site, ctx)[0]
        c = component(fitted[site])
        rms = np.sqrt((fitted[site] ** 2).mean())
        error = np.sqrt(((component(mu) - left * c) ** 2).mean()) / rms
        size = np.sqrt((c**2).mean()) / rms
        gate(f"{name} [{tag}] leaves {left:g} of the component at {site_name(site)}", key,
             error <= max(SLOT_TOL, SLOT_SHARE * size), f"error {error:.1e}, component {size:.1e}")


def run_fits(M, R, P, rb9):
    key = M["key"]
    for tag in ("rep", "acc"):
        if all(fit_saved(key, R, tag, name) for name in FIT_ORDER):
            continue
        images = fit_cache(M, tag, N_FIT_MEAN)
        hashes = cache_hashes(images)
        digest = hashlib.sha1("".join(hashes).encode()).hexdigest()
        gate(f"the {N_FIT_MEAN} fitting images [{tag}] are RB-9's", key,
             len(hashes) == N_FIT_MEAN
             and digest == rb9["R"]["fit_hashes"][f"{tag}_{N_FIT_MEAN}"], f"{len(hashes)} images")
        if rb9["fit"]:
            repeat_rb9_fit(M, tag, images, rb9["fit"][tag])
        stop_on_failure(key)
        for name in FIT_ORDER:
            if not fit_saved(key, R, tag, name):
                fit_arm(M, R, tag, name, images)
                check_fit(M, tag, name, images)
                save_result(key, R, P)
        if rb9["fit"]:
            # the first site is read on the intact model, so only the RPI differs from RB-9
            site = sites_of(key)[0]
            ours = component(slot_means(p2_fit_file(key, tag, FULL_MEAN), key)[site])
            theirs = component(slot_means(rb9["fit"][tag], key)[site])
            norm = np.linalg.norm
            R["first_site_component"][tag] = {
                "site": site_name(site),
                "rel_diff_per_image_vs_per_batch": float(norm(ours - theirs) / norm(theirs)),
                "norm_per_image": float(norm(ours)),
                "norm_per_batch": float(norm(theirs)),
            }
            save_result(key, R, P)


# Measurement
def measure_top1(M, R, P, name, ctx):
    acc, correct, hooks = accuracy(M, ctx)
    R["acc"][name] = {"acc": acc, "hooks": hooks, "n_images": len(correct)}
    P[name] = correct


def check_anchors(M, R, P, rb9):
    """RB-9's intact, floor and every-site arms again, with its one permutation per batch."""
    key, floor = M["key"], floor_name(M["key"])
    ref, passed = rb9["R"], []

    def same_ssdc(label, got, want):
        diff = max(abs(a - b) for a, b in zip(got, want))
        passed.append(gate(label, key, got == want, f"max |delta| {diff:.1e}"))

    SHUFFLE["mode"] = "repo"
    intact = measure(M, NullCtx())["ssdc"]
    same_ssdc("intact SSDC equals RB-9's", intact, ref["ssdc"]["baseline"]["ssdc"])
    SHUFFLE["mode"] = "batch"
    same_ssdc("our RPI sweep gives the repo's SSDC", measure(M, NullCtx())["ssdc"], intact)

    arms = {"baseline": ("baseline", NullCtx()), "floor": (floor, floor_ctx(M, floor))}
    if rb9["fit"]:
        sites = sites_of(key)
        edits = {tag: site_params(key, "mean", 1.0, slot_means(path, key))
                 for tag, path in rb9["fit"].items()}
        same_ssdc("SSDC with RB-9's fit equals RB-9's",
                  measure(M, edit_ctx(M, "mean", edits["rep"], sites))["ssdc"],
                  ref["ssdc"]["full_mean"]["ssdc"])
        for kind in ("mean", "offset"):
            arms[f"rb9_full_{kind}"] = f"full_{kind}", edit_ctx(M, kind, edits["acc"], sites)
    for name, (rb9_name, ctx) in arms.items():
        measure_top1(M, R, P, name, ctx)
        got, want = R["acc"][name], ref["acc"][rb9_name]
        same = got["acc"] == want["acc"] and got["hooks"] == want["hooks"]
        passed.append(gate(f"{name} top-1 equals RB-9's on every image", key,
                           same and np.array_equal(P[name], rb9["P"][rb9_name]),
                           f"{100 * got['acc']:.2f} vs {100 * want['acc']:.2f}"))
    R["anchors_ok"] = all(passed)
    save_result(key, R, P)


def run_arms(M, R, P):
    key, sites = M["key"], sites_of(M["key"])
    keep = ("ssdc", "hooks", "n_images", "probes", "sweeps", "sweeps_identical")

    def ssdc(name, make_ctx, readouts):
        r = measure_with_probes(M, make_ctx, readouts)
        R["ssdc"][name] = {k: r[k] for k in keep}
        save_result(key, R, P)

    if "baseline" not in R["ssdc"]:
        ssdc("baseline", NullCtx, full_readouts(key))
    if "floor" not in R["ssdc"]:
        ssdc("floor", lambda: floor_ctx(M, floor_name(key)), ())
    arms = [arm for step in LADDER for arm in (step, CONTROL[step])] + list(WITHIN.values())
    t0 = time.time()
    for i, name in enumerate(arms, 1):
        kind = ARMS[name][0]
        if name not in R["ssdc"]:
            edits = load_arm(key, "rep", name)
            readouts = full_readouts(key) if name in LADDER else control_readouts(key)
            ssdc(name, lambda: edit_ctx(M, kind, edits, sites), readouts)
        if name not in R["acc"]:
            edits = load_arm(key, "acc", name)
            measure_top1(M, R, P, name, edit_ctx(M, kind, edits, sites))
            save_result(key, R, P)
        print(f"    {i}/{len(arms)} {name} | {(time.time() - t0) / 60:.1f} min", flush=True)

    results = [R[part][name] for part in ("ssdc", "acc") for name in arms]
    n_hooks = sum(hooks_of(s) for s in sites)
    gate("every arm ran with all its hooks", key,
         all(r["hooks"] == n_hooks for r in results), str(n_hooks))
    gate("every arm saw every image", key,
         all(R["ssdc"][n]["n_images"] == N_SSDC and R["acc"][n]["n_images"] == N_ACC for n in arms))
    gate("every step was probed at every site", key,
         all(set(map(int, R["ssdc"][n]["probes"])) == set(full_readouts(key)) for n in LADDER))
    gate("repeated sweeps of an arm gave the same SSDC", key,
         all(r["sweeps_identical"] for r in R["ssdc"].values()))
    R["complete"] = True
    save_result(key, R, P)


def run_model(key, rb9):
    R, P = load_result(key)
    if R is None:
        spec = MODEL_SPECS[key]
        R = {"model": key, "name": spec["name"], "family": spec["family"], "config": CONFIG,
             "rules": RULES, "sites": [site_name(s) for s in sites_of(key)], "arms": ARMS,
             "fit_sha256": {}, "fit_rank": {}, "fit_seconds": {}, "first_site_component": {},
             "acc": {}, "ssdc": {}, "sessions": []}
    elif R.get("complete"):
        print(f"\n{key}: already complete")
        return
    SHUFFLE["mode"] = "repo"  # setup_model compares with the repo's own sweep
    M = setup_model(key)
    R["sessions"].append({**SESSION, "first_layer_rel_diff": M.get("first_layer_rel_diff")})
    stop_on_failure(key)
    check_anchors(M, R, P, rb9)
    stop_on_failure(key)
    SHUFFLE["mode"] = "image"
    run_fits(M, R, P, rb9)
    stop_on_failure(key)
    run_arms(M, R, P)


# Reading
def mean_se(d):
    return float(d.mean() * 100), float(d.std(ddof=1) / np.sqrt(len(d)) * 100)


def paired(a, b):
    return mean_se(a.astype(float) - b.astype(float))


def bounds(P, name):
    """Upper and lower bound, per image, on the part of a step's cost that is about position."""
    def cost(arm):
        return P["baseline"].astype(float) - P[arm].astype(float)

    if name not in WITHIN:
        return cost(name), cost(name)
    upper = cost(name) - (cost(CONTROL[name]) - cost(FULL_MEAN))
    return upper, cost(name) - cost(WITHIN[name])


def ladder_rows(key, R, P):
    ssdc = R["ssdc"]
    limit = ERASE_EXACT_X / 196
    floor = ssdc["floor"]["ssdc"][FINAL]
    span = ssdc["baseline"]["ssdc"][FINAL] - floor

    def leftover(arm):
        return max((p["exact"], readout_label(int(r))) for r, p in ssdc[arm]["probes"].items())

    F_cost = paired(P["baseline"], P["floor"])[0]
    exact, at = leftover("baseline")
    rows = [{"model": key, "step": "intact", "leftover_exact": exact, "leftover_at": at,
             "N_final": 1.0, "top1": 100 * P["baseline"].mean(), "C": 0.0, "F": F_cost}]
    for step, control in CONTROL.items():
        exact, at = leftover(step)
        over = sum(p["exact"] > limit for p in ssdc[step]["probes"].values())
        n_final = (ssdc[step]["ssdc"][FINAL] - floor) / span if span >= NORM_MIN_RANGE else None
        row = {"model": key, "step": step, "leftover_exact": exact, "leftover_at": at,
               "meets_criterion": exact <= limit, "sites_over_criterion": over,
               "N_final": n_final, "top1": 100 * P[step].mean(), "control": control, "F": F_cost}
        row["C"], row["C_se"] = paired(P["baseline"], P[step])
        row["C0"], row["C0_se"] = paired(P["baseline"], P[control])
        row["C_minus_C0"], row["diff_se"] = paired(P[control], P[step])
        row["share_of_F"] = row["C"] / F_cost if F_cost > 0 else None
        for name, values in zip(("upper", "lower"), bounds(P, step)):
            row[name], row[f"{name}_se"] = mean_se(values)
            row[f"{name}_share_of_F"] = row[name] / F_cost if F_cost > 0 else None
        row["control_leftover_exact"] = leftover(control)[0]
        if step in WITHIN:
            ranks = R["fit_rank"]["acc"][step]
            row |= {"rank_median": float(np.median(ranks)), "rank_max": max(ranks)}
            row["C_within"], row["C_within_se"] = paired(P["baseline"], P[WITHIN[step]])
            row["within_leftover_exact"] = leftover(WITHIN[step])[0]
        rows.append(row)
    return rows


def reading(rows):
    F_cost = rows[0]["F"]
    if F_cost <= 0:
        return "NOT READABLE (F <= 0)", None
    hit = next((r for r in rows[1:] if r["meets_criterion"]), None)
    if hit is None:
        return "CRITERION NOT REACHED", None
    if hit["step"].startswith("mean_"):
        clears = hit["C_minus_C0"] > READ_SE * hit["diff_se"]
    else:
        clears = hit["lower"] > READ_SE * hit["lower_se"]
    barely = hit["upper"] < READ_SHARE * F_cost
    used = hit["lower"] >= READ_SHARE * F_cost and clears
    if barely == used:  # both can hold if the bounds cross
        return "UNDECIDED", hit["step"]
    return "BARELY USED" if barely else "USED", hit["step"]


COLUMNS = ("step", "leftover exact (max over sites)", "at", "sites over the criterion",
           "N at the final output", "top-1", "cost C", "control cost", "cost of within",
           "upper bound", "lower bound", "rank (median)")


def table(rows):
    def se(r, name):
        return f"{r[name]:.2f} ± {r[name + '_se']:.2f}"

    def bound(r, name):
        share = r[f"{name}_share_of_F"]
        return se(r, name) + ("" if share is None else f" ({share:.1%} of F)")

    first = rows[0]
    lines = [COLUMNS, ("---",) * len(COLUMNS),
             ("intact", f"{first['leftover_exact']:.2%}", first["leftover_at"], "", "1.00",
              f"{first['top1']:.2f}", f"F = {first['F']:.2f}", "", "", "", "", "")]
    for r in rows[1:]:
        projected = r["step"] in WITHIN
        lines.append((
            r["step"], f"{r['leftover_exact']:.2%}", r["leftover_at"],
            str(r["sites_over_criterion"]),
            "" if pd.isna(r["N_final"]) else f"{r['N_final']:.2f}", f"{r['top1']:.2f}",
            se(r, "C"), se(r, "C0"), se(r, "C_within") if projected else "",
            bound(r, "upper"), bound(r, "lower"),
            f"{r['rank_median']:.0f}" if projected else ""))
    return ["| " + " | ".join(line) + " |" for line in lines]


def analyse():
    rows = []
    report = ["# P2 pilot", "", "Rules, fixed before the run:", ""] + [f"- {r}" for r in RULES]
    for key in MODELS_RUN:
        R = json.loads(result_file(key).read_text()) if result_file(key).exists() else {}
        if not R.get("complete"):
            print(f"{key}: not complete, left out of the report")
            continue
        gate("the rules are the ones stored before the first measurement", key, R["rules"] == RULES)
        steps = ladder_rows(key, R, load_npz(images_file(key)))
        verdict, step = reading(steps)
        title = f"## {MODEL_SPECS[key]['label']}: {verdict}" + (f" (at {step})" if step else "")
        report += ["", title, ""] + table(steps)
        rows += steps
    if not rows:
        return
    pd.DataFrame(rows).to_csv(OUT_DIR / "p2_ladder.csv", index=False)
    failed = [g for g in GATES if g["status"] == "FAIL"]
    n_passed = sum(g["status"] == "PASS" for g in GATES)
    report += ["", f"Checks in this session: {n_passed} passed, {len(failed)} failed."]
    report += [f"- failed, {g['scope']}: {g['gate']} ({g['detail']})" for g in failed]
    (OUT_DIR / "p2_report.md").write_text("\n".join(report) + "\n")
    print("\n" + "\n".join(report))


def main():
    print("\n" + "\n".join(RULES))
    check_shuffle()
    check_edits()
    check_hooks()
    stop_on_failure("checks")
    anchors = {key: load_anchor(key) for key in MODELS_RUN}
    for key, rb9 in anchors.items():
        if rb9 is None:
            continue
        try:
            run_model(key, rb9)
        except Exception as ex:
            traceback.print_exc()
            gate("model finished", key, False, repr(ex)[:200])
        if DEVICE == "cuda":
            torch.cuda.empty_cache()
    analyse()
    pd.DataFrame(GATES).to_csv(OUT_DIR / "p2_gate_report.csv", index=False)


if __name__ == "__main__":
    main()
