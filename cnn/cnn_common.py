from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from common import charge
from common import h
from mnist_common import load_dataset
from nn_common import binarize
from nn_common import invert_h_middle_branch
from nn_common import RELU_VAR

DTYPE = torch.float32
# Layer names follow the architecture (cnn_config.ARCHS): convolutions K1..Kn, then the read-out W{n+1}. Every
# function below takes the layer list from the order of the shapes / weights dict (convolutions first, read-out last).
IMAGE_SHAPES = {
    "mnist": (1, 28, 28),
    "fashionmnist": (1, 28, 28),
    "cifar10": (3, 32, 32),
    "cifar10gray": (1, 32, 32),
}
N_CLASSES = {"mnist": 10, "fashionmnist": 10, "cifar10": 10, "cifar10gray": 10}


def layer_shapes(cfg, image_shape, n_out=10):
    # Conv kernels (out, in, k, k) and the read-out (classes, features). Every entry is one weight w = h(u, v) of the
    # parametrised model: the kernels are the CNN's weights, so they are what gets parametrised (and binarised).
    k, pad = cfg["kernel"], cfg["kernel"] // 2
    c_in, size = image_shape[0], image_shape[1]
    shapes = {}
    for i, (c_out, stride) in enumerate(zip(cfg["channels"], cfg["strides"], strict=True)):
        shapes[f"K{i + 1}"] = (c_out, c_in, k, k)
        c_in, size = c_out, (size + 2 * pad - k) // stride + 1
    shapes[f"W{len(cfg['channels']) + 1}"] = (n_out, c_in * size * size)
    return shapes


def fixed_scales(shapes):
    # As nn_common.fixed_scales: 1/sqrt(fan_in) on the standardised input, 1/sqrt(Var[ReLU] * fan_in) after each ReLU,
    # with fan_in = in_channels * k * k for a convolution. A +-1 network then keeps unit-scale pre-activations.
    fan_in = [int(np.prod(s[1:])) for s in shapes.values()]
    return (1.0 / np.sqrt(fan_in[0]), *(1.0 / np.sqrt(RELU_VAR * f) for f in fan_in[1:]))


def forward(Ws, X, c, cfg):
    # Ws[k]: (R, *shape) for R runs; X (B, C, H, W) shared by all runs -> logits (R, B, classes).
    # The R networks run as one grouped convolution: the first layer stacks the R kernels as R * c1 output channels
    # of the same input; every later layer uses groups=R, so run r only sees its own channels.
    R, B, pad = Ws["K1"].shape[0], X.shape[0], cfg["kernel"] // 2
    *conv, readout = Ws
    a = X
    for i, (name, stride) in enumerate(zip(conv, cfg["strides"], strict=True)):
        K = Ws[name]
        a = c[i] * F.conv2d(
            a if i == 0 else torch.relu(a), K.reshape(-1, *K.shape[2:]), stride=stride, padding=pad, groups=1 if i == 0 else R
        )
    z = torch.relu(a).reshape(B, R, -1)  # channels are contiguous per run, so this is each run's (C, H, W) flattened
    return c[-1] * torch.einsum("brf,rkf->rbk", z, Ws[readout])


def weight_metrics(Ws, tols):
    # As nn_common.weight_metrics, over this network's layers.
    flat = torch.cat([Ws[k].flatten(1) for k in Ws], dim=1)
    dist = (flat.abs() - 1).abs()
    out = {"bin_dist_mean": dist.mean(1), "bin_dist_max": dist.max(1).values}
    for tol in tols:
        out[f"frac_near_{tol:g}"] = (dist < tol).double().mean(1)
    out["frac_pos"] = (flat > 0).double().mean(1)
    out["frac_near_plus"] = ((flat - 1).abs() < 0.1).double().mean(1)
    out["frac_near_minus"] = ((flat + 1).abs() < 0.1).double().mean(1)
    for k in Ws:
        out[f"frac_pos_{k}"] = (Ws[k].flatten(1) > 0).double().mean(1)
        out[f"frac_near_0.1_{k}"] = (((Ws[k].flatten(1).abs() - 1).abs()) < 0.1).double().mean(1)
    return out


def load_cnn_data(cfg):
    # Images (N, C, H, W) and the train / validation index split, fixed by master_seed (the same for every seed).
    X_tr, y_tr, X_te, y_te = load_dataset(cfg)
    image_shape = IMAGE_SHAPES[cfg["dataset"]]
    X_tr, X_te = X_tr.reshape(-1, *image_shape), X_te.reshape(-1, *image_shape)
    split = np.random.default_rng(np.random.SeedSequence([cfg["master_seed"], 0xDA7A])).permutation(len(X_tr))
    return X_tr, y_tr, X_te, y_te, split[: cfg["n_val"]], split[cfg["n_val"] :]


def build_cnn_problem(cfg, seed, epochs, train_subset=None):
    X_tr, y_tr, X_te, y_te, val_idx, train_idx = load_cnn_data(cfg)
    n_out = N_CLASSES[cfg["dataset"]]
    image_shape = IMAGE_SHAPES[cfg["dataset"]]
    if train_subset is not None:  # smoke tests only
        train_idx = train_idx[:train_subset]
    rng_init, rng_batch, rng_noise = [
        np.random.default_rng(s) for s in np.random.SeedSequence([cfg["master_seed"], seed]).spawn(3)
    ]
    shapes = layer_shapes(cfg, image_shape, n_out)
    w0, u0, v0 = {}, {}, {}
    for k, s in shapes.items():
        if cfg.get("init_dist", "normal") == "uniform":  # w0 ~ U(-1, 1)
            w = rng_init.uniform(-1.0, 1.0, size=s)
            while np.any(bad := np.abs(w) >= 1.0):
                w[bad] = rng_init.uniform(-1.0, 1.0, size=int(bad.sum()))
        else:  # N(0, init_std^2) truncated at init_clip
            w = rng_init.normal(0.0, cfg["init_std"], size=s)
            while np.any(bad := np.abs(w) >= cfg["init_clip"]):
                w[bad] = rng_init.normal(0.0, cfg["init_std"], size=int(bad.sum()))
        w0[k] = w
        u0[k] = rng_init.normal(cfg["u_mean"], cfg["u_std"], size=s)
        v0[k] = invert_h_middle_branch(u0[k], w)  # h(u0, v0) = w0: every model starts from the same weights
        if np.max(np.abs(h(u0[k], v0[k]) - w)) > 1e-12:
            raise RuntimeError(f"inversion of h failed on {k}")
    B = cfg["batch_size"]
    n = len(train_idx)
    per_epoch = n // B
    order = np.concatenate([rng_batch.permutation(n)[: per_epoch * B] for _ in range(epochs)]).reshape(-1, B)
    flip_u = rng_noise.random(order.shape, dtype=np.float32)
    flip_class = rng_noise.integers(n_out, size=order.shape)
    return {
        "X_train": X_tr[train_idx],
        "y_train": y_tr[train_idx],
        "X_val": X_tr[val_idx],
        "y_val": y_tr[val_idx],
        "X_test": X_te,
        "y_test": y_te,
        "shapes": shapes,
        "w0": w0,
        "u0": u0,
        "v0": v0,
        "order": order,
        "flip_u": flip_u,
        "flip_class": flip_class,
        "steps_per_epoch": per_epoch,
        "p": sum(int(np.prod(s)) for s in shapes.values()),
    }


def train_cnn_ensemble(prob, runs, cfg, device, progress=True):
    LAYERS = tuple(prob["shapes"])  # K1..Kn, then the read-out
    c = fixed_scales(prob["shapes"])
    dev = {"device": device, "dtype": DTYPE}

    def tt(a):
        return torch.as_tensor(np.asarray(a), **dev)

    X_train = tt(prob["X_train"])
    y_train = torch.as_tensor(prob["y_train"], device=device)
    sets = {
        "train": (X_train, y_train),
        "val": (tt(prob["X_val"]), torch.as_tensor(prob["y_val"], device=device)),
        "test": (tt(prob["X_test"]), torch.as_tensor(prob["y_test"], device=device)),
    }
    order = torch.as_tensor(prob["order"], device=device)
    flip_u = torch.as_tensor(prob["flip_u"], device=device)
    flip_class = torch.as_tensor(prob["flip_class"], device=device)
    steps, spe, p = len(order), prob["steps_per_epoch"], prob["p"]

    # Parametrised runs first: their weights are h(U, V); the others (regularized, vanilla) train W directly.
    is_par = np.array([r["model"] == "parameterized" for r in runs])
    perm = np.concatenate([np.flatnonzero(is_par), np.flatnonzero(~is_par)])
    runs_o = [runs[i] for i in perm]
    Rp, R = int(is_par.sum()), len(runs)
    lr = tt([r["lr"] for r in runs_o])
    rho = tt([r["rho"] for r in runs_o])
    lam = tt([r["lam"] for r in runs_o[Rp:]])

    def stack(d, n):
        return {k: tt(np.broadcast_to(d[k], (n, *d[k].shape)).copy()).requires_grad_(True) for k in LAYERS}

    U, V, W = stack(prob["u0"], Rp), stack(prob["v0"], Rp), stack(prob["w0"], R - Rp)
    params = [*U.values(), *V.values(), *W.values()]
    lr_of = [lr[:Rp]] * (2 * len(LAYERS)) + [lr[Rp:]] * len(LAYERS)

    def current():
        return {k: torch.cat([h(U[k], V[k]), W[k]], dim=0) for k in LAYERS}

    failed = np.zeros(R, dtype=bool)
    fail_step = np.full(R, -1, dtype=np.int64)
    fail_reason = np.array([""] * R, dtype=object)
    hist, step_hist = {}, {}

    def masked(row):
        # Every series of a failed run is NaN from its failure on (the step / epoch counters excepted).
        fail_t = torch.as_tensor(failed, device=device)
        return {
            k: v.double() if k in ("epoch", "step") else torch.where(fail_t, torch.full_like(v.double(), float("nan")), v.double())
            for k, v in row.items()
        }

    def charge_metrics():
        # Charge chi = common.charge(u, v) of every weight w = h(u, v) (arXiv:2601.06597, Eq. 22), in float64: its RMS
        # ||chi||_2 / sqrt(p) and second moment M_{2,w} = <chi^2> = RMS^2 over all weights (Fig. 2d, e), and the RMS
        # of each layer. NaN for the models without latents (regularized, vanilla).
        nanp = torch.full((R - Rp,), float("nan"), device=device, dtype=torch.float64)
        chi2 = {k: charge(U[k].double(), V[k].double()).pow(2).flatten(1) for k in LAYERS}
        m2 = torch.cat(list(chi2.values()), 1).mean(1)
        out = {"charge_rms": torch.cat([m2.sqrt(), nanp]), "charge_m2": torch.cat([m2, nanp])}
        for k in LAYERS:
            out[f"charge_rms_{k}"] = torch.cat([chi2[k].mean(1).sqrt(), nanp])
        return out

    def log_charge(step):
        # The charge every cfg["charge_every"] SGD steps (the paper's x-axis); cheap, as it needs no evaluation pass.
        with torch.no_grad():
            row = {"step": torch.full((R,), float(step), device=device, dtype=torch.float64), **charge_metrics()}
            for k, v in masked(row).items():
                step_hist.setdefault(k, []).append(v.cpu().numpy())

    def evaluate(Ws, X, y):
        correct = torch.zeros(R, device=device)
        ce = torch.zeros(R, device=device, dtype=torch.float64)
        for i in range(0, len(X), cfg["eval_chunk"]):
            logits = forward(Ws, X[i : i + cfg["eval_chunk"]], c, cfg)
            yy = y[i : i + cfg["eval_chunk"]]
            correct += (logits.argmax(-1) == yy[None]).sum(1)
            ce += F.cross_entropy(logits.transpose(1, 2), yy[None].expand(R, -1), reduction="none").sum(1).double()
        return correct.double() / len(X), ce / len(X)

    def log(epoch):
        with torch.no_grad():
            Wc = current()
            Wb = {k: binarize(v) for k, v in Wc.items()}
            row = {"epoch": torch.full((R,), float(epoch), device=device, dtype=torch.float64)}
            for name, (X, y) in sets.items():
                row[f"{name}_acc"], row[f"{name}_ce"] = evaluate(Wc, X, y)
                row[f"{name}_acc_bin"], row[f"{name}_ce_bin"] = evaluate(Wb, X, y)
            row.update(weight_metrics(Wc, cfg["near_tols"]))
            nanp = torch.full((R - Rp,), float("nan"), device=device, dtype=torch.float64)
            uflat = torch.cat([U[k].flatten(1) for k in LAYERS], 1)
            row.update(charge_metrics())
            row["mean_abs_u"] = torch.cat([uflat.double().abs().mean(1), nanp])
            for k, v in masked(row).items():
                hist.setdefault(k, []).append(v.cpu().numpy())
            if progress:
                va = hist["val_acc"][-1]
                print(f"  epoch {epoch}: failed {int(failed.sum())}/{R}; max val acc {np.nanmax(va):.4f}", flush=True)

    def check(step):
        with torch.no_grad():
            Wc = current()
            wmax = torch.stack([Wc[k].flatten(1).abs().amax(1) for k in LAYERS], 1).amax(1)
            nonfinite = ~torch.isfinite(wmax)
            over_w = wmax > cfg["weight_limit"]
            over_lat = torch.zeros_like(over_w)
            if Rp:
                lat = torch.stack([torch.cat([U[k].flatten(1), V[k].flatten(1)], 1).abs().amax(1) for k in LAYERS], 1)
                lat = lat.amax(1)
                nonfinite[:Rp] |= ~torch.isfinite(lat)
                over_lat[:Rp] = lat > cfg["latent_limit"]
            nonfinite, over_w, over_lat = (t.cpu().numpy() for t in (nonfinite, over_w, over_lat))
            new = (nonfinite | over_w | over_lat) & ~failed
            if new.any():
                failed[new] = True
                fail_step[new] = step
                for j in np.flatnonzero(new):
                    fail_reason[j] = "nonfinite" if nonfinite[j] else ("weight_limit" if over_w[j] else "latent_limit")
                mask = torch.as_tensor(failed, device=device)
                lr.masked_fill_(mask, 0.0)
                for k in LAYERS:
                    U[k][mask[:Rp]] = 0.0
                    V[k][mask[:Rp]] = 0.0
                    W[k][mask[Rp:]] = 0.0

    log(0)
    log_charge(0)
    for step in range(1, steps + 1):
        idx = order[step - 1]
        xb, yb = X_train[idx], y_train[idx]
        # Label noise: with probability rho the label is redrawn uniformly over all classes, the true one included.
        flip = flip_u[step - 1][None] < rho[:, None]
        labels = torch.where(flip, flip_class[step - 1][None], yb[None])
        logits = forward(current(), xb, c, cfg)
        ce = F.cross_entropy(logits.transpose(1, 2), labels, reduction="none").mean(1)
        penalty = sum(((W[k] ** 2 - 1) ** 2).flatten(1).sum(1) for k in LAYERS)  # zero for vanilla (lam = 0)
        loss = ce.sum() + (lam / p * penalty).sum()
        grads = torch.autograd.grad(loss, params)
        with torch.no_grad():
            for P, G, L in zip(params, grads, lr_of, strict=True):
                P.sub_(L.view(-1, *([1] * (P.dim() - 1))) * G)
        if step % cfg["check_every"] == 0 or step == steps:
            check(step)
        if step % cfg["charge_every"] == 0 or step == steps:
            log_charge(step)
        if step % spe == 0 or step == steps:
            log(step // spe)

    # Bin width 0.01; the outermost bins hold whatever lies beyond +-4, so every weight is counted.
    edges = np.linspace(-4.0, 4.0, 801)
    with torch.no_grad():
        Wc = current()
        flat = torch.cat([Wc[k].flatten(1) for k in LAYERS], 1).double().clamp(-4.0, 4.0)
        final_hist = np.stack([torch.histc(flat[r], bins=800, min=-4.0, max=4.0).cpu().numpy() for r in range(R)])
    final_hist[failed] = np.nan
    inv = np.argsort(perm)
    final_weights = None
    if cfg.get("save_weights", False):
        # Final w = h(u, v) (or W) of every run, float32, in the order of `runs`; NaN for the failed runs.
        bad = torch.as_tensor(failed[inv], device=device)
        final_weights = {}
        with torch.no_grad():
            for k, v in Wc.items():
                v = v[torch.as_tensor(inv, device=device)]
                final_weights[k] = torch.where(bad.view(-1, *[1] * (v.dim() - 1)), float("nan"), v).float().cpu().numpy()
    history = {k: np.stack(v)[:, inv] for k, v in hist.items()}
    step_history = {k: np.stack(v)[:, inv] for k, v in step_hist.items()}
    return {
        "history": history,
        "step_history": step_history,
        "final_hist": final_hist[inv],
        "final_weights": final_weights,
        "hist_edges": edges,
        "failed": failed[inv],
        "fail_step": fail_step[inv],
        "fail_reason": fail_reason[inv],
    }
