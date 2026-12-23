from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from common import charge
from common import h
from nn_common import binarize
from nn_common import fixed_scales
from nn_common import invert_h_middle_branch
from nn_common import LAYERS
from nn_common import weight_metrics

DTYPE = torch.float32
MEAN, STD = 0.1307, 0.3081
FASHION_STATS = (0.2860, 0.3530)
N_IN, N_OUT = 784, 10
CIFAR_RECORD = 1 + 3 * 32 * 32  # Toronto binary format: one label byte, then the R, G and B planes


def read_idx(path):
    data = Path(path).read_bytes()
    ndim = data[3]
    dims = [int.from_bytes(data[4 + 4 * i : 8 + 4 * i], "big") for i in range(ndim)]
    return np.frombuffer(data, dtype=np.uint8, offset=4 + 4 * ndim).reshape(dims)


def load_mnist(root, folder="MNIST", stats=(MEAN, STD)):
    raw = Path(root).expanduser() / folder / "raw"
    X_tr = read_idx(raw / "train-images-idx3-ubyte").reshape(-1, N_IN)
    y_tr = read_idx(raw / "train-labels-idx1-ubyte")
    X_te = read_idx(raw / "t10k-images-idx3-ubyte").reshape(-1, N_IN)
    y_te = read_idx(raw / "t10k-labels-idx1-ubyte")
    names = (
        ("train-images-idx3-ubyte", 2051),
        ("train-labels-idx1-ubyte", 2049),
        ("t10k-images-idx3-ubyte", 2051),
        ("t10k-labels-idx1-ubyte", 2049),
    )
    for name, magic in names:
        if int.from_bytes((raw / name).read_bytes()[:4], "big") != magic:
            raise ValueError(f"{raw / name} is not an MNIST idx file")
    if (len(X_tr), len(y_tr), len(X_te), len(y_te)) != (60000, 60000, 10000, 10000):
        raise ValueError(f"unexpected MNIST sizes under {raw}")

    def norm(X):
        return ((X.astype(np.float32) / 255.0) - stats[0]) / stats[1]

    return norm(X_tr), y_tr.astype(np.int64), norm(X_te), y_te.astype(np.int64)


def load_cifar(root, gray):
    raw = Path(root).expanduser() / "cifar-10-batches-bin"

    def read(names):
        data = np.concatenate([np.frombuffer((raw / n).read_bytes(), dtype=np.uint8) for n in names])
        if data.size % CIFAR_RECORD:
            raise ValueError(f"{raw}: size is not a multiple of the CIFAR-10 record")
        data = data.reshape(-1, CIFAR_RECORD)
        return (data[:, 1:].astype(np.float32) / 255.0).reshape(-1, 3, 1024), data[:, 0].astype(np.int64)

    X_tr, y_tr = read([f"data_batch_{i}.bin" for i in range(1, 6)])
    X_te, y_te = read(["test_batch.bin"])
    if (len(X_tr), len(X_te)) != (50000, 10000) or max(y_tr.max(), y_te.max()) >= N_OUT:
        raise ValueError(f"unexpected CIFAR-10 contents under {raw}")
    if gray:  # ITU-R 601 luma, as torchvision's Grayscale
        luma = np.array([0.299, 0.587, 0.114], dtype=np.float32)[:, None]
        X_tr, X_te = (luma * X_tr).sum(1, keepdims=True), (luma * X_te).sum(1, keepdims=True)
    # Per-channel standardisation by the 50k training images, as MNIST's constants are over its 60k.
    mean, std = X_tr.mean((0, 2), keepdims=True), X_tr.std((0, 2), keepdims=True)

    def norm(X):
        return ((X - mean) / std).reshape(len(X), -1)

    return norm(X_tr), y_tr, norm(X_te), y_te


def load_dataset(cfg):
    name = cfg.get("dataset", "mnist")
    if name == "mnist":
        return load_mnist(cfg["data_root"])
    if name == "fashionmnist":
        return load_mnist(cfg["data_root"], "FashionMNIST", FASHION_STATS)
    if name in ("cifar10", "cifar10gray"):
        return load_cifar(cfg["data_root"], gray=name == "cifar10gray")
    raise ValueError(f"unknown dataset {name!r}")


def layer_shapes(hidden, n_in):
    return {"W1": (hidden, n_in), "W2": (hidden, hidden), "W3": (N_OUT, hidden)}


def forward(W1, W2, W3, X, c):
    # W1 (R, h, N), W2 (R, h, h), W3 (R, 10, h); X (B, N) shared by all R runs -> logits (R, B, 10).
    a1 = c[0] * torch.matmul(X, W1.transpose(1, 2))
    a2 = c[1] * torch.bmm(torch.relu(a1), W2.transpose(1, 2))
    return c[2] * torch.bmm(torch.relu(a2), W3.transpose(1, 2))


def build_mnist_problem(cfg, seed, epochs, train_subset=None):
    X_tr, y_tr, X_te, y_te = load_dataset(cfg)
    split = np.random.default_rng(np.random.SeedSequence([cfg["master_seed"], 0xDA7A])).permutation(len(X_tr))
    val_idx, train_idx = split[: cfg["n_val"]], split[cfg["n_val"] :]
    if train_subset is not None:  # smoke tests only
        train_idx = train_idx[:train_subset]
    rng_init, rng_batch, rng_noise = [
        np.random.default_rng(s) for s in np.random.SeedSequence([cfg["master_seed"], seed]).spawn(3)
    ]
    shapes = layer_shapes(cfg["hidden"], X_tr.shape[1])
    w0, u0, v0, v0z = {}, {}, {}, {}
    for k, s in shapes.items():
        if cfg.get("init_dist", "normal") == "uniform":  # |w0| ~ U[0, 1) with a random sign: w0 ~ U(-1, 1)
            w = rng_init.uniform(-1.0, 1.0, size=s)
            while np.any(bad := np.abs(w) >= 1.0):
                w[bad] = rng_init.uniform(-1.0, 1.0, size=int(bad.sum()))
        else:
            w = rng_init.normal(0.0, cfg["init_std"], size=s)
            while np.any(bad := np.abs(w) >= cfg["init_clip"]):
                w[bad] = rng_init.normal(0.0, cfg["init_std"], size=int(bad.sum()))
        w0[k] = w
        u0[k] = rng_init.normal(cfg["u_mean"], cfg["u_std"], size=s)
        v0[k] = invert_h_middle_branch(u0[k], w)
        v0z[k] = invert_h_middle_branch(np.zeros_like(w), w)  # the u = 0 branch: same w0, v alone
        if max(np.max(np.abs(h(u0[k], v0[k]) - w)), np.max(np.abs(h(np.zeros_like(w), v0z[k]) - w))) > 1e-12:
            raise RuntimeError(f"inversion of h failed on {k}")
    B = cfg["batch_size"]
    n = len(train_idx)
    per_epoch = n // B
    order = np.concatenate([rng_batch.permutation(n)[: per_epoch * B] for _ in range(epochs)]).reshape(-1, B)
    flip_u = rng_noise.random(order.shape, dtype=np.float32)
    flip_class = rng_noise.integers(N_OUT, size=order.shape)
    return {
        "X_train": X_tr[train_idx],
        "y_train": y_tr[train_idx],
        "X_val": X_tr[val_idx],
        "y_val": y_tr[val_idx],
        "X_test": X_te,
        "y_test": y_te,
        "w0": w0,
        "u0": u0,
        "v0": v0,
        "v0z": v0z,
        "order": order,
        "flip_u": flip_u,
        "flip_class": flip_class,
        "steps_per_epoch": per_epoch,
        "n_in": X_tr.shape[1],
        "p": sum(int(np.prod(s)) for s in shapes.values()),
    }


def train_mnist_ensemble(prob, runs, cfg, device, progress=True):
    c = fixed_scales(prob["n_in"], cfg["hidden"])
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

    is_par = np.array([r["model"].startswith("parameterized") for r in runs])
    perm = np.concatenate([np.flatnonzero(is_par), np.flatnonzero(~is_par)])
    runs_o = [runs[i] for i in perm]
    Rp, R = int(is_par.sum()), len(runs)
    lr = tt([r["lr"] for r in runs_o])
    rho = tt([r["rho"] for r in runs_o])
    lam = tt([r["lam"] for r in runs_o[Rp:]])

    def stack(d, n):
        return {k: tt(np.broadcast_to(d[k], (n, *d[k].shape)).copy()).requires_grad_(True) for k in LAYERS}

    # parameterized: the paper's init u0 ~ N(0.1, 0.02^2); parameterized_u0: u0 = 0 (an invariant branch), with v0
    # solved so that h(0, v0) = w0. Both start from the same effective weights w0.
    on_branch = [r["model"] == "parameterized_u0" for r in runs_o[:Rp]]

    def stack_rows(rows, shape):
        return tt(np.stack(rows) if rows else np.zeros((0, *shape))).requires_grad_(True)

    U = {
        k: stack_rows([np.zeros_like(prob["u0"][k]) if z else prob["u0"][k] for z in on_branch], prob["u0"][k].shape)
        for k in LAYERS
    }
    V = {
        k: stack_rows([prob["v0z"][k] if z else prob["v0"][k] for z in on_branch], prob["v0"][k].shape) for k in LAYERS
    }
    W = stack(prob["w0"], R - Rp)
    params = [*U.values(), *V.values(), *W.values()]
    lr_of = [lr[:Rp]] * 6 + [lr[Rp:]] * 3

    def current():
        return {k: torch.cat([h(U[k], V[k]), W[k]], dim=0) for k in LAYERS}

    failed = np.zeros(R, dtype=bool)
    fail_step = np.full(R, -1, dtype=np.int64)
    fail_reason = np.array([""] * R, dtype=object)
    hist = {}

    def evaluate(Ws, X, y):
        correct = torch.zeros(R, device=device)
        ce = torch.zeros(R, device=device, dtype=torch.float64)
        for i in range(0, len(X), cfg["eval_chunk"]):
            logits = forward(Ws["W1"], Ws["W2"], Ws["W3"], X[i : i + cfg["eval_chunk"]], c)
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
            vflat = torch.cat([V[k].flatten(1) for k in LAYERS], 1)
            row["charge_rms"] = torch.cat([charge(uflat, vflat).double().pow(2).mean(1).sqrt(), nanp])
            row["mean_abs_u"] = torch.cat([uflat.double().abs().mean(1), nanp])
            fail_t = torch.as_tensor(failed, device=device)
            for k, v in row.items():
                v = v.double()
                v = torch.where(fail_t, torch.full_like(v, float("nan")), v) if k != "epoch" else v
                hist.setdefault(k, []).append(v.cpu().numpy())
            if progress:
                va = hist["val_acc"][-1]
                print(f"  epoch {epoch}: failed {int(failed.sum())}/{R}; max val acc {np.nanmax(va):.4f}", flush=True)

    def check(step):
        with torch.no_grad():
            lat = torch.stack([torch.cat([U[k].flatten(1), V[k].flatten(1)], 1).abs().amax(1) for k in LAYERS], 1)
            Wc = current()
            wmax = torch.stack([Wc[k].flatten(1).abs().amax(1) for k in LAYERS], 1).amax(1)
            lat = lat.amax(1)
            nonfinite = ~torch.isfinite(wmax)
            nonfinite[:Rp] |= ~torch.isfinite(lat)
            over_w = wmax > cfg["weight_limit"]
            over_lat = torch.zeros_like(over_w)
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
    for step in range(1, steps + 1):
        idx = order[step - 1]
        xb, yb = X_train[idx], y_train[idx]
        # Label noise: with probability rho the label is redrawn uniformly over all classes, the true one included.
        flip = flip_u[step - 1][None] < rho[:, None]
        labels = torch.where(flip, flip_class[step - 1][None], yb[None])
        Wp = {k: h(U[k], V[k]) for k in LAYERS}
        logits = torch.cat([forward(Wp["W1"], Wp["W2"], Wp["W3"], xb, c), forward(W["W1"], W["W2"], W["W3"], xb, c)])
        ce = F.cross_entropy(logits.transpose(1, 2), labels, reduction="none").mean(1)
        penalty = sum(((W[k] ** 2 - 1) ** 2).flatten(1).sum(1) for k in LAYERS)
        loss = ce.sum() + (lam / p * penalty).sum()
        grads = torch.autograd.grad(loss, params)
        with torch.no_grad():
            for P, G, L in zip(params, grads, lr_of, strict=True):
                P.sub_(L.view(-1, *([1] * (P.dim() - 1))) * G)
        if step % cfg["check_every"] == 0 or step == steps:
            check(step)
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
        # Final w = h(u, v) (or W) of every run, float32, in the order of `runs`; NaN for the failed runs
        # (as cnn_common.train_cnn_ensemble; read by diagnose_concentration.py).
        bad = torch.as_tensor(failed[inv], device=device)
        final_weights = {}
        with torch.no_grad():
            for k, v in Wc.items():
                v = v[torch.as_tensor(inv, device=device)]
                final_weights[k] = torch.where(bad.view(-1, *[1] * (v.dim() - 1)), float("nan"), v).float().cpu().numpy()
    history = {k: np.stack(v)[:, inv] for k, v in hist.items()}
    return {
        "history": history,
        "final_hist": final_hist[inv],
        "final_weights": final_weights,
        "hist_edges": edges,
        "failed": failed[inv],
        "fail_step": fail_step[inv],
        "fail_reason": fail_reason[inv],
    }
