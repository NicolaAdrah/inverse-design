import math
from dataclasses import dataclass

import numpy as np
import torch

from common import charge
from common import h

DTYPE = torch.float64
LAYERS = ("W1", "W2", "W3")


def layer_shapes(n_in, width):
    return {"W1": (width, n_in), "W2": (width, width), "W3": (width,)}


RELU_VAR = (math.pi - 1) / (2 * math.pi)  # Var[ReLU(z)], z ~ N(0, 1)


def fixed_scales(n_in, width):
    # Fixed fan-in factors, identical in teacher and student: unit-variance first pre-activation for
    # x ~ N(0, I); 1/sqrt(Var[ReLU] * fan_in) after each ReLU, which gives a +-1 teacher an output
    # std of ~1 (as the paper's Ising targets).
    return (1.0 / math.sqrt(n_in), 1.0 / math.sqrt(RELU_VAR * width), 1.0 / math.sqrt(RELU_VAR * width))


def forward_each(W1, W2, W3, x, c):
    # One sample per run: W1 (R, h, N), W2 (R, h, h), W3 (R, h), x (R, N) -> (R,).
    a1 = c[0] * torch.einsum("rij,rj->ri", W1, x)
    a2 = c[1] * torch.einsum("rij,rj->ri", W2, torch.relu(a1))
    return c[2] * torch.einsum("ri,ri->r", W3, torch.relu(a2))


def forward(W1, W2, W3, X, c):
    # W1 (R, h, N), W2 (R, h, h), W3 (R, h); X (M, N) shared by all R runs -> (R, M). No biases.
    a1 = c[0] * torch.einsum("rij,mj->rmi", W1, X)
    a2 = c[1] * torch.einsum("rij,rmj->rmi", W2, torch.relu(a1))
    return c[2] * torch.einsum("ri,rmi->rm", W3, torch.relu(a2))


def binarize(W):
    return torch.where(W >= 0, torch.ones_like(W), -torch.ones_like(W))


def invert_h_middle_branch(u, w, iters=200):
    # Solve h(u, v) = w for v on the branch |v| < sqrt(1 + u^2), where dh/dv = 3(1 + u^2 - v^2)/2 > 0.
    lo, hi = -np.sqrt(1 + u * u), np.sqrt(1 + u * u)
    if not np.all(np.abs(w) < 1.0):
        raise ValueError("|w0| must be < 1 to lie on the middle branch")
    for _ in range(iters):
        mid = (lo + hi) / 2
        above = h(u, mid) > w
        hi, lo = np.where(above, mid, hi), np.where(above, lo, mid)
    return (lo + hi) / 2


@dataclass
class TSProblem:
    n_in: int
    width: int
    p: int
    n_train: int
    teacher: dict
    X_train: np.ndarray
    y_train: np.ndarray
    X_val: np.ndarray
    y_val: np.ndarray
    X_test: np.ndarray
    y_test: np.ndarray
    w0: dict
    u0: dict
    v0: dict
    idx: np.ndarray
    z: np.ndarray


def build_ts_problem(cfg, seed, steps, data_seed=None):
    # seed: the init and training streams; data_seed (default: seed): the teacher and the data.
    n_in, width = cfg["n_in"], cfg["width"]
    shapes = layer_shapes(n_in, width)
    p = sum(int(np.prod(s)) for s in shapes.values())
    n_train = round(cfg["train_ratio"] * p)
    data = np.random.SeedSequence([cfg["master_seed"], seed if data_seed is None else data_seed]).spawn(7)
    own = np.random.SeedSequence([cfg["master_seed"], seed]).spawn(7)
    rng_teacher, rng_train, rng_val, rng_test = [np.random.default_rng(s) for s in data[:4]]
    rng_init, rng_batch, rng_noise = [np.random.default_rng(s) for s in own[4:]]
    teacher = {k: rng_teacher.choice([-1.0, 1.0], size=s) for k, s in shapes.items()}
    c = fixed_scales(n_in, width)
    T = {k: torch.as_tensor(v, dtype=DTYPE)[None] for k, v in teacher.items()}

    def sample(rng, m):
        X = rng.standard_normal((m, n_in))
        with torch.no_grad():
            y = forward(T["W1"], T["W2"], T["W3"], torch.as_tensor(X, dtype=DTYPE), c)[0].numpy()
        return X, y

    X_train, y_train = sample(rng_train, n_train)
    X_val, y_val = sample(rng_val, cfg["n_val"])
    X_test, y_test = sample(rng_test, cfg["n_test"])

    w0, u0, v0 = {}, {}, {}
    for k, s in shapes.items():
        w = rng_init.normal(0.0, cfg["init_std"], size=s)
        while np.any(bad := np.abs(w) >= cfg["init_clip"]):  # truncated normal, by redraw
            w[bad] = rng_init.normal(0.0, cfg["init_std"], size=int(bad.sum()))
        w0[k] = w
        u0[k] = rng_init.normal(cfg["u_mean"], cfg["u_std"], size=s)
        v0[k] = invert_h_middle_branch(u0[k], w)
        if np.max(np.abs(h(u0[k], v0[k]) - w)) > 1e-13:
            raise RuntimeError(f"inversion of h failed on {k}")

    idx = rng_batch.integers(n_train, size=steps)
    z = rng_noise.standard_normal(steps)
    return TSProblem(
        n_in=n_in,
        width=width,
        p=p,
        n_train=n_train,
        teacher=teacher,
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        X_test=X_test,
        y_test=y_test,
        w0=w0,
        u0=u0,
        v0=v0,
        idx=idx,
        z=z,
    )


def weight_metrics(Ws, tols):
    # Ws: dict layer -> (R, ...) tensor. Distance to the nearest of +-1 and the +1/-1 balance, per run.
    flat = torch.cat([Ws[k].flatten(1) for k in LAYERS], dim=1)
    dist = (flat.abs() - 1).abs()
    out = {"bin_dist_mean": dist.mean(1), "bin_dist_max": dist.max(1).values}
    for tol in tols:
        out[f"frac_near_{tol:g}"] = (dist < tol).double().mean(1)
    out["frac_pos"] = (flat > 0).double().mean(1)
    out["frac_near_plus"] = ((flat - 1).abs() < 0.1).double().mean(1)
    out["frac_near_minus"] = ((flat + 1).abs() < 0.1).double().mean(1)
    for k in LAYERS:
        out[f"frac_pos_{k}"] = (Ws[k].flatten(1) > 0).double().mean(1)
    return out


def teacher_balance(teacher):
    flat = np.concatenate([teacher[k].ravel() for k in LAYERS])
    out = {"frac_pos": float((flat > 0).mean())}
    for k in LAYERS:
        out[f"frac_pos_{k}"] = float((teacher[k] > 0).mean())
    return out


def train_ensemble(probs, settings, cfg, device, log_every, progress_every=None):
    # One run per (setting, randomisation); the runs of a randomisation share its data and its random streams.
    # Run r belongs to setting position o = r // P of the latent-first order and randomisation p = r % P.
    P, first = len(probs), probs[0]
    steps = len(first.idx)
    c = fixed_scales(first.n_in, first.width)
    dev = {"device": device, "dtype": DTYPE}

    def tt(a):
        return torch.as_tensor(np.asarray(a), **dev)

    def stacked(name):
        return tt(np.stack([getattr(q, name) for q in probs]))

    X_train, y_train = stacked("X_train"), stacked("y_train")
    splits = {
        "train": (X_train, y_train),
        "val": (stacked("X_val"), stacked("y_val")),
        "test": (stacked("X_test"), stacked("y_test")),
    }
    idx = torch.as_tensor(np.stack([q.idx for q in probs]), device=device)
    z = stacked("z")

    latent = [i for i, s in enumerate(settings) if s["model"] == "parameterized"]
    order = latent + [i for i in range(len(settings)) if i not in set(latent)]
    S, Sp = len(order), len(latent)
    R, Rp = S * P, Sp * P
    o_of, p_of = np.arange(R) // P, np.arange(R) % P
    p_t, rows = torch.as_tensor(p_of, device=device), torch.arange(P, device=device)
    of_rand = [torch.arange(S, device=device) * P + p for p in range(P)]
    per_run = lambda key: tt([settings[order[o]][key] for o in o_of])  # noqa: E731
    lr, sig = per_run("lr"), per_run("sigma")
    lam = per_run("lam")[Rp:]

    def params(field, count):
        return {
            k: tt(np.tile(np.stack([getattr(q, field)[k] for q in probs]), (count, *[1] * first.w0[k].ndim))).requires_grad_(True)
            for k in LAYERS
        }

    U, V, W = params("u0", Sp), params("v0", Sp), params("w0", S - Sp)
    all_params = [*U.values(), *V.values(), *W.values()]
    lr_of = [lr[:Rp]] * 6 + [lr[Rp:]] * 3

    def current():
        return {k: torch.cat([h(U[k], V[k]), W[k]], dim=0) for k in LAYERS}

    failed = np.zeros(R, dtype=bool)
    fail_step = np.full(R, -1, dtype=np.int64)
    hist = {}

    def log(step):
        with torch.no_grad():
            Wc = current()
            Wb = {k: binarize(v) for k, v in Wc.items()}
            row = {}
            for name, (X, y) in splits.items():
                cont, disc = torch.zeros(R, **dev), torch.zeros(R, **dev)
                for p, runs in enumerate(of_rand):
                    cont[runs] = ((forward(*(Wc[k][runs] for k in LAYERS), X[p], c) - y[p]) ** 2).mean(1)
                    disc[runs] = ((forward(*(Wb[k][runs] for k in LAYERS), X[p], c) - y[p]) ** 2).mean(1)
                row[f"{name}_mse"], row[f"{name}_mse_bin"] = cont, disc
            metrics = weight_metrics(Wc, cfg["near_tols"])
            row |= {k: metrics[k] for k in ("bin_dist_mean", "frac_pos", *(f"frac_near_{t:g}" for t in cfg["near_tols"]))}
            nanp = torch.full((R - Rp,), float("nan"), **dev)
            uflat = torch.cat([U[k].flatten(1) for k in LAYERS], 1)
            vflat = torch.cat([V[k].flatten(1) for k in LAYERS], 1)
            row["charge_rms"] = torch.cat([charge(uflat, vflat).pow(2).mean(1).sqrt(), nanp])
            row["mean_abs_u"] = torch.cat([uflat.abs().mean(1), nanp])
            row["mean_abs_v"] = torch.cat([vflat.abs().mean(1), nanp])
            fail_t = torch.as_tensor(failed, device=device)
            for k, v in row.items():
                hist.setdefault(k, []).append(torch.where(fail_t, torch.full_like(v, float("nan")), v).cpu().numpy())
            hist.setdefault("step", []).append(step)

    def check(step):
        with torch.no_grad():
            Wc = current()
            wmax = torch.stack([Wc[k].flatten(1).abs().amax(1) for k in LAYERS], 1).amax(1)
            bad = ~torch.isfinite(wmax) | (wmax > cfg["weight_limit"])
            if Rp:
                lat = torch.stack([torch.cat([U[k].flatten(1), V[k].flatten(1)], 1).abs().amax(1) for k in LAYERS], 1)
                lat = lat.amax(1)
                bad[:Rp] |= ~torch.isfinite(lat) | (lat > cfg["latent_limit"])
            new = bad.cpu().numpy() & ~failed
            if new.any():
                failed[new] = True
                fail_step[new] = step
                mask = torch.as_tensor(failed, device=device)
                lr.masked_fill_(mask, 0.0)
                for k in LAYERS:  # park failed runs at a finite point; lr = 0 keeps them there
                    U[k][mask[:Rp]] = 0.0
                    V[k][mask[:Rp]] = 0.0
                    W[k][mask[Rp:]] = 0.0

    log(0)
    for step in range(1, steps + 1):
        pick = idx[:, step - 1]
        x = X_train[rows, pick][p_t]
        target = y_train[rows, pick][p_t] + sig * z[:, step - 1][p_t]
        Wp = {k: h(U[k], V[k]) for k in LAYERS}
        out_p = forward_each(*(Wp[k] for k in LAYERS), x[:Rp], c)
        out_d = forward_each(*(W[k] for k in LAYERS), x[Rp:], c)
        out = torch.cat([out_p, out_d])
        penalty = sum(((W[k] ** 2 - 1) ** 2).flatten(1).sum(1) for k in LAYERS)
        loss = 0.5 * ((out - target) ** 2).sum() + (lam / first.p * penalty).sum()
        grads = torch.autograd.grad(loss, all_params, allow_unused=True)
        with torch.no_grad():
            for param, grad, rate in zip(all_params, grads, lr_of, strict=True):
                if grad is not None:
                    param.sub_(rate.view(-1, *([1] * (param.dim() - 1))) * grad)
        if step % cfg["check_every"] == 0 or step == steps:
            check(step)
        if step % log_every == 0 or step == steps:
            log(step)
            if progress_every and (step % progress_every == 0 or step == steps):
                print(f"  step {step}/{steps}: failed {int(failed.sum())}/{R}", flush=True)

    with torch.no_grad():
        Wc = current()
        final = torch.cat([Wc[k].flatten(1) for k in LAYERS], 1).cpu().numpy()
    final[failed] = np.nan  # parked zeros are not results
    return {
        "history": {k: np.stack(v) for k, v in hist.items()},
        "final_weights": final,
        "failed": failed,
        "fail_step": fail_step,
        "setting_of_run": np.array(order)[o_of],
        "randomisation_of_run": p_of,
    }
