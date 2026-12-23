"""Diagnose a single-spin flip of the parametrized model (e.g. seed_table row "50000 (allw)": D1 = 2, test MSE = 4/d).

Replays common.train (parametrized branch, same RNG streams and torch ops, so bit-identical) for one seeded
configuration while keeping the latents (a, b), then
  1. checks the replay reproduces the cached D1,
  2. lists wrong-sign couplings with their latents: the trap is (a, b) = (0, -w*_k) with b == -w*_k EXACTLY in float64,
  3. reports the step from which b_k stayed exactly at -w*_k and the sign of the clean full-batch gradient on k then
     and at the end (positive "pull" = the data was pushing k towards the wrong sign),
  4. continues training from the final latents with b_k nudged by --nudge: if the flip is a float64-frozen saddle and
     not a true minimum, the coupling escapes and D1 drops to ~1e-16.

    python diagnose_ising_flip.py --mode allw --rep 0
"""

import argparse
import json

import numpy as np
import torch

from common import build_problem, h, stream
from config import BEST_SETTINGS_PATH, CONFIG
from run_ising_extra import seeded_config


def run(problem, cfg, lr, fresh_noise, steps, batch_size, a0, b0, ts, watch=None):
    batches, noises = stream(cfg, "batches", ts), stream(cfg, "noises", ts)
    a = torch.tensor(a0, requires_grad=True)
    b = torch.tensor(b0, requires_grad=True)
    opt = torch.optim.SGD([a, b], lr=lr)
    trace = []
    for step in range(1, steps + 1):
        idx = np.arange(problem.N) if batch_size == 0 else batches.integers(problem.N, size=batch_size)
        idx_t = torch.as_tensor(idx)
        xb = problem.X_t[idx_t]
        target = problem.y_t[idx_t] + fresh_noise * torch.as_tensor(noises.standard_normal(len(idx)))
        opt.zero_grad(set_to_none=True)
        loss = 0.5 * torch.mean((xb @ h(a, b) - target) ** 2)
        loss.backward()
        opt.step()
        if watch is not None:
            with torch.no_grad():
                trace.append((a[watch].item(), b[watch].item()))
    return a.detach().numpy().copy(), b.detach().numpy().copy(), trace


def pull(problem, w, k):
    # Clean full-batch gradient of 0.5*MSE w.r.t. w_k, signed so that > 0 means "towards the wrong sign -w*_k".
    g = problem.X[:, k] @ (problem.X @ w - problem.y_clean) / problem.N
    return float(g * problem.w_star[k])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", default="allw")
    p.add_argument("--rep", type=int, default=0)
    p.add_argument("--nudge", type=float, default=1e-6)
    p.add_argument("--extra-steps", type=int, default=100_000)
    args = p.parse_args()
    torch.set_num_threads(1)

    settings = json.loads(BEST_SETTINGS_PATH.read_text())["parameterized"]["settings"]
    cfg = CONFIG if args.mode == "paper" else seeded_config(CONFIG, args.mode, args.rep)
    problem = build_problem(cfg)
    kw = dict(lr=settings["lr"], fresh_noise=settings["fresh_noise"], batch_size=settings["batch_size"])
    print("settings", settings, "seeds", {k: cfg[k] for k in ("teacher_seed", "data_seed", "init_seed", "training_seed")})

    a, b, _ = run(problem, cfg, steps=settings["steps"], a0=problem.a0, b0=problem.b0, ts=cfg["training_seed"], **kw)
    w = h(a, b)
    print(f"1. replay D1 = {np.abs(w - problem.w_star).sum()!r}, test MSE = "
          f"{np.mean((problem.X_test @ w - problem.y_test) ** 2)!r} (4/d = {4 / problem.d!r})")
    wrong = np.flatnonzero(np.sign(w) != problem.w_star)
    print(f"2. wrong-sign couplings: {wrong.tolist()}")
    if len(wrong) == 0:
        return
    for k in wrong:
        print(f"   k={k}: w*={problem.w_star[k]:+.0f} w={w[k]!r} a={a[k]!r} b={b[k]!r} "
              f"b == -w*: {b[k] == -problem.w_star[k]}, final pull towards wrong sign = {pull(problem, w, k):+.3e}")

    k = int(wrong[0])
    _, _, trace = run(problem, cfg, steps=settings["steps"], a0=problem.a0, b0=problem.b0, ts=cfg["training_seed"],
                      watch=k, **kw)
    bs = np.array([t[1] for t in trace])
    frozen = bs == -problem.w_star[k]
    freeze_step = int(np.flatnonzero(~frozen)[-1] + 2) if not frozen.all() else 1
    print(f"3. k={k}: b_k == -w*_k exactly from step {freeze_step} to the end ({frozen[freeze_step - 1:].all()})")
    for s in sorted({max(freeze_step - 20_000, 1), freeze_step, settings['steps']}):
        print(f"   step {s}: a={trace[s - 1][0]!r} b={trace[s - 1][1]!r}")
    # pull at the freeze step needs w at that step: replay to it
    a_s, b_s, _ = run(problem, cfg, steps=freeze_step, a0=problem.a0, b0=problem.b0, ts=cfg["training_seed"], **kw)
    print(f"   pull towards wrong sign at freeze = {pull(problem, h(a_s, b_s), k):+.3e}, "
          f"D1 then = {np.abs(h(a_s, b_s) - problem.w_star).sum():.3e}")

    b2 = b.copy()
    b2[wrong] += args.nudge * problem.w_star[wrong]
    a3, b3, _ = run(problem, cfg, steps=args.extra_steps, a0=a, b0=b2, ts=cfg["training_seed"] + 12345, **kw)
    w3 = h(a3, b3)
    print(f"4. after nudging b by {args.nudge:g} and {args.extra_steps} more steps: D1 = "
          f"{np.abs(w3 - problem.w_star).sum()!r}, wrong signs = {np.flatnonzero(np.sign(w3) != problem.w_star).tolist()}")


if __name__ == "__main__":
    main()
