import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
from safetensors.numpy import load_file
from safetensors.numpy import save_file

from common import build_problem
from common import h
from common import stream
from config import CONFIG
from config import RESULTS_DIR
from run_ising_extra import seeded_config

MODELS = ("binary", "binary_u0", "hadamard", "regularized", "vanilla")
LATENT = ("binary", "binary_u0", "hadamard")  # the others train the weights directly, from the same w0 as common.train
MODES = ("init", "all", "initw", "allw")  # the four randomisations of run_ising_extra.seeded_config
N_REPS = 10
# Contain every value of the paper's own grids (Sec. 4.1); the points beyond them test whether a pick is interior.
LRS = (0.03, 0.1, 0.3, 0.6, 0.9, 1.2, 1.8)
NOISES = (0.0, 0.1, 0.3, 0.6, 0.7, 0.8, 1.0)
LAMBDAS = (0.0, 0.01, 0.1, 0.3, 0.6, 1.0, 3.0, 10.0)
CHUNK = 5000  # numpy gives the same stream whether drawn per step or per chunk (checked)
OUT_DIR = RESULTS_DIR.parent / "results_ising_hadamard"
SOURCES = ("ising/run_ising_hadamard.py", "core/common.py", "core/config.py", "ising/run_ising_extra.py")


def code_hash():
    here = Path(__file__).resolve().parent.parent
    return hashlib.sha256(b"".join((here / name).read_bytes() for name in SOURCES)).hexdigest()[:16]


def grid(model):
    lams = LAMBDAS if model in ("hadamard", "regularized") else (0.0,)
    return [{"lr": lr, "noise": noise, "lam": lam} for lr in LRS for noise in NOISES for lam in lams]


def replicates(reps):
    return [(mode, rep) for mode in MODES for rep in range(reps)]


def predict(model, a, b):
    if model in ("binary", "binary_u0"):
        return h(a, b)
    return a * b if model == "hadamard" else a


def load_instances(device, reps):
    keys = ("X", "y", "y_clean", "X_test", "y_test", "X_val", "y_val", "w_star", "a0", "b0", "w0")
    stacks, streams, seeds = {k: [] for k in keys}, [], []
    for mode, rep in replicates(reps):
        cfg = dict(seeded_config(CONFIG, mode, rep), n_val=CONFIG["n_test"])
        p = build_problem(cfg)
        arrays = {
            "X": p.X,
            "y": p.y,
            "y_clean": p.y_clean,
            "X_test": p.X_test,
            "y_test": p.y_test,
            "X_val": p.X_val,
            "y_val": p.y_val,
            "w_star": p.w_star,
            "a0": p.a0,
            "b0": p.b0,
            "w0": p.w0,
        }
        for key, value in arrays.items():
            stacks[key].append(value)
        ts = cfg["training_seed"]
        streams.append((stream(cfg, "batches", ts), stream(cfg, "noises", ts)))
        seeds.append({k: cfg[k] for k in ("teacher_seed", "data_seed", "init_seed", "training_seed", "b_std")})
    data = {k: torch.as_tensor(np.stack(v), device=device) for k, v in stacks.items()}
    return data, streams, seeds, p.N, p.d


def train_ensemble(model, settings, data, streams, N, d, steps, log_every=None):
    # One tensor per (setting, replicate): common random numbers across settings, as in the paper's search.
    # Closed-form batch-1 SGD on the paper's loss, numerically the same as common.train.
    device = data["X"].device
    log_every = CONFIG["log_every"] if log_every is None else log_every
    S, R = len(settings), data["X"].shape[0]
    lr = torch.tensor([s["lr"] for s in settings], device=device)[:, None, None]
    noise = torch.tensor([s["noise"] for s in settings], device=device)[:, None]
    lam = torch.tensor([s["lam"] for s in settings], device=device)[:, None, None]
    a = data["a0" if model in LATENT else "w0"].expand(S, -1, -1).clone()
    if model == "binary_u0":
        a = torch.zeros_like(a)  # u = 0 is invariant: this trains v alone through h(0, v)
    b = data["b0"].expand(S, -1, -1).clone() if model in LATENT else None
    rows = torch.arange(R, device=device)
    stop = torch.zeros((S, R), dtype=torch.long, device=device)
    history = {k: [] for k in ("step", "D1", "train_mse", "test_mse", "val_mse")}

    def log(step, w):
        wp = w.permute(1, 2, 0)
        mse = lambda X, y: ((X @ wp - y.unsqueeze(2)) ** 2).mean(1).T.cpu().numpy()
        history["step"].append(step)
        history["D1"].append((w - data["w_star"]).abs().sum(-1).cpu().numpy())
        history["train_mse"].append(mse(data["X"], data["y_clean"]))
        history["test_mse"].append(mse(data["X_test"], data["y_test"]))
        history["val_mse"].append(mse(data["X_val"], data["y_val"]))

    w = predict(model, a, b)
    log(0, w)
    for step in range(1, steps + 1):
        j = (step - 1) % CHUNK
        if j == 0:
            idx = torch.as_tensor(np.stack([g.integers(N, size=CHUNK) for g, _ in streams]), device=device)
            eps = torch.as_tensor(np.stack([g.standard_normal(CHUNK) for _, g in streams]), device=device)
        pick = idx[:, j]
        x = data["X"][rows, pick]
        target = data["y"][rows, pick] + noise * eps[:, j]
        g = ((w * x).sum(-1) - target).unsqueeze(-1) * x
        if model in ("binary", "binary_u0"):
            da, db = 3 * a * b * g, 1.5 * (a * a - b * b + 1) * g
        elif model == "hadamard":
            g = g + (4 * lam / d) * w * (w * w - 1)
            da, db = g * b, g * a
        else:
            da, db = g + (4 * lam / d) * w * (w * w - 1), None
        a -= lr * da
        if b is not None:
            b -= lr * db
        w = predict(model, a, b)
        ok = w.abs().amax(-1) <= CONFIG["weight_limit"]
        if b is not None:
            ok = ok & (torch.maximum(a.abs().amax(-1), b.abs().amax(-1)) <= CONFIG["latent_limit"])
        bad = ~ok & (stop == 0)
        if bad.any():
            stop[bad] = step
            for state in (a, b, w):
                if state is not None:
                    state[bad] = float("nan")
        if step % log_every == 0 or step == steps:
            log(step, w)
        if step % 25_000 == 0:
            print(f"step {step}, {int((stop > 0).sum())} stopped", flush=True)

    signs = torch.where(w >= 0, 1.0, -1.0)
    bin_mse = ((data["X_test"] @ signs.permute(1, 2, 0) - data["y_test"].unsqueeze(2)) ** 2).mean(1).T
    bin_mse[stop > 0] = float("nan")
    out = {f"hist_{k}": np.stack(v).astype(np.float64) for k, v in history.items()}
    out |= {"w_final": w.cpu().numpy(), "stop_step": stop.cpu().numpy(), "test_mse_bin": bin_mse.cpu().numpy()}
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=MODELS, required=True)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--reps", type=int, default=N_REPS)
    parser.add_argument("--steps", type=int, default=None, help="override, for smoke tests")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--out", type=Path, default=OUT_DIR)
    args = parser.parse_args()
    if not 0 <= args.shard < args.num_shards:
        parser.error("need 0 <= shard < num-shards")

    torch.set_num_threads(1)
    steps = CONFIG["parameterized_steps"] if args.steps is None else args.steps
    suffix = ("" if args.steps is None else f"_T{args.steps}") + ("" if args.reps == N_REPS else f"_R{args.reps}")
    tag = f"{args.model}_shard{args.shard}of{args.num_shards}{suffix}"
    args.out.mkdir(parents=True, exist_ok=True)
    json_path = args.out / f"{tag}.json"
    if json_path.exists():
        if json.loads(json_path.read_text())["code_hash"] != code_hash():
            raise SystemExit(f"{json_path} was produced by different code; refusing to resume")
        print(f"{json_path} exists, skipping")
        return

    device = torch.device(args.device)
    settings = grid(args.model)[args.shard :: args.num_shards]
    data, streams, seeds, N, d = load_instances(device, args.reps)
    t0 = time.time()
    out = train_ensemble(args.model, settings, data, streams, N, d, steps)
    elapsed = time.time() - t0

    meta = {
        "model": args.model,
        "settings": settings,
        "replicates": replicates(args.reps),
        "seeds": seeds,
        "steps": steps,
        "shard": args.shard,
        "num_shards": args.num_shards,
        "seconds": elapsed,
        "code_hash": code_hash(),
        "n_diverged": int((out["stop_step"] > 0).sum()),
        "n_runs": int(out["stop_step"].size),
        "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "torch": torch.__version__,
        "numpy": np.__version__,
    }
    out = {k: np.ascontiguousarray(v) for k, v in out.items()}  # safetensors writes the raw buffer, ignoring the layout
    save_file(out, args.out / f"{tag}.safetensors")
    back = load_file(args.out / f"{tag}.safetensors")
    if not all(np.array_equal(out[k], back[k], equal_nan=True) for k in out):
        raise RuntimeError("safetensors round trip changed the arrays")
    tmp = json_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(meta, indent=2))
    tmp.replace(json_path)  # written last and atomically: its presence marks the shard done
    print(f"{tag}: {len(settings)} settings x {len(seeds)} replicates, {elapsed:.0f} s, {meta['n_diverged']} diverged")


if __name__ == "__main__":
    main()
