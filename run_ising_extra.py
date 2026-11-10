import argparse
import dataclasses
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
from safetensors.numpy import save_file

from common import build_problem
from common import train
from config import BEST_SETTINGS_PATH
from config import CONFIG
from config import RESULTS_DIR

VARIANTS = ("parameterized", "parameterized_u0", "regularized", "vanilla")
SEED_MODES = ("paper", "init", "all", "initw", "allw")
RANDOM_V_STD = 0.1  # initw / allw: v0 ~ N(0, 0.1^2), so w0 = h(u0, v0) != 0 for every model
OUT_DIR = RESULTS_DIR.parent / "results_ising_extra"


def seeded_config(cfg, mode, rep):
    # paper: as run_final_experiment (training_seed = base + rep). init: only init_seed varies, which moves
    # only the parametrized model's u0 (the paper sets v0 = 0, so every model's w0 = h(u0, 0) = 0).
    # all: teacher, data, init and training streams all vary; offsets keep every seed distinct from the
    # paper's and from each other (train() uses training_seed and training_seed + 1).
    # initw / allw: as init / all with the same seeds (paired), but v0 random as well, so the starting predictor
    # w0 = h(u0, v0) is random and non-zero for all three models (u0 is unchanged: drawn first from the same stream).
    cfg = dict(cfg)
    if mode in ("initw", "allw"):
        cfg["b_std"] = RANDOM_V_STD
        mode = mode[:-1]
    if mode == "paper":
        cfg["training_seed"] = CONFIG["training_seed"] + rep
    elif mode == "init":
        cfg["init_seed"] = 10_000 + rep
    elif mode == "all":
        cfg.update(
            teacher_seed=20_000 + rep, data_seed=30_000 + rep, init_seed=50_000 + rep, training_seed=40_000 + 2 * rep
        )
    else:
        raise ValueError(mode)
    return cfg


def cell_tag(variant, sigma, mode, rep):
    return f"{variant}_sigma{'sel' if sigma is None else f'{sigma:g}'}_{mode}_rep{rep}"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", choices=VARIANTS, required=True)
    parser.add_argument("--sigma", type=float, default=None, help="target-noise override (default: selected setting)")
    parser.add_argument("--seed-mode", choices=SEED_MODES, required=True)
    parser.add_argument("--rep", type=int, required=True)
    parser.add_argument("--steps", type=int, default=None, help="override, for smoke tests")
    parser.add_argument("--out", type=Path, default=OUT_DIR)
    parser.add_argument("--check-done", action="store_true", help="exit 0 if this cell's output exists, else 1")
    args = parser.parse_args()

    torch.set_num_threads(1)
    tag = cell_tag(args.variant, args.sigma, args.seed_mode, args.rep) + (
        "" if args.steps is None else f"_T{args.steps}"
    )
    args.out.mkdir(parents=True, exist_ok=True)
    json_path = args.out / f"{tag}.json"
    if args.check_done:
        raise SystemExit(0 if json_path.exists() else 1)
    if json_path.exists():
        print(f"{json_path} exists, skipping")
        return

    best = json.loads(BEST_SETTINGS_PATH.read_text())
    base = "parameterized" if args.variant.startswith("parameterized") else args.variant
    settings = dict(best[base]["settings"])
    if args.sigma is not None:
        settings["fresh_noise"] = args.sigma
    if args.steps is not None:
        settings["steps"] = args.steps
    cfg = seeded_config(CONFIG, args.seed_mode, args.rep)
    problem = build_problem(cfg)
    if args.variant == "parameterized_u0":
        # u = 0 is invariant under u_{k+1} = (1 - 3 eta v g) u_k, so this trains v alone through h(0, v).
        problem = dataclasses.replace(problem, a0=np.zeros_like(problem.a0))
    parameterized = base == "parameterized"

    t0 = time.time()
    status, w, hist = "ok", None, None
    try:
        w, hist = train(problem, cfg, parameterized, **settings, record=parameterized)
    except FloatingPointError as error:
        status = str(error)
    elapsed = time.time() - t0

    meta = {
        "variant": args.variant,
        "sigma": settings["fresh_noise"],
        "seed_mode": args.seed_mode,
        "rep": args.rep,
        "settings": settings,
        "seeds": {k: cfg[k] for k in ("teacher_seed", "data_seed", "init_seed", "training_seed")},
        "status": status,
        "seconds": elapsed,
        "teacher_frac_pos": float((problem.w_star > 0).mean()),
        "torch": torch.__version__,
        "numpy": np.__version__,
        "omp_num_threads": os.environ.get("OMP_NUM_THREADS"),
    }
    if w is not None:
        err = w - problem.w_star
        dist = np.abs(np.abs(w) - 1)
        meta |= {
            "D1": float(np.abs(err).sum()),
            "MAE": float(np.abs(err).mean()),
            "sign_acc": float((np.where(w >= 0, 1.0, -1.0) == problem.w_star).mean()),
            "train_mse": float(np.mean((problem.X @ w - problem.y_clean) ** 2)),
            "test_mse": float(np.mean((problem.X_test @ w - problem.y_test) ** 2)),
            "test_mse_bin": float(np.mean((problem.X_test @ np.where(w >= 0, 1.0, -1.0) - problem.y_test) ** 2)),
            "bin_dist_mean": float(dist.mean()),
            "frac_near_0.01": float((dist < 1e-2).mean()),
            "frac_near_0.1": float((dist < 1e-1).mean()),
            "frac_pos": float((w > 0).mean()),
        }
        tensors = {"w_final": w.astype(np.float64)}
        if parameterized:
            for k in ("step", "D1", "test_mse", "charge_rms", "mean_abs_u", "mean_abs_v"):
                tensors[f"hist_{k}"] = np.asarray(hist[k], dtype=np.float64)
            meta["charge_rms_final"] = float(hist["charge_rms"][-1])
            meta["mean_abs_u_final"] = float(hist["mean_abs_u"][-1])
        save_file(tensors, args.out / f"{tag}.safetensors")
    tmp = json_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(meta, indent=2))
    tmp.replace(json_path)  # written last and atomically: its presence marks the cell done
    print(f"{tag}: {status}, D1={meta.get('D1')}, {elapsed:.0f} s")


if __name__ == "__main__":
    main()
