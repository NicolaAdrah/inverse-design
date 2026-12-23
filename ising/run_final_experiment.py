import argparse
import hashlib
import json
import os
import shutil

import numpy as np
from safetensors.numpy import load_file

from config import (CONFIG, REPO_ROOT, RESULTS_DIR, BEST_SETTINGS_FINGERPRINT_PATH, BEST_SETTINGS_PATH, RESULTS_JSON_PATH, WEIGHTS_PATH,
                    HISTORIES_PATH, PARTIAL_DIR, search_fingerprint)
from common import atomic_save_tensors, atomic_write_text, build_problem, train
from mpi_pool import SIZE, is_root, log, run_tasks

MODEL_NAMES = ("parameterized", "regularized", "vanilla")


def cache_path(cfg, name, settings, r):
    tag = hashlib.sha256(json.dumps([cfg, settings], sort_keys=True).encode() + (REPO_ROOT / "core" / "common.py").read_bytes()).hexdigest()[:12]
    return PARTIAL_DIR / f"{name}_{tag}_r{r}.safetensors"


def train_repeat(problem, cfg, task):
    # One repeat, on any rank. Each finished repeat is kept in PARTIAL_DIR, so a failure loses nothing and a rerun
    # continues from it. Returns (w, history, None, restored) or (None, None, error message, False).
    name, parameterized, settings, r = task
    cached = cache_path(cfg, name, settings, r)
    if cached.exists():
        hist = load_file(cached)
        return hist.pop("final_weights"), hist, None, True
    seed = cfg["training_seed"] + r
    try:
        w, hist = train(problem, cfg, parameterized, **settings, record=True, training_seed=seed)
    except FloatingPointError as error:
        return None, None, (f"{name}, repeat {r} (training seed {seed}): {error}. "
                            f"The finished repeats are kept in {PARTIAL_DIR}."), False
    atomic_save_tensors({**hist, "final_weights": w}, cached)
    return w, hist, None, False


def run_all_repeats(problem, cfg, best_settings, n_rep):
    # Every repeat of every model in one pool; returns {name: (weights, histories)} on rank 0, None elsewhere.
    tasks = [(name, name == "parameterized", best_settings[name]["settings"], r)
             for name in MODEL_NAMES for r in range(n_rep)]

    def report(index, result):
        name, _, _, r = tasks[index]
        w, _, error, restored = result
        if error is None:
            how = "restored from cache" if restored else "done"
            print(f"  {name} repeat {r + 1}/{n_rep} {how} (final D1={np.abs(w - problem.w_star).sum():.6g})", flush=True)

    log(f"Training {len(tasks)} runs on {max(SIZE - 1, 1)} worker(s)")
    results = run_tasks(lambda task: train_repeat(problem, cfg, task), tasks,
                        cost=lambda task: (3 if task[1] else 1) * task[2]["steps"], on_result=report)
    if not is_root():
        return None
    errors = [error for _, _, error, _ in results if error is not None]
    if errors:
        raise FloatingPointError("\n".join(errors))
    out = {}
    for i, name in enumerate(MODEL_NAMES):
        chunk = results[i * n_rep:(i + 1) * n_rep]
        out[name] = ([w for w, _, _, _ in chunk], [hist for _, hist, _, _ in chunk])
    return out


def flatten_histories(name, histories):
    flat = {}
    for r, hist in enumerate(histories):
        for key, values in hist.items():
            flat[f"{name}_{key}_r{r}"] = np.asarray(values, dtype=np.float64)
    return flat


def summarize(weights, histories, w_star, n_rep):
    D1s = np.array([np.abs(w - w_star).sum() for w in weights])
    MAEs = np.array([np.abs(w - w_star).mean() for w in weights])
    clean_train = np.array([hist["train_mse"][-1] for hist in histories])
    observed_train = np.array([hist["train_observed_mse"][-1] for hist in histories])
    test = np.array([hist["test_mse"][-1] for hist in histories])
    return dict(
        n_repeats=n_rep,
        D1_mean=float(D1s.mean()), D1_std=float(D1s.std()),
        MAE_mean=float(MAEs.mean()), MAE_std=float(MAEs.std()),
        clean_train_mse_mean=float(clean_train.mean()), clean_train_mse_std=float(clean_train.std()),
        observed_train_mse_mean=float(observed_train.mean()), observed_train_mse_std=float(observed_train.std()),
        test_mse_mean=float(test.mean()), test_mse_std=float(test.std()),
    )


def repeat0_reproduces(name, weights, w_star, selected):
    # Repeat 0 uses training_seed = cfg["training_seed"], exactly like the search stage, so it must reproduce the
    # score that selected these settings. For D1 far below atol this cannot fail, hence the printed comparison.
    reproduced = float(np.abs(weights[0] - w_star).sum())
    print(f"{name}: repeat 0 D1 = {reproduced:.6g}, selection D1 = {selected:.6g}, difference {reproduced - selected:.3g}")
    return bool(np.isclose(reproduced, selected, rtol=1e-10, atol=1e-10))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rng-scheme", choices=("legacy", "independent"), default="legacy")
    args = parser.parse_args()
    if args.rng_scheme != "legacy" and not os.environ.get("ISING_RESULTS_DIR"):
        parser.error("--rng-scheme independent changes every number: set ISING_RESULTS_DIR so the saved results stay")
    cfg = dict(CONFIG, rng_scheme=args.rng_scheme) if args.rng_scheme != "legacy" else CONFIG
    problem = build_problem(cfg)  # every rank builds the same instance from the seeds
    best_settings = json.loads(BEST_SETTINGS_PATH.read_text())
    n_rep = cfg["n_repeats"]
    randomized = any(best_settings[name].get("protocol") == "randomized" for name in MODEL_NAMES)
    selection = ("mean validation MSE over the randomized runs (search_best_settings.py --protocol randomized)"
                 if randomized else "final raw oracle D1 (repeat 0)")
    if is_root():
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        PARTIAL_DIR.mkdir(parents=True, exist_ok=True)
        if BEST_SETTINGS_FINGERPRINT_PATH.exists() and BEST_SETTINGS_FINGERPRINT_PATH.read_text().strip() != search_fingerprint(cfg):
            print("WARNING: config.py has changed since best_settings.json was selected; "
                  "rerun search_best_settings.py before trusting these results.")
        print(f"Retraining each winning configuration {n_rep} times...", flush=True)
    trained = run_all_repeats(problem, cfg, best_settings, n_rep)
    if not is_root():
        return
    (W_bin, H_bin), (W_reg, H_reg), (W_van, H_van) = (trained[name] for name in MODEL_NAMES)

    metrics = {
        "parameterized": summarize(W_bin, H_bin, problem.w_star, n_rep),
        "regularized": summarize(W_reg, H_reg, problem.w_star, n_rep),
        "vanilla": summarize(W_van, H_van, problem.w_star, n_rep),
    }
    for name, m in metrics.items():
        print(name, m)

    results = dict(
        config=cfg, d=problem.d, N=problem.N, actual_ratio=problem.N / problem.d,
        selected=best_settings, selection=selection, metrics=metrics,
    )
    weight_tensors = dict(
        teacher=problem.w_star.astype(np.float64),
        parameterized=np.stack(W_bin).astype(np.float64),   # (n_repeats, d)
        regularized=np.stack(W_reg).astype(np.float64),
        vanilla=np.stack(W_van).astype(np.float64),
    )
    RESULTS_JSON_PATH.unlink(missing_ok=True)  # until the new one is written, the set is visibly incomplete
    atomic_save_tensors(weight_tensors, WEIGHTS_PATH)

    history_tensors = {}
    history_tensors.update(flatten_histories("parameterized", H_bin))
    history_tensors.update(flatten_histories("regularized", H_reg))
    history_tensors.update(flatten_histories("vanilla", H_van))
    atomic_save_tensors(history_tensors, HISTORIES_PATH)
    atomic_write_text(RESULTS_JSON_PATH, json.dumps(results, indent=2))  # last: its presence marks a complete set
    shutil.rmtree(PARTIAL_DIR, ignore_errors=True)

    if randomized:
        # The selection scored other instances (randomized seeds) on validation: repeat 0 has nothing to reproduce.
        print(f"\nSaved {RESULTS_JSON_PATH.name}, {WEIGHTS_PATH.name} and {HISTORIES_PATH.name} to {RESULTS_DIR}")
        return
    reproduced = [repeat0_reproduces(name, W, problem.w_star, best_settings[name]["D1"])
                  for name, W in (("regularized", W_reg), ("parameterized", W_bin), ("vanilla", W_van))]
    if not all(reproduced):
        raise RuntimeError("Repeat 0 does not reproduce the selection run; the results just saved are not verified.")

    print(f"\nSaved {RESULTS_JSON_PATH.name}, {WEIGHTS_PATH.name} and {HISTORIES_PATH.name} to {RESULTS_DIR}")


if __name__ == "__main__":
    main()
