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


def run_repeats(problem, cfg, name, parameterized, settings, n_rep):
    # Each finished repeat is kept in PARTIAL_DIR, so a failure loses nothing and a rerun continues from it.
    weights, histories = [], []
    base_seed = cfg["training_seed"]
    PARTIAL_DIR.mkdir(parents=True, exist_ok=True)
    tag = hashlib.sha256(json.dumps([cfg, settings], sort_keys=True).encode() + (REPO_ROOT / "common.py").read_bytes()).hexdigest()[:12]
    for r in range(n_rep):
        cached = PARTIAL_DIR / f"{name}_{tag}_r{r}.safetensors"
        if cached.exists():
            hist = load_file(cached)
            w = hist.pop("final_weights")
            print(f"  repeat {r + 1}/{n_rep} restored from {cached.name}")
        else:
            try:
                w, hist = train(problem, cfg, parameterized, **settings, record=True, training_seed=base_seed + r)
            except FloatingPointError as error:
                raise FloatingPointError(f"{name}, repeat {r} (training seed {base_seed + r}): {error}. "
                                         f"The finished repeats are kept in {PARTIAL_DIR}.") from error
            atomic_save_tensors({**hist, "final_weights": w}, cached)
        weights.append(w)
        histories.append(hist)
        print(f"  repeat {r + 1}/{n_rep} done (final D1={np.abs(w - problem.w_star).sum():.6g})")
    return weights, histories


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
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    problem = build_problem(cfg)
    best_settings = json.loads(BEST_SETTINGS_PATH.read_text())
    if BEST_SETTINGS_FINGERPRINT_PATH.exists() and BEST_SETTINGS_FINGERPRINT_PATH.read_text().strip() != search_fingerprint(cfg):
        print("WARNING: config.py has changed since best_settings.json was selected; "
              "rerun search_best_settings.py before trusting these results.")
    n_rep = cfg["n_repeats"]

    print(f"Retraining each winning configuration {n_rep} times...")
    print("Parameterized:")
    W_bin, H_bin = run_repeats(problem, cfg, "parameterized", True, best_settings["parameterized"]["settings"], n_rep)
    print("Regularized:")
    W_reg, H_reg = run_repeats(problem, cfg, "regularized", False, best_settings["regularized"]["settings"], n_rep)
    print("Vanilla:")
    W_van, H_van = run_repeats(problem, cfg, "vanilla", False, best_settings["vanilla"]["settings"], n_rep)

    metrics = {
        "parameterized": summarize(W_bin, H_bin, problem.w_star, n_rep),
        "regularized": summarize(W_reg, H_reg, problem.w_star, n_rep),
        "vanilla": summarize(W_van, H_van, problem.w_star, n_rep),
    }
    for name, m in metrics.items():
        print(name, m)

    results = dict(
        config=cfg, d=problem.d, N=problem.N, actual_ratio=problem.N / problem.d,
        selected=best_settings, selection="final raw oracle D1 (repeat 0)", metrics=metrics,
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

    reproduced = [repeat0_reproduces(name, W, problem.w_star, best_settings[name]["D1"])
                  for name, W in (("regularized", W_reg), ("parameterized", W_bin), ("vanilla", W_van))]
    if not all(reproduced):
        raise RuntimeError("Repeat 0 does not reproduce the selection run; the results just saved are not verified.")

    print(f"\nSaved {RESULTS_JSON_PATH.name}, {WEIGHTS_PATH.name} and {HISTORIES_PATH.name} to {RESULTS_DIR}")


if __name__ == "__main__":
    main()
