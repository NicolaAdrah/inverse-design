import argparse
import json
import os

import numpy as np

from config import BEST_SETTINGS_FINGERPRINT_PATH, BEST_SETTINGS_PATH, CONFIG, NEAR_TIE_D1, PLOT, RESULTS_DIR, search_fingerprint
from common import atomic_write_text, build_problem, floor_crossing, select_on_validation, train

RANDOMIZED_MODES = ("init", "all", "initw", "allw")


def warn_about_selection(table, best, filename):
    ranked = sorted((row for row in table if row["status"] == "ok"), key=lambda row: row["D1"])
    if len(ranked) > 1 and ranked[1]["D1"] - ranked[0]["D1"] < NEAR_TIE_D1:
        print(f"WARNING ({filename}): the two best candidates differ by {ranked[1]['D1'] - ranked[0]['D1']:.3g} in D1, "
              "which is float64 rounding; the choice between them is not meaningful.")
    for knob in best:
        values = sorted({row[knob] for row in table})
        if len(values) > 1 and best[knob] in (values[0], values[-1]):
            print(f"WARNING ({filename}): the winner sits on the grid edge {knob}={best[knob]}; the grid may be truncated.")


def search(problem, cfg, parameterized, candidates, filename, tie_tolerance=0.0):
    table, best, best_D1 = [], None, np.inf
    for settings in candidates:
        row = dict(settings)
        try:
            w, _ = train(problem, cfg, parameterized, **settings)
            score = float(np.abs(w - problem.w_star).sum())
            row.update(D1=score, status="ok")
            if score < best_D1 - tie_tolerance:
                best, best_D1 = dict(settings), score
        except FloatingPointError as error:
            row.update(D1=None, status=str(error))
        table.append(row)
        print(row, flush=True)
        atomic_write_text(RESULTS_DIR / filename, json.dumps(table, indent=2))
    if best is None:
        raise RuntimeError(f"All candidates in {filename} failed. Revise the learning-rate grid.")
    print("Best settings:", best, "raw D1:", best_D1)
    warn_about_selection(table, best, filename)
    return best, best_D1


def randomized_search(cfg, parameterized, candidates, filename, reps):
    # Every candidate on every randomisation, as many validation as test points; selected on validation, reported on test.
    # In mode "init" the models that start from w0 = 0 repeat one run: only the parameterized model's u0 varies there.
    from run_ising_extra import seeded_config

    out_dir = RESULTS_DIR / "randomized"
    out_dir.mkdir(parents=True, exist_ok=True)
    runs = []
    for mode in RANDOMIZED_MODES:
        for rep in range(reps):
            seeded = dict(seeded_config(cfg, mode, rep), n_val=cfg["n_test"])
            runs.append((seeded, build_problem(seeded)))
    table = []
    for settings in candidates:
        row = dict(settings)
        try:
            val, test, D1, curves = [], [], [], []
            for seeded, problem in runs:
                w, history = train(problem, seeded, parameterized, **settings, record=True)
                curves.append(history["val_mse"])
                val.append(history["val_mse"][-1])
                test.append(history["test_mse"][-1])
                D1.append(float(np.abs(w - problem.w_star).sum()))
            row.update(val_mse=float(np.mean(val)), test_mse=float(np.mean(test)), test_mse_std=float(np.std(test, ddof=1)),
                       D1=float(np.mean(D1)), status="ok",
                       crossing=floor_crossing(history["step"], np.mean(curves, axis=0), PLOT["mse_floor"]))
        except FloatingPointError as error:
            row.update(val_mse=None, status=str(error))
        table.append(row)
        print(row, flush=True)
        atomic_write_text(out_dir / filename, json.dumps(table, indent=2))
    finite = [row for row in table if row["status"] == "ok"]
    if not finite:
        raise RuntimeError(f"All candidates in {filename} failed. Revise the learning-rate grid.")
    best = finite[select_on_validation([r["val_mse"] for r in finite], [r["crossing"] for r in finite], PLOT["mse_floor"])]
    print("Selected on validation:", best)
    atomic_write_text(out_dir / filename.replace("_search", "_selected"), json.dumps(best, indent=2))
    return best


def candidate_lists(cfg):
    regularized_candidates = [
        dict(batch_size=cfg["regularized_batch_size"], lam=lam, lr=lr,
             fresh_noise=cfg["regularized_fresh_noise"], steps=cfg["regularized_steps"])
        for lam in sorted(set(cfg["lambdas"]))
        for lr in sorted(set(cfg["regularized_lrs"]))
    ]
    parameterized_candidates = [
        dict(batch_size=cfg["parameterized_batch_size"], lr=lr, fresh_noise=noise,
             steps=cfg["parameterized_steps"])
        for lr in sorted(set(cfg["parameterized_lrs"]))
        for noise in sorted(set(cfg["parameterized_noises"]))
    ]
    vanilla_candidates = [
        dict(lam=0.0, lr=lr, fresh_noise=cfg["vanilla_fresh_noise"],
             steps=cfg["vanilla_steps"], batch_size=cfg["vanilla_batch_size"])
        for lr in sorted(set(cfg["vanilla_lrs"]))
    ]
    return regularized_candidates, parameterized_candidates, vanilla_candidates


def parse_arguments():
    parser = argparse.ArgumentParser()
    parser.add_argument("--protocol", choices=("paper", "randomized"), default="paper",
                        help="paper: oracle D1 on one seed (default). randomized: select on validation over randomised runs")
    parser.add_argument("--reps", type=int, default=10, help="randomized: replicates of each of the four randomisations")
    parser.add_argument("--rng-scheme", choices=("legacy", "independent"), default="legacy")
    parser.add_argument("--tie-tolerance", type=float, default=0.0,
                        help="paper: keep the earlier candidate unless a later one is better by more than this")
    args = parser.parse_args()
    if args.reps < 1 or args.tie_tolerance < 0:
        parser.error("need --reps >= 1 and --tie-tolerance >= 0")
    if args.rng_scheme != "legacy" and not os.environ.get("ISING_RESULTS_DIR"):
        parser.error("--rng-scheme independent changes every number: set ISING_RESULTS_DIR so the saved results stay")
    return args


def main():
    args = parse_arguments()
    cfg = dict(CONFIG, rng_scheme=args.rng_scheme) if args.rng_scheme != "legacy" else CONFIG
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    regularized_candidates, parameterized_candidates, vanilla_candidates = candidate_lists(cfg)
    if args.protocol == "randomized":
        randomized_search(cfg, False, regularized_candidates, "regularized_search.json", args.reps)
        randomized_search(cfg, True, parameterized_candidates, "parameterized_search.json", args.reps)
        randomized_search(cfg, False, vanilla_candidates, "vanilla_search.json", args.reps)
        return

    problem = build_problem(cfg)
    print(f"n={problem.n}, d={problem.d}, N={problem.N}, actual N/d={problem.N / problem.d:.6f}, "
          f"test size={len(problem.y_test)}")
    tolerance = args.tie_tolerance
    print(f"\n=== Part 1: regularized model ({len(regularized_candidates)} candidates) ===")
    best_reg, score_reg = search(problem, cfg, False, regularized_candidates, "regularized_search.json", tolerance)
    print(f"\n=== Part 2: parameterized model ({len(parameterized_candidates)} candidates) ===")
    best_bin, score_bin = search(problem, cfg, True, parameterized_candidates, "parameterized_search.json", tolerance)
    print(f"\n=== Part 3: vanilla regression ({len(vanilla_candidates)} candidates) ===")
    best_van, score_van = search(problem, cfg, False, vanilla_candidates, "vanilla_search.json", tolerance)

    best_settings = dict(
        regularized=dict(settings=best_reg, D1=score_reg),
        parameterized=dict(settings=best_bin, D1=score_bin),
        vanilla=dict(settings=best_van, D1=score_van),
    )
    atomic_write_text(BEST_SETTINGS_PATH, json.dumps(best_settings, indent=2))
    atomic_write_text(BEST_SETTINGS_FINGERPRINT_PATH, search_fingerprint(cfg) + "\n")
    print(f"\nSaved winning settings for all three models to {BEST_SETTINGS_PATH}")


if __name__ == "__main__":
    main()
