import argparse
import functools
import hashlib
import json
import os
import shutil

import numpy as np

from config import (BEST_SETTINGS_FINGERPRINT_PATH, BEST_SETTINGS_PATH, CONFIG, NEAR_TIE_D1, PLOT, REPO_ROOT, RESULTS_DIR,
                    search_fingerprint)
from common import atomic_write_text, build_problem, floor_crossing, select_on_validation, train
from mpi_pool import PARALLEL, SIZE, is_root, log, run_tasks

RANDOMIZED_MODES = ("init", "all", "initw", "allw")
MODEL_NAMES = ("regularized", "parameterized", "vanilla")  # search order; parameterized runs cost ~3x a plain one


def task_cost(parameterized, settings):
    return (3 if parameterized else 1) * settings["steps"]


def progress(total):
    done = [0]

    def report(index, _):
        done[0] += 1
        if PARALLEL:
            log(f"  [{done[0]}/{total} runs finished]")
    return report


def warn_about_selection(table, best, filename):
    ranked = sorted((row for row in table if row["status"] == "ok"), key=lambda row: row["D1"])
    if len(ranked) > 1 and ranked[1]["D1"] - ranked[0]["D1"] < NEAR_TIE_D1:
        print(f"WARNING ({filename}): the two best candidates differ by {ranked[1]['D1'] - ranked[0]['D1']:.3g} in D1, "
              "which is float64 rounding; the choice between them is not meaningful.")
    for knob in best:
        values = sorted({row[knob] for row in table})
        if len(values) > 1 and best[knob] in (values[0], values[-1]):
            print(f"WARNING ({filename}): the winner sits on the grid edge {knob}={best[knob]}; the grid may be truncated.")


def train_candidate(problem, cfg, parameterized, settings):
    # (D1, None) or (None, error message); runs on any rank.
    try:
        w, _ = train(problem, cfg, parameterized, **settings)
    except FloatingPointError as error:
        return None, str(error)
    return float(np.abs(w - problem.w_star).sum()), None


def search(candidates, outcomes, filename, tie_tolerance=0.0):
    # Replays the selection over the finished runs, in candidate order, exactly as the serial loop did.
    table, best, best_D1 = [], None, np.inf
    for settings, (score, error) in zip(candidates, outcomes, strict=True):
        row = dict(settings)
        if error is None:
            row.update(D1=score, status="ok")
            if score < best_D1 - tie_tolerance:
                best, best_D1 = dict(settings), score
        else:
            row.update(D1=None, status=error)
        table.append(row)
        print(row, flush=True)
    atomic_write_text(RESULTS_DIR / filename, json.dumps(table, indent=2))
    if best is None:
        raise RuntimeError(f"All candidates in {filename} failed. Revise the learning-rate grid.")
    print("Best settings:", best, "raw D1:", best_D1)
    warn_about_selection(table, best, filename)
    return best, best_D1


def randomized_runs(cfg, reps):
    from run_ising_extra import seeded_config

    return [dict(seeded_config(cfg, mode, rep), n_val=cfg["n_test"]) for mode in RANDOMIZED_MODES for rep in range(reps)]


@functools.lru_cache(maxsize=2)
def _randomized_problem(seeded_json):
    # 73 MB each and 0.05 s to build: every rank keeps only the latest few instead of all 4 x reps of them.
    return build_problem(json.loads(seeded_json))


def train_randomized(task):
    # One (candidate, randomisation) run; finished runs are cached on disk, so an interrupted search resumes.
    seeded, parameterized, settings = task
    key = json.dumps([seeded, parameterized, settings], sort_keys=True)
    tag = hashlib.sha256(key.encode() + (REPO_ROOT / "core" / "common.py").read_bytes()).hexdigest()[:20]
    cached = RESULTS_DIR / "randomized" / "partial" / f"{tag}.json"
    if cached.exists():
        return json.loads(cached.read_text())
    problem = _randomized_problem(json.dumps(seeded, sort_keys=True))
    try:
        w, history = train(problem, seeded, parameterized, **settings, record=True)
        out = dict(error=None, val_curve=history["val_mse"].tolist(), steps=history["step"].tolist(),
                   test=float(history["test_mse"][-1]), D1=float(np.abs(w - problem.w_star).sum()))
    except FloatingPointError as error:
        out = dict(error=str(error))
    atomic_write_text(cached, json.dumps(out))
    return out


def randomized_search(candidates, outcomes, filename):
    # Every candidate on every randomisation, as many validation as test points; selected on validation, reported on test.
    # In mode "init" the models that start from w0 = 0 repeat one run: only the parameterized model's u0 varies there.
    # outcomes[c][r]: candidate c on randomisation r. A candidate fails with the first failing randomisation, as before.
    out_dir = RESULTS_DIR / "randomized"
    table = []
    for settings, runs in zip(candidates, outcomes, strict=True):
        row = dict(settings)
        failed = next((run for run in runs if run["error"] is not None), None)
        if failed is None:
            curves = [run["val_curve"] for run in runs]
            test = [run["test"] for run in runs]
            row.update(val_mse=float(np.mean([c[-1] for c in curves])), test_mse=float(np.mean(test)),
                       test_mse_std=float(np.std(test, ddof=1)), D1=float(np.mean([run["D1"] for run in runs])),
                       status="ok",
                       crossing=floor_crossing(np.asarray(runs[-1]["steps"]), np.mean(curves, axis=0), PLOT["mse_floor"]))
        else:
            row.update(val_mse=None, status=failed["error"])
        table.append(row)
        print(row, flush=True)
    atomic_write_text(out_dir / filename, json.dumps(table, indent=2))
    finite = [row for row in table if row["status"] == "ok"]
    if not finite:
        raise RuntimeError(f"All candidates in {filename} failed. Revise the learning-rate grid.")
    best = finite[select_on_validation([r["val_mse"] for r in finite], [r["crossing"] for r in finite], PLOT["mse_floor"])]
    print("Selected on validation:", best)
    atomic_write_text(out_dir / filename.replace("_search", "_selected"), json.dumps(best, indent=2))
    settings = next(dict(c) for c in candidates if all(best[k] == v for k, v in c.items()))
    return settings, best


def run_randomized(cfg, candidates_by_model, reps):
    # One pool for all models x candidates x randomisations, so every rank stays busy until the very end.
    if is_root():
        (RESULTS_DIR / "randomized" / "partial").mkdir(parents=True, exist_ok=True)
    runs = randomized_runs(cfg, reps)
    tasks = [(seeded, name == "parameterized", settings)
             for name in MODEL_NAMES for settings in candidates_by_model[name] for seeded in runs]
    log(f"Randomized search: {len(tasks)} runs on {max(SIZE - 1, 1)} worker(s)")
    results = run_tasks(train_randomized, tasks, cost=lambda t: task_cost(t[1], t[2]), on_result=progress(len(tasks)))
    if not is_root():
        return
    position, best_settings = 0, {}
    for name in MODEL_NAMES:
        candidates = candidates_by_model[name]
        outcomes = [results[position + c * len(runs): position + (c + 1) * len(runs)] for c in range(len(candidates))]
        position += len(candidates) * len(runs)
        print(f"\n=== {name} ({len(candidates)} candidates x {len(runs)} randomisations) ===")
        settings, row = randomized_search(candidates, outcomes, f"{name}_search.json")
        # D1 here is the mean over the randomisations, not a score repeat 0 of the final experiment must reproduce.
        best_settings[name] = dict(settings=settings, protocol="randomized", val_mse=row["val_mse"],
                                   test_mse=row["test_mse"], D1=row["D1"])
    atomic_write_text(BEST_SETTINGS_PATH, json.dumps(best_settings, indent=2))
    atomic_write_text(BEST_SETTINGS_FINGERPRINT_PATH, search_fingerprint(cfg) + "\n")
    print(f"\nSaved the validation-selected settings of all three models to {BEST_SETTINGS_PATH}")
    shutil.rmtree(RESULTS_DIR / "randomized" / "partial", ignore_errors=True)  # every table is written


def candidate_lists(cfg, baseline_noises=None):
    # baseline_noises: a label-noise grid searched for the regularized and vanilla models too (None: their fixed
    # config noise, as in the paper). The noise is the same fresh label noise the parameterized model gets.
    reg_noises = [cfg["regularized_fresh_noise"]] if baseline_noises is None else sorted(set(baseline_noises))
    van_noises = [cfg["vanilla_fresh_noise"]] if baseline_noises is None else sorted(set(baseline_noises))
    regularized_candidates = [
        dict(batch_size=cfg["regularized_batch_size"], lam=lam, lr=lr,
             fresh_noise=noise, steps=cfg["regularized_steps"])
        for lam in sorted(set(cfg["lambdas"]))
        for lr in sorted(set(cfg["regularized_lrs"]))
        for noise in reg_noises
    ]
    parameterized_candidates = [
        dict(batch_size=cfg["parameterized_batch_size"], lr=lr, fresh_noise=noise,
             steps=cfg["parameterized_steps"])
        for lr in sorted(set(cfg["parameterized_lrs"]))
        for noise in sorted(set(cfg["parameterized_noises"]))
    ]
    vanilla_candidates = [
        dict(lam=0.0, lr=lr, fresh_noise=noise,
             steps=cfg["vanilla_steps"], batch_size=cfg["vanilla_batch_size"])
        for lr in sorted(set(cfg["vanilla_lrs"]))
        for noise in van_noises
    ]
    return regularized_candidates, parameterized_candidates, vanilla_candidates


def parse_arguments():
    parser = argparse.ArgumentParser()
    parser.add_argument("--protocol", choices=("paper", "randomized"), default="paper",
                        help="paper: oracle D1 on one seed (default). randomized: select on validation over randomised runs")
    parser.add_argument("--reps", type=int, default=10, help="randomized: replicates of each of the four randomisations")
    parser.add_argument("--rng-scheme", choices=("legacy", "independent"), default="legacy")
    parser.add_argument("--noise-all", action="store_true",
                        help="search a label-noise grid for the regularized and vanilla models too")
    parser.add_argument("--baseline-noises", type=float, nargs="+", default=None,
                        help="with --noise-all: their noise grid (default: config parameterized_noises)")
    parser.add_argument("--tie-tolerance", type=float, default=0.0,
                        help="paper: keep the earlier candidate unless a later one is better by more than this")
    args = parser.parse_args()
    if args.reps < 1 or args.tie_tolerance < 0:
        parser.error("need --reps >= 1 and --tie-tolerance >= 0")
    if args.baseline_noises is not None and (not args.noise_all or min(args.baseline_noises) < 0):
        parser.error("--baseline-noises needs --noise-all and values >= 0")
    if args.noise_all and not os.environ.get("ISING_RESULTS_DIR"):
        parser.error("--noise-all changes the grid: set ISING_RESULTS_DIR so the committed results/ stay")
    if args.rng_scheme != "legacy" and not os.environ.get("ISING_RESULTS_DIR"):
        parser.error("--rng-scheme independent changes every number: set ISING_RESULTS_DIR so the saved results stay")
    return args


def main():
    args = parse_arguments()
    cfg = dict(CONFIG, rng_scheme=args.rng_scheme) if args.rng_scheme != "legacy" else CONFIG
    if is_root():
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    baseline_noises = (args.baseline_noises or cfg["parameterized_noises"]) if args.noise_all else None
    regularized_candidates, parameterized_candidates, vanilla_candidates = candidate_lists(cfg, baseline_noises)
    candidates_by_model = dict(regularized=regularized_candidates, parameterized=parameterized_candidates,
                               vanilla=vanilla_candidates)
    if args.protocol == "randomized":
        run_randomized(cfg, candidates_by_model, args.reps)
        return

    problem = build_problem(cfg)  # every rank builds the same instance from the seeds
    log(f"n={problem.n}, d={problem.d}, N={problem.N}, actual N/d={problem.N / problem.d:.6f}, "
        f"test size={len(problem.y_test)}")
    tasks = [(name == "parameterized", settings) for name in MODEL_NAMES for settings in candidates_by_model[name]]
    log(f"Training {len(tasks)} candidates on {max(SIZE - 1, 1)} worker(s)")
    outcomes = run_tasks(lambda task: train_candidate(problem, cfg, *task), tasks,
                         cost=lambda task: task_cost(*task), on_result=progress(len(tasks)))
    if not is_root():
        return

    tolerance = args.tie_tolerance
    best, position = {}, 0
    for part, name in enumerate(MODEL_NAMES, start=1):
        candidates = candidates_by_model[name]
        label = "vanilla regression" if name == "vanilla" else f"{name} model"
        print(f"\n=== Part {part}: {label} ({len(candidates)} candidates) ===")
        best[name] = search(candidates, outcomes[position:position + len(candidates)], f"{name}_search.json", tolerance)
        position += len(candidates)

    best_settings = {name: dict(settings=best[name][0], D1=best[name][1]) for name in MODEL_NAMES}
    atomic_write_text(BEST_SETTINGS_PATH, json.dumps(best_settings, indent=2))
    atomic_write_text(BEST_SETTINGS_FINGERPRINT_PATH, search_fingerprint(cfg) + "\n")
    print(f"\nSaved winning settings for all three models to {BEST_SETTINGS_PATH}")


if __name__ == "__main__":
    main()
