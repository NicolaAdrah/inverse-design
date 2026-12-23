"""Per-seed table of the validation-selected Ising settings: D1 and test MSE of the three models on the paper instance
(init seed 27) and on the first randomisations of each mode (init / all / initw / allw, see run_ising_extra.seeded_config),
followed by a Mean +- 95% CI row and a Max row.

Reads $ISING_RESULTS_DIR/best_settings.json (the settings chosen by search_best_settings.py --protocol randomized) and
writes $ISING_RESULTS_DIR/seed_table/{seed_table.json, seed_table.csv, seed_table.tex}. One run per (row, model); each
finished run is cached in seed_table/runs/, so a resubmission continues where it stopped.

    mpirun -n 31 python ising_seed_table.py
"""

import csv
import json

import numpy as np

from common import atomic_write_text, build_problem, train
from config import BEST_SETTINGS_PATH, CONFIG, RESULTS_DIR
from mpi_pool import SIZE, is_root, log, run_tasks
from run_ising_extra import seeded_config

MODEL_NAMES = ("parameterized", "regularized", "vanilla")
# (mode, rep) in table order; ("paper", 0) is the instance of the paper (init seed 27, training seed 7), i.e. repeat 0
# of run_final_experiment.py.
ROWS = [("paper", 0),
        ("init", 0), ("all", 0), ("initw", 0), ("allw", 0),
        ("init", 1), ("all", 1), ("initw", 1), ("allw", 1),
        ("init", 2)]
REG_SCALE = 1e-12  # the regularized D1 column is reported in units of 10^-12
OUT_DIR = RESULTS_DIR / "seed_table"
RUNS_DIR = OUT_DIR / "runs"

# Two-sided 95% Student-t quantiles t_{0.975, df}; used when scipy is not available.
T975 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228,
        11: 2.201, 12: 2.179, 13: 2.160, 14: 2.145, 15: 2.131, 16: 2.120, 17: 2.110, 18: 2.101, 19: 2.093, 20: 2.086}


def t975(df):
    try:
        from scipy.stats import t
        return float(t.ppf(0.975, df))
    except ImportError:
        return T975[df]


def row_config(mode, rep):
    return dict(CONFIG) if mode == "paper" else seeded_config(CONFIG, mode, rep)


def run_one(task):
    # One (row, model) run on any rank: (D1, test MSE) or an error message. Cached on disk.
    mode, rep, name, settings = task
    cached = RUNS_DIR / f"{name}_{mode}_rep{rep}.json"
    if cached.exists():
        return json.loads(cached.read_text())
    cfg = row_config(mode, rep)
    problem = build_problem(cfg)
    try:
        w, _ = train(problem, cfg, name == "parameterized", **settings)
    except FloatingPointError as error:
        out = dict(error=str(error))
    else:
        out = dict(error=None, D1=float(np.abs(w - problem.w_star).sum()),
                   test_mse=float(np.mean((problem.X_test @ w - problem.y_test) ** 2)))
    atomic_write_text(cached, json.dumps(out))
    return out


def sci(x, digits=2):
    if x == 0:
        return "0"
    mantissa, exponent = f"{x:.{digits}e}".split("e")
    return rf"{mantissa}\times10^{{{int(exponent)}}}"


def fmt(column, x):
    if column == "D1_regularized":
        return f"{x / REG_SCALE:.2f}"
    if column == "D1_vanilla":
        return f"{x:.1f}"
    return sci(x)


COLUMNS = [("D1_parameterized", r"$D_1$ Parametrized"),
           ("D1_regularized", r"$D_1$ Reg. ($\times 10^{-12}$)"),
           ("D1_vanilla", r"$D_1$ Vanilla"),
           ("test_mse_parameterized", r"Test MSE Parametrized"),
           ("test_mse_regularized", r"Test MSE Reg."),
           ("test_mse_vanilla", r"Test MSE Vanilla")]


def latex_table(rows, mean, half, maximum):
    lines = [r"\begin{tabular}{l" + "c" * len(COLUMNS) + "}", r"\toprule",
             " & ".join(["Init seed"] + [label for _, label in COLUMNS]) + r" \\", r"\midrule"]
    for row in rows:
        label = f"{row['init_seed']}" + ("" if row["mode"] == "paper" else f" ({row['mode']})")
        lines.append(" & ".join([label] + [f"${fmt(k, row[k])}$" for k, _ in COLUMNS]) + r" \\")
    lines.append(r"\midrule")
    lines.append(" & ".join([r"Mean $\pm$ CI"] + [f"${fmt(k, mean[k])} \\pm {fmt(k, half[k])}$" for k, _ in COLUMNS])
                 + r" \\")
    lines.append(" & ".join(["Max"] + [f"${fmt(k, maximum[k])}$" for k, _ in COLUMNS]) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines) + "\n"


def main():
    best = json.loads(BEST_SETTINGS_PATH.read_text())
    if is_root():
        RUNS_DIR.mkdir(parents=True, exist_ok=True)
        print("Settings:", {name: best[name]["settings"] for name in MODEL_NAMES}, flush=True)
    tasks = [(mode, rep, name, best[name]["settings"]) for mode, rep in ROWS for name in MODEL_NAMES]

    def report(index, result):
        mode, rep, name, _ = tasks[index]
        status = result["error"] or f"D1={result['D1']:.6g} test MSE={result['test_mse']:.6g}"
        print(f"  {name} {mode} rep {rep}: {status}", flush=True)

    log(f"Training {len(tasks)} runs on {max(SIZE - 1, 1)} worker(s)")
    results = run_tasks(run_one, tasks, cost=lambda t: (3 if t[2] == "parameterized" else 1) * t[3]["steps"],
                        on_result=report)
    if not is_root():
        return
    errors = [f"{t[2]} {t[0]} rep {t[1]}: {r['error']}" for t, r in zip(tasks, results) if r["error"] is not None]
    if errors:
        raise FloatingPointError("\n".join(errors))

    rows = []
    for i, (mode, rep) in enumerate(ROWS):
        row = dict(mode=mode, rep=rep, init_seed=row_config(mode, rep)["init_seed"])
        for j, name in enumerate(MODEL_NAMES):
            r = results[i * len(MODEL_NAMES) + j]
            row[f"D1_{name}"], row[f"test_mse_{name}"] = r["D1"], r["test_mse"]
        rows.append(row)

    n = len(rows)
    values = {k: np.array([row[k] for row in rows]) for k, _ in COLUMNS}
    mean = {k: float(v.mean()) for k, v in values.items()}
    half = {k: float(t975(n - 1) * v.std(ddof=1) / np.sqrt(n)) for k, v in values.items()}
    maximum = {k: float(v.max()) for k, v in values.items()}

    summary = dict(settings={name: best[name]["settings"] for name in MODEL_NAMES}, rows=rows, n=n,
                   mean=mean, ci95_halfwidth=half, max=maximum,
                   note="CI: two-sided 95% Student-t interval of the mean over the rows above (paper row included).")
    atomic_write_text(OUT_DIR / "seed_table.json", json.dumps(summary, indent=2))
    with open(OUT_DIR / "seed_table.csv", "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["init_seed", "mode"] + [k for k, _ in COLUMNS])
        for row in rows:
            writer.writerow([row["init_seed"], row["mode"]] + [repr(row[k]) for k, _ in COLUMNS])
        writer.writerow(["mean", ""] + [repr(mean[k]) for k, _ in COLUMNS])
        writer.writerow(["ci95_halfwidth", ""] + [repr(half[k]) for k, _ in COLUMNS])
        writer.writerow(["max", ""] + [repr(maximum[k]) for k, _ in COLUMNS])
    tex = latex_table(rows, mean, half, maximum)
    atomic_write_text(OUT_DIR / "seed_table.tex", tex)
    print("\n" + tex)
    print(f"Saved seed_table.json / .csv / .tex to {OUT_DIR}")


if __name__ == "__main__":
    main()
