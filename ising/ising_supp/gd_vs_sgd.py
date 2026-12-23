"""Full-batch GD against the SGD of the paper, on the Ising problem: does the implicit bias need stochasticity?

Three arms, each with its own validation-selected hyperparameters, all trained with the unchanged common.train:
  sgd      batch 1, the settings already selected by `search_best_settings.py --protocol randomized --noise-all`
           (read from --sgd-settings; this script does not search them again)
  gd       batch_size = 0 (full batch), no label noise
  gdnoise  full batch plus fresh label noise, with the label-noise diffusion of SGD (see below)

Stages (MPI through mpi_pool; every finished run is cached on disk, so a resubmission continues):
  search --arm gd|gdnoise   the same randomized protocol as the SGD search: every candidate on the same
                            4 modes x 10 reps randomisations (search_best_settings.randomized_runs), mean validation
                            MSE (n_val = n_test), a candidate fails if any randomisation fails.
  final                     the selected settings of every arm on the 10 instances of the seed table
                            (ising_seed_table.ROWS), with full histories and final weights.
  figures                   (serial) recovery vs time, charge vs time, final weight histograms, summary.json.

How GD and SGD are made comparable:
  * Time. In expectation one SGD step with step size eta equals one GD step with eta, so both are plotted against
    the gradient-flow time t = eta * step. The batch-1 SGD grids stop at eta <= 1.8 (per-sample curvature |x|^2 = 1);
    full-batch GD is stable up to eta ~ 2 / lambda_max(X^T X / N) ~ 680 on the paper instance, so GD gets its own
    grid GD_LRS. Every GD run gets the gradient-flow time T_GD = the largest eta * steps of any SGD grid point
    (1.8 * 300k), i.e. at least as much as every SGD run: a GD failure is not a shorter budget.
  * Label noise. SGD with batch 1, step eta and label noise sigma diffuses at rate eta * sigma^2 * Sigma per unit
    time (Sigma = X^T X / N); full-batch GD with sigma_GD at eta_GD * sigma_GD^2 / N * Sigma. The gdnoise grid is
    therefore over the temperature tau = eta * sigma^2 / batch, with sigma_GD = sqrt(tau * N / eta_GD), on a tau
    range that covers the SGD grid's (0.004 .. 0.9). Only the label-noise part of SGD's noise is matched: the
    minibatch-sampling noise of SGD has no counterpart in this arm.
  * Selection ties. As in the SGD search, the lowest mean validation MSE wins, clipped at PLOT["mse_floor"]; ties at
    the floor go to the setting that reaches it first. GD step counts differ between step sizes, so "first" is
    measured in gradient-flow time here, not in steps.

    mpirun -n 128 python ising/ising_supp/gd_vs_sgd.py --out <dir> search --arm gd
    mpirun -n 128 python ising/ising_supp/gd_vs_sgd.py --out <dir> search --arm gdnoise
    mpirun -n 91  python ising/ising_supp/gd_vs_sgd.py --out <dir> final
    python ising/ising_supp/gd_vs_sgd.py --out <dir> figures
"""

import argparse
import functools
import hashlib
import json
import math
import shutil
from pathlib import Path

import numpy as np

from common import (atomic_save_tensors, atomic_write_text, build_problem, floor_crossing, select_on_validation,
                    train)
from config import CONFIG, MODEL_COLORS, MODEL_LABELS, PLOT, REPO_ROOT
from ising_seed_table import ROWS, row_config
from mpi_pool import PARALLEL, SIZE, is_root, log, run_tasks
from search_best_settings import randomized_runs

MODEL_NAMES = ("parameterized", "regularized", "vanilla")
ARMS = ("sgd", "gd", "gdnoise")
GD_LRS = (10.0, 30.0, 100.0, 300.0, 600.0)
TAUS = (0.01, 0.03, 0.1, 0.3, 1.0)
SEARCH_REPS = 10  # as the SGD search (ising_noise_randomized.sh: --reps 10)
LOG_POINTS = 300  # logged points per GD run, as the 300k / log_every = 1000 of the SGD runs
STEP_SLACK = 1e-9

ARM_STYLE = dict(sgd=("#15202B", "-", "SGD"),
                 gd=("#E69F00", "--", "GD"),
                 gdnoise=("#CC79A7", "-.", "GD + label noise"))
D1_FLOOR = 1e-16  # display floor of the log D1 axis (as PLOT's mse_floor for the MSE)
HIST_LIMIT, HIST_BINS = 2.0, 81  # odd: zero sits in the middle of a bin
EXACT_TOL = 1e-3  # a coupling counts as recovered when |w - w*| < EXACT_TOL


def gd_time_budget(cfg=CONFIG):
    # The largest eta * steps of any SGD grid point: every GD run gets at least the time of every SGD run.
    return max(max(cfg[f"{m}_lrs"]) * cfg[f"{m}_steps"] for m in MODEL_NAMES)


def gd_steps(lr):
    return math.ceil(gd_time_budget() / lr - STEP_SLACK)


def gd_candidates(arm, name, n_train):
    # [(settings passed to train, extra metadata)] of one model in one GD arm.
    lams = sorted(set(CONFIG["lambdas"])) if name == "regularized" else [None]
    taus = TAUS if arm == "gdnoise" else (0.0,)
    out = []
    for lam in lams:
        for lr in GD_LRS:
            for tau in taus:
                settings = dict(batch_size=0, lr=lr, fresh_noise=float(math.sqrt(tau * n_train / lr)),
                                steps=gd_steps(lr))
                if lam is not None:
                    settings["lam"] = lam
                elif name == "vanilla":
                    settings["lam"] = 0.0
                out.append((settings, dict(tau=tau)))
    return out


def with_logging(cfg, settings):
    # ~LOG_POINTS logged points whatever the step count (logging does not touch the trajectory or its RNG streams).
    return dict(cfg, log_every=max(1, settings["steps"] // LOG_POINTS))


def code_tag(*parts):
    key = json.dumps(parts, sort_keys=True).encode()
    return hashlib.sha256(key + (REPO_ROOT / "core" / "common.py").read_bytes()).hexdigest()[:20]


# ----------------------------------------------------------------------------------------------------- search


@functools.lru_cache(maxsize=2)
def _problem(cfg_json):
    return build_problem(json.loads(cfg_json))


def search_run(task, partial):
    # One (candidate, randomisation) run: validation curve, test MSE and D1, or the error. Cached.
    seeded, parameterized, settings = task
    cfg = with_logging(seeded, settings)
    cached = partial / f"{code_tag(cfg, parameterized, settings)}.json"
    if cached.exists():
        return json.loads(cached.read_text())
    problem = _problem(json.dumps(cfg, sort_keys=True))
    try:
        w, history = train(problem, cfg, parameterized, **settings, record=True)
        out = dict(error=None, val_curve=history["val_mse"].tolist(), steps=history["step"].tolist(),
                   test=float(history["test_mse"][-1]), D1=float(np.abs(w - problem.w_star).sum()))
    except FloatingPointError as error:
        out = dict(error=str(error))
    atomic_write_text(cached, json.dumps(out))
    return out


def grid_edges(row, candidates):
    # Hyperparameters whose selected value is the smallest or largest of its grid.
    edges = []
    for key in ("lr", "lam", "tau"):
        values = sorted({c.get(key, m.get(key)) for c, m in candidates} - {None})
        if len(values) > 1 and row[key] in (values[0], values[-1]):
            edges.append(key)
    return edges


def select(name, candidates, outcomes, out_dir):
    table = []
    for (settings, meta), runs in zip(candidates, outcomes, strict=True):
        row = dict(settings, **meta)
        failed = next((run for run in runs if run["error"] is not None), None)
        if failed is None:
            curves = np.array([run["val_curve"] for run in runs])
            time_axis = settings["lr"] * np.asarray(runs[0]["steps"], dtype=float)
            test = [run["test"] for run in runs]
            row.update(val_mse=float(curves[:, -1].mean()), test_mse=float(np.mean(test)),
                       test_mse_std=float(np.std(test, ddof=1)), D1=float(np.mean([run["D1"] for run in runs])),
                       status="ok", crossing_time=floor_crossing(time_axis, curves.mean(0), PLOT["mse_floor"]))
        else:
            row.update(val_mse=None, status=failed["error"])
        table.append(row)
    atomic_write_text(out_dir / f"{name}_search.json", json.dumps(table, indent=2))
    finite = [i for i, row in enumerate(table) if row["status"] == "ok"]
    if not finite:
        raise RuntimeError(f"{name}: every candidate failed; revise GD_LRS")
    pick = finite[select_on_validation([table[i]["val_mse"] for i in finite],
                                       [table[i]["crossing_time"] for i in finite], PLOT["mse_floor"])]
    best, (settings, meta) = table[pick], candidates[pick]
    edges = grid_edges(best, candidates)
    if edges:
        print(f"WARNING {name}: the selected setting is on the grid edge of {edges}; the grid may be truncated")
    print(f"{name}: selected {settings} {meta}, val MSE {best['val_mse']:.3g}, test MSE {best['test_mse']:.3g}, "
          f"mean D1 {best['D1']:.3g}; {len(finite)}/{len(table)} candidates finite", flush=True)
    return dict(settings=settings, **meta, protocol="randomized", val_mse=best["val_mse"],
                test_mse=best["test_mse"], D1=best["D1"], on_grid_edge=edges,
                failed_candidates=len(table) - len(finite))


def run_search(out, arm):
    out_dir = out / f"search_{arm}"
    partial = out_dir / "partial"
    if is_root():
        partial.mkdir(parents=True, exist_ok=True)
    runs = randomized_runs(CONFIG, SEARCH_REPS)
    n_train = _problem(json.dumps(runs[0], sort_keys=True)).N  # N does not depend on the seeds
    candidates = {name: gd_candidates(arm, name, n_train) for name in MODEL_NAMES}
    tasks = [(seeded, name == "parameterized", settings)
             for name in MODEL_NAMES for settings, _ in candidates[name] for seeded in runs]
    done = [0]

    def report(index, result):
        done[0] += 1
        if PARALLEL and done[0] % 100 == 0:
            log(f"  [{done[0]}/{len(tasks)} runs finished]")

    log(f"Search {arm}: {len(tasks)} runs ({ {n: len(c) for n, c in candidates.items()} } candidates x "
        f"{len(runs)} randomisations), GD time budget {gd_time_budget():g}, on {max(SIZE - 1, 1)} worker(s)")
    results = run_tasks(lambda t: search_run(t, partial), tasks,
                        cost=lambda t: (2 if t[1] else 1) * t[2]["steps"], on_result=report)
    if not is_root():
        return
    selected, position = {}, 0
    for name in MODEL_NAMES:
        k = len(candidates[name])
        outcomes = [results[position + c * len(runs): position + (c + 1) * len(runs)] for c in range(k)]
        position += k * len(runs)
        selected[name] = select(name, candidates[name], outcomes, out_dir)
    atomic_write_text(out_dir / "best_settings.json", json.dumps(selected, indent=2))
    print(f"Saved {out_dir / 'best_settings.json'}")
    shutil.rmtree(partial, ignore_errors=True)  # every table is written


# ------------------------------------------------------------------------------------------------------ final

SAVED_KEYS = ("step", "D1", "test_mse", "train_mse", "train_observed_mse", "charge_rms")


def arm_settings(out, arm, sgd_settings):
    path = sgd_settings if arm == "sgd" else out / f"search_{arm}" / "best_settings.json"
    if not path.exists():
        raise SystemExit(f"{path} missing: run the search stage of arm {arm} first (or leave {arm} out of --arms)")
    return {name: json.loads(path.read_text())[name] for name in MODEL_NAMES}


def final_run(task, runs_dir):
    arm, name, mode, rep, settings = task
    path = runs_dir / f"{arm}_{name}_{mode}_rep{rep}.safetensors"
    meta_path = path.with_suffix(".json")
    if meta_path.exists():
        return json.loads(meta_path.read_text())
    cfg = row_config(mode, rep)
    if arm != "sgd":
        cfg = with_logging(cfg, settings)
    problem = build_problem(cfg)
    try:
        w, history = train(problem, cfg, name == "parameterized", **settings, record=True)
    except FloatingPointError as error:
        meta = dict(error=str(error))
    else:
        atomic_save_tensors({**{k: np.asarray(history[k], dtype=float) for k in SAVED_KEYS}, "w": w,
                             "w_star": problem.w_star}, path)
        meta = dict(error=None, D1=float(np.abs(w - problem.w_star).sum()),
                    test_mse=float(np.mean((problem.X_test @ w - problem.y_test) ** 2)))
    meta.update(arm=arm, model=name, mode=mode, rep=rep, settings=settings, init_seed=cfg["init_seed"])
    atomic_write_text(meta_path, json.dumps(meta, indent=2))
    return meta


def run_final(out, arms, sgd_settings, sgd_seed_table):
    runs_dir = out / "final" / "runs"
    if is_root():
        runs_dir.mkdir(parents=True, exist_ok=True)
    selected = {arm: arm_settings(out, arm, sgd_settings) for arm in arms}
    tasks = [(arm, name, mode, rep, selected[arm][name]["settings"])
             for arm in arms for name in MODEL_NAMES for mode, rep in ROWS]

    def report(index, meta):
        status = meta["error"] or f"D1={meta['D1']:.6g} test MSE={meta['test_mse']:.6g}"
        log(f"  {meta['arm']} {meta['model']} {meta['mode']} rep {meta['rep']}: {status}")

    log(f"Final: {len(tasks)} runs on {max(SIZE - 1, 1)} worker(s)")
    results = run_tasks(lambda t: final_run(t, runs_dir), tasks,
                        cost=lambda t: (2 if t[1] == "parameterized" else 1) * t[4]["steps"], on_result=report)
    if not is_root():
        return
    # The SGD arm is the seed table again (now with histories): it must reproduce it, else something changed.
    if "sgd" in arms and sgd_seed_table.is_dir():
        worst = 0.0
        for meta in results:
            ref = sgd_seed_table / f"{meta['model']}_{meta['mode']}_rep{meta['rep']}.json"
            if meta["arm"] == "sgd" and meta["error"] is None and ref.exists():
                old = json.loads(ref.read_text())["D1"]
                worst = max(worst, abs(meta["D1"] - old) / max(abs(old), 1e-12))
        print(f"SGD arm against the seed table in {sgd_seed_table}: largest relative D1 difference {worst:.3g}")
    atomic_write_text(out / "final" / "selected.json", json.dumps(selected, indent=2))
    errors = [m for m in results if m["error"] is not None]
    print(f"{len(results) - len(errors)}/{len(results)} runs finished"
          + "".join(f"\n  FAILED {m['arm']} {m['model']} {m['mode']} rep {m['rep']}: {m['error']}" for m in errors))


# ---------------------------------------------------------------------------------------------------- figures


def load_final(out):
    from safetensors.numpy import load_file

    runs_dir = out / "final" / "runs"
    selected = json.loads((out / "final" / "selected.json").read_text())
    data = {}
    for meta_path in sorted(runs_dir.glob("*.json")):
        meta = json.loads(meta_path.read_text())
        key = (meta["arm"], meta["model"])
        entry = data.setdefault(key, dict(runs=[], failed=[]))
        if meta["error"] is not None:
            entry["failed"].append(f"{meta['mode']} rep {meta['rep']}: {meta['error']}")
            continue
        tensors = load_file(str(meta_path.with_suffix(".safetensors")))
        tensors["time"] = meta["settings"]["lr"] * tensors["step"]
        entry["runs"].append(dict(meta=meta, **tensors))
    return selected, data


def arm_label(arm, entry_settings):
    s = entry_settings["settings"]
    parts = [f"η={s['lr']:g}"]
    if arm == "gdnoise":
        parts.append(f"τ={entry_settings['tau']:g}")
    elif s["fresh_noise"]:
        parts.append(f"σ={s['fresh_noise']:g}")
    if s.get("lam"):
        parts.append(f"λ={s['lam']:g}")
    return f"{ARM_STYLE[arm][2]} ({', '.join(parts)})"


def draw_band(ax, runs, key, floor, arm, label):
    # Mean over the instances (bold) and the min-max envelope over them (shaded), against t = eta * step > 0.
    color, style, _ = ARM_STYLE[arm]
    t = runs[0]["time"]
    stack = np.stack([r[key] for r in runs])
    keep = t > 0
    if len(runs) < len(ROWS):  # some instances failed: say so where the curve is drawn
        label = f"{label}, {len(runs)}/{len(ROWS)} instances"
    ax.plot(t[keep], np.maximum(stack.mean(0), floor)[keep], color=color, ls=style, lw=2, label=label)
    ax.fill_between(t[keep], np.maximum(stack.min(0), floor)[keep], np.maximum(stack.max(0), floor)[keep],
                    color=color, alpha=0.15, linewidth=0)


def vanilla_limit(runs_cfgs):
    # D1 and test MSE of the point GD and noiseless SGD both converge to from w0: w0 + projection of (w* - w0) on the
    # row space of X (every update is a combination of the rows of X).
    D1, test = [], []
    for cfg in runs_cfgs:
        p = build_problem(cfg)
        w = p.w0 + p.X.T @ np.linalg.solve(p.X @ p.X.T, p.X @ (p.w_star - p.w0))
        D1.append(np.abs(w - p.w_star).sum())
        test.append(np.mean((p.X_test @ w - p.y_test) ** 2))
    return float(np.mean(D1)), float(np.mean(test))


def figures(out):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    import make_figures as mf  # the rcParams, axes style and legend of the paper figures

    selected, data = load_final(out)
    arms = [a for a in ARMS if a in selected]
    fig_dir = out / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    def export(fig, name):
        for ext in ("png", "pdf"):
            fig.savefig(fig_dir / f"{name}.{ext}", dpi=PLOT["dpi"], bbox_inches="tight", facecolor="white")
        plt.close(fig)

    n_inst = {k: len(v["runs"]) for k, v in data.items()}
    band_note = f"line: mean, band: min-max over the {max(n_inst.values())} instances"

    # Plot 1: recovery (D1) and test MSE against gradient-flow time, one column per model.
    fig, axes = plt.subplots(2, 3, figsize=(21, 13), layout="constrained", sharex="col")
    lim = vanilla_limit([row_config(m, r) for m, r in ROWS])
    for col, name in enumerate(MODEL_NAMES):
        for row, (key, floor, ylabel) in enumerate((("D1", D1_FLOOR, r"$D_1=\|w-w^*\|_1$"),
                                                    ("test_mse", PLOT["mse_floor"], "Test MSE"))):
            ax = axes[row, col]
            for arm in arms:
                runs = data.get((arm, name), {}).get("runs")
                if runs:
                    draw_band(ax, runs, key, floor, arm, arm_label(arm, selected[arm][name]))
            if name == "vanilla":
                ax.axhline(max(lim[row], floor), color="0.4", ls=":", lw=2,
                           label="closed-form GD / noiseless-SGD limit")
            mf.style_axes(ax)
            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.set(ylabel=ylabel)
            if row == 0:
                ax.set_title(mf.MODEL_LABELS[name], color=MODEL_COLORS[name])
                mf.inside_legend(ax, loc="lower left")
            else:
                ax.set_xlabel(r"Gradient-flow time $t=\eta\,k$")
    fig.suptitle(f"SGD vs full-batch GD, each with validation-selected hyperparameters ({band_note})",
                 fontsize=PLOT["label_size"])
    export(fig, "1_recovery_vs_time")

    # Plot 2: charge RMS and M_{2,w} of the parameterized model against gradient-flow time.
    fig, axes = plt.subplots(1, 2, figsize=(16, 7), layout="constrained")
    for arm in arms:
        runs = data.get((arm, "parameterized"), {}).get("runs")
        if not runs:
            continue
        for r in runs:
            r["charge_m2"] = r["charge_rms"] ** 2  # M_{2,w} = <chi^2>, as in make_figures.draw_M2
        draw_band(axes[0], runs, "charge_rms", PLOT["charge_floor"], arm, arm_label(arm, selected[arm]["parameterized"]))
        draw_band(axes[1], runs, "charge_m2", PLOT["m2_floor"], arm, arm_label(arm, selected[arm]["parameterized"]))
    for ax, ylabel in zip(axes, (r"Charge RMS $\|\chi\|_2/\sqrt{d}$", r"$M_{2,w}=\langle\chi^2\rangle$")):
        mf.style_axes(ax)
        ax.set(xscale="log", yscale="log", xlabel=r"Gradient-flow time $t=\eta\,k$", ylabel=ylabel)
    mf.inside_legend(axes[0], loc="lower left")
    fig.suptitle(f"Parametrized model: charge under SGD and GD ({band_note})", fontsize=PLOT["label_size"])
    export(fig, "2_charge_vs_time")

    # Plot 4: final learned weights pooled over the instances; values beyond +-HIST_LIMIT go to the edge bins.
    edges = np.linspace(-HIST_LIMIT, HIST_LIMIT, HIST_BINS + 1)
    summary = dict(selected=selected, gd_time_budget=gd_time_budget(), instances=[f"{m} rep {r}" for m, r in ROWS],
                   exact_tolerance=EXACT_TOL, histogram_limit=HIST_LIMIT, models={})
    fig, axes = plt.subplots(1, 3, figsize=(21, 6.5), layout="constrained")
    for ax, name in zip(axes, MODEL_NAMES):
        for arm in arms:
            entry = data.get((arm, name))
            if not entry or not entry["runs"]:
                continue
            runs = entry["runs"]
            w = np.concatenate([r["w"] for r in runs])
            w_star = np.concatenate([r["w_star"] for r in runs])
            sign_acc = float(np.mean(np.sign(w) == w_star))
            exact = float(np.mean(np.abs(w - w_star) < EXACT_TOL))
            beyond = int(np.sum(np.abs(w) > HIST_LIMIT))
            fractions, _ = np.histogram(np.clip(w, -HIST_LIMIT, HIST_LIMIT), bins=edges)
            color, style, _ = ARM_STYLE[arm]
            ax.stairs(fractions / len(w), edges, color=color, ls=style, lw=2,
                      label=f"{ARM_STYLE[arm][2]}: signs {100 * sign_acc:.1f}%, |w−w*|<{EXACT_TOL:g} {100 * exact:.1f}%")
            final = lambda k: np.array([r[k][-1] for r in runs])
            # Is the run still moving at the end? Relative change of the clean train MSE over the last 10% of it.
            tail = np.array([abs(r["train_mse"][-1] - r["train_mse"][int(0.9 * (len(r["train_mse"]) - 1))])
                             / max(r["train_mse"][int(0.9 * (len(r["train_mse"]) - 1))], 1e-300) for r in runs])
            summary["models"].setdefault(name, {})[arm] = dict(
                instances=len(runs), failed=entry["failed"], settings=selected[arm][name],
                D1_mean=float(final("D1").mean()), D1_min=float(final("D1").min()), D1_max=float(final("D1").max()),
                test_mse_mean=float(final("test_mse").mean()), test_mse_max=float(final("test_mse").max()),
                train_mse_mean=float(final("train_mse").mean()),
                train_mse_rel_change_last_10pct_max=float(tail.max()),
                sign_accuracy=sign_acc, exact_fraction=exact, weights_beyond_hist_limit=beyond,
                final_time=float(runs[0]["time"][-1]),
                charge_rms_final_mean=float(final("charge_rms").mean()) if name == "parameterized" else None)
        for x in (-1, 1):
            ax.axvline(x, color="0.5", ls=":", lw=1.5, zorder=0)
        mf.style_axes(ax)
        ax.set(title=mf.MODEL_LABELS[name], xlabel="Learned interaction", ylabel="Fraction of couplings per bin")
        ax.title.set_color(MODEL_COLORS[name])
        ax.set_ylim(bottom=0)
        ax.margins(y=0.25)
        mf.inside_legend(ax, loc="upper center")
    fig.suptitle(f"Final weights pooled over the {max(n_inst.values())} instances "
                 f"(values beyond ±{HIST_LIMIT:g} counted in the edge bins)", fontsize=PLOT["label_size"])
    export(fig, "4_final_weights")

    summary["vanilla_closed_form_limit"] = dict(D1_mean=lim[0], test_mse_mean=lim[1])
    atomic_write_text(out / "summary.json", json.dumps(summary, indent=2))
    for name, arms_summary in summary["models"].items():
        for arm, s in arms_summary.items():
            print(f"{name:13s} {arm:8s} D1 {s['D1_mean']:.3g} [{s['D1_min']:.3g}, {s['D1_max']:.3g}]  "
                  f"test {s['test_mse_mean']:.3g}  signs {s['sign_accuracy']:.4f}  exact {s['exact_fraction']:.4f}  "
                  f"train-MSE change in last 10% {s['train_mse_rel_change_last_10pct_max']:.2g}  "
                  f"failed {len(s['failed'])}")
    print(f"Figures in {fig_dir}, numbers in {out / 'summary.json'}")


# ------------------------------------------------------------------------------------------------------- main


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, required=True, help="output folder of this experiment")
    sub = parser.add_subparsers(dest="stage", required=True)
    s = sub.add_parser("search")
    s.add_argument("--arm", choices=("gd", "gdnoise"), required=True)
    f = sub.add_parser("final")
    f.add_argument("--arms", nargs="+", choices=ARMS, default=list(ARMS))
    f.add_argument("--sgd-results", type=Path, default=REPO_ROOT / "results_ising_noise_2057876",
                   help="folder of the SGD randomized search (best_settings.json, seed_table/runs)")
    sub.add_parser("figures")
    args = parser.parse_args()
    if is_root():
        args.out.mkdir(parents=True, exist_ok=True)
    if args.stage == "search":
        run_search(args.out, args.arm)
    elif args.stage == "final":
        run_final(args.out, args.arms, args.sgd_results / "best_settings.json", args.sgd_results / "seed_table" / "runs")
    elif is_root():
        figures(args.out)


if __name__ == "__main__":
    main()
