import argparse
import json
import re
from pathlib import Path

import numpy as np
from safetensors.numpy import load_file

import bestof
from config import CHARGE_COLOR
from config import MODEL_COLORS
from config import RESULTS_DIR
from nn_config import MODELS
from nn_config import MODES
from nn_config import N_REPS
from nn_config import NN_CONFIG
from nn_config import NN_RESULTS_DIR
from nn_config import nn_settings
from nn_config import randomisations

LABELS = {"parameterized": "Parametrized", "regularized": "Regularized", "vanilla": "Vanilla"}
COLORS = {**{m: MODEL_COLORS[m] for m in MODELS}, "other": CHARGE_COLOR}
RULES = {"val_mse": "tuned on validation MSE", "val_mse_bin": "tuned on validation MSE at ±1"}
GRIDS = {"lr": NN_CONFIG["lrs"], "sigma": NN_CONFIG["sigmas"], "lam": NN_CONFIG["lambdas"]}


def edges(setting):
    return [k for k in bestof.on_edge(setting, GRIDS) if k != "lam" or setting["model"] == "regularized"]
TABLE_HEADER = (
    "selection",
    "student",
    "selected",
    "finite settings",
    "test MSE",
    "test MSE at ±1",
    "cost of ±1",
    "within 0.01 of ±1",
    "on grid edge",
)
METRICS = ("train_mse", "val_mse", "test_mse", "train_mse_bin", "val_mse_bin", "test_mse_bin")
EXTRA = ("bin_dist_mean", "frac_pos", "frac_near_0.01", "frac_near_0.1", "charge_rms", "mean_abs_u", "mean_abs_v")


def load(results, steps=None, reps=N_REPS):
    # Merge the shards into arrays indexed by (setting, randomisation); every setting of the grid must be there once.
    settings = nn_settings(NN_CONFIG)
    index = {json.dumps(s, sort_keys=True): i for i, s in enumerate(settings)}
    suffix = ("" if steps is None else f"_T{steps}") + ("" if reps == N_REPS else f"_R{reps}")
    paths = [p for p in sorted(results.glob("nn_shard*.json")) if re.fullmatch(rf"nn_shard\d+of\d+{suffix}", p.stem)]
    if not paths:
        raise SystemExit(f"no outputs in {results} for suffix {suffix!r}")
    S, P = len(settings), 2 * reps
    arrays, seen, hashes, step = {}, np.zeros(S, dtype=bool), set(), None
    for path in paths:
        meta = json.loads(path.read_text())
        if meta["randomisations"] != [list(r) for r in randomisations(reps)]:
            raise SystemExit(f"{path}: wrong randomisations")
        hashes.add(meta["code_hash"])
        tensors = load_file(path.with_suffix(".safetensors"))
        shard_settings = meta["settings"]
        where = np.array([index[json.dumps(shard_settings[int(i)], sort_keys=True)] for i in tensors["setting_of_run"]])
        rand = tensors["randomisation_of_run"]
        if seen[np.unique(where)].any():
            raise SystemExit(f"{path}: settings already loaded from another shard")
        seen[where] = True
        if step is None:
            step = tensors["hist_step"]
        for name in (*METRICS, *EXTRA):
            arrays.setdefault(name, np.full((len(step), S, P), np.nan))[:, where, rand] = tensors[f"hist_{name}"]
        arrays.setdefault("final_weights", np.full((S, P, tensors["final_weights"].shape[1]), np.nan))[where, rand] = (
            tensors["final_weights"]
        )
        arrays.setdefault("fail_step", np.full((S, P), -2, dtype=np.int64))[where, rand] = tensors["fail_step"]
        arrays["teacher"] = tensors["teacher"]
    if not seen.all():
        raise SystemExit(f"{int((~seen).sum())} settings missing")
    if (arrays["fail_step"] == -2).any():
        raise SystemExit("some runs are missing")
    if len(hashes) != 1:
        raise SystemExit(f"shards from different code: {sorted(hashes)}")
    return settings, arrays, step, hashes.pop()


def pick(settings, arrays, model, rule):
    members = [i for i, s in enumerate(settings) if s["model"] == model]
    finite = (arrays["fail_step"][members] < 0).all(1)
    scores = arrays[rule][-1, members].mean(1)
    best = bestof.select(scores, finite)
    return None if best is None else members[best], int(finite.sum()), len(members)


def describe(setting):
    text = f"η {setting['lr']:g}, σ {setting['sigma']:g}"
    return text + (f", λ {setting['lam']:g}" if setting["model"] == "regularized" else "")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=Path, default=NN_RESULTS_DIR)
    parser.add_argument("--out", type=Path, default=RESULTS_DIR / "teacher_student")
    parser.add_argument("--steps", type=int, default=None, help="only for smoke outputs")
    parser.add_argument("--reps", type=int, default=N_REPS)
    args = parser.parse_args()

    settings, arrays, step, code = load(args.results, args.steps, args.reps)
    modes = np.array([m for m, *_ in randomisations(args.reps)])
    print(f"code {code}; {len(settings)} settings x {modes.size} randomisations; last logged step {int(step[-1])}")
    summary, tensors = {"code_hash": code, "randomisations": modes.size, "steps": int(step[-1])}, {"step": step}
    rows = []
    for rule, rule_label in RULES.items():
        summary[rule], series, hists = {}, [], []
        for model in MODELS:
            i, n_finite, n_all = pick(settings, arrays, model, rule)
            if i is None:
                rows.append([rule_label, LABELS[model], f"no setting finite on all {modes.size}"] + [""] * 6)
                continue
            s = settings[i]
            m = {k: arrays[k][-1, i] for k in (*METRICS, *EXTRA)}
            weights = arrays["final_weights"][i]
            near = bestof.mean_sd(m["frac_near_0.01"])
            rows.append([
                rule_label,
                LABELS[model],
                describe(s),
                f"{n_finite}/{n_all}",
                bestof.mean_sd(m["test_mse"]),
                bestof.mean_sd(m["test_mse_bin"]),
                f"{np.nanmean(m['test_mse_bin']) / np.nanmean(m['test_mse']):.2f}×",
                near,
                ", ".join(edges(s)) or "no",
            ])
            by_mode = {mode: {k: bestof.statistics(v[modes == mode]) for k, v in m.items()} for mode in MODES}
            summary[rule][model] = {
                "setting": s,
                "finite_settings": [n_finite, n_all],
                "on_edge": edges(s),
                "all": {k: bestof.statistics(v) for k, v in m.items()},
                "by_mode": by_mode,
            }
            tag = f"{rule}/{model}"
            tensors[f"{tag}/weights"] = weights
            for key in ("test_mse", "test_mse_bin"):
                tensors[f"{tag}/{key}"] = arrays[key][:, i]
            for key, suffix, style in (("test_mse", "test", "-"), ("test_mse_bin", "test at ±1", "--")):
                series.append((f"{LABELS[model]}: {suffix}", COLORS[model], style, step, arrays[key][:, i]))
            hists.append((LABELS[model], COLORS[model], weights.ravel()))
        bestof.draw_curves(
            args.out,
            f"training_test_{rule}",
            series,
            "SGD update",
            "Test MSE (mean over runs)",
            f"Teacher-student, {rule_label}",
        )
        bestof.draw_weights(
            args.out,
            f"learned_weights_{rule}",
            bestof.pooled_histograms(hists),
            "Learned weight",
            f"Learned weights, {rule_label} ({modes.size} runs pooled)",
        )
    for line in bestof.markdown_table(
        [
            "selection",
            "student",
            "selected",
            "finite settings",
            "test MSE",
            "test MSE at ±1",
            "cost of ±1",
            "within 0.01 of ±1",
            "on grid edge",
        ],
        rows,
    ):
        print(line)
    bestof.write_table(args.out, "table", TABLE_HEADER, rows)
    bestof.write_bundle(args.out, summary, tensors)


if __name__ == "__main__":
    main()
