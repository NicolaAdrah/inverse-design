import argparse
import json
import re
from pathlib import Path

import numpy as np
from safetensors.numpy import load_file

import bestof
from common import floor_crossing
from common import select_on_validation
from config import CHARGE_COLOR
from config import CONFIG
from config import MODEL_COLORS
from config import PLOT
from config import RESULTS_DIR
from run_ising_hadamard import grid
from run_ising_hadamard import LAMBDAS
from run_ising_hadamard import LRS
from run_ising_hadamard import MODELS
from run_ising_hadamard import MODES
from run_ising_hadamard import N_REPS
from run_ising_hadamard import NOISES
from run_ising_hadamard import OUT_DIR
from run_ising_hadamard import replicates

LABELS = {
    "binary": "Binary parametrized",
    "binary_u0": "Binary parametrized, u = 0",
    "hadamard": "Hadamard + double well",
    "regularized": "Regularized",
    "vanilla": "Vanilla",
}
SHORT = {
    "binary": "Binary",
    "binary_u0": "Binary, u = 0",
    "hadamard": "Hadamard + DW",
    "regularized": "Regularized",
    "vanilla": "Vanilla",
}
COLORS = {
    "binary": MODEL_COLORS["parameterized"],
    "binary_u0": "#CC79A7",
    "hadamard": CHARGE_COLOR,
    "regularized": MODEL_COLORS["regularized"],
    "vanilla": MODEL_COLORS["vanilla"],
}
PENALISED = ("hadamard", "regularized")
RULES = {"D1": "tuned on D1 against the teacher (oracle)", "val": "tuned on validation MSE"}
# The paper's own selected settings; (model, eta, sigma, lambda).
FIXED = (
    ("binary", 0.6, 0.6, 0.0),
    ("binary_u0", 0.6, 0.6, 0.0),
    ("binary_u0", 0.6, 0.0, 0.0),
    ("binary", 0.6, 0.0, 0.0),
    ("regularized", 1.2, 0.0, 0.1),
    ("vanilla", 0.6, 0.0, 0.0),
)
EXACT = 1e-6  # D1 below this counts as exact recovery
GRIDS = {"lr": LRS, "noise": NOISES, "lam": LAMBDAS}


def key(s):
    return (s["lr"], s["noise"], s["lam"])


def load_model(root, model, reps, steps_override=None):
    suffix = ("" if steps_override is None else f"_T{steps_override}") + ("" if reps == N_REPS else f"_R{reps}")
    paths = [p for p in sorted(root.glob(f"{model}_shard*.json")) if re.fullmatch(rf"{model}_shard\d+of\d+{suffix}", p.stem)]
    if not paths:
        raise SystemExit(f"no outputs for {model} in {root}")
    settings = grid(model)
    index = {key(s): i for i, s in enumerate(settings)}
    S = len(settings)
    arrays, seen, hashes, steps = {}, np.zeros(S, dtype=bool), set(), None
    for path in paths:
        meta = json.loads(path.read_text())
        if meta["replicates"] != [list(r) for r in replicates(reps)] or meta["steps"] != (steps_override or CONFIG["parameterized_steps"]):
            raise SystemExit(f"{path}: wrong replicates or steps")
        hashes.add(meta["code_hash"])
        for setting in meta["settings"]:
            if seen[index[key(setting)]]:
                raise SystemExit(f"duplicate setting {setting}")
            seen[index[key(setting)]] = True
        tensors = load_file(path.with_suffix(".safetensors"))
        step = tensors.pop("hist_step")
        if steps is not None and not np.array_equal(steps, step):
            raise SystemExit(f"{path}: logging steps differ between shards")
        steps = step
        for name, value in tensors.items():
            value = np.moveaxis(value, 1, 0) if name.startswith("hist_") else value
            fill = 0 if name == "stop_step" else np.nan
            arrays.setdefault(name, np.full((S, *value.shape[1:]), fill, dtype=value.dtype))
            for local, setting in enumerate(meta["settings"]):
                arrays[name][index[key(setting)]] = value[local]
    if not seen.all():
        raise SystemExit(f"{model}: {int((~seen).sum())} settings missing")
    if len(hashes) != 1:
        raise SystemExit(f"{model}: shards from different code: {sorted(hashes)}")
    return settings, arrays, steps, hashes.pop()


def run_statistics(arrays, i):
    w = arrays["w_final"][i]
    stopped = arrays["stop_step"][i] > 0
    dist = np.abs(np.abs(w) - 1)
    return {
        "D1": arrays["hist_D1"][i, -1],
        "train_mse": arrays["hist_train_mse"][i, -1],
        "test_mse": arrays["hist_test_mse"][i, -1],
        "val_mse": arrays["hist_val_mse"][i, -1],
        "test_mse_bin": arrays["test_mse_bin"][i],
        "near_0.01": np.where(stopped, np.nan, (dist < 1e-2).mean(1)),
    }


def crossing_text(steps, curves, n_train):
    mean = floor_crossing(steps, curves.mean(1), PLOT["mse_floor"])
    runs = [floor_crossing(steps, curves[:, r], PLOT["mse_floor"]) for r in range(curves.shape[1])]
    reached = np.array([x for x in runs if x is not None])
    text = "mean: not reached" if mean is None else f"mean: {mean / n_train:.0f} epochs ({mean // 1000}k updates)"
    if len(reached) == 0:
        return f"{text}; 0/{len(runs)} runs"
    spread = f"{np.median(reached) / n_train:.0f} [{reached.min() / n_train:.0f}, {reached.max() / n_train:.0f}]"
    return f"{text}; median run {spread} epochs, {len(reached)}/{len(runs)} runs"


def describe(model, setting):
    text = f"η {setting['lr']:g}, σ {setting['noise']:g}"
    return text + (f", λ {setting['lam']:g}" if model in PENALISED else "")


def row(model, setting, stats, steps, curves, n_train):
    exact = int((stats["D1"] < EXACT).sum())
    return [
        LABELS[model],
        describe(model, setting),
        bestof.mean_sd(stats["D1"]),
        f"{exact}/{len(stats['D1'])}",
        bestof.mean_sd(stats["test_mse"]),
        crossing_text(steps, curves, n_train),
        bestof.mean_sd(stats["test_mse_bin"]),
        bestof.mean_sd(stats["near_0.01"]),
    ]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=OUT_DIR)
    parser.add_argument("--out", type=Path, default=RESULTS_DIR / "ising_randomized")
    parser.add_argument("--reps", type=int, default=N_REPS)
    parser.add_argument("--steps", type=int, default=None, help="only for smoke outputs")
    args = parser.parse_args()

    reps = replicates(args.reps)
    mode_of = np.array([mode for mode, _ in reps])
    floor = PLOT["mse_floor"]
    data = {model: load_model(args.input, model, args.reps, args.steps) for model in MODELS}
    n_train = int(np.floor(CONFIG["ratio"] * data["binary"][1]["w_final"].shape[-1]))
    if len({data[m][3] for m in MODELS}) != 1:
        raise SystemExit(f"models from different code: { {m: data[m][3] for m in MODELS} }")
    header = [
        "model",
        "selected",
        "D1",
        "exact",
        "test MSE",
        "test MSE stays below 1e-16",
        "±1 test MSE",
        "within 0.01 of ±1",
    ]

    summary = {"randomisations": len(reps), "code_hash": {m: data[m][3] for m in MODELS}}
    tensors = {"step": data["binary"][2]}
    for rule, rule_label in RULES.items():
        summary[rule], rows, series, hists = {}, [], [], []
        for model in MODELS:
            settings, arrays, steps, _ = data[model]
            finite = (arrays["stop_step"] == 0).all(1)
            if rule == "D1":
                pick = bestof.select(arrays["hist_D1"][:, -1].mean(1), finite)
            else:
                members = np.flatnonzero(finite)
                mean_val = arrays["hist_val_mse"][members, -1].mean(1)
                crossings = [floor_crossing(steps, arrays["hist_val_mse"][m].mean(1), floor) for m in members]
                pick = None if len(members) == 0 else int(members[select_on_validation(mean_val, crossings, floor)])
            if pick is None:
                rows.append([LABELS[model], f"no setting finite on all {len(reps)}", *[""] * 7])
                continue
            stats = run_statistics(arrays, pick)
            curves = arrays["hist_test_mse"][pick]
            rows.append(row(model, settings[pick], stats, steps, curves, n_train))
            summary[rule][model] = {
                "setting": settings[pick],
                "finite_settings": [int(finite.sum()), len(settings)],
                "on_edge": [k for k in bestof.on_edge(settings[pick], GRIDS) if k != "lam" or model in PENALISED],
                "exact": int((stats["D1"] < EXACT).sum()),
                "all": {k: bestof.statistics(v) for k, v in stats.items()},
                "by_mode": {m: {k: bestof.statistics(v[mode_of == m]) for k, v in stats.items()} for m in MODES},
            }
            tensors[f"{rule}/{model}/weights"] = arrays["w_final"][pick]
            tensors[f"{rule}/{model}/test_mse"] = curves
            tensors[f"{rule}/{model}/train_mse"] = arrays["hist_train_mse"][pick]
            tensors[f"{rule}/{model}/D1"] = arrays["hist_D1"][pick]
            for key, suffix, style in (("hist_train_mse", "train", "-"), ("hist_test_mse", "test", "--")):
                series.append((f"{SHORT[model]}: {suffix}", COLORS[model], style, steps, arrays[key][pick]))
            hists.append((SHORT[model], COLORS[model], arrays["w_final"][pick].ravel()))
        print(f"### {rule_label} (mean ± sd over {len(reps)} randomisations)")
        print("\n".join(bestof.markdown_table(header, rows)))
        print()
        bestof.write_table(args.out, f"table_{rule}", header, rows)
        bestof.draw_curves(
            args.out,
            f"training_test_{rule}",
            series,
            "SGD update",
            "Prediction MSE (mean over runs)",
            f"Training and test, {rule_label}",
            floor=floor,
            axis_bottom=PLOT["mse_axis_bottom"],
        )
        bestof.draw_weights(
            args.out, f"learned_weights_{rule}", bestof.pooled_histograms(hists), "Learned interaction", f"Learned weights, {rule_label}"
        )

    rows, summary["fixed"] = [], {}
    for model, lr, noise, lam in FIXED:
        settings, arrays, steps, _ = data[model]
        i = settings.index({"lr": lr, "noise": noise, "lam": lam})
        stats = run_statistics(arrays, i)
        rows.append(row(model, settings[i], stats, steps, arrays["hist_test_mse"][i], n_train))
        summary["fixed"][f"{model}_{lr:g}_{noise:g}_{lam:g}"] = {k: bestof.statistics(v) for k, v in stats.items()}
    print("### at the paper's selected settings, and the u = 0 ablation with and without noise")
    print("\n".join(bestof.markdown_table(header, rows)))
    bestof.write_table(args.out, "table_paper_settings", header, rows)
    bestof.write_bundle(args.out, summary, tensors)


if __name__ == "__main__":
    main()
