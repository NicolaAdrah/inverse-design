import argparse
import json
import re
from pathlib import Path

import numpy as np
from matplotlib import colormaps
from safetensors.numpy import load_file

import bestof
from config import CHARGE_COLOR
from config import MODEL_COLORS
from config import PLOT
from config import RESULTS_DIR
from mnist_config import MNIST_RESULTS_DIR
from mnist_config import mnist_runs
from mnist_config import MODELS
from mnist_config import N_SEEDS

LABELS = {
    "parameterized": "Parametrized",
    "parameterized_u0": "Parametrized, u = 0",
    "regularized": "Regularized",
    "vanilla": "Vanilla",
}
SHORT = {"parameterized": "Param.", "parameterized_u0": "Param., u = 0", "regularized": "Regularized", "vanilla": "Vanilla"}
NAMES = {
    "mnist": "MNIST",
    "mnist_uniform": "MNIST, uniform init",
    "fashionmnist": "FashionMNIST",
    "cifar10": "CIFAR-10",
    "cifar10gray": "CIFAR-10, greyscale",
    "cifar10_wide": "CIFAR-10, wide",
    "cifar10_wider": "CIFAR-10, wider",
    "cifar10_widest": "CIFAR-10, widest",
}
COLORS = {
    "parameterized": MODEL_COLORS["parameterized"],
    "parameterized_u0": CHARGE_COLOR,
    "regularized": MODEL_COLORS["regularized"],
    "vanilla": MODEL_COLORS["vanilla"],
}
# Models kept in the tables and summary.json but left out of every figure; empty the set to plot them again.
HIDDEN_IN_FIGURES = {"parameterized_u0"}
RULES = {
    "val_acc": ("val_ce", "tuned on validation accuracy"),
    "val_acc_bin": ("val_ce_bin", "tuned on validation accuracy at ±1"),
}
SERIES = (
    "val_acc",
    "val_acc_bin",
    "val_ce",
    "val_ce_bin",
    "test_acc",
    "test_acc_bin",
    "test_ce",
    "test_ce_bin",
    "train_acc",
)
EXTRA = ("bin_dist_mean", "frac_pos", "frac_near_0.01", "frac_near_0.1", "charge_rms", "mean_abs_u")
# Charge chi = common.charge(u, v) of the parametrized models (arXiv:2601.06597): RMS ||chi||_2 / sqrt(p) and second
# moment M_{2,w} = <chi^2> = RMS^2 (Fig. 2d, e). Newer CNN outputs also store charge_m2, the RMS of each layer
# (charge_rms_<layer>) and the charge every few SGD steps (step_*); older outputs have charge_rms once per epoch only.


def charge_keys(arrays):
    # Per-epoch charge series beyond charge_rms: charge_m2 and charge_rms_<layer>, in layer order.
    return sorted(k for k in arrays if k.startswith("charge_") and k != "charge_rms" and not k.startswith("step_"))


def run_key(r):
    return (r["model"], float(r["lr"]), float(r["rho"]), float(r["lam"]))


def output_paths(results, name, epochs, seed):
    # Output files of one seed, over one or more raw folders (e.g. two jobs that trained different learning rates).
    dirs = [results] if isinstance(results, Path) else list(results)
    return [
        p
        for d in dirs
        for p in sorted(d.glob(f"{name}_seed{seed}_E{epochs}*.json"))
        if re.fullmatch(rf"{name}_seed{seed}_E{epochs}(_shard\d+of\d+)?(_N\d+)?", p.stem)  # _N: smoke tests
    ]


def merged_config(metas):
    # One config for outputs that differ only in their learning-rate grid: the union of the grids, sorted.
    cfg = dict(metas[0]["config"])
    for meta in metas[1:]:
        other = meta["config"]
        diff = sorted(k for k in set(cfg) | set(other) if k != "lrs" and cfg.get(k) != other.get(k))
        if diff:
            raise SystemExit(f"outputs to merge differ in more than the learning rates: {diff}")
    cfg["lrs"] = sorted({float(lr) for meta in metas for lr in meta["config"]["lrs"]})
    return cfg


def load(results, name, epochs, seeds, runs_fn=mnist_runs, allow_mixed_code=False):
    # (setting, seed) arrays, over the identical grid of every seed; refuses incomplete or mixed outputs.
    # results: one raw folder, or several whose learning-rate grids are merged (merged_config).
    arrays, hashes, epoch = {}, set(), None
    n_files, found = 0, {}  # optional series are kept only if every file has them
    files = {seed: output_paths(results, name, epochs, seed) for seed in seeds}
    for seed, paths in files.items():
        if not paths:
            raise SystemExit(f"no outputs for {name} seed {seed}, E{epochs}, in {results}")
    metas = {p: json.loads(p.read_text()) for paths in files.values() for p in paths}
    cfg = merged_config(list(metas.values()))
    runs = runs_fn(cfg)
    index = {run_key(r): i for i, r in enumerate(runs)}
    for s, seed in enumerate(seeds):
        for path in files[seed]:
            meta = metas[path]
            hashes.add(meta["code_hash"])
            tensors = load_file(path.with_suffix(".safetensors"))
            where = np.array([index[run_key(r)] for r in meta["runs"]])
            if "failed" in arrays and (arrays["failed"][where, s] >= 0).any():
                raise SystemExit(f"{path}: runs already loaded from another file")
            arrays["p"] = meta["p"]
            arrays["steps"] = meta.get("steps")
            n_files += 1
            optional = sorted(
                {k[len("hist_"):] for k in tensors if k.startswith("hist_charge_") and k != "hist_charge_rms"}
                | {k for k in tensors if k.startswith("step_")}
                | ({"train_ce"} if "hist_train_ce" in tensors else set())  # for the train / test figure
            )
            for key in optional:
                found[key] = found.get(key, 0) + 1
            for key in (*SERIES, *EXTRA, *optional):
                value = tensors[key if key.startswith("step_") else f"hist_{key}"]
                arrays.setdefault(key, np.full((value.shape[0], len(runs), len(seeds)), np.nan))[:, where, s] = value
            arrays.setdefault("hist", np.full((len(runs), len(seeds), tensors["final_weight_hist"].shape[1]), np.nan))[
                where, s
            ] = tensors["final_weight_hist"]
            arrays["edges"] = tensors["final_weight_hist_edges"]
            arrays.setdefault("failed", np.full((len(runs), len(seeds)), -1, dtype=np.int64))[where, s] = np.asarray(
                meta["failed"], dtype=np.int64
            )
            epoch = tensors["hist_epoch"][:, 0]
    for key, count in found.items():
        if count < n_files:
            del arrays[key]
    if "charge_m2" not in arrays:  # older outputs: M_{2,w} = <chi^2> is the square of the stored charge RMS
        arrays["charge_m2"] = arrays["charge_rms"] ** 2
    if len(hashes) != 1 and not allow_mixed_code:
        raise SystemExit(f"outputs from different code: {sorted(hashes)} (--allow-mixed-code to merge them anyway)")
    if (arrays["failed"] < 0).any():
        raise SystemExit(f"{int((arrays['failed'] < 0).sum())} (setting, seed) pairs are missing")
    return runs, cfg, arrays, epoch, "+".join(sorted(hashes))


def describe(run):
    text = f"η {run['lr']:g}, ρ {run['rho']:g}"
    return text + (f", λ {run['lam']:g}" if run["model"] == "regularized" else "")


def display_name(name):
    # NAMES entry of a run name, with a learning-rate schedule suffix (run_cnn.py --schedule) if there is one.
    base, _, schedule = name.rpartition("_")
    if name not in NAMES and schedule == "cosine" and base in NAMES:
        return f"{NAMES[base]}, cosine schedule"
    return NAMES.get(name, name)


def main(models=MODELS, runs_fn=mnist_runs, default_results=MNIST_RESULTS_DIR, network="", rules=("val_acc",)):
    # network: a title prefix, e.g. "CNN" when analyse_cnn.py reuses this for the CNN experiment.
    # rules: the selection rules (keys of RULES) to apply. Default: the continuous validation accuracy only (no
    # selection at +-1); pass rules=tuple(RULES) to also select on the validation accuracy at +-1.
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", required=True, help="dataset, with _uniform for the uniform initialisation")
    parser.add_argument("--epochs", type=int, required=True)
    parser.add_argument("--results", type=Path, nargs="+", default=[default_results], help="raw folder(s) to merge")
    parser.add_argument("--allow-mixed-code", action="store_true", help="merge outputs of different code hashes")
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--seeds", default=",".join(str(s) for s in range(N_SEEDS)))
    args = parser.parse_args()

    out = args.out or RESULTS_DIR / args.name
    seeds = [int(t) for t in args.seeds.split(",")]
    runs, cfg, arrays, epoch, code = load(args.results, args.name, args.epochs, seeds, runs_fn, args.allow_mixed_code)
    title = f"{network} on {display_name(args.name)}" if network else display_name(args.name)
    grids = {"lr": cfg["lrs"], "rho": cfg["label_noises"], "lam": cfg["lambdas"]}

    def edges_of(run):
        # Grid edges hit by a selected setting, over the learning rates this model was trained with (cfg["max_lr"]).
        max_lr = (cfg.get("max_lr") or {}).get(run["model"], float("inf"))
        model_grids = dict(grids, lr=[lr for lr in grids["lr"] if lr <= max_lr])
        return [k for k in bestof.on_edge(run, model_grids) if k != "lam" or run["model"] == "regularized"]
    p = arrays["p"]
    print(f"{args.name}: code {code}; {len(runs)} settings x {len(seeds)} seeds; {int(epoch[-1])} epochs")
    per_epoch = arrays["steps"] / epoch[-1] if arrays.get("steps") else None
    charge_x = "SGD update" if per_epoch or "step_step" in arrays else "Epoch"

    def charge_curve(key, i):
        # (x, curves (T, seeds)) of a charge series of setting i: every few SGD steps when stored, else once per epoch.
        if f"step_{key}" in arrays:
            return arrays["step_step"][:, i, 0], arrays[f"step_{key}"][:, i]
        return (epoch * per_epoch if per_epoch else epoch), arrays[key][:, i]

    summary, tensors, rows = (
        {"code_hash": code, "seeds": seeds, "epochs": int(epoch[-1])},
        {"epoch": epoch, "hist_edges": arrays["edges"]},
        [],
    )
    for rule in rules:
        tie, rule_label = RULES[rule]
        summary[rule], series, hists, train_test = {}, [], [], []
        charge_series, layer_series = {"charge_rms": [], "charge_m2": []}, []
        for model in models:
            members = [i for i, r in enumerate(runs) if r["model"] == model]
            finite = ~arrays["failed"][members].astype(bool).any(1)
            scores, ties = arrays[rule][-1, members].mean(1), arrays[tie][-1, members].mean(1)
            best = bestof.select(scores, finite, ties, larger_is_better=True)
            if best is None:
                rows.append([rule_label, LABELS[model], f"no setting finite on all {len(seeds)}"] + [""] * 8)
                continue
            i = members[best]
            run = runs[i]
            m = {k: arrays[k][-1, i] for k in (*SERIES, *EXTRA, *charge_keys(arrays))}
            latent = bool(np.isfinite(arrays["charge_rms"][:, i]).any())  # only the parametrized models carry a charge
            rows.append([
                rule_label,
                LABELS[model],
                describe(run),
                f"{int(finite.sum())}/{len(members)}",
                bestof.mean_sd(m["test_acc"], 4),
                bestof.mean_sd(m["test_acc_bin"], 4),
                f"{np.nanmean(m['test_acc']) - np.nanmean(m['test_acc_bin']):+.4f}",
                bestof.mean_sd(m["frac_near_0.1"]),
                ", ".join(edges_of(run)) or "no",
                bestof.mean_sd(m["charge_rms"]) if latent else "–",
                bestof.mean_sd(m["charge_m2"]) if latent else "–",
            ])
            summary[rule][model] = {
                "setting": run,
                "finite_settings": [int(finite.sum()), len(members)],
                "on_edge": edges_of(run),
                "all": {k: bestof.statistics(v) for k, v in m.items()},
            }
            for key in ("test_ce", "test_ce_bin", "test_acc", "test_acc_bin"):
                tensors[f"{rule}/{model}/{key}"] = arrays[key][:, i]
            tensors[f"{rule}/{model}/hist"] = arrays["hist"][i]
            if model in HIDDEN_IN_FIGURES:
                continue  # in the table above, not in the figures below
            series.append((SHORT[model], COLORS[model], "-", epoch, arrays["test_ce"][:, i]))  # test only, not at ±1
            if "train_ce" in arrays:
                curves = {k: arrays[k][:, i] for k in ("train_ce", "test_ce", "train_acc", "test_acc")}
                train_test.append((SHORT[model], COLORS[model], epoch, curves))
                tensors[f"{rule}/{model}/train_ce"], tensors[f"{rule}/{model}/train_acc"] = curves["train_ce"], curves["train_acc"]
            hists.append((SHORT[model], COLORS[model], arrays["hist"][i].mean(0) / p, arrays["edges"]))
            if latent:
                for key, bucket in charge_series.items():
                    x, curves = charge_curve(key, i)
                    bucket.append((SHORT[model], COLORS[model], "-", x, curves))
                    tensors[f"{rule}/{model}/{key}"], tensors[f"{rule}/{model}/{key}_x"] = curves, x
                layers = [k for k in charge_keys(arrays) if k.startswith("charge_rms_")]
                if model == "parameterized" and layers:
                    shades = colormaps["viridis"](np.linspace(0.0, 0.85, len(layers)))
                    for key, color in zip(layers, shades, strict=True):
                        x, curves = charge_curve(key, i)
                        layer_series.append((key[len("charge_rms_"):], color, "-", x, curves))
                        tensors[f"{rule}/{model}/{key}"] = curves
        bestof.draw_curves(
            out,
            f"training_test_{rule}",
            series,
            "Epoch",
            "Test cross-entropy (mean over seeds)",
            f"{title}, {rule_label}",
        )
        if train_test:  # train (dashed) and test (solid) cross-entropy and accuracy of the selected settings
            bestof.draw_train_test(out, f"train_test_{rule}", train_test, "Epoch")
        bestof.draw_weights(out, f"learned_weights_{rule}", hists, "Learned weight", f"{title}: learned weights, {rule_label}")
        # Paper Fig. 2d, e: charge RMS and M_{2,w} of the selected parametrized setting, mean and sd over seeds.
        if charge_series["charge_rms"]:
            bestof.draw_curves(
                out,
                f"charge_rms_{rule}",
                charge_series["charge_rms"],
                charge_x,
                r"Charge RMS $\|\chi\|_2/\sqrt{p}$",
                f"{title}: charge, {rule_label}",
                floor=PLOT["charge_floor"],
            )
            bestof.draw_curves(
                out,
                f"charge_m2_{rule}",
                charge_series["charge_m2"],
                charge_x,
                r"$M_{2,w}=\langle\chi^2\rangle$",
                f"{title}: charge second moment, {rule_label}",
                floor=PLOT["m2_floor"],
            )
        if layer_series:
            bestof.draw_curves(
                out,
                f"charge_rms_layers_{rule}",
                layer_series,
                charge_x,
                "Charge RMS per layer",
                f"{title}: charge per layer (Param.), {rule_label}",
                floor=PLOT["charge_floor"],
            )
    header = (
        "selection",
        "student",
        "selected",
        "finite settings",
        "test acc",
        "test acc at ±1",
        "cost of ±1",
        "within 0.1 of ±1",
        "on grid edge",
        "charge RMS",
        "M2,w",
    )
    for line in bestof.markdown_table(header, rows):
        print(line)
    bestof.write_table(out, "table", header, rows)
    bestof.write_bundle(out, summary, tensors)


if __name__ == "__main__":
    main()
