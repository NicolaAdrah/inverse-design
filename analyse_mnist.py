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
}
COLORS = {
    "parameterized": MODEL_COLORS["parameterized"],
    "parameterized_u0": CHARGE_COLOR,
    "regularized": MODEL_COLORS["regularized"],
    "vanilla": MODEL_COLORS["vanilla"],
}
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


def run_key(r):
    return (r["model"], float(r["lr"]), float(r["rho"]), float(r["lam"]))


def load(results, name, epochs, seeds):
    # (setting, seed) arrays, over the identical grid of every seed; refuses incomplete or mixed outputs.
    runs, index, arrays, cfg, hashes, epoch = None, None, {}, None, set(), None
    for s, seed in enumerate(seeds):
        paths = [
            p
            for p in sorted(results.glob(f"{name}_seed{seed}_E{epochs}*.json"))
            if re.fullmatch(rf"{name}_seed{seed}_E{epochs}(_shard\d+of\d+)?", p.stem)
        ]
        if not paths:
            raise SystemExit(f"no outputs for {name} seed {seed}, E{epochs}, in {results}")
        for path in paths:
            meta = json.loads(path.read_text())
            hashes.add(meta["code_hash"])
            if runs is None:
                cfg = meta["config"]
                runs = mnist_runs(cfg)
                index = {run_key(r): i for i, r in enumerate(runs)}
            tensors = load_file(path.with_suffix(".safetensors"))
            where = np.array([index[run_key(r)] for r in meta["runs"]])
            if "failed" in arrays and (arrays["failed"][where, s] >= 0).any():
                raise SystemExit(f"{path}: runs already loaded from another file")
            arrays["p"] = meta["p"]
            for key in (*SERIES, *EXTRA):
                arrays.setdefault(key, np.full((tensors[f"hist_{key}"].shape[0], len(runs), len(seeds)), np.nan))[
                    :, where, s
                ] = tensors[f"hist_{key}"]
            arrays.setdefault("hist", np.full((len(runs), len(seeds), tensors["final_weight_hist"].shape[1]), np.nan))[
                where, s
            ] = tensors["final_weight_hist"]
            arrays["edges"] = tensors["final_weight_hist_edges"]
            arrays.setdefault("failed", np.full((len(runs), len(seeds)), -1, dtype=np.int64))[where, s] = np.asarray(
                meta["failed"], dtype=np.int64
            )
            epoch = tensors["hist_epoch"][:, 0]
    if len(hashes) != 1:
        raise SystemExit(f"outputs from different code: {sorted(hashes)}")
    if (arrays["failed"] < 0).any():
        raise SystemExit(f"{int((arrays['failed'] < 0).sum())} (setting, seed) pairs are missing")
    return runs, cfg, arrays, epoch, hashes.pop()


def describe(run):
    text = f"η {run['lr']:g}, ρ {run['rho']:g}"
    return text + (f", λ {run['lam']:g}" if run["model"] == "regularized" else "")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", required=True, help="dataset, with _uniform for the uniform initialisation")
    parser.add_argument("--epochs", type=int, required=True)
    parser.add_argument("--results", type=Path, default=MNIST_RESULTS_DIR)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--seeds", default=",".join(str(s) for s in range(N_SEEDS)))
    args = parser.parse_args()

    out = args.out or RESULTS_DIR / args.name
    seeds = [int(t) for t in args.seeds.split(",")]
    runs, cfg, arrays, epoch, code = load(args.results, args.name, args.epochs, seeds)
    grids = {"lr": cfg["lrs"], "rho": cfg["label_noises"], "lam": cfg["lambdas"]}
    p = arrays["p"]
    print(f"{args.name}: code {code}; {len(runs)} settings x {len(seeds)} seeds; {int(epoch[-1])} epochs")
    summary, tensors, rows = (
        {"code_hash": code, "seeds": seeds, "epochs": int(epoch[-1])},
        {"epoch": epoch, "hist_edges": arrays["edges"]},
        [],
    )
    for rule, (tie, rule_label) in RULES.items():
        summary[rule], series, hists = {}, [], []
        for model in MODELS:
            members = [i for i, r in enumerate(runs) if r["model"] == model]
            finite = ~arrays["failed"][members].astype(bool).any(1)
            scores, ties = arrays[rule][-1, members].mean(1), arrays[tie][-1, members].mean(1)
            best = bestof.select(scores, finite, ties, larger_is_better=True)
            if best is None:
                rows.append([rule_label, LABELS[model], f"no setting finite on all {len(seeds)}"] + [""] * 6)
                continue
            i = members[best]
            run = runs[i]
            m = {k: arrays[k][-1, i] for k in (*SERIES, *EXTRA)}
            rows.append([
                rule_label,
                LABELS[model],
                describe(run),
                f"{int(finite.sum())}/{len(members)}",
                bestof.mean_sd(m["test_acc"], 4),
                bestof.mean_sd(m["test_acc_bin"], 4),
                f"{np.nanmean(m['test_acc']) - np.nanmean(m['test_acc_bin']):+.4f}",
                bestof.mean_sd(m["frac_near_0.1"]),
                ", ".join([k for k in bestof.on_edge(run, grids) if k != "lam" or run["model"] == "regularized"]) or "no",
            ])
            summary[rule][model] = {
                "setting": run,
                "finite_settings": [int(finite.sum()), len(members)],
                "on_edge": [k for k in bestof.on_edge(run, grids) if k != "lam" or run["model"] == "regularized"],
                "all": {k: bestof.statistics(v) for k, v in m.items()},
            }
            for key in ("test_ce", "test_ce_bin", "test_acc", "test_acc_bin"):
                tensors[f"{rule}/{model}/{key}"] = arrays[key][:, i]
            tensors[f"{rule}/{model}/hist"] = arrays["hist"][i]
            for key, suffix, style in (("test_ce", "test", "-"), ("test_ce_bin", "test at ±1", "--")):
                series.append((f"{SHORT[model]}: {suffix}", COLORS[model], style, epoch, arrays[key][:, i]))
            hists.append((SHORT[model], COLORS[model], arrays["hist"][i].mean(0) / p, arrays["edges"]))
        bestof.draw_curves(
            out,
            f"training_test_{rule}",
            series,
            "Epoch",
            "Test cross-entropy (mean over seeds)",
            f"{NAMES[args.name]}, {rule_label}",
        )
        bestof.draw_weights(out, f"learned_weights_{rule}", hists, "Learned weight", f"{NAMES[args.name]}: learned weights, {rule_label}")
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
    )
    for line in bestof.markdown_table(header, rows):
        print(line)
    bestof.write_table(out, "table", header, rows)
    bestof.write_bundle(out, summary, tensors)


if __name__ == "__main__":
    main()
