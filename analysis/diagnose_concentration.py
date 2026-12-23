# How concentrated around |w| = 1 are the learned weights, and how wide a neighbourhood of +-1 can be rounded to +-1
# without losing accuracy? Reads the final weights that run_cnn.py or run_mnist.py store (<tag>_weights.safetensors)
# for the setting analyse_cnn.py / analyse_mnist.py selected for each model (summary.json), then for every neighbourhood half-width delta:
#   frac(delta)  fraction of weights with | |w| - 1 | < delta
#   acc(delta)   validation / test accuracy once exactly those weights are replaced by sign(w); the others stay as learned
# delta = 0 is the continuous network, delta = inf the fully binarised one. The chosen width delta* of a model is the
# largest sweep delta (0.01 .. 0.9) whose rounding costs at most --tol of mean validation accuracy (test data are not
# used to choose it); the table then reports frac(delta*) and the test accuracy at delta*.
#   python diagnose_concentration.py --raw results_cnn_gpu_cifar10_wide_123/raw \
#       --summary results_cnn_gpu_cifar10_wide_123/summary --name cifar10_wide --epochs 100 --data-root data
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.ticker import LogLocator
from safetensors import safe_open

import bestof
import make_figures as mf
from analyse_mnist import COLORS
from analyse_mnist import HIDDEN_IN_FIGURES
from analyse_mnist import LABELS
from analyse_mnist import output_paths
from cnn_common import fixed_scales as cnn_scales
from cnn_common import forward as cnn_forward
from cnn_common import load_cnn_data
from mnist_common import forward as mlp_forward
from mnist_common import load_dataset
from nn_common import fixed_scales as mlp_scales
REPORT_DELTAS = (0.01, 0.05, 0.1)  # the fixed widths reported in the table next to delta*
# The widths of the sweep table (concentration_sweep.*): 0.01 .. 0.1 by 0.01, then 0.15 .. 0.9 by 0.05.
SWEEP_DELTAS = tuple(np.round(np.concatenate([np.arange(1, 11) / 100, np.arange(3, 19) / 20]), 6))
# 0 (continuous), 1e-4 .. 1 on a log grid with the report and sweep widths added, then the full binarisation.
DELTAS = np.concatenate(
    [[0.0], np.unique(np.concatenate([np.logspace(-4, 0, 33), REPORT_DELTAS, SWEEP_DELTAS]).round(12)), [np.inf]]
)
SWEEP_IDX = [int(np.flatnonzero(DELTAS == d)[0]) for d in SWEEP_DELTAS]


def run_key(r):
    return (r["model"], float(r["lr"]), float(r["rho"]), float(r["lam"]))


def find_run(raw, name, epochs, seed, setting):
    # (weights file, row) holding the run `setting` of this seed, across the shards of the seed and the raw folder(s).
    want = run_key(setting)
    for path in output_paths(raw, name, epochs, seed):
        meta = json.loads(path.read_text())
        for row, r in enumerate(meta["runs"]):
            if run_key(r) == want:
                weights = path.with_name(f"{path.stem}_weights.safetensors")
                if not weights.exists():
                    raise SystemExit(f"{weights} missing: train with weight saving on (the run_cnn.py / run_mnist.py default)")
                return meta, weights, row
    raise SystemExit(f"{name} seed {seed}: no run {want} in {raw}")


def load_weights(path, row, layers):
    with safe_open(path, framework="pt", device="cpu") as f:
        return {k: f.get_slice(k)[row : row + 1].float() for k in layers}


def network(meta, cfg):
    # (val and test sets, net(Ws, X) -> logits (R, B, classes)) of the network that wrote `meta`: the CNN of
    # run_cnn.py or the MLP of run_mnist.py (meta["network"] == "mlp"). Same validation split as in training.
    shapes = {k: tuple(v) for k, v in meta["layer_shapes"].items()}
    if meta.get("network") == "mlp":
        X_tr, y_tr, X_te, y_te = load_dataset(cfg)
        split = np.random.default_rng(np.random.SeedSequence([cfg["master_seed"], 0xDA7A])).permutation(len(X_tr))
        val_idx = split[: cfg["n_val"]]
        c = mlp_scales(X_tr.shape[1], cfg["hidden"])

        def net(Ws, X):
            return mlp_forward(Ws["W1"], Ws["W2"], Ws["W3"], X, c)
    else:
        X_tr, y_tr, X_te, y_te, val_idx, _ = load_cnn_data(cfg)
        c = cnn_scales(shapes)

        def net(Ws, X):
            return cnn_forward(Ws, X, c, cfg)
    f32 = torch.float32  # as in training; the loaders return float64 inputs
    sets = {
        "val": (torch.as_tensor(X_tr[val_idx], dtype=f32), torch.as_tensor(y_tr[val_idx])),
        "test": (torch.as_tensor(X_te, dtype=f32), torch.as_tensor(y_te)),
    }
    return sets, shapes, net


def accuracies(W, deltas, sets, net, device, chunk):
    # Accuracy of every rounded network at once: the R = len(deltas) variants run as one batched network.
    W = {k: v.to(device) for k, v in W.items()}
    Ws = {}
    for k, v in W.items():
        dist = (v.abs() - 1).abs()
        sign = torch.where(v >= 0, 1.0, -1.0).to(v.dtype)  # nn_common.binarize: 0 goes to +1; common.py makes
        # float64 the default dtype, so without .to the rounded kernels would be float64 against float32 images
        d = torch.as_tensor(deltas, device=device, dtype=v.dtype).view(-1, *[1] * (v.dim() - 1))
        Ws[k] = torch.where(dist < d, sign, v)  # (R, *shape); delta = inf rounds every weight
    out = {}
    with torch.no_grad():
        for name, (X, y) in sets.items():
            correct = torch.zeros(len(deltas), device=device)
            for i in range(0, len(X), chunk):
                xb = X[i : i + chunk].to(device)
                correct += (net(Ws, xb).argmax(-1) == y[i : i + chunk].to(device)[None]).sum(1)
            out[name] = (correct.double() / len(X)).cpu().numpy()
    return out


def fractions(W, deltas):
    # frac(delta) over all weights and per layer, from the sorted distances | |w| - 1 |.
    out = {}
    dists = {k: np.sort((v.abs() - 1).abs().flatten().double().numpy()) for k, v in W.items()}
    for k, d in {"all": np.sort(np.concatenate(list(dists.values()))), **dists}.items():
        out[k] = np.searchsorted(d, deltas, side="left") / len(d)  # strict: dist < delta
    return out


def mean_sd(x, scale=100.0, digits=2):
    x = scale * np.asarray(x, dtype=float)
    return f"{x.mean():.{digits}f} ± {x.std(ddof=1):.{digits}f}" if len(x) > 1 else f"{x.mean():.{digits}f}"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw", type=Path, nargs="+", required=True, help="run_cnn.py / run_mnist.py output folder(s), with the _weights files")
    parser.add_argument("--summary", type=Path, required=True, help="analyse_*.py folder (summary.json); outputs go here")
    parser.add_argument("--name", required=True)
    parser.add_argument("--epochs", type=int, required=True)
    parser.add_argument("--seeds", default="0,1,2,3,4")
    parser.add_argument("--rule", default="val_acc", help="selection rule of summary.json")
    parser.add_argument("--tol", type=float, default=0.02, help="validation accuracy the rounding may cost (0.02 = 2 pt)")
    parser.add_argument("--data-root", default=None)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--chunk", type=int, default=None, help="evaluation batch (default: the run's eval_chunk / 2)")
    args = parser.parse_args()

    seeds = [int(t) for t in args.seeds.split(",")]
    selected = json.loads((args.summary / "summary.json").read_text())[args.rule]
    torch.backends.cudnn.benchmark = args.device == "cuda"
    sets, cfg, results = None, None, {}
    for model, entry in selected.items():
        per_seed = []
        for seed in seeds:
            meta, path, row = find_run(args.raw, args.name, args.epochs, seed, entry["setting"])
            if sets is None:
                cfg = dict(meta["config"], data_root=args.data_root or "data")
                sets, shapes, net = network(meta, cfg)
                chunk = args.chunk or max(1, cfg["eval_chunk"] // 2)
            W = load_weights(path, row, list(shapes))
            if not all(torch.isfinite(v).all() for v in W.values()):
                raise SystemExit(f"{path} row {row}: the selected run failed on seed {seed}")
            acc = accuracies(W, DELTAS, sets, net, args.device, chunk)
            per_seed.append({"frac": fractions(W, DELTAS), **acc})
            print(f"{model} seed {seed}: test acc {acc['test'][0]:.4f} (continuous), {acc['test'][-1]:.4f} (±1)", flush=True)
        frac = np.stack([s["frac"]["all"] for s in per_seed])
        val, test = np.stack([s["val"] for s in per_seed]), np.stack([s["test"] for s in per_seed])
        # delta* only from the sweep widths (<= 0.9): near delta = 1 the band 1 +- delta takes in every 0 < |w| < 2,
        # so it would no longer measure closeness to +-1. delta = 0 (nothing rounded) if no sweep width qualifies.
        ok = [j for j in SWEEP_IDX if val[:, j].mean() >= val[:, 0].mean() - args.tol]
        star = max(ok, default=0)
        results[model] = {
            "setting": entry["setting"],
            "delta_star": float(DELTAS[star]),
            "frac": frac,
            "frac_layers": {k: np.stack([s["frac"][k] for s in per_seed]) for k in shapes},
            "val": val,
            "test": test,
            "star": star,
        }

    # --- table: own delta*, plus the fixed widths of the earlier tables ---
    fixed = [int(np.argmin(np.abs(DELTAS - d))) for d in REPORT_DELTAS]
    header = [
        "model", "η, ρ, λ", "test acc (%)", "δ*", "|w| ∈ 1 ± δ* (%)", "test acc, rounded at δ* (%)",
        *[f"|w| ∈ 1 ± {DELTAS[i]:.3g} (%)" for i in fixed], "test acc at ±1 (%)",
    ]  # fmt: skip
    rows = []
    for model, r in results.items():
        s, i = r["setting"], r["star"]
        rows.append([
            LABELS.get(model, model),
            f"{s['lr']:g}, {s['rho']:g}" + (f", {s['lam']:g}" if model == "regularized" else ", –"),
            mean_sd(r["test"][:, 0]),
            "0" if r["delta_star"] == 0 else ("∞" if np.isinf(r["delta_star"]) else f"{r['delta_star']:.3g}"),
            mean_sd(r["frac"][:, i]),
            mean_sd(r["test"][:, i]),
            *[mean_sd(r["frac"][:, j]) for j in fixed],
            mean_sd(r["test"][:, -1]),
        ])
    md = bestof.markdown_table(header, rows)
    md.append("")
    md.append(f"δ*: the widest neighbourhood of ±1, δ ∈ {{0.01, …, 0.9}}, whose rounding to ±1 costs at most {100 * args.tol:g} pt of mean "
              f"validation accuracy (selection: {args.rule}); mean ± sd over seeds {seeds}.")
    print("\n".join(md))
    (args.summary / "concentration.md").write_text("\n".join(md) + "\n")
    bestof.write_table(args.summary, "concentration", header, rows)
    with (args.summary / "concentration_curves.csv").open("w") as f:
        f.write("model,seed,delta,frac,val_acc,test_acc," + ",".join(f"frac_{k}" for k in shapes) + "\n")
        for model, r in results.items():
            for s, seed in enumerate(seeds):
                for j, d in enumerate(DELTAS):
                    layer = ",".join(f"{r['frac_layers'][k][s, j]:.6g}" for k in shapes)
                    f.write(f"{model},{seed},{d:.6g},{r['frac'][s, j]:.6g},{r['val'][s, j]:.6g},{r['test'][s, j]:.6g},{layer}\n")
    (args.summary / "concentration.json").write_text(json.dumps({
        "rule": args.rule, "tol": args.tol, "seeds": seeds, "deltas": [float(d) for d in DELTAS],
        "models": {
            m: {
                "setting": r["setting"], "delta_star": r["delta_star"],
                **{k: r[k].tolist() for k in ("frac", "val", "test")},
                "frac_layers": {k: v.tolist() for k, v in r["frac_layers"].items()},
            }
            for m, r in results.items()
        },
    }, indent=1).replace("Infinity", '"inf"'))  # fmt: skip

    # --- figures ---
    finite = np.isfinite(DELTAS) & (DELTAS > 0)
    fig, ax = plt.subplots(figsize=(7, 7), layout="constrained")
    shown = {m: r for m, r in results.items() if m not in HIDDEN_IN_FIGURES}  # all models stay in the tables
    for model, r in shown.items():
        color, m, sd = COLORS.get(model, "k"), r["frac"].mean(0), r["frac"].std(0, ddof=1)
        ax.plot(DELTAS[finite], m[finite], color=color, label=LABELS.get(model, model))
        ax.fill_between(DELTAS[finite], (m - sd)[finite], (m + sd)[finite], color=color, alpha=0.15, linewidth=0)
        if np.isfinite(r["delta_star"]) and r["delta_star"] > 0:
            ax.axvline(r["delta_star"], color=color, ls="--", lw=1.5)
    ax.set(xscale="log", xlabel=r"Half-width $\delta$", ylabel=r"Fraction of weights with $||w|-1|<\delta$", ylim=(0, 1))
    mf.style_axes(ax)
    ax.xaxis.set_major_locator(LogLocator(numticks=6))  # style_axes sets a linear locator
    ax.legend(loc="upper left")
    bestof.export(fig, args.summary, "concentration_cdf")

    fig, ax = plt.subplots(figsize=(7, 7), layout="constrained")
    for model, r in shown.items():
        color = COLORS.get(model, "k")
        x, y = r["frac"].mean(0), r["test"].mean(0)
        ax.plot(x, y, "o-", color=color, ms=4, label=LABELS.get(model, model))
        ax.plot(x[r["star"]], y[r["star"]], "*", color=color, ms=16)
        ax.axhline(y[0], color=color, ls=":", lw=1)
    ax.set(xlabel="Fraction of weights rounded to ±1 (nearest to ±1 first)", ylabel="Test accuracy", xlim=(0, 1))
    mf.style_axes(ax)
    ax.legend(loc="lower left")
    bestof.export(fig, args.summary, "concentration_rounding")
    write_sweep(args, results, seeds)
    out = args.summary
    print(f"\nwritten in {out}: concentration.md, concentration.csv, concentration.json, concentration_sweep.md, "
          "concentration_sweep.csv, concentration_curves.csv, figures/concentration_cdf.*, figures/concentration_rounding.*")


def write_sweep(args, results, seeds):
    # One row per sweep width delta: per model, frac(delta) and the accuracy change of rounding 1 +- delta to +-1
    # (rounded - continuous, mean over seeds, in pt). "ok" marks the widths within --tol on validation accuracy;
    # the column is enough to read off delta* for any other tolerance.
    header = ["model", "δ", "|w| ∈ 1 ± δ (%)", "Δ val acc (pt)", "test acc (%)", "Δ test acc (pt)", "ok"]
    rows = []
    for model, r in results.items():
        for d, j in zip(SWEEP_DELTAS, SWEEP_IDX, strict=True):
            dval = r["val"][:, j] - r["val"][:, 0]
            dtest = r["test"][:, j] - r["test"][:, 0]
            rows.append([LABELS.get(model, model), f"{d:g}", mean_sd(r["frac"][:, j]), mean_sd(dval),
                         mean_sd(r["test"][:, j]), mean_sd(dtest), "✓" if dval.mean() >= -args.tol else ""])  # fmt: skip
    md = bestof.markdown_table(header, rows)
    md.append("")
    md.append(f"Rounding the weights with | |w| - 1 | < δ to sign(w), the others as learned; Δ: rounded minus continuous "
              f"accuracy; ok: mean Δ val acc ≥ -{100 * args.tol:g} pt (the δ* rule). Mean ± sd over seeds {seeds}.")
    (args.summary / "concentration_sweep.md").write_text("\n".join(md) + "\n")
    bestof.write_table(args.summary, "concentration_sweep", header, rows)
    print("\n" + "\n".join(md))


if __name__ == "__main__":
    main()
