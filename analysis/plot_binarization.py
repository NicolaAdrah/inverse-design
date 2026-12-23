# One figure for the binarization message of a CNN run, from the files its analysis already wrote (no GPU, no torch):
#   (a) histogram of the learned weights near +-1 (bin width 0.01, mean over seeds),
#   (b) fraction of weights within delta of +-1, against delta,
#   (c) test accuracy after rounding the weights nearest to +-1, against the fraction rounded (star: delta*).
# Usage:
#   python plot_binarization.py results_cnn_gpu_cifar10_wide_B50_2085424/summary
#   python plot_binarization.py results_cnn_gpu_cifar10_wide_B50_2085424/summary \
#       --u0 results_cnn_gpu_cifar10_wide_B50_u0_2125667/summary     # adds the one-parameter map (ablation)
import argparse
import csv
import json
import struct
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from config import CHARGE_COLOR, MODEL_COLORS

MODELS = ("parameterized", "regularized", "vanilla")
LABELS = {"parameterized": r"Param. $h(u,v)$", "regularized": "Regularized", "vanilla": "Vanilla", "u0": r"Param. $u\equiv0$"}
COLORS = {**{m: MODEL_COLORS[m] for m in MODELS}, "u0": CHARGE_COLOR}
STYLES = {"parameterized": "-", "regularized": "--", "vanilla": "-.", "u0": ":"}


def load_safetensors(path):
    # Minimal reader (8-byte header length, JSON header, raw little-endian data), so no extra package is needed.
    raw = Path(path).read_bytes()
    n = struct.unpack("<Q", raw[:8])[0]
    out = {}
    for key, v in json.loads(raw[8 : 8 + n]).items():
        if key != "__metadata__":
            start, end = v["data_offsets"]
            dtype = {"F64": np.float64, "F32": np.float32, "I64": np.int64}[v["dtype"]]
            out[key] = np.frombuffer(raw[8 + n + start : 8 + n + end], dtype=dtype).reshape(v["shape"])
    return out


def read_run(summary):
    # model -> (histogram fractions per bin, edges, {delta: rows over seeds}, delta*) for the selected settings.
    best = load_safetensors(summary / "best_of.safetensors")
    curves = {}
    with (summary / "concentration_curves.csv").open() as f:
        for r in csv.DictReader(f):
            curves.setdefault(r["model"], []).append(r)
    stars = {}
    with (summary / "concentration.csv").open() as f:
        for r in csv.DictReader(f):
            stars[r["model"].lower().replace("parametrized", "parameterized")] = float(r["δ*"])
    out = {}
    for m in MODELS:
        h = best[f"val_acc/{m}/hist"]
        out[m] = (h.mean(0) / h[0].sum(), best["hist_edges"], curves[m], stars[m])
    return out


def mean_curve(rows, key, lo=0.0):
    # Mean over seeds at every delta of the sweep (all seeds share the same grid), delta > lo (or >= 0 if lo < 0), no inf.
    deltas = sorted({float(r["delta"]) for r in rows if lo < float(r["delta"]) < np.inf})
    vals = np.array([[float(r[key]) for r in rows if float(r["delta"]) == d] for d in deltas])
    return np.array(deltas), vals.mean(1), vals.std(1, ddof=1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("summary", type=Path)
    parser.add_argument("--u0", type=Path, default=None, help="summary folder of the u = 0 run (one-parameter map)")
    parser.add_argument("--out", type=Path, default=None, help="default: <summary>/figures/binarization")
    args = parser.parse_args()

    run = read_run(args.summary)
    series = [(m, *run[m]) for m in MODELS]
    if args.u0 is not None:
        series.insert(1, ("u0", *read_run(args.u0)["parameterized"]))

    plt.rcParams.update({"font.size": 9, "axes.labelsize": 9, "legend.fontsize": 8})
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.4), layout="constrained")
    ax_h, ax_c, ax_r = axes
    for key, frac, edges, rows, star in series:
        style = dict(color=COLORS[key], ls=STYLES[key], lw=1.4, label=LABELS[key])
        # (a) the first and last bins hold everything beyond +-4: drop them, and show |w| <= 1.5 only.
        keep = (edges[:-1] >= -1.5) & (edges[1:] <= 1.5)
        idx = np.flatnonzero(keep)
        ax_h.stairs(frac[idx], edges[idx[0] : idx[-1] + 2], **style)
        # (b) fraction within delta of +-1.
        d, f, s = mean_curve(rows, "frac")
        ax_c.plot(d, f, **style)
        ax_c.fill_between(d, f - s, f + s, color=COLORS[key], alpha=0.15, lw=0)
        # (c) test accuracy against the fraction rounded; star at delta*.
        _, f, _ = mean_curve(rows, "frac", lo=-1)  # from delta = 0: the unrounded network
        d, acc, acc_sd = mean_curve(rows, "test_acc", lo=-1)
        ax_r.plot(f, acc, **style)
        ax_r.fill_between(f, acc - acc_sd, acc + acc_sd, color=COLORS[key], alpha=0.15, lw=0)
        i = int(np.argmin(np.abs(d - star)))
        ax_r.plot(f[i], acc[i], marker="*", ms=9, color=COLORS[key], ls="none")

    for x in (-1, 1):
        ax_h.axvline(x, color="0.5", ls=":", lw=0.6, zorder=0)
    ax_h.set(xlabel="Learned weight $w$", ylabel="Fraction of weights per bin", xlim=(-1.5, 1.5), ylim=(0, None))
    ax_c.set(xscale="log", xlabel=r"Half-width $\delta$", ylabel=r"Fraction with $\left||w|-1\right|<\delta$",
             ylim=(0, 1), xlim=(1e-4, 1))
    ax_r.set(xlabel=r"Fraction of weights set to $\pm1$", ylabel="Test accuracy", xlim=(0, 1), ylim=(0.55, None))
    for ax, tag in zip(axes, "abc", strict=True):
        ax.grid(alpha=0.25, lw=0.5)
        ax.set_title(f"({tag})", loc="left", fontsize=9)
    ax_c.legend(loc="upper left", frameon=False)

    out = args.out or args.summary / "figures" / ("binarization_u0" if args.u0 else "binarization")
    out.parent.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(out.with_suffix(f".{ext}"), dpi=300)
    print(f"wrote {out}.pdf/.png")


if __name__ == "__main__":
    main()
