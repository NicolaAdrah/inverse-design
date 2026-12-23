# Train (solid) and test (dashed) cross-entropy in one log panel, as the Ising "Training and test" figure, once per epoch, of the settings analyse_cnn.py /
# analyse_mnist.py selected (summary/summary.json). Needs numpy and matplotlib only (no torch, no safetensors), so it
# runs on the login node:
#   python3 plot_train_test.py results_cnn_gpu_cifar10_wide_B50_2085424
# Writes <dir>/summary/figures/train_test_<rule>.{png,pdf}. Train metrics are on the whole training set with its true
# labels (label noise rho only perturbs the SGD labels).
import argparse
import json
import struct
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator
from matplotlib.ticker import NullLocator

from config import MODEL_COLORS
from config import PLOT

LABELS = {"parameterized": "Param.", "regularized": "Regularized", "vanilla": "Vanilla"}
KEYS = ("train_ce", "test_ce", "train_acc", "test_acc")
DTYPES = {"F64": np.float64, "F32": np.float32, "I64": np.int64, "I32": np.int32, "U8": np.uint8, "BOOL": np.bool_}

plt.rcParams.update({
    "font.size": PLOT["font_size"],
    "axes.labelsize": PLOT["label_size"],
    "axes.linewidth": 1.3,
    "lines.linewidth": PLOT["line_width"],
    "xtick.major.size": 6,
    "ytick.major.size": 6,
    "xtick.major.width": 1.2,
    "ytick.major.width": 1.2,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


def read_safetensors(path):
    # The safetensors format: 8-byte little-endian header length, a JSON header, then the raw tensor bytes.
    raw = Path(path).read_bytes()
    n = struct.unpack("<Q", raw[:8])[0]
    header, base, out = json.loads(raw[8 : 8 + n]), 8 + n, {}
    for key, info in header.items():
        if key == "__metadata__":
            continue
        start, end = info["data_offsets"]
        out[key] = np.frombuffer(raw[base + start : base + end], dtype=DTYPES[info["dtype"]]).reshape(info["shape"])
    return out


def same_setting(a, b):
    return a["model"] == b["model"] and all(np.isclose(float(a[k]), float(b[k])) for k in ("lr", "rho", "lam"))


def curves_of(raw, setting, seeds, epochs):
    # {key: (epochs + 1, seeds)} of one setting, gathered over the seed files (and their shards, if any).
    per_seed = []
    for seed in seeds:
        found = None
        for meta_path in sorted(raw.glob(f"*_seed{seed}_E{epochs}*.json")):
            meta = json.loads(meta_path.read_text())
            hits = [i for i, r in enumerate(meta["runs"]) if same_setting(r, setting)]
            if hits:
                t = read_safetensors(meta_path.with_suffix(".safetensors"))
                found = {k: t[f"hist_{k}"][:, hits[0]] for k in (*KEYS, "epoch")}
                break
        if found is None:
            raise SystemExit(f"{setting} not found for seed {seed} in {raw}")
        per_seed.append(found)
    return per_seed[0]["epoch"], {k: np.stack([s[k] for s in per_seed], 1) for k in KEYS}


def draw(models, path, floor):
    # As the Ising "Training and test" figure (make_figures.draw_training): one log panel, train loss (solid) and test
    # loss (dashed) of every model, mean over seeds with a one-sd band; train cross-entropy is on the whole training set
    # with its true labels, measured once per epoch. A loss under the floor is drawn at the floor.
    fig, ax = plt.subplots(figsize=(7, 7), layout="constrained")
    for label, color, x, curves in models:
        for split, style in (("train", "-"), ("test", "--")):
            c = np.asarray(curves[f"{split}_ce"], dtype=float)
            c = c[:, np.isfinite(c).all(0)]
            mean, sd = c.mean(1), c.std(1)
            ax.plot(x, np.maximum(mean, floor), color=color, ls=style, label=f"{label}: {split}")
            ax.fill_between(x, np.maximum(mean - sd, floor), np.maximum(mean + sd, floor), color=color, alpha=0.15,
                            linewidth=0)
    ax.set(xlabel="Epoch", ylabel="Cross-entropy (mean over seeds)")
    ax.xaxis.set_major_locator(MaxNLocator(nbins=PLOT["tick_count"]))
    ax.set_axisbelow(True)
    ax.grid(alpha=0.15, linewidth=0.8)
    ax.tick_params(pad=6)
    ax.set_yscale("log")
    ax.yaxis.set_minor_locator(NullLocator())
    # Nothing is drawn under the floor; the room below it holds the legend, as in the Ising figure.
    ax.set_ylim(bottom=floor * 1e-3)
    ax.set_box_aspect(1)
    ax.legend(loc="lower left", fontsize=PLOT["legend_size"], frameon=True, facecolor="white", framealpha=0.9,
              edgecolor="none")
    path.parent.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(path.with_suffix(f".{ext}"), dpi=PLOT["dpi"], bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"wrote {path.with_suffix('.png')} and .pdf")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("results", type=Path, help="experiment folder holding raw/ and summary/summary.json")
    parser.add_argument("--floor", type=float, default=1e-6, help="lowest cross-entropy drawn on the log axis")
    args = parser.parse_args()
    summary = json.loads((args.results / "summary" / "summary.json").read_text())
    rules = [k for k, v in summary.items() if isinstance(v, dict) and any(m in v for m in LABELS)]
    for rule in rules:
        models = []
        for model, label in LABELS.items():
            if model not in summary[rule]:
                continue
            setting = summary[rule][model]["setting"]
            x, curves = curves_of(args.results / "raw", setting, summary["seeds"], summary["epochs"])
            models.append((label, MODEL_COLORS[model], x, curves))
            print(f"{rule} {model}: lr {setting['lr']}, rho {setting['rho']}, lam {setting['lam']}; "
                  f"final train CE {np.nanmean(curves['train_ce'][-1]):.3g}, test CE {np.nanmean(curves['test_ce'][-1]):.3g}, "
                  f"train acc {np.nanmean(curves['train_acc'][-1]):.4f}, test acc {np.nanmean(curves['test_acc'][-1]):.4f}")
        draw(models, args.results / "summary" / "figures" / f"train_test_{rule}", args.floor)


if __name__ == "__main__":
    main()
