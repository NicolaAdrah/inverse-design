import csv
import json

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import NullLocator

import make_figures as mf
from common import atomic_save_tensors
from common import atomic_write_text
from config import PLOT

STYLES = ("-", "--", "-.", ":", (0, (3, 1, 1, 1)))


def mean_sd(values, digits=3):
    ok = np.asarray(values, dtype=float)
    ok = ok[np.isfinite(ok)]
    tail = "" if len(ok) == len(values) else f" [{len(ok)}/{len(values)}]"
    if len(ok) == 0:
        return "n/a"
    if len(ok) == 1:
        return f"{ok[0]:.{digits}g}{tail}"
    return f"{ok.mean():.{digits}g} ± {ok.std(ddof=1):.{digits}g}{tail}"


def statistics(values):
    v = np.asarray(values, dtype=float)
    ok = v[np.isfinite(v)]
    if len(ok) == 0:  # e.g. the charge of a model without latents
        return {"mean": None, "sd": None, "n_finite": 0}
    return {"mean": float(ok.mean()), "sd": float(ok.std(ddof=1)) if len(ok) > 1 else None, "n_finite": len(ok)}


def select(scores, finite, ties=None, larger_is_better=False):
    # The best mean over the randomisations among the settings finite on all of them; ties goes on to break equal scores.
    # Returns None when no setting is finite on every randomisation.
    sign = -1.0 if larger_is_better else 1.0
    ties = np.zeros(len(scores)) if ties is None else np.asarray(ties, dtype=float)
    candidates = [i for i in range(len(scores)) if finite[i]]
    return min(candidates, key=lambda i: (sign * scores[i], ties[i], i)) if candidates else None


def on_edge(setting, grids):
    return [k for k, values in grids.items() if len(values) > 1 and setting[k] in (min(values), max(values))]


def markdown_table(header, rows):
    lines = ["| " + " | ".join(header) + " |", "| " + " | ".join("---" for _ in header) + " |"]
    return lines + ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]


def draw_curves(out, name, series, xlabel, ylabel, title, floor=None, axis_bottom=None):
    # series: (label, color, style, x, curves of shape (T, runs)). Means with a one-sd band; nothing is drawn under the floor.
    fig, ax = plt.subplots(figsize=(7, 7), layout="constrained")
    lowest, highest = np.inf, 0.0
    for label, color, style, x, curves in series:
        curves = np.asarray(curves, dtype=float)
        finite = np.isfinite(curves).all(0)
        mean, sd = curves[:, finite].mean(1), curves[:, finite].std(1, ddof=1)
        low, high = np.maximum(mean - sd, 0.1 * mean), mean + sd  # on a log axis the band cannot reach zero
        if floor is not None:
            mean, low, high = (np.maximum(v, floor) for v in (mean, low, high))
        ax.plot(x, mean, color=color, ls=style, label=label)
        ax.fill_between(x, low, high, color=color, alpha=0.15, linewidth=0)
        lowest, highest = min(lowest, float(low.min())), max(highest, float(high.max()))
    ax.set(xlabel=xlabel, ylabel=ylabel, title=title)
    mf.style_axes(ax)
    ax.set_yscale("log")
    ax.yaxis.set_minor_locator(NullLocator())
    # Room under the data for the legend, which stays out of it.
    ax.set_ylim(bottom=lowest / (highest / lowest) ** 0.75 if axis_bottom is None else axis_bottom)
    ax.set_box_aspect(1)
    mf.inside_legend(ax, loc="lower left", ncols=2)
    export(fig, out, name)


def draw_weights(out, name, histograms, xlabel, title, ylabel="Fraction of weights per bin"):
    # histograms: (label, color, fractions per bin, bin edges).
    fig, ax = plt.subplots(figsize=PLOT["separate_size"], layout="constrained")
    for (label, color, fractions, edges), style in zip(histograms, STYLES, strict=False):
        ax.stairs(fractions, edges, fill=True, color=color, alpha=0.12)
        ax.stairs(fractions, edges, color=color, lw=PLOT["line_width"], linestyle=style, label=label)
    for x in (-1, 1):
        ax.axvline(x, color="0.5", ls=":", lw=0.5 * PLOT["line_width"], zorder=0)
    ax.set(xlabel=xlabel, ylabel=ylabel, title=title)
    mf.style_axes(ax)
    ax.margins(y=0.45)  # the legend sits above the peaks
    ax.set_ylim(bottom=0)
    mf.inside_legend(ax, loc="upper center")
    export(fig, out, name)


def pooled_histograms(items):
    # items: (label, color, weights). One bin grid for all of them; the outermost bins hold whatever lies beyond +-3.
    bins = int(PLOT["histogram_bins"]) + 1 - int(PLOT["histogram_bins"]) % 2
    finite = [np.asarray(v)[np.isfinite(v)] for _, _, v in items]
    limit = min(3.0, max(1.5, 1.05 * max(float(np.max(np.abs(v))) for v in finite)))
    edges = np.linspace(-limit, limit, bins + 1)
    return [
        (label, color, np.histogram(np.clip(v, -limit, limit), bins=edges)[0] / len(v), edges)
        for (label, color, _), v in zip(items, finite, strict=True)
    ]


def export(fig, out, name):
    figures = out / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    mf.FIGURES_DIR = figures
    mf.export_figure(fig, name)


def write_table(out, name, header, rows):
    out.mkdir(parents=True, exist_ok=True)
    with (out / f"{name}.csv").open("w", newline="") as handle:
        csv.writer(handle).writerows([header, *rows])


def write_bundle(out, summary, tensors):
    out.mkdir(parents=True, exist_ok=True)
    atomic_write_text(out / "summary.json", json.dumps(summary, indent=2))
    atomic_save_tensors({k: np.asarray(v, dtype=np.float64) for k, v in tensors.items()}, out / "best_of.safetensors")
