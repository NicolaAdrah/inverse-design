import json

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import ScalarFormatter
from safetensors.numpy import load_file

import analyse_ising_hadamard as ising
import bestof
import make_figures as mf
from common import floor_crossing
from config import CHARGE_COLOR
from config import MODEL_COLORS
from config import PLOT
from config import REPO_ROOT
from config import RESULTS_DIR

FIGURES, TABLES = REPO_ROOT / "figures", REPO_ROOT / "tables"
PLATEAU_TOLERANCE = 0.05
U0 = (
    "Param., u=0 fixed"  # u = 0 is invariant under the updates, so starting there and holding it there are the same run
)
UPDATES_PER_EPOCH = {"ising": 1062, "teacher_student": 1051}
SCENARIOS = {
    "binary": "Param.",
    "binary_u0": U0,
    "hadamard": "Reg. Hadamard",
    "regularized": "Reg.",
    "vanilla": "Van.",
    "parameterized": "Param.",
    "parameterized_u0": U0,
}
COLORS = {
    "binary": MODEL_COLORS["parameterized"],
    "hadamard": CHARGE_COLOR,
    "regularized": MODEL_COLORS["regularized"],
    "vanilla": MODEL_COLORS["vanilla"],
    "parameterized": MODEL_COLORS["parameterized"],
}
ISING_MODELS = ("binary", "binary_u0", "hadamard", "regularized", "vanilla")
DUPLICATED_INIT_RUNS = ("binary_u0", "regularized", "vanilla")  # their 10 runs of the "init" randomisation coincide
IMAGE_MODELS = ("parameterized", "parameterized_u0", "regularized", "vanilla")
NOT_IN_FIGURES = ("binary_u0", "parameterized_u0")
PLATEAU = "plateau (floor, or ±5% of level)"


def thin_lines():
    PLOT["line_width"] *= 0.5
    plt.rcParams.update({
        "lines.linewidth": plt.rcParams["lines.linewidth"] * 0.5,
        "axes.linewidth": plt.rcParams["axes.linewidth"] * 0.5,
        "xtick.major.width": plt.rcParams["xtick.major.width"] * 0.5,
        "ytick.major.width": plt.rcParams["ytick.major.width"] * 0.5,
    })
    style_axes = mf.style_axes

    def thin_style_axes(ax, grid=True):
        style_axes(ax, grid)
        if grid:
            ax.grid(alpha=0.15, linewidth=0.4)

    mf.style_axes = thin_style_axes


def fit_legend(fig, name):
    # Only where a legend does not fit inside its axes: a smaller font there.
    ax = fig.axes[0]
    legend, size = ax.get_legend(), PLOT["legend_size"]
    loc, ncols = legend._get_loc(), legend._ncols

    def off_canvas():
        fig.canvas.draw()
        box, frame = ax.get_legend().get_window_extent(), ax.get_window_extent()
        return box.x0 < frame.x0 - 1 or box.x1 > frame.x1 + 1 or box.y0 < frame.y0 - 1 or box.y1 > frame.y1 + 1

    while off_canvas() and size > 6:
        size -= 0.5
        handles, labels = ax.get_legend_handles_labels()
        ax.legend(
            handles,
            labels,
            loc=loc,
            ncols=ncols,
            fontsize=size,
            frameon=True,
            facecolor="white",
            framealpha=0.9,
            edgecolor="none",
        )
    if size != PLOT["legend_size"]:
        print(f"{name}: legend font reduced to {size}")


def export_png(fig, _, name):
    FIGURES.mkdir(parents=True, exist_ok=True)
    if fig.axes[0].get_xlabel() == "SGD update":
        formatter = ScalarFormatter(useMathText=True)
        formatter.set_powerlimits((0, 0))
        fig.axes[0].xaxis.set_major_formatter(formatter)
    fit_legend(fig, name)
    fig.savefig(FIGURES / f"{name}.png", dpi=PLOT["dpi"], bbox_inches="tight", facecolor="white")
    plt.close(fig)


def stat(entry, digits=3):
    return f"{entry['mean']:.{digits}g} ± {entry['sd']:.{digits}g}"


def plateau(x, curve, unit):
    # The level of the last fifth of the mean curve, if it is flat there, and the first point from which it stays near it.
    start = int(0.8 * len(curve))
    level = curve[start:].mean()
    if np.ptp(curve[start:]) > 2 * PLATEAU_TOLERANCE * level:
        return "none"
    outside = np.flatnonzero(np.abs(curve / level - 1) > PLATEAU_TOLERANCE)
    first = int(outside[-1]) + 1 if len(outside) else 0
    return "none" if first >= start else f"{level:.3g} from {unit(x[first])}"


def updates_as_epochs(per_epoch):
    return lambda x: f"{x / per_epoch:.0f} ep. ({int(x) // 1000}k upd.)"


def compact_crossing(text):
    for old, new in (
        ("mean: ", "mean "),
        ("median run ", "median "),
        (" epochs", " ep."),
        (" updates", " upd."),
        (" runs", ""),
    ):
        text = text.replace(old, new)
    return "floor: " + text


def write_table(name, header, rows):
    TABLES.mkdir(parents=True, exist_ok=True)
    (TABLES / f"{name}.txt").write_text("\n".join(bestof.markdown_table(header, rows)) + "\n")


def ising_set(summary, tensors):
    rule, steps, name = "val", tensors["step"], "ising_tuned_on_validation"
    rows, series, hists = [], [], []
    for model in ISING_MODELS:
        entry, test = summary[rule][model], tensors[f"{rule}/{model}/test_mse"]
        stats = entry["all"]
        if any(floor_crossing(steps, test[:, r], PLOT["mse_floor"]) is not None for r in range(test.shape[1])):
            reached = compact_crossing(ising.crossing_text(steps, test, UPDATES_PER_EPOCH["ising"]))
        else:
            reached = plateau(steps, test.mean(1), updates_as_epochs(UPDATES_PER_EPOCH["ising"]))
        runs = f"{test.shape[1]} (31 distinct)" if model in DUPLICATED_INIT_RUNS else str(test.shape[1])
        rows.append([
            SCENARIOS[model],
            runs,
            ising.describe(model, entry["setting"]),
            stat(stats["test_mse"]),
            stat(stats["D1"]),
            f"{entry['exact']}/{test.shape[1]}",
            stat(stats["test_mse_bin"]),
            reached,
        ])
        if model in NOT_IN_FIGURES:
            continue
        for key, suffix, style in (("train_mse", "train", "-"), ("test_mse", "test", "--")):
            series.append((
                f"{SCENARIOS[model]}: {suffix}",
                COLORS[model],
                style,
                steps,
                tensors[f"{rule}/{model}/{key}"],
            ))
        hists.append((SCENARIOS[model], COLORS[model], tensors[f"{rule}/{model}/weights"].ravel()))
    write_table(name, ["scenario", "test runs", "HPs", "test MSE", "D1", "exact", "test MSE ±1", PLATEAU], rows)
    title = "Ising, tuned on val. MSE"
    bestof.draw_curves(
        None,
        f"{name}_training_test",
        series,
        "SGD update",
        "MSE (mean over runs)",
        title,
        floor=PLOT["mse_floor"],
        axis_bottom=PLOT["mse_axis_bottom"],
    )
    bestof.draw_weights(
        None,
        f"{name}_learned_weights",
        bestof.pooled_histograms(hists),
        "Learned weight",
        title,
        ylabel="Frac. of weights per bin",
    )


def teacher_student_set(summary, tensors):
    rule, steps, name = "val_mse", tensors["step"], "teacher_student_tuned_on_validation"
    rows, series, hists = [], [], []
    for model in ("parameterized", "regularized", "vanilla"):
        entry, test = summary[rule][model], tensors[f"{rule}/{model}/test_mse"]
        s = entry["setting"]
        hps = f"η {s['lr']:g}, σ {s['sigma']:g}" + (f", λ {s['lam']:g}" if model == "regularized" else "")
        rows.append([
            SCENARIOS[model],
            str(test.shape[1]),
            hps,
            stat(entry["all"]["test_mse"]),
            stat(entry["all"]["test_mse_bin"]),
            plateau(steps, test.mean(1), updates_as_epochs(UPDATES_PER_EPOCH["teacher_student"])),
        ])
        for key, suffix, style in (("test_mse", "test", "-"), ("test_mse_bin", "test ±1", "--")):
            series.append((
                f"{SCENARIOS[model]}: {suffix}",
                COLORS[model],
                style,
                steps,
                tensors[f"{rule}/{model}/{key}"],
            ))
        hists.append((SCENARIOS[model], COLORS[model], tensors[f"{rule}/{model}/weights"].ravel()))
    write_table(name, ["scenario", "test runs", "HPs", "test MSE", "test MSE ±1", PLATEAU], rows)
    title = "Teacher-student, tuned on val. MSE"
    bestof.draw_curves(None, f"{name}_training_test", series, "SGD update", "Test MSE (mean over runs)", title)
    bestof.draw_weights(
        None,
        f"{name}_learned_weights",
        bestof.pooled_histograms(hists),
        "Learned weight",
        title,
        ylabel="Frac. of weights per bin",
    )


def image_set(dataset, title, summary, tensors, figures=True):
    rule, epochs, name = "val_acc", tensors["epoch"], f"{dataset}_tuned_on_validation"
    rows, series, hists = [], [], []
    edges = tensors["hist_edges"]
    for model in IMAGE_MODELS:
        entry, test = summary[rule][model], tensors[f"{rule}/{model}/test_ce"]
        s, stats = entry["setting"], entry["all"]
        hps = f"η {s['lr']:g}, ρ {s['rho']:g}" + (f", λ {s['lam']:g}" if model == "regularized" else "")
        rows.append([
            SCENARIOS[model],
            str(test.shape[1]),
            hps,
            stat(stats["test_ce"]),
            stat(stats["test_acc"], 4),
            stat(stats["test_ce_bin"]),
            stat(stats["test_acc_bin"], 4),
            plateau(epochs, test.mean(1), lambda x: f"ep. {x:.0f}"),
        ])
        if model in NOT_IN_FIGURES:
            continue
        for key, suffix, style in (("test_ce", "test", "-"), ("test_ce_bin", "test ±1", "--")):
            series.append((
                f"{SCENARIOS[model]}: {suffix}",
                COLORS[model],
                style,
                epochs,
                tensors[f"{rule}/{model}/{key}"],
            ))
        counts = tensors[f"{rule}/{model}/hist"].mean(0)
        hists.append((SCENARIOS[model], COLORS[model], counts / counts.sum(), edges))
    write_table(
        name, ["scenario", "test runs", "HPs", "test CE", "test acc.", "test CE ±1", "test acc. ±1", PLATEAU], rows
    )
    if not figures:
        return
    label = f"{title}, tuned on val. acc."
    bestof.draw_curves(None, f"{name}_training_test", series, "Epoch", "Test CE (mean over seeds)", label)
    bestof.draw_weights(
        None, f"{name}_learned_weights", hists, "Learned weight", label, ylabel="Frac. of weights per bin"
    )


def load(name):
    return json.loads((RESULTS_DIR / name / "summary.json").read_text()), load_file(
        RESULTS_DIR / name / "best_of.safetensors"
    )


def main():
    thin_lines()
    bestof.export = export_png
    ising_set(*load("ising_randomized"))
    teacher_student_set(*load("teacher_student"))
    image_set("mnist", "MNIST", *load("mnist"), figures=False)
    image_set("fashionmnist", "FashionMNIST", *load("fashionmnist"))
    print(f"figures in {FIGURES}, tables in {TABLES}")


if __name__ == "__main__":
    main()
