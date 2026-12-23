# Table of the selected setting of each model, from an analysis folder (summary/ of analyse_mnist.py or analyse_cnn.py):
#   model | eta, rho, lambda | test CE | test acc (%) | |w|<0.9 (%) | |w| in 1+-0.1 (%) | |w|>1.1 (%) | |w| in 1+-0.01 (%)
# one table per selection rule, mean +- sd over seeds of the final epoch. Writes weights_table.{md,csv,tex} there.
#   python weights_table.py results_cnn_gpu_cifar10_2010237/summary
#   python weights_table.py results_cnn_gpu_cifar10_2010237/summary --at-pm1   # test CE and acc of the +-1 network
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from safetensors.numpy import load_file

LABELS = {
    "parameterized": "Parametrized",
    "parameterized_u0": "Parametrized, $u=0$",
    "regularized": "Regularized",
    "vanilla": "Vanilla",
}
# Selection on the continuous validation accuracy only; the +-1 selection rule is no longer used.
RULES = {"val_acc": "tuned on validation accuracy"}


def mean_sd(x, scale=1.0, digits=2):
    x = scale * np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    return f"{x.mean():.{digits}f} ± {x.std(ddof=1):.{digits}f}" if len(x) > 1 else f"{x.mean():.{digits}f}"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("summary", type=Path, help="analysis folder with summary.json and best_of.safetensors")
    parser.add_argument("--at-pm1", action="store_true", help="test CE and accuracy of the network rounded to ±1")
    args = parser.parse_args()

    summary = json.loads((args.summary / "summary.json").read_text())
    tensors = load_file(args.summary / "best_of.safetensors")
    edges = tensors["hist_edges"]
    centres = np.abs((edges[:-1] + edges[1:]) / 2)  # bins are 0.01 wide with edges on multiples of 0.01
    ce_key, acc_key = ("test_ce_bin", "test_acc_bin") if args.at_pm1 else ("test_ce", "test_acc")
    pm = " at ±1" if args.at_pm1 else ""
    header = [
        "selection", "model", "η, ρ, λ", f"test CE{pm}", f"test acc{pm} (%)",
        "|w| < 0.9 (%)", "|w| ∈ 1 ± 0.1 (%)", "|w| > 1.1 (%)", "|w| ∈ 1 ± 0.01 (%)",
    ]  # fmt: skip
    rows = []
    for rule, rule_label in RULES.items():
        for model, entry in summary[rule].items():
            s = entry["setting"]
            setting = f"{s['lr']:g}, {s['rho']:g}" + (f", {s['lam']:g}" if model == "regularized" else ", –")
            ce = tensors[f"{rule}/{model}/{ce_key}"][-1]  # final epoch, one value per seed
            acc = tensors[f"{rule}/{model}/{acc_key}"][-1]
            hist = tensors[f"{rule}/{model}/hist"]  # (seeds, bins) counts; the outer bins hold everything beyond the grid (±4)
            frac = hist / hist.sum(1, keepdims=True)
            below = frac[:, centres < 0.9].sum(1)
            band = frac[:, (centres > 0.9) & (centres < 1.1)].sum(1)
            above = frac[:, centres > 1.1].sum(1)
            # The ±0.01 band is narrower than two bins' rounding allows, so it comes from the exact training metric.
            near001 = entry["all"]["frac_near_0.01"]
            rows.append([
                rule_label,
                LABELS.get(model, model),
                setting,
                mean_sd(ce, digits=3),
                mean_sd(acc, 100),
                mean_sd(below, 100),
                mean_sd(band, 100),
                mean_sd(above, 100),
                f"{100 * near001['mean']:.2f} ± {100 * near001['sd']:.2f}" if near001["sd"] else f"{100 * near001['mean']:.2f}",
            ])

    name = "weights_table" + ("_pm1" if args.at_pm1 else "")
    with (args.summary / f"{name}.csv").open("w", newline="") as f:
        csv.writer(f).writerows([header, *rows])
    md = ["| " + " | ".join(header[1:]) + " |", "|" + " --- |" * (len(header) - 1)]
    tex = [
        r"\begin{tabular}{llrrrrrr}",
        r"\toprule",
        r"Model & $\eta,\rho,\lambda$ & Test CE" + pm.replace("±", r"$\pm$") + r" & Test acc. (\%) & $|w|<0.9$ (\%) & "
        r"$|w|\in 1\pm 0.1$ (\%) & $|w|>1.1$ (\%) & $|w|\in 1\pm 0.01$ (\%) \\",
    ]
    for rule_label in RULES.values():
        md.append(f"| **{rule_label}** |" + " |" * (len(header) - 2))
        tex_label = rule_label.replace("±", r"$\pm$")
        tex += [r"\midrule", r"\multicolumn{8}{l}{\emph{" + tex_label + r"}} \\"]
        for r in rows:
            if r[0] == rule_label:
                md.append("| " + " | ".join(r[1:]) + " |")
                tex.append(" & ".join(c.replace("±", r"$\pm$").replace("–", "--") for c in r[1:]) + r" \\")
    tex += [r"\bottomrule", r"\end{tabular}"]
    (args.summary / f"{name}.md").write_text("\n".join(md) + "\n")
    (args.summary / f"{name}.tex").write_text("\n".join(tex) + "\n")
    print("\n".join(md))
    print(f"\nwritten {args.summary}/{name}.{{md,csv,tex}}")


if __name__ == "__main__":
    main()
