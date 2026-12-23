"""Rebuild final_weight_hist of finished runs from their saved final weights, on the current bin grid.

The trainers (cnn_common / mnist_common) bin the final weights on [-LIM, LIM] with bin width 0.01, the outermost
bins holding whatever lies beyond. Runs trained with an older grid can be re-binned without retraining, from the
<tag>_weights.safetensors written next to each <tag>.safetensors (save_weights=True). Only final_weight_hist and
final_weight_hist_edges change; the original file is kept as <tag>.safetensors.bak.

    python rehist_weights.py <results>/raw [--lim 4]
"""

import argparse
import shutil
from pathlib import Path

import numpy as np
from safetensors.numpy import load_file, save_file


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("raw", type=Path, help="raw/ folder of a finished run")
    parser.add_argument("--lim", type=float, default=4.0)
    args = parser.parse_args()

    nbins = round(2 * args.lim / 0.01)
    edges = np.linspace(-args.lim, args.lim, nbins + 1)
    files = sorted(args.raw.glob("*_weights.safetensors"))
    if not files:
        raise SystemExit(f"no *_weights.safetensors in {args.raw}")
    for wfile in files:
        rfile = wfile.with_name(wfile.name.replace("_weights.safetensors", ".safetensors"))
        tensors, weights = load_file(rfile), load_file(wfile)
        old = tensors["final_weight_hist"]
        flat = np.concatenate([v.reshape(v.shape[0], -1) for v in weights.values()], axis=1).astype(np.float64)
        if flat.shape[0] != old.shape[0]:
            raise SystemExit(f"{wfile.name}: {flat.shape[0]} runs, but {old.shape[0]} histograms in {rfile.name}")
        hist = np.full((flat.shape[0], nbins), np.nan)
        for r, row in enumerate(flat):
            if np.all(np.isfinite(row)):  # failed runs are NaN, as in the trainers
                hist[r] = np.histogram(np.clip(row, -args.lim, args.lim), bins=edges)[0]
        # Same weights, same counts: a check that runs and order match.
        ok = np.isfinite(old).all(1) == np.isfinite(hist).all(1)
        same = np.allclose(np.nansum(old, 1), np.nansum(hist, 1))
        if not (ok.all() and same):
            raise SystemExit(f"{wfile.name}: weight counts or failed runs do not match {rfile.name}")
        over = np.nanmean((hist[:, 0] + hist[:, -1]) / flat.shape[1])
        if not rfile.with_suffix(".safetensors.bak").exists():
            shutil.copy2(rfile, rfile.with_suffix(".safetensors.bak"))
        tensors["final_weight_hist"] = np.ascontiguousarray(hist)
        tensors["final_weight_hist_edges"] = edges
        save_file(tensors, rfile)
        print(f"{rfile.name}: {old.shape[1]} -> {nbins} bins on +-{args.lim:g}; mean fraction beyond: {over:.2e}")


if __name__ == "__main__":
    main()
