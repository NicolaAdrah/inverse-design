import argparse
import json
import shlex
from pathlib import Path

import numpy as np

from config import BEST_SETTINGS_PATH
from run_ising_extra import cell_tag
from run_ising_extra import OUT_DIR

COLUMNS = (
    "D1",
    "sign_acc",
    "train_mse",
    "test_mse",
    "test_mse_bin",
    "bin_dist_mean",
    "frac_near_0.01",
    "charge_rms_final",
    "mean_abs_u_final",
)


def cell_from_line(line):
    tok = shlex.split(line)
    args = dict(zip(tok[0::2], tok[1::2], strict=True))
    sigma = float(args["--sigma"]) if "--sigma" in args else None
    return args["--variant"], sigma, args["--seed-mode"], int(args["--rep"])


def fmt(values):
    v = np.asarray([np.nan if x is None else x for x in values], dtype=float)
    ok = v[np.isfinite(v)]
    tail = "" if len(ok) == len(v) else f" [{len(ok)}/{len(v)}]"
    if len(ok) == 0:
        return "—" + tail
    if len(ok) == 1:
        return f"{ok[0]:.3g}" + tail
    return f"{ok.mean():.3g} ± {ok.std(ddof=1):.2g}" + tail


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=Path, default=OUT_DIR)
    parser.add_argument("--cells", type=Path, action="append", default=[], help="cell lists that must be complete")
    parser.add_argument("--steps", type=int, default=None, help="only for smoke outputs (tag suffix _T<steps>)")
    args = parser.parse_args()
    suffix = "" if args.steps is None else f"_T{args.steps}"

    for cell_file in args.cells:
        missing = [
            line
            for line in cell_file.read_text().splitlines()
            if line.strip() and not (args.results / f"{cell_tag(*cell_from_line(line))}{suffix}.json").exists()
        ]
        if missing:
            raise SystemExit(f"{cell_file}: {len(missing)} cells missing, e.g. {missing[0]!r}")

    metas = [json.loads(p.read_text()) for p in sorted(args.results.glob(f"*{suffix}.json"))]
    if args.steps is None:
        metas = [
            m
            for m in metas
            if m["settings"]["steps"]
            == json.loads(BEST_SETTINGS_PATH.read_text())["parameterized"]["settings"]["steps"]
        ]
    groups = {}
    for m in metas:
        groups.setdefault((m["variant"], m["sigma"], m["seed_mode"]), []).append(m)

    print("| variant | sigma | seed mode | n | not ok | " + " | ".join(COLUMNS) + " | frac_pos − teacher |")
    print("|---" * (len(COLUMNS) + 6) + "|")
    for (variant, sigma, mode), ms in sorted(groups.items()):
        notok = sum(m["status"] != "ok" for m in ms)
        cells = [fmt([m.get(col) for m in ms]) for col in COLUMNS]
        dpos = fmt([m["frac_pos"] - m["teacher_frac_pos"] if "frac_pos" in m else None for m in ms])
        print(f"| {variant} | {sigma:g} | {mode} | {len(ms)} | {notok} | " + " | ".join(cells) + f" | {dpos} |")

    # Reproduction gate: the paper's selected parametrized run is repeat 0 in paper mode at sigma 0.6.
    best = json.loads(BEST_SETTINGS_PATH.read_text())["parameterized"]
    gate = [
        m for m in metas if (m["variant"], m["sigma"], m["seed_mode"], m["rep"]) == ("parameterized", 0.6, "paper", 0)
    ]
    if gate and args.steps is None:
        d1 = gate[0].get("D1")
        same = gate[0]["settings"]["lr"] == best["settings"]["lr"]
        ok = d1 is not None and same and np.isclose(d1, best["D1"], rtol=1e-10, atol=1e-10)
        print(
            f"\nreproduction gate (paper repeat 0, parametrized): D1 {d1} vs paper {best['D1']} -> {'PASS' if ok else 'FAIL'}"
        )
        if not ok:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
