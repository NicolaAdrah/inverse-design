import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
from safetensors.numpy import load_file
from safetensors.numpy import save_file

from nn_common import build_ts_problem
from nn_common import teacher_balance
from nn_common import train_ensemble
from nn_config import N_REPS
from nn_config import NN_CONFIG
from nn_config import NN_RESULTS_DIR
from nn_config import nn_settings
from nn_config import randomisations

CODE_FILES = ("common.py", "config.py", "nn_common.py", "nn_config.py", "run_nn_teacher_student.py")


def code_hash():
    digest = hashlib.sha256()
    for name in CODE_FILES:
        digest.update((Path(__file__).resolve().parent / name).read_bytes())
    return digest.hexdigest()[:16]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=NN_RESULTS_DIR)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--steps", type=int, default=None, help="override, for smoke tests")
    parser.add_argument("--reps", type=int, default=N_REPS, help="replicates of each randomisation")
    parser.add_argument("--shard", type=int, default=0, help="train settings[shard::num_shards] of the grid")
    parser.add_argument("--num-shards", type=int, default=1)
    args = parser.parse_args()
    if not 0 <= args.shard < args.num_shards:
        parser.error("need 0 <= shard < num-shards")

    torch.set_num_threads(1)
    cfg = dict(NN_CONFIG)
    steps = cfg["steps"] = cfg["steps"] if args.steps is None else args.steps
    suffix = ("" if args.steps is None else f"_T{args.steps}") + ("" if args.reps == N_REPS else f"_R{args.reps}")
    tag = f"nn_shard{args.shard}of{args.num_shards}{suffix}"
    args.out.mkdir(parents=True, exist_ok=True)
    json_path = args.out / f"{tag}.json"
    if json_path.exists():
        if json.loads(json_path.read_text())["code_hash"] != code_hash():
            raise SystemExit(f"{json_path} was produced by different code; refusing to resume")
        print(f"{json_path} exists, skipping")
        return

    settings = nn_settings(cfg)[args.shard :: args.num_shards]
    rand = randomisations(args.reps)
    probs = [build_ts_problem(cfg, seed, steps, data_seed) for _, _, seed, data_seed in rand]
    print(f"{tag}: {len(settings)} settings x {len(rand)} randomisations, device {args.device}", flush=True)
    t0 = time.time()
    res = train_ensemble(probs, settings, cfg, args.device, min(cfg["log_every"], steps), progress_every=25_000)
    elapsed = time.time() - t0
    print(
        f"trained in {elapsed:.0f} s ({1e3 * elapsed / steps:.2f} ms/step); stopped {int(res['failed'].sum())}",
        flush=True,
    )

    tensors = {f"hist_{k}": np.asarray(v, dtype=np.float64) for k, v in res["history"].items()}
    tensors |= {k: res[k] for k in ("final_weights", "fail_step", "setting_of_run", "randomisation_of_run")}
    tensors["teacher"] = np.stack([np.concatenate([q.teacher[k].ravel() for k in ("W1", "W2", "W3")]) for q in probs])
    tensors = {k: np.ascontiguousarray(v) for k, v in tensors.items()}
    save_file(tensors, args.out / f"{tag}.safetensors")
    back = load_file(args.out / f"{tag}.safetensors")
    if not all(np.array_equal(tensors[k], back[k], equal_nan=True) for k in tensors):
        raise RuntimeError("safetensors round trip changed the arrays")
    meta = {
        "steps": steps,
        "shard": args.shard,
        "num_shards": args.num_shards,
        "config": cfg,
        "settings": settings,
        "randomisations": rand,
        "p": probs[0].p,
        "n_train": probs[0].n_train,
        "device": torch.cuda.get_device_name(0) if args.device == "cuda" else "cpu",
        "torch": torch.__version__,
        "numpy": np.__version__,
        "code_hash": code_hash(),
        "seconds": elapsed,
        "teacher_balance": [teacher_balance(q.teacher) for q in probs],
        "n_stopped": int(res["failed"].sum()),
    }
    tmp = json_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(meta, indent=2))
    tmp.replace(json_path)  # written last and atomically: its presence marks the shard done
    print(f"saved {tag}")


if __name__ == "__main__":
    main()
