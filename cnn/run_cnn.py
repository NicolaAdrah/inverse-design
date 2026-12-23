import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
from safetensors.numpy import load_file
from safetensors.numpy import save_file

from cnn_common import build_cnn_problem
from cnn_common import train_cnn_ensemble
from cnn_config import ARCHS
from cnn_config import CNN_CONFIG
from cnn_config import CNN_RESULTS_DIR
from cnn_config import cnn_runs

CODE_FILES = (
    "core/common.py",
    "core/config.py",
    "core/nn_common.py",
    "mlp/mnist_common.py",
    "mlp/mnist_config.py",
    "cnn/cnn_common.py",
    "cnn/cnn_config.py",
    "cnn/run_cnn.py",
)


def code_hash():
    digest = hashlib.sha256()
    for name in CODE_FILES:
        digest.update((Path(__file__).resolve().parent.parent / name).read_bytes())
    return digest.hexdigest()[:16]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--dataset", choices=("mnist", "fashionmnist", "cifar10", "cifar10gray"), default="mnist")
    parser.add_argument("--init-dist", choices=("normal", "uniform"), default="normal")
    parser.add_argument("--arch", choices=tuple(ARCHS), default="base", help="network size, see cnn_config.ARCHS")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--out", type=Path, default=CNN_RESULTS_DIR)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--data-root", default=None)
    parser.add_argument("--shard", type=int, default=0, help="train runs[shard::num_shards] of the grid")
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--train-subset", type=int, default=None, help="for smoke tests")
    parser.add_argument("--batch-size", type=int, default=None, help="SGD batch size, replacing cnn_config's (100)")
    parser.add_argument("--lrs", default=None, help="comma-separated learning-rate grid, replacing cnn_config's")
    parser.add_argument("--label-noises", default=None, help="comma-separated label-noise grid, replacing cnn_config's")
    parser.add_argument("--no-max-lr", action="store_true", help="train every learning rate (ignore the arch's max_lr)")
    parser.add_argument("--u0-zero", action="store_true", help="start u at exactly 0; dh/du = 3uv, so u stays 0")
    parser.add_argument("--no-save-weights", action="store_true", help="skip <tag>_weights.safetensors")
    args = parser.parse_args()
    if not 0 <= args.shard < args.num_shards:
        parser.error("need 0 <= shard < num-shards")

    torch.set_num_threads(1)
    if args.device == "cuda":
        torch.backends.cudnn.benchmark = True  # grouped convolutions: let cuDNN pick the fastest algorithm
    cfg = dict(CNN_CONFIG, **ARCHS[args.arch], arch=args.arch, dataset=args.dataset, init_dist=args.init_dist)
    if args.epochs is not None:
        cfg["epochs"] = args.epochs
    if args.data_root is not None:
        cfg["data_root"] = args.data_root
    if args.batch_size is not None:
        cfg["batch_size"] = args.batch_size
    if args.lrs is not None:
        cfg["lrs"] = [float(t) for t in args.lrs.split(",")]
    if args.label_noises is not None:
        cfg["label_noises"] = [float(t) for t in args.label_noises.split(",")]
    if args.no_max_lr:
        cfg["max_lr"] = None
    if args.no_save_weights:
        cfg["save_weights"] = False
    if args.u0_zero:
        cfg["u_mean"], cfg["u_std"] = 0.0, 0.0
    name = args.dataset + ("_uniform" if args.init_dist == "uniform" else "") + ("" if args.arch == "base" else f"_{args.arch}")
    name += "" if cfg["batch_size"] == CNN_CONFIG["batch_size"] else f"_B{cfg['batch_size']}"
    name += "_u0" if args.u0_zero else ""
    tag = f"{name}_seed{args.seed}_E{cfg['epochs']}"
    tag += f"_shard{args.shard}of{args.num_shards}" if args.num_shards > 1 else ""
    tag += f"_N{args.train_subset}" if args.train_subset else ""
    args.out.mkdir(parents=True, exist_ok=True)
    json_path = args.out / f"{tag}.json"
    runs = cnn_runs(cfg)[args.shard :: args.num_shards]
    if json_path.exists():
        done = json.loads(json_path.read_text())
        if done["code_hash"] != code_hash():
            raise SystemExit(f"{json_path} was produced by different code; refusing to resume")
        print(f"{json_path} exists, skipping")
        return

    prob = build_cnn_problem(cfg, args.seed, cfg["epochs"], args.train_subset)
    shapes = {k: list(s) for k, s in prob["shapes"].items()}
    print(f"{tag}: runs={len(runs)} p={prob['p']} {shapes} steps={len(prob['order'])} device={args.device}", flush=True)
    t0 = time.time()
    res = train_cnn_ensemble(prob, runs, cfg, args.device, progress=True)
    elapsed = time.time() - t0
    steps = len(prob["order"])
    print(
        f"trained in {elapsed:.0f} s ({1e3 * elapsed / steps:.1f} ms/step); failed {int(res['failed'].sum())}",
        flush=True,
    )

    tensors = {f"hist_{k}": np.ascontiguousarray(v) for k, v in res["history"].items()}
    tensors |= {f"step_{k}": np.ascontiguousarray(v) for k, v in res["step_history"].items()}  # charge every few steps
    tensors["final_weight_hist"] = np.ascontiguousarray(res["final_hist"])
    tensors["final_weight_hist_edges"] = res["hist_edges"]
    save_file(tensors, args.out / f"{tag}.safetensors")
    back = load_file(args.out / f"{tag}.safetensors")
    if not all(np.array_equal(tensors[k], back[k], equal_nan=True) for k in tensors):
        raise RuntimeError("safetensors round trip changed the arrays")
    if res["final_weights"] is not None:
        # One (runs, *shape) float32 array per layer, runs in the order of meta["runs"]; written before the json, so a
        # finished cell always has its weights.
        weights = {k: np.ascontiguousarray(v) for k, v in res["final_weights"].items()}
        save_file(weights, args.out / f"{tag}_weights.safetensors")
    meta = {
        "seed": args.seed,
        "name": name,
        "network": "cnn",
        "arch": args.arch,
        "shard": args.shard,
        "num_shards": args.num_shards,
        "config": {k: v for k, v in cfg.items() if k != "data_root"},
        "layer_shapes": shapes,
        "p": prob["p"],
        "n_train": len(prob["y_train"]),
        "steps": steps,
        "device": torch.cuda.get_device_name(0) if args.device == "cuda" else "cpu",
        "torch": torch.__version__,
        "numpy": np.__version__,
        "code_hash": code_hash(),
        "seconds": elapsed,
        "runs": runs,
        "failed": res["failed"].tolist(),
        "fail_step": res["fail_step"].tolist(),
        "fail_reason": [str(x) for x in res["fail_reason"]],
    }
    tmp = json_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(meta, indent=2))
    tmp.replace(json_path)  # written last and atomically: its presence marks the cell done
    print(f"saved {tag}")


if __name__ == "__main__":
    main()
