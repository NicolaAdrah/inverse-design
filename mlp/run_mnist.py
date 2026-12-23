import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
from safetensors.numpy import load_file
from safetensors.numpy import save_file

from mnist_common import build_mnist_problem
from mnist_common import layer_shapes
from mnist_common import train_mnist_ensemble
from mnist_config import MNIST_CONFIG
from mnist_config import MNIST_RESULTS_DIR
from mnist_config import mnist_runs

CODE_FILES = ("core/common.py", "core/config.py", "core/nn_common.py", "mlp/mnist_common.py", "mlp/mnist_config.py", "mlp/run_mnist.py")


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
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--out", type=Path, default=MNIST_RESULTS_DIR)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--data-root", default=None)
    parser.add_argument("--shard", type=int, default=0, help="train runs[shard::num_shards] of the grid")
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--train-subset", type=int, default=None, help="for smoke tests")
    parser.add_argument("--batch-size", type=int, default=None, help="SGD batch size, replacing mnist_config's (100)")
    parser.add_argument("--no-save-weights", action="store_true", help="skip <tag>_weights.safetensors")
    args = parser.parse_args()
    if not 0 <= args.shard < args.num_shards:
        parser.error("need 0 <= shard < num-shards")

    torch.set_num_threads(1)
    cfg = dict(MNIST_CONFIG, dataset=args.dataset, init_dist=args.init_dist)
    if args.epochs is not None:
        cfg["epochs"] = args.epochs
    if args.data_root is not None:
        cfg["data_root"] = args.data_root
    if args.batch_size is not None:
        cfg["batch_size"] = args.batch_size
    if args.no_save_weights:
        cfg["save_weights"] = False
    name = args.dataset + ("_uniform" if args.init_dist == "uniform" else "")
    name += "" if cfg["batch_size"] == MNIST_CONFIG["batch_size"] else f"_B{cfg['batch_size']}"
    tag = f"{name}_seed{args.seed}_E{cfg['epochs']}"
    tag += f"_shard{args.shard}of{args.num_shards}" if args.num_shards > 1 else ""
    tag += f"_N{args.train_subset}" if args.train_subset else ""
    args.out.mkdir(parents=True, exist_ok=True)
    json_path = args.out / f"{tag}.json"
    runs = mnist_runs(cfg)[args.shard :: args.num_shards]
    if json_path.exists():
        done = json.loads(json_path.read_text())
        if done["code_hash"] != code_hash():
            raise SystemExit(f"{json_path} was produced by different code; refusing to resume")
        print(f"{json_path} exists, skipping")
        return

    prob = build_mnist_problem(cfg, args.seed, cfg["epochs"], args.train_subset)
    print(f"{tag}: runs={len(runs)} p={prob['p']} steps={len(prob['order'])} device={args.device}", flush=True)
    t0 = time.time()
    res = train_mnist_ensemble(prob, runs, cfg, args.device, progress=False)
    elapsed = time.time() - t0
    steps = len(prob["order"])
    print(
        f"trained in {elapsed:.0f} s ({1e3 * elapsed / steps:.1f} ms/step); failed {int(res['failed'].sum())}",
        flush=True,
    )

    tensors = {f"hist_{k}": np.ascontiguousarray(v) for k, v in res["history"].items()}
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
        "network": "mlp",
        "shard": args.shard,
        "num_shards": args.num_shards,
        "config": {k: v for k, v in cfg.items() if k != "data_root"},
        "layer_shapes": {k: list(v) for k, v in layer_shapes(cfg["hidden"], prob["n_in"]).items()},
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
