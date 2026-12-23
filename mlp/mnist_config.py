from pathlib import Path

MNIST_CONFIG = {
    "hidden": 512,  # bias-free MLP with two hidden layers of this width
    "n_val": 10000,  # held out from the training images, fixed across seeds
    "batch_size": 100,
    "epochs": 20,  # FashionMNIST and CIFAR-10: 100, through --epochs
    "master_seed": 20261107,
    "init_std": 0.5,
    "init_clip": 0.9,
    "init_dist": "normal",  # "normal": N(0, init_std^2) truncated at init_clip; "uniform": U(-1, 1)
    "u_mean": 0.10,
    "u_std": 0.02,
    # One grid for every student and dataset, as in the Ising comparison.
    "lrs": [1.0, 3.0, 10.0, 30.0, 100.0, 300.0],
    "label_noises": [0.0, 0.2, 0.4],
    "lambdas": [0.01, 0.1, 1.0, 10.0],
    "latent_limit": 1e3,  # generous: single weights legitimately grow large (w is cubic in v)
    "weight_limit": 1e6,  # every stop records its reason
    "check_every": 50,
    "eval_chunk": 2000,
    "near_tols": (1e-2, 1e-1),
    "data_root": "data",
    "save_weights": True,  # final weights of every run in <tag>_weights.safetensors (diagnose_concentration.py)
}

MODELS = ("parameterized", "parameterized_u0", "regularized", "vanilla")
N_SEEDS = 5
MNIST_RESULTS_DIR = Path(__file__).resolve().parent.parent / "results_mnist"


def mnist_runs(cfg):
    runs = []
    for model in MODELS:
        lams = cfg["lambdas"] if model == "regularized" else [0.0]
        runs += [
            {"model": model, "lr": lr, "rho": rho, "lam": lam}
            for lam in lams
            for lr in cfg["lrs"]
            for rho in cfg["label_noises"]
        ]
    return runs
