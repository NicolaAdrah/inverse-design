from pathlib import Path

NN_CONFIG = {
    "n_in": 48,
    "width": 24,  # h_1 = h_2; p = n_in * width + width**2 + width = 1752 (Ising: d = 1770)
    "train_ratio": 0.6,
    "n_val": 2048,
    "n_test": 2048,
    "master_seed": 20261107,
    "init_std": 0.1,
    "init_clip": 0.9,
    "u_mean": 0.10,
    "u_std": 0.02,
    "steps": 300_000,
    "log_every": 1000,
    "check_every": 100,
    # One grid for every student, as in the Ising comparison.
    "lrs": [0.01, 0.03, 0.1, 0.3, 0.6, 0.9, 1.2],
    "sigmas": [0.0, 0.1, 0.3, 0.6, 0.8, 1.0, 1.5, 2.0, 3.0],
    "lambdas": [0.0, 0.01, 0.1, 0.3, 0.6, 1.0, 3.0, 10.0],
    "latent_limit": 20.0,
    "weight_limit": 100.0,
    "near_tols": (1e-2, 1e-1),
}

MODELS = ("parameterized", "regularized", "vanilla")
MODES = ("init", "all")  # init: new init and training streams on one problem; all: a new teacher and data as well
N_REPS = 20
NN_RESULTS_DIR = Path(__file__).resolve().parent / "results_nn"


def nn_settings(cfg):
    settings = []
    for model in MODELS:
        lams = cfg["lambdas"] if model == "regularized" else [0.0]
        settings += [
            {"model": model, "lr": lr, "sigma": sigma, "lam": lam}
            for lr in cfg["lrs"]
            for sigma in cfg["sigmas"]
            for lam in lams
        ]
    return settings


def randomisations(reps):
    # (mode, replicate, seed of the init and training streams, seed of the teacher and data).
    return [
        (mode, rep, *((10_000 + rep, 0) if mode == "init" else (rep, rep))) for mode in MODES for rep in range(reps)
    ]
