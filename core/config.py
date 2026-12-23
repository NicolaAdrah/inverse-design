import hashlib
import json
import os
from pathlib import Path

import numpy as np

CONFIG = dict(
    n_spins=60, ratio=0.6, n_test=2048,
    teacher_seed=7, data_seed=17, init_seed=27, training_seed=7,
    a_mean=0.10, a_std=0.02, b_std=0.0,
    acquisition_noise=0.0,
    regularized_batch_size=1,
    parameterized_batch_size=1,
    vanilla_batch_size=1,
    lambdas=[0.01, 0.03, 0.05, 0.1, 0.2, 0.3, 0.6, 1],
    regularized_lrs=[0.1, 0.3, 0.6, 0.9, 1.2, 1.5, 1.8],
    regularized_fresh_noise=0.0,
    regularized_steps=300_000,
    parameterized_lrs=[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9],
    parameterized_noises=[0.0, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 1.0],
    parameterized_steps=300_000,

    vanilla_lrs=[0.1, 0.3, 0.6, 0.9, 1.2, 1.5],
    vanilla_fresh_noise=0.0,
    vanilla_steps=300_000,

    n_repeats=10,

    log_every=1000,
    ratio_window=1000,
    ratio_mode="mean_step",
    ratio_epsilon=1e-12,
    ratio_mask_small=True,
    plot_clean_train=True,
    latent_limit=20.0, weight_limit=100.0,
    hist_bins=61,
)


def _require(condition, message):
    if not condition:
        raise ValueError(f"invalid CONFIG: {message}")


def _validate(cfg):
    _require(cfg["n_spins"] >= 3 and 0 < cfg["ratio"] < 1, "n_spins >= 3 and 0 < ratio < 1")
    for key in ("regularized_batch_size", "parameterized_batch_size", "vanilla_batch_size"):
        _require(isinstance(cfg[key], int) and cfg[key] >= 0, f"{key} must be an int >= 0")
    _require(cfg["n_test"] > 0 and cfg["log_every"] > 0, "n_test and log_every must be positive")
    for key in ("regularized_lrs", "parameterized_lrs", "vanilla_lrs"):
        _require(cfg[key] and all(np.isfinite(v) and v > 0 for v in cfg[key]), f"{key} must be finite and positive")
    for key in ("lambdas", "parameterized_noises"):
        _require(cfg[key] and all(np.isfinite(v) and v >= 0 for v in cfg[key]), f"{key} must be finite and >= 0")
    _require(min(cfg["acquisition_noise"], cfg["regularized_fresh_noise"],
                 cfg["vanilla_fresh_noise"], cfg["a_std"], cfg["b_std"]) >= 0, "noises and stds must be >= 0")
    _require(min(cfg["regularized_steps"], cfg["parameterized_steps"], cfg["vanilla_steps"]) > 0, "steps must be positive")
    _require(isinstance(cfg["ratio_window"], int) and cfg["ratio_window"] >= 1, "ratio_window must be an int >= 1")
    _require(cfg["ratio_mode"] in ("mean_step", "endpoint"), "unknown ratio_mode")
    _require(np.isfinite(cfg["ratio_epsilon"]) and cfg["ratio_epsilon"] > 0, "ratio_epsilon must be finite and positive")
    _require(isinstance(cfg["n_repeats"], int) and cfg["n_repeats"] >= 1, "n_repeats must be an int >= 1")


_validate(CONFIG)

LOG_HISTORY_KEYS = (
    "step", "train_mse", "train_observed_mse", "test_mse", "D1",
    "predictor_rms", "charge_rms", "mean_abs_u", "mean_abs_v",
    "sample_u", "sample_v",
)
RATIO_HISTORY_KEYS = (
    "ratio_step", "ratio_count", "delta_charge", "delta_predictor",
    "change_ratio", "ratio_reliable",
)
HISTORY_KEYS = LOG_HISTORY_KEYS + RATIO_HISTORY_KEYS

REPO_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = Path(os.environ.get("ISING_RESULTS_DIR") or REPO_ROOT / "results")
FIGURES_DIR = RESULTS_DIR / "figures"

BEST_SETTINGS_PATH = RESULTS_DIR / "best_settings.json"
BEST_SETTINGS_FINGERPRINT_PATH = RESULTS_DIR / "best_settings.fingerprint"
PARTIAL_DIR = RESULTS_DIR / "partial"
RESULTS_JSON_PATH = RESULTS_DIR / "results.json"
WEIGHTS_PATH = RESULTS_DIR / "weights.safetensors"
HISTORIES_PATH = RESULTS_DIR / "histories.safetensors"

SEARCH_KEYS = (
    "n_spins", "ratio", "n_test", "teacher_seed", "data_seed", "init_seed", "training_seed",
    "a_mean", "a_std", "b_std", "acquisition_noise",
    "regularized_batch_size", "parameterized_batch_size", "vanilla_batch_size",
    "lambdas", "regularized_lrs", "regularized_fresh_noise", "regularized_steps",
    "parameterized_lrs", "parameterized_noises", "parameterized_steps",
    "vanilla_lrs", "vanilla_fresh_noise", "vanilla_steps",
    "latent_limit", "weight_limit",
)
NEAR_TIE_D1 = 1e-9  # two exact recoveries closer than this in D1 differ by float64 rounding only


def search_fingerprint(cfg):
    payload = json.dumps([{key: cfg[key] for key in SEARCH_KEYS}, cfg.get("rng_scheme", "legacy")], sort_keys=True)
    return hashlib.sha256(payload.encode()).hexdigest()

PLOT = dict(
    dpi=300,
    combined_size=(20, 23),
    separate_size=(7, 6),
    font_size=15,
    label_size=18,
    title_size=19,
    legend_size=12,
    line_width=0.5,
    weights_xlim=(-2.0, 2.0),  # x range of the learned-weights histogram (bestof.draw_weights); None = full range
    tick_count=4,
    mse_floor=1e-16,
    mse_axis_bottom=1e-30,
    charge_floor=1e-16,
    field_limit=2.0,
    field_grid=501,
    histogram_bins=CONFIG["hist_bins"],
)
PLOT["m2_floor"] = PLOT["charge_floor"] ** 2  # M2 is the square of the charge RMS

MODEL_COLORS = dict(
    parameterized="#0072B2",
    regularized="#D55E00",
    vanilla="#009E73",
)
CHARGE_COLOR = "#7B3294"
MODEL_LABELS = dict(parameterized="Parameterized", regularized="Regularized", vanilla="Vanilla")
MODEL_ORDER = ("parameterized", "regularized", "vanilla")
