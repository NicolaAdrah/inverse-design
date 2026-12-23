from pathlib import Path

from mnist_config import MNIST_CONFIG

# Same protocol as the MLP experiment (mnist_config.py): data split, batch size, epochs, initialisation, grid and
# stopping rules. Only the network differs: a bias-free CNN instead of the bias-free MLP.
CNN_CONFIG = dict(
    MNIST_CONFIG,
    # 3x3 convolutions, padding 1, the first with stride 1 and the others with stride 2 (downsampling without pooling,
    # so every layer is a plain weighted sum and the fan-in scales stay exact), then a linear read-out to 10 classes.
    # MNIST 1x28x28 -> 32x28x28 -> 64x14x14 -> 64x7x7 -> 10; CIFAR-10 3x32x32 -> ... -> 64x8x8 -> 10.
    channels=(32, 64, 64),
    strides=(1, 2, 2),
    kernel=3,
    eval_chunk=250,  # the activations of every run are held at once: (chunk, runs * channels, H, W)
    charge_every=50,  # SGD steps between two measurements of the charge (parametrized runs; no evaluation pass)
    save_weights=True,  # final weights of every run in <tag>_weights.safetensors (diagnose_concentration.py)
)

# Architectures, chosen by run_cnn.py --arch; each overrides the matching CNN_CONFIG entries.
#   base: the network above, 97,120 weights on CIFAR-10 (42% of them in the read-out).
#   wide: ~10x the weights of base on CIFAR-10 (1,001,152 = 10.3x). One more stride-2 convolution (8x8 -> 4x4) keeps
#         the read-out at 10 x 4096, so the extra weights all go into the convolutions:
#         3x32x32 -> 64x32x32 -> 128x16x16 -> 256x8x8 -> 256x4x4 -> 10
#         K1 1,728 | K2 73,728 | K3 294,912 | K4 589,824 | W5 40,960
#   wider / widest: the wide network with every layer 1.5x / 2x wider (same depth and strides), on CIFAR-10:
#         wider  3x32x32 -> 96x32x32 -> 192x16x16 -> 384x8x8 -> 384x4x4 -> 10    2,220,576 weights (2.22x wide)
#                K1 2,592 | K2 165,888 | K3 663,552 | K4 1,327,104 | W5 61,440
#         widest 3x32x32 -> 128x32x32 -> 256x16x16 -> 512x8x8 -> 512x4x4 -> 10   3,919,232 weights (3.91x wide)
#                K1 3,456 | K2 294,912 | K3 1,179,648 | K4 2,359,296 | W5 81,920
#         The activations of all runs of a piece sit on one GPU, so these use a smaller evaluation chunk.
#         max_lr drops the learning rates that diverged for every seed on CIFAR-10 base and wide (eta = 300 for all
#         models, eta = 100 for parametrized): 87 of the 108 runs per seed are left, the rest of the grid unchanged.
MAX_LR = dict(parameterized=30.0, regularized=100.0, vanilla=100.0)
ARCHS = {
    "base": dict(channels=(32, 64, 64), strides=(1, 2, 2), eval_chunk=250),
    "wide": dict(channels=(64, 128, 256, 256), strides=(1, 2, 2, 2), eval_chunk=100),  # first layer is 2x wider
    "wider": dict(channels=(96, 192, 384, 384), strides=(1, 2, 2, 2), eval_chunk=50, max_lr=MAX_LR),
    "widest": dict(channels=(128, 256, 512, 512), strides=(1, 2, 2, 2), eval_chunk=50, max_lr=MAX_LR),
}

MODELS = ("parameterized", "regularized", "vanilla")
N_SEEDS = 5
CNN_RESULTS_DIR = Path(__file__).resolve().parent.parent / "results_cnn"


def cnn_runs(cfg):
    # The full grid, without the learning rates above cfg["max_lr"][model] when the architecture sets one.
    runs = []
    for model in MODELS:
        lams = cfg["lambdas"] if model == "regularized" else [0.0]
        max_lr = (cfg.get("max_lr") or {}).get(model, float("inf"))
        runs += [
            {"model": model, "lr": lr, "rho": rho, "lam": lam}
            for lam in lams
            for lr in cfg["lrs"]
            if lr <= max_lr
            for rho in cfg["label_noises"]
        ]
    return runs
