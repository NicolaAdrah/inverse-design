# Inverse design of implicit bias

Code for the experiments of the paper
**Inverse design of implicit bias by symmetry, stochasticity and holomorphic parametrizations**.

**Authors:** Nicola Aladrah, Emanuele Ballarin, Matteo Biagetti, Alessio Ansuini, Alberto d'Onofrio, Fabio Anselmi

**Code contributions:** Nicola Aladrah ([@NicolaAdrah](https://github.com/NicolaAdrah)) Emanuele Ballarin ([@emaballarin](https://github.com/emaballarin))

## What the code does

Every experiment compares three ways of training the same model:

| Model | Idea |
|---|---|
| **Parameterized** | weights are a function of latent parameters, so SGD is implicitly biased toward binary (±1) weights |
| **Regularized** | plain weights plus a double-well penalty $(w^2-1)^2$ |
| **Vanilla** | plain weights, no penalty |

The experiments, from simplest to largest:

1. **Ising interaction recovery** (main experiment, `ising/`): recover ±1 couplings of an Ising model.
2. **Ising extras** (`ising/`): randomized seeds, Hadamard design, per-seed table, label-noise study,
   full-batch GD vs SGD (`ising/ising_supp/`).
3. **CNN** (`cnn/`): bias-free CNN on CIFAR-10.
4. **MLP** (`mlp/`): bias-free MLP, same protocol as the CNN, which reuses its data loading and analysis code.

For each, hyperparameters are chosen on a validation set, the chosen setting is retrained over several
seeds, and the scripts write tables and figures.

## Repository layout

| Folder | Contents |
|---|---|
| `core/` | shared code: config and seeds (`config.py`), training (`common.py`, `nn_common.py`), plotting helpers (`bestof.py`), MPI helpers (`mpi_pool.py`, `mpi_queue.py`) |
| `ising/` | Ising experiments: search, final run, figures, extras |
| `mlp/` | MLP experiment |
| `cnn/` | CNN experiment |
| `analysis/` | post-processing for MLP/CNN: weight tables, concentration around ±1, plots |
| `container/` | Singularity/Apptainer definition (`inverse-design-cuda.def`) |
| `env.sh` | puts every code folder on `PYTHONPATH` |
| `environment.yml` | Conda environment |

The Ising results reported in the paper are in `results_ising_noise_2057876/`. Other outputs
(`results/`, `results_*/`) and the datasets (`data/`) are not part of the repository.

## Setup

```bash
conda env create -f environment.yml
conda activate ising_ib
source env.sh            # always, from the repository root
```

Or build the container (Python 3.12, CUDA PyTorch, Open MPI, mpi4py):

```bash
singularity build container/inverse-design-cuda.sif container/inverse-design-cuda.def
```

## Datasets

The Ising experiments generate their own data. The CNN needs CIFAR-10 and the MLP example MNIST, which are not included
here. Download the ones you need from the repository root:

```bash
# MNIST
mkdir -p data/MNIST/raw
for f in train-images-idx3 train-labels-idx1 t10k-images-idx3 t10k-labels-idx1; do
    curl -fL https://ossci-datasets.s3.amazonaws.com/mnist/$f-ubyte.gz | gunzip > data/MNIST/raw/$f-ubyte
done

# CIFAR-10 (binary version, 170 MB)
mkdir -p data
curl -fL https://www.cs.toronto.edu/~kriz/cifar-10-binary.tar.gz | tar xz -C data
```

This creates `data/MNIST/raw/` and `data/cifar-10-batches-bin/`, where the scripts look for them.

## Run: Ising (main experiment)

These commands repeat the run reported in the paper. Run them from the repository root, in this order:

```bash
export ISING_RESULTS_DIR=$PWD/results_ising      # output folder; keeps the published results untouched

# 1. hyperparameter search, selected on validation error over randomized seeds
python ising/search_best_settings.py --protocol randomized --reps 10 --noise-all --baseline-noises 0 0.2 0.4 0.6 0.8
# 2. retrain the selected settings 10 times -> results.json, weights.safetensors, histories.safetensors
python ising/run_final_experiment.py
# 3. figures -> figures/
python ising/make_figures.py
# 4. table over 10 seed choices -> seed_table/
python ising/ising_seed_table.py

unset ISING_RESULTS_DIR
```

The search is long, so run steps 1, 2 and 4 with MPI (needs `mpi4py`, included in the container; rank 0 only hands out work):

```bash
mpirun -n <ranks> -x OMP_NUM_THREADS=1 -x PYTHONPATH -x ISING_RESULTS_DIR python ising/<script>.py <options>
```

Results are identical for any number of ranks; without `mpi4py` the scripts run serially.

## Run: other Ising experiments

```bash
# Full-batch GD vs SGD (reads the SGD runs from results_ising_noise_2057876/); steps 1-3 can use MPI too
python ising/ising_supp/gd_vs_sgd.py --out results_ising_gd search --arm gd
python ising/ising_supp/gd_vs_sgd.py --out results_ising_gd search --arm gdnoise
python ising/ising_supp/gd_vs_sgd.py --out results_ising_gd final
python ising/ising_supp/gd_vs_sgd.py --out results_ising_gd figures
```

The scripts below read the selected settings from `$ISING_RESULTS_DIR`, so first run
`export ISING_RESULTS_DIR=$PWD/results_ising_noise_2057876`. Extra seeds and the Hadamard parametrization: `ising/run_ising_extra.py` and `ising/run_ising_hadamard.py`,
then the matching `ising/analyse_ising_*.py`.

## Run: neural networks (GPU)

```bash
# MLP on MNIST
for seed in 0 1 2 3 4; do
    python mlp/run_mnist.py --seed $seed --dataset mnist --epochs 20 --out results_mlp/raw
done
python mlp/analyse_mnist.py --name mnist --epochs 20 --results results_mlp/raw --out results_mlp/summary

# CNN on CIFAR-10 (batch size 50): the run behind the saved weights
for seed in 0 1 2; do
    python cnn/run_cnn.py --seed $seed --dataset cifar10 --arch wide --epochs 100 --batch-size 50 \
        --lrs 0.0001,0.001,0.01,0.1,1,3,10,30,100 --out results_cnn_B50/raw
done
python cnn/analyse_cnn.py --name cifar10_wide_B50 --epochs 100 --seeds 0,1,2 \
    --results results_cnn_B50/raw --out results_cnn_B50/summary
python analysis/weights_table.py results_cnn_B50/summary
python analysis/diagnose_concentration.py --name cifar10_wide_B50 --epochs 100 --seeds 0,1,2 \
    --raw results_cnn_B50/raw --summary results_cnn_B50/summary
```

The paper's CNN study with u fixed at 0 uses the same network, data, batch size, epochs and seeds; it is run by adding
`--u0-zero` to `cnn/run_cnn.py`, with learning rates 1, 3, 10, 30, 100, 300 (the default grid).

Each script lists its options (batch size, learning rates, shards, ...) with `--help`.

## Run with SLURM

Templates for the two main experiments, using the container. Replace `<...>` with your cluster's values and
submit from the repository root, after `mkdir -p logs`.

**Ising** (CPU, MPI), `ising.sbatch`:

```bash
#!/bin/bash
#SBATCH --job-name=ising
#SBATCH --partition=<cpu-partition>
#SBATCH --account=<account>
#SBATCH --nodes=1
#SBATCH --ntasks=128
#SBATCH --cpus-per-task=1
#SBATCH --mem-per-cpu=2G
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x_%j.out
set -euo pipefail
source env.sh
export OMP_NUM_THREADS=1 PYTHONNOUSERSITE=1
export ISING_RESULTS_DIR=$PWD/results_ising_$SLURM_JOB_ID    # keeps the published results untouched
export PRTE_MCA_plm=ssh PRTE_MCA_plm_ssh_agent=false         # Open MPI inside the container, one node
export OMPI_MCA_pml=ob1 OMPI_MCA_btl=self,sm OMPI_MCA_osc=^ucx
RUN="singularity exec --bind $PWD container/inverse-design-cuda.sif"

$RUN mpirun -n $SLURM_NTASKS python ising/search_best_settings.py \
    --protocol randomized --reps 10 --noise-all --baseline-noises 0 0.2 0.4 0.6 0.8
$RUN mpirun -n $SLURM_NTASKS python ising/run_final_experiment.py
$RUN python ising/make_figures.py
$RUN mpirun -n $SLURM_NTASKS python ising/ising_seed_table.py
```

**CNN on CIFAR-10, batch size 50** (GPU), `cnn.sbatch`. Each array task trains half of the grid for one seed:

```bash
#!/bin/bash
#SBATCH --job-name=cnn_B50
#SBATCH --partition=<gpu-partition>
#SBATCH --account=<account>
#SBATCH --array=0-5
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x_%A_%a.out
set -euo pipefail
source env.sh
export PYTHONNOUSERSITE=1
RUN="singularity exec --nv --bind $PWD container/inverse-design-cuda.sif"

$RUN python cnn/run_cnn.py --seed $((SLURM_ARRAY_TASK_ID / 2)) --shard $((SLURM_ARRAY_TASK_ID % 2)) --num-shards 2 \
    --dataset cifar10 --arch wide --epochs 100 --batch-size 50 \
    --lrs 0.0001,0.001,0.01,0.1,1,3,10,30,100 --out results_cnn_B50/raw
```

Each task took 1.2 h on an H100 and 2.3 h on an A100 (40 GB). When all six are done, run the three analysis
commands of the CNN section above (the last one needs a GPU).

## Saved weights

The weights are provided as `.safetensors`, so the results can be checked without training.

| Experiment | File | Contents |
|---|---|---|
| Ising | `results_ising_noise_2057876/weights.safetensors` (in this repository) | `teacher` (1770 couplings); `parameterized`, `regularized`, `vanilla` (10 repeats × 1770) |
| CNN, CIFAR-10, batch size 50 | `cifar10_wide_B50_raw.tar` (2.0 GB, on Zenodo) | layers `K1`-`K4`, `W5` in `*_weights.safetensors`; first axis = grid setting, in the order of `runs` in the matching `.json` |

The CNN weights are too large for GitHub. Download them from [Zenodo (doi:10.5281/zenodo.25564571)](https://doi.org/10.5281/zenodo.25564571).

**Ising.** Redraw the figures from the saved weights:

```bash
ISING_RESULTS_DIR=$PWD/results_ising_noise_2057876 python ising/make_figures.py
```

or load them directly:

```python
import numpy as np
from safetensors.numpy import load_file

w = load_file("results_ising_noise_2057876/weights.safetensors")
for model in ("parameterized", "regularized", "vanilla"):
    print(model, "sign accuracy:", np.mean(np.sign(w[model]) == np.sign(w["teacher"])))
```

Expected: 1.0 for the parameterized and regularized models, 0.888 for vanilla. Selected settings:

| Model | Learning rate | Label noise | λ |
|---|---|---|---|
| Parameterized | 0.9 | 0.4 | - |
| Regularized | 1.8 | 0 | 0.1 |
| Vanilla | 1.5 | 0 | - |

**CNN.** Unpack the downloaded archive:

```bash
mkdir -p results_cnn_B50
tar xf cifar10_wide_B50_raw.tar -C results_cnn_B50
```

then run the three analysis commands of the CNN section above. They select the best setting of each model,
write the tables and figures, and re-evaluate the saved networks. Expected test accuracy (mean over 3 seeds):

| Model | Selected setting | Trained weights | Weights rounded to ±1 |
|---|---|---|---|
| Parameterized | lr 30, label noise 0.4 | 66.7% | 64.4% |
| Regularized | lr 10, λ 0.01 | 66.8% | 35.9% |
| Vanilla | lr 10 | 66.8% | 29.2% |

## Reproducibility

All seeds are fixed in `core/config.py` (Ising) and in `mlp/mnist_config.py` and `cnn/cnn_config.py`:

- `teacher_seed`: target weights
- `data_seed`: dataset sample
- `init_seed`: initial weights
- `training_seed`: SGD noise

The Ising experiments train in float64; results can still differ at rounding level across machines and library builds.
The neural networks train in float32 on GPU, where rounding differences grow during training: repeating a CNN run on
another GPU changed the final test accuracy by 0.6 points on average (up to about 4). When two settings are nearly tied
on validation accuracy, a rerun can therefore select the other one.

## License

Released under the [MIT License](LICENSE).
