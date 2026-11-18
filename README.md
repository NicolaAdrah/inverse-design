# Ising Interaction Recovery

This repository contains the source code for the empirical experiments detailed in the paper:
**Inverse design of implicit bias by symmetry, stochasticity and holomorphic parametrizations**.

The code models the recovery of Ising interactions using three distinct approaches:
- **Parameterized Model**
- **Regularized Model** (Double-well penalty: $(w^2 - 1)^2$)
- **Vanilla Regression** (Unregularized)

The codebase relies on fixed pseudo-random number generator (PRNG) seeds for data generation, teacher network initialization, model initialization, and training noise. All configurable parameters (including seeds) are located in `config.py`.

## Requirements

You can easily set up the required environment using [Conda](https://docs.conda.io/en/latest/). We provide an `environment.yml` file with all dependencies.

```bash
conda env create -f environment.yml
conda activate ising_ib
```

## Running the Experiments

The experimental pipeline is divided into three consecutive steps. You must run them in the following order:

### 1. Hyperparameter Search
Run the grid search to find the optimal hyperparameters for each of the three models based on the configurations specified in `config.py`. 

```bash
python search_best_settings.py
```
This script evaluates different combinations of learning rates, noise levels, and regularization strengths. It saves the search history in `results/*_search.json` and the selected configurations in `results/best_settings.json`.

### 2. Final Training & Evaluation
Once the optimal hyperparameters are found, run the final experiment. This will train each model multiple times (defined by `n_repeats` in `config.py`) to estimate the mean and standard deviation of the recovery metrics.

```bash
python run_final_experiment.py
```
This script will output performance metrics to the console and save the trained weights, learning trajectories (histories), and final summary metrics to `results/`.

### 3. Generate Figures
Finally, you can recreate the figures presented in the paper using the saved outputs from the final evaluation.

```bash
python make_figures.py
```
The figures will be saved in `results/figures/` in both PDF and PNG formats, visually comparing the parameterized model against the regularized and vanilla baselines.

## Running in Parallel with MPI

`search_best_settings.py`, `run_final_experiment.py` and `mpi_queue.py` spread their independent training runs over MPI ranks
(`mpi_pool.py`): rank 0 hands out runs, every other rank trains one run at a time. The output files are byte-identical to
a serial run for any number of ranks. Without `mpi4py`, or with one rank, the scripts run serially as before.

Install `mpi4py` against the MPI you launch with (on a cluster, load its MPI module first):

```bash
MPICC=$(which mpicc) python -m pip install --no-binary=mpi4py mpi4py
```

Run with one more rank than the workers you want (rank 0 sleeps between messages):

```bash
mpirun -n 11 -x OMP_NUM_THREADS=1 python search_best_settings.py
mpirun -n 11 -x OMP_NUM_THREADS=1 python run_final_experiment.py
mpirun -n 65 -x OMP_NUM_THREADS=1 python search_best_settings.py --protocol randomized
```

Every run is a 300k-step SGD trajectory, so the paper-protocol search gains nothing beyond 28 workers (one per candidate)
and the final experiment nothing beyond 30; the randomized search has 1120 runs and scales to hundreds of cores.
Interrupted randomized searches and final experiments resume from their cached runs. `slurm_mpi.sh` is a SLURM template,
and `MPIRUN="mpirun -n K" ./run_experiments.sh extra` spreads the `extra` stage over several nodes through `mpi_queue.py`.

## Note on Reproducibility

All seeds are explicitly set in `config.py`, which fixes the problem instance and the sequence of random draws; float64 trajectories can still differ at rounding level between machines and library builds:
- `teacher_seed`: Used for generating the target parameters (w*).
- `data_seed`: Used to sample the dataset.
- `init_seed`: Controls the initial weights of the networks.
- `training_seed`: Sets the base seed for stochastic training dynamics (e.g., stochastic noise).