#!/usr/bin/env bash
# Template SLURM job for the CPU/MPI pipeline. Adapt partition, modules and the conda env to your cluster.
# Submit: sbatch slurm_mpi.sh            (paper protocol: search, then final experiment)
#         sbatch slurm_mpi.sh randomized (randomized-protocol search: 28 candidates x 40 runs)
# One MPI rank per core; rank 0 only dispatches, so request one task more than the workers you want.
#SBATCH --job-name=ising-mpi
#SBATCH --nodes=2
#SBATCH --ntasks=65
#SBATCH --cpus-per-task=1
#SBATCH --time=04:00:00
#SBATCH --output=ising-mpi-%j.log
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"

module load openmpi/5.0.10          # the same MPI that mpi4py was built against
source activate ising_ib            # or: conda activate ising_ib
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MPLBACKEND=Agg

RUN="mpirun -n $SLURM_NTASKS -x OMP_NUM_THREADS -x MKL_NUM_THREADS -x OPENBLAS_NUM_THREADS"
[ -n "${ISING_RESULTS_DIR:-}" ] && RUN="$RUN -x ISING_RESULTS_DIR"   # srun --mpi=pmix also works where configured

if [ "${1:-paper}" = randomized ]; then
    $RUN python search_best_settings.py --protocol randomized
else
    $RUN python search_best_settings.py
    $RUN python run_final_experiment.py
fi
