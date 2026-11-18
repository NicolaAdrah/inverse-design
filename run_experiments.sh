#!/usr/bin/env bash
# Trains every additional experiment and writes its results under results/. One process per GPU, resumable.
# Usage: GPUS=0,1,2,3 DATA_ROOT=/path/to/datasets [PYTHON=python] [RAW=.] ./run_experiments.sh [stage ...]
# Stages: ising extra nn images analyse (default: all, in this order); images runs every dataset in one queue.
# Optional MPIRUN="mpirun -n K ..." spreads the CPU-only `extra` stage over K-1 MPI workers (see mpi_queue.py).
# DATA_ROOT holds MNIST/raw, FashionMNIST/raw and cifar-10-batches-bin. Raw outputs go to $RAW/results_*.
set -euo pipefail
cd "$(dirname "$0")"
PYTHON="${PYTHON:-python}"
RAW="${RAW:-.}"
SEEDS="${SEEDS:-0 1 2 3 4}"
: "${GPUS:?GPUS must list the GPUs to use, e.g. 0,1,2,3}"
export GPUS OMP_NUM_THREADS=1 MPLBACKEND=Agg
IFS=',' read -ra GPU_LIST <<< "$GPUS"
NG="${#GPU_LIST[@]}"
STAGES=("$@")
if [ "${#STAGES[@]}" -eq 0 ]; then STAGES=(ising extra nn images analyse); fi

queue() {
    # Runs each line of stdin as a command, one at a time per GPU, with that GPU selected; fails if any command fails.
    xargs -P "$NG" -d '\n' -I CMD --process-slot-var=SLOT bash -c \
        'export CUDA_VISIBLE_DEVICES="$(cut -d, -f"$((SLOT + 1))" <<< "$GPUS")"; CMD'
}

ising() {
    local n=$((NG > 1 ? NG : 1))
    for model in binary binary_u0 vanilla; do
        echo "$PYTHON run_ising_hadamard.py --model $model --out $RAW/results_ising_hadamard"
    done
    for model in hadamard regularized; do
        for ((k = 0; k < n; k++)); do
            echo "$PYTHON run_ising_hadamard.py --model $model --shard $k --num-shards $n --out $RAW/results_ising_hadamard"
        done
    done
}

extra() {
    # The paper's selected settings through the paper's own trainer, on the same randomisations.
    for ((rep = 0; rep < 10; rep++)); do
        echo "--variant parameterized --seed-mode init --rep $rep"
        for variant in parameterized regularized vanilla; do
            for mode in all initw allw; do
                echo "--variant $variant --seed-mode $mode --rep $rep"
            done
        done
        for cell in "parameterized --sigma 0" "parameterized --sigma 0.6" "parameterized_u0 --sigma 0" \
            "parameterized_u0 --sigma 0.6" "regularized --sigma 0.6" "vanilla --sigma 0.6"; do
            echo "--variant $cell --seed-mode paper --rep $rep"
        done
    done
}

nn() {
    for ((k = 0; k < NG; k++)); do
        echo "$PYTHON run_nn_teacher_student.py --shard $k --num-shards $NG --out $RAW/results_nn"
    done
}

image_cells() {
    # dataset, init distribution, epochs, shards per seed (the widest inputs do not fit one GPU in one piece)
    for s in $SEEDS; do
        for ((k = 0; k < $4; k++)); do
            echo "$PYTHON run_mnist.py --seed $s --dataset $1 --init-dist $2 --epochs $3 --shard $k --num-shards $4 --data-root $DATA_ROOT --out $RAW/results_mnist"
        done
    done
}

for stage in "${STAGES[@]}"; do
    echo "=== $stage: $(date -Iseconds)"
    case "$stage" in
        ising) ising | queue ;;
        extra)
            if [ -n "${MPIRUN:-}" ]; then
                # Across the nodes of an MPI allocation, e.g. MPIRUN="mpirun -n 65 -x OMP_NUM_THREADS=1".
                extra | sed "s|^|$PYTHON run_ising_extra.py |; s|\$| --out $RAW/results_ising_extra|" > "$RAW/extra_commands.txt"
                $MPIRUN "$PYTHON" mpi_queue.py "$RAW/extra_commands.txt"
            else
                extra | xargs -P "${CPU_PARALLEL:-$(nproc)}" -d '\n' -I CELL bash -c "$PYTHON run_ising_extra.py CELL --out $RAW/results_ising_extra"
            fi
            ;;
        nn) nn | queue ;;
        images)
            {
                image_cells mnist normal 20 1
                image_cells mnist uniform 20 1
                image_cells fashionmnist normal 100 1
                image_cells cifar10gray normal 100 2
                image_cells cifar10 normal 100 2
            } | queue
            ;;
        analyse)
            "$PYTHON" analyse_ising_hadamard.py --input "$RAW/results_ising_hadamard"
            "$PYTHON" analyse_ising_extra.py --results "$RAW/results_ising_extra"
            "$PYTHON" analyse_nn_teacher_student.py --results "$RAW/results_nn"
            for spec in mnist:20 mnist_uniform:20 fashionmnist:100 cifar10:100 cifar10gray:100; do
                "$PYTHON" analyse_mnist.py --name "${spec%:*}" --epochs "${spec#*:}" --results "$RAW/results_mnist" --seeds "${SEEDS// /,}"
            done
            "$PYTHON" make_summary_figures.py
            ;;
        *) echo "unknown stage $stage" >&2; exit 2 ;;
    esac
done
echo "=== done: $(date -Iseconds)"
