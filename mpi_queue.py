"""Runs the shell commands listed in a file (one per line) across MPI ranks, a few at a time per node.

    mpirun -n 41 -x OMP_NUM_THREADS=1 python mpi_queue.py commands.txt
Rank 0 hands out the lines, ranks 1..n-1 each run one command at a time. Exits non-zero if any command failed.
This replaces `xargs -P` when the work should span several nodes of a cluster (e.g. the `extra` stage).
"""

import subprocess
import sys

from mpi_pool import SIZE, is_root, log, run_tasks


def run(command):
    return subprocess.run(command, shell=True).returncode


def main():
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    with open(sys.argv[1]) as handle:
        commands = [line.strip() for line in handle if line.strip()]
    log(f"{len(commands)} commands on {max(SIZE - 1, 1)} worker(s)")

    def report(index, code):
        if code != 0:
            print(f"FAILED ({code}): {commands[index]}", flush=True)

    codes = run_tasks(run, commands, on_result=report)
    if is_root():
        failed = sum(code != 0 for code in codes)
        log(f"{len(commands) - failed}/{len(commands)} commands succeeded")
        sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
