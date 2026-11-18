"""A dynamic MPI task farm for the independent training runs, with a serial fallback.

Launch any script that uses it as, e.g.
    mpirun -n 11 -x OMP_NUM_THREADS=1 python search_best_settings.py
Rank 0 only hands out work and collects results (it sleeps between messages, so it costs almost no CPU);
ranks 1..n-1 each train one run at a time. Without mpi4py, or with one rank, everything runs serially in-process.

Every rank must build the same task list in the same order: only task indices travel over MPI, results come back
pickled. Each run is trained by the unchanged common.train with its own seeds, so the numbers do not depend on the
number of ranks or on which rank trained what.
"""

import os
import sys
import time
import traceback

try:
    from mpi4py import MPI
except ImportError:  # serial fallback
    MPI = None

COMM = MPI.COMM_WORLD if MPI is not None else None
RANK = COMM.Get_rank() if COMM is not None else 0
SIZE = COMM.Get_size() if COMM is not None else 1
PARALLEL = SIZE > 1

_TASK, _STOP, _RESULT, _FAILED = 1, 2, 3, 4
_POLL_SECONDS = 0.02

if PARALLEL:
    # One core per rank: keep torch / BLAS from spawning threads that would fight over the cores.
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    import torch

    torch.set_num_threads(1)


def is_root():
    return RANK == 0


def log(*args):
    if is_root():
        print(*args, flush=True)


def run_tasks(fn, tasks, cost=None, on_result=None):
    """Returns [fn(t) for t in tasks] on rank 0 and None on the workers.

    cost(task) -> number: the costliest tasks are handed out first (better load balance); results keep task order.
    on_result(index, result) is called on rank 0 as each result arrives, in arrival order.
    fn must not raise for expected failures: return them as part of the result. An unexpected exception on any rank
    aborts the whole job with its traceback.
    """
    if not PARALLEL:
        results = []
        for i, task in enumerate(tasks):
            results.append(fn(task))
            if on_result is not None:
                on_result(i, results[-1])
        return results
    order = sorted(range(len(tasks)), key=lambda i: -cost(tasks[i])) if cost is not None else list(range(len(tasks)))
    if is_root():
        return _manage(tasks, order, on_result)
    _work(fn, tasks)
    return None


def _manage(tasks, order, on_result):
    results, pending, busy = [None] * len(tasks), list(reversed(order)), 0
    status = MPI.Status()
    for worker in range(1, SIZE):
        if pending:
            COMM.send(pending.pop(), dest=worker, tag=_TASK)
            busy += 1
        else:
            COMM.send(None, dest=worker, tag=_STOP)
    while busy:
        while not COMM.Iprobe(source=MPI.ANY_SOURCE, tag=MPI.ANY_TAG, status=status):
            time.sleep(_POLL_SECONDS)  # OpenMPI's blocking recv spins; this keeps rank 0 off the CPU
        worker, tag = status.Get_source(), status.Get_tag()
        message = COMM.recv(source=worker, tag=tag)
        if tag == _FAILED:
            sys.stderr.write(f"rank {worker} failed:\n{message}\n")
            sys.stderr.flush()
            COMM.Abort(1)
        index, result = message
        results[index] = result
        if pending:
            COMM.send(pending.pop(), dest=worker, tag=_TASK)
        else:
            COMM.send(None, dest=worker, tag=_STOP)
            busy -= 1
        if on_result is not None:
            on_result(index, result)
    return results


def _work(fn, tasks):
    status = MPI.Status()
    while True:
        index = COMM.recv(source=0, tag=MPI.ANY_TAG, status=status)
        if status.Get_tag() == _STOP:
            return
        try:
            result = fn(tasks[index])
        except BaseException:
            COMM.send(f"task {index}: {tasks[index]!r}\n{traceback.format_exc()}", dest=0, tag=_FAILED)
            time.sleep(60)  # rank 0 aborts the job
            raise
        COMM.send((index, result), dest=0, tag=_RESULT)
