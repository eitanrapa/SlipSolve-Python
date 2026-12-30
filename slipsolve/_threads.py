"""The threads of the package: the compiled kernels (`slipsolve._tde_numba`) and independent pieces of work.

The kernels release the GIL, so blocks of triangles or observation points run side by side. One pool is shared by every
caller, however the call was reached (a thread of the geometry search, the topography assembly, the main thread), so the
kernels never run more threads than the machine has cores for them.

Independent pieces of work (curvature families, noise fits of tracks, rectangles being refined) run side by side on
their own threads (`map_parallel`), with the BLAS libraries limited to their share of the cores meanwhile, so that
the two levels do not crowd each other.

The thread count is `thread_count`'s: `SLIPSOLVE_THREADS`, else `OMP_NUM_THREADS`, else the cores this process may run
on. A worker process (`workers=`) runs on one thread: the processes are the parallelism there.
"""

import contextlib
import multiprocessing
import os
import threading
from concurrent.futures import ThreadPoolExecutor

try:
    from threadpoolctl import threadpool_limits
except ImportError:                                            # BLAS keeps its own setting then
    threadpool_limits = None

#: Below this many element-point pairs a call runs on the caller's thread: handing it out costs more than it saves.
SERIAL_BELOW = 4000
#: Blocks per thread: finer than one each, so a slow core (or a slow block) does not hold up the rest.
BLOCKS_PER_THREAD = 4

_pool = None
_pool_size = 0
_lock = threading.Lock()
_worker = threading.local()
_blas_lock = threading.Lock()
_blas_users = 0                 # `shared_blas` blocks now open, on any thread
_blas_limit = None              # what the first of them set, for the last to undo


def thread_count():
    """How many threads to use: `SLIPSOLVE_THREADS`; else one in a worker process, whose pool is the parallelism; else
    `OMP_NUM_THREADS`; else the cores this process may run on."""
    def asked(name):
        value = os.environ.get(name, "").split(",")[0].strip()
        return int(value) if value.isdigit() else 0

    if asked("SLIPSOLVE_THREADS"):
        return asked("SLIPSOLVE_THREADS")
    if multiprocessing.parent_process() is not None:
        return 1
    if asked("OMP_NUM_THREADS"):
        return asked("OMP_NUM_THREADS")
    try:
        return max(len(os.sched_getaffinity(0)), 1)
    except AttributeError:                                  # not Linux
        return os.cpu_count() or 1


def _mark_worker():
    _worker.inside = True


def _shared_pool(size):
    global _pool, _pool_size
    with _lock:
        if _pool is None or _pool_size != size:
            if _pool is not None:
                _pool.shutdown(wait=False)
            _pool = ThreadPoolExecutor(size, thread_name_prefix="slipsolve", initializer=_mark_worker)
            _pool_size = size
        return _pool


def _forget_pool():
    """In a forked child the parent's pool has no threads: build a new one if the child needs it."""
    global _pool, _pool_size, _lock, _blas_lock, _blas_users, _blas_limit
    _pool, _pool_size, _lock = None, 0, threading.Lock()
    _blas_lock, _blas_users, _blas_limit = threading.Lock(), 0, None


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_forget_pool)


@contextlib.contextmanager
def shared_blas(workers):
    """While `workers` threads run side by side, each BLAS call gets their share of the cores.

    The limit is the whole process's, and blocks may overlap (on several threads, or one inside another): the first
    one sets it and the last one to close puts back what was there before.
    """
    global _blas_users, _blas_limit
    if threadpool_limits is None or workers < 2:
        yield
        return
    with _blas_lock:
        if _blas_users == 0:
            _blas_limit = threadpool_limits(limits=max(1, thread_count() // workers), user_api="blas")
        _blas_users += 1
    try:
        yield
    finally:
        with _blas_lock:
            _blas_users -= 1
            if _blas_users == 0:
                _blas_limit.restore_original_limits()
                _blas_limit = None


def imap_parallel(func, items, workers=None):
    """`func(item)` for each of `items`, yielded in their order, computed on up to `workers` threads (by default the
    thread count) with BLAS limited accordingly. On one thread, for one item, or inside a kernel block, each is computed
    only when asked for."""
    items = list(items)
    workers = min(thread_count() if workers is None else int(workers), len(items))
    if workers < 2 or thread_count() < 2 or getattr(_worker, "inside", False):
        for item in items:
            yield func(item)
        return
    with shared_blas(workers), ThreadPoolExecutor(workers, thread_name_prefix="slipsolve-task") as pool:
        yield from pool.map(func, items)


def map_parallel(func, items, workers=None):
    """`[func(item) for item in items]`, the calls side by side (`imap_parallel`)."""
    return list(imap_parallel(func, items, workers))


def _edges(n, parts):
    """`0 .. n` cut into at most `parts` non-empty ranges."""
    parts = max(1, min(parts, n))
    return [(n * i // parts, n * (i + 1) // parts) for i in range(parts)]


def run_blocks(task, n_elements, n_points):
    """`task(t0, t1, n0, n1)` over blocks covering all `n_elements x n_points` pairs, on the shared threads.

    The blocks split the elements when there are enough of them, the points otherwise.
    """
    size = thread_count()
    if size == 1 or n_elements * n_points < SERIAL_BELOW or getattr(_worker, "inside", False):
        task(0, n_elements, 0, n_points)
        return
    parts = BLOCKS_PER_THREAD * size
    if n_elements >= parts:
        blocks = [(t0, t1, 0, n_points) for t0, t1 in _edges(n_elements, parts)]
    else:
        blocks = [(0, n_elements, n0, n1) for n0, n1 in _edges(n_points, parts)]
    list(_shared_pool(size).map(lambda block: task(*block), blocks))       # list: re-raise a block's error
