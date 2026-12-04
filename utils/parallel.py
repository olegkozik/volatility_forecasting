"""CPU worker limits for monthly folds."""

import os


def worker_count(job_count: int, limit: int = 0) -> int:
    """Respect config.WORKERS (0 = all available CPUs)."""
    if type(limit) is not int or limit < 0:
        raise ValueError('WORKERS must be an integer >= 0 (0 = all available cores)')
    if not job_count:
        return 0
    available = (len(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity')
                 else (os.cpu_count() or 1))
    return min(job_count, available, limit or available)
